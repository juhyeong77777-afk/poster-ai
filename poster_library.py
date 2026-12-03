"""Local book indexing; no model training or external transfers."""
import hashlib
import re
import sqlite3
import unicodedata
from pathlib import Path
from contextlib import contextmanager

DB = Path(__file__).resolve().parent / 'data' / 'library.sqlite3'
MAX_BYTES = 10 * 1024 * 1024
SUFFIXES = {'.txt', '.md'}


def terms(text):
    text = unicodedata.normalize('NFKC', text).lower()
    out = []
    for word in re.findall(r'[a-z0-9]+|[가-힣]+|[^\W\d_]+', text):
        if re.fullmatch('[가-힣]+', word):
            out.extend(word[i:i+2] for i in range(len(word)-1))
            if len(word) == 1:
                out.append(word)
        else:
            out.append(word)
    return out


@contextmanager
def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(DB), timeout=30)
    try:
        con.execute('PRAGMA foreign_keys=ON')
        con.executescript('''CREATE TABLE IF NOT EXISTS books (id INTEGER PRIMARY KEY, title TEXT NOT NULL, digest TEXT UNIQUE NOT NULL, chars INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE, part INTEGER NOT NULL, body TEXT NOT NULL);
        CREATE VIRTUAL TABLE IF NOT EXISTS search_idx USING fts5(tokens);
        ''')
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def ingest(name, raw):
    title = Path(name.replace('\\', '/')).name[:240]
    if Path(title).suffix.lower() not in SUFFIXES:
        raise ValueError('TXT 또는 MD 파일만 지원합니다.')
    if not 0 < len(raw) <= MAX_BYTES:
        raise ValueError('책 한 권은 10MB 이하로 등록하세요.')
    try:
        body = raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        body = raw.decode('cp949')
    body = body.replace('\r\n', '\n').strip()
    if '\x00' in body or not body:
        raise ValueError('비어 있거나 지원하지 않는 텍스트입니다.')
    digest = hashlib.sha256(body.encode()).hexdigest()
    with connect() as con:
        row = con.execute('SELECT id FROM books WHERE digest=?', (digest,)).fetchone()
        if row:
            return {'title':title,'duplicate':True,'chunks':0}
        bid = con.execute('INSERT INTO books(title,digest,chars) VALUES (?,?,?)',(title,digest,len(body))).lastrowid
        count = 0
        for start in range(0, len(body), 750):
            chunk = body[start:start+1000]
            tokens = ' '.join(terms(chunk))
            if not tokens:
                continue
            count += 1
            cid = con.execute('INSERT INTO chunks(book_id,part,body) VALUES (?,?,?)',(bid,count,chunk)).lastrowid
            con.execute('INSERT INTO search_idx(rowid,tokens) VALUES (?,?)',(cid,tokens))
        if not count:
            raise ValueError('검색 가능한 텍스트가 없습니다.')
        return {'title':title,'duplicate':False,'chunks':count}


def catalog():
    with connect() as con:
        rows = con.execute('SELECT b.id,b.title,b.chars,count(c.id) FROM books b LEFT JOIN chunks c ON c.book_id=b.id GROUP BY b.id ORDER BY b.id DESC').fetchall()
    return {'books':[dict(zip(('id','title','chars','chunks'),r)) for r in rows], 'count':len(rows), 'chunks':sum(r[3] for r in rows)}


def remove(book_id):
    with connect() as con:
        con.execute('DELETE FROM search_idx WHERE rowid IN (SELECT id FROM chunks WHERE book_id=?)',(book_id,))
        con.execute('DELETE FROM books WHERE id=?',(book_id,))


def retrieve(question, limit=3):
    words = list(dict.fromkeys(t for t in terms(question) if len(t)>1))[:48]
    if not words:
        return []
    match = ' OR '.join('"'+t+'"' for t in words)
    with connect() as con:
        rows = con.execute('''SELECT b.title,c.part,c.body FROM search_idx JOIN chunks c ON c.id=search_idx.rowid JOIN books b ON b.id=c.book_id WHERE search_idx MATCH ? ORDER BY bm25(search_idx) LIMIT ?''',(match,max(1,min(limit,5)))).fetchall()
    return [dict(title=r[0],part=r[1],text=r[2]) for r in rows]


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Index authorized TXT/MD books in a folder')
    p.add_argument('folder',type=Path)
    args = p.parse_args()
    if not args.folder.is_dir():
        p.error('Choose an existing folder')
    for path in sorted(args.folder.rglob('*')):
        if path.is_file() and not path.is_symlink() and path.suffix.lower() in SUFFIXES:
            try:
                if path.stat().st_size > MAX_BYTES:
                    raise ValueError('10MB limit')
                print(ingest(path.name,path.read_bytes()))
            except (OSError,ValueError,sqlite3.Error) as exc:
                print(path.name, 'ERROR', exc)
    print('Total:',catalog()['count'],'books')
