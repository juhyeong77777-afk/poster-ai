"""Local, rights-cleared corpus. Split by document, never by random chunks."""
import hashlib
from pathlib import Path


def read_books(folder):
    books, seen = [], set()
    folder = Path(folder)
    for path in ([folder] if folder.is_file() else sorted(folder.rglob('*'))):
        if not path.is_file() or path.is_symlink() or path.suffix.lower() not in {'.txt', '.md'}:
            continue
        if path.stat().st_size > 20 * 1024 * 1024:
            raise ValueError(f'File exceeds 20 MiB: {path.name}')
        text = path.read_text(encoding='utf-8-sig').strip()
        if len(text) < 500:
            continue
        digest = hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
        if digest not in seen:
            books.append((digest, text))
            seen.add(digest)
    return books


def split_books(books):
    if len(books) < 3:
        raise ValueError('Provide at least three distinct rights-cleared books (UTF-8 TXT/MD).')
    ranked = sorted(books, key=lambda item: item[0])
    n = max(1, len(ranked) // 5)
    return ranked[n:], ranked[:n]


def token_blocks(books, tokenizer, size):
    rows = []
    for _, text in books:
        ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
        ids.append(tokenizer.eos_token_id)
        for start in range(0, len(ids), size):
            chunk = ids[start:start + size]
            if len(chunk) >= 2:
                rows.append({'input_ids': chunk, 'attention_mask': [1] * len(chunk), 'labels': chunk.copy()})
    return rows
