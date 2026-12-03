import base64
import json
import shutil
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote
from poster_chat import SYSTEM, chat, message, respond, answer_question
from poster_library import ingest, catalog, remove, MAX_BYTES
from poster_video import trim
from poster_specialist import answer_specialist, PROMPTS
from poster_video_studio import edit_video
from poster_reason import solve

PORT = 17842
HOST = f"127.0.0.1:{PORT}"
ROOT = Path(__file__).resolve().parent


class Handler(BaseHTTPRequestHandler):
    def headers_for(self, status, mime, size):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

    def data(self, status, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.headers_for(status, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != HOST or self.path != "/":
            return self.send_error(404)
        body = (ROOT / "index.html").read_bytes()
        self.headers_for(200, "text/html; charset=utf-8", len(body))
        self.wfile.write(body)

    def do_POST(self):
        if self.headers.get("Host") != HOST or self.headers.get("Origin") != f"http://{HOST}":
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.path == "/video":
                if not 0 < size <= 1024**3:
                    raise ValueError("1GB 이하 영상을 선택해 줘.")
                with tempfile.TemporaryDirectory() as folder:
                    source = Path(folder) / "source"
                    with source.open("wb") as out:
                        remaining = size
                        while remaining:
                            chunk = self.rfile.read(min(remaining, 1024**2))
                            if not chunk:
                                raise ValueError("파일 전송이 중단됐어.")
                            out.write(chunk)
                            remaining -= len(chunk)
                    request = unquote(self.headers.get("X-Range", ""))
                    result = edit_video(source, request) if request.startswith("편집 ") else trim(source, request)
                    with result.open("rb") as video:
                        self.headers_for(200, "video/mp4", result.stat().st_size)
                        shutil.copyfileobj(video, self.wfile)
                return
            if self.path == "/library/import":
                if not 0 < size <= MAX_BYTES:
                    raise ValueError("10MB 이하 TXT 또는 MD 파일을 선택하세요.")
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise ValueError("파일 전송이 중단됐습니다.")
                return self.data(200, ingest(unquote(self.headers.get("X-Book-Name", "")), raw))
            if self.path == "/library/list":
                return self.data(200, catalog())
            if self.path == "/library/remove":
                if not 0 < size <= 1024:
                    raise ValueError("잘못된 요청입니다.")
                book_id = int(json.loads(self.rfile.read(size))["id"])
                remove(book_id)
                return self.data(200, catalog())
            if self.path != "/chat":
                return self.send_error(404)
            if not 0 < size <= 18*1024**2:
                raise ValueError("파일이나 메시지가 너무 커.")
            req = json.loads(self.rfile.read(size))
            history = [message(m["role"], str(m["content"])[:16000]) for m in req.get("history", [])[-16:]
                       if m["role"] in ("user", "assistant")]
            query = req["question"].strip()
            mode = req["mode"]
            if not query or mode not in ("chat", "team", "search", "image", "books", *PROMPTS):
                raise ValueError("질문과 모드를 확인해 줘.")
            if mode == "image":
                encoded = req["image"]
                if len(base64.b64decode(encoded, validate=True)) > 12*1024**2:
                    raise ValueError("12MB 이하 이미지를 선택해 줘.")
                answer = chat([message("system", SYSTEM)] + history + [dict(role="user", content=query, images=[encoded])])
            elif mode in PROMPTS:
                answer = answer_specialist(chat, SYSTEM, mode, query, history)
            elif mode in ("chat", "team", "books"):
                answer = answer_question(query, history, deep=mode == "team", books_only=mode == "books")
            else:
                answer = respond("/검색 " + query, history)
            self.data(200, {"answer": answer})
        except HTTPError as error:
            self.data(502, {"error": f"서비스 요청 오류 ({error.code}). {error.reason}"})
        except URLError as error:
            self.data(502, {"error": "연결 실패. Ollama 실행 상태를 확인해 줘. 검색 중이라면 인터넷 연결도 확인해 줘."})
        except Exception as error:
            self.data(400, {"error": str(error)})


if __name__ == "__main__":
    url = f"http://{HOST}/"
    with ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as server:
        print("포스터 주소", url, flush=True)
        webbrowser.open(url)
        server.serve_forever()
