"""Local dev server for web/ with the headers the page needs.

    python tools/serve.py [--port 8080] [--host 127.0.0.1]

WebAssembly threads need SharedArrayBuffer, which browsers only enable on cross-origin isolated
pages: every response must carry
    Cross-Origin-Opener-Policy: same-origin
    Cross-Origin-Embedder-Policy: require-corp
"""
import argparse
import functools
import http.server
import os

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".wasm": "application/wasm",
        ".json": "application/json",
        ".gguf": "application/octet-stream",
        ".bin": "application/octet-stream",
    }

    def log_request(self, code="-", size="-"):
        # page loads also name the browser, to tell which engine/GPU a visitor likely got
        ua = self.headers.get("User-Agent", "") if self.path.split("?")[0] in ("/", "/index.html") else ""
        self.log_message('"%s" %s %s', self.requestline, str(code), ua)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        if not self.path.startswith("/model/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    handler = functools.partial(Handler, directory=os.path.normpath(WEB))
    with http.server.ThreadingHTTPServer((a.host, a.port), handler) as srv:
        print(f"serving {os.path.normpath(WEB)} on http://{a.host}:{a.port}/")
        srv.serve_forever()


if __name__ == "__main__":
    main()
