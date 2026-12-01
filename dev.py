"""Server lokal (meniru Vercel). Jalankan: python dev.py  lalu buka http://localhost:8000"""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from api.optimize import handler


class Dev(handler, SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path == "/api/optimize":
            return handler.do_POST(self)
        self.send_error(404)


print("Buka http://localhost:8000")
ThreadingHTTPServer(("127.0.0.1", 8000), partial(Dev, directory="public")).serve_forever()
