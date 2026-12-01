"""POST /api/optimize  {"jumlah": 4, "radius": 3}  ->  {"solusi": {...}, "tanpa_tambahan": {...}}"""
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.model import KANDIDAT, RADIUS_PILIHAN, jalankan  # noqa: E402


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            jumlah, radius = int(body["jumlah"]), int(body["radius"])
            if not 1 <= jumlah <= len(KANDIDAT) or radius not in RADIUS_PILIHAN:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return self.kirim(400, {"error": "jumlah atau radius tidak valid"})
        try:
            self.kirim(200, jalankan(jumlah, radius))
        except Exception:  # detail error tampil di log server
            traceback.print_exc()
            self.kirim(500, {"error": "model gagal dijalankan"})

    def kirim(self, status, data):
        isi = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(isi)))
        self.end_headers()
        self.wfile.write(isi)
