"""Penghubung antara API website dan model NSGA-II di percobaan3.py."""
import importlib
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

# percobaan3.py mengimpor library plot/tabel/peta di baris atas, padahal API tidak memakainya.
# Kalau library itu tidak terpasang (misalnya di Vercel), diganti objek kosong.
for nama in ("matplotlib", "matplotlib.pyplot", "matplotlib.colors", "matplotlib.lines",
             "matplotlib.patches", "scipy", "scipy.interpolate", "pandas", "geopandas"):
    try:
        importlib.import_module(nama)
    except ImportError:
        sys.modules[nama] = MagicMock()

# Saat diimpor, percobaan3.py membuat folder output. Dilewati karena server Vercel tidak bisa ditulisi.
with patch.object(Path, "mkdir"):
    from model import percobaan3 as M

JUMLAH_RUN = 5           # percobaan3.py memakai 30; dikurangi supaya website tidak lama
RADIUS_PILIHAN = (3, 5)  # km
_kunci = threading.Lock()  # K_MAX adalah variabel global, jadi analisis dijalankan bergantian

with np.load(Path(__file__).with_name("data_model.npz")) as z:
    ID = z["id"].tolist()
    pop, lama, lereng, d_eff = z["pop"], z["is_exist"], z["slope_deg"], z["d_eff"]

DATA = {
    "populasi": pop, "populasi_list": pop.tolist(), "total_pop": float(pop.sum()),
    "n_desa": len(ID), "d_eff": d_eff, "urutan_desa": np.argsort(-pop).tolist(), "mask_lama": lama,
    "indeks_kandidat": np.flatnonzero(~lama & (lereng <= M.BATAS_LERENG_DEG)),
}
KANDIDAT = DATA["indeks_kandidat"]


def jalankan(jumlah, radius, n_run=JUMLAH_RUN):
    """jumlah = maksimum puskesmas baru, radius = radius layanan (km)."""
    with _kunci:
        M.K_MAX = jumlah
        masalah = M.siapkan_masalah_radius(DATA, float(radius))

        # gabungkan hasil semua run, ambil front Pareto (sama seperti M.jalankan_eksperimen)
        gabung = [M.jalankan_satu_nsga2(masalah, seed)[0] for seed in range(n_run)]
        gabung = np.unique(np.vstack(gabung), axis=0)
        f = M.hitung_matriks_tujuan(masalah, gabung)
        ambil = M.non_dominated_sort(f) == 0
        gabung, f = gabung[ambil], f[ambil]
        urut = np.argsort(f[:, 0])
        gabung, f = gabung[urut], f[urut]

    def ids(indeks):
        return [ID[i] for i in indeks]

    def rincian(kromosom):
        aktif = M.buat_mask_puskesmas_aktif(DATA, kromosom)
        _, jarak, pelayan = M.alokasikan_desa(DATA, aktif, d_eff, float(radius))
        baru = sorted(KANDIDAT[kromosom == 1], key=lambda j: -pop[pelayan == j].sum())

        def daftar(lokasi):
            return [{"id": ID[j], "desa_tercakup": ids(np.flatnonzero(pelayan == j))} for j in lokasi]

        return {
            "puskesmas": daftar(baru),
            "puskesmas_lama": daftar(np.flatnonzero(lama)),
            "tercakup": ids(np.flatnonzero(pelayan >= 0)),  # termasuk oleh puskesmas lama
            "jarak_km": float(jarak),
        }

    kosong = rincian(np.zeros(len(KANDIDAT), dtype=np.int8))
    return {
        "solusi": {k: rincian(gabung[i]) for k, i in M.pilih_tiga_solusi(f).items()},
        "tanpa_tambahan": {"tercakup": kosong["tercakup"], "jarak_km": kosong["jarak_km"]},
    }
