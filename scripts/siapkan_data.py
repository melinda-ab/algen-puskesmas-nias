"""Olah data mentah menjadi file yang dipakai website. Jalankan dari root repo:

    pip install numpy pandas scipy matplotlib geopandas
    python scripts/siapkan_data.py

Input  : data/data_desa.csv, data/nias_dem_raw.npz, data/desa_nias.geojson
Output : model/data_model.npz (untuk model), public/data/desa.geojson dan batas.geojson (untuk peta)
Semua perhitungan (elevasi, lereng, jarak efektif) memakai fungsi di model/percobaan3.py.
"""
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model import percobaan3 as M  # noqa: E402


def bulatkan(c):  # 5 desimal (~1 m) supaya file kecil
    if isinstance(c[0], (list, tuple)):
        return [bulatkan(x) for x in c]
    return [round(c[0], 5), round(c[1], 5)]  # buang nilai Z


with tempfile.TemporaryDirectory() as tmp:
    M.FOLDER_DATA, M.FOLDER_OUTPUT = ROOT / "data", Path(tmp)
    data, raw = M.muat_data_dan_topografi()
    M.hitung_jarak_efektif(data, raw)
    with open(Path(tmp) / "data_desa_topografi.csv", encoding="utf-8") as f:
        desa = {r["id"]: r for r in csv.DictReader(f)}

np.savez_compressed(
    ROOT / "model/data_model.npz", id=data["df"]["id"].to_numpy(dtype=str),
    lat=data["lat"], lon=data["lon"], pop=data["populasi"], is_exist=data["ada_fasilitas"],
    elev=data["elevasi"], slope_deg=data["lereng_deg"], d_flat=data["d_datar"], d_eff=data["d_eff"])

hasil = []
with open(ROOT / "data/desa_nias.geojson", encoding="utf-8") as f:
    for fitur in json.load(f)["features"]:
        r = desa.get(fitur["properties"]["KODE_KD"])
        if not r:
            continue
        p = {k: r[k] for k in ("id", "nama", "kecamatan", "kelas_medan")}
        p |= {"lat": float(r["lat_f"]), "lon": float(r["lon_f"]),
              "populasi": int(float(r["populasi_f"])), "ada_fasilitas": r["ada_fasilitas_i"] == "1",
              "elevasi": float(r["elevasi_mdpl"]), "slope_deg": float(r["slope_deg"]),
              "slope_pct": float(r["slope_pct"]), "layak": r["layak_kandidat"] == "True"}
        g = fitur["geometry"]
        g["coordinates"] = bulatkan(g["coordinates"])
        hasil.append({"type": "Feature", "properties": p, "geometry": g})

assert len(hasil) == len(desa), f"Hanya {len(hasil)} dari {len(desa)} desa yang ada di peta"
with open(ROOT / "public/data/desa.geojson", "w", encoding="utf-8") as f:
    json.dump({"type": "FeatureCollection", "features": hasil}, f, separators=(",", ":"))
print(len(hasil), "desa tersimpan")

# garis batas kabupaten = gabungan semua desa (celah kecil antar desa ditutup dulu)
batas = unary_union([shape(x["geometry"]).buffer(0.0002) for x in hasil]).buffer(-0.0002).simplify(0.0001)
bagian = getattr(batas, "geoms", [batas])
garis = {"type": "MultiPolygon", "coordinates": [[bulatkan(mapping(b)["coordinates"][0])] for b in bagian]}
with open(ROOT / "public/data/batas.geojson", "w", encoding="utf-8") as f:
    json.dump({"type": "Feature", "properties": {}, "geometry": garis}, f, separators=(",", ":"))
print("batas kabupaten:", len(garis["coordinates"]), "bagian")
