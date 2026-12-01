import sys
import time
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib

# Jika dijalankan dari terminal (bukan Jupyter/VS Code Interactive), simpan gambar tanpa popup GUI
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from scipy.interpolate import RegularGridInterpolator

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.edgecolor"] = "#cccccc"

# --- Folder input dan output ---
FOLDER_DATA = Path(".")
FOLDER_OUTPUT = Path("output_percobaan3")
FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)
FILE_LOG = FOLDER_OUTPUT / "log_percobaan3.txt"

# --- Parameter lokasi dan biaya (sesuai definisi MILP) ---
SKENARIO_RADIUS = (3.0, 5.0)    # S: radius jangkauan (km)
BATAS_LERENG_DEG = 12.0         # kandidat layak bangun: kemiringan <= 12 derajat
BIAYA_SATU_PUSKESMAS = 4e9      # f: Rp4 miliar per puskesmas baru
ANGGARAN_TOTAL = 50e9           # total anggaran Rp50 miliar
K_MAX = int(ANGGARAN_TOTAL // BIAYA_SATU_PUSKESMAS)  

# --- Parameter topografi & peta ---
RADIUS_BUMI_KM = 6371.0
TOBLER_K = 3.5                  # koefisien eksponensial fungsi Tobler
TOBLER_OFFSET = 0.05            # kecepatan maks saat turun lereng -5%
JUMLAH_SEGMEN = 10              # jumlah segmen elevasi antar dua desa
KODE_KABUPATEN = "12.04"        # kode Kemendagri Kab. Nias

# --- Parameter NSGA-II (sesuai Pipelined Method) ---
N_RUN = 30                      # jumlah pengulangan eksperimen per radius
POP_SIZE = 100                  # ukuran populasi awal & elitisme
MAX_GEN = 200                   # batas maksimum generasi
PATIENCE = 30                   # berhenti lebih awal jika HV tidak membaik 30 gen
P_CROSS = 0.8                   # peluang uniform crossover
P_SWAP = 0.3                    # peluang mutasi swap (tutup 1 lokasi, buka 1 lain)
SP = 1.7                        # selection pressure untuk linear ranking (1 < SP <= 2)
HV_EPS = 1e-6                   # kenaikan hypervolume minimum agar dihitung membaik

# --- Metadata 3 solusi representatif pada Front Pareto ---
INFO_SOLUSI = [
    ("cakupan_maks", "A", "Cakupan Maks", "#d62728"),
    ("kompromi", "K", "Kompromi", "#eab308"),
    ("jarak_min", "B", "Jarak Minimal", "#16a34a"),
]


class PencatatLog:
    """Mencatat semua output print() ke layar sekaligus menyimpannya ke file log."""

    def __init__(self, path_log):
        self.terminal = sys.stdout
        self.file = open(path_log, "w", encoding="utf-8")

    def write(self, pesan):
        self.terminal.write(pesan)
        self.file.write(pesan)

    def flush(self):
        self.terminal.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def mulai_log():
    """Aktifkan penyimpanan log otomatis jika belum aktif."""
    if not isinstance(sys.stdout, PencatatLog):
        sys.stdout = PencatatLog(FILE_LOG)
    waktu = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("=" * 70)
    print(f"LOG EKSEKUSI PERCOBAAN 3 | Mulai: {waktu}")
    print(f"File log disimpan di: {FILE_LOG.resolve()}")
    print("=" * 70)


def hentikan_log():
    """Tutup file log dengan aman dan kembalikan stdout normal."""
    waktu = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("=" * 70)
    print(f"Selesai pada: {waktu}")
    print("=" * 70)
    if isinstance(sys.stdout, PencatatLog):
        logger = sys.stdout
        sys.stdout = logger.terminal
        logger.close()


def simpan_gambar(fig, nama_file):
    """Simpan gambar ke folder output dan tampilkan bila di notebook."""
    path_simpan = FOLDER_OUTPUT / nama_file
    fig.savefig(path_simpan, dpi=200, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        plt.show()
    plt.close(fig)
    print(f"Tersimpan: {path_simpan}")


# %% [markdown]
# ## 2. Membaca Data Desa & Menghitung Topografi

# %%
def parse_koordinat(teks, jumlah_digit_bulat):
    """Ubah format angka bertitik ribuan menjadi float desimal.
    Contoh: '1.231.759' (1 digit bulat) -> 1.231759 ; '97.511.608' (2 digit) -> 97.511608."""
    angka = str(teks).replace(".", "").replace(",", "").strip()
    return float(angka[:jumlah_digit_bulat] + "." + angka[jumlah_digit_bulat:])


def klasifikasi_medan(lereng_deg):
    """Kelompokkan kemiringan lereng desa menjadi 3 kelas medan."""
    if lereng_deg < 5.0:
        return "Datar/Landai (<5°)"
    if lereng_deg <= BATAS_LERENG_DEG:
        return f"Bergelombang (5°-{BATAS_LERENG_DEG:g}°)"
    return f"Curam/Berbukit (>{BATAS_LERENG_DEG:g}°)"


def hitung_matriks_haversine(lat_deg, lon_deg):
    """Hitung matriks jarak garis lurus (km) antar semua pasangan desa."""
    la = np.radians(lat_deg)
    lo = np.radians(lon_deg)
    dla = la[:, None] - la[None, :]
    dlo = lo[:, None] - lo[None, :]
    h = np.sin(dla / 2) ** 2 + np.cos(la)[:, None] * np.cos(la)[None, :] * np.sin(dlo / 2) ** 2
    return 2.0 * RADIUS_BUMI_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def muat_data_dan_topografi():
    """Baca CSV desa, hitung elevasi & kemiringan lereng dari DEM, lalu muat GeoJSON."""
    df = pd.read_csv(FOLDER_DATA / "data_desa.csv", dtype=str)

    lat = df["lat"].apply(lambda s: parse_koordinat(s, 1)).to_numpy()
    lon = df["lon"].apply(lambda s: parse_koordinat(s, 2)).to_numpy()
    populasi = df["populasi"].astype(float).to_numpy()        # a_i
    ada_fasilitas = df["ada_fasilitas"].astype(int).to_numpy() == 1

    df["lat_f"] = lat
    df["lon_f"] = lon
    df["populasi_f"] = populasi
    df["ada_fasilitas_i"] = df["ada_fasilitas"].astype(int)

    # Hitung elevasi pusat & lereng lokal (selisih elevasi Utara-Selatan dan Timur-Barat, jarak 200 m)
    raw_dem = np.load(FOLDER_DATA / "nias_dem_raw.npz")
    v_elev = raw_dem["v_elev"].reshape(len(df), 5)  # kolom: [pusat, U, S, T, B]
    elevasi = v_elev[:, 0]
    dz_dy = (v_elev[:, 1] - v_elev[:, 2]) / 200.0
    dz_dx = (v_elev[:, 3] - v_elev[:, 4]) / 200.0
    gradien = np.hypot(dz_dx, dz_dy)
    lereng_deg = np.degrees(np.arctan(gradien))

    df["elevasi_mdpl"] = np.round(elevasi, 1)
    df["slope_deg"] = np.round(lereng_deg, 2)
    df["slope_pct"] = np.round(gradien * 100.0, 1)
    df["kelas_medan"] = [klasifikasi_medan(d) for d in lereng_deg]

    # Aturan definisi dataset: belum ada puskesmas DAN lereng <= 12 derajat
    df["layak_kandidat"] = (~ada_fasilitas) & (lereng_deg <= BATAS_LERENG_DEG)

    kolom_ekspor = [
        "id", "nama", "kecamatan", "lat_f", "lon_f", "populasi_f",
        "ada_fasilitas_i", "elevasi_mdpl", "slope_deg", "slope_pct",
        "kelas_medan", "layak_kandidat",
    ]
    df[kolom_ekspor].to_csv(FOLDER_OUTPUT / "data_desa_topografi.csv", index=False)

    # Gabungkan dengan poligon desa GeoJSON untuk peta
    gdf = gpd.read_file(FOLDER_DATA / "desa_nias.geojson")
    gdf = gdf[gdf["KODE_KK"] == KODE_KABUPATEN].merge(
        df[[
            "id", "lat_f", "lon_f", "populasi_f", "ada_fasilitas_i",
            "elevasi_mdpl", "slope_deg", "kelas_medan", "layak_kandidat",
        ]],
        left_on="KODE_KD",
        right_on="id",
        how="left",
    )

    d_datar = hitung_matriks_haversine(lat, lon)

    n_kandidat_awal = int((~ada_fasilitas).sum())
    n_layak = int(df["layak_kandidat"].sum())
    print(f"Elevasi (mdpl): min={elevasi.min():.1f} | median={np.median(elevasi):.1f} | maks={elevasi.max():.1f}")
    print(f"Lereng (deg)  : min={lereng_deg.min():.2f} | median={np.median(lereng_deg):.2f} | maks={lereng_deg.max():.2f}")
    print(
        f"Kandidat awal : {n_kandidat_awal} desa -> layak (lereng <= {BATAS_LERENG_DEG:g}°): "
        f"{n_layak} desa (tereliminasi {n_kandidat_awal - n_layak} desa curam)"
    )
    print(df["kelas_medan"].value_counts().rename_axis("Kelas Medan").to_frame("Jumlah Desa"))
    print()

    data = {
        "df": df,
        "gdf": gdf,
        "lat": lat,
        "lon": lon,
        "populasi": populasi,
        "populasi_list": populasi.tolist(),
        "total_pop": float(populasi.sum()),
        "ada_fasilitas": ada_fasilitas,
        "elevasi": elevasi,
        "lereng_deg": lereng_deg,
        "d_datar": d_datar,
        "n_desa": len(df),
        "indeks_lama": np.flatnonzero(ada_fasilitas),
        "indeks_kandidat": np.flatnonzero(df["layak_kandidat"].to_numpy()),
        "urutan_desa": np.argsort(-populasi).tolist(),  # desa berpenduduk besar dilayani dulu
    }
    mask_awal = np.zeros(data["n_desa"], dtype=bool)
    mask_awal[data["indeks_lama"]] = True
    data["mask_lama"] = mask_awal

    return data, raw_dem


# %% [markdown]
# ## 3. Menghitung Jarak Efektif Topografi (Fungsi Tobler)

# %%
def faktor_tobler_simetris(kemiringan):
    """Hitung faktor pengali jarak berbasis kecepatan berjalan Tobler (pergi-pulang).
    Pada medan datar (kemiringan = 0), faktor = 1.0; pada tanjakan/turunan terjal, faktor > 1.0."""
    k, b = TOBLER_K, TOBLER_OFFSET
    pergi = np.exp(k * np.abs(kemiringan + b))
    pulang = np.exp(k * np.abs(-kemiringan + b))
    return 0.5 * (pergi + pulang) / np.exp(k * b)


def hitung_jarak_efektif(data, raw_dem):
    """Koreksi jarak Haversine menggunakan profil elevasi 10 segmen antara dua desa."""
    grid_lats = raw_dem["grid_lats"]
    grid_lons = raw_dem["grid_lons"]
    mask_grid = raw_dem["grid_mask"]

    z_grid = np.zeros(mask_grid.shape, dtype=float)
    z_grid[mask_grid] = raw_dem["g_elev"]
    interpolator_dem = RegularGridInterpolator(
        (grid_lats, grid_lons), z_grid, bounds_error=False, fill_value=None
    )

    batas_pasangan = max(SKENARIO_RADIUS)
    titik_t = np.linspace(0.0, 1.0, JUMLAH_SEGMEN + 1)
    d_datar = data["d_datar"]
    d_eff = d_datar.copy()
    rasio_list = []

    lat, lon, elevasi = data["lat"], data["lon"], data["elevasi"]
    n_desa = data["n_desa"]

    # Hanya pasangan dengan jarak datar <= radius maks yang perlu dikoreksi (karena D_eff >= D_datar)
    for i in range(n_desa):
        for j in range(i + 1, n_desa):
            jarak_ij = d_datar[i, j]
            if jarak_ij > batas_pasangan or jarak_ij <= 0.0:
                continue

            titik_profil = np.column_stack([
                lat[i] * (1.0 - titik_t) + lat[j] * titik_t,
                lon[i] * (1.0 - titik_t) + lon[j] * titik_t,
            ])
            z_profil = interpolator_dem(titik_profil)
            z_profil[0] = elevasi[i]
            z_profil[-1] = elevasi[j]

            panjang_segmen_m = jarak_ij * 1000.0 / JUMLAH_SEGMEN
            kemiringan_segmen = np.diff(z_profil) / panjang_segmen_m
            faktor = faktor_tobler_simetris(kemiringan_segmen)

            jarak_eff_ij = (panjang_segmen_m * faktor).sum() / 1000.0
            d_eff[i, j] = jarak_eff_ij
            d_eff[j, i] = jarak_eff_ij
            rasio_list.append(jarak_eff_ij / jarak_ij)

    rasio = np.array(rasio_list)
    data["d_eff"] = d_eff
    data["rasio_jarak"] = rasio

    atas_diag = np.triu_indices(n_desa, k=1)
    print(
        f"Rasio D_eff / D_flat : min={rasio.min():.3f} | median={np.median(rasio):.3f} | "
        f"rata2={rasio.mean():.3f} | maks={rasio.max():.3f}"
    )
    for s_km in SKENARIO_RADIUS:
        jml_datar = int((d_datar[atas_diag] <= s_km).sum())
        jml_topo = int((d_eff[atas_diag] <= s_km).sum())
        print(f"Pasangan unik <= {s_km:g} km : datar={jml_datar} -> topografi={jml_topo}")
    print()


# %% [markdown]
# ## 4. Fungsi Evaluasi Solusi ($f_1$ Cakupan & $f_2$ Rata-rata Jarak)

# %%
def buat_mask_puskesmas_aktif(data, kromosom):
    """Gabungkan 11 puskesmas lama dengan puskesmas baru yang bernilai 1 di kromosom."""
    aktif = data["mask_lama"].copy()
    kandidat = data["indeks_kandidat"]
    aktif[kandidat[kromosom == 1]] = True
    return aktif


def alokasikan_desa(data, mask_aktif, matriks_jarak, radius_km):
    """Aturan pelayanan desa (sesuai MILP, tanpa batas kapasitas):
    - Setiap desa hanya boleh dilayani oleh maksimal 1 puskesmas aktif dalam radius S.
    - Desa dilayani oleh puskesmas aktif terdekat dalam radius S.
    Return: (penduduk_terlayani, rata2_jarak_km, array_puskesmas_pelayan)."""
    aktif_list = mask_aktif.tolist()
    pop_list = data["populasi_list"]
    pelayan_desa = np.full(data["n_desa"], -1, dtype=int)

    terlayani = 0.0
    total_jarak_tertimbang = 0.0

    for i in data["urutan_desa"]:
        penduduk_i = pop_list[i]
        tetangga = np.flatnonzero(matriks_jarak[i] <= radius_km)
        tetangga = tetangga[np.argsort(matriks_jarak[i, tetangga])]  # urut dari terdekat

        for j in tetangga:
            if aktif_list[j]:
                pelayan_desa[i] = j
                terlayani += penduduk_i
                total_jarak_tertimbang += penduduk_i * float(matriks_jarak[i, j])
                break

    rata2_jarak = total_jarak_tertimbang / terlayani if terlayani > 0 else radius_km
    return terlayani, rata2_jarak, pelayan_desa


def siapkan_masalah_radius(data, radius_km):
    """Bangun daftar tetangga terurut dalam radius S agar evaluasi NSGA-II berjalan cepat."""
    d_eff = data["d_eff"]
    daftar_tetangga = []
    for i in data["urutan_desa"]:
        dekat = np.flatnonzero(d_eff[i] <= radius_km)
        if len(dekat) > 0:
            dekat = dekat[np.argsort(d_eff[i, dekat])]
            pasangan = tuple((int(j), float(d_eff[i, j])) for j in dekat)
            daftar_tetangga.append((data["populasi_list"][i], pasangan))

    return {
        "data": data,
        "radius_km": radius_km,
        "n_gen": len(data["indeks_kandidat"]),
        "daftar_tetangga": daftar_tetangga,
        "cache": {},
    }


def evaluasi_kromosom(masalah, kromosom):
    """Hitung (f1 = penduduk terlayani, f2 = rata-rata jarak km) untuk satu kromosom."""
    kunci = kromosom.tobytes()
    if kunci in masalah["cache"]:
        return masalah["cache"][kunci]

    data = masalah["data"]
    aktif_list = buat_mask_puskesmas_aktif(data, kromosom).tolist()

    terlayani = 0.0
    total_jarak_tertimbang = 0.0

    for penduduk_i, pasangan_jarak in masalah["daftar_tetangga"]:
        for j, jarak_ij in pasangan_jarak:
            if aktif_list[j]:
                terlayani += penduduk_i
                total_jarak_tertimbang += penduduk_i * jarak_ij
                break

    rata2_jarak = total_jarak_tertimbang / terlayani if terlayani > 0 else masalah["radius_km"]
    hasil = (terlayani, rata2_jarak)
    masalah["cache"][kunci] = hasil
    return hasil


def hitung_matriks_tujuan(masalah, populasi):
    """Ubah hasil evaluasi menjadi matriks 2 kolom yang sama-sama diminimalkan:
    kolom 0 = -f1 (negatif cakupan), kolom 1 = f2 (rata-rata jarak)."""
    hasil = np.array([evaluasi_kromosom(masalah, k) for k in populasi])
    return np.column_stack([-hasil[:, 0], hasil[:, 1]])


# %% [markdown]
# ## 5. Komponen Algoritma NSGA-II

# %%
def non_dominated_sort(nilai_tujuan):
    """Tentukan rank Pareto tiap solusi (rank 0 = Front terbaik, rank 1 = lapis berikutnya, dst).
    Solusi A mendominasi B jika A <= B di semua tujuan dan A < B di minimal satu tujuan."""
    n = len(nilai_tujuan)
    lebih_kecil_sama = (nilai_tujuan[:, None, :] <= nilai_tujuan[None, :, :]).all(axis=2)
    lebih_kecil_tegas = (nilai_tujuan[:, None, :] < nilai_tujuan[None, :, :]).any(axis=2)
    dominasi = lebih_kecil_sama & lebih_kecil_tegas  # dominasi[a, b] = True jika a mendominasi b

    jumlah_pendominasi = dominasi.sum(axis=0)
    rank = np.full(n, -1, dtype=int)
    belum_terurut = np.ones(n, dtype=bool)
    r = 0

    while belum_terurut.any():
        front_sekarang = np.flatnonzero(belum_terurut & (jumlah_pendominasi == 0))
        rank[front_sekarang] = r
        belum_terurut[front_sekarang] = False
        jumlah_pendominasi = jumlah_pendominasi - dominasi[front_sekarang].sum(axis=0)
        r += 1

    return rank


def crowding_distance(front_tujuan):
    """Hitung jarak kerumunan (crowding distance) dalam SATU front agar solusi tersebar merata."""
    n, m = front_tujuan.shape
    jarak = np.zeros(n)
    if n <= 2:
        jarak[:] = np.inf
        return jarak

    for k in range(m):
        urutan = np.argsort(front_tujuan[:, k])
        nilai_urut = front_tujuan[urutan, k]
        rentang = nilai_urut[-1] - nilai_urut[0]

        jarak[urutan[0]] = np.inf
        jarak[urutan[-1]] = np.inf
        if rentang > 0:
            jarak[urutan[1:-1]] += (nilai_urut[2:] - nilai_urut[:-2]) / rentang

    return jarak


def hitung_rank_dan_crowding(nilai_tujuan):
    """Hitung rank dan crowding distance untuk seluruh populasi."""
    rank = non_dominated_sort(nilai_tujuan)
    crowd = np.zeros(len(nilai_tujuan))
    for r in range(rank.max() + 1):
        indeks_front = np.flatnonzero(rank == r)
        crowd[indeks_front] = crowding_distance(nilai_tujuan[indeks_front])
    return rank, crowd


def seleksi_elitisme(populasi, nilai_tujuan, jumlah_ambil):
    """Pilih `jumlah_ambil` solusi terbaik: rank lebih kecil lebih dulu,
    jika rank sama pilih yang crowding distance-nya lebih besar."""
    rank, crowd = hitung_rank_dan_crowding(nilai_tujuan)
    indeks_terbaik = np.lexsort((-crowd, rank))[:jumlah_ambil]
    return populasi[indeks_terbaik], nilai_tujuan[indeks_terbaik]


def hitung_hypervolume(front_tujuan, total_pop, radius_km):
    """Hitung luas Hypervolume 2D untuk front Pareto (tujuan dinormalisasi ke [0, 1], referensi (1, 1))."""
    norm = np.column_stack([
        1.0 + front_tujuan[:, 0] / total_pop,  # 1 - (cakupan / total_pop)
        front_tujuan[:, 1] / radius_km,        # jarak / radius S
    ])
    norm = norm[(norm[:, 0] < 1.0) & (norm[:, 1] < 1.0)]
    norm = norm[np.argsort(norm[:, 0])]

    hv = 0.0
    batas_y = 1.0
    for x, y in norm:
        if y < batas_y:
            hv += (1.0 - x) * (batas_y - y)
            batas_y = y
    return hv


def perbaiki_kromosom(kromosom, n_gen, rng):
    """Operator Repair: jaga agar jumlah puskesmas baru selalu di antara 1 sampai K_MAX."""
    lokasi_aktif = np.flatnonzero(kromosom)
    if len(lokasi_aktif) > K_MAX:
        matikan = rng.choice(lokasi_aktif, len(lokasi_aktif) - K_MAX, replace=False)
        kromosom[matikan] = 0
    elif len(lokasi_aktif) == 0:
        kromosom[rng.integers(n_gen)] = 1
    return kromosom


def buat_populasi_awal(n_gen, rng):
    """Inisialisasi POP_SIZE kromosom biner acak dengan 1 s.d. K_MAX lokasi terbuka."""
    populasi = np.zeros((POP_SIZE, n_gen), dtype=np.int8)
    for individu in populasi:
        jumlah_buka = rng.integers(1, K_MAX + 1)
        lokasi = rng.choice(n_gen, jumlah_buka, replace=False)
        individu[lokasi] = 1
    return populasi


def seleksi_sus_rank(populasi, urutan_terbaik, jumlah_induk, rng):
    """Stochastic Universal Sampling (SUS) dengan linear ranking."""
    n = len(populasi)
    peringkat = np.empty(n)
    peringkat[urutan_terbaik] = np.arange(n, 0, -1)  # terbaik = n, terburuk = 1
    peluang = (2.0 - SP + 2.0 * (SP - 1.0) * (peringkat - 1.0) / (n - 1.0)) / n
    kumulatif = np.cumsum(peluang)

    jarak_jarum = 1.0 / jumlah_induk
    jarum = rng.uniform(0.0, jarak_jarum) + jarak_jarum * np.arange(jumlah_induk)
    terpilih = np.clip(np.searchsorted(kumulatif, jarum), 0, n - 1)
    rng.shuffle(terpilih)
    return populasi[terpilih]


def uniform_crossover(induk1, induk2, n_gen, rng):
    """Gabungkan gen dua induk secara acak per posisi dengan peluang P_CROSS."""
    if rng.random() > P_CROSS:
        return induk1.copy(), induk2.copy()
    mask_tukar = rng.random(n_gen) < 0.5
    anak1 = perbaiki_kromosom(np.where(mask_tukar, induk1, induk2), n_gen, rng)
    anak2 = perbaiki_kromosom(np.where(mask_tukar, induk2, induk1), n_gen, rng)
    return anak1, anak2


def mutasi_kromosom(kromosom, n_gen, p_flip, rng):
    """Terapkan mutasi swap (tutup 1 lokasi, buka 1 lokasi lain) lalu bit-flip (peluang p_flip)."""
    if rng.random() < P_SWAP:
        aktif = np.flatnonzero(kromosom == 1)
        kosong = np.flatnonzero(kromosom == 0)
        if len(aktif) > 0 and len(kosong) > 0:
            kromosom[rng.choice(aktif)] = 0
            kromosom[rng.choice(kosong)] = 1

    acak_flip = rng.random(n_gen) < p_flip
    kromosom[acak_flip] = 1 - kromosom[acak_flip]
    return perbaiki_kromosom(kromosom, n_gen, rng)


def jalankan_satu_nsga2(masalah, seed, simpan_jejak=False, label_log=None):
    """Jalankan satu kali NSGA-II untuk satu seed acak."""
    rng = np.random.default_rng(seed)
    n_gen = masalah["n_gen"]
    p_flip = 1.0 / n_gen
    total_pop = masalah["data"]["total_pop"]
    radius_km = masalah["radius_km"]

    populasi = buat_populasi_awal(n_gen, rng)
    tujuan = hitung_matriks_tujuan(masalah, populasi)
    rank, crowd = hitung_rank_dan_crowding(tujuan)
    front0 = tujuan[rank == 0]
    hv_terbaik = hitung_hypervolume(front0, total_pop, radius_km)
    tanpa_perbaikan = 0
    gen_akhir = 0

    jejak_generasi, catatan_hv = [], []
    if simpan_jejak:
        jejak_generasi.append((0, tujuan.copy(), front0.copy(), hv_terbaik))
        cakupan_maks_pct = (-front0[:, 0]).max() / total_pop * 100.0
        catatan_hv.append((0, hv_terbaik, cakupan_maks_pct))
        if label_log:
            print(
                f"  [{label_log} | Gen 000] |front|={len(front0):3d}  HV={hv_terbaik:.4f}  "
                f"cakupan_maks={cakupan_maks_pct:.1f}%  jarak_eff_min={front0[:, 1].min():.2f} km",
                flush=True,
            )

    for gen in range(1, MAX_GEN + 1):
        gen_akhir = gen
        urutan = np.lexsort((-crowd, rank))
        induk = seleksi_sus_rank(populasi, urutan, POP_SIZE, rng)

        daftar_anak = []
        for i in range(0, POP_SIZE, 2):
            anak1, anak2 = uniform_crossover(induk[i], induk[i + 1], n_gen, rng)
            daftar_anak.append(mutasi_kromosom(anak1, n_gen, p_flip, rng))
            daftar_anak.append(mutasi_kromosom(anak2, n_gen, p_flip, rng))

        # Gabungkan induk + anak (maks 200), hapus duplikat, lalu ambil 100 terbaik
        gabungan = np.unique(np.vstack([populasi, np.array(daftar_anak, dtype=np.int8)]), axis=0)
        populasi, tujuan = seleksi_elitisme(gabungan, hitung_matriks_tujuan(masalah, gabungan), POP_SIZE)
        rank, crowd = hitung_rank_dan_crowding(tujuan)

        front0 = tujuan[rank == 0]
        hv_sekarang = hitung_hypervolume(front0, total_pop, radius_km)

        if hv_sekarang > hv_terbaik + HV_EPS:
            hv_terbaik = hv_sekarang
            tanpa_perbaikan = 0
        else:
            tanpa_perbaikan += 1

        if simpan_jejak:
            cakupan_maks_pct = (-front0[:, 0]).max() / total_pop * 100.0
            catatan_hv.append((gen, hv_sekarang, cakupan_maks_pct))
            if gen % 10 == 0 or tanpa_perbaikan >= PATIENCE or gen == MAX_GEN:
                jejak_generasi.append((gen, tujuan.copy(), front0.copy(), hv_sekarang))
                if label_log:
                    print(
                        f"  [{label_log} | Gen {gen:03d}] |front|={len(front0):3d}  HV={hv_sekarang:.4f}  "
                        f"cakupan_maks={cakupan_maks_pct:.1f}%  jarak_eff_min={front0[:, 1].min():.2f} km",
                        flush=True,
                    )

        if tanpa_perbaikan >= PATIENCE:
            break

    mask_front = rank == 0
    return populasi[mask_front], tujuan[mask_front], gen_akhir, hv_terbaik, jejak_generasi, catatan_hv


def algoritma_greedy(masalah):
    """Pembanding sederhana: tambah puskesmas satu per satu yang paling menaikkan cakupan."""
    kromosom = np.zeros(masalah["n_gen"], dtype=np.int8)
    for _ in range(K_MAX):
        cakupan_terbaik = evaluasi_kromosom(masalah, kromosom)[0]
        kandidat_terbaik = None
        for j in np.flatnonzero(kromosom == 0):
            kromosom[j] = 1
            nilai_f1 = evaluasi_kromosom(masalah, kromosom)[0]
            kromosom[j] = 0
            if nilai_f1 > cakupan_terbaik:
                cakupan_terbaik = nilai_f1
                kandidat_terbaik = j
        if kandidat_terbaik is None:
            break
        kromosom[kandidat_terbaik] = 1
    return kromosom, evaluasi_kromosom(masalah, kromosom)


def pilih_tiga_solusi(front_tujuan):
    """Pilih 3 solusi dari Front Pareto:
    - A: Cakupan terbesar
    - K: Kompromi (paling dekat ke titik ideal setelah normalisasi 0..1)
    - B: Rata-rata jarak terkecil"""
    rentang = front_tujuan.max(axis=0) - front_tujuan.min(axis=0)
    rentang[rentang == 0] = 1.0
    norm = (front_tujuan - front_tujuan.min(axis=0)) / rentang
    return {
        "cakupan_maks": int(np.argmin(front_tujuan[:, 0])),
        "kompromi": int(np.argmin(np.hypot(norm[:, 0], norm[:, 1]))),
        "jarak_min": int(np.argmin(front_tujuan[:, 1])),
    }


# %% [markdown]
# ## 6. Laporan Cakupan, Validasi Solusi & Eksperimen Utama

# %%
def buat_laporan_cakupan(data, kromosom, kunci_solusi, tag, label, radius_km):
    """Cetak dan simpan CSV rincian desa terlayani dan beban tiap puskesmas."""
    mask_aktif = buat_mask_puskesmas_aktif(data, kromosom)
    cakupan, jarak_eff, pelayan = alokasikan_desa(data, mask_aktif, data["d_eff"], radius_km)

    df = data["df"]
    terlayani = pelayan >= 0
    jenis = np.where(data["ada_fasilitas"], "lama", "baru")
    ids = df["id"].to_numpy()
    nama = df["nama"].to_numpy()
    kecamatan = df["kecamatan"].to_numpy()

    tabel_desa = df[["id", "nama", "kecamatan"]].copy()
    tabel_desa["populasi"] = data["populasi"]
    tabel_desa["terlayani"] = np.where(terlayani, "ya", "tidak")
    tabel_desa["puskesmas_id"] = np.where(terlayani, ids[pelayan], "")
    tabel_desa["puskesmas"] = np.where(terlayani, nama[pelayan], "-")
    tabel_desa["jenis_puskesmas"] = np.where(terlayani, jenis[pelayan], "-")
    tabel_desa["jarak_eff_km"] = [
        round(float(data["d_eff"][i, j]), 2) if j >= 0 else np.nan for i, j in enumerate(pelayan)
    ]
    tabel_desa.to_csv(FOLDER_OUTPUT / f"desa_cakupan_{kunci_solusi}_S{radius_km:g}km.csv", index=False)

    print(
        f"\n--- Solusi {tag} ({label.lower()}), S = {radius_km:g} km: "
        f"cakupan={cakupan:,.0f} ({cakupan / data['total_pop']:.1%}), jarak={jarak_eff:.2f} km ---"
    )
    print(
        f"Desa terlayani: {int(terlayani.sum())}/{data['n_desa']} "
        f"({data['populasi'][terlayani].sum() / data['total_pop']:.1%} penduduk) "
        f"| puskesmas baru: {int(kromosom.sum())}"
    )

    daftar_puskesmas = []
    for j in np.flatnonzero(mask_aktif):
        desa_milik = np.flatnonzero(pelayan == j)
        daftar_puskesmas.append({
            "puskesmas_id": ids[j],
            "puskesmas": nama[j],
            "kecamatan": kecamatan[j],
            "jenis": jenis[j],
            "jumlah_desa": len(desa_milik),
            "penduduk": data["populasi"][desa_milik].sum(),
            "desa_dilayani": ", ".join(nama[desa_milik]),
        })
        print(
            f"  {nama[j]} [Kec. {kecamatan[j]}] ({jenis[j]}): {len(desa_milik)} desa, "
            f"{data['populasi'][desa_milik].sum():,.0f} jiwa -> {', '.join(nama[desa_milik])}"
        )
    pd.DataFrame(daftar_puskesmas).to_csv(
        FOLDER_OUTPUT / f"puskesmas_{kunci_solusi}_S{radius_km:g}km.csv", index=False
    )

    belum_terlayani = np.flatnonzero(~terlayani)
    tanda_lanjut = " ..." if len(belum_terlayani) > 30 else ""
    print(f"  Tidak terlayani ({len(belum_terlayani)} desa): {', '.join(nama[belum_terlayani][:30])}{tanda_lanjut}")


def plot_evolusi_10_generasi(data, radius_km, jejak_generasi, catatan_hv):
    """Plot pergeseran Front Pareto tiap 10 generasi & kurva Hypervolume."""
    snaps_10 = [baris for baris in jejak_generasi if baris[0] >= 10 and baris[0] % 10 == 0]
    if not snaps_10:
        snaps_10 = jejak_generasi[1:] if len(jejak_generasi) > 1 else jejak_generasi

    hv_akhir = catatan_hv[-1][1]
    hv_awal = catatan_hv[0][1]
    indeks_konvergen = len(snaps_10) - 1
    for idx in range(2, len(snaps_10)):
        gen_ini, _, _, hv_ini = snaps_10[idx]
        hv_prev1 = snaps_10[idx - 1][3]
        hv_prev2 = snaps_10[idx - 2][3]
        kenaikan_1 = abs(hv_ini - hv_prev1)
        kenaikan_2 = abs(hv_prev1 - hv_prev2)
        sudah_98pct = (hv_ini - hv_awal) >= 0.98 * max(hv_akhir - hv_awal, 1e-9)
        if gen_ini >= 70 and kenaikan_1 < 0.001 and kenaikan_2 < 0.001 and sudah_98pct:
            indeks_konvergen = idx
            break

    ditampilkan = snaps_10[:indeks_konvergen + 1]
    gen_konvergen = ditampilkan[-1][0]
    front_akhir = jejak_generasi[-1][2]
    urut_akhir = np.argsort(front_akhir[:, 1])
    akhir_x = front_akhir[urut_akhir, 1]
    akhir_y = -front_akhir[urut_akhir, 0] / data["total_pop"] * 100.0

    semua_x = np.concatenate([r[1][:, 1] for r in ditampilkan] + [akhir_x])
    semua_y = np.concatenate([-r[1][:, 0] / data["total_pop"] * 100.0 for r in ditampilkan] + [akhir_y])
    pad_x = max(0.03, 0.05 * (semua_x.max() - semua_x.min()))
    pad_y = max(1.0, 0.06 * (semua_y.max() - semua_y.min()))
    xlim = (semua_x.min() - pad_x, semua_x.max() + pad_x)
    ylim = (semua_y.min() - pad_y, min(101.5, semua_y.max() + pad_y))

    n_panel = len(ditampilkan) + 1
    kolom = 4 if n_panel > 9 else 3
    baris = int(np.ceil(n_panel / kolom))
    fig, axes = plt.subplots(baris, kolom, figsize=(4.3 * kolom, 3.6 * baris))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, (g, f_semua, fp, hv) in enumerate(ditampilkan):
        ax = axes_flat[idx]
        ax.scatter(
            f_semua[:, 1], -f_semua[:, 0] / data["total_pop"] * 100.0,
            s=12, c="#60a5fa", alpha=0.55, label="Populasi" if idx == 0 else None,
        )
        ax.plot(akhir_x, akhir_y, "--", c="#9ca3af", lw=1.2, label="Front akhir" if idx == 0 else None)

        urut = np.argsort(fp[:, 1])
        ax.plot(
            fp[urut, 1], -fp[urut, 0] / data["total_pop"] * 100.0,
            "-o", c="#dc2626", lw=1.7, markersize=3.2, label="Front Gen ini" if idx == 0 else None,
        )

        cakupan_maks = (-fp[:, 0]).max() / data["total_pop"] * 100.0
        tanda_conv = " [Konvergen]" if g == gen_konvergen else ""
        ax.set_title(
            f"Gen {g}{tanda_conv}\nHV={hv:.4f} | Cakupan Maks={cakupan_maks:.1f}%",
            fontsize=9.5, fontweight="bold",
            color="#15803d" if g == gen_konvergen else "#111827",
        )
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.grid(alpha=0.25)
        if idx % kolom == 0:
            ax.set_ylabel("Cakupan (%)")
        if idx >= len(ditampilkan) - kolom:
            ax.set_xlabel("Jarak efektif (km)")
        if idx == 0:
            ax.legend(loc="lower right", fontsize=7.5)

    # Panel terakhir: Kurva Konvergensi Hypervolume
    ax_hv = axes_flat[len(ditampilkan)]
    gens = np.array([row[0] for row in catatan_hv])
    hvs = np.array([row[1] for row in catatan_hv])
    snap_g = [r[0] for r in ditampilkan]
    ax_hv.plot(gens, hvs, color="#1d4ed8", lw=2, label="Hypervolume (HV)")
    ax_hv.scatter(snap_g, [hvs[g] for g in snap_g], color="#dc2626", s=32, zorder=5, label="Kelipatan 10")
    ax_hv.axvline(gen_konvergen, color="#15803d", ls="--", lw=1.4, label=f"Konvergen (Gen {gen_konvergen})")
    ax_hv.set_title("Kurva Konvergensi Hypervolume", fontsize=9.5, fontweight="bold")
    ax_hv.set_xlabel("Generasi")
    ax_hv.set_ylabel("Hypervolume (HV)")
    ax_hv.grid(alpha=0.25)
    ax_hv.legend(loc="lower right", fontsize=7.5)

    for k in range(n_panel, len(axes_flat)):
        axes_flat[k].axis("off")

    fig.suptitle(
        f"Perkembangan Solusi Setiap 10 Generasi hingga Konvergen (S = {radius_km:g} km)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    simpan_gambar(fig, f"fig4_evolusi_10gen_S{radius_km:g}km.png")


def jalankan_eksperimen(data):
    """Jalankan eksperimen NSGA-II sebanyak N_RUN kali untuk tiap radius S = 3 km & 5 km."""
    kandidat = data["indeks_kandidat"]
    print(
        f"Desa={data['n_desa']} | existing={len(data['indeks_lama'])} | "
        f"kandidat={int((~data['ada_fasilitas']).sum())} (layak={len(kandidat)}) | K_MAX={K_MAX}",
        flush=True,
    )
    print(f"Total penduduk={data['total_pop']:,.0f}", flush=True)

    hasil_eksperimen = {}
    waktu_mulai = time.time()

    for radius_km in SKENARIO_RADIUS:
        masalah = siapkan_masalah_radius(data, radius_km)
        kromosom_kosong = np.zeros(masalah["n_gen"], dtype=np.int8)
        base_cakupan, base_jarak = evaluasi_kromosom(masalah, kromosom_kosong)

        print(f"\n===== S = {radius_km:g} km =====", flush=True)
        print(
            f"Existing saja: cakupan={base_cakupan:,.0f} ({base_cakupan / data['total_pop']:.1%}), "
            f"rata-rata jarak={base_jarak:.2f} km",
            flush=True,
        )

        kumpulan_front, daftar_hv = [], []
        run1_jejak, run1_hv_log, run1_gen, run1_hv = None, None, 0, 0.0

        for r in range(N_RUN):
            if r == 0:
                pop_r, _, gen_r, hv_r, run1_jejak, run1_hv_log = jalankan_satu_nsga2(
                    masalah, seed=r, simpan_jejak=True, label_log="Run 01"
                )
                run1_gen, run1_hv = gen_r, hv_r
            else:
                pop_r, _, gen_r, hv_r, _, _ = jalankan_satu_nsga2(masalah, seed=r)

            kumpulan_front.append(pop_r)
            daftar_hv.append(hv_r)
            print(f"Run {r + 1:02d}: |front|={len(pop_r):3d}  HV={hv_r:.4f}  generasi={gen_r}", flush=True)

        print(
            f"Hypervolume: mean={np.mean(daftar_hv):.4f} ± {np.std(daftar_hv):.4f} "
            f"| max={np.max(daftar_hv):.4f}",
            flush=True,
        )

        # Gabungkan front dari semua run untuk membentuk Front Pareto akhir
        pop_gabung = np.unique(np.vstack(kumpulan_front), axis=0)
        f_gabung = hitung_matriks_tujuan(masalah, pop_gabung)
        ambil_front1 = np.flatnonzero(non_dominated_sort(f_gabung) == 0)
        pop_final, f_final = pop_gabung[ambil_front1], f_gabung[ambil_front1]

        urut_cakupan = np.argsort(f_final[:, 0])  # cakupan terbesar paling atas
        pop_final, f_final = pop_final[urut_cakupan], f_final[urut_cakupan]

        pilihan = pilih_tiga_solusi(f_final)
        semua_dievaluasi = np.array(list(masalah["cache"].values()), dtype=float)

        hasil_eksperimen[radius_km] = {
            "P": pop_final,
            "F": f_final,
            "picks": pilihan,
            "hvs": np.array(daftar_hv),
            "base": (base_cakupan, base_jarak),
            "explored": semua_dievaluasi,
            "run1": (run1_jejak, run1_hv_log, run1_gen, run1_hv),
        }

        greedy_chrom, (greedy_cov, greedy_dist) = algoritma_greedy(masalah)
        print(
            f"Greedy (maks. cakupan): cakupan={greedy_cov:,.0f} ({greedy_cov / data['total_pop']:.1%}), "
            f"jarak={greedy_dist:.2f} km, baru={int(greedy_chrom.sum())}",
            flush=True,
        )
        print(
            f"Front Pareto akhir: {len(pop_final)} solusi | "
            f"cakupan maks GA={-f_final[:, 0].min():,.0f}",
            flush=True,
        )

        ringkasan = pd.DataFrame({
            "solusi": np.arange(1, len(pop_final) + 1),
            "puskesmas_baru": pop_final.sum(axis=1),
            "cakupan": -f_final[:, 0],
            "cakupan_%": -f_final[:, 0] / data["total_pop"] * 100.0,
            "jarak_eff_km": f_final[:, 1],
            "biaya": pop_final.sum(axis=1) * BIAYA_SATU_PUSKESMAS,
        })
        print(ringkasan.iloc[::max(1, len(ringkasan) // 10)].round(2).to_string(index=False), flush=True)
        ringkasan.to_csv(FOLDER_OUTPUT / f"percobaan3_pareto_S{radius_km:g}km.csv", index=False)

        for kunci, tag, label, _ in INFO_SOLUSI:
            buat_laporan_cakupan(data, pop_final[pilihan[kunci]], kunci, tag, label, radius_km)

        print(f"S={radius_km:g} km (Run 01) selesai di generasi {run1_gen} | HV akhir={run1_hv:.4f}", flush=True)
        plot_evolusi_10_generasi(data, radius_km, run1_jejak, run1_hv_log)

    durasi = time.time() - waktu_mulai
    print(f"\nTotal waktu eksekusi {len(SKENARIO_RADIUS)} x {N_RUN} run: {durasi:.1f} detik\n", flush=True)
    return hasil_eksperimen


def validasi_semua_solusi(data, hasil_eksperimen):
    """Audit kelayakan anggaran, lereng, radius, konsistensi objektif, dan non-dominasi."""
    print("===== UJI VALIDASI SETIAP SOLUSI =====", flush=True)
    baris_audit = []
    semua_lulus = True
    kandidat = data["indeks_kandidat"]

    for radius_km in SKENARIO_RADIUS:
        res = hasil_eksperimen[radius_km]
        P, F, picks = res["P"], res["F"], res["picks"]
        base_cakupan, base_jarak = res["base"]

        for kunci, tag, label, _ in INFO_SOLUSI:
            idx = picks[kunci]
            krom = P[idx]
            mask_aktif = buat_mask_puskesmas_aktif(data, krom)
            cakupan, jarak_eff, pelayan = alokasikan_desa(data, mask_aktif, data["d_eff"], radius_km)

            # 1. Cek anggaran & batas jumlah puskesmas baru
            jml_baru = int(krom.sum())
            biaya = jml_baru * BIAYA_SATU_PUSKESMAS
            ok_anggaran = (1 <= jml_baru <= K_MAX) and (biaya <= ANGGARAN_TOTAL)

            # 2. Cek kelayakan lereng semua puskesmas baru
            lokasi_baru = kandidat[krom == 1]
            lereng_maks = float(data["lereng_deg"][lokasi_baru].max()) if len(lokasi_baru) else 0.0
            ok_lereng = lereng_maks <= BATAS_LERENG_DEG

            # Statistik beban penduduk per puskesmas aktif (informasi saja, tanpa batas kapasitas)
            puskesmas_buka = np.flatnonzero(mask_aktif)
            beban = np.array([data["populasi"][pelayan == j].sum() for j in puskesmas_buka], dtype=float)
            beban_maks = float(beban.max()) if len(beban) else 0.0

            # 3. Cek radius efektif D_eff <= S
            desa_terlayani = np.flatnonzero(pelayan >= 0)
            deff_maks = float(data["d_eff"][desa_terlayani, pelayan[desa_terlayani]].max()) if len(desa_terlayani) else 0.0
            ok_radius = deff_maks <= radius_km + 1e-9

            # 4. Cek konsistensi dengan nilai Front Pareto
            ok_objektif = (abs(cakupan - float(-F[idx, 0])) < 1e-6) and (abs(jarak_eff - float(F[idx, 1])) < 1e-6)

            # 5. Cek non-dominasi di Front Pareto & lebih baik dari baseline Existing
            le_semua = (F[:, 0] <= F[idx, 0] + 1e-9) & (F[:, 1] <= F[idx, 1] + 1e-9)
            lt_satu = (F[:, 0] < F[idx, 0] - 1e-9) | (F[:, 1] < F[idx, 1] - 1e-9)
            jml_pendominasi = int((le_semua & lt_satu).sum())
            unggul_baseline = (cakupan > base_cakupan) or (jarak_eff < base_jarak)
            ok_pareto = (jml_pendominasi == 0) and unggul_baseline

            lulus = ok_anggaran and ok_lereng and ok_radius and ok_objektif and ok_pareto
            semua_lulus = semua_lulus and lulus
            status = "PASS" if lulus else "FAIL"

            print(
                f"[{status}] S={radius_km:g} km | {tag} ({label:13s}): "
                f"baru={jml_baru}/{K_MAX}, lereng_maks={lereng_maks:.2f}°<={BATAS_LERENG_DEG:g}°, "
                f"beban_maks={beban_maks:,.0f} jiwa, "
                f"d_eff_maks={deff_maks:.2f}<={radius_km:g} km, "
                f"cakupan={cakupan / data['total_pop']:.1%}, jarak_eff={jarak_eff:.2f} km",
                flush=True,
            )

            baris_audit.append({
                "S (km)": int(radius_km),
                "Solusi": f"{tag} ({label})",
                "Status": status,
                "Puskesmas Baru": jml_baru,
                "Biaya (Miliar)": round(biaya / 1e9, 2),
                "Lereng Maks Baru (°)": round(lereng_maks, 2),
                "Beban Maks (jiwa)": int(beban_maks),
                "Jarak Eff Maks Terlayani (km)": round(deff_maks, 2),
                "Desa Terlayani": int(len(desa_terlayani)),
                "Cakupan (%)": round(cakupan / data["total_pop"] * 100.0, 2),
                "Jarak Eff Rata2 (km)": round(jarak_eff, 2),
                "Cek Anggaran": ok_anggaran,
                "Cek Lereng": ok_lereng,
                "Cek Radius": ok_radius,
                "Cek Objektif": ok_objektif,
                "Cek Non-Dominasi": ok_pareto,
            })

    df_audit = pd.DataFrame(baris_audit)
    df_audit.to_csv(FOLDER_OUTPUT / "uji_setiap_solusi.csv", index=False)
    print(
        f"Hasil uji keseluruhan: {'SEMUA SOLUSI LULUS (PASS)' if semua_lulus else 'ADA YANG GAGAL'}\n",
        flush=True,
    )
    return df_audit


# %% [markdown]
# ## 7. Perbandingan Model Datar & Visualisasi Lengkap

# %%
def evaluasi_silang_model_datar(data, hasil_eksperimen):
    """Uji solusi model datar (Percobaan 1) pada medan topografi riil (D_eff) sebagai pembanding."""
    baris, titik_datar = [], {}
    for radius_km in SKENARIO_RADIUS:
        s_int = int(radius_km)
        res = hasil_eksperimen[radius_km]
        for kunci, tag, label, _ in INFO_SOLUSI:
            path_datar = FOLDER_DATA / f"puskesmas_{kunci}_S{s_int}km.csv"
            if not path_datar.exists():
                print(f"Info: {path_datar.name} tidak ditemukan -> perbandingan model datar dilewati.")
                return None, {}

            pc = pd.read_csv(path_datar, dtype={"puskesmas_id": str})
            id_baru_datar = set(pc.loc[pc["jenis"] == "baru", "puskesmas_id"])
            is_baru_datar = data["df"]["id"].isin(id_baru_datar).to_numpy()
            mask_datar = data["mask_lama"] | is_baru_datar

            cov_datar_datar, _, _ = alokasikan_desa(data, mask_datar, data["d_datar"], radius_km)
            cov_datar_riil, d_datar_riil, _ = alokasikan_desa(data, mask_datar, data["d_eff"], radius_km)
            jml_curam = int((is_baru_datar & (data["lereng_deg"] > BATAS_LERENG_DEG)).sum())

            krom_topo = res["P"][res["picks"][kunci]]
            cov_topo, d_topo, _ = alokasikan_desa(
                data, buat_mask_puskesmas_aktif(data, krom_topo), data["d_eff"], radius_km
            )

            titik_datar[(radius_km, kunci)] = (d_datar_riil, cov_datar_riil / data["total_pop"] * 100.0)
            baris.append({
                "S (km)": s_int,
                "Solusi": f"{tag} ({label})",
                "Datar: Cakupan (%)": round(cov_datar_datar / data["total_pop"] * 100.0, 2),
                "Datar di Medan Riil: Cakupan (%)": round(cov_datar_riil / data["total_pop"] * 100.0, 2),
                "Datar di Medan Riil: Jarak Eff (km)": round(d_datar_riil, 2),
                f"Lokasi Datar >{BATAS_LERENG_DEG:g}°": jml_curam,
                "Topo (Percobaan 3): Cakupan (%)": round(cov_topo / data["total_pop"] * 100.0, 2),
                "Topo (Percobaan 3): Jarak Eff (km)": round(d_topo, 2),
            })

    df_banding = pd.DataFrame(baris)
    df_banding.to_csv(FOLDER_OUTPUT / "perbandingan_datar_vs_topografi.csv", index=False)
    print("Perbandingan model datar vs topografi:")
    print(df_banding.to_string(index=False), "\n")
    return df_banding, titik_datar


def plot_ringkasan_topografi(data):
    """Gambar 1: Peta elevasi, peta kemiringan lereng, dan histogram faktor jarak Tobler."""
    lama = data["ada_fasilitas"]
    curam = (~data["ada_fasilitas"]) & (data["lereng_deg"] > BATAS_LERENG_DEG)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    data["gdf"].plot(
        column="elevasi_mdpl", cmap="terrain", legend=True, ax=axes[0],
        edgecolor="white", linewidth=0.35,
        legend_kwds={"label": "Elevasi (mdpl)", "shrink": 0.75},
    )
    axes[0].scatter(
        data["lon"][lama], data["lat"][lama],
        marker="s", s=45, c="black", edgecolor="white", lw=0.6, label="Puskesmas lama",
    )
    axes[0].set_title("Elevasi Desa Kab. Nias (mdpl)", fontweight="bold")
    axes[0].legend(loc="lower left", fontsize=8)

    data["gdf"].plot(
        column="slope_deg", cmap="YlOrRd", legend=True, ax=axes[1],
        edgecolor="white", linewidth=0.35,
        legend_kwds={"label": "Kemiringan Lereng (°)", "shrink": 0.75},
    )
    axes[1].scatter(
        data["lon"][curam], data["lat"][curam],
        marker="x", s=38, c="#111827", lw=1.2,
        label=f"Curam >{BATAS_LERENG_DEG:g}° ({curam.sum()} desa)",
    )
    axes[1].set_title("Kemiringan Lereng & Kandidat Tereliminasi", fontweight="bold")
    axes[1].legend(loc="lower left", fontsize=8)

    for ax in axes[:2]:
        ax.set_xticks([])
        ax.set_yticks([])

    rasio = data["rasio_jarak"]
    axes[2].hist(rasio, bins=30, color="#0284c7", edgecolor="white", alpha=0.85)
    axes[2].axvline(np.median(rasio), color="#dc2626", ls="--", lw=1.6, label=f"Median = {np.median(rasio):.3f}x")
    axes[2].axvline(rasio.mean(), color="#eab308", ls="-.", lw=1.6, label=f"Rata-rata = {rasio.mean():.3f}x")
    axes[2].set_title(r"Distribusi Penalti Jarak Efektif ($D_{\mathrm{eff}} / D_{\mathrm{flat}}$)", fontweight="bold")
    axes[2].set_xlabel("Faktor Pengali Jarak (x)")
    axes[2].set_ylabel("Jumlah Pasangan Desa")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8.5)

    fig.tight_layout()
    simpan_gambar(fig, "fig1_elevasi_lereng_rasio.png")


def plot_front_pareto(data, hasil_eksperimen, max_pts=30_000):
    """Gambar 2: Awan solusi yang dieksplorasi, Front Pareto akhir, dan posisi solusi A, K, B."""
    fig, axes = plt.subplots(1, len(SKENARIO_RADIUS), figsize=(6.8 * len(SKENARIO_RADIUS), 4.9), squeeze=False)
    label_panel = ["a)", "b)", "c)"]

    for idx_panel, (ax, radius_km) in enumerate(zip(axes[0], SKENARIO_RADIUS)):
        res = hasil_eksperimen[radius_km]
        explored = res["explored"]
        if len(explored) > max_pts:
            pilih = np.random.default_rng(0).choice(len(explored), max_pts, replace=False)
            explored = explored[pilih]

        ax.scatter(
            explored[:, 1], explored[:, 0] / data["total_pop"] * 100.0,
            s=5, c="#3b4992", alpha=0.55, edgecolors="none",
            label="Solutions", rasterized=True, zorder=2,
        )

        f = res["F"]
        urut = np.argsort(f[:, 1])
        ax.plot(
            f[urut, 1], -f[urut, 0] / data["total_pop"] * 100.0,
            "--", c="#b91c1c", lw=1.8, label="Pareto front", zorder=3,
        )

        for kunci, tag, label, warna in INFO_SOLUSI:
            idx = res["picks"][kunci]
            x, y = f[idx, 1], -f[idx, 0] / data["total_pop"] * 100.0
            ax.axvline(x, ls="--", c="#9ca3af", lw=0.9, zorder=1)
            ax.scatter(
                x, y, s=75, c=warna, edgecolors="black", linewidths=0.8, zorder=5,
                label=f"{tag}: {label} ({y:.1f}%, {x:.2f} km)",
            )
            ax.annotate(
                tag, (x, y), textcoords="offset points", xytext=(-13, 5),
                fontweight="bold", fontsize=10,
                color=warna if warna != "#eab308" else "#a16207", zorder=6,
            )

        ax.text(
            -0.02, 1.08, label_panel[idx_panel], transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top", ha="right",
            bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="#4b5563", lw=0.9),
        )
        ax.text(
            0.03, 0.95, f"S = {radius_km:g} km", transform=ax.transAxes,
            fontsize=10.5, fontweight="bold", va="top", ha="left",
            bbox=dict(boxstyle="square,pad=0.35", fc="white", ec="#4b5563", lw=0.9),
        )

        ax.set_title("Plot of Pareto-optimal solutions", fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel(r"$f_{\mathrm{jarak\_eff}}$ [km]", fontsize=10.5)
        ax.set_ylabel(r"$f_{\mathrm{cakupan}}$ [%]", fontsize=10.5)
        ax.grid(alpha=0.25)
        ax.legend(
            loc="lower right", fontsize=7.6, frameon=True,
            facecolor="white", edgecolor="#9ca3af", framealpha=0.94,
        )

    fig.tight_layout()
    simpan_gambar(fig, "fig2_pareto_referensi.png")


def plot_perbandingan_pareto(data, hasil_eksperimen, titik_datar):
    """Gambar 2b: Bandingkan Front Pareto model datar vs model topografi."""
    fig, axes = plt.subplots(1, len(SKENARIO_RADIUS), figsize=(6.75 * len(SKENARIO_RADIUS), 5), squeeze=False)
    for ax, radius_km in zip(axes[0], SKENARIO_RADIUS):
        s_int = int(radius_km)
        pf_topo = pd.read_csv(FOLDER_OUTPUT / f"percobaan3_pareto_S{s_int}km.csv").sort_values("jarak_eff_km")
        path_flat = FOLDER_DATA / f"pareto_S{s_int}km.csv"
        if path_flat.exists():
            pf_flat = pd.read_csv(path_flat).sort_values("jarak_rata2_km")
            ax.plot(
                pf_flat["jarak_rata2_km"], pf_flat["cakupan_%"], "--", c="#64748b", lw=1.6,
                label="Front Pareto Datar (evaluasi Haversine)",
            )
        ax.plot(
            pf_topo["jarak_eff_km"], pf_topo["cakupan_%"], "-", c="#0284c7", lw=2.2,
            label="Front Pareto Percobaan 3 (evaluasi Topografi)",
        )

        res = hasil_eksperimen[radius_km]
        for kunci, tag, _, warna in INFO_SOLUSI:
            idx = res["picks"][kunci]
            xt, yt = res["F"][idx, 1], -res["F"][idx, 0] / data["total_pop"] * 100.0
            ax.scatter(
                xt, yt, s=95, c=warna, edgecolors="k", zorder=5,
                label=f"Topo {tag}: {yt:.1f}%, {xt:.2f} km",
            )
            ax.annotate(f"{tag}'", (xt, yt), textcoords="offset points", xytext=(-13, 5), fontweight="bold", fontsize=9)
            if (radius_km, kunci) in titik_datar:
                d_ft, cov_ft = titik_datar[(radius_km, kunci)]
                ax.scatter(d_ft, cov_ft, marker="X", s=75, c=warna, edgecolors="k", alpha=0.8, zorder=4)

        if titik_datar:
            ax.scatter(
                [], [], marker="X", c="gray", edgecolors="k", s=70,
                label="Solusi Datar (A,K,B) diuji di medan riil",
            )
        ax.set_title(f"Perbandingan Front Pareto: Datar vs Topografi (S = {s_int} km)", fontweight="bold")
        ax.set_xlabel("Rata-rata jarak / jarak efektif (km)  [minimalkan]")
        ax.set_ylabel("Cakupan penduduk (%)  [maksimalkan]")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=7.5)

    fig.tight_layout()
    simpan_gambar(fig, "fig2b_perbandingan_pareto.png")


def plot_peta_alokasi(data, hasil_eksperimen):
    """Gambar 3: Peta wilayah layanan tiap puskesmas untuk solusi A, K, B pada S = 3 km & 5 km."""
    palet = (
        [to_hex(c) for i, c in enumerate(plt.get_cmap("tab20").colors) if i not in (14, 15)]
        + [to_hex(c) for c in plt.get_cmap("Dark2").colors]
    )
    curam = (~data["ada_fasilitas"]) & (data["lereng_deg"] > BATAS_LERENG_DEG)
    lama = data["indeks_lama"]
    kandidat = data["indeks_kandidat"]

    fig, axes = plt.subplots(len(SKENARIO_RADIUS), 3, figsize=(17, 5.75 * len(SKENARIO_RADIUS)), squeeze=False)
    for baris_idx, radius_km in enumerate(SKENARIO_RADIUS):
        res = hasil_eksperimen[radius_km]
        for kolom_idx, (kunci, tag, label, _) in enumerate(INFO_SOLUSI):
            ax = axes[baris_idx, kolom_idx]
            krom = res["P"][res["picks"][kunci]]
            mask_aktif = buat_mask_puskesmas_aktif(data, krom)
            cakupan, jarak_eff, pelayan = alokasikan_desa(data, mask_aktif, data["d_eff"], radius_km)

            indeks_buka = np.flatnonzero(mask_aktif)
            warna_puskesmas = {j: palet[k % len(palet)] for k, j in enumerate(indeks_buka)}

            g = data["gdf"].copy()
            g["pelayan"] = pelayan
            g.plot(
                ax=ax,
                color=[warna_puskesmas[j] if j >= 0 else "#e5e7eb" for j in pelayan],
                edgecolor="white", linewidth=0.35, alpha=0.88,
            )

            for j in indeks_buka:
                ax.add_patch(Ellipse(
                    (data["lon"][j], data["lat"][j]),
                    2.0 * radius_km / (111.0 * np.cos(np.radians(data["lat"][j]))),
                    2.0 * radius_km / 111.0,
                    facecolor=warna_puskesmas[j], edgecolor=warna_puskesmas[j],
                    alpha=0.09, linewidth=0.8,
                ))

            ax.scatter(data["lon"][curam], data["lat"][curam], marker="x", s=22, c="#4b5563", lw=0.8, zorder=4)
            ax.scatter(
                data["lon"][lama], data["lat"][lama],
                marker="s", s=55, c="black", edgecolor="white", lw=0.6, zorder=5,
            )
            lokasi_baru = kandidat[krom == 1]
            ax.scatter(
                data["lon"][lokasi_baru], data["lat"][lokasi_baru],
                marker="*", s=165, c="red", edgecolor="black", lw=0.6, zorder=6,
            )

            ax.set_title(
                f"Topografi S = {radius_km:g} km | Solusi {tag} ({label})\n"
                f"Cakupan {cakupan / data['total_pop']:.1%} ({int((pelayan >= 0).sum())}/{data['n_desa']} desa) "
                f"| Jarak Eff {jarak_eff:.2f} km",
                fontsize=10, fontweight="bold",
            )
            ax.set_xticks([])
            ax.set_yticks([])

    legenda = [
        Patch(facecolor="#93c5fd", edgecolor="white", label="Desa terlayani (warna = puskesmas)"),
        Patch(facecolor="#e5e7eb", edgecolor="#9ca3af", label="Desa tidak terlayani (luar radius S efektif)"),
        Line2D([0], [0], marker="x", color="w", markeredgecolor="#4b5563", markersize=6,
               label=f"Desa curam >{BATAS_LERENG_DEG:g}° (dihindari)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="black", markersize=8,
               label=f"Puskesmas lama ({len(lama)})"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="red", markeredgecolor="black",
               markersize=12, label=f"Puskesmas baru layak lereng (maks {K_MAX})"),
    ]
    fig.legend(handles=legenda, loc="lower center", ncol=5, fontsize=9, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Percobaan 3: Peta Alokasi Puskesmas dengan Pertimbangan Topografi & Kelayakan Lereng",
        fontsize=14, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    simpan_gambar(fig, "fig3_peta_alokasi.png")


def ekspor_tabel_kompromi(data, hasil_eksperimen):
    """Simpan daftar lokasi puskesmas baru terpilih untuk Solusi Kompromi (K)."""
    baris = []
    kandidat = data["indeks_kandidat"]
    for radius_km in SKENARIO_RADIUS:
        res = hasil_eksperimen[radius_km]
        krom_k = res["P"][res["picks"]["kompromi"]]
        mask_aktif = buat_mask_puskesmas_aktif(data, krom_k)
        _, _, pelayan = alokasikan_desa(data, mask_aktif, data["d_eff"], radius_km)
        for j in kandidat[krom_k == 1]:
            desa_milik = np.flatnonzero(pelayan == j)
            baris.append({
                "S (km)": int(radius_km),
                "Puskesmas Baru": data["df"].iloc[j]["nama"],
                "Kecamatan": data["df"].iloc[j]["kecamatan"],
                "Elevasi (mdpl)": float(data["elevasi"][j]),
                "Lereng (°)": round(float(data["lereng_deg"][j]), 2),
                "Desa Dilayani": len(desa_milik),
                "Penduduk Dilayani": int(data["populasi"][desa_milik].sum()),
            })

    tabel = (
        pd.DataFrame(baris)
        .sort_values(["S (km)", "Penduduk Dilayani"], ascending=[True, False])
        .reset_index(drop=True)
    )
    tabel.to_csv(FOLDER_OUTPUT / "puskesmas_baru_kompromi.csv", index=False)
    print("Daftar puskesmas baru (Solusi Kompromi):")
    print(tabel.to_string(index=False), "\n")


# %% [markdown]
# ## 8. Jalankan Seluruh Alur Percobaan 3

# %%
def main():
    mulai_log()
    try:
        data, raw_dem = muat_data_dan_topografi()
        hitung_jarak_efektif(data, raw_dem)
        plot_ringkasan_topografi(data)

        hasil_eksperimen = jalankan_eksperimen(data)

        validasi_semua_solusi(data, hasil_eksperimen)
        _, titik_datar = evaluasi_silang_model_datar(data, hasil_eksperimen)

        plot_front_pareto(data, hasil_eksperimen)
        plot_perbandingan_pareto(data, hasil_eksperimen, titik_datar)
        plot_peta_alokasi(data, hasil_eksperimen)
        ekspor_tabel_kompromi(data, hasil_eksperimen)

        print(f"Seluruh hasil & log tersimpan di folder: {FOLDER_OUTPUT.resolve()}")
    finally:
        hentikan_log()


if __name__ == "__main__":
    main()
