#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

if "--show" not in sys.argv:          
    matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy.interpolate import RegularGridInterpolator

try:                                   # MILP (HiGHS) opsional: scipy >= 1.9
    from scipy import sparse
    from scipy.optimize import Bounds, LinearConstraint, milp
    HAVE_MILP = True
except Exception:                      # pragma: no cover
    HAVE_MILP = False


KODE_KABUPATEN = "12.04"          # Kab. Nias
RADII = (3.0, 5.0)                # radius jangkauan S (km)
EARTH_RADIUS_KM = 6371.0

# --- model & anggaran ---
COST = 4e9                        # biaya membangun satu puskesmas (Rp)
BUDGET = 50e9                     # anggaran (Rp)
K_MAX = int(BUDGET // COST)       # maksimum puskesmas baru
MAX_SLOPE_DEG = 12.0              # lereng maksimum kandidat layak bangun (~21%)

# --- jarak efektif ---
N_SEG = 10                        # jumlah segmen profil elevasi per pasangan desa
SEG_LEN_M = None                  # mis. 100 -> langkah profil maks. 100 m (min. N_SEG segmen)

# --- NSGA-II ---
POP_SIZE, MAX_GEN, PATIENCE = 100, 200, 30
P_CROSS, P_SWAP = 0.8, 0.3
SP, HV_EPS = 1.7, 1e-6            # tekanan seleksi linear ranking; ambang kenaikan hypervolume
N_RUN_DEFAULT = 30

# --- visualisasi ---
EVOL_PLOT_STEP = 10                        # grafik evolusi front: tampilkan gen 1 dan kelipatan ini (CSV: semua gen)
MAX_CLOUD_PTS = 40_000                     # maks. titik "semua solusi" pada scatter Pareto
MAX_STORE = 300_000                        # maks. solusi unik yang disimpan untuk awan scatter

# (kunci, tag, label, warna) solusi yang ditampilkan dari front Pareto
SCENARIOS = (
    ("cakupan_maks", "A", "Cakupan Maks", "#d62728"),
    ("kompromi", "K", "Kompromi", "#eab308"),
    ("jarak_min", "B", "Jarak Minimal", "#16a34a"),
)

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.edgecolor"] = "#cccccc"

@dataclass
class Villages:
    df: pd.DataFrame
    lat: np.ndarray
    lon: np.ndarray
    pop: np.ndarray
    exists: np.ndarray            # bool: desa sudah punya puskesmas

    @property
    def n(self) -> int:
        return len(self.df)

    @property
    def total_pop(self) -> float:
        return float(self.pop.sum())


@dataclass
class Terrain:
    elev: np.ndarray              # mdpl
    slope_deg: np.ndarray
    slope_pct: np.ndarray


def parse_coord(s, n_int: int) -> float:
    """'1.231.759' -> 1.231759 ; '97.511.608' -> 97.511608 (titik = pemisah ribuan)."""
    d = str(s).replace(".", "").replace(",", "").strip()
    return float(d[:n_int] + "." + d[n_int:])


def load_villages(csv_path: Path) -> Villages:
    df = pd.read_csv(csv_path, dtype=str)
    return Villages(
        df=df,
        lat=df["lat"].apply(lambda s: parse_coord(s, 1)).to_numpy(),
        lon=df["lon"].apply(lambda s: parse_coord(s, 2)).to_numpy(),
        pop=df["populasi"].astype(float).to_numpy(),
        exists=df["ada_fasilitas"].astype(int).to_numpy() == 1,
    )


def haversine_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Jarak garis lurus antar-desa (km)."""
    la, lo = np.radians(lat), np.radians(lon)
    dla, dlo = la[:, None] - la[None], lo[:, None] - lo[None]
    h = np.sin(dla / 2) ** 2 + np.cos(la)[:, None] * np.cos(la)[None] * np.sin(dlo / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def load_terrain(raw, n_village: int) -> Terrain:
    """Elevasi & lereng tiap desa dari 5 titik DEM: [pusat, utara, selatan, timur, barat] (+-100 m)."""
    v = raw["v_elev"].reshape(n_village, 5)
    dz_dy = (v[:, 1] - v[:, 2]) / 200.0
    dz_dx = (v[:, 3] - v[:, 4]) / 200.0
    grad = np.hypot(dz_dx, dz_dy)                       # tan(lereng)
    return Terrain(elev=v[:, 0], slope_deg=np.degrees(np.arctan(grad)), slope_pct=grad * 100.0)


def classify_terrain(slope_deg: np.ndarray) -> np.ndarray:
    return np.select(
        [slope_deg < 5.0, slope_deg <= MAX_SLOPE_DEG],
        ["Datar/Landai (<5°)", f"Bergelombang (5°-{MAX_SLOPE_DEG:g}°)"],
        default=f"Curam/Berbukit (>{MAX_SLOPE_DEG:g}°)",
    )


def load_geometry(path: Path, df: pd.DataFrame) -> gpd.GeoDataFrame:
    """Poligon desa Kab. Nias, URUTAN BARIS DISAMAKAN dengan data_desa.csv (via id = KODE_KD)."""
    g = gpd.read_file(path)
    g = g[g["KODE_KK"] == KODE_KABUPATEN].drop_duplicates("KODE_KD").set_index("KODE_KD")
    missing = sorted(set(df["id"]) - set(g.index))
    if missing:
        raise ValueError(f"{len(missing)} id di data_desa.csv tidak ada di GeoJSON (KODE_KD), "
                         f"contoh: {missing[:5]}")
    return g.loc[df["id"]].reset_index()

def tobler_factor(s: np.ndarray) -> np.ndarray:
    """Pengali jarak Tobler simetris (pergi-pulang); s = dh/dx = tan(lereng).

    Kecepatan Tobler W(s) = 6 exp(-3.5 |s + 0.05|) km/jam. Waktu per satuan jarak ~ 1/W(s).
    Dirata-rata untuk arah s dan -s, lalu dinormalisasi ke medan datar (s = 0) sehingga
    faktor >= 1 dan jarak efektif memakai satuan "km setara medan datar".
    """
    return 0.5 * (np.exp(3.5 * np.abs(s + 0.05)) + np.exp(3.5 * np.abs(-s + 0.05))) / np.exp(3.5 * 0.05)


def effective_distance_matrix(d_flat, lat, lon, elev, raw, max_km=max(RADII)):
    """D_eff (km) untuk pasangan desa dengan d_flat <= max_km; pasangan lain tetap d_flat.

    Pasangan > max_km tidak perlu dihitung: faktor >= 1 sehingga D_eff >= d_flat > max_km.
    Return: (D_eff, info) dengan info = {"ratios", "touch_outside", "pairs"}.
    """
    grid_lats, grid_lons, mask = raw["grid_lats"], raw["grid_lons"], raw["grid_mask"]
    z_grid = np.zeros(mask.shape, dtype=float)
    z_grid[mask] = raw["g_elev"]
    axes = (grid_lats, grid_lons)
    dem = RegularGridInterpolator(axes, z_grid, bounds_error=False, fill_value=None)
    in_mask = RegularGridInterpolator(axes, mask.astype(float), method="nearest",
                                      bounds_error=False, fill_value=0.0)

    d_eff = d_flat.copy()
    ii, jj = np.nonzero(np.triu(d_flat <= max_km, k=1))
    ratios, touch_outside, kept = [], [], []
    for i, j in zip(ii, jj):
        d_km = d_flat[i, j]
        if d_km <= 0:                                   # koordinat kembar: tidak ada profil
            continue
        n = N_SEG if SEG_LEN_M is None else max(N_SEG, int(np.ceil(d_km * 1000.0 / SEG_LEN_M)))
        ts = np.linspace(0, 1, n + 1)
        pts = np.column_stack([lat[i] * (1 - ts) + lat[j] * ts, lon[i] * (1 - ts) + lon[j] * ts])
        z = dem(pts)
        z[0], z[-1] = elev[i], elev[j]
        seg_m = d_km * 1000.0 / n
        deff = (seg_m * tobler_factor(np.diff(z) / seg_m)).sum() / 1000.0
        d_eff[i, j] = d_eff[j, i] = deff
        ratios.append(deff / d_km)
        touch_outside.append(bool((in_mask(pts) < 0.5).any()))
        kept.append((i, j))
    info = {"ratios": np.array(ratios), "touch_outside": np.array(touch_outside), "pairs": kept}
    return d_eff, info


def print_distance_report(d_flat, d_eff, info):
    r, out = info["ratios"], info["touch_outside"]
    iu = np.triu_indices_from(d_flat, k=1)
    print(f"Rasio D_eff / D_flat : min={r.min():.3f} | median={np.median(r):.3f} | "
          f"rata2={r.mean():.3f} | maks={r.max():.3f}  ({len(r)} pasangan <= {max(RADII):g} km)")
    for s in RADII:
        print(f"Pasangan unik <= {s:g} km : datar={(d_flat[iu] <= s).sum()} -> "
              f"topografi={(d_eff[iu] <= s).sum()}")
    print(f"Diagnostik DEM       : {out.sum()}/{len(out)} profil menyentuh sel di luar mask DEM"
          + (f" | median rasio di dalam={np.median(r[~out]):.3f}, menyentuh luar={np.median(r[out]):.3f}"
             if out.any() and (~out).any() else ""))


def print_initial_data_report(vil, df, cand_flat, cand_topo, d_flat, d_eff):
    """Cetak jumlah kandidat dan kondisi cakupan sebelum optimasi (11 puskesmas lama)."""
    print("\n" + "=" * 88)
    print("LAPORAN DATA AWAL, FILTER MEDAN, DAN CAKUPAN PUSKESMAS EKSISTING")
    print("=" * 88)
    n_awal = len(cand_flat)
    n_layak = len(cand_topo)
    print(f"Jumlah seluruh desa                         : {vil.n}")
    print(f"Jumlah puskesmas eksisting                  : {int(vil.exists.sum())}")
    print(f"Kandidat awal (desa tanpa puskesmas)        : {n_awal} desa")
    print(f"Kandidat awal pembanding                    : 159 desa")
    print(f"Selisih terhadap 159 kandidat               : {n_awal - 159:+d} desa")
    print(f"Kandidat layak setelah filter medan         : {n_layak} desa")
    print(f"Kandidat tereliminasi oleh filter medan     : {n_awal - n_layak} desa")
    print(f"Persentase kandidat yang tetap layak        : {n_layak / max(n_awal, 1) * 100:.2f}%")
    print(f"Kriteria medan                              : slope <= {MAX_SLOPE_DEG:g} derajat")

    eliminated = df.loc[(~vil.exists) & (~df["layak_kandidat"]),
                        ["id", "nama", "kecamatan", "slope_deg", "kelas_medan"]]
    print("\nDaftar kandidat yang dieliminasi:")
    print(eliminated.to_string(index=False) if len(eliminated) else "Tidak ada kandidat yang dieliminasi.")

    for model, dist in (("DATAR (Haversine)", d_flat), ("TOPOGRAFI (jarak efektif)", d_eff)):
        print("\n" + "-" * 88)
        print(f"CAKUPAN AWAL 11 PUSKESMAS EKSISTING — MODEL {model}")
        for radius in RADII:
            # candidates hanya dipakai untuk pemetaan gen; baseline membuka puskesmas eksisting saja.
            prob = Problem(dist, radius, vil, cand_topo)
            f1, f2, server = prob.assign(vil.exists.copy())
            served = server >= 0
            unserved = ~served
            pop_unserved = float(vil.pop[unserved].sum())
            pct_unserved = pop_unserved / vil.total_pop * 100 if vil.total_pop else 0.0
            print(f"\nRadius S = {radius:g} km")
            print(f"  f1 / penduduk terlayani     : {f1:,.0f} jiwa ({f1 / vil.total_pop * 100:.2f}%)")
            print(f"  f2 / jarak rata-rata        : {f2:.4f} km")
            print(f"  Desa terlayani              : {int(served.sum())} dari {vil.n} desa")
            print(f"  Desa belum terlayani        : {int(unserved.sum())} desa")
            print(f"  Penduduk belum terlayani    : {pop_unserved:,.0f} jiwa")
            print(f"  Persentase belum terlayani  : {pct_unserved:.2f}%")


def print_encoding(prob, chrom, vil, title="CONTOH ENCODING"):
    """Tampilkan kromosom biner dan hasil decoding gen yang bernilai 1."""
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)
    print("Arti gen: 1 = desa kandidat dipilih sebagai lokasi puskesmas baru; 0 = tidak dipilih.")
    print(f"Panjang kromosom             : {len(chrom)} gen")
    print(f"Jumlah kandidat pada model   : {prob.n_gene} desa")
    print(f"Jumlah gen bernilai 1        : {int(chrom.sum())}")
    print(f"Jumlah gen bernilai 0        : {int((chrom == 0).sum())}")
    print(f"Batas lokasi baru            : 1 sampai {K_MAX} lokasi")
    print("\nKromosom biner:")
    print("".join(map(str, chrom.astype(int).tolist())))
    print("\nDecoding (gen bernilai 1):")
    selected = np.flatnonzero(chrom == 1)
    if not len(selected):
        print("Tidak ada lokasi terpilih.")
    for gene_idx in selected:
        village_idx = int(prob.cand[gene_idx])
        row = vil.df.iloc[village_idx]
        print(f"  Gen[{gene_idx}] = 1 -> {row['nama']} | ID {row['id']} | "
              f"Kecamatan {row['kecamatan']} | Populasi {vil.pop[village_idx]:,.0f} jiwa")

class Problem:
    """Satu instans = satu matriks jarak + satu radius S + satu himpunan kandidat."""

    def __init__(self, dist, radius, vil: Villages, candidates):
        self.dist, self.radius = dist, radius
        self.pop, self.n_village, self.total_pop = vil.pop, vil.n, vil.total_pop
        self.cand = np.asarray(candidates)
        self.n_gene = len(self.cand)
        self.p_flip = 1.0 / self.n_gene
        self.base_open = vil.exists.copy()
        self._cache: dict[bytes, tuple[float, float]] = {}
        self._all: dict[bytes, tuple[float, float]] = {}   # semua solusi unik (awan scatter Pareto)
        self.n_eval = 0                                    # jumlah evaluasi unik (cache miss)

        # tiap desa -> daftar puskesmas calon dalam radius S, diurutkan dari yang terdekat
        self.plan = []
        for i in np.argsort(-vil.pop).tolist():
            near = np.flatnonzero(dist[i] <= radius)
            if near.size:
                near = near[np.argsort(dist[i, near])]
                self.plan.append((int(i), float(vil.pop[i]),
                                  tuple((int(j), float(dist[i, j])) for j in near)))

    def open_mask(self, chrom) -> np.ndarray:
        flags = self.base_open.copy()
        flags[self.cand[np.asarray(chrom) == 1]] = True
        return flags

    def _serve(self, flags, server=None):
        """Tanpa kapasitas: desa i dilayani puskesmas terbuka terdekat dalam radius S (jika ada)."""
        open_ = flags.tolist()
        covered = dsum = 0.0
        for i, ai, pairs in self.plan:                  # pairs terurut jarak naik
            for j, d_ij in pairs:
                if open_[j]:                            # puskesmas terbuka pertama = terdekat
                    covered += ai
                    dsum += ai * d_ij
                    if server is not None:
                        server[i] = j
                    break
        return covered, (dsum / covered if covered > 0 else self.radius)

    def evaluate(self, chrom):
        """(f1 = penduduk terlayani, f2 = rata-rata jarak tertimbang penduduk terlayani)."""
        key = chrom.tobytes()
        hit = self._cache.get(key)
        if hit is None:
            hit = self._cache[key] = self._serve(self.open_mask(chrom))
            self.n_eval += 1
            if len(self._all) < MAX_STORE:
                self._all[key] = hit
        return hit

    def assign(self, open_mask):
        """Seperti evaluate, plus server[i] = puskesmas yang melayani desa i (-1 = tidak terlayani)."""
        server = [-1] * self.n_village
        cov, dist = self._serve(open_mask, server)
        return cov, dist, np.array(server)

    def objectives(self, pop):
        """Matriks tujuan (semua diminimalkan): kolom 0 = -f1, kolom 1 = f2."""
        r = np.array([self.evaluate(c) for c in pop])
        return np.column_stack([-r[:, 0], r[:, 1]])

def non_dominated_sort(F):
    le = (F[:, None, :] <= F[None, :, :]).all(2)
    lt = (F[:, None, :] < F[None, :, :]).any(2)
    dom = le & lt                                       # dom[i, j]: i mendominasi j
    n_dom = dom.sum(0)
    rank = np.full(len(F), -1)
    remaining = np.ones(len(F), dtype=bool)
    r = 0
    while remaining.any():
        front = np.flatnonzero(remaining & (n_dom == 0))
        rank[front] = r
        remaining[front] = False
        n_dom = n_dom - dom[front].sum(0)
        r += 1
    return rank

def crowding_distance(F):
    n, m = F.shape
    dist = np.zeros(n)
    if n <= 2:
        dist[:] = np.inf
        return dist
    for k in range(m):
        o = np.argsort(F[:, k])
        f = F[o, k]
        span = f[-1] - f[0]
        dist[o[0]] = dist[o[-1]] = np.inf
        if span > 0:
            dist[o[1:-1]] += (f[2:] - f[:-2]) / span
    return dist

def rank_and_crowd(F):
    rank = non_dominated_sort(F)
    crowd = np.zeros(len(F))
    for r in range(rank.max() + 1):
        idx = np.flatnonzero(rank == r)
        crowd[idx] = crowding_distance(F[idx])
    return rank, crowd

def environmental_selection(pop, F, n):
    rank, crowd = rank_and_crowd(F)
    keep = np.lexsort((-crowd, rank))[:n]
    return pop[keep], F[keep]

def hypervolume(Fp, prob: Problem):
    """Hypervolume 2D, tujuan dinormalisasi ke [0,1], titik referensi (1, 1)."""
    G = np.column_stack([1 + Fp[:, 0] / prob.total_pop, Fp[:, 1] / prob.radius])
    G = G[(G[:, 0] < 1) & (G[:, 1] < 1)]
    G = G[np.argsort(G[:, 0])]
    hv, prev_y = 0.0, 1.0
    for x, y in G:
        if y < prev_y:
            hv += (1.0 - x) * (prev_y - y)
            prev_y = y
    return hv

def repair(chrom, rng, prob: Problem, rec=None):
    """Jaga 1 <= jumlah gen bernilai 1 <= K_MAX. rec (opsional) mencatat gen dibuang/ditambah."""
    ones = np.flatnonzero(chrom)
    if len(ones) > K_MAX:
        chrom[rng.choice(ones, len(ones) - K_MAX, replace=False)] = 0
        if rec is not None:
            rec["rep_rem"] += len(ones) - K_MAX
    elif len(ones) == 0:
        chrom[rng.integers(prob.n_gene)] = 1
        if rec is not None:
            rec["rep_add"] += 1
    return chrom

def init_population(rng, prob: Problem):
    pop = np.zeros((POP_SIZE, prob.n_gene), dtype=np.int8)
    for p in pop:
        p[rng.choice(prob.n_gene, rng.integers(1, K_MAX + 1), replace=False)] = 1
    return pop


def sus_rank_selection(pop, order, n, rng):
    N = len(pop)
    rnk = np.empty(N)
    rnk[order] = np.arange(N, 0, -1)
    prob = (2 - SP + 2 * (SP - 1) * (rnk - 1) / (N - 1)) / N
    cum = np.cumsum(prob)
    step = 1.0 / n
    ptr = rng.uniform(0, step) + step * np.arange(n)
    idx = np.clip(np.searchsorted(cum, ptr), 0, N - 1)
    rng.shuffle(idx)
    return pop[idx], idx


def new_rec():
    return {"cx": False, "sw": False, "fl": False, "rep_add": 0, "rep_rem": 0}


def uniform_crossover(p1, p2, rng, prob: Problem, rec1=None, rec2=None):
    if rng.random() > P_CROSS:
        return p1.copy(), p2.copy()
    m = rng.random(prob.n_gene) < 0.5
    if rec1 is not None:
        rec1["cx"] = rec2["cx"] = True
    return (repair(np.where(m, p1, p2), rng, prob, rec1),
            repair(np.where(m, p2, p1), rng, prob, rec2))


def mutate(chrom, rng, prob: Problem, rec=None):
    if rng.random() < P_SWAP:                           
        ones, zeros = np.flatnonzero(chrom == 1), np.flatnonzero(chrom == 0)
        if len(ones) and len(zeros):
            chrom[rng.choice(ones)] = 0
            chrom[rng.choice(zeros)] = 1
            if rec is not None:
                rec["sw"] = True
    flip = rng.random(prob.n_gene) < prob.p_flip        
    if flip.any():
        chrom[flip] = 1 - chrom[flip]
        if rec is not None:
            rec["fl"] = True
    return repair(chrom, rng, prob, rec)


def pop_diversity(pop):
    A = pop.astype(np.float32)
    n = len(A)
    if n < 2:
        return 0.0
    ones = A.sum(1)
    ham = ones[:, None] + ones[None, :] - 2.0 * (A @ A.T)
    return float(ham.sum() / (n * (n - 1)))


def run_nsga2(prob: Problem, seed: int, vil=None, verbose=False):
    t_start = time.perf_counter()
    n_eval0 = prob.n_eval
    prob._cache.clear()                                 # waktu per run tidak dibantu cache run lain
    rng = np.random.default_rng(seed)

    # ---------- populasi awal ----------
    pop = init_population(rng, prob)
    n_ones = pop.sum(1)
    if verbose and vil is not None:
        print_encoding(prob, pop[0], vil, title=f"CONTOH KROMOSOM POPULASI AWAL | seed={seed}")
    t0 = time.perf_counter()
    F = prob.objectives(pop)
    t_init = time.perf_counter() - t0
    rank, crowd = rank_and_crowd(F)
    best_hv = hv_prev = hypervolume(F[rank == 0], prob)
    f1_prev, f2_prev = -F[rank == 0, 0].min(), F[rank == 0, 1].min()
    init = {"valid": float(((n_ones >= 1) & (n_ones <= K_MAX)).mean()),
            "f1_min": float((-F[:, 0]).min()), "f1_max": float((-F[:, 0]).max()),
            "f2_min": float(F[:, 1].min()), "f2_max": float(F[:, 1].max()),
            "div": pop_diversity(pop), "uniq": len(np.unique(pop, axis=0)) / len(pop),
            "front1": int((rank == 0).sum()), "n_fronts": int(rank.max() + 1),
            "t_eval": t_init, "hv": best_hv}

    ops = {k: {"dibuat": 0, "masuk_pop": 0, "masuk_front1": 0} for k in ("crossover", "swap", "bitflip")}
    ops["repair"] = {"anak_total": 0, "anak_diperbaiki": 0, "gen_dibuang": 0, "gen_ditambah": 0}
    history, gen_log = [], []
    stall, gen, last_imp, viol_hv, viol_ext, by_patience = 0, 0, 0, 0, 0, False

    for gen in range(1, MAX_GEN + 1):
        N = len(pop)
        order = np.lexsort((-crowd, rank))
        parents, pidx = sus_rank_selection(pop, order, POP_SIZE, rng)
        pos = np.empty(N)
        pos[order] = np.arange(N) / max(N - 1, 1)       # persentil rank: 0 = terbaik
        sel_int = 0.5 - float(pos[pidx].mean())         # selection intensity (0 = tanpa tekanan)
        par_unique = len(np.unique(pidx)) / POP_SIZE

        kids, recs = [], []
        for i in range(0, POP_SIZE, 2):
            r1, r2 = new_rec(), new_rec()
            c1, c2 = uniform_crossover(parents[i], parents[i + 1], rng, prob, r1, r2)
            kids += [mutate(c1, rng, prob, r1), mutate(c2, rng, prob, r2)]
            recs += [r1, r2]
        kid_arr = np.array(kids, dtype=np.int8)
        prev_keys = {c.tobytes() for c in pop}
        kid_info = {}
        n_rep = rep_rem = rep_add = 0
        for c, r in zip(kid_arr, recs):
            kid_info.setdefault(c.tobytes(), r)
            n_rep += int(r["rep_add"] + r["rep_rem"] > 0)
            rep_rem += r["rep_rem"]
            rep_add += r["rep_add"]
        ops["repair"]["anak_total"] += len(recs)
        ops["repair"]["anak_diperbaiki"] += n_rep
        ops["repair"]["gen_dibuang"] += rep_rem
        ops["repair"]["gen_ditambah"] += rep_add

        merged = np.unique(np.vstack([pop, kid_arr]), axis=0)
        t0 = time.perf_counter()
        Fm = prob.objectives(merged)
        t_eval = time.perf_counter() - t0
        pop, F = environmental_selection(merged, Fm, POP_SIZE)
        rank, crowd = rank_and_crowd(F)
        fm = rank == 0

        pop_keys = {c.tobytes() for c in pop}
        f1_keys = {c.tobytes() for c in pop[fm]}
        n_new = n_in = n_f1 = 0
        for key, r in kid_info.items():
            if key in prev_keys:                        # sama dengan anggota populasi lama: bukan anak baru
                continue
            n_new += 1
            in_p, in_f = key in pop_keys, key in f1_keys
            n_in += in_p
            n_f1 += in_f
            for nm, flag in (("crossover", r["cx"]), ("swap", r["sw"]), ("bitflip", r["fl"])):
                if flag:
                    ops[nm]["dibuat"] += 1
                    ops[nm]["masuk_pop"] += in_p
                    ops[nm]["masuk_front1"] += in_f

        cr = crowd[fm]
        cr = cr[np.isfinite(cr)]
        hv = hypervolume(F[fm], prob)
        f1_best, f2_best = float(-F[fm, 0].min()), float(F[fm, 1].min())
        viol_hv += int(hv < hv_prev - 1e-12)
        viol_ext += int(f1_best < f1_prev - 1e-9 or f2_best > f2_prev + 1e-9)
        hv_prev, f1_prev, f2_prev = hv, f1_best, f2_best

        history.append(F[fm].copy())
        gen_log.append({
            "gen": gen, "n_fronts": int(rank.max() + 1), "front1": int(fm.sum()),
            "f1_best": f1_best, "f2_best": f2_best, "hv": hv, "t_eval": t_eval,
            "crowd_mean": float(cr.mean()) if len(cr) else 0.0,
            "crowd_std": float(cr.std()) if len(cr) else 0.0,
            "crowd_max": float(cr.max()) if len(cr) else 0.0,
            "div": pop_diversity(pop), "sel_int": sel_int, "par_unique": par_unique,
            "rep_frac": n_rep / len(recs), "rep_rem": rep_rem, "rep_add": rep_add,
            "n_new": n_new, "n_in": n_in, "n_f1": n_f1,
        })

        if hv > best_hv + HV_EPS:
            best_hv, stall, last_imp = hv, 0, gen
        else:
            stall += 1
        if stall >= PATIENCE:
            by_patience = True
            break

    front = rank == 0
    return {"P": pop[front], "F": F[front], "gen": gen, "hv": best_hv, "history": history,
            "gen_log": gen_log, "init": init, "ops": ops,
            "stop": "stagnasi" if by_patience else "MAX_GEN", "last_improve": last_imp,
            "runtime": time.perf_counter() - t_start, "evals": prob.n_eval - n_eval0,
            "viol_hv": viol_hv, "viol_ext": viol_ext}


def pick_solutions(F):
    """A = cakupan terbesar, B = jarak terkecil, K = titik terdekat ke titik ideal (ternormalisasi)."""
    span = F.max(0) - F.min(0)
    span[span == 0] = 1.0
    G = (F - F.min(0)) / span
    return {
        "cakupan_maks": int(np.argmin(F[:, 0])),
        "kompromi": int(np.argmin(np.hypot(G[:, 0], G[:, 1]))),
        "jarak_min": int(np.argmin(F[:, 1])),
    }


def run_experiment(prob: Problem, n_run: int, vil=None):
    base = prob.evaluate(np.zeros(prob.n_gene, dtype=np.int8))
    runs = []
    for r in range(n_run):
        out = run_nsga2(prob, r, vil=vil, verbose=(r == 0))
        out["seed"] = r
        runs.append(out)
        print(f"\r    run {r + 1}/{n_run}", end="", flush=True)
    print("\r" + " " * 24 + "\r", end="")

    hvs = np.array([o["hv"] for o in runs])
    hists = [o["history"] for o in runs]
    evol = {}
    for g in range(1, max(len(h) for h in hists) + 1):
        Fg = np.unique(np.vstack([h[min(g, len(h)) - 1] for h in hists]), axis=0)
        Fg = Fg[pareto_filter_2d(Fg)]
        evol[g] = Fg[np.argsort(Fg[:, 1])]

    cloud = np.array(list(prob._all.values()), dtype=float)

    P = np.unique(np.vstack([o["P"] for o in runs]), axis=0)
    F = prob.objectives(P)
    keep = np.flatnonzero(non_dominated_sort(F) == 0)
    P, F = P[keep], F[keep]
    o = np.argsort(F[:, 0])
    P, F = P[o], F[o]
    return {"P": P, "F": F, "picks": pick_solutions(F), "hvs": hvs, "base": base,
            "evol": evol, "cloud": cloud, "runs": runs}

def print_experiment(title, s_km, prob, res, dist_name):
    base_cov, base_d = res["base"]
    hvs, F, P = res["hvs"], res["F"], res["P"]
    print(f"===== S = {s_km:g} km ({title}) =====")
    print(f"Existing saja : cakupan={base_cov:,.0f} ({base_cov / prob.total_pop:.1%}) | {dist_name}={base_d:.2f} km")
    print(f"HV ({len(hvs)} run)  : mean={hvs.mean():.4f} +- {hvs.std():.4f} | max={hvs.max():.4f}")
    print(f"Front Pareto  : {len(P)} solusi")
    for key, idx in res["picks"].items():
        print(f"  {key:12s}: cakupan={-F[idx, 0] / prob.total_pop:.1%}, "
              f"{dist_name}={F[idx, 1]:.2f} km, baru={int(P[idx].sum())}")


def pareto_table(prob, res, dist_col):
    P, F = res["P"], res["F"]
    return pd.DataFrame({
        "solusi": np.arange(1, len(P) + 1),
        "puskesmas_baru": P.sum(1),
        "cakupan": -F[:, 0],
        "cakupan_%": -F[:, 0] / prob.total_pop * 100,
        dist_col: F[:, 1],
        "biaya": P.sum(1) * COST,
    })


def evolution_table(res, total_pop, dist_col):
    """Front Pareto gabungan per generasi dalam format panjang (untuk dipakai ulang di laporan)."""
    rows = []
    for g, Fg in res["evol"].items():
        for cov, d in Fg:
            rows.append({"generasi": g, "cakupan_%": -cov / total_pop * 100, dist_col: d})
    return pd.DataFrame(rows)


def cross_evaluate(flat_probs, topo_probs, flat_res, topo_res, vil, terrain):
    """Solusi model datar diuji di medan riil (D_eff); dibandingkan dengan solusi model topografi."""
    rows = []
    for s_km in RADII:
        for key, tag, label, _ in SCENARIOS:
            ch_f = flat_res[s_km]["P"][flat_res[s_km]["picks"][key]]
            open_f = flat_probs[s_km].open_mask(ch_f)
            cov_ff, d_ff = flat_probs[s_km].evaluate(ch_f)
            cov_ft, d_ft, _ = topo_probs[s_km].assign(open_f)
            new_f = flat_probs[s_km].cand[ch_f == 1]
            n_steep = int((terrain.slope_deg[new_f] > MAX_SLOPE_DEG).sum())

            ch_t = topo_res[s_km]["P"][topo_res[s_km]["picks"][key]]
            cov_t, d_t = topo_probs[s_km].evaluate(ch_t)

            tp = vil.total_pop
            rows.append({
                "S (km)": int(s_km),
                "Solusi": f"{tag} ({label})",
                "Datar: Cakupan (%)": round(cov_ff / tp * 100, 2),
                "Datar di Medan Riil: Cakupan (%)": round(cov_ft / tp * 100, 2),
                "Datar di Medan Riil: Jarak Eff (km)": round(d_ft, 2),
                "Lokasi Datar >12°": n_steep,
                "Topo (Percobaan 2): Cakupan (%)": round(cov_t / tp * 100, 2),
                "Topo (Percobaan 2): Jarak Eff (km)": round(d_t, 2),
            })
    return pd.DataFrame(rows)


def coverage_tables(vil, terrain, prob, chrom, key, s_km, tab_dir):
    """Desa yang masuk cakupan + ringkasan puskesmas baru untuk satu solusi."""
    cov, _, srv = prob.assign(prob.open_mask(chrom))
    ok = srv >= 0
    df = vil.df
    ids, names = df["id"].to_numpy(), df["nama"].to_numpy()
    jenis = np.where(vil.exists, "lama", "baru")

    desa = df[["id", "nama", "kecamatan"]].copy()
    desa["populasi"] = vil.pop
    desa["terlayani"] = np.where(ok, "ya", "tidak")
    desa["puskesmas_id"] = np.where(ok, ids[srv], "")
    desa["puskesmas"] = np.where(ok, names[srv], "-")
    desa["jenis_puskesmas"] = np.where(ok, jenis[srv], "-")
    desa["jarak_eff_km"] = [round(prob.dist[i, j], 2) if j >= 0 else np.nan for i, j in enumerate(srv)]
    desa.to_csv(tab_dir / f"desa_cakupan_topografi_{key}_S{s_km:g}km.csv", index=False)

    rows = []
    for j in prob.cand[chrom == 1]:
        mine = np.flatnonzero(srv == j)
        rows.append({
            "S (km)": int(s_km), "Solusi": key,
            "Puskesmas Baru": df.iloc[j]["nama"], "Kecamatan": df.iloc[j]["kecamatan"],
            "Elevasi (mdpl)": float(terrain.elev[j]), "Lereng (°)": round(float(terrain.slope_deg[j]), 2),
            "Desa Dilayani": len(mine), "Penduduk Dilayani": int(vil.pop[mine].sum()),
        })
    return rows

def save_fig(fig, fig_dir: Path, name: str, show: bool):
    fig.savefig(fig_dir / name, dpi=150, bbox_inches="tight")
    print(f"  tersimpan: {fig_dir / name}")
    if show:
        plt.show()
    plt.close(fig)


def plot_terrain_overview(gdf, vil, terrain, info):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    exists, lon, lat, slope = vil.exists, vil.lon, vil.lat, terrain.slope_deg
    ratios = info["ratios"]

    gdf.plot(column="elevasi_mdpl", cmap="terrain", legend=True, ax=axes[0], edgecolor="white",
             linewidth=0.35, legend_kwds={"label": "Elevasi (mdpl)", "shrink": 0.75})
    axes[0].scatter(lon[exists], lat[exists], marker="s", s=45, c="black", edgecolor="white",
                    lw=0.6, label="Puskesmas lama")
    axes[0].set_title("Elevasi Desa Kab. Nias (mdpl)", fontweight="bold")
    axes[0].legend(loc="lower left", fontsize=8)

    gdf.plot(column="slope_deg", cmap="YlOrRd", legend=True, ax=axes[1], edgecolor="white",
             linewidth=0.35, legend_kwds={"label": "Kemiringan Lereng (°)", "shrink": 0.75})
    steep = (~exists) & (slope > MAX_SLOPE_DEG)
    axes[1].scatter(lon[steep], lat[steep], marker="x", s=38, c="#111827", lw=1.2,
                    label=f"Curam >{MAX_SLOPE_DEG:g}° ({steep.sum()} desa)")
    axes[1].set_title("Kemiringan Lereng & Kandidat Tereliminasi", fontweight="bold")
    axes[1].legend(loc="lower left", fontsize=8)

    for ax in axes[:2]:
        ax.set_xticks([]); ax.set_yticks([])

    axes[2].hist(ratios, bins=30, color="#0284c7", edgecolor="white", alpha=0.85)
    axes[2].axvline(np.median(ratios), color="#dc2626", ls="--", lw=1.6,
                    label=f"Median = {np.median(ratios):.3f}x")
    axes[2].axvline(ratios.mean(), color="#eab308", ls="-.", lw=1.6,
                    label=f"Rata-rata = {ratios.mean():.3f}x")
    axes[2].set_title(r"Distribusi Penalti Jarak Efektif ($D_{\mathrm{eff}} / D_{\mathrm{flat}}$)",
                      fontweight="bold")
    axes[2].set_xlabel("Faktor Pengali Jarak (x)")
    axes[2].set_ylabel("Jumlah Pasangan Desa")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_pareto_scatter(results, total_pop, model_name, dist_label):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    rng = np.random.default_rng(0)
    for ax, s_km in zip(axes, RADII):
        res = results[s_km]
        cl = res["cloud"]
        if len(cl) > MAX_CLOUD_PTS:
            cl = cl[rng.choice(len(cl), MAX_CLOUD_PTS, replace=False)]
        ax.scatter(cl[:, 1], cl[:, 0] / total_pop * 100, s=6, c="#3730a3", alpha=0.35,
                   linewidths=0, label="Solusi", rasterized=True)

        F = res["F"]
        o = np.argsort(F[:, 1])
        ax.plot(F[o, 1], -F[o, 0] / total_pop * 100, ls="--", c="#b91c1c", lw=1.8, label="Front Pareto")

        for key, tag, label, col in SCENARIOS:
            idx = res["picks"][key]
            x, y = F[idx, 1], -F[idx, 0] / total_pop * 100
            ax.axvline(x, ls="--", c="gray", lw=0.9, alpha=0.7)
            ax.scatter(x, y, s=75, c=col, edgecolors="k", zorder=5,
                       label=f"{tag} ({label}): {y:.1f}%, {x:.2f} km")
            ax.annotate(tag, (x, y), textcoords="offset points", xytext=(-12, 5),
                        fontweight="bold", fontsize=10, color=col)

        ax.set_title(f"Plot Solusi Pareto-Optimal — {model_name} (S = {s_km:g} km)", fontweight="bold")
        ax.set_xlabel(f"{dist_label} (km)  [minimalkan]")
        ax.set_ylabel("Cakupan penduduk (%)  [maksimalkan]")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_front_evolution(results, total_pop, model_name, dist_label):
    fig, axes = plt.subplots(2, 1, figsize=(11, 10))
    cmap = LinearSegmentedColormap.from_list("evo", ["#e4efd6", "#8fbf6a", "#3f6b24", "#9aa5b8", "#0f172a"])
    for ax, s_km, tag in zip(axes, RADII, "ab"):
        evol = results[s_km]["evol"]
        gens = [g for g in evol if g == 1 or g % EVOL_PLOT_STEP == 0]      # gen 1, 10, 20, ...
        colors = cmap(np.linspace(0, 1, len(gens)))
        for g, col in zip(gens, colors):
            Fg = evol[g]
            ax.plot(Fg[:, 1], -Fg[:, 0] / total_pop * 100, color=col, lw=1.8, label=f"Gen {g:02d}")
        ax.set_title(f"Evolusi Front Pareto — {model_name} (S = {s_km:g} km)", fontweight="bold")
        ax.set_xlabel(f"{dist_label} (km)")
        ax.set_ylabel("Cakupan penduduk (%)")
        ax.grid(alpha=0.35)
        ax.text(-0.09, 1.02, f"{tag})", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False,
                  ncol=2 if len(gens) > 14 else 1)
    fig.tight_layout()
    return fig


def plot_allocation_maps(vil, probs, results, model_name, dist_label):
    fig, axes = plt.subplots(2, 3, figsize=(18, 12.5))
    palette = [to_hex(c) for k, c in enumerate(plt.get_cmap("tab20").colors) if k not in (14, 15)] \
        + [to_hex(c) for c in plt.get_cmap("Dark2").colors]
    old = np.flatnonzero(vil.exists)
    size = 12 + 70 * np.sqrt(vil.pop / vil.pop.max())
    pad = 0.03
    xlim = (vil.lon.min() - pad, vil.lon.max() + pad)
    ylim = (vil.lat.min() - pad, vil.lat.max() + pad)

    for r_idx, s_km in enumerate(RADII):
        prob, res = probs[s_km], results[s_km]
        for c_idx, (key, tag, label, _) in enumerate(SCENARIOS):
            ax = axes[r_idx, c_idx]
            ch = res["P"][res["picks"][key]]
            is_open = prob.open_mask(ch)
            cov, d_avg, srv = prob.assign(is_open)
            open_idx = np.flatnonzero(is_open)
            p_col = {j: palette[k % len(palette)] for k, j in enumerate(open_idx)}
            served = srv >= 0
            new_j = prob.cand[ch == 1]

            for j in open_idx:                          # lingkaran radius S (jarak garis lurus, pendekatan)
                ax.add_patch(Ellipse((vil.lon[j], vil.lat[j]),
                                     2 * s_km / (111.0 * np.cos(np.radians(vil.lat[j]))), 2 * s_km / 111.0,
                                     facecolor=p_col[j], edgecolor=p_col[j], alpha=0.10, linewidth=0.8))
            ax.scatter(vil.lon[~served], vil.lat[~served], marker="x", s=32, c="#6b7280", lw=1.3, zorder=3)
            ax.scatter(vil.lon[served], vil.lat[served], s=size[served],
                       c=[p_col[j] for j in srv[served]], edgecolor="k", lw=0.4, zorder=4)
            ax.scatter(vil.lon[old], vil.lat[old], marker="s", s=95, c="black", edgecolor="white", lw=0.6, zorder=5)
            ax.scatter(vil.lon[new_j], vil.lat[new_j], marker="*", s=260, c="red", edgecolor="black",
                       lw=0.9, zorder=6)

            ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
            ax.set_title(f"Solusi {tag} ({label}), S = {s_km:g} km\n"
                         f"{cov / vil.total_pop:.1%} penduduk terlayani | {dist_label} {d_avg:.2f} km",
                         fontsize=11)
            ax.set_xlabel("Bujur"); ax.set_ylabel("Lintang")
            ax.legend(handles=[
                Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="k",
                       markersize=7, label=f"Desa terlayani ({int(served.sum())})"),
                Line2D([0], [0], marker="x", color="w", markeredgecolor="#6b7280", markersize=7,
                       label=f"Desa tidak terlayani ({int((~served).sum())})"),
                Line2D([0], [0], marker="s", color="w", markerfacecolor="black", markersize=8,
                       label=f"Puskesmas lama ({len(old)})"),
                Line2D([0], [0], marker="*", color="w", markerfacecolor="red", markeredgecolor="k",
                       markersize=13, label=f"Puskesmas baru ({len(new_j)})"),
            ], loc="upper right", fontsize=8)

    fig.suptitle(f"Peta Alokasi Puskesmas — Model {model_name}", fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout()
    return fig

def _ms(values, d=3):
    v = np.asarray(values, dtype=float)
    if len(v) == 1:
        return f"{v[0]:.{d}f}"
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}"


def log_table(name, s_km, prob, res):
    rows = []
    for o in res["runs"]:
        F = o["F"]
        rows.append({
            "ID": f"{name[:3].upper()}-S{s_km:g}-R{o['seed']:02d}",
            "Model": name, "S (km)": s_km, "K_max": K_MAX, "Seed": o["seed"],
            "Generasi berhenti": o["gen"], "Alasan berhenti": o["stop"],
            "Runtime (s)": round(o["runtime"], 2), "Jml solusi Front 1": len(F),
            "f1 terbaik (jiwa)": int(-F[:, 0].min()),
            "f1 terbaik (%)": round(-F[:, 0].min() / prob.total_pop * 100, 2),
            "f2 terbaik (km)": round(F[:, 1].min(), 3), "Hypervolume": round(o["hv"], 5),
        })
    return pd.DataFrame(rows)


def mean_std_table(log_df):
    cols = ["Generasi berhenti", "Runtime (s)", "Jml solusi Front 1", "f1 terbaik (%)",
            "f2 terbaik (km)", "Hypervolume"]
    rows = []
    for (m, s), d in log_df.groupby(["Model", "S (km)"], sort=False):
        row = {"Model": m, "S (km)": s, "Jumlah run": len(d)}
        for c in cols:
            row[c] = _ms(d[c].to_numpy(), 4 if c == "Hypervolume" else 2)
        row["% run berhenti stagnasi"] = round((d["Alasan berhenti"] == "stagnasi").mean() * 100, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def check_solution(prob: Problem, chrom):
    k = int(chrom.sum())
    ok_chrom = bool(np.isin(chrom, (0, 1)).all() and 1 <= k <= K_MAX)
    flags = prob.open_mask(chrom)
    cov, d, srv = prob.assign(flags)
    idx = np.flatnonzero(srv >= 0)
    open_idx = np.flatnonzero(flags)
    dmin = prob.dist[:, open_idx].min(1)                # jarak ke puskesmas terbuka terdekat (independen)
    f1 = float(prob.pop[idx].sum())
    f2 = float((prob.pop[idx] * prob.dist[idx, srv[idx]]).sum() / f1) if f1 > 0 else prob.radius
    return {"valid_kromosom": ok_chrom,
            "cakupan": int(((dmin <= prob.radius) != (srv >= 0)).sum()),
            "terdekat": int((prob.dist[idx, srv[idx]] > dmin[idx] + 1e-9).sum()),
            "radius": int((prob.dist[idx, srv[idx]] > prob.radius + 1e-9).sum()),
            "tutup": int((~flags[srv[idx]]).sum()),
            "err_f1": abs(f1 - cov), "err_f2": abs(f2 - d)}


def stage_table(name, s_km, prob, res):
    tp = prob.total_pop
    per_run = []
    for o in res["runs"]:
        gl = pd.DataFrame(o["gen_log"])
        ini, ops = o["init"], o["ops"]
        chk = pd.DataFrame([check_solution(prob, c) for c in o["P"]])
        bad = ~(chk["valid_kromosom"] & (chk["cakupan"] == 0) & (chk["terdekat"] == 0) & (chk["radius"] == 0) & (chk["tutup"] == 0))
        m = {}

        T = "1. Representasi & decoding"
        m[(T, "% kromosom awal valid (1 ≤ jml gen ≤ K_MAX)")] = ini["valid"] * 100
        m[(T, "% anak invalid sebelum repair")] = ops["repair"]["anak_diperbaiki"] / max(ops["repair"]["anak_total"], 1) * 100
        m[(T, "% solusi Front 1 akhir tidak valid")] = bad.mean() * 100
        m[(T, "Pelanggaran aturan cakupan (total desa)")] = chk["cakupan"].sum()
        m[(T, "Pelanggaran assignment ke puskesmas terdekat (total desa)")] = chk["terdekat"].sum()
        m[(T, "Pelanggaran radius (total desa)")] = chk["radius"].sum()
        m[(T, "Galat maks hitung-ulang f1 (jiwa)")] = chk["err_f1"].max()
        m[(T, "Galat maks hitung-ulang f2 (km)")] = chk["err_f2"].max()

        T = "2. Populasi awal"
        m[(T, "f1 minimum (% penduduk)")] = ini["f1_min"] / tp * 100
        m[(T, "f1 maksimum (% penduduk)")] = ini["f1_max"] / tp * 100
        m[(T, "f2 minimum (km)")] = ini["f2_min"]
        m[(T, "f2 maksimum (km)")] = ini["f2_max"]
        m[(T, "Diversity (rata-rata jarak Hamming, gen)")] = ini["div"]
        m[(T, "% individu unik")] = ini["uniq"] * 100
        m[(T, "Ukuran Front 1 awal")] = ini["front1"]

        T = "3. Evaluasi fitness"
        m[(T, "Waktu evaluasi per generasi (ms)")] = gl["t_eval"].mean() * 1000
        m[(T, "Waktu evaluasi populasi awal (ms)")] = ini["t_eval"] * 1000
        m[(T, "Evaluasi unik per run (kali)")] = o["evals"]
        m[(T, "% runtime untuk evaluasi fitness")] = (gl["t_eval"].sum() + ini["t_eval"]) / o["runtime"] * 100

        T = "4. Non-dominated sorting + crowding"
        m[(T, "Jumlah front (rata-rata per generasi)")] = gl["n_fronts"].mean()
        m[(T, "Jumlah front (generasi terakhir)")] = gl["n_fronts"].iloc[-1]
        m[(T, "Ukuran Front 1 (rata-rata)")] = gl["front1"].mean()
        m[(T, "Ukuran Front 1 (maksimum)")] = gl["front1"].max()
        m[(T, "Ukuran Front 1 (akhir)")] = gl["front1"].iloc[-1]
        m[(T, "Crowding distance Front 1 akhir: rata-rata")] = gl["crowd_mean"].iloc[-1]
        m[(T, "Crowding distance Front 1 akhir: std")] = gl["crowd_std"].iloc[-1]
        m[(T, "Crowding distance Front 1 akhir: maks")] = gl["crowd_max"].iloc[-1]

        T = "5. Selection (SUS + rank)"
        m[(T, "Selection intensity (0.5 − persentil rata-rata induk)")] = gl["sel_int"].mean()
        m[(T, "% induk unik per generasi")] = gl["par_unique"].mean() * 100
        m[(T, "Diversity akhir (Hamming, gen)")] = gl["div"].iloc[-1]
        m[(T, "Diversity akhir / awal")] = gl["div"].iloc[-1] / max(ini["div"], 1e-12)
        m[(T, "Diversity minimum / awal")] = gl["div"].min() / max(ini["div"], 1e-12)

        T = "6. Variasi (anak baru yang masuk)"
        for nm in ("crossover", "swap", "bitflip"):
            n = max(ops[nm]["dibuat"], 1)
            m[(T, f"Anak baru berasal dari {nm} (jumlah)")] = ops[nm]["dibuat"]
            m[(T, f"% anak {nm} masuk 100 terbaik")] = ops[nm]["masuk_pop"] / n * 100
            m[(T, f"% anak {nm} masuk Front 1")] = ops[nm]["masuk_front1"] / n * 100

        T = "7. Repair"
        m[(T, "% anak diperbaiki per generasi (rata-rata)")] = gl["rep_frac"].mean() * 100
        m[(T, "Gen dibuang (total per run)")] = ops["repair"]["gen_dibuang"]
        m[(T, "Gen ditambah (total per run)")] = ops["repair"]["gen_ditambah"]

        T = "8. Evaluasi anak & merging"
        m[(T, "Anak baru unik per generasi")] = gl["n_new"].mean()
        m[(T, "Anak masuk 100 terbaik per generasi")] = gl["n_in"].mean()
        m[(T, "Anak masuk Front 1 per generasi")] = gl["n_f1"].mean()
        m[(T, "% anak baru masuk 100 terbaik")] = gl["n_in"].sum() / max(gl["n_new"].sum(), 1) * 100

        T = "9. Elitisme"
        m[(T, "Pelanggaran monotonisitas HV (jumlah generasi)")] = o["viol_hv"]
        m[(T, "Pelanggaran monotonisitas f1/f2 terbaik (jumlah generasi)")] = o["viol_ext"]
        m[(T, "HV awal")] = ini["hv"]
        m[(T, "HV akhir")] = o["hv"]
        m[(T, "Kenaikan HV (%)")] = (o["hv"] - ini["hv"]) / max(ini["hv"], 1e-12) * 100

        T = "10. Terminasi"
        m[(T, "Generasi konvergen (HV terakhir naik)")] = o["last_improve"]
        m[(T, "Generasi berhenti")] = o["gen"]
        m[(T, f"% run berhenti: stagnasi ({PATIENCE} gen tanpa perbaikan)")] = 100.0 * (o["stop"] == "stagnasi")
        m[(T, f"% run berhenti: MAX_GEN ({MAX_GEN})")] = 100.0 * (o["stop"] == "MAX_GEN")
        per_run.append(m)

    rows = []
    for k in per_run[0]:
        v = np.array([r[k] for r in per_run], dtype=float)
        rows.append({"Model": name, "S (km)": s_km, "Tahapan": k[0], "Metrik": k[1],
                     "Rata-rata": round(v.mean(), 4), "Std": round(v.std(ddof=1) if len(v) > 1 else 0.0, 4),
                     "Min": round(v.min(), 4), "Maks": round(v.max(), 4),
                     "Rata-rata ± std": _ms(v, 3)})
    return pd.DataFrame(rows)


def gen_log_table(name, s_km, res):
    frames = []
    for o in res["runs"]:
        d = pd.DataFrame(o["gen_log"])
        d.insert(0, "seed", o["seed"])
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d.insert(0, "S (km)", s_km)
    d.insert(0, "Model", name)
    return d

def representative_table(name, probs, results):
    rows = []
    for s_km in RADII:
        prob, res = probs[s_km], results[s_km]
        for key, tag, label, _ in SCENARIOS:
            i = res["picks"][key]
            n = int(res["P"][i].sum())
            rows.append({
                "Model": name, "S (km)": int(s_km), "Solusi": f"{tag} ({label})",
                "Puskesmas baru": n, "Cakupan (jiwa)": int(-res["F"][i, 0]),
                "Cakupan (%)": round(-res["F"][i, 0] / prob.total_pop * 100, 2),
                "Rata-rata jarak (km)": round(res["F"][i, 1], 3),
                "Biaya (Rp miliar)": n * COST / 1e9, "Anggaran (Rp miliar)": BUDGET / 1e9,
                "Sisa anggaran (Rp miliar)": (BUDGET - n * COST) / 1e9,
                "Anggaran terpakai (%)": round(n * COST / BUDGET * 100, 1),
            })
    return pd.DataFrame(rows)


def breakdown_tables(name, vil, kelas, probs, results):
    kec, kel = vil.df["kecamatan"].to_numpy(), np.asarray(kelas)
    rec = {"kecamatan": [], "kelas_medan": []}
    for s_km in RADII:
        prob, res = probs[s_km], results[s_km]
        _, _, srv0 = prob.assign(prob.base_open)
        for key, tag, label, _ in SCENARIOS:
            ch = res["P"][res["picks"][key]]
            _, _, srv = prob.assign(prob.open_mask(ch))
            new_j = prob.cand[ch == 1]
            for col, labels in (("kecamatan", kec), ("kelas_medan", kel)):
                for g in sorted(set(labels)):
                    m = labels == g
                    tot = vil.pop[m].sum()
                    c0, c1 = vil.pop[m & (srv0 >= 0)].sum(), vil.pop[m & (srv >= 0)].sum()
                    rec[col].append({
                        "Model": name, "S (km)": int(s_km), "Solusi": f"{tag} ({label})",
                        col.replace("_", " ").title(): g, "Jumlah desa": int(m.sum()),
                        "Penduduk": int(tot),
                        "Desa terlayani (eksisting)": int((m & (srv0 >= 0)).sum()),
                        "Desa terlayani (solusi)": int((m & (srv >= 0)).sum()),
                        "Cakupan eksisting (%)": round(c0 / tot * 100, 2) if tot else 0.0,
                        "Cakupan solusi (%)": round(c1 / tot * 100, 2) if tot else 0.0,
                        "Tambahan (pp)": round((c1 - c0) / tot * 100, 2) if tot else 0.0,
                        "Puskesmas baru": int(m[new_j].sum()),
                    })
    return pd.DataFrame(rec["kecamatan"]), pd.DataFrame(rec["kelas_medan"])

def pareto_filter_2d(F):
    o = np.lexsort((F[:, 1], F[:, 0]))
    best, keep = np.inf, []
    for i in o:
        if F[i, 1] < best:
            keep.append(i)
            best = F[i, 1]
    return np.array(keep, dtype=int)


def _front_stats(F, n_new_best, hv, rt):
    i = int(np.argmin(F[:, 0]))
    return {"f1": -F[i, 0], "f2": F[:, 1].min(), "f2_at": F[i, 1], "hv": hv, "rt": rt,
            "n_sol": len(F), "n_new": n_new_best}


def run_random_search(prob, n_eval, seed):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    P = np.zeros((n_eval, prob.n_gene), dtype=np.int8)
    for p in P:
        p[rng.choice(prob.n_gene, rng.integers(1, K_MAX + 1), replace=False)] = 1
    R = np.array([prob._serve(prob.open_mask(p)) for p in P])
    F = np.column_stack([-R[:, 0], R[:, 1]])
    keep = pareto_filter_2d(F)
    F, Pk = F[keep], P[keep]
    hv = hypervolume(F, prob)
    rt = time.perf_counter() - t0
    return {"F": F, "stats": _front_stats(F, int(Pk[int(np.argmin(F[:, 0]))].sum()), hv, rt)}


def run_greedy(prob):
    t0 = time.perf_counter()
    flags = prob.base_open.copy()
    remaining, steps = list(prob.cand), []
    for k in range(1, K_MAX + 1):
        best = None
        for j in remaining:
            flags[j] = True
            cov, d = prob._serve(flags)
            flags[j] = False
            if best is None or (cov, -d) > best[0]:
                best = ((cov, -d), j, cov, d)
        _, j, cov, d = best
        flags[j] = True
        remaining.remove(j)
        steps.append((cov, d, k))
    F_all = np.array([(-c, d) for c, d, _ in steps])
    ks = np.array([k for *_, k in steps])
    keep = pareto_filter_2d(F_all)
    F, ks = F_all[keep], ks[keep]
    hv = hypervolume(F, prob)
    rt = time.perf_counter() - t0
    return {"F": F, "F_steps": F_all, "stats": _front_stats(F, int(ks[int(np.argmin(F[:, 0]))]), hv, rt)}


def _milp_pairs(prob, site_mask):
    return [(i, j, d) for i, _a, pairs in prob.plan for j, d in pairs if site_mask[j]]


def milp_fixed_assignment(prob, open_mask, time_limit=30.0):
    prs = _milp_pairs(prob, open_mask)
    if not prs:
        return 0.0, prob.radius
    ii = np.array([p[0] for p in prs])
    jj = np.array([p[1] for p in prs])
    dd = np.array([p[2] for p in prs])
    a, n, cols = prob.pop[ii], len(prs), np.arange(len(prs))
    A = sparse.csr_matrix((np.ones(n), (ii, cols)), shape=(prob.n_village, n))     # tiap desa <= 1 puskesmas
    ub = np.ones(prob.n_village)
    opts = {"time_limit": time_limit}
    cons = [LinearConstraint(A, -np.inf, ub)]
    r1 = milp(-a, constraints=cons, integrality=np.ones(n), bounds=Bounds(0, 1), options=opts)
    if r1.x is None:
        return np.nan, np.nan
    cov = float(a @ np.round(r1.x))
    cons2 = cons + [LinearConstraint(a[None, :], cov - 1e-6, np.inf)]
    r2 = milp(a * dd, constraints=cons2, integrality=np.ones(n), bounds=Bounds(0, 1), options=opts)
    x = np.round(r2.x if r2.x is not None else r1.x)
    return cov, float((a * dd) @ x / cov) if cov > 0 else prob.radius


def milp_epsilon(prob, eps, time_limit=60.0):
    site = prob.base_open.copy()
    site[prob.cand] = True
    prs = _milp_pairs(prob, site)
    if not prs:
        return None
    nx, ny, nv = len(prs), len(prob.cand), prob.n_village
    ii = np.array([p[0] for p in prs]); jj = np.array([p[1] for p in prs]); dd = np.array([p[2] for p in prs])
    a, cols = prob.pop[ii], np.arange(nx)
    cpos = {int(j): k for k, j in enumerate(prob.cand)}
    is_c = np.array([int(j) in cpos for j in jj])
    ycol = np.array([cpos.get(int(j), 0) for j in jj]) + nx
    W = nx + ny

    A1 = sparse.csr_matrix((np.ones(nx), (ii, cols)), shape=(nv, W))              # tiap desa <= 1 puskesmas
    r3 = np.arange(int(is_c.sum()))                                               # x_ij <= y_j
    A3 = sparse.csr_matrix((np.r_[np.ones(len(r3)), -np.ones(len(r3))],
                            (np.r_[r3, r3], np.r_[cols[is_c], ycol[is_c]])), shape=(len(r3), W))
    A4 = sparse.csr_matrix((np.ones(ny), (np.zeros(ny, dtype=int), nx + np.arange(ny))), shape=(1, W))
    A5 = sparse.csr_matrix((a * (dd - eps), (np.zeros(nx, dtype=int), cols)), shape=(1, W))
    A = sparse.vstack([A1, A3, A4, A5]).tocsr()
    lb = np.r_[np.full(nv, -np.inf), np.full(len(r3), -np.inf), 1.0, -np.inf]
    ub = np.r_[np.ones(nv), np.zeros(len(r3)), float(K_MAX), 0.0]
    c = np.r_[-a, np.zeros(ny)]
    res = milp(c, constraints=LinearConstraint(A, lb, ub), integrality=np.ones(W),
               bounds=Bounds(0, 1), options={"time_limit": time_limit})
    if res.x is None:
        return None
    x = np.round(res.x)
    cov = float(a @ x[:nx])
    return {"cov": cov, "f2": float((a * dd) @ x[:nx] / cov) if cov > 0 else prob.radius,
            "n_new": int(x[nx:].sum()), "optimal": res.status == 0,
            "gap": float(getattr(res, "mip_gap", np.nan) or 0.0)}


def run_milp_front(prob, F_ga, n_points, time_limit):
    rows, pts, t_total = [], [], 0.0
    for eps in np.linspace(F_ga[:, 1].min(), F_ga[:, 1].max(), n_points):
        t0 = time.perf_counter()
        r = milp_epsilon(prob, eps, time_limit)
        dt = time.perf_counter() - t0
        t_total += dt
        ga_cov = float((-F_ga[F_ga[:, 1] <= eps + 1e-9, 0]).max())
        row = {"ε (km)": round(eps, 3), "GA f1 (%)": round(ga_cov / prob.total_pop * 100, 2), "Waktu (s)": round(dt, 1)}
        if r is None:
            row.update({"MILP f1 (%)": np.nan, "Status": "tanpa solusi"})
        else:
            row.update({"MILP f1 (%)": round(r["cov"] / prob.total_pop * 100, 2),
                        "Selisih MILP−GA (pp)": round((r["cov"] - ga_cov) / prob.total_pop * 100, 2),
                        "MILP f2 (km)": round(r["f2"], 3), "Puskesmas baru": r["n_new"],
                        "Status": "optimal" if r["optimal"] else f"batas waktu (gap {r['gap']:.1%})"})
            pts.append((-r["cov"], r["f2"], r["n_new"]))
        rows.append(row)
    out = {"table": pd.DataFrame(rows), "runtime": t_total, "F": None, "stats": None}
    if pts:
        F = np.array([(c, d) for c, d, _ in pts])
        nn = np.array([n for *_, n in pts])
        keep = pareto_filter_2d(F)
        F, nn = F[keep], nn[keep]
        out["F"] = F
        out["stats"] = _front_stats(F, int(nn[int(np.argmin(F[:, 0]))]), hypervolume(F, prob), t_total)
    return out


def milp_consistency(name, probs, results, time_limit):
    rows = []
    for s_km in RADII:
        prob, res = probs[s_km], results[s_km]
        for key, tag, label, _ in SCENARIOS:
            i = res["picks"][key]
            f1_ga, f2_ga = -res["F"][i, 0], res["F"][i, 1]
            f1_m, f2_m = milp_fixed_assignment(prob, prob.open_mask(res["P"][i]), time_limit)
            rows.append({"Model": name, "S (km)": int(s_km), "Solusi": f"{tag} ({label})",
                         "f1 GA (jiwa)": int(f1_ga), "f1 MILP (jiwa)": int(round(f1_m)),
                         "Selisih f1 (jiwa)": int(round(f1_m - f1_ga)),
                         "Selisih f1 (%)": round((f1_m - f1_ga) / max(f1_ga, 1) * 100, 3),
                         "f2 GA (km)": round(f2_ga, 4), "f2 MILP (km)": round(f2_m, 4),
                         "Konsisten (f1 sama)": bool(abs(f1_m - f1_ga) < 0.5)})
    return pd.DataFrame(rows)


def benchmark_table(name, s_km, prob, res, rand_runs, greedy, milp_out):
    tp = prob.total_pop
    base_cov, base_d = res["base"]
    n_exist = int(prob.base_open.sum())

    def summarize(label, runs_stats, pooled_hv):
        g = lambda k: [r[k] for r in runs_stats]
        return {"Model": name, "S (km)": int(s_km), "Metode": label,
                "f1 terbaik (%)": _ms(np.array(g("f1")) / tp * 100, 2),
                "f2 terbaik (km)": _ms(g("f2"), 3),
                "f2 pada f1 terbaik (km)": _ms(g("f2_at"), 3),
                "Hypervolume": _ms(g("hv"), 4),
                "HV front gabungan": round(pooled_hv, 4),
                "Runtime (s)": _ms(g("rt"), 2),
                "Jml solusi non-dominated": _ms(g("n_sol"), 1),
                "Puskesmas baru @ f1 terbaik": _ms(g("n_new"), 1)}

    ex = {"f1": base_cov, "f2": base_d, "f2_at": base_d, "n_sol": 1, "n_new": 0, "rt": 0.0,
          "hv": hypervolume(np.array([[-base_cov, base_d]]), prob)}
    rows = [summarize(f"Eksisting ({n_exist} puskesmas)", [ex], ex["hv"])]

    Fr = np.vstack([r["F"] for r in rand_runs])
    Fr = Fr[pareto_filter_2d(Fr)]
    rows.append(summarize(f"Random search ({len(rand_runs)} run)", [r["stats"] for r in rand_runs],
                          hypervolume(Fr, prob)))
    rows.append(summarize("Greedy (tambah cakupan terbesar)", [greedy["stats"]], greedy["stats"]["hv"]))

    ns = []
    for o in res["runs"]:
        i = int(np.argmin(o["F"][:, 0]))
        ns.append({"f1": -o["F"][i, 0], "f2": o["F"][:, 1].min(), "f2_at": o["F"][i, 1], "hv": o["hv"],
                   "rt": o["runtime"], "n_sol": len(o["F"]), "n_new": int(o["P"][i].sum())})
    pooled = hypervolume(res["F"], prob)
    rows.append(summarize(f"NSGA-II ({len(res['runs'])} run)", ns, pooled))

    if milp_out is not None and milp_out["stats"] is not None:
        rows.append(summarize("MILP ε-constraint (eksak)", [milp_out["stats"]], milp_out["stats"]["hv"]))
    return pd.DataFrame(rows)

def stack_curve(runs, key):
    L = max(len(o["gen_log"]) for o in runs)
    A = np.empty((len(runs), L))
    for r, o in enumerate(runs):
        v = np.array([g[key] for g in o["gen_log"]], dtype=float)
        A[r, :len(v)], A[r, len(v):] = v, v[-1]
    return A


def plot_convergence(results, total_pop, model_name, dist_label):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    specs = (("f1_best", "f1 terbaik: cakupan (%)", 100 / total_pop, "#d62728"),
             ("f2_best", f"f2 terbaik: {dist_label.lower()} (km)", 1.0, "#16a34a"),
             ("hv", "Hypervolume", 1.0, "#0284c7"))
    for r_idx, s_km in enumerate(RADII):
        runs = results[s_km]["runs"]
        for c_idx, (key, lab, scale, col) in enumerate(specs):
            ax = axes[r_idx, c_idx]
            A = stack_curve(runs, key) * scale
            g = np.arange(1, A.shape[1] + 1)
            ax.fill_between(g, A.min(0), A.max(0), color=col, alpha=0.15, label="min–maks antar-run")
            ax.plot(g, A.mean(0), color=col, lw=2, label="rata-rata")
            ax.set_title(f"S = {s_km:g} km", fontsize=10)
            ax.set_xlabel("Generasi")
            ax.set_ylabel(lab)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc="best")
    fig.suptitle(f"Kurva Konvergensi NSGA-II — Model {model_name}", fontweight="bold", fontsize=14)
    fig.tight_layout()
    return fig


def plot_front_size(results, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, s_km in zip(axes, RADII):
        runs = results[s_km]["runs"]
        A, D = stack_curve(runs, "front1"), stack_curve(runs, "div")
        g = np.arange(1, A.shape[1] + 1)
        ax.fill_between(g, A.min(0), A.max(0), color="#0284c7", alpha=0.15)
        l1, = ax.plot(g, A.mean(0), color="#0284c7", lw=2, label="Ukuran Front 1 (rata-rata)")
        ax.axhline(POP_SIZE, ls=":", c="gray", lw=1)
        ax.set_xlabel("Generasi")
        ax.set_ylabel("Jumlah solusi Front 1")
        ax.set_title(f"S = {s_km:g} km", fontsize=10)
        ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        l2, = ax2.plot(g, D.mean(0), color="#ea580c", ls="--", lw=1.6, label="Diversity populasi (Hamming)")
        ax2.set_ylabel("Rata-rata jarak Hamming (gen)")
        ax.legend(handles=[l1, l2], fontsize=8, loc="lower right")
    fig.suptitle(f"Ukuran Front 1 per Generasi — Model {model_name}", fontweight="bold", fontsize=13)
    fig.tight_layout()
    return fig


def plot_benchmark(bdata, total_pop, model_name, dist_label):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    for ax, s_km in zip(axes, RADII):
        b = bdata[s_km]
        Fr = b["random_F"]
        o = np.argsort(Fr[:, 1])
        ax.plot(Fr[o, 1], -Fr[o, 0] / total_pop * 100, ".:", c="#9ca3af", ms=4, lw=1, label="Random search (gabungan)")
        Fg = b["greedy_F"]                              # urutan langkah 1..K_MAX (lintasan greedy)
        ax.plot(Fg[:, 1], -Fg[:, 0] / total_pop * 100, "o-", c="#ea580c", ms=5, lw=1.4,
                label="Greedy (lintasan langkah 1…K_MAX)")
        Fn = b["nsga_F"][np.argsort(b["nsga_F"][:, 1])]
        ax.plot(Fn[:, 1], -Fn[:, 0] / total_pop * 100, "-", c="#0284c7", lw=2.2, label="NSGA-II (gabungan)")
        if b["milp_F"] is not None:
            ax.scatter(b["milp_F"][:, 1], -b["milp_F"][:, 0] / total_pop * 100, marker="D", s=60, c="#dc2626",
                       edgecolors="k", zorder=5, label="MILP ε-constraint")
        cov0, d0 = b["base"]
        ax.scatter(d0, cov0 / total_pop * 100, marker="s", s=90, c="black", zorder=6, label="Eksisting")
        ax.set_title(f"S = {s_km:g} km", fontsize=10)
        ax.set_xlabel(f"{dist_label} (km)  [minimalkan]")
        ax.set_ylabel("Cakupan penduduk (%)  [maksimalkan]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Perbandingan dengan Benchmark — Model {model_name}", fontweight="bold", fontsize=13)
    fig.tight_layout()
    return fig

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=".", help="folder data_desa.csv, nias_dem_raw.npz, desa_nias.geojson")
    ap.add_argument("--out-dir", default="hasil_percobaan5", help="folder keluaran")
    ap.add_argument("--n-run", type=int, default=N_RUN_DEFAULT, help="jumlah run NSGA-II per skenario")
    ap.add_argument("--show", action="store_true", help="tampilkan jendela gambar (selain menyimpan)")
    ap.add_argument("--milp", action="store_true", help="jalankan MILP eksak ε-constraint (benchmark opsional)")
    ap.add_argument("--milp-time", type=float, default=60.0, help="batas waktu (detik) per solve MILP")
    ap.add_argument("--milp-points", type=int, default=5, help="jumlah titik ε pada front MILP")
    return ap.parse_args()


def main():
    args = parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    fig_dir, tab_dir = out_dir / "visualisasi", out_dir / "tabel"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    vil = load_villages(data_dir / "data_desa.csv")
    raw = np.load(data_dir / "nias_dem_raw.npz")
    terrain = load_terrain(raw, vil.n)
    df = vil.df
    df["lat_f"], df["lon_f"], df["populasi_f"] = vil.lat, vil.lon, vil.pop
    df["ada_fasilitas_i"] = df["ada_fasilitas"].astype(int)
    df["elevasi_mdpl"] = np.round(terrain.elev, 1)
    df["slope_deg"] = np.round(terrain.slope_deg, 2)
    df["slope_pct"] = np.round(terrain.slope_pct, 1)
    df["kelas_medan"] = classify_terrain(terrain.slope_deg)
    df["layak_kandidat"] = (~vil.exists) & (terrain.slope_deg <= MAX_SLOPE_DEG)
    df[["id", "nama", "kecamatan", "lat_f", "lon_f", "populasi_f", "ada_fasilitas_i", "elevasi_mdpl",
        "slope_deg", "slope_pct", "kelas_medan", "layak_kandidat"]].to_csv(
        tab_dir / "data_desa_topografi.csv", index=False)

    gdf = load_geometry(data_dir / "desa_nias.geojson", df)
    gdf["elevasi_mdpl"], gdf["slope_deg"] = terrain.elev, terrain.slope_deg

    cand_flat = np.flatnonzero(~vil.exists)
    cand_topo = np.flatnonzero(df["layak_kandidat"].to_numpy())
    print(f"Desa={vil.n} | existing={int(vil.exists.sum())} | total penduduk={vil.total_pop:,.0f}")
    print(f"Elevasi (mdpl): min={terrain.elev.min():.1f} | median={np.median(terrain.elev):.1f} | maks={terrain.elev.max():.1f}")
    print(f"Lereng (deg)  : min={terrain.slope_deg.min():.2f} | median={np.median(terrain.slope_deg):.2f} | maks={terrain.slope_deg.max():.2f}")
    print(f"Kandidat      : {len(cand_flat)} desa -> layak bangun (lereng <= {MAX_SLOPE_DEG:g}°): {len(cand_topo)} "
          f"(tereliminasi {len(cand_flat) - len(cand_topo)}) | K_MAX={K_MAX}")
    print(df["kelas_medan"].value_counts().rename_axis("Kelas Medan").to_frame("Jumlah Desa"), "\n")

    d_flat = haversine_matrix(vil.lat, vil.lon)
    d_eff, info = effective_distance_matrix(d_flat, vil.lat, vil.lon, terrain.elev, raw)
    print_distance_report(d_flat, d_eff, info)
    print_initial_data_report(vil, df, cand_flat, cand_topo, d_flat, d_eff)

    print("\nVisualisasi:")
    save_fig(plot_terrain_overview(gdf, vil, terrain, info), fig_dir, "01_elevasi_lereng_rasio_deff.png", args.show)

    flat_probs = {s: Problem(d_flat, s, vil, cand_flat) for s in RADII}
    topo_probs = {s: Problem(d_eff, s, vil, cand_topo) for s in RADII}
    flat_res, topo_res = {}, {}
    for name, probs, results, dist_col in (("Datar", flat_probs, flat_res, "jarak_rata2_km"),
                                           ("Topografi", topo_probs, topo_res, "jarak_eff_km")):
        for s_km in RADII:
            t1 = time.time()
            print(f"\n[{name}] S = {s_km:g} km: {args.n_run} run NSGA-II ...")
            results[s_km] = run_experiment(probs[s_km], args.n_run, vil=vil)
            pareto_table(probs[s_km], results[s_km], dist_col).to_csv(
                tab_dir / f"pareto_{name.lower()}_S{s_km:g}km.csv", index=False)
            evolution_table(results[s_km], vil.total_pop, dist_col).to_csv(
                tab_dir / f"evolusi_front_{name.lower()}_S{s_km:g}km.csv", index=False)
            print_experiment(name, s_km, probs[s_km], results[s_km], dist_col.replace("_km", ""))
            print(f"  waktu: {time.time() - t1:.1f} detik")

    comp_df = cross_evaluate(flat_probs, topo_probs, flat_res, topo_res, vil, terrain)
    comp_df.to_csv(tab_dir / "perbandingan_datar_vs_topografi.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print("\nPerbandingan model datar vs topografi:\n", comp_df.to_string(index=False))

    print("\nVisualisasi:")
    for name, results, dist_label, prefix in (("Datar", flat_res, "Rata-rata jarak", "datar"),
                                              ("Topografi", topo_res, "Rata-rata jarak efektif", "topografi")):
        save_fig(plot_pareto_scatter(results, vil.total_pop, name, dist_label),
                 fig_dir, f"02_pareto_solusi_{prefix}.png", args.show)
        save_fig(plot_front_evolution(results, vil.total_pop, name, dist_label),
                 fig_dir, f"03_evolusi_front_{prefix}.png", args.show)

    save_fig(plot_allocation_maps(vil, topo_probs, topo_res, "Topografi", "jarak eff"),
             fig_dir, "04_peta_alokasi_topografi.png", args.show)
    save_fig(plot_allocation_maps(vil, flat_probs, flat_res, "Datar", "jarak"),
             fig_dir, "05_peta_alokasi_datar.png", args.show)

    rows = []
    for s_km in RADII:
        res = topo_res[s_km]
        for key, *_ in SCENARIOS:
            rows += coverage_tables(vil, terrain, topo_probs[s_km], res["P"][res["picks"][key]], key, s_km, tab_dir)
    new_df = pd.DataFrame(rows)
    new_df.to_csv(tab_dir / "puskesmas_baru_topografi.csv", index=False)
    print("\nPuskesmas baru, solusi K (kompromi):")
    print(new_df[new_df["Solusi"] == "kompromi"].drop(columns="Solusi")
          .sort_values(["S (km)", "Penduduk Dilayani"], ascending=[True, False]).to_string(index=False))

    models = (("Datar", flat_probs, flat_res, "Rata-rata jarak", "datar"),
              ("Topografi", topo_probs, topo_res, "Rata-rata jarak efektif", "topografi"))
    print("\nLog percobaan & evaluasi pipeline:")
    log_df = pd.concat([log_table(n, s, p[s], r[s]) for n, p, r, *_ in models for s in RADII], ignore_index=True)
    log_df.to_csv(tab_dir / "log_percobaan.csv", index=False)
    summ = mean_std_table(log_df)
    summ.to_csv(tab_dir / "log_percobaan_ringkasan.csv", index=False)
    stage_df = pd.concat(
        [stage_table(n, s, p[s], r[s]) for n, p, r, *_ in models for s in RADII],
        ignore_index=True
    )
    stage_df.to_csv(tab_dir / "evaluasi_tahapan_pipeline.csv", index=False)
    print("\nEVALUASI SETIAP TAHAP PIPELINE NSGA-II:")
    with pd.option_context("display.width", 250, "display.max_columns", None,
                           "display.max_rows", None):
        for model_name in ("Datar", "Topografi"):
            for radius in RADII:
                print("\n" + "=" * 88)
                print(f"PIPELINE {model_name.upper()} | S = {radius:g} KM")
                print("=" * 88)
                subset = stage_df[(stage_df["Model"] == model_name) &
                                  (stage_df["S (km)"] == radius)]
                for tahap in subset["Tahapan"].drop_duplicates():
                    print(f"\n>>> {tahap}")
                    bagian = subset[subset["Tahapan"] == tahap]
                    print(bagian[["Metrik", "Rata-rata ± std"]].to_string(index=False))
    pd.concat([gen_log_table(n, s, r[s]) for n, p, r, *_ in models for s in RADII],
              ignore_index=True).to_csv(tab_dir / "log_per_generasi.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(summ.to_string(index=False))
    for n, p, r, dl, prefix in models:
        save_fig(plot_convergence(r, vil.total_pop, n, dl), fig_dir, f"06_konvergensi_{prefix}.png", args.show)
        save_fig(plot_front_size(r, n), fig_dir, f"07_ukuran_front1_{prefix}.png", args.show)

    rep_df = pd.concat([representative_table(n, p, r) for n, p, r, *_ in models], ignore_index=True)
    rep_df.to_csv(tab_dir / "solusi_representatif.csv", index=False)
    bk = [breakdown_tables(n, vil, df["kelas_medan"], p, r) for n, p, r, *_ in models]
    pd.concat([b[0] for b in bk], ignore_index=True).to_csv(tab_dir / "cakupan_per_kecamatan.csv", index=False)
    pd.concat([b[1] for b in bk], ignore_index=True).to_csv(tab_dir / "cakupan_per_kelas_medan.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print("\nSolusi representatif & pemakaian anggaran:\n", rep_df.to_string(index=False))
    if HAVE_MILP:
        try:
            cons = pd.concat([milp_consistency(n, p, r, 30.0) for n, p, r, *_ in models], ignore_index=True)
            cons.to_csv(tab_dir / "konsistensi_fitness_milp.csv", index=False)
            print(f"\nKonsistensi f1/f2 GA vs MILP assignment: {int(cons['Konsisten (f1 sama)'].sum())}/{len(cons)} solusi f1 identik; "
                  f"selisih f1 maks = {cons['Selisih f1 (%)'].abs().max():.3f}%")
        except Exception as e:                           # MILP tidak boleh menggagalkan seluruh pipeline
            print(f"\n(Cek konsistensi MILP dilewati: {e})")

    print("\nBenchmark (random search, greedy" + (", MILP" if args.milp and HAVE_MILP else "") + ") ...")
    bench_rows = []
    for n, p, r, dl, prefix in models:
        bdata = {}
        for s_km in RADII:
            prob, res = p[s_km], r[s_km]
            n_eval = max(int(np.mean([o["evals"] for o in res["runs"]])), 1)
            rand = [run_random_search(prob, n_eval, seed) for seed in range(args.n_run)]
            greedy = run_greedy(prob)
            milp_out = None
            if args.milp and HAVE_MILP:
                try:
                    milp_out = run_milp_front(prob, res["F"], args.milp_points, args.milp_time)
                    milp_out["table"].to_csv(tab_dir / f"milp_epsilon_{prefix}_S{s_km:g}km.csv", index=False)
                except Exception as e:
                    print(f"  (MILP {n} S={s_km:g} dilewati: {e})")
            bench_rows.append(benchmark_table(n, s_km, prob, res, rand, greedy, milp_out))
            Fr = np.vstack([x["F"] for x in rand])
            bdata[s_km] = {"random_F": Fr[pareto_filter_2d(Fr)], "greedy_F": greedy["F_steps"],
                           "nsga_F": res["F"], "base": res["base"],
                           "milp_F": None if milp_out is None else milp_out["F"]}
            print(f"  [{n}] S = {s_km:g} km selesai (n_eval random = {n_eval:,})")
        save_fig(plot_benchmark(bdata, vil.total_pop, n, dl), fig_dir, f"08_benchmark_{prefix}.png", args.show)
    bench_df = pd.concat(bench_rows, ignore_index=True)
    bench_df.to_csv(tab_dir / "benchmark.csv", index=False)
    with pd.option_context("display.width", 280, "display.max_columns", None):
        print("\n", bench_df.to_string(index=False))

    print(f"\nSelesai dalam {time.time() - t0:.1f} detik.")
    print(f"Gambar : {fig_dir.resolve()}")
    print(f"Tabel  : {tab_dir.resolve()}")


if __name__ == "__main__":
    main()