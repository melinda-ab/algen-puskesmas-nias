# Faskes Nias Terpadu

> Di mana sebaiknya puskesmas berikutnya dibangun di Kabupaten Nias, supaya paling banyak warga terjangkau tanpa membuat anggaran jebol?

Website ini membantu menjawab pertanyaan itu. Pilih berapa puskesmas yang ingin dibangun (atau berapa anggarannya), lalu algoritma genetika **NSGA-II** akan mencarikan lokasi desa yang paling masuk akal dengan memperhitungkan **kontur tanah**, karena 1 km di lereng curam jelas tidak sama dengan 1 km di jalan datar.

![Tampilan Faskes Nias Terpadu](docs/tampilan.png)

---

## Daftar isi
1. [Instalasi dan menjalankan](#instalasi-dan-menjalankan)
2. [Cara penggunaan](#cara-penggunaan)
3. [Membaca hasil](#membaca-hasil)
4. [Alur model](#alur-model)
5. [Pemecahan masalah](#pemecahan-masalah)
6. [Dokumentasi teknis](#dokumentasi-teknis)
7. [Keterbatasan](#keterbatasan)

---

## Instalasi dan menjalankan

**Yang dibutuhkan:** Python 3.9 atau lebih baru, dan koneksi internet (untuk peta dasar, font, dan Leaflet).

```bash
pip install -r requirements.txt
python dev.py
```

Lalu buka **http://localhost:8000** di browser.

---

## Cara penggunaan

1. **Pilih cara input.** Jumlah puskesmas atau anggaran.
2. **Tentukan angkanya.** Ketik langsung, pakai tombol +/−, atau pilih Pilihan Cepat. Angka ini adalah **batas maksimum**. Kalau model menemukan solusi yang lebih hemat unit, panel hasil akan menulis misalnya "Solusi ini memakai 5 dari maksimal 6 unit".
3. **Pilih radius layanan.** 3 km atau 5 km.
4. **Klik Mulai Analisis** dan tunggu sekitar 7 detik. Tombolnya berubah menjadi "Menganalisis...".
5. **Baca panel hasil.** Panel input diganti panel hasil. Solusi **Kompromi** terbuka lebih dulu, dan peta otomatis pindah ke layer **Layanan**. Tab di bagian atas panel untuk berpindah ke **Cakupan Maks** atau **Jarak Minimal**.
6. **Lihat empat kartu ringkasan:** Puskesmas Terbangun, Anggaran Pembangunan, Desa Tercakup, dan Total Populasi.
7. **Telusuri daftar puskesmas tambahan.** Tiap puskesmas punya kartu berisi tabel desa yang dilayani beserta populasinya.
   - Klik pin sebuah puskesmas di peta: desa-desa yang dilayaninya disorot, lingkarannya menebal, dan kartunya di panel ikut ditandai.
   - Klik tombol panah di kartu: hasilnya sama, ditambah peta memperbesar wilayah layanannya dan membuka kartu info pin.
   - Klik sebuah baris desa di tabel: peta terbang ke desa itu dan kartu infonya terbuka.
8. **Coba skenario lain.** Klik tombol bulat berikon panah berputar (di bawah tombol zoom, kanan atas). Hasil dibersihkan dan formulir muncul lagi. Cocok untuk membandingkan, misalnya 6 unit vs 8 unit, atau radius 3 km vs 5 km.

---

## Membaca hasil

Model tidak memberi satu jawaban tunggal, karena tujuan yang baik sering saling tarik-menarik. Memaksimalkan cakupan biasanya membuat jarak rata-rata membesar, dan sebaliknya. Maka hasilnya dibagi menjadi tiga pilihan:

| Solusi | Cocok kalau ingin... |
|---|---|
| **Cakupan Maks** | Sebanyak mungkin penduduk terjangkau. |
| **Kompromi** | Keseimbangan antara cakupan dan jarak. Titik awal yang aman. |
| **Jarak Minimal** | Jarak rata-rata sependek mungkin. |

Sebagai gambaran, ini hasil satu kali uji untuk **6 unit, radius 3 km**:

| Solusi | Penduduk tercakup | Rata-rata jarak efektif |
|---|---|---|
| Tanpa tambahan (hanya puskesmas lama) | 38,4% | 1,62 km |
| Cakupan Maks | 61,6% | 1,62 km |
| Kompromi | 52,5% | 1,41 km |
| Jarak Minimal | 41,3% | 1,30 km |

Perhatikan baris terakhir: jaraknya paling pendek, tetapi cakupannya paling kecil. Itulah kenapa dua angka ini harus dibaca berpasangan.

Hal-hal lain yang perlu diingat:

- **Baca jarak bersama cakupan.** Jarak Minimal menghitung rata-rata hanya dari desa yang *terlayani*. Jadi jaraknya bisa tampak paling kecil padahal cakupannya paling sedikit. Angka jarak yang bagus belum tentu berarti hasilnya bagus.
- **Cakupan sudah termasuk puskesmas lama.** Desa yang terlayani puskesmas lama ikut dihitung. Panel hasil menampilkan pembandingnya, yaitu cakupan "tanpa tambahan", supaya kelihatan seberapa besar perbaikan dari puskesmas baru.
- **Jumlah unit bisa lebih sedikit dari yang diminta.** Angka yang diisi adalah batas atas, bukan target wajib.
- **Daftar puskesmas baru** diurutkan dari yang melayani penduduk terbanyak.
- **Angka bisa sedikit bergeser antar analisis.** Website memakai 5 kali run supaya cepat, jadi hasilnya bisa sedikit berbeda dari 30 run di model aslinya (lihat [perbedaan dengan percobaan3.py](#perbedaan-website-dengan-percobaan3py)).

---

## Alur model

Bagian ini untuk yang penasaran apa yang terjadi setelah tombol **Mulai Analisis** ditekan.

```mermaid
flowchart TD
    A["Form di browser<br/>(jumlah atau anggaran, radius)"] --> B["app.js<br/>POST /api/optimize<br/>{jumlah, radius}"]
    B --> C["api/optimize.py<br/>cek input"]
    C -->|tidak valid| X["Status 400"]
    C --> D["model/model.py<br/>jalankan(jumlah, radius)"]
    N["model/data_model.npz<br/>dimuat sekali saat server menyala"] -.-> D
    D --> E["Siapkan masalah<br/>daftar desa tetangga dalam radius<br/>(memakai jarak efektif)"]
    E --> F["NSGA-II dijalankan 5 kali<br/>(seed 0 sampai 4)"]
    F --> G["Gabungkan semua hasil,<br/>ambil front Pareto"]
    G --> H["Pilih 3 solusi<br/>Cakupan Maks, Kompromi, Jarak Minimal"]
    H --> I["Rinci tiap solusi:<br/>desa dialokasikan ke puskesmas terdekat dalam radius"]
    I --> J["JSON: solusi + tanpa_tambahan"]
    J --> K["app.js menggambar<br/>panel hasil, pin, warna desa, radius"]
```

Versi singkatnya:

1. **Input masuk.** Form mengirim `jumlah` dan `radius` ke endpoint `/api/optimize`.
2. **Dicek dulu.** Input yang tidak masuk akal ditolak dengan status `400`.
3. **Data sudah siap.** `model/data_model.npz` dimuat satu kali saat server menyala. Isinya 170 desa, 11 puskesmas lama, 130 desa kandidat lokasi baru, dan matriks jarak efektif antar desa.
4. **Pencarian lokasi.** Satu "kromosom" adalah daftar 130 kandidat, bernilai 1 kalau desa itu dibangun puskesmas. Jumlah yang bernilai 1 selalu antara 1 dan batas maksimum yang diminta. NSGA-II memulai dengan 100 kromosom acak, lalu tiap generasi melakukan seleksi, persilangan (peluang 0,8), dan mutasi. Dua tujuan dikejar bersamaan: penduduk tercakup (dimaksimalkan) dan rata-rata jarak efektif (diminimalkan). Satu run berhenti di generasi ke-200, atau lebih awal kalau kualitas front Pareto tidak membaik selama 30 generasi.
5. **Gabung dan pilih.** Hasil 5 run digabung, diambil solusi yang tidak didominasi (front Pareto), lalu dipilih tiga wakil: Cakupan Maks, Kompromi, dan Jarak Minimal.
6. **Alokasi desa.** Tiap desa dilayani puskesmas aktif terdekat yang masih dalam radius, termasuk puskesmas lama. Pembanding "tanpa tambahan" dihitung dengan cara yang sama tanpa puskesmas baru.
7. **Tampil di peta.** JSON dibaca `app.js`, lalu digambar sebagai panel hasil, pin, warna desa, lingkaran radius, dan garis penghubung.

### Ringkasan model

| Hal | Penjelasan |
|---|---|
| Objektif | Memaksimalkan penduduk tercakup, meminimalkan rata-rata jarak efektif. |
| Jarak efektif | Jarak garis lurus antar desa dikoreksi kemiringan lereng dengan fungsi Tobler, memakai profil elevasi 10 segmen. Ini **bukan** jarak jalan. |
| Kandidat lokasi | Desa tanpa puskesmas dengan lereng maksimal 12° (130 desa). |
| Alokasi desa | Ke puskesmas terdekat yang ada dalam radius. |
| Kapasitas | Tidak ada batas kapasitas puskesmas, sama seperti di model aslinya. |
| Parameter NSGA-II | Populasi 100, maksimal 200 generasi, berhenti lebih awal setelah 30 generasi tanpa perbaikan, peluang crossover 0,8, peluang mutasi swap 0,3. |

---

## Pemecahan masalah

| Gejala | Kemungkinan penyebab dan jalan keluarnya |
|---|---|
| Peta tidak muncul, ada pesan "Data peta gagal dimuat. Jalankan lewat: python dev.py" | Halaman dibuka langsung dari file. Jalankan `python dev.py` dan buka http://localhost:8000. |
| Pesan "Analisis gagal. Cek server/model lalu coba lagi." | Server tidak berjalan, atau model mengalami error. Lihat terminal tempat `dev.py` berjalan, rincian error dicetak di sana. |
| Desa tampil tetapi peta dasar abu-abu atau kosong | Peta dasar (Esri) dan Leaflet dimuat dari internet. Cek koneksi. |
| `ModuleNotFoundError: numpy` | Jalankan `pip install -r requirements.txt`. |
| Hasil berbeda dari analisis sebelumnya | Wajar, algoritma genetika punya unsur acak. Lihat [Membaca hasil](#membaca-hasil). |

---

## Dokumentasi teknis

### Struktur folder

```
faskes-nias/
├── public/
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   └── data/
│       ├── desa.geojson
│       └── batas.geojson
├── api/
│   └── optimize.py
├── model/
│   ├── percobaan3.py
│   ├── model.py
│   └── data_model.npz
├── data/
│   ├── data_desa.csv
│   └── nias_dem_raw.npz
├── docs/
│   └── tampilan.png
├── scripts/
│   └── siapkan_data.py
├── dev.py
├── requirements.txt
├── vercel.json
└── .gitignore
```

### API

**Request** `POST /api/optimize`

```json
{ "jumlah": 10, "radius": 3 }
```

| Field | Arti | Nilai |
|---|---|---|
| `jumlah` | Maksimum puskesmas baru | 1 sampai 130 (jumlah desa kandidat) |
| `radius` | Radius layanan (km) | 3 atau 5 |

**Response** (dipersingkat)

```json
{
  "solusi": {
    "kompromi": {
      "puskesmas": [{ "id": "id_desa_lokasi", "desa_tercakup": ["id_desa"] }],
      "puskesmas_lama": [{ "id": "id_desa_lokasi", "desa_tercakup": ["id_desa"] }],
      "tercakup": ["id_desa"],
      "jarak_km": 1.3
    },
    "cakupan_maks": {},
    "jarak_min": {}
  },
  "tanpa_tambahan": { "tercakup": ["id_desa"], "jarak_km": 1.0 }
}
```

- `puskesmas` hanya berisi puskesmas **baru**, urut dari penduduk terlayani terbanyak.
- `puskesmas_lama` berisi desa yang dilayani tiap puskesmas lama.
- `tercakup` berisi semua desa terlayani, **termasuk oleh puskesmas lama**.
- Input tidak valid menghasilkan status `400`, error pada model menghasilkan `500`.

### Perbedaan website dengan `percobaan3.py`

| Parameter | `percobaan3.py` | Website | Diatur di |
|---|---|---|---|
| Jumlah run | 30 (`N_RUN`) | 5 | `JUMLAH_RUN` di `model.py` |
| Maksimum unit baru | 12 (`K_MAX`, anggaran Rp 50 M) | Sesuai input pengguna | Form website |

Dengan 5 run, angka hasil bisa **sedikit berbeda** dari 30 run. Contoh untuk 12 unit, radius 3 km: Cakupan Maks 73,95% (5 run) dan 74,95% (30 run). Untuk laporan, samakan jumlah run yang dipakai. 30 run membutuhkan sekitar 45 sampai 50 detik per analisis di mesin uji 2 core.

Karena `K_MAX` adalah variabel global di `percobaan3.py`, analisis dijalankan bergantian (ada kunci di `model.py`). Dua permintaan yang masuk bersamaan akan antre, bukan saling menimpa.

### Mengganti model atau data

1. Ganti `model/percobaan3.py`, atau file di folder `data/`.
2. Jika data atau perhitungan jarak berubah, siapkan `data/desa_nias.geojson` (poligon batas desa), lalu:

   ```bash
   pip install numpy pandas scipy matplotlib geopandas
   python scripts/siapkan_data.py
   ```

---

## Keterbatasan

Simulasi ini alat bantu berpikir, bukan keputusan final. Beberapa hal yang sebaiknya diketahui:

- Lingkaran radius di peta adalah jarak garis lurus, sedangkan layanan dihitung dari jarak efektif. Jadi ada desa yang tampak di dalam lingkaran tetapi tidak terlayani, atau sebaliknya.
- Elevasi dan kemiringan adalah **satu nilai per desa**, bukan relief seluruh wilayah desa.
- Marker diletakkan di titik koordinat desa, bukan di lokasi gedung puskesmas.
- Titik 5 desa berada di luar batas poligonnya dan perlu dicek ke sumber data: Dahadano Botombawo, Hilimbana, Holi, Orahua Faondrato, Tuhegafoa I.
