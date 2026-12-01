const BIAYA = 4;                       // Rp miliar per puskesmas
const API = "/api/optimize";           // sambungan ke model (lihat README)
const WARNA_KEC = { Botomuzoi: "#e8ae78", Hiliduho: "#d98f8f", Hiliserangkai: "#ac92be", Gido: "#97be7a",
  "Sogae'adu": "#cfcfc7", Idanogawo: "#cfbcab", Bawolato: "#8ba5bc", Ulugawo: "#b5ddd6",
  "Somolo-molo": "#dedea8", "Ma'u": "#eccdd1" };
const LAYER = {
  kecamatan: { warna: p => WARNA_KEC[p.kecamatan], legenda: Object.entries(WARNA_KEC) },
  elevasi: { warna: p => skala(p.elevasi, [[50, 0], [150, 1], [250, 2], [350, 3], [Infinity, 4]]),
    legenda: ["0–49", "50–149", "150–249", "250–349", "≥ 350"].map((t, i) => [t + " mdpl", tanah(i)]) },
  lereng: { warna: p => ({ D: "#8fc77e", B: "#f2c14e", C: "#c65f3a" })[p.kelas_medan[0]],
    legenda: [["Datar/Landai (<5°)", "#8fc77e"], ["Bergelombang (5–12°)", "#f2c14e"], ["Curam (>12°)", "#c65f3a"]] },
};
const TAK_TERLAYANI = "#c8ab98";        // cokelat susu, beda dari semua warna pastel
// palet pastel [isi desa, garis & lingkaran]
const PASTEL = [["#f7a8c4", "#c0245e"], ["#ffc3a0", "#d9733f"], ["#ffe08a", "#b88a12"], ["#bfe3a1", "#5e9440"],
  ["#a5e1d3", "#2f8f7c"], ["#aed4f7", "#3b7cb8"], ["#bdbaf2", "#6560c4"], ["#dcb8ee", "#9553b5"], ["#ffaaa5", "#c9534d"]];
LAYER.layanan = { warna: p => layanan?.get(p.id)?.warna[0] ?? TAK_TERLAYANI,
  legenda: [["Warna = puskesmas", "linear-gradient(90deg,#f7a8c4,#ffe08a,#a5e1d3,#bdbaf2)"], ["Tidak terlayani", TAK_TERLAYANI]] };
// pilih warna yang pemakaian terdekatnya paling jauh, supaya puskesmas bertetangga tidak kembar
function pilihWarna(lokasi) {
  const hasil = [];
  lokasi.forEach(a => {
    const jarak = PASTEL.map((_, w) => Math.min(Infinity, ...hasil.map((h, i) =>
      h === w ? Math.hypot(a.lat - lokasi[i].lat, a.lon - lokasi[i].lon) : Infinity)));
    hasil.push(jarak.indexOf(Math.max(...jarak)));
  });
  return hasil.map(w => PASTEL[w]);
}
function tanah(i) { return ["#4f9d69", "#b5cf6b", "#ecd57a", "#c98b4a", "#7a4a2e"][i]; }
function skala(nilai, batas) { return tanah(batas.find(([maks]) => nilai < maks)[1]); }

const IKON = {
  logo: '<path d="M11 14h2a2 2 0 0 0 0-4h-3c-.6 0-1.1.2-1.4.6L3 16m11.45-2.61 5.05-4.69C20.2 8 21 6.85 21 5.75a2.75 2.75 0 0 0-4.8-1.84.28.28 0 0 1-.4 0A2.75 2.75 0 0 0 11 5.75c0 1.2.8 2.25 1.5 2.95L16 11.95M2 15l6 6m-1-1 1.6-1.4c.3-.4.8-.6 1.4-.6h4c1.1 0 2.1-.4 2.8-1.2l4.6-4.4a1 1 0 0 0-2.75-2.91"/>',
  hospital: '<path d="M12 7v4m2 10v-3a2 2 0 0 0-4 0v3m4-12h-4m8 2h2a2 2 0 0 1 2 2v6a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-9a2 2 0 0 1 2-2h2m12 11V5a2 2 0 0 0-2-2H8a2 2 0 0 0-2 2v16"/>',
  coins: '<path d="M13.74 17.74a6 6 0 1 1-7.48-7.48M15 6h1v4m-9.87 4.77.87-.5 2 3.46"/><circle cx="16" cy="8" r="6"/>',
  pin: '<path d="M20 10c0 5-5.54 10.19-7.4 11.8a1 1 0 0 1-1.2 0C9.54 20.19 4 15 4 10a8 8 0 0 1 16 0"/><circle cx="12" cy="10" r="3"/>',
  orang: '<path d="M18 21a8 8 0 0 0-16 0"/><circle cx="10" cy="8" r="5"/><path d="M22 20c0-3.37-2-6.5-4-8a5 5 0 0 0-.45-8.3"/>',
  bawah: '<path d="m6 9 6 6 6-6"/>',
  plus: '<path d="M5 12h14M12 5v14"/>', minus: '<path d="M5 12h14"/>', kanan: '<path d="m9 18 6-6-6-6"/>',
  repeat: '<path d="m17 2 4 4-4 4M3 11v-1a4 4 0 0 1 4-4h14M7 22l-4-4 4-4m14-1v1a4 4 0 0 1-4 4H3"/>',
};
const ikon = n => `<svg class="ikon" viewBox="0 0 24 24">${IKON[n]}</svg>`;
const $ = s => document.querySelector(s);
const $$ = s => document.querySelectorAll(s);
const angka = n => n.toLocaleString("id-ID");
$$("[data-icon]").forEach(e => e.innerHTML = ikon(e.dataset.icon));

/* ---------- Peta ---------- */
const map = L.map("map", { zoomControl: false, zoomSnap: .25 });
L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
  { attribution: "Peta dasar &copy; Esri dan kontributornya", maxZoom: 18 }).addTo(map);
map.attributionControl.setPosition("bottomleft");
$("#zoomIn").onclick = () => map.zoomIn();
$("#zoomOut").onclick = () => map.zoomOut();

const desa = {}, poligon = {};         // id -> data / layer peta
const hasilLayer = L.layerGroup().addTo(map);
let layerAktif = "kecamatan", tercakup = null, dipilih = new Set();
let layanan = null;                    // id desa -> puskesmas yang melayani
// lapisan radius di atas desa, tapi tidak menghalangi klik
Object.assign(map.createPane("radius").style, { zIndex: 450, pointerEvents: "none" });
const radiusLayer = L.layerGroup().addTo(map);

function gaya(f) {
  const id = f.properties.id, pilih = dipilih.has(id), pudar = tercakup && !tercakup.has(id);
  return { fillColor: LAYER[layerAktif].warna(f.properties), fillOpacity: pilih ? .95 : pudar && layerAktif !== "layanan" ? .3 : .85,
    color: pilih ? "#c0245e" : "#fff", weight: pilih ? 3 : 1 };
}
const warnaiUlang = () => Object.values(poligon).forEach(l => {
  l.setStyle(gaya(l.feature));
  if (dipilih.has(l.feature.properties.id)) l.bringToFront();
});

function popup(p) {
  return `<b>${p.nama}</b><br>Kec. ${p.kecamatan}<br>Populasi: ${angka(p.populasi)} jiwa<br>
    Elevasi: ${angka(p.elevasi)} mdpl<br>Kemiringan: ${angka(p.slope_deg)}° (${angka(p.slope_pct)}%)<br>
    Medan: ${p.kelas_medan}<br>${p.ada_fasilitas ? "Sudah ada puskesmas" : p.layak ? "Layak jadi kandidat" : "Tidak layak jadi kandidat"}`;
}

function marker(p, jenis, judul) {
  const icon = L.divIcon({ className: "", iconSize: [30, 30], iconAnchor: [15, jenis === "baru" ? 36 : 15],
    popupAnchor: [0, jenis === "baru" ? -34 : -14],
    html: `<div class="marker ${jenis}">${ikon(jenis === "baru" ? "plus" : "hospital")}</div>` });
  return L.marker([p.lat, p.lon], { icon, title: judul, zIndexOffset: jenis === "baru" ? 500 : 0 })
    .bindPopup(`<b>${judul}</b><hr>${popup(p)}`);
}

$$(".lipat").forEach(b => b.onclick = () =>
  b.setAttribute("aria-expanded", !b.closest(".card").classList.toggle("ciut")));
if (innerWidth <= 760) $(".legenda .lipat").click();   // di HP legenda awalnya terlipat

// batas kabupaten: luar wilayah diputihkan, tepinya diberi garis tebal
Object.assign(map.createPane("batas").style, { zIndex: 420, pointerEvents: "none" });
fetch("data/batas.geojson").then(r => { if (!r.ok) throw r.status; return r.json(); }).then(b => {
  const cincin = b.geometry.coordinates.map(bagian => bagian[0].map(([x, y]) => [y, x]));
  const dunia = [[-85, -180], [85, -180], [85, 180], [-85, 180]], opsi = { pane: "batas", interactive: false };
  L.polygon([dunia, ...cincin], { ...opsi, stroke: false, fillColor: "#fff", fillOpacity: .5 }).addTo(map);
  L.polygon(cincin.map(c => [c]), { ...opsi, color: "#7d1840", weight: 2.5, fill: false }).addTo(map);
}).catch(err => console.error("Batas kabupaten gagal dimuat", err));

function gambarLegenda() {
  $("#warna").innerHTML = LAYER[layerAktif].legenda
    .map(([t, w]) => `<li><i class="kotakwarna" style="background:${w}"></i>${t}</li>`).join("");
}
function gantiLayer(nama) {
  layerAktif = nama;
  $$("[data-layer]").forEach(x => x.classList.toggle("aktif", x.dataset.layer === nama));
  gambarLegenda(); warnaiUlang();
}
$$("[data-layer]").forEach(b => b.onclick = () => gantiLayer(b.dataset.layer));
$("#cekRadius").onchange = e => e.target.checked ? radiusLayer.addTo(map) : radiusLayer.remove();

// lingkaran radius + garis dari tiap desa ke puskesmas yang melayaninya
function gambarLayanan(semua, km) {
  radiusLayer.clearLayers();
  layanan = new Map();
  const lingkaran = {};
  semua.forEach(({ id, desa_tercakup, nama, warna }) => {
    const pusat = [desa[id].lat, desa[id].lon], opsi = { pane: "radius", interactive: false, color: warna[1] };
    lingkaran[id] = L.circle(pusat, { ...opsi, radius: km * 1000, weight: 2, dashArray: "2 7", fillColor: warna[0], fillOpacity: .12 })
      .addTo(radiusLayer);
    desa_tercakup.forEach(d => {
      layanan.set(d, { nama, warna });
      const titik = [desa[d].lat, desa[d].lon];
      L.polyline([titik, pusat], { ...opsi, weight: 1.8, opacity: .85 }).addTo(radiusLayer);
      L.circleMarker(titik, { ...opsi, radius: 3, weight: 1.8, fillColor: "#fff", fillOpacity: 1 })
        .addTo(radiusLayer);
    });
  });
  return lingkaran;
}
function perbaruiTooltip() {
  Object.entries(poligon).forEach(([id, l]) => l.setTooltipContent(!layanan ? desa[id].nama
    : `<b>${desa[id].nama}</b><br>${layanan.has(id) ? "Dilayani: " + layanan.get(id).nama : "Tidak terlayani"}`));
}
$("#simbol").innerHTML = [["lama", "hospital", "Puskesmas yang sudah ada"], ["baru", "plus", "Puskesmas tambahan (hasil analisis)"]]
  .map(([j, i, t]) => `<li><span class="marker ${j}">${ikon(i)}</span>${t}</li>`).join("")
  + '<li><i class="garisbatas"></i>Batas Kabupaten Nias</li>';
gambarLegenda();

fetch("data/desa.geojson").then(r => { if (!r.ok) throw r.status; return r.json(); }).then(geo => {
  const semua = L.geoJSON(geo, { style: gaya, onEachFeature: (f, l) => {
    const p = f.properties;
    desa[p.id] = p; poligon[p.id] = l;
    l.bindTooltip(p.nama, { sticky: true }).bindPopup(popup(p));
  } }).addTo(map);
  const sempit = innerWidth <= 760;
  map.fitBounds(semua.getBounds(), { paddingTopLeft: [sempit ? 10 : 470, 20], paddingBottomRight: [sempit ? 10 : 320, 20] });
  Object.values(desa).filter(p => p.ada_fasilitas).forEach(p => marker(p, "lama", `Puskesmas di ${p.nama}`).addTo(map));
}).catch(() => info("Data peta gagal dimuat. Jalankan lewat: python dev.py", true));

/* ---------- Form ---------- */
let mode = "jumlah", radius = 3;
const nilai = { jumlah: 10, anggaran: 40 };
const OPSI = {
  jumlah: { label: "Jumlah Puskesmas yang Dibangun", langkah: 1, min: 1, maks: 130, cepat: [2, 4, 6, 8],
    teks: n => `${n} Unit`, singkat: n => `${n} Unit` },
  anggaran: { label: "Anggaran Pembangunan", langkah: BIAYA, min: BIAYA, maks: 130 * BIAYA, cepat: [8, 16, 24, 32],
    teks: n => `Rp ${n} Miliar`, singkat: n => `Rp ${n} M` },
};
const unit = () => mode === "jumlah" ? nilai.jumlah : Math.floor(nilai.anggaran / BIAYA);
function info(teks, error) { $("#info").textContent = teks; $("#info").classList.toggle("error", !!error); }
function gambarForm(sedangKetik) {
  const o = OPSI[mode];
  $("#label").textContent = o.label;
  if (!sedangKetik) $("#nilai").value = o.teks(nilai[mode]);
  // pilihan cepat menyala hanya kalau angkanya sama dengan isi input
  $("#cepat").innerHTML = o.cepat.map(n => `<button type="button" data-cepat="${n}" aria-pressed="${n === nilai[mode]}"
    class="${n === nilai[mode] ? "aktif" : ""}">${o.singkat(n)}</button>`).join("");
  $$("[data-mode]").forEach(b => b.classList.toggle("aktif", b.dataset.mode === mode));
  info(mode === "jumlah" ? `Perkiraan biaya: Rp ${unit() * BIAYA} Miliar (Rp ${BIAYA} M per unit)`
    : `Cukup untuk ${unit()} puskesmas (Rp ${BIAYA} M per unit)`);
}
$("#form").onclick = e => {
  const b = e.target.closest("button");
  if (!b || b.id === "mulai") return;
  if (b.dataset.mode) mode = b.dataset.mode;
  if (b.dataset.radius) {
    radius = +b.dataset.radius;
    $$("[data-radius]").forEach(x => x.classList.toggle("aktif", x === b));
  }
  const o = OPSI[mode];
  if (b.dataset.step) nilai[mode] = Math.min(o.maks, Math.max(o.min, nilai[mode] + b.dataset.step * o.langkah));
  if (b.dataset.cepat) nilai[mode] = +b.dataset.cepat;
  gambarForm();
};
// input bisa diketik: saat fokus tinggal angka, saat selesai diberi satuan lagi
$("#nilai").onfocus = e => { e.target.value = nilai[mode]; setTimeout(() => e.target.select()); };
$("#nilai").oninput = e => {
  const o = OPSI[mode], angkaSaja = e.target.value.replace(/\D/g, "");
  e.target.value = angkaSaja;
  if (!angkaSaja) return;
  nilai[mode] = Math.min(o.maks, Math.max(o.min, +angkaSaja));
  gambarForm(true);
  if (+angkaSaja !== nilai[mode]) info(`Isi antara ${o.min} sampai ${o.maks}. Dipakai: ${o.teks(nilai[mode])}.`, true);
};
$("#nilai").onblur = () => gambarForm();
gambarForm();

/* ---------- Analisis & hasil ---------- */
$("#form").onsubmit = async e => {
  e.preventDefault();
  $("#nilai").blur();
  const tombol = $("#mulai"), diminta = unit();
  tombol.disabled = true; tombol.textContent = "Menganalisis..."; info("Algoritma genetika sedang berjalan, mohon tunggu.");
  try {
    const r = await fetch(API, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ jumlah: diminta, radius }) });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    analisis = { ...await r.json(), diminta, radius };
    gambarForm();
    tampilkan("kompromi");
  } catch (err) {
    console.error(err);
    info("Analisis gagal. Cek server/model lalu coba lagi.", true);
  } finally {
    tombol.disabled = false; tombol.textContent = "Mulai Analisis";
  }
};

const SOLUSI = { cakupan_maks: "Cakupan Maks", kompromi: "Kompromi", jarak_min: "Jarak Minimal" };
let analisis;
const jumlahPopulasi = ids => ids.reduce((t, id) => t + desa[id].populasi, 0);

function tampilkan(kunci) {
  const solusi = analisis.solusi[kunci], daftar = solusi.puskesmas, dasar = analisis.tanpa_tambahan;
  const semuaPopulasi = jumlahPopulasi(Object.keys(desa));
  const persen = ids => (jumlahPopulasi(ids) / semuaPopulasi * 100).toLocaleString("id-ID", { maximumFractionDigits: 1 });
  const warna = pilihWarna([...daftar, ...solusi.puskesmas_lama].map(h => desa[h.id]));
  const lokasi = daftar.map((h, i) => ({ no: String(i + 1).padStart(2, "0"), p: desa[h.id], warna: warna[i],
    cakupan: h.desa_tercakup.map(id => desa[id]) }));
  tercakup = new Set(solusi.tercakup);
  const populasi = jumlahPopulasi(solusi.tercakup);
  const stat = [["Puskesmas Terbangun", "hospital", `${lokasi.length} Unit`],
    ["Anggaran Pembangunan", "coins", `Rp ${lokasi.length * BIAYA} Miliar`],
    ["Desa Tercakup", "pin", `${tercakup.size} Desa`], ["Total Populasi", "orang", `${angka(populasi)} Jiwa`]];

  $("#hasil").innerHTML = `<div class="tabs solusi">${Object.entries(SOLUSI).map(([k, t]) =>
      `<button data-solusi="${k}" class="${k === kunci ? "aktif" : ""}">${t}</button>`).join("")}</div>
    <div class="statistik">${stat.map(([t, i, v]) =>
      `<article class="kotak"><div><span>${t}</span>${ikon(i)}</div><strong>${v}</strong></article>`).join("")}</div>
    <div class="daftar"><p class="ringkasan">Radius ${analisis.radius} km. Cakupan <b>${persen(solusi.tercakup)}%</b> penduduk
      (tanpa tambahan: ${persen(dasar.tercakup)}%), rata-rata jarak efektif <b>${angka(solusi.jarak_km)} km</b>.
      Desa dan populasi tercakup sudah termasuk layanan puskesmas lama.
      ${lokasi.length < analisis.diminta ? `Solusi ini memakai ${lokasi.length} dari maksimal ${analisis.diminta} unit.` : ""}</p>
    ${lokasi.map((l, i) => `<div class="item" data-i="${i}">
      <div class="judul"><div><h2><i class="kotakwarna" style="background:${l.warna[0]}"></i>Puskesmas ${l.no} | ${l.p.nama}</h2>
        <p>Kec. ${l.p.kecamatan} · ${angka(l.p.elevasi)} mdpl · lereng ${angka(l.p.slope_deg)}°</p></div>
        <button aria-label="Lihat lokasi">${ikon("kanan")}</button></div>
      <table><thead><tr><th>Desa Tercakup</th><th>Populasi Desa</th></tr></thead><tbody>
        ${l.cakupan.map(d => `<tr data-id="${d.id}"><td>${d.nama}</td><td>${angka(d.populasi)}</td></tr>`).join("")}
        ${l.cakupan.length ? "" : "<tr><td>Tidak ada desa yang dialokasikan</td><td></td></tr>"}
      </tbody></table></div>`).join("")}</div>`;

  const lingkaran = gambarLayanan([
    ...daftar.map((h, i) => ({ ...h, warna: lokasi[i].warna, nama: `Puskesmas ${lokasi[i].no} (tambahan)` })),
    ...solusi.puskesmas_lama.map((h, i) => ({ ...h, warna: warna[daftar.length + i],
      nama: `Puskesmas di ${desa[h.id].nama} (lama)` })),
  ], analisis.radius);
  perbaruiTooltip();
  const pertama = $("[data-layer=layanan]").hidden;
  $("[data-layer=layanan]").hidden = false; $("#opsiRadius").hidden = false;

  hasilLayer.clearLayers();
  const markers = lokasi.map((l, i) => marker(l.p, "baru", `Puskesmas ${l.no} (tambahan)`)
    .on("click", () => pilih(i)).addTo(hasilLayer));
  function pilih(i) {
    dipilih = new Set(daftar[i].desa_tercakup); warnaiUlang();
    Object.entries(lingkaran).forEach(([id, c]) => c.setStyle(id === daftar[i].id
      ? { weight: 3.5, fillOpacity: .28, dashArray: null } : { weight: 2, fillOpacity: .12, dashArray: "2 7" }));
    $$(".item[data-i]").forEach(e => e.classList.toggle("dipilih", +e.dataset.i === i));
    $(`.item[data-i="${i}"]`).scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
  $("#hasil").onclick = e => {
    const tab = e.target.closest("[data-solusi]");
    if (tab) { map.closePopup(); return tampilkan(tab.dataset.solusi); }
    const baris = e.target.closest("tr[data-id]"), tombol = e.target.closest(".judul button");
    if (baris) {
      const l = poligon[baris.dataset.id];
      map.flyToBounds(l.getBounds(), { maxZoom: 13, paddingTopLeft: [innerWidth > 760 ? 470 : 0, 0] });
      l.openPopup(l.getBounds().getCenter());
    } else if (tombol) {
      const i = +tombol.closest(".item").dataset.i;
      pilih(i);
      const area = L.featureGroup(daftar[i].desa_tercakup.map(id => poligon[id])).getBounds();
      map.flyToBounds(area, { maxZoom: 13, paddingTopLeft: [innerWidth > 760 ? 470 : 0, 40] });
      markers[i].openPopup();
    }
  };
  $("#form").hidden = true; $("#hasil").hidden = false; $("#ulang").hidden = false;
  dipilih = new Set(); gantiLayer(pertama ? "layanan" : layerAktif);
}

$("#ulang").onclick = () => {
  hasilLayer.clearLayers(); radiusLayer.clearLayers(); map.closePopup();
  tercakup = null; layanan = null; dipilih = new Set(); perbaruiTooltip();
  $("[data-layer=layanan]").hidden = true; $("#opsiRadius").hidden = true; gantiLayer("kecamatan");
  $("#form").hidden = false; $("#hasil").hidden = true; $("#ulang").hidden = true;
  gambarForm();
};
