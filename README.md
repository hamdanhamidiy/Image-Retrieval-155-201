# Batik Atlas — Streamlit Demo P12

Aplikasi demo final project Temu Kembali Citra Tsabita Arni Safitri Azzila dan Asa Saila Rahma. Paket ini memakai **kode, indeks fitur, dataset, dan hasil eksperimen P12 terbaru dari ZIP yang diberikan**. Metode HSV/RGB, LBP, HOG, fusi, dan perhitungan jarak tidak diubah. Tidak perlu training ulang atau membangun indeks untuk demo.

## Jalankan di Windows

1. Ekstrak ZIP, buka folder `Batik_Atlas_P12` di VS Code. Pastikan Python 3.13 terpasang (lingkungan eksperimen: 3.13.5).
2. Klik dua kali `run_windows.bat`, atau buka PowerShell di root folder lalu jalankan:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka `http://localhost:8501`. Internet diperlukan untuk instalasi dependensi pertama, tetapi pencarian setelahnya membaca dataset dan indeks lokal. Tidak perlu Google Drive, API key atau GPU.

## Deploy Streamlit Community Cloud

1. Buat repository GitHub kosong. Upload **isi folder** ini (termasuk `.streamlit`, `code`, `data`, `results`). Jangan upload `.venv` atau ZIP induk sebagai satu file; arsip dataset di dalam `data` harus dipertahankan. Gunakan Git CLI atau GitHub Desktop untuk berkas di atas batas upload browser GitHub. Periksa hak publikasi dataset dan kode sebelum membuat repo public.
2. Login ke https://share.streamlit.io/ dengan akun GitHub. Buat aplikasi dari repo tersebut, branch `main` (atau branch yang dipakai), main file path `app.py`.
3. Di pengaturan lanjutan, pilih Python 3.13. Deploy. Hasil URL dapat dibagikan setelah aplikasi berhasil start. Tidak ada secrets yang perlu diatur.

## Fitur demo

- Pencarian dari seluruh 472 query asli atau upload JPG/PNG/WEBP/BMP. Ranking aktual ke 1.886 galeri dengan ketujuh skenario; lima hasil, jarak asli, unduh CSV, dan opsi pembanding dua skenario.
- Evaluasi: CSV asli, grafik metrik, hasil per motif, heatmap, bootstrap. Untuk query dataset, P@5/R@5 demo dan AP arsip ditampilkan terpisah; untuk upload tanpa label, metrik relevansi tidak ditampilkan.
- Koleksi galeri dengan filter dan halaman; penjelasan metode dan atribusi data.
- `app.py` root = entry point; `code/app.py` = antarmuka; `code/style.css` = desain; `code/app_original.py` = arsip demo lama. `code/demo.py`, `code/src/`, `code/main.py`, `data/`, `results/`, `notebooks/`, `docs/` tetap asli.

## Validasi versi demo

- Dataset SHA-256 sesuai metadata P12; 2.358 path indeks tersedia; 3.304 evaluasi dan 16.520 hasil top-5, agregat mAP sesuai per-query CSV.
- 105/105 perbandingan top-5 (15 query, 3 per motif, 7 skenario) cocok dengan ranking dan jarak arsip dalam toleransi numerik; 7/7 pencarian gambar baru sintetis berhasil. 5 unit tests asli lulus. Lihat `tests/streamlit_backend_log.txt`.
- Pengujian browser Streamlit dan deployment **belum dilakukan** karena paket Streamlit tidak tersedia di lingkungan kerja ini. Pemeriksaan sintaks Python berhasil.
- Angka utama P12 terbaru: S7 mAP 0.315244, P@5 0.531780, R@5 0.006937. Angka tersebut berbeda dari versi artikel/laporan yang lebih lama; demo tidak menyatukan hasil dari dua versi.
- Dua ZIP distribusi duplikat di root paket sumber tidak disertakan kembali agar ukuran paket lebih kecil. Seluruh folder sumber, artikel, notebook, dataset dan hasil tetap disertakan.

---

## README eksperimen P12 asli (arsip)

# Final Project Image Retrieval — P12 HSV, LBP, HOG

**Evaluasi Temu Kembali Citra untuk Lima Motif Batik Indonesia Menggunakan Fitur HSV, LBP, dan HOG**

Tsabita Arni Safitri Azzila & Asa Saila Rahma — Universitas Muhammadiyah Malang.

## Versi dan ruang lingkup
Paket ini mengikuti artikel P12 tujuh skenario yang dilampirkan, bukan revisi empat skenario GLCM atau eksperimen Rank Fusion terdahulu. Fungsi audit, histogram, LBP, HOG, fusi, jarak dan AP disalin dari sel notebook P12; entry point headless mengulang seluruh audit dan ekstraksi serta menghasilkan tabel per kueri/per kelas/top-5 untuk ketujuh skenario, ranking lengkap dan bootstrap S5–S7 terhadap S1. Tidak ada model yang dilatih. Dataset arsip asli P12 dipertahankan.

## Reproduksi lokal
Python 3.13.5, CPU. Dari root project:

```bash
python -m pip install -r code/requirements.txt
bash code/run
```

`python code/main.py --dataset data/Mendeley_Batik_Dataset.zip --results results` juga dapat digunakan. Gunakan folder keluaran lain jika ingin mempertahankan hasil yang disertakan. Script tidak mengunduh dataset, tidak membutuhkan Google Drive mount, dan tidak memasang dependensi saat runtime. Hasil lokal pada `results/` berasal dari eksekusi aktual. Lihat `docs/VERIFIKASI.md` dan `results/comparison_article.csv`.

## Metode
2.448 gambar sumber; 90 salinan identik SHA-256; 2.358 unik; 134 kandidat pHash dengan Hamming <=5. Group-aware split, seed 42: 472 query, 1.886 gallery. Tidak ada grup terdeteksi lintas split. Relevansi = kesamaan label. P@5, R@5, AP seluruh ranking, mAP dan paired bootstrap 3.000 pengulangan.

| ID | Fitur | Jarak | Dimensi |
|---|---|---|---:|
| S1 | HSV | Euclidean | 512 |
| S2 | HSV | Manhattan | 512 |
| S3 | HSV | Cosine | 512 |
| S4 | RGB | Euclidean | 512 |
| S5 | HSV + LBP | Euclidean | 768 |
| S6 | HSV + HOG | Euclidean | 2276 |
| S7 | HSV + LBP + HOG | Euclidean | 2532 |

Histogram warna L1, LBP dan HOG L2; fusi L2 per blok dengan bobot 1/sqrt(m). Tie-break indeks galeri. Fusi tidak mengisolasi efek normalisasi dari efek penambahan fitur. Satu split, relevansi biner berdasarkan label, pHash kandidat tidak seluruhnya divalidasi manual. Hasil tidak membuktikan generalisasi ke koleksi lain.

## Struktur
- `code/`: entry point, modul, dependensi, aplikasi demo opsional.
- `data/`: ZIP asli dan atribusi.
- `results/`: hasil aktual, audit, ranking, indeks fitur, grafik, perbandingan artikel.
- `notebooks/`: notebook Run All baru dan notebook P12 asli sebagai arsip.
- `docs/`: artikel terbaru dan catatan verifikasi.
- `environment/`: konfigurasi dan runtime lokal.
- `tests/`: unit tests dan smoke test pencarian offline.

## Demo
`python -m pip install -r code/requirements_demo.txt` lalu `streamlit run code/app.py`. Logika top-5 untuk satu kueri cocok dengan hasil asli pada ketujuh skenario. UI/deployment belum diuji. Label galeri bukan prediksi kelas.

## Code Ocean
Unggah isi `code/` ke Code, arsip dan atribusi dari `data/` ke Data, atur Python CPU dan paket dari requirements pada environment editor; `run` sebagai entry point. Jalankan Reproducible Run sehingga `/results` dihasilkan dari komputasi baru. Jangan mengunggah hasil lama sebagai pengganti eksekusi. Lihat `environment/README.md`. Publikasi belum diajukan. Persetujuan pemilik kode dan hak redistribusi data perlu diperiksa sebelum memilih lisensi dan membuat capsule public. DOI dataset: 10.17632/5hp2dg7n3m.1.
