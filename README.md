# Batik Atlas — Visual Search

Demo Final Project Temu Kembali Citra, Informatika UMM 2026. Tsabita Arni Safitri Azzila dan Asa Saila Rahma.

## Apa yang disediakan
Aplikasi Streamlit dengan empat halaman: Pencarian (upload JPG/PNG/WEBP, contoh dari 472 kueri, tujuh skenario, perbandingan dua skenario, top-5, metrik per kueri jika label diketahui, CSV), Evaluasi (hasil hitung ulang, pembanding mAP laporan, mean AP per motif), Koleksi (1.886 galeri), Metodologi. Tidak memerlukan training, GPU, Google Drive, atau download dataset saat aplikasi dijalankan. Indeks fitur dan ZIP citra unik sudah tersedia.

## Jalankan di Windows
1. Instal Python 3.12 atau 3.13 dari https://www.python.org/downloads/ (pilih Add Python to PATH). Ekstrak ZIP, buka folder Batik_Atlas di VS Code. Jangan menjalankan file di dalam ZIP.
2. Buka Terminal di folder yang berisi app.py. PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Jika Python 3.13 yang terpasang, ganti `-3.12` menjadi `-3.13`. Alternatif: klik dua kali `run_windows.bat` (Python 3.12). Tidak perlu menjalankan `Activate.ps1` sehingga tidak terhalang execution policy. Buka http://localhost:8501. Tekan Ctrl+C untuk berhenti. Untuk macOS/Linux gunakan `python3 -m venv .venv`, `.venv/bin/python -m pip install -r requirements.txt`, dan `.venv/bin/python -m streamlit run app.py`.

## Deploy gratis di Streamlit Community Cloud
1. Buat repository kosong GitHub, misalnya `batik-atlas-cbir`. Boleh private jika akun Community Cloud diberi akses; jika ingin publik, perhatikan hak distribusi citra (lihat bagian sumber data).
2. Di terminal VS Code pada folder Batik_Atlas (instal Git terlebih dahulu: https://git-scm.com/downloads), jalankan:

```bash
git init
git add .
git commit -m "Batik Atlas CBIR demo"
git branch -M main
git remote add origin https://github.com/USERNAME/batik-atlas-cbir.git
git push -u origin main
```

Ganti USERNAME. Login GitHub bila diminta. Gunakan Git CLI atau GitHub Desktop karena assets/images.zip sekitar 36 MiB, melewati batas upload browser 25 MiB. Jangan commit ZIP paket luar; commit isi folder, termasuk `.streamlit/config.toml` dan `assets/`. Tidak ada file individual >100 MiB. Jika repository sudah diinisialisasi dengan README, clone dahulu atau sinkronkan commit remote sebelum push.
3. Login https://share.streamlit.io/ menggunakan akun yang terhubung GitHub. Pilih Create app → Yup, I have an app. Repository: USERNAME/batik-atlas-cbir; Branch: main; Main file path: app.py. Pilih versi Python 3.12 atau 3.13 di Advanced settings jika tersedia. Klik Deploy.
4. Buka URL streamlit.app yang diberikan. Coba contoh Kawung, unggah citra baru, bandingkan S1/S7, dan lihat Evaluasi. Jika terjadi error, buka Manage app/logs. Commit perubahan dan push untuk memperbarui app.

Panduan resmi: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Script demo untuk presentasi
- Pilih Pencarian → Contoh dataset → Kawung → S7. Klik Cari gambar serupa. Tunjukkan lima hasil, urutan dan jarak.
- Aktifkan pembanding S1, cari kembali. Jelaskan warna saja vs warna, tekstur, dan struktur tepi. Hasil satu kueri tidak membuktikan seluruh performa.
- Buka Evaluasi untuk menunjukkan agregat seluruh 472 kueri. Jelaskan P@5, R@5, mAP (bukan accuracy), dan bahwa angka demo hasil hitung ulang berbeda dari angka laporan pada beberapa skenario.
- Unggah gambar sendiri. Jika label tidak diketahui, hanya ranking dan jarak ditampilkan, tanpa metrik relevansi. Label hasil adalah metadata galeri, bukan prediksi label kueri.

## Catatan reproduksi (penting)
ZIP P12 yang diberikan tidak memuat indeks atau hasil P12 selesai; catatan STATUS_VERIFIKASI.txt juga menyatakan angka laporan berbeda dari notebook. Notebook lama memakai OpenCV untuk HSV, sedangkan laporan terbaru menyebut Pillow. Demo ini memilih HSV/RGB Pillow (histogram 8x8x8, L1), LBP skimage default (P=8, R=1, histogram L1 sebelum fusi), HOG skimage (64x64, 9 orientasi, cell 8x8, block 2x2, L2-Hys), normalisasi L2 setiap blok dan bobot sama; audit dan split diambil dari kode notebook. Tidak ada klaim bahwa ini identik dengan pipeline hasil artikel karena kode lengkap eksperimen terbaru tidak terdapat dalam ZIP. Data: 2.448 awal, 90 duplikat, 2.358 unik, 134 pasangan pHash, 472 query, 1.886 gallery, seed 42, nol grup bocor. Semua tujuh skenario dievaluasi ulang; S7 tetap tertinggi untuk mAP dan P@5. mAP demo S7 31,5491%, laporan 32,1100%; Precision@5 demo 53,9407%, laporan 55,1271%. Skor tidak dipaksakan mengikuti laporan. Perbedaan perlu ditinjau jika demo diwajibkan mereproduksi angka artikel persis. Jangan mengganti angka laporan secara otomatis; konfirmasi implementasi asli dengan anggota tim. Jarak bukan probabilitas; tidak dapat dibandingkan langsung antar skenario. Kueri unggahan mungkin tidak memiliki motif yang cocok.

Hasil aktual tersimpan di `assets/summary.csv`, `per_motif.csv`, dan `per_query.csv` (3.304 baris). Backend sudah diuji di Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, Pillow 12.3.0, SciPy 1.17.0, scikit-image 0.26.0 dan OpenCV 4.13.0 (audit). Lima pengujian pytest lulus dan Python app.py lolos kompilasi sintaks. Tampilan browser Streamlit belum diuji karena paket Streamlit tidak terinstal dan koneksi pip di lingkungan pembuatan tidak tersedia. Deployment belum dilakukan; perlu akses akun GitHub dan Streamlit pengguna.

## Struktur
- app.py: UI dan interaksi Streamlit
- style.css: tipografi, layout, warna, desain
- .streamlit/config.toml: tema dan konfigurasi upload
- engine.py: ekstraksi, fusi, ranking, metrik, loading indeks
- assets/: indeks NPZ, citra unik asli dalam images.zip, manifest, audit, CSV evaluasi
- audit.py: audit dan split diambil dari notebook P12
- build_index.py: reproduksi indeks dari ZIP Mendeley asli (opsional)
- tests/test_engine.py: pengujian backend

Opsional membangun ulang dari file dataset Mendeley asli (bukan ZIP paket luar):

```bash
python -m pip install -r requirements-build.txt
python build_index.py /path/ke/Mendeley_Batik_Dataset.zip
python -m pytest -q
```

## Sumber data dan atribusi
Putra, Muhammad Taufik Dwi; Zamzami, M Fauzan Al (2025). *Batik Kawung, Megamendung, Parang, Sekarjagad, and Truntum Image Dataset*. Mendeley Data, V1. https://doi.org/10.17632/5hp2dg7n3m.1 — lisensi dataset CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Perubahan: duplikat byte-identik dihapus, citra dipisahkan query/gallery, indeks fitur dibuat; file citra terpilih tidak diubah. Sumber dataset menyatakan citra dikumpulkan melalui Google Images; lisensi dataset tidak otomatis menjamin semua hak pihak ketiga atas setiap citra. Verifikasi hak sebelum mempublikasikan galeri secara luas, atau gunakan repository dan app privat bila perlu.
