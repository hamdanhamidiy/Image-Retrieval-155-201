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
