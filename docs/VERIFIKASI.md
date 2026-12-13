# Catatan verifikasi lokal

Artikel acuan: Artikel_P12.docx (13 halaman), Tabel V dan XI. Ketujuh mAP cocok sampai 6 angka desimal (skala 0–1). Tiga interval bootstrap cocok hingga 3 desimal poin persentase. 3.304 evaluasi kueri-skenario, 16.520 baris top-5, 35 baris kelas-skenario.

Dataset: arsip dari ZIP P12, bukan salinan arsip lama Drive. SHA-256 tercatat dalam results/status.json. 2.448 citra valid, 90 duplikat identik, 2.358 unik, 134 kandidat pHash, 472 query dan 1.886 gallery, grup lintas split nol.

Adaptasi: modul Python mengambil fungsi notebook P12; entry point baru untuk pipeline headless; tabel per kelas, full rankings dan bootstrap S5/S6/S7 dikumpulkan dari komputasi aktual. Nilai waktu eksekusi bergantung perangkat. 5 unit tests lulus, pencarian offline satu kueri cocok untuk ketujuh skenario. UI browser Streamlit, environment Code Ocean dan publikasi belum diuji.

Tidak mengubah metode artikel, tidak menghapus project lama, tidak memilih lisensi kode tanpa izin. Artikel disalin apa adanya; notebook asli disimpan sebagai arsip (output lamanya tidak menjadi bukti eksekusi versi baru). Notebook Run All menggunakan pipeline baru.
