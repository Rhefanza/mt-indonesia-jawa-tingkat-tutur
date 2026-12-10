# Notebook analisis kelompok (EDA dan human evaluation)

Folder ini berisi dua notebook analisis yang hasilnya dipakai di laporan UAS. Kedua notebook hanya membaca data dan output model yang sudah ada di repo, lalu menghitung angka dan membuat gambar. Tidak ada model MT yang dilatih, dan tidak ada file di luar folder ini yang diubah.

| File | Isi | Dipakai di laporan |
|---|---|---|
| `01_preprocessing.ipynb` | Load `data/unggah_ungguh/translation.csv`, normalisasi teks, EDA, group split dengan StratifiedGroupKFold (10 fold, seed 42), pengecekan bahwa split identik dengan `data/unggah_ungguh/split/`, dan contoh model input | Gambar 2 sampai 6 (EDA dan data leakage) |
| `03_error_analysis.ipynb` | Bagian 1 sampai 5: analisis error otomatis versi awal. Bagian 6: analisis human evaluation 225 output. Bagian 7 sampai 8: persiapan cek manual 50 sampel (belum dijalankan) | **Hanya bagian 6**: Tabel 13, Gambar 14, 15, 17, 18, Tabel 15, kesepakatan judge dengan penilai (89,8%, Cohen's kappa 0,849) |
| `output/error_analysis/validasi_output_tes.xlsx` | Hasil human evaluation: 225 output M2M100 (model sebelum perbaikan data) yang dinilai bersama oleh Ishaq Lutfi Jamaluddin Anwar dan Mugi Utomo (tingkat, nilai makna 1 sampai 3, catatan) | Sumber semua angka human evaluation |
| `output/error_analysis/*.csv` | Ringkasan yang ditulis notebook 03 | Bagian 6 memakai `human_*.csv` dan `kata_hormat.csv` |

Bagian 1 sampai 5 notebook 03 tidak dipakai di laporan. Angkanya, misalnya level accuracy judge 0,933, berasal dari versi awal dan sudah digantikan oleh hasil di `kaggle/final_cendol_v2/` dan `kaggle/final_3lv_v2_typo_base/`.

## Cara menjalankan

Jalankan dari dalam folder `notebooks/` (nama folder ini dipakai untuk menentukan path), dengan urutan:

1. `01_preprocessing.ipynb`, yang menulis `notebooks/data_split/` (isinya identik dengan `data/unggah_ungguh/split/`).
2. `03_error_analysis.ipynb`, yang membaca `notebooks/data_split/`, `kaggle/final_3lv_v2/output/control_m2m_base_rerank2.0.csv`, dan `output/error_analysis/validasi_output_tes.xlsx`.

Library: pandas, numpy, scikit-learn, matplotlib, scipy, sacrebleu, openpyxl, transformers, dan torch. Notebook 03 memuat fixed judge dari `models/juri_tetap/`. Folder itu di-gitignore, jadi bila tidak ada, `scripts/juri_tetap.py` akan melatih ulang judge (3 seed, 4 epoch), dan angka judge bisa sedikit berbeda.

Kedua notebook terakhir dijalankan pada data sesudah perbaikan typo tahap 2. Sentence chrF++ pada analisis human evaluation dihitung terhadap reference yang tercantum di file penilaian, yaitu reference yang dilihat penilai saat menilai.
