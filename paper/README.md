# Paper UAS: Kontrol Tingkat Tutur MT Indonesia → Jawa

Output: `output/Paper_MT_Jawa_Tingkat_Tutur.docx` dan `.pdf` (lihat bagian "Revisi 2026-12-04" untuk jumlah halaman, gambar, tabel; 40 referensi).
Template: `script/template/format_uas.docx` (salinan "Format UAS FP Paper.docx", gaya JISEBI).

## Aturan utama
- **Jangan edit `output/` langsung.** Semua perubahan lewat `script/`, lalu jalankan ulang build.
- **Jangan ketik angka hasil di `content.py`.** Angka diambil dari `script/data/results.json` lewat helper `c()`, `a()`,
  `ci()`, `lc_mean()`. `results.json` dibuat oleh `collect.py` dari `kaggle/*/output` (sumber mentah).
- Rujukan gambar/tabel pakai `[[fig:kunci]]` / `[[tab:kunci]]`; nomornya dihitung otomatis dari urutan di `BODY`.
  Sitasi: `[@kunci; @kunci2]` (dalam kurung) dan `@{kunci}` (naratif).

## Cara regenerate
```powershell
cd paper/script
pip install -r requirements.txt
python build.py              # figures -> checks -> DOCX -> PDF (Word lewat docx2pdf) -> tmp_render/page*.png
python build.py --collect    # hitung ulang results.json dari kaggle/*/output dulu (±15 menit, bootstrap di CPU)
python build.py --no-pdf     # tanpa Word
```
PDF dikonversi oleh **Microsoft Word** (docx2pdf), jadi PDF = DOCX persis. Tanpa Word, pakai LibreOffice
(`soffice --headless --convert-to pdf`); font Calibri bisa beda metrik dan halaman bergeser.

## Peta file
| File | Isi |
|---|---|
| `script/content.py` | judul, penulis, abstract (Inggris), seluruh isi bab (`BODY`), baris Tabel 2 (`ORDER`, `NAME`, `NOTE`) dan Tabel 3 |
| `script/analisis.py` | analisis revisi: kurva per epoch dari log, confusion matrix + P/R/F1 juri tetap dan reranker, typo lama vs baru, OOV vs chrF++ kalimat + regresi bootstrap, contoh kesalahan (aturan pilih tetap), kontras valid data eksternal/20 epoch, pagar LLM |
| `script/data/inventaris.csv` | satu baris per folder `kaggle/*` (38): metode, split, tempat dimuat, alasan; dicek `checks.py` |
| `script/collect.py` | hitung ulang chrF++/BLEU test dari `pred*.csv`, ketepatan tingkat dengan juri tetap dari `control*.csv`, paired bootstrap per grup, angka valid dari manifest |
| `script/figures.py` | 11 gambar: 6 lama (`fig_flowchart`, `fig_fishbone`, `fig_eda`, `fig_tradeoff`, `fig_learning_curve`, `fig_audit`) + 5 revisi (`fig_kurva`, `fig_forest`, `fig_konfusi`, `fig_typo`, `fig_oov`) |
| `script/references.py` | formatter APA 7 dari `refs_raw/acl.bib` (BibTeX resmi ACL Anthology) + entri manual (Crossref/JMLR/arXiv) |
| `script/checks.py` | em dash, placeholder, istilah teknis yang diterjemahkan, ≥30 referensi & ≤5 sebelum 2021, semua referensi disitasi, flowchart + fishbone ada, teks tumpang-tindih di gambar, semua gambar/tabel dirujuk |
| `script/build.py` | isi template: placeholder judul/penulis/abstract diganti, isi dari "Introduction" ke bawah dihapus lalu dibangun ulang dari `BODY` |

## Keputusan yang sudah diambil
- Bahasa: isi Bahasa Indonesia, **abstract bahasa Inggris** (desimal titik via `en()`), judul bagian mengikuti template.
  Istilah teknis Inggris tidak diterjemahkan (dicek `checks.py`).
- Alur: struktur template (Introduction, Related Works, Methods [Material, Methodology], Result, Discussion, Conclusion, References).
- Tabel "Comparison Method" template (kolom P/R/F1) diganti metrik MT: chrF++, BLEU, ketepatan tingkat, ketepatan KA,
  Δ chrF++ vs model final (CI90 bootstrap). Alasan ditulis di catatan tabel.
- **Tabel TEST dan VALID dipisah.** Eksperimen sesudah model dibekukan hanya dilaporkan di valid (Tabel 3).
- Ketepatan tingkat = **juri tetap** (ensemble DistilBERT). Baris Cendol memakai juri kernel (ditandai ᶜ) karena prediksi
  kontrolnya tidak tersimpan.
- Gaya: formal akademik, tanpa em dash, APA 7.
- Penulis masih placeholder `Nama Penulis 1, 2, 3` (`AUTHORS` di `content.py`), **isi sendiri**.

## Catatan teknis
- Penomoran subjudul (1. Material, 2. Methodology, …) memakai list `numId` template; tiap bab membuat `w:num` baru dengan
  `startOverride=1` (`Builder._restart_num`) supaya nomor mulai lagi dari 1.
- Template default font Calibri 12 (docDefaults), heading Normal 14 bold, abstract style `JISEBI Abstract text` (TNR 9).
- Label Gambar 3 (trade-off) memakai nomor baris Tabel 2; panel (b) memperbesar klaster resep v2. Baris 20 (post-edit)
  identik dengan model final sehingga tidak digambar terpisah.
- `references.py`: judul ACL diubah ke sentence case otomatis (akronim/kata berhuruf kapital di tengah dipertahankan,
  daftar `KEEP`). Judul IWSLT 2023 di BibTeX asli huruf kapital semua, jadi ditimpa manual.
- `collect.py` meng-assert chrF++/BLEU model final = 58,62/33,17 (angka kernel v2) sebagai cek kewarasan.
- Audit 27 output Krama Alus (18/5/1/3) bersumber dari diskusi Claude ↔ Codex
  `D:\claude\diskusi bro 1 dan bro 2\2026-11-22-kualitas-terjemahan-tingkat-tutur.md` (Ringkasan Akhir), bukan dari file di repo.
  Konverter "fakta inti rusak 13/26" dari `kaggle/training_makna_tingkat_v1/README.md`; pool "15/22, 19/20" dari
  `kaggle/pool_makna_v1/README.md`.
- Halaman rawan bergeser: Gambar 2 (flowchart) dan Gambar 5 (fishbone) cukup tinggi; menambah teks di Methods/Result
  bisa memindahkannya ke halaman berikutnya dan meninggalkan ruang kosong.

## Checklist sebelum selesai
1. `python build.py` → "checks OK".
2. Buka tiap PNG di `script/figures/`.
3. Lihat semua `script/tmp_render/page*.png`: gambar tidak terpotong, caption menempel, tidak ada halaman kosong.
4. Cek nomor Gambar/Tabel di teks = caption (otomatis, tapi lihat sekilas).
5. Isi nama penulis.

## Sumber
- Angka: `kaggle/*/output/` (lihat `collect.py` untuk path per baris), `analisis/juri_tetap/`, `kaggle/learning_curve_v2/`,
  `kaggle/lc_kontrol_langkah_v1/`.
- Referensi: 38 entri, semua diverifikasi lewat ACL Anthology / DOI / arXiv (2026-11-23). Lima entri sebelum 2021:
  Sennrich 2016, Feely 2019, Papineni 2002, Popović 2017, Wibawa 2014.

## Revisi 2026-12-04 (model final baru, visual baru, inventaris)
Keputusan dari diskusi Claude ↔ Codex `D:\claude\diskusi bro 1 dan bro 2\2026-12-04-revisi-paper-visual-dan-model-final.md`
(Ringkasan Akhir). Ringkas:
- **Model final = `kaggle/final_3lv_v2_typo_base`** (resep v2 `m2m_base` + rerank λ 1,0, data sesudah perbaikan typo PR #1).
  `collect.py` meng-assert 57,74 / 31,78 (final) dan 58,63 / 33,18 (model lama pada referensi terkoreksi). Model lama = baris
  pembanding `v2_lama`. Pemenang valid data terkoreksi (`win_typo`, label smoothing beam 4) ikut dilaporkan; pengungkapan
  "resep dipertahankan sesudah test terlihat" ada di paragraf **Pemilihan model final** (Methods).
- Semua skor uji dinilai terhadap referensi terkoreksi (`data/unggah_ungguh/split/test.csv`). Lima baris tanpa prediksi
  (`METRIC_ROWS`, `LOG_ROWS`) pindah ke `results["test_hist"]` dan tabel historis.
- Bootstrap baris tiga seed: indeks grup sama untuk semua seed, selisih dirata-ratakan (`collect.boot` menerima list).
- Comparison Method dua tabel: bagian A metrik MT, bagian B P/R/F1 juri tetap dan reranker (kolom P/R/F1 template).
  Reranker butuh bobot lokal `models/reranker_final/model.safetensors` (gitignored), unduh dengan
  `kaggle kernels output mdevian/unggah-ungguh-final-3lv-v2-typo-base -p <dir> --file-pattern 'model/reranker/.*'`;
  `analisis.py` meng-assert recall per kelas = `summary_v2.json` kernel.
- Audit 27 Krama Alus dan fishbone pindah ke **Lampiran B** (dibuat pada model lama). Lampiran A = tabel inventaris.
  Blok sesudah `("refs",)` adalah lampiran: **jangan menaruh sitasi di sana** (daftar pustaka sudah dicetak).
- `checks.py` baru: inventaris dua arah (folder `kaggle/*` = baris CSV, tanpa duplikat, tempat muat ada di BODY, alasan wajib),
  diagonal confusion matrix = ketepatan tingkat di tabel, CI90 regresi OOV harus < 0 (kalau tidak, G5 diganti tabel),
  dan larangan singkatan (`KA`, `OS`, `CI90`) di naskah.
- Referensi baru: `qwen3` (arXiv 2505.09388) dan `gemma3` (arXiv 2503.19786), penulis dari arXiv API. Total 40, tepat 5
  sebelum 2021 (tidak ada ruang untuk referensi lama lagi).
- **Hasil build (2026-12-04):** 19 halaman = isi 1–14, References 14–16, Lampiran A 17–18, Lampiran B 18–19; 11 gambar,
  8 tabel, 40 referensi. `collect.py` di CPU ±25 menit (bootstrap 1.000× per baris; stdout ter-buffer, log tampak diam).
- **Klaim perbandingan dijaga asersi di `content.py`** (sebelum `BODY`): varian dengan chrF++ lebih tinggi dan interval
  tidak memuat nol harus persis `v2_nllb`, `st`, `v2_beam` (semuanya lebih lemah di Krama Alus), dan varian dengan
  Krama Alus lebih tinggi harus persis `v2_na_ls`, `st_nusax` (selisih 2/75, chrF++ memuat nol). Kalau data berubah dan
  asersi gagal, tulis ulang paragraf "Model final tidak unggul di setiap sumbu", abstract Results, dan Conclusion.
  Jangan kembali ke kalimat lama "semua varian sesudah resep v2 memuat nol": itu salah.
- **Tata letak:** tabel ≤25 baris dibuat tidak terbelah halaman (`keep_with_next` di setiap baris kecuali terakhir,
  `build.py`); tabel inventaris (38 baris) boleh terbelah dengan header berulang. Lebar gambar di `WIDTH` (`build.py`)
  disetel supaya tidak ada halaman isi dengan ruang kosong besar: `eda` 11 cm (figsize tinggi 2,15), `trade` 13 cm,
  `typo` 12,5 cm, `forest`/`konfusi` 16 cm. Kalau teks Methods/Result bertambah, cek ulang halaman 3, 7, dan 8.
- Angka dalam f-string jangan diproses `.replace(",", ".")` sekaligus (pernah membuat desimal paragraf OOV jadi titik);
  pakai `n()` untuk setiap angka.
- **Revisi gaya (2026-12-04, permintaan user):**
  - Tabel gaya IEEE: tanpa garis vertikal; hanya garis atas, garis bawah header, dan garis penutup (`Builder.table` di
    `build.py`, `w:tblBorders` + `w:tcBorders` header). Tanpa shading. Lebar tabel = lebar area teks (kolom `widths`
    diskalakan). Kolom teks (`Method`/`Varian` atau kolom berisi kalimat ≥12 karakter rata-rata) **justify**, kolom angka
    rata tengah. Tanda paragraf sel diberi ukuran font tabel supaya sel kosong tidak menaikkan tinggi baris.
  - Flowchart hitam-putih (kotak dan belah ketupat putih, garis dan panah hitam).
  - Istilah teknis Inggris **tidak diterjemahkan**: test set / validation set / training data / back-translation /
    confidence interval / macro average / post-processing / update step / out-of-vocabulary; "ketepatan" diganti
    "akurasi" (serapan baku). Kata kerja Indonesia tetap ("dilatih", "diuji"), tanpa imbuhan pada kata Inggris
    ("di-fine-tuning" dilarang). `checks.py` menolak bentuk terjemahan itu di teks **dan** di `figures.py` (label grafik).
  - Urutan blok: di Material, Tabel 1 dan Gambar 1 sebelum paragraf "Perbaikan data"; di Result subbab 1, dua paragraf
    pembahasan sebelum Tabel 2–3 (supaya tidak ada halaman setengah kosong).
