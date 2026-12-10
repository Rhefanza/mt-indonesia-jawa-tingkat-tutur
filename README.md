# Machine Translation Indonesia → Jawa dengan Kontrol Tingkat Tutur

Menerjemahkan kalimat bahasa Indonesia ke bahasa Jawa, dan **pengguna memilih tingkat tuturnya**: Ngoko, Krama,
atau Krama Alus. Proyek UAS mata kuliah Natural Language Processing.

**Demo:** https://mt-indonesia-jawa-tingkat-tutur.vercel.app

![Tampilan web demo](docs/img/demo-desktop.png)

> Model dijalankan di Kaggle hanya selama sesi demo. Di luar sesi itu halaman tetap bisa dibuka, tetapi akan
> menampilkan pesan "Demo sedang tidak aktif".

## Kenapa tingkat tutur penting

Dalam bahasa Jawa, kata yang dipakai bergantung pada siapa lawan bicaranya. Memakai Ngoko kepada orang tua dianggap
tidak sopan, jadi terjemahan yang maknanya benar tetapi tingkatnya salah tetap gagal. Penerjemah umum hanya punya
satu kode bahasa Jawa dan tidak bisa diatur tingkatnya.

| Tingkat | Dipakai kepada | "makan" | "kamu" |
|---|---|---|---|
| Ngoko | teman sebaya, orang lebih muda | mangan | kowe |
| Krama | orang belum akrab, orang lebih tua | nedha | sampeyan |
| Krama Alus | orang yang sangat dihormati | dhahar | panjenengan |

## Cara kerja

```
<krama_alus> Mbak Srini makan pecel ...
        │
        ▼
Cendol mT5-base (fine-tuning) ──► 16 candidate terjemahan (beam search)
        │
        ▼
Reranker RoBERTa bahasa Jawa: skor = log-prob model + λ × log P(tingkat yang diminta)
        │
        ▼
Terjemahan terpilih
```

- **Level tag** (`<ngoko>`, `<krama>`, `<krama_alus>`) di depan kalimat sumber menentukan tingkat output.
  Embedding tag diinisialisasi dari kata penanda tiap tingkat. Pada Cendol, nama tingkat juga ditulis di prompt
  ("Terjemahkan dari bahasa Indonesia ke bahasa Jawa Krama Alus: ...").
- Metode dikembangkan dulu pada M2M100-418M, lalu diterapkan pada Cendol mT5-base yang menjadi model final.
- Training: oversampling Krama Alus (×5 pada Cendol), label smoothing, multi-task Krama → Krama Alus, checkpoint dipilih di validation set.
- **Reranking** saat decoding memakai classifier `w11wo/javanese-roberta-small`. Ketepatan tingkat dinilai oleh
  classifier lain (`w11wo/javanese-distilbert-small`, ensemble 3 seed) supaya angka evaluasi tidak naik palsu.

## Hasil

Test set 176 kalimat (Unggah-Ungguh, dibagi per group supaya bebas data leakage), 1 seed:

| Model | chrF++ | BLEU | Level accuracy | Krama Alus |
|---|---|---|---|---|
| Zero-shot terbaik | 27,67 | – | – | – |
| M2M100-418M + metode yang sama | 58,62 | 31,93 | 0,938 | 0,867 |
| **Model final (Cendol mT5-base)** | **62,59** | **36,21** | **0,938** | **0,853** |

- Cendol unggul chrF++ 3,97 poin atas M2M100 (bootstrap confidence interval 90 %: 2,27 sampai 5,58), dengan level
  accuracy yang sama. Model final dipilih di validation set (chrF++ 66,14 vs 62,03). Pembanding lain: NLLB-600M,
  Qwen3-4B, Gemma-3-4B, self-training, dan post-editing.
- Human evaluation pada 225 output **M2M100**: tingkat tutur sesuai pada **92,9 %** output, tetapi makna benar hanya
  pada **24,4 %** output. Masalah utama yang tersisa adalah **makna dan kosakata**, bukan kontrol tingkat. Output
  Cendol belum dievaluasi manusia.

### Contoh output (test set, apa adanya)

| Input | Tingkat | Output model | Referensi |
|---|---|---|---|
| Apa betul namamu Sudarsana? | Ngoko | Apa bener jenengmu Sudarsana? | Apa bener jenengmu Sudarsana? |
| | Krama | Menapa leres asma sampeyan Sudarsana? | Menapa leres nama sampeyan Sudarsana? |
| | Krama Alus | Menapa leres asma panjenengan Sudarsana? | Menapa leres asma panjenengan Sudarsana? |
| Mbak Srini makan pecel dengan ajang pincuk. | Ngoko | Mbak Srini mangan pecel karo ajang pincang. | Mbak Srini mangan pecel ajange pincuk. |
| | Krama | Mbak Srini nedha pecel kaliyan ajang pincang. | Mbak Srini nedha pecel ajangipun pincuk. |
| | Krama Alus | Mbak Srini dhahar pecel kaliyan ajang beksa. | Mbak Srini dhahar pecel ambengipun pincuk. |

Kata kerja berganti sesuai tingkat (*mangan* → *nedha* → *dhahar*), tetapi masih ada kata yang salah, misalnya
*pincang* dan *beksa* ("tari") menggantikan *pincuk*.

## Keterbatasan

- Data kecil (1.746 kalimat pendek untuk 3 tingkat); kalimat panjang, teknis, atau dialek masih lemah.
- Krama Alus paling sering meleset, dan kesalahan makna tidak tertangkap oleh metrik tingkat.
- Hasil model final berasal dari 1 seed, dan output Cendol belum diperiksa penutur Jawa.
- Dataset berlisensi CC BY-NC 4.0, jadi model dan demo hanya untuk riset dan perkuliahan.

## Struktur repo

| Folder | Isi |
|---|---|
| `kaggle/` | Satu folder per eksperimen: notebook, metadata kernel Kaggle, log, metrics, dan prediksi |
| `notebook/` | `semua_eksperimen.ipynb`, gabungan semua notebook eksperimen dalam satu file |
| `data/` | Dataset Unggah-Ungguh beserta split train/valid/test, dan leksikon |
| `demo/` | Aplikasi Gradio (`app.py`) yang memuat model dan reranker |
| `web/` | Tampilan web Next.js + shadcn/ui, di-deploy di Vercel |
| `scripts/`, `analisis/` | Utilitas data, juri tingkat tutur, dan EDA |
| `paper/` | Generator laporan |
| `referensi/` | Penelitian terdahulu dan file BibTeX |

Weights model tidak disimpan di repo karena ukurannya; weights ada di output kernel Kaggle. Cara menjalankan demo
dijelaskan di [`demo/README.md`](demo/README.md) dan [`web/README.md`](web/README.md).

## Dataset

[Unggah-Ungguh](https://huggingface.co/datasets/JavaneseHonorifics/Unggah-Ungguh) (Farhansyah dkk., ACL 2025),
CC BY-NC 4.0. Sebanyak 177 kalimat di dalamnya diperbaiki oleh penutur Jawa dalam proyek ini.
