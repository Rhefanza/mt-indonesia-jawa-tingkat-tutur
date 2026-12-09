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
M2M100-418M (fine-tuning) ──► 8 candidate terjemahan (beam search)
        │
        ▼
Reranker RoBERTa bahasa Jawa: skor = log-prob model + λ × log P(tingkat yang diminta)
        │
        ▼
Terjemahan terpilih
```

- **Level tag** (`<ngoko>`, `<krama>`, `<krama_alus>`) di depan kalimat sumber menentukan tingkat output.
  Embedding tag diinisialisasi dari kata penanda tiap tingkat.
- Training: oversampling Krama Alus, multi-task Krama → Krama Alus, checkpoint dipilih di validation set.
- **Reranking** saat decoding memakai classifier `w11wo/javanese-roberta-small`. Ketepatan tingkat dinilai oleh
  classifier lain (`w11wo/javanese-distilbert-small`, ensemble 3 seed) supaya angka evaluasi tidak naik palsu.

## Hasil

Test set 176 kalimat (Unggah-Ungguh, dibagi per group supaya bebas data leakage), 1 seed:

| Model | chrF++ | BLEU | Level accuracy | Krama Alus |
|---|---|---|---|---|
| Zero-shot terbaik | 27,67 | – | – | – |
| **Model final** | **58,62** | **31,93** | **0,938** | **0,867** |

- Model final dibandingkan juga dengan NLLB-600M, Cendol mT5-base, Qwen3-4B, Gemma-3-4B, self-training, dan
  post-editing. Tidak ada varian yang chrF++-nya lebih tinggi secara signifikan.
- Human evaluation pada 225 output: tingkat tutur sesuai pada **92,9 %** output, tetapi makna benar hanya pada
  **24,4 %** output. Masalah utama yang tersisa adalah **makna dan kosakata**, bukan kontrol tingkat.

### Contoh output (test set, apa adanya)

| Input | Tingkat | Output model | Referensi |
|---|---|---|---|
| Apa betul namamu Sudarsana? | Ngoko | Apa bener namanmu Sudarsana? | Apa bener jenengmu Sudarsana? |
| | Krama | Menapa leres asman sampeyan Sudarsana? | Menapa leres nama sampeyan Sudarsana? |
| | Krama Alus | Menapa leres asman panjenengan Sudarsana? | Menapa leres asma panjenengan Sudarsana? |
| Mbak Srini makan pecel dengan ajang pincuk. | Ngoko | Mbak Srini mangan pecel karo ajang pincuk. | Mbak Srini mangan pecel ajange pincuk. |
| | Krama | Mbak Srini nedha pecel kaliyan ajeng pincuk. | Mbak Srini nedha pecel ajangipun pincuk. |
| | Krama Alus | Mbak Srini dhahar pecel kaliyan unjukan pincuk. | Mbak Srini dhahar pecel ambengipun pincuk. |

Kata kerja berganti sesuai tingkat (*mangan* → *nedha* → *dhahar*), tetapi masih ada kata yang salah, misalnya
*unjukan* ("minuman") di baris terakhir.

## Keterbatasan

- Data kecil (1.746 kalimat pendek untuk 3 tingkat); kalimat panjang, teknis, atau dialek masih lemah.
- Krama Alus paling sering meleset, dan kesalahan makna tidak tertangkap oleh metrik tingkat.
- Hasil model final berasal dari 1 seed.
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
