# Penjelasan Proyek: Machine Translation Indonesia → Jawa dengan Kontrol Tingkat Tutur

Dokumen ini menjelaskan seluruh proyek dari awal sampai akhir, supaya bisa dipakai untuk memahami proyek dan menjawab
pertanyaan penguji. Setiap angka disertai file sumbernya, jadi bisa dicek ulang.

---

## 1. Proyek ini mengerjakan apa?

Satu kalimat: **menerjemahkan bahasa Indonesia ke bahasa Jawa, dan pengguna bisa memilih tingkat tutur hasilnya**
(Ngoko, Krama, atau Krama Alus).

Contoh dari demo (`demo/README.md`, bagian "Contoh output"):

| Input Indonesia | Ngoko | Krama | Krama Alus |
|---|---|---|---|
| Bapak sudah pulang dari kantor. | Bapak wis mulih saka kantor. | Bapak sampun mantuk saking kantor. | Ibu panjenengan sampun kondur saking kantor. |

Kalimat Indonesianya sama, tetapi kata kerja "pulang" berubah: *mulih* (Ngoko) → *mantuk* (Krama) → *kondur*
(Krama Alus). Baris terakhir juga memuat kesalahan makna ("Bapak" menjadi "Ibu panjenengan"). Kesalahan seperti ini
dibahas di bagian 8.

---

## 2. Urgensi: kenapa ini perlu?

### 2.1 Masalah bahasanya
Bahasa Jawa punya **unggah-ungguh** (tingkat tutur). Kata yang dipakai bergantung pada **siapa lawan bicara dan siapa
yang dibicarakan**:

| Tingkat | Dipakai untuk | "makan" | "kamu" |
|---|---|---|---|
| Ngoko | teman sebaya, orang lebih muda | mangan | kowe |
| Krama | orang belum akrab, orang lebih tua | nedha | sampeyan |
| Krama Alus | orang yang sangat dihormati (orang tua, guru, tokoh) | dhahar | panjenengan |

Salah tingkat tutur bukan sekadar salah gaya bahasa. Memakai Ngoko kepada orang tua dianggap **tidak sopan**. Jadi,
terjemahan yang benar maknanya tetapi salah tingkat tetap gagal dalam konteks sosial.

### 2.2 Masalah teknologinya
- **Penerjemah umum tidak bisa diatur tingkatnya.** Google Translate dan model seperti NLLB/M2M100 hanya punya satu
  kode bahasa `jv`, tanpa pilihan Ngoko/Krama. Outputnya cenderung Ngoko karena data web didominasi Ngoko.
- **Bukti dari penelitian terdahulu** (`referensi/README.md`):
  - Farhansyah dkk. (ACL 2025), pembuat dataset Unggah-Ungguh, menemukan bahwa LLM (GPT-4o, Gemini) **bias ke Ngoko**
    dan paling lemah di tingkat alus.
  - Prayoga dkk. (JAIC 2026) melakukan fine-tuning M2M100 pada data yang sama, tetapi **tanpa kontrol tingkat di
    input dan tanpa mengukur ketepatan tingkat**.
  - Uji di proyek ini (`scripts/cek_tingkat_wiki_jv.py`): di Wikipedia bahasa Jawa (~280 ribu kalimat), Krama Alus
    hanya 0,7–2,5 % kalimat. Data untuk tingkat paling sopan memang langka.
- **Celah yang diisi proyek ini:** belum ditemukan penelitian yang melakukan fine-tuning model MT Indonesia → Jawa
  **dengan pilihan tingkat tutur di input** dan **mengukur ketepatan tingkatnya**. Tekniknya sendiri (tag, rerank)
  bukan teknik baru. Yang baru adalah penerapan dan evaluasinya pada tingkat tutur Jawa.

### 2.3 Siapa yang diuntungkan
Penutur muda yang tidak lagi lancar Krama (terjadi pergeseran ke Ngoko/Indonesia), pendatang, pembelajar bahasa Jawa,
serta pembuat konten atau layanan publik yang perlu menyapa orang tua dengan sopan.

---

## 3. Dataset

### 3.1 Sumber
**Unggah-Ungguh** (Farhansyah dkk., ACL 2025), Hugging Face `JavaneseHonorifics/Unggah-Ungguh`,
lisensi **CC BY-NC 4.0** (non-komersial, jadi demo hanya untuk riset/kuliah). File lokal:
`data/unggah_ungguh/translation.csv`.

Satu baris = satu kalimat Jawa pada satu tingkat, beserta terjemahan Indonesia dan Inggrisnya:

| label | javanese sentence | group | indonesian sentence |
|---|---|---|---|
| 0 (Ngoko) | Nggawaa jeruk kuwi! | 1 | Membawalah jeruk itu. |
| 1 (Ngoko Alus) | Panjenengan ngampil jeruk kuwi! | 1 | Membawalah jeruk itu. |

Kolom **`group`** penting: satu kalimat Indonesia muncul di beberapa baris (satu baris per tingkat) dengan nomor group
yang sama.

### 3.2 Ukuran (dihitung dari file)
- 2.009 baris: Ngoko 742, Ngoko Alus 263, Krama 740, Krama Alus 264.
- Kalimat pendek, **rata-rata 7,9 kata**.
- Krama Alus hanya sekitar 13 % data. Ketidakseimbangan ini menjadi alasan teknik oversampling (bagian 5).

### 3.3 Kenapa 3 tingkat, bukan 4
Versi awal memakai 4 tingkat. Model final memakai **Ngoko, Krama, Krama Alus**, sama dengan setup JAIC 2026, supaya
bisa dibandingkan dan karena Ngoko Alus paling sedikit datanya.

### 3.4 Cara membagi data (`scripts/split_data.py`)
- **Split berbasis group**: semua tingkat dari satu kalimat Indonesia masuk ke split yang sama.
  - Alasannya: kalau dibagi acak, sekitar **95 % kalimat Indonesia di test juga ada di train** (dengan tingkat lain).
    Model jadi terlihat pintar karena sudah melihat kalimat test. Ini kelemahan split acak di penelitian terdahulu.
- **Stratified** (`StratifiedGroupKFold`, 10 fold, seed 42): proporsi tingkat dijaga mirip di setiap split.
- Hasil untuk 3 tingkat: **train 1.395 · valid 175 · test 176**. Test 176 kalimat yang sama dipakai di semua
  perbandingan.

---

## 4. Alur besar proyek

```
Dataset Unggah-Ungguh (2.009 baris)
        │  split berbasis group (train / valid / test)
        ▼
Persiapan input: "<krama_alus> Bapak sudah pulang."   ← tag tingkat di depan kalimat
        │
        ▼
Fine-tuning M2M100-418M (15 epoch, oversampling Krama Alus ×3, multi-task Krama → Krama Alus)
        │  pilih checkpoint terbaik di valid (chrF++ + 30 × ketepatan tingkat)
        ▼
Decoding: beam search → 8 kandidat
        │
        ▼
Rerank: skor = log-prob model + 2 × log P(tingkat diminta)   ← classifier RoBERTa (reranker)
        │
        ▼
Terjemahan akhir
        │
        ▼
Evaluasi: chrF++/BLEU (kemiripan dengan referensi) + ketepatan tingkat (classifier DistilBERT = juri, BUKAN reranker)
```

Urutan eksperimen di folder `kaggle/` (kronologis): `baseline_zeroshot` → `finetune*` → `finetune_r2*` →
`finetune_r3*` → `finetune_3lv*` → `final_*`. Model final ada di `kaggle/final_3lv_v2/`.

---

## 5. Cara model bekerja (langkah demi langkah)

### 5.1 Model dasar: M2M100-418M
M2M100 (Facebook/Meta) adalah model **seq2seq Transformer** yang sudah dilatih untuk menerjemahkan antar 100 bahasa,
termasuk Indonesia (`id`) dan Jawa (`jv`), dengan 418 juta parameter.
- **Encoder** membaca kalimat Indonesia dan mengubahnya menjadi representasi vektor.
- **Decoder** menulis kalimat Jawa token demi token. Setiap langkah memilih token berikutnya berdasarkan probabilitas.
- Sebelum fine-tuning (zero-shot), hasilnya buruk untuk data ini: chrF++ sekitar 21–24 (`referensi/README.md`,
  `kaggle/baseline_zeroshot/`).

### 5.2 Tag tingkat di input (source prefix tag)
Teknik dari Sennrich dkk. (2016), yang dulu dipakai untuk mengatur *du/Sie* dalam bahasa Jerman. Kalimat input diberi
token khusus di depannya:

```
<ngoko> Bapak sudah pulang dari kantor.
<krama> Bapak sudah pulang dari kantor.
<krama_alus> Bapak sudah pulang dari kantor.
```

Selama training, model melihat pasangan (tag + kalimat Indonesia → kalimat Jawa pada tingkat itu), sehingga model
belajar bahwa token `<krama_alus>` berarti "tulis dengan kosakata hormat".

### 5.3 Inisialisasi embedding tag dari kata penanda
Token baru seperti `<krama_alus>` awalnya punya vektor acak, sehingga model belum tahu artinya. Di proyek ini, vektor
awalnya diisi **rata-rata vektor kata penanda** tingkat itu (`final_3lv_v2.ipynb`, `INIT_WORDS`):

| Tag | Kata penanda |
|---|---|
| `<ngoko>` | kowe aku mangan lunga turu |
| `<krama>` | sampeyan kula nedha kesah tilem |
| `<krama_alus>` | panjenenganipun dalem dhahar tindak sare |

Dengan begitu, model langsung punya petunjuk awal tentang arti tag tersebut.

### 5.4 Oversampling Krama Alus ×3
Krama Alus paling sedikit datanya, jadi pasangan Krama Alus diulang **3 kali** dalam setiap epoch. Tujuannya supaya
model lebih sering melihat contoh tingkat ini dan tidak didominasi oleh Ngoko/Krama.

### 5.5 Multi-task Jawa → Jawa (Krama → Krama Alus)
Selain Indonesia → Jawa, model juga dilatih mengubah **kalimat Krama menjadi Krama Alus** (dari group yang sama).
Tugas tambahan ini mengajari model perbedaan halus Krama dan Krama Alus secara langsung, karena dua kalimat itu hanya
berbeda di kata-kata hormatnya.

### 5.6 Training dan pemilihan checkpoint
- 15 epoch, batch 16, AdamW lr 5e-5, warmup 10 %, maksimal 64 token, fp16, seed 42, di GPU Kaggle
  (`summary_v2.json`, bagian `hparams`).
- Di setiap epoch, model diuji di **valid** dengan skor **chrF++ + 30 × ketepatan tingkat**. Bobot 30 dipakai supaya
  ketepatan tingkat (skala 0–1) seimbang dengan chrF++ (skala 0–100). Checkpoint terbaik: **epoch 14**.

### 5.7 Decoding dan rerank
Setelah model dilatih:
1. **Beam search** menghasilkan **8 kandidat** terjemahan untuk satu input.
2. Setiap kandidat diberi dua skor:
   - **log-prob model**: seberapa yakin M2M100 bahwa kandidat itu terjemahan yang bagus (rata-rata per token).
   - **log P(tingkat diminta)**: seberapa yakin **classifier tingkat tutur** (`w11wo/javanese-roberta-small`, yang
     dilatih di train split) bahwa kandidat itu benar-benar tingkat yang diminta.
3. Skor total = log-prob + **λ × log P(tingkat)**, dengan **λ = 2** (dipilih dari 0,5 / 1 / 2 / 4 di valid).
4. Kandidat dengan skor total tertinggi menjadi output.

Contoh: diminta Krama Alus, kandidat pertama beam bisa saja masih Krama biasa. Rerank lalu memilih kandidat lain yang
sedikit kurang disukai model tetapi jelas Krama Alus.

Kode persisnya ada di `kaggle/demo_gradio_live/demo_gradio_live.ipynb`, fungsi `terjemahkan`, `_seq_scores`, dan
`_level_logprobs`.

### 5.8 Kenapa reranker dan juri penilai **sengaja berbeda**
- **Reranker** (RoBERTa) dipakai untuk **memilih** output.
- **Juri** (`w11wo/javanese-distilbert-small`, meniru Farhansyah dkk. 2025) dipakai untuk **menilai** ketepatan
  tingkat.

Kalau keduanya model yang sama, rerank pada dasarnya memilih kandidat yang "disukai juri", sehingga skor ketepatan
naik palsu (mirip murid yang mengerjakan soal sambil memegang kunci jawaban). Dengan dua model berbeda, kenaikan
ketepatan lebih bisa dipercaya.

### 5.9 Arah sebaliknya (Jawa → Indonesia) di demo
Tab kedua demo memakai model M2M100 terpisah (`jv` → `id`, `kaggle/reverse_jv_id/`, lengan `semua`, 15 epoch),
tanpa tag dan tanpa rerank, dengan beam 5. chrF++ valid **55,72**, belum diuji di test. Model ini masih sering salah
makna. Karena dilatih juga dengan data NgokoKrama (repo tanpa lisensi), weights-nya **tidak boleh dibagikan**. Demo
hanya menampilkan outputnya.

---

## 6. Evaluasi: apa yang diukur

| Metrik | Mengukur | Keterangan |
|---|---|---|
| **chrF++** | kemiripan karakter + kata dengan referensi | metrik utama; cocok untuk bahasa dengan imbuhan seperti Jawa (*-ipun*, *dipun-*) |
| **BLEU** | kecocokan n-gram kata | standar MT, tetapi keras pada variasi ejaan |
| **Ketepatan tingkat** | proporsi output yang dinilai juri sesuai tingkat diminta | dinilai classifier, **bukan penutur** |

Catatan penting soal juri:
- Akurasi juri pada referensi Krama Alus hanya 0,70–0,81, sehingga angka Krama Alus cenderung **under-estimate**.
- Juri yang dilatih ulang di tiap kernel memberi angka berbeda 0,02–0,07 untuk output yang **identik**. Karena itu
  dibuat **juri tetap** (`scripts/juri_tetap.py`): ensemble DistilBERT 3 seed, dipakai untuk pelaporan lintas
  eksperimen.

---

## 7. Hasil

### 7.1 Model final (demo), test 176 kalimat, 1 seed
Sumber: `kaggle/final_3lv_v2/output/summary_v2.json` dan `output/model/demo_config.json`.

| Konfigurasi | chrF++ | BLEU | Ketepatan tingkat (juri kernel) | Krama Alus | Juri tetap (total / Krama Alus) |
|---|---|---|---|---|---|
| M2M100 zero-shot (JAIC 2026) | 21,14 | 2,98 | tidak diukur | - | - |
| Model final **tanpa** rerank (beam 4) | 58,13 | 33,13 | 0,86 | 0,61 | 0,898 / 0,747 |
| **Model final + rerank (demo)** | **58,62** | **33,17** | **0,92** | **0,77** | **0,947 / 0,867** |

Per tingkat (chrF++): Ngoko 54,05 · Krama 61,39 · Krama Alus 61,45. Ketepatan: Ngoko 1,00 · Krama 0,97 ·
Krama Alus 0,77.

**Cara membacanya:** rerank hampir tidak mengubah chrF++ (+0,5), tetapi menaikkan ketepatan Krama Alus dari 0,61 ke
0,77. Jadi rerank memperbaiki **kontrol tingkat**, bukan kualitas terjemahan secara umum.

### 7.2 Pembanding
- JAIC 2026 (M2M100 fine-tuned): chrF++ 56,39, tetapi **tidak bisa dibandingkan langsung** karena split mereka acak
  (berisiko bocor) dan test set-nya berbeda.
- Gemini (JAIC 2026, prompt): chrF++ 67,08, lebih tinggi. Kemungkinan ada kontaminasi data dan biayanya API, tetapi
  ini harus diakui sebagai pembanding yang lebih kuat.
- LLM open-source 4B yang diuji sendiri (`kaggle/pagar_llm_v1/`, `kaggle/pagar_llm_gemma/`): Qwen3-4B few-shot chrF++
  valid 33–38, Gemma-3-4B 36–39. Keduanya **jauh di bawah** model final (valid 56–68). Model kecil yang di-fine-tune
  mengalahkan LLM 4B pada tugas ini.

### 7.3 Multi-seed (3 seed, versi lama 4 tingkat), `demo/README.md`
M2M100 chrF++ 58,14 ± 0,11. Variasinya kecil, jadi hasilnya stabil antar seed.

---

## 8. Eksperimen sesudah model demo, dan apa yang dipelajari

Bagian ini penting untuk sidang: **hasil negatif juga temuan.** Ringkasnya:

| Eksperimen | Ide | Hasil | Pelajaran |
|---|---|---|---|
| Data tambahan NusaX / leksikon (`final_3lv_merge`) | tambah data | chrF++ test 60,44, tetapi Krama Alus sintetis menurunkan ketepatan Krama Alus | data sintetis dari ganti kata tidak mengajari struktur kalimat alus |
| Cendol mT5-base (`final_3lv_cendol*`) | ganti model | chrF++ ~62 (lebih tinggi), tetapi Krama Alus lebih lemah | model lebih bagus menerjemahkan belum tentu lebih patuh tag |
| Post-editing leksikon (`final_3lv_postedit`) | ganti kata Krama → Krama Alus | hampir tidak aktif (0–3 output berubah) | kesalahan Krama Alus bukan kata yang tertinggal, tetapi makna dan struktur |
| Self-training (`final_3lv_selftrain`) | data sintetis dari model sendiri | teacher tetap menang di valid | reranker hanya menilai tingkat, bukan makna, sehingga pseudo-data maknanya rusak |
| Rerank makna jv → id (`pool_makna_v1`) | tambah skor makna di rerank | chrF++ Krama Alus turun | 15 dari 22 kalimat tidak punya kandidat yang benar, jadi rerank sudah buntu |
| Data eksternal NgokoKrama + NusaX (`data_eksternal_v1`) | data paralel lebih banyak | valid 62,17 → 64,95, terutama Ngoko | Krama Alus tidak naik jelas; demo tidak diganti |
| Learning curve + kontrol langkah (`learning_curve_v2`, `lc_kontrol_langkah_v1`) | uji apakah data membatasi | data 50 % vs 100 % pada langkah training sama: gap 4,9–7,6 chrF++ | **kualitas dibatasi jumlah data (kosakata/makna), bukan kontrol tingkat** |
| LLM 4B Qwen/Gemma (`pagar_llm_*`) | pakai LLM | gagal pagar (chrF++ < 40) | LLM open-source kecil belum menguasai Jawa |

### Diagnosis inti
Dari 27 output Krama Alus di test, dibaca manual (bukan penutur): **18 salah makna**, 5 salah makna dan arah hormat,
1 salah tingkat saja, 3 lolos. Artinya, masalah utama model **bukan lagi tingkat tutur, melainkan makna.**
Contoh dari prediksi tersimpan (`pred_m2m_base_rerank2.0.csv`):

| Input | Referensi Krama Alus | Output model |
|---|---|---|
| Itu, kakek disuruh mandi terlebih dahulu! | Menika, eyang kakung dipunaturi **siram** rumiyin! | Menika, eyang dipunaturi **dhahar** rumiyin! |

Tingkatnya benar (*dipunaturi*, *eyang* sudah alus), tetapi "mandi" menjadi "makan". Metrik tingkat tidak bisa
menangkap kesalahan ini.

---

## 9. Demo

- **Di mana:** kernel Kaggle private `mdevian/unggah-ungguh-demo-gradio-live` (folder `kaggle/demo_gradio_live/`),
  CPU, link publik `*.gradio.live`, hidup maksimal sekitar 11,5 jam per run.
- **Kenapa Kaggle:** Hugging Face Spaces cpu-basic butuh langganan PRO.
- **Cara menjalankan:** salin folder ke scratchpad, isi `NTFY_TOPIC` dari `kaggle/demo/ntfy_topic.txt` (jangan
  di-commit), `kaggle kernels push -p .`, lalu ambil link dari `https://ntfy.sh/<topik>`.
- **Isi:** tab Indonesia → Jawa (pilih tingkat atau bandingkan 3 tingkat) dan tab Jawa → Indonesia.
- **Kecepatan CPU:** sekitar 4 detik per tingkat, 17 detik untuk 3 tingkat (karena rerank 8 kandidat).

### Hasil uji demo live (3 Desember 2026)
**Cek konsistensi:** 3 kalimat test × 3 tingkat dijalankan di demo, dan **9 dari 9 output identik** dengan prediksi
tersimpan `kaggle/final_3lv_v2/output/pred_m2m_base_rerank2.0.csv`. Ini membuktikan demo memuat model dan pengaturan
rerank yang sama dengan yang dievaluasi.

| Input (test) | Tingkat | Output demo | Catatan |
|---|---|---|---|
| Itu, kakek disuruh mandi terlebih dahulu! | Ngoko | Kae, mbakyu dikon adus dhisik! | "kakek" → "kakak perempuan" (salah makna) |
| | Krama | Menika, embah dipun-ken adus rumiyin! | benar |
| | Krama Alus | Menika, eyang dipunaturi dhahar rumiyin! | tingkat benar, "mandi" → "makan" |
| Tustelnya rusak, seandainya dibawa tidak ada gunanya. | Ngoko | Tustelane rusak, seandaine digawa ora ana gunane. | hampir sama dengan referensi |
| | Krama Alus | Nyampingipun risak, pranaipun dipunampil boten wonten-wontenanipun. | "tustel" (kamera) → "nyamping" (kain), makna rusak |

**Kalimat di luar dataset** ("Besok pagi saya akan mengantar ibu ke rumah sakit."):
- Ngoko: *Sesuk aku arep ngetutake embok menyang lombok.* ("rumah sakit" → "lombok")
- Krama: *Benjing enjing kula badhe ngetutaken embok dhateng hospital.*
- Krama Alus: *Benjing enjing adalem badhe ngetutaken ibu dhateng dalem.* ("rumah sakit" → "rumah")

Kata penanda tingkatnya tepat (*sesuk/benjing*, *aku/kula/adalem*), tetapi kata yang tidak ada di data latih
("rumah sakit") gagal diterjemahkan. Ini konsisten dengan temuan learning curve: data membatasi **kosakata dan
makna**, bukan kontrol tingkat.

**Tab Jawa → Indonesia:** *Bapak sampun kondur saking kantor.* → "Bapak telah pulang dari kantor." (benar);
*Eyang kakung dipunaturi siram rumiyin.* → "Kakek diberi tahu-tahu dahulu." ("mandi" hilang). Kecepatan ~2 detik.

Kecepatan terukur di CPU Kaggle: 10–16 detik untuk 3 tingkat.

---

## 10. Keterbatasan (jangan diklaim lebih dari ini)

1. **Makna Krama Alus** paling sering rusak, walaupun kosakatanya sudah alus.
2. **Belum dinilai penutur Jawa.** Ketepatan tingkat dinilai classifier.
3. **Data kecil:** sekitar 1.400 kalimat train, rata-rata 8 kata. Kalimat panjang, teknis, atau dialek lemah.
4. **1 seed** untuk model demo. Reproduksi multi-seed menunjukkan demo berada di ujung atas sebaran valid
   (`kaggle/multiseed_demo_v2/`).
5. **Lisensi non-komersial** (CC BY-NC 4.0).

---

## 11. Pertanyaan yang kemungkinan diajukan penguji

**1. Kenapa tidak pakai Google Translate atau ChatGPT saja?**
Tidak bisa memilih tingkat tutur secara eksplisit dan cenderung Ngoko (Farhansyah dkk. 2025). Gemini memang punya
chrF++ lebih tinggi (67,08, JAIC 2026), tetapi berbayar, tertutup, dan berisiko kontaminasi. LLM open-source 4B yang
diuji sendiri jauh lebih buruk (chrF++ < 40). Sumber: `referensi/README.md`, `kaggle/pagar_llm_*`.

**2. Kenapa split berbasis group?**
Satu kalimat Indonesia muncul di beberapa tingkat. Split acak membuat sekitar 95 % kalimat Indonesia di test sudah
terlihat di train, sehingga skor naik palsu. Sumber: `scripts/split_data.py`.

**3. Kenapa classifier penilai berbeda dari reranker?**
Supaya rerank tidak "mengoptimalkan juri". Kalau modelnya sama, ketepatan tingkat naik palsu. Sumber: bagian 5.8,
`summary_v2.json` (`judge` vs `reranker`).

**4. Apa bukti rerank berguna?**
Ketepatan Krama Alus 0,61 → 0,77 (juri kernel) dan 0,747 → 0,867 (juri tetap), dengan chrF++ tetap (58,13 → 58,62).
Sumber: `summary_v2.json`, `analisis/juri_tetap/`.

**5. Kenapa Krama Alus paling lemah, dan bagaimana memperbaikinya?**
Datanya paling sedikit (13 %), dan kesalahannya kebanyakan di makna, bukan tingkat. Kontrol langkah membuktikan
bahwa menambah data paralel menaikkan kualitas pada jumlah langkah training yang sama. Perbaikan berikutnya:
data paralel Indonesia–Krama Alus yang ditulis atau diperiksa penutur, bukan rerank atau post-editing. Sumber:
`kaggle/lc_kontrol_langkah_v1/`, `kaggle/pool_makna_v1/README.md`.
