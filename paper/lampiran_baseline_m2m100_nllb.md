# Lampiran: eksperimen baseline dan pengembangan (M2M100-418M dan NLLB-200-600M)

File ini memuat hasil lengkap eksperimen M2M100 dan NLLB yang tidak dimuat rinci di laporan, karena laporan berpusat pada model final Cendol mT5-base. Nomor tabel di bawah khusus untuk lampiran ini. Sumber angka ada di folder `kaggle/<eksperimen>/output`. Skor test memakai reference sesudah perbaikan typo kecuali disebutkan lain. Semua hasil satu seed kecuali disebutkan lain.

## Tabel L1. Kontribusi tiap tahap metode pada M2M100 (test)

| No | Tahap | chrF++ | BLEU | Level accuracy | Akurasi Krama Alus |
|---|---|---|---|---|---|
| 1 | M2M100-418M zero-shot (titik awal) | 19,26 | 2,56 | - | - |
| 2 | + fine-tuning tanpa tag | 42,05 | 18,24 | 0,333 | 0,267 |
| 3 | + level tag (atomic) | 54,89 | 28,37 | 0,689 | 0,267 |
| 4 | + tag initialization + oversampling Krama Alus | 58,04 | 31,51 | 0,881 | 0,698 |
| 5 | + multi-task Krama ke Krama Alus, 15 epoch (metode usulan tanpa reranking, beam 4) | 58,30 | 33,33 | 0,898 | 0,747 |
| 6 | + classifier-based reranking | 58,81 | 33,46 | 0,947 | 0,867 |

## Tabel L2. Semua varian yang prediksinya tersimpan (test); selisih dihitung terhadap nomor 27

| No | Method | chrF++ | BLEU | Level accuracy | Akurasi Krama Alus | Selisih chrF++ vs final (CI 90%) |
|---|---|---|---|---|---|---|
| 1 | Salin input | 23,00 | 1,76 | - | - | [-42,57; -36,72] |
| 2 | M2M100-418M zero-shot | 19,26 | 2,56 | - | - | [-46,59; -40,15] |
| 3 | NLLB-200-600M zero-shot | 27,67 | 7,43 | - | - | [-37,58; -32,24] |
| 4 | M2M100 fine-tuning tanpa tag | 42,05 | 18,24 | 0,333 | 0,267 | [-22,89; -18,15] |
| 5 | M2M100 + level tag | 54,89 | 28,37 | 0,689 | 0,267 | [-9,44; -5,81] |
| 6 | NLLB-600M + level tag | 54,92 | 27,58 | 0,653 | 0,253 | [-9,87; -5,61] |
| 7 | M2M100 + tag (khusus 3 level) | 55,60 | 29,85 | 0,698 | 0,271 | [-8,53; -5,29] |
| 8 | M2M100 + tag initialization + oversampling Krama Alus | 58,04 | 31,51 | 0,881 | 0,698 | [-6,08; -2,95] |
| 9 | NLLB-600M + tag initialization + oversampling + multi-task | 57,09 | 30,67 | 0,769 | 0,556 | [-7,19; -3,64] |
| 10 | M2M100, metode usulan tanpa reranking, beam 4 (data sebelum perbaikan) | 58,30 | 33,33 | 0,898 | 0,747 | [-6,12; -2,60] |
| 11 | M2M100, metode usulan (data sebelum perbaikan) | 58,81 | 33,46 | 0,947 | 0,867 | [-5,50; -2,16] |
| 12 | M2M100, metode usulan + Ngoko Alus + label smoothing (data sebelum perbaikan) | 58,86 | 32,78 | 0,964 | 0,920 | [-5,30; -2,14] |
| 13 | NLLB-600M, metode usulan (data sebelum perbaikan) | 60,25 | 34,15 | 0,916 | 0,787 | [-4,06; -0,43] |
| 14 | M2M100, metode usulan + self-training pseudo Krama Alus (data sebelum perbaikan) | 59,65 | 33,33 | 0,951 | 0,880 | [-4,43; -1,42] |
| 15 | M2M100, metode usulan + self-training + NusaX (data sebelum perbaikan) | 58,16 | 32,37 | 0,960 | 0,920 | [-5,98; -2,70] |
| 16 | M2M100, metode usulan + lexicon post-editing (data sebelum perbaikan) | 58,81 | 33,46 | 0,947 | 0,867 | [-5,50; -2,16] |
| 17 | M2M100, metode usulan tanpa reranking, beam 4 (data sebagian diperbaiki) | 58,40 | 32,62 | 0,916 | 0,827 | [-5,79; -2,59] |
| 18 | M2M100, metode usulan (data sebagian diperbaiki) | 57,91 | 31,98 | 0,951 | 0,893 | [-6,22; -3,14] |
| 19 | M2M100, metode usulan + Ngoko Alus + label smoothing, beam 4 (data sebagian diperbaiki) | 57,88 | 31,81 | 0,907 | 0,787 | [-6,39; -3,13] |
| 20 | M2M100, metode usulan tanpa reranking, beam 4 (data sesudah perbaikan) | 58,67 | 32,27 | 0,907 | 0,773 | [-5,57; -2,12] |
| 21 | M2M100, metode usulan tanpa reranking, beam 8 (data sesudah perbaikan) | 58,64 | 32,11 | 0,907 | 0,773 | [-5,53; -2,17] |
| 22 | M2M100, metode usulan (data sesudah perbaikan) | 58,62 | 31,93 | 0,938 | 0,867 | [-5,58; -2,27] |
| 23 | Cendol mT5-base + nama tingkat di prompt, beam 4 (data sebelum perbaikan) | 62,97 | 37,82 | 0,902 | 0,760 | [-0,71; 1,48] |
| 24 | Cendol mT5-base + nama tingkat di prompt + oversampling Krama Alus ×5 + label smoothing + rerank (data sebelum perbaikan) | 62,16 | 36,20 | 0,916 | 0,813 | [-1,31; 0,43] |
| 25 | Varian 24 + Krama Alus sintetis + NusaX (data sebelum perbaikan) | 62,15 | 36,36 | 0,902 | 0,800 | [-1,56; 0,65] |
| 26 | Cendol mT5-base, model final tanpa reranking, beam 4 | 62,37 | 36,06 | 0,911 | 0,787 | [-0,71; 0,31] |
| 27 | Cendol mT5-base, model final | 62,59 | 36,21 | 0,938 | 0,853 | acuan |

## Tabel L3. Varian data tambahan pada M2M100 (reference sebelum perbaikan, judge per run)

| No | Method | chrF++ | BLEU | Level accuracy | Akurasi Krama Alus |
|---|---|---|---|---|---|
| 28 | Metode usulan + NusaX (Ngoko) + rerank | 59,74 | 33,42 | 0,95 | 0,88 |
| 29 | Metode usulan + Krama Alus sintetis dari lexicon + rerank | 58,82 | 32,90 | 0,94 | 0,83 |
| 30 | Metode usulan + Krama Alus sintetis + NusaX + rerank | 60,44 | 34,42 | 0,94 | 0,85 |

## Tabel L4. Ablation empat tingkat pada M2M100 dan NLLB-600M (reference sebelum perbaikan)

| No | Method | Epoch | chrF++ | BLEU |
|---|---|---|---|---|
| 1 | M2M100 tanpa tag | 8 | 41,92 | 18,17 |
| 2 | M2M100 factorized tag | 8 | 53,79 | 27,57 |
| 3 | M2M100 atomic tag | 8 | 54,72 | 28,29 |
| 4 | M2M100 atomic + tag initialization | 10 | 57,29 | 31,93 |
| 5 | M2M100 atomic + tag initialization + oversampling | 10 | 57,90 | 31,51 |
| 6 | M2M100 atomic + tag initialization + oversampling + multi-task | 10 | 56,65 | 29,98 |
| 7 | NLLB-600M tanpa tag | 8 | 42,33 | 17,61 |
| 8 | NLLB-600M factorized tag | 8 | 53,38 | 26,67 |
| 9 | NLLB-600M atomic tag | 8 | 54,73 | 27,28 |
| 10 | NLLB-600M atomic + tag initialization | 10 | 56,63 | 29,14 |
| 11 | NLLB-600M atomic + tag initialization + oversampling | 10 | 56,59 | 29,38 |
| 12 | NLLB-600M atomic + tag initialization + oversampling + multi-task | 10 | 58,53 | 32,59 |

## Tabel L5. Eksperimen pada validation set (chrF++)

| Varian | Semua | Ngoko | Krama | Krama Alus | Catatan |
|---|---|---|---|---|---|
| Model final (Cendol mT5-base) | 66,14 | 62,78 | 67,68 | 69,02 | epoch 10, rerank λ = 0,5; reference valid sesudah perbaikan |
| M2M100, data sesudah perbaikan | 62,03 | 56,62 | 64,55 | 66,70 | epoch 15; reference valid sesudah perbaikan |
| M2M100, data sebagian diperbaiki | 62,53 | - | - | - | epoch 11; per tingkat tidak tersimpan |
| M2M100 + Ngoko Alus + label smoothing (data sebagian diperbaiki) | 62,76 | - | - | - | beam 4, selection score 92,24 |
| M2M100, data sebelum perbaikan | 62,66 | 57,28 | 64,54 | 68,83 | epoch 14; judge: Krama Alus 25/27 |
| M2M100, pengulangan (data sebelum perbaikan), seed 42 | 62,17 | 56,70 | 64,34 | 67,81 | epoch 12 dipilih judge yang dilatih ulang |
| M2M100, pengulangan (data sebelum perbaikan), seed 43 | 62,65 | 57,88 | 64,42 | 67,82 | epoch 14 |
| M2M100, pengulangan (data sebelum perbaikan), seed 44 | 62,40 | 58,08 | 63,85 | 67,50 | epoch 14 |
| NLLB-600M, konfigurasi sama | 61,98 | 60,07 | 62,33 | 64,82 | judge: Krama Alus 22/27 |
| M2M100, pool beam 8+16, rerank | - | 57,28 | 64,45 | 68,19 | batas bawah confidence interval 90% -1,71 |
| M2M100 + semua data eksternal | 64,95 | 61,83 | 65,76 | 69,12 | acuan: seed 42 data lama |
| M2M100 + semua data eksternal, 20 epoch | 64,92 | 61,14 | 65,67 | 70,63 | acuan: 15 epoch |
| Qwen3-4B few-shot (3 contoh) | - | 37,56 | 33,40 | 37,66 | zero-shot Krama Alus 20,45 |
| Gemma 3 4B few-shot (3 contoh) | - | 39,44 | 36,39 | 36,04 | zero-shot Krama Alus 23,79 |

## Tabel L6. Upaya yang tidak memenuhi kriteria

| Varian | Kriteria keberhasilan | Hasil |
|---|---|---|
| Lexicon post-editing Krama ke Krama Alus | kata sumber lexicon muncul di output | 0 sampai 3 output berubah; chrF++ sama |
| Krama Alus sintetis (substitusi lexicon) | akurasi Krama Alus tidak turun | turun ke 0,83 |
| Self-training pseudo Krama Alus | student menang di validation set | teacher tetap menang; banyak pseudo-label berubah makna |
| Pool beam 8 dan 16 + skor back-translation | chrF++ Krama Alus valid naik | turun pada semua bobot; top-1 kehilangan fakta pada 15 dari 22 kalimat |
| Converter Krama ke Krama Alus | makna kalimat sumber tetap utuh | makna berubah pada 13/26 kalimat meski chrF++ naik |
| NLLB-1.3B | zero-shot konsisten lebih baik dari 600M | tidak konsisten; tidak dilatih |
| LLM 4B (Qwen3, Gemma 3) dengan prompt | chrF++ dalam 1 poin dari M2M100 dengan metode usulan | terbaik 37,66 untuk Krama Alus |
| Cendol mT5-base + data tambahan | selection score valid lebih tinggi daripada varian Cendol tanpa data tambahan | selection score valid 94,66, di bawah 94,84 tanpa data tambahan (keduanya dilatih pada data sebelum perbaikan); chrF++ test hampir sama |

## Tabel L7. Human evaluation pada 225 output M2M100 (data sebelum perbaikan)

| Level | n | Level sesuai | Makna benar | Sebagian | Melenceng | Rata-rata makna (1–3) |
|---|---|---|---|---|---|---|
| Ngoko | 75 | 92,0% | 38,7% | 25,3% | 36,0% | 2,03 |
| Krama | 75 | 98,7% | 21,3% | 40,0% | 38,7% | 1,83 |
| Krama Alus | 75 | 88,0% | 13,3% | 26,7% | 60,0% | 1,53 |
| Semua | 225 | 92,9% | 24,4% | 30,7% | 44,9% | 1,80 |

## Tabel L8. Contoh kesalahan output M2M100

| Jenis | Source (level) | Output | Reference | Keterangan |
|---|---|---|---|---|
| Salah pilih kata | Ada pencuri baru akan masuk rumah ketahuan, lalu berlari. (Krama) | Wonten bakul saweg badhe nedha griya ketahuan, lajeng mlajeng. | Wonten pandung saweg badhe mlebet griya konangan, lajeng mlajeng. | Pencuri menjadi pedagang, masuk rumah menjadi makan rumah |
| Makna terbalik | Kainmu ketinggian, diturunkan sedikit! (Krama) | Tapih sampeyan ketinggil, dipundhakaken sakedhik! | Bebed sampeyan kinggilen, dipunandhapaken sakedhik! | Diturunkan menjadi dinaikkan |
| Angka salah | Yang mendapat nilai tujuh ke atas dua puluh orang anak. (Ngoko) | Sing oleh biji tujuh sapangisor anak salawe. | Sing oleh biji pitu sapandhuwur bocah rongpuluh. | Ke atas menjadi ke bawah, 20 menjadi 25 |
| Salah entitas | Cincinnya Mbak Arum juga dibeli Bu Ambar. (Krama Alus) | Ingkang rayi Mbak Arum ugi dipunpundhut Bu Ambar. | Sesupenipun Mbak Arum ugi dipunpundhut Bu Ambar. | Cincin menjadi adik |
| Bagian hilang | Kakakmu tidak batuk kok berdeham, memberi isyarat apa? (Krama) | Kakang sampeyan boten watuk kok dalem, nyukani menapa? | Kakang sampeyan boten watuk kok dhehem, suka sasmita menapa? | Isyarat hilang |
| Level campur | Merah-merah itu baju atau serbet? (Ngoko) | Abrit-abritane iku klambi apa serbet? | Abang-abang kae klambi apa serbet? | Abrit adalah kata Krama |
| Salah unggah-ungguh | Saya memberi kabar keselamatan kepadanya. (Krama Alus) | Adalem maringi pawartos kasugengan dhatengipun. | Adalem ngaturi kabar kawilujengan dhateng panjenenganipun. | Maringi tidak untuk diri sendiri |
| Benar | Anakmu perutnya sakit, katanya akan buang air besar. (Krama Alus) | Ingkang putra padharanipun gerah, ngandikanipun badhe bobotan. | sama dengan output | Sama persis dengan reference |

## Tabel L9. Jawa ke Indonesia dengan M2M100 (test). Model dengan data tambahan memakai NgokoKrama yang tidak mencantumkan lisensi, sehingga weights-nya tidak dibagikan

| Sistem | chrF++ | BLEU | Ngoko | Krama | Krama Alus |
|---|---|---|---|---|---|
| Salin input apa adanya | 23,00 | 1,78 | 23,72 | 22,46 | 22,59 |
| M2M100 zero-shot | 20,71 | 3,03 | 22,54 | 19,57 | 18,93 |
| Fine-tuning, Unggah-Ungguh saja | 49,55 | 27,11 | 49,43 | 48,96 | 51,50 |
| Fine-tuning + data tambahan (demo lama, diganti Cendol tanpa data tambahan) | 52,92 | 31,11 | 52,44 | 53,74 | 51,98 |

## Tabel L10. Konfigurasi M2M100 (metode usulan, data sesudah perbaikan)

| Komponen | M2M100 |
|---|---|
| Model dasar | M2M100-418M |
| Level dan input | Atomic tag dan tag initialization, untuk Ngoko, Krama, dan Krama Alus |
| Training pairs per epoch | 2.021 (Krama Alus ×3 dan 206 pasangan multi-task) |
| Epoch | 15 |
| Batch size | 16 |
| Optimizer | AdamW, learning rate 5e-5, weight decay 0,01 |
| Learning rate schedule | Linear warmup 10% (190 dari 1.905 langkah), lalu linear decay |
| Gradient clipping | 1,0 |
| Presisi | fp16 (mixed precision) |
| Panjang maksimum | 64 token |
| Seed | 42 |
| Pemilihan checkpoint | Sama |
| Decoding | Beam search 8 menghasilkan 8 candidate, lalu reranking memilih satu dengan λ = 1,0 |
| Judge | Sama |
| Reranker | Sama |
| Fixed judge | Sama |

## Catatan

- Kontrol beam search (M2M100, test): beam 4 58,67 / 0,907, beam 8 58,64 / 0,907, reranking 58,62 / 0,938 (chrF++ / level accuracy).
- Konfigurasi M2M100 dipertahankan sesudah angka test tersedia, walaupun pada data sebagian diperbaiki varian dengan Ngoko Alus dan label smoothing sedikit unggul di validation set.
- Learning curve M2M100 (valid): 48,09; 55,57; 59,64; 62,66 untuk 25, 50, 75, dan 100% data. Rincian: `kaggle/learning_curve_v2` dan `kaggle/lc_kontrol_langkah_v1`.
- Human evaluation M2M100: Spearman sentence chrF++ dan nilai makna 0,43; OOV sumber dan makna -0,26.
- Tabel 10 laporan (data tambahan dan LLM pada validation set) dihitung ulang dengan reference sesudah perbaikan data dan fixed judge yang sama, sehingga angkanya sedikit berbeda dari tabel validation di lampiran ini. Kode: `kaggle/final_cendol_v2/analisis_alternatif.py`.
