"""SATU-SATUNYA sumber isi paper. Angka diambil dari data/results.json lewat helper di bawah (jangan ketik angka
hasil secara manual kecuali yang bersumber dari README eksperimen dan disebut path-nya di komentar).

Markup: [@a; @b] = sitasi dalam kurung, @{a} = sitasi naratif, *miring*, **tebal**.
Blok BODY: ("h1", teks) ("h2", teks) ("para", teks) ("bullets", [..]) ("figure", file, caption)
("table", judul, header, rows, widths, notes) ("refs",)
Blok sesudah ("refs",) adalah lampiran; jangan menaruh sitasi di sana (daftar pustaka sudah dicetak).

Revisi 2026-12-04: model final = kaggle/final_3lv_v2_typo_base (data terkoreksi). Keputusan dari diskusi
D:/claude/diskusi bro 1 dan bro 2/2026-12-04-revisi-paper-visual-dan-model-final.md (Ringkasan Akhir).
"""
import csv, json, os

HERE = os.path.dirname(__file__)
R = json.load(open(os.path.join(HERE, "data", "results.json"), encoding="utf-8"))
T, H, V, E, A = R["test"], R["test_hist"], R["valid"], R["eda"], R["analisis"]
INV = list(csv.DictReader(open(os.path.join(HERE, "data", "inventaris.csv"), encoding="utf-8")))


def n(x, d=2):
    """angka format Indonesia: 58,62 / 1.395"""
    if isinstance(x, int) or (isinstance(x, float) and d == 0):
        return f"{int(round(x)):,}".replace(",", ".")
    return f"{x:.{d}f}".replace(".", ",")


def _r(rid): return T.get(rid) or H[rid]
def c(rid, lv="all", m="chrF++", d=2): return n(_r(rid)["scores"][lv][m], d)
def a(rid, lv="all", d=2): return n(_r(rid)["level_acc"][lv], d)
def en(s): return s.replace(",", "§").replace(".", ",").replace("§", ".")  # 58,62 -> 58.62 ; 1.746 -> 1,746
def ci_raw(rid): return T[rid]["boot_vs_demo"]["ci90"]
def ci(rid):
    lo, hi = ci_raw(rid); return f"[{n(lo)}; {n(hi)}]"
def nol(lo, hi): return "tidak memuat nol" if lo > 0 or hi < 0 else "memuat nol"


LV = V["learning_curve"]; KL = V["kontrol_langkah"]
def lc_mean(frac, lv="all"):
    xs = [r["chrF++"][lv] for k, r in LV.items() if not k.startswith("_") and abs(r["frac"] - frac) < 1e-9]
    return sum(xs) / len(xs)


# angka analisis revisi
KUR = A["kurva"]; TY = A["typo"]; OOV = A["oov"]; PRF = A["prf"]; CM = A["cm"]; VL = A["valid_lain"]
TY_D = TY["skor_baru"]["all"]["chrF++"] - TY["skor_lama"]["all"]["chrF++"]; TY_CI = TY["boot_baru_min_lama"]["ci90"]
REG = OOV["regresi"]
def diag(key, lv): i = ["ngoko", "krama", "krama_alus"].index(lv); return CM[key][i][i]
KA_B = CM["beam4"][2]; KA_R = CM["rerank"][2]; KA_REF = CM["referensi"][2]
LAM = n(float(V["final_baru"]["decode"][len("rerank"):]), 1)
RUN4 = V["run4"]; WIN = V["run4_winner"]["variant"]

TITLE = "Kontrol Tingkat Tutur pada Machine Translation Indonesia ke Jawa: Source Tag, Rerank, dan Batas Data Kecil"
AUTHORS = "Nama Penulis 1, Nama Penulis 2, Nama Penulis 3"
KEYWORDS = "Javanese speech levels; controllable machine translation; low-resource NMT; reranking; error analysis"

ABSTRACT = {
    "Background": "Javanese has speech levels (Ngoko, Krama, Krama Alus) whose choice depends on the social relation between "
                  "speaker and addressee. Indonesian-to-Javanese machine translation systems ignore this choice, and "
                  "zero-shot multilingual models barely translate into Javanese at all, especially into the honorific levels.",
    "Objective": "We build a controllable Indonesian-to-Javanese translator in which the target speech level is selected "
                 "with a source prefix tag, and we compare every method family we tried under one evaluation protocol.",
    "Methods": f"Using the Unggah-Ungguh corpus ({en(n(E['n3'], 0))} three-level sentences, group-based split, 52 Javanese typos "
               "corrected by a native speaker), we fine-tune M2M100-418M with level tags initialised from marker words, Krama "
               "Alus oversampling, and an auxiliary Krama-to-Krama Alus task, then rerank 8 beam candidates with a RoBERTa "
               "speech-level classifier. Every experiment we ran (NLLB, Cendol mT5, prompted Qwen3 and Gemma 3, external "
               "data, self-training, post-editing, meaning-aware reranking, a converter) is compared with chrF++, BLEU, and a "
               "fixed DistilBERT judge, plus a learning curve with a step-matched control and an out-of-vocabulary error analysis.",
    "Results": f"The final system reaches chrF++ {en(c('demo'))} and BLEU {en(c('demo', m='BLEU'))} on the test set, with "
               f"speech-level accuracy {en(a('demo'))} (Krama Alus {en(a('demo', 'krama_alus'))}), up from chrF++ "
               f"{en(c('zs_nllb'))} for the best zero-shot model. No variant was significantly better on both "
               "chrF++ and Krama Alus accuracy (paired bootstrap per source group): variants with higher chrF++ (NLLB-600M, "
               "self-training) were weaker on Krama Alus, and correcting the typos removed old misspellings from the output "
               "without a detectable score change. "
               f"Sentence-level chrF++ falls by {en(n(-REG['coef_per_10pp']))} points per 10 percentage points of reference "
               "tokens unseen in training, after controlling for length.",
    "Conclusion": "Level control is largely solved by tagging plus reranking; the remaining errors are meaning and vocabulary "
                  "errors, which decoding tricks cannot fix and which shrink with more parallel data.",
}

# ---------------------------------------------------------------- tabel perbandingan TEST (bagian A: terjemahan)
ORDER = ["copy", "zs_m2m", "zs_nllb", "ft_notag", "ft_tag_m2m", "ft_tag_nllb", "r3_base", "r3_initos", "r3_nllb",
         "v2_lama_beam", "v2_lama", "v2_na_ls", "v2_nllb", "st", "st_nusax", "pe", "v2_beam", "win_typo", "demo"]
HIST_ORDER = ["nusax", "aug", "aug_nusax", "cendol_A", "cendol_B"]
NAME = {"copy": "Salin input (tanpa terjemahan)", "zs_m2m": "M2M100-418M zero-shot", "zs_nllb": "NLLB-200-600M zero-shot",
        "ft_notag": "M2M100 fine-tuning tanpa tag", "ft_tag_m2m": "M2M100 + source tag", "ft_tag_nllb": "NLLB-600M + source tag",
        "r3_base": "M2M100 + tag (khusus 3 tingkat)", "r3_initos": "+ init embedding tag + oversampling Krama Alus",
        "r3_nllb": "NLLB-600M + init + oversampling + multi-task", "v2_lama_beam": "Resep v2, beam 4",
        "v2_lama": "Resep v2 + rerank (final sebelum perbaikan data)", "v2_na_ls": "v2 + Ngoko Alus + label smoothing + rerank",
        "v2_nllb": "NLLB-600M resep v2 + rerank", "st": "v2 + self-training pseudo Krama Alus + rerank",
        "st_nusax": "v2 + self-training + NusaX + rerank", "pe": "Final sebelum perbaikan + post-editing leksikon",
        "v2_beam": "Resep v2, beam 4", "win_typo": "Pemenang valid: v2 + Ngoko Alus + label smoothing, beam 4",
        "demo": "**Resep v2 + rerank (model final)**",
        "nusax": "v2 + NusaX (Ngoko) + rerank", "aug": "v2 + Krama Alus sintetis leksikon + rerank",
        "aug_nusax": "v2 + Krama Alus sintetis + NusaX + rerank", "cendol_A": "Cendol mT5-base, nama tingkat di prompt",
        "cendol_B": "Cendol mT5-base + oversampling + label smoothing + rerank"}
NOTE = {"ft_notag": "a", "ft_tag_m2m": "a", "ft_tag_nllb": "a", "r3_base": "b", "r3_initos": "b", "r3_nllb": "b",
        "v2_beam": "c", "win_typo": "c", "demo": "c", "cendol_A": "d", "cendol_B": "d"}


def _acc(r):
    la = r["level_acc"]
    if la is None: return "-", "-"
    m = "ᵈ" if r["judge"] == "kernel" else ""
    return n(la["all"]) + m, n(la["krama_alus"]) + m


def _row(i, rid):
    r = T[rid]; s = r["scores"]["all"]; acc, ka = _acc(r)
    d = "acuan" if rid == "demo" else (ci(rid) if "boot_vs_demo" in r else "n/a")
    name = NAME[rid] + (f" ⁽{NOTE[rid]}⁾" if rid in NOTE else "")
    return [str(i), name, n(s["chrF++"]), n(s["BLEU"]), acc, ka, d]


TEST_ROWS = [_row(i, rid) for i, rid in enumerate(ORDER, 1)]
DEMO_ROW = ORDER.index("demo")
HIST_ROWS = []
for i, rid in enumerate(HIST_ORDER, len(ORDER) + 1):
    r = H[rid]; acc, ka = _acc(r); nm = NAME[rid] + (f" ⁽{NOTE[rid]}⁾" if rid in NOTE else "")
    HIST_ROWS.append([str(i), nm, n(r["scores"]["all"]["chrF++"]), n(r["scores"]["all"]["BLEU"]), acc, ka,
                      "metrik kernel" if r["judge"] == "tetap" else "log kernel"])

# bagian B: classifier tingkat (P/R/F1 template)
LVN = {"ngoko": "Ngoko", "krama": "Krama", "krama_alus": "Krama Alus"}
CLS_ROWS = []
for i, (key, nm) in enumerate([("juri_tetap", "Juri tetap (ensemble DistilBERT, penilai)"),
                               ("reranker", "Reranker (RoBERTa, dipakai saat decoding)")], 1):
    p = PRF[key]
    for lv in ["ngoko", "krama", "krama_alus"]:
        CLS_ROWS.append([str(i) if lv == "ngoko" else "", nm if lv == "ngoko" else "", LVN[lv], str(p[lv]["n"]),
                         n(p[lv]["P"]), n(p[lv]["R"]), n(p[lv]["F1"])])
    CLS_ROWS.append(["", "", "macro average", "176", n(p["makro"]["P"]), n(p["makro"]["R"]), n(p["makro"]["F1"])])

# ---------------------------------------------------------------- tabel VALID
def _vrow(label, d, note=""):
    g = lambda k: n(d[k]) if d.get(k) is not None else "-"
    return [label, g("all"), g("ngoko"), g("krama"), g("krama_alus"), note]


ms = [V[f"ms_seed{s}"] for s in (42, 43, 44)]
ext = {k["arm"]: k for k in VL["kontras"]}
VALID_ROWS = [
    _vrow("Model final (data terkoreksi)", {"all": V["final_baru"]["all"]},
          f"epoch {V['final_baru']['best_epoch']}; per tingkat tidak tersimpan"),
    _vrow(f"Pemenang validation set (data terkoreksi)", {"all": RUN4[WIN]["chrF++"]}, f"beam 4, skor komposit {n(RUN4[WIN]['score'])}"),
    _vrow("Final sebelum perbaikan data", V["demo"], f"epoch 14; juri Krama Alus {V['demo']['KA_juri_benar']}/27"),
    _vrow("Ulang resep lama, seed 42", ms[0], f"epoch {ms[0]['best_epoch']} dipilih juri baru"),
    _vrow("Ulang resep lama, seed 43", ms[1], f"epoch {ms[1]['best_epoch']}"),
    _vrow("Ulang resep lama, seed 44", ms[2], f"epoch {ms[2]['best_epoch']}"),
    _vrow("NLLB-600M, resep sama", V["nllb600"], f"juri Krama Alus {V['nllb600']['KA_juri_benar']}/27"),
    ["Pool beam 8+16, rerank", "-", n(V["pool"]["ngoko"]), n(V["pool"]["krama"]), n(V["pool"]["krama_alus"]),
     f"batas bawah confidence interval 90% {n(V['pool']['lb90'])}"],
    _vrow("+ semua data eksternal", {k: ext["semua"][k]["chrF++"] for k in ["all", "ngoko", "krama", "krama_alus"]},
          "acuan: seed 42 data lama"),
    _vrow("+ semua data eksternal, 20 epoch", {k: ext["ep20"][k]["chrF++"] for k in ["all", "ngoko", "krama", "krama_alus"]},
          "acuan: 15 epoch"),
    _vrow("Qwen3-4B few-shot (3 contoh)", VL["llm"]["qwen"]["few3"], f"zero-shot Krama Alus {n(VL['llm']['qwen']['zero']['krama_alus'])}"),
    _vrow("Gemma 3 4B few-shot (3 contoh)", VL["llm"]["gemma"]["few3"], f"zero-shot Krama Alus {n(VL['llm']['gemma']['zero']['krama_alus'])}"),
]

# ---------------------------------------------------------------- hasil negatif (diringkas, diskusi [2]-[4])
NEG_ROWS = [
    ["Post-editing leksikon Krama ke Krama Alus", "kata sumber leksikon muncul di output", "0 sampai 3 output berubah; chrF++ sama"],
    ["Krama Alus sintetis (substitusi leksikon)", "akurasi Krama Alus tidak turun", f"turun ke {a('aug', 'krama_alus')}"],
    ["Self-training pseudo Krama Alus", "student menang di validation set", "teacher tetap menang; banyak pseudo-label rusak makna"],
    ["Pool beam 8 dan 16 + skor back-translation", "chrF++ Krama Alus valid naik", "turun pada semua bobot; top-1 kehilangan fakta 15/22"],
    ["Konverter Krama ke Krama Alus", "fakta inti utuh", "fakta inti rusak 13/26 meski chrF++ naik"],
    ["NLLB-1.3B", "zero-shot konsisten lebih baik dari 600M", "tidak konsisten; tidak dilatih"],
    ["LLM 4B (Qwen3, Gemma 3) dengan prompt", "chrF++ dalam 1 poin dari model final", f"terbaik {n(max(VL['llm'][m]['few3']['krama_alus'] for m in ['qwen', 'gemma']))} untuk Krama Alus"],
    ["Cendol mT5-base varian gabungan", "selesai dilatih", "gagal CUDA out of memory; run pertama memakai learning rate salah"],
]

# ---------------------------------------------------------------- contoh kesalahan (aturan pilih tetap, diskusi [4])
CONTOH_ROWS = [[str(e["index"]), LVN[e["level"]], e["indonesian"], e["javanese"], e["hyp"], n(e["chrf"], 1), f"{e['oov'] * 100:.0f}%"]
               for e in OOV["contoh"]]

# ---------------------------------------------------------------- inventaris (lampiran)
LOK = {"tab:cmp": "Tabel Comparison Method", "tab:hist": "Tabel historis", "tab:valid": "Tabel validation set",
       "tab:neg": "Tabel hasil negatif", "tab:inv": "lampiran ini", "fig:lc": "Gambar learning curve",
       "fig:forest": "Gambar forest plot", "para:reverse": "paragraf back-translation", "dikecualikan": "dikecualikan"}
INV_ROWS = [[r["folder"].replace("_", "_\u200b"), r["metode"], r["split"], LOK[r["dimuat_di"]], r["alasan"] or "-"] for r in INV]

# cek klaim paragraf "Model final tidak unggul di setiap sumbu": teks menyebut varian ini secara eksplisit
_LEBIH_TINGGI = sorted(r for r in ORDER if r != "demo" and "boot_vs_demo" in T[r] and ci_raw(r)[0] > 0)
assert _LEBIH_TINGGI == sorted(["v2_nllb", "st", "v2_beam"]), _LEBIH_TINGGI
for _r_ in _LEBIH_TINGGI:
    assert T[_r_]["level_acc"]["krama_alus"] < T["demo"]["level_acc"]["krama_alus"], _r_
_KA_LEBIH = sorted(r for r in ORDER if r != "demo" and T[r]["level_acc"]
                   and T[r]["level_acc"]["krama_alus"] > T["demo"]["level_acc"]["krama_alus"] + 1e-9)
assert _KA_LEBIH == sorted(["v2_na_ls", "st_nusax"]), _KA_LEBIH
for _r_ in _KA_LEBIH:
    assert nol(*ci_raw(_r_)) == "memuat nol", _r_
    assert round((T[_r_]["level_acc"]["krama_alus"] - T["demo"]["level_acc"]["krama_alus"]) * 75) == 2, _r_

# ---------------------------------------------------------------- isi
BODY = [
("h1", "Introduction"),
("para", "Bahasa Jawa termasuk bahasa daerah dengan penutur terbanyak di Indonesia, tetapi tetap tergolong bahasa dengan "
         "sumber daya rendah untuk NLP [@aji; @nusacrowd]. Kekhasan yang membuatnya sulit bagi machine translation (MT) adalah *unggah-ungguh*, "
         "yaitu tingkat tutur yang dipilih menurut hubungan sosial penutur dan lawan bicara. Kalimat yang sama, misalnya "
         "\"Ibu sudah makan\", ditulis *Ibu wis mangan* dalam Ngoko, *Ibu sampun nedha* dalam Krama, dan "
         "*Ibu sampun dhahar* dalam Krama Alus. Memilih tingkat yang salah bukan sekadar salah gaya: di masyarakat Jawa "
         "hal itu dibaca sebagai tidak sopan. Sistem MT Indonesia ke Jawa yang ada tidak memberi pengguna cara untuk memilih tingkat ini."),
("para", "Masalahnya bertingkat. Secara umum, model multilingual besar seperti M2M100 dan NLLB-200 mencakup bahasa Jawa "
         f"[@fan2021; @nllb2024], tetapi pada data test kami keduanya hanya mencapai chrF++ {c('zs_m2m')} dan {c('zs_nllb')} "
         f"secara zero-shot. Angka M2M100 bahkan lebih rendah dari sekadar menyalin kalimat Indonesia ({c('copy')}), dan "
         f"NLLB hanya mencapai chrF++ {c('zs_nllb', 'krama_alus')} untuk Krama Alus. LLM terbuka berukuran 4B parameter "
         f"[@qwen3; @gemma3] juga belum menolong: dengan tiga contoh di prompt, chrF++ Krama Alus di validation set paling tinggi "
         f"{n(max(VL['llm'][m]['few3']['krama_alus'] for m in ['qwen', 'gemma']))}. Secara khusus, "
         "Krama Alus paling jarang muncul di data: dari 1.395 kalimat training tiga tingkat, hanya 210 berlabel Krama Alus. "
         "Studi LLM pada dataset yang sama juga menemukan bias kuat ke Ngoko dan kinerja rendah pada tingkat hormat "
         "[@farhansyah]. Urgensinya praktis: alat bantu terjemahan yang bisa diminta tingkatnya berguna bagi pembelajar "
         "bahasa Jawa dan bagi penutur yang perlu menulis dalam ragam hormat untuk komunikasi formal."),
("para", "Penelitian kontrol formalitas di MT umumnya biner (formal vs informal) dan berangkat dari side constraint berupa "
         "tag di sisi sumber [@sennrich], yang kemudian diperluas ke tiga tingkat hormat bahasa Jepang [@feely] dan ke "
         "shared task IWSLT [@iwslt22; @iwslt23]. Untuk bahasa Jawa, karya terdahulu menerjemahkan antar tingkat di dalam "
         "bahasa Jawa dengan pendekatan pra-neural [@wibawa2014], atau mengevaluasi model tanpa mekanisme pemilih tingkat "
         "[@prayoga2026; @yuliawati2025]. Sepengetahuan kami, belum ada studi yang melakukan fine-tuning model MT Indonesia "
         "ke Jawa dengan kontrol tingkat di input dan mengukur akurasi tingkatnya dengan penilai yang terpisah."),
("para", "Kontribusi paper ini ada tiga. Pertama, resep fine-tuning dengan source tag dan rerank berbasis classifier tingkat "
         f"yang menaikkan chrF++ test dari {c('zs_nllb')} (zero-shot terbaik) menjadi {c('demo')} dengan akurasi tingkat "
         f"{a('demo')}. Kedua, perbandingan seluruh {len(INV) - 3} eksperimen yang pernah kami jalankan di bawah satu protokol "
         "evaluasi, termasuk hasil negatif dan perbaikan data yang biasanya tidak dilaporkan. Ketiga, analisis yang memisahkan "
         "kesalahan tingkat, yang sudah dapat dikendalikan, dari kesalahan makna dan kosakata, yang tersisa dan baru "
         "berkurang bila data paralel bertambah."),

("h1", "Related Works"),
("para", "**Kontrol tingkat dan formalitas.** @{sennrich} memperkenalkan tag kesopanan di sisi sumber untuk Inggris ke "
         "Jerman, sementara @{feely} memakai tag tiga tingkat untuk honorifik Jepang dan menunjukkan tag mengungguli konversi "
         "berbasis aturan. @{schioppa} mengendalikan beberapa atribut sekaligus dengan additive interventions pada embedding. "
         "Shared task formality control di IWSLT 2022 dan 2023 [@iwslt22; @iwslt23] memicu banyak pendekatan, antara lain "
         "fine-tuning model multilingual pretrained [@rippeth], augmentasi data berlabel lemah dan post-editing berbasis aturan "
         "[@amazon], serta rerank kandidat dengan classifier formalitas yang hasilnya dipakai lagi sebagai training data "
         "[@hwtsc]. @{cocoa} menyediakan benchmark kontrastif yang menjadi asal metrik akurasi formalitas."),
("para", "**Reranking dan decoding sadar kualitas.** Rerank n-best dengan model diskriminatif [@discrr], quality-aware "
         "decoding [@qad], dan minimum Bayes risk decoding [@mbr] menunjukkan bahwa memilih ulang kandidat beam bisa "
         "menaikkan kualitas tanpa melatih ulang model. Rerank kami adalah varian sederhana: skor log-prob model ditambah "
         "probabilitas tingkat dari classifier RoBERTa bahasa Jawa [@wongso2021]."),
("para", "**MT bahasa Jawa dan bahasa daerah Indonesia.** IndoNLG [@indonlg], NusaX [@nusax], NusaWrites [@nusawrites], "
         "benchmark NMT bahasa daerah [@susanto2023], dan Cendol [@cendol] menyediakan data dan model untuk bahasa daerah "
         "Indonesia, tetapi tanpa label tingkat tutur. Dataset Unggah-Ungguh [@farhansyah] adalah sumber pertama yang "
         "melabeli tingkat tutur untuk pasangan Indonesia-Jawa, dan @{prayoga2026} melakukan fine-tuning NLLB serta M2M100 "
         "pada data itu tanpa pemilih tingkat. Korpus NgokoKrama [@yuliawati2025] hanya mencakup satu tingkat hormat."),
("para", "**MT data kecil dan LLM.** Survei MT sumber daya rendah [@haddow; @ranathunga2023] menekankan bahwa jumlah data "
         "paralel dan setelan training sama-sama menentukan. Augmentasi data [@dasurvey] dan self-training [@selftrain] adalah "
         "dua cara umum menambah data, tetapi augmentasi sintetis untuk formalitas dilaporkan dapat merugikan [@lee2023]. "
         "Model multilingual yang menjadi titik awal kami adalah M2M100 [@fan2021], NLLB-200 [@nllb2024], mBART-50 "
         "[@mbart50], dan mT5 [@mt5]; sebagai pembanding berbasis prompt kami memakai Qwen3 [@qwen3] dan Gemma 3 [@gemma3]."),

("h1", "Methods"),
("para", "Bagian ini menjelaskan data yang dipakai dan alur metodologi. Semua eksperimen dijalankan sebagai kernel Kaggle "
         "(GPU T4) dengan notebook, log, dan prediksi tersimpan, sehingga setiap angka di bagian Result dapat dihitung ulang "
         "dari berkas keluarannya. Lampiran A memetakan setiap folder eksperimen ke tabel, gambar, atau paragraf tempat "
         "hasilnya dilaporkan."),
("h2", "Material"),
("para", f"Kami memakai dataset Unggah-Ungguh [@farhansyah] versi publik di Hugging Face (lisensi CC BY-NC 4.0) yang berisi "
         f"{n(E['rows_total'], 0)} baris terjemahan Indonesia-Jawa berlabel empat tingkat. Mengikuti @{{prayoga2026}}, kami memakai "
         f"tiga tingkat (Ngoko, Krama, Krama Alus), sehingga tersisa {n(E['n3'], 0)} kalimat. Kalimat sumber Indonesia yang sama "
         "muncul di beberapa tingkat, sehingga split acak akan membocorkan kalimat test ke training data. Karena itu split dibuat "
         "**per grup kalimat sumber** dengan rasio sekitar 80/10/10 ([[tab:data]] dan [[fig:eda]]). Kalimatnya pendek, rata-rata "
         f"{n(E['len_words_id'], 1)} kata di sisi Indonesia, dan Krama Alus hanya mencakup sekitar 15% data."),
("table", "data", "Statistik dataset tiga tingkat setelah split per grup",
 ["Split", "Grup", "Ngoko", "Krama", "Krama Alus", "Total"],
 [[sp, n(E[sp + "_groups"], 0), n(E[sp]["ngoko"], 0), n(E[sp]["krama"], 0), n(E[sp]["krama_alus"], 0),
   n(E[sp]["ngoko"] + E[sp]["krama"] + E[sp]["krama_alus"], 0)] for sp in ["train", "valid", "test"]],
 [2.5, 2.0, 2.2, 2.2, 2.4, 2.2],
 "Jumlah grup dihitung pada split empat tingkat; baris Ngoko Alus tidak dipakai kecuali pada varian yang disebut."),
("figure", "eda", "fig03_eda.png", "Distribusi tingkat per split dan rata-rata panjang kalimat Jawa per tingkat."),
("para", "**Perbaikan data.** Seorang penutur Jawa memeriksa kolom Jawa dan memperbaiki 52 kalimat (47 di training data, 4 di "
         "validation set, 1 di test set), misalnya *Iosin* menjadi *losin* (huruf I terbaca sebagai l), *woonten* menjadi *wonten*, dan "
         "*tindhak* menjadi *tindak*. Kolom Indonesia, label, split, dan jumlah baris tidak berubah. Semua skor test di paper ini "
         "dihitung terhadap referensi terkoreksi, termasuk untuk model yang dilatih sebelum perbaikan."),
("h2", "Methodology"),
("para", "Alur penelitian ditunjukkan pada [[fig:flow]]. Setiap varian baru dipilih di validation set, dan test set hanya dibaca "
         "untuk varian yang lolos gerbang validation set atau untuk pelaporan akhir. Eksperimen sesudah model final dibekukan "
         "hanya memakai validation set."),
("figure", "flow", "fig01_flowchart_metodologi.png", "Flowchart metodologi: dari data, fine-tuning, pemilihan checkpoint, dan rerank "
           "sampai evaluasi; varian yang tidak lolos gerbang validation set dicatat sebagai hasil negatif."),
("para", "**Source tag.** Tingkat yang diminta ditulis sebagai token khusus di depan kalimat sumber, misalnya "
         "\"<krama_alus> Ibu sudah makan.\" [@sennrich]. Embedding tiga token baru ini diinisialisasi dengan rata-rata "
         "embedding kata penanda tingkatnya (misalnya *panjenenganipun, dalem, dhahar, tindak, sare* untuk Krama Alus), "
         "bukan secara acak, supaya model langsung punya petunjuk arah sejak langkah pertama."),
("para", "**Resep fine-tuning (v2).** Model dasar M2M100-418M [@fan2021] dilatih full fine-tuning selama 15 epoch "
         "(batch 16, AdamW, learning rate 5e-5, warmup 10%, fp16, seed 42). Contoh Krama Alus mendapat oversampling tiga kali, dan "
         "ditambahkan tugas multi-task Jawa ke Jawa yang memetakan kalimat Krama ke pasangan Krama Alus-nya (206 pasangan), "
         "karena dua tingkat ini paling sering tertukar. Checkpoint dipilih dengan skor di validation set, yaitu chrF++ + 30 × akurasi "
         "tingkat menurut classifier yang dilatih di dalam kernel."),
("para", "**Rerank tingkat.** Saat decoding, model menghasilkan 8 kandidat beam *y*, lalu kandidat dipilih dengan skor "
         f"log *p*(*y*|*x*) + λ log *P*(tingkat diminta | *y*), dengan λ dipilih di validation set dari {{0,5; 1; 2; 4}} (model final: "
         f"λ = {LAM}) dan *P* dari classifier RoBERTa bahasa Jawa [@wongso2021] yang melalui fine-tuning pada label tingkat training "
         "data. Pendekatan ini sejalan dengan rerank berbasis classifier formalitas [@hwtsc] dan rerank diskriminatif [@discrr]."),
("para", "**Pemilihan model final.** Resep di atas ditetapkan pada data sebelum perbaikan. Setelah data diperbaiki, kami "
         f"melatih ulang empat varian resep v2. Pemenang di validation set adalah varian dengan data Ngoko Alus dan label smoothing "
         f"tanpa rerank (chrF++ {n(RUN4[WIN]['chrF++'])}, skor komposit {n(RUN4[WIN]['score'])}), sedikit di atas resep dasar "
         f"({n(RUN4['m2m_base']['chrF++'])}; {n(RUN4['m2m_base']['score'])}). Sesudah hasil test tersedia, kami menetapkan model "
         f"final dengan resep sebelumnya yang dilatih ulang pada data terkoreksi dan bobot rerank {LAM} yang dipilih di validation set. "
         "Kami melaporkan hasil test kedua konfigurasi dan model sebelum perbaikan pada referensi test terkoreksi yang sama "
         "([[tab:cmp]], baris 11, 18, dan 19)."),
("para", "**Evaluasi.** Kualitas terjemahan diukur dengan chrF++ [@chrf] dan BLEU [@bleu] memakai sacreBLEU "
         f"{R['sacrebleu']} pada 176 kalimat test berreferensi; chrF++ dijadikan metrik utama karena lebih stabil untuk "
         "bahasa beraglutinasi dan data kecil [@kocmi]. Akurasi tingkat diukur pada set kontrol: 75 kalimat sumber test "
         "diterjemahkan ke ketiga tingkat (225 permintaan), lalu dinilai oleh **juri tetap**, yaitu ensemble tiga "
         "classifier DistilBERT bahasa Jawa [@wongso2021] (seed 42, 13, 2024). Juri ini sengaja berbeda dari classifier "
         "rerank supaya akurasi tingkat tidak naik palsu, dan bobotnya sama untuk semua eksperimen. Selisih chrF++ terhadap "
         "model final diuji dengan paired bootstrap per grup (1.000 sampel, confidence interval 90%); untuk varian tiga seed, sampel grup "
         "yang sama dipakai untuk semua seed lalu selisihnya dirata-ratakan."),
("para", "**Varian pembanding.** Selain resep utama, kami menguji delapan keluarga metode: "
         "(1) zero-shot M2M100 dan NLLB-200; (2) fine-tuning dengan dan tanpa tag, termasuk NLLB-600M; (3) resep v2 dengan "
         "variasi data Ngoko Alus dan label smoothing; (4) data tambahan: NusaX bahasa Jawa [@nusax], Krama Alus sintetis "
         "hasil substitusi leksikon Krama ke Krama Alus, self-training dengan pseudo-label Krama Alus yang disaring "
         "reranker [@selftrain], serta gabungan data eksternal NgokoKrama [@yuliawati2025], NusaX, dan NusaTranslation "
         "[@nusawrites]; (5) model lain, yaitu Cendol mT5-base [@cendol; @mt5] dan LLM Qwen3-4B-Instruct [@qwen3] serta "
         "Gemma 3 4B [@gemma3] dengan prompt zero-shot dan tiga contoh; (6) post-processing berupa post-editing leksikon "
         "[@amazon]; (7) sinyal makna di validation set, yaitu rerank pool beam 8 dan 16 dengan skor back-translation Jawa ke "
         "Indonesia serta konverter Krama ke Krama Alus; dan (8) perbaikan typo data."),

("h1", "Result"),
("para", "Subbab ini menyajikan perbandingan di test set ([[tab:cmp]], [[tab:cls]], [[fig:trade]]), kurva training "
         "([[fig:kurva]]), efek perbaikan data ([[fig:typo]]), eksperimen validation set ([[tab:valid]], [[fig:forest]], "
         "[[tab:neg]]), analisis kesalahan ([[fig:konfusi]], [[fig:oov]], [[tab:contoh]]), dan learning curve ([[fig:lc]])."),
("h2", "Perbandingan metode di test set"),
("para", f"[[tab:cmp]] menunjukkan tiga lompatan besar. Fine-tuning saja menaikkan chrF++ dari {c('zs_nllb')} (NLLB zero-shot) "
         f"ke {c('ft_notag')}, tetapi tanpa tag model hanya mengenai tingkat yang diminta pada {a('ft_notag')} permintaan, "
         f"kira-kira setara menebak. Menambah source tag menaikkan akurasi tingkat ke {a('ft_tag_m2m')}, dan resep v2 "
         f"(init embedding tag, oversampling, multi-task) menaikkannya ke {a('v2_beam')}. Pada model final, rerank menaikkan "
         f"akurasi Krama Alus dari {a('v2_beam', 'krama_alus')} ke {a('demo', 'krama_alus')}, sedangkan chrF++ "
         f"{c('v2_beam')} menjadi {c('demo')} (selisih {ci('v2_beam')}, {nol(*ci_raw('v2_beam'))}). Pola ini sama dengan "
         "temuan pada bahasa Jepang dan Korea: tag memberi lompatan terbesar, rerank menambah akurasi tingkat "
         "[@feely; @hwtsc]. [[tab:cls]] menunjukkan bahwa kedua classifier paling lemah pada Krama Alus, dan recall juri "
         f"tetap untuk Krama Alus ({n(PRF['juri_tetap']['krama_alus']['R'])}) menjadi batas atas yang realistis bagi angka "
         "akurasi Krama Alus di bagian A."),
("para", "Model final tidak unggul di setiap sumbu. Pada chrF++, tiga varian lebih tinggi dengan confidence interval selisih yang tidak "
         f"memuat nol: NLLB-600M resep v2 ({c('v2_nllb')}; {ci('v2_nllb')}), self-training pseudo Krama Alus ({c('st')}; "
         f"{ci('st')}), dan resep final tanpa rerank ({c('v2_beam')}; {ci('v2_beam')}). Ketiganya lebih lemah di Krama Alus "
         f"({a('v2_nllb', 'krama_alus')}, {a('st', 'krama_alus')}, dan {a('v2_beam', 'krama_alus')} lawan "
         f"{a('demo', 'krama_alus')}). Sebaliknya, dua varian dengan akurasi Krama Alus lebih tinggi (v2 + Ngoko Alus + "
         f"label smoothing dan self-training + NusaX, keduanya {a('v2_na_ls', 'krama_alus')}) hanya unggul dua dari 75 "
         "permintaan, dan selisih chrF++ keduanya memuat nol. Jadi tidak ada varian yang lebih baik secara meyakinkan pada "
         "kedua sumbu sekaligus, sedangkan varian tanpa resep v2 berada jelas di bawah model final. Model final sebelum "
         f"perbaikan data mencapai chrF++ {c('v2_lama')} dan pemenang di validation set pada data terkoreksi {c('win_typo')}, dengan "
         f"akurasi Krama Alus {a('v2_lama', 'krama_alus')} dan {a('win_typo', 'krama_alus')}. Lima varian lama yang prediksinya tidak tersimpan "
         "dilaporkan terpisah di [[tab:hist]]; Cendol mT5-base di sana menerjemahkan lebih baik tetapi lebih jarang menuruti "
         "tag Krama Alus. [[fig:trade]] memperlihatkan trade-off ini: varian dengan chrF++ tertinggi justru paling lemah di "
         "Krama Alus, dan sebagian besar varian resep v2 mengumpul di sekitar model final."),
("table", "cmp", "Comparison Method, bagian A: terjemahan (test set: chrF++ dan BLEU pada 176 kalimat; akurasi tingkat pada 225 permintaan kontrol)",
 ["No", "Method", "chrF++", "BLEU", "Akurasi tingkat", "Akurasi Krama Alus", "Selisih chrF++ vs final (confidence interval 90%)"],
 TEST_ROWS, [0.8, 6.0, 1.3, 1.3, 1.7, 1.7, 2.9],
 "(a) dilatih pada empat tingkat, dinilai pada tiga tingkat; (b) rata-rata tiga seed; (c) dilatih pada data terkoreksi; "
 "baris lain dilatih pada data sebelum perbaikan. Semua baris dinilai terhadap referensi test terkoreksi. "
 "Selisih = chrF++ varian dikurangi model final pada sampel bootstrap per grup. "
 "Juri tetap tidak dipakai untuk zero-shot karena model tanpa tag tidak menerima permintaan tingkat."),
("table", "cls", "Comparison Method, bagian B: classifier tingkat pada 176 referensi test (precision, recall, F1-score)",
 ["No", "Method", "Tingkat", "n", "P", "R", "F1-Score"],
 CLS_ROWS, [0.8, 6.0, 2.4, 1.0, 1.5, 1.5, 1.8],
 "Juri tetap menilai akurasi tingkat di bagian A; reranker memilih kandidat saat decoding. Recall reranker sama dengan "
 "akurasi per kelas yang dicatat kernel model final."),
("table", "hist", "Varian dengan skor test historis (prediksi berreferensi tidak tersimpan; referensi sebelum perbaikan)",
 ["No", "Method", "chrF++", "BLEU", "Akurasi tingkat", "Akurasi Krama Alus", "Sumber"],
 HIST_ROWS, [0.8, 6.0, 1.3, 1.3, 1.7, 1.7, 2.9],
 "(d) akurasi tingkat dari classifier di dalam kernel, bukan juri tetap. Baris tanpa tanda: akurasi tingkat dari "
 "juri tetap pada output kontrol yang tersimpan. Angka tidak dapat dibandingkan langsung dengan bagian A karena "
 "referensinya berbeda satu kalimat dan tidak ada bootstrap confidence interval."),
("figure", "trade", "fig04_tradeoff_test.png", "Trade-off kualitas terjemahan (chrF++ test) dan akurasi Krama Alus per varian; "
           "nomor mengikuti Tabel Comparison Method dan tabel historis. Tanda belah ketupat memakai classifier kernel."),
("h2", "Kurva training dan pemilihan checkpoint"),
("para", f"[[fig:kurva]]a menunjukkan chrF++ di validation set resep final per epoch. Kualitas naik cepat sampai sekitar epoch 5 lalu "
         f"melandai; pada data terkoreksi puncaknya di epoch {KUR['best_final']}. Training ulang di dua kernel berbeda "
         "(run empat varian dan run khusus model final) menghasilkan 15 nilai chrF++ yang identik, sehingga training "
         f"deterministik untuk seed yang sama. Yang berubah adalah skor pemilihan ([[fig:kurva]]b): model lama memilih epoch "
         f"{KUR['best_lama']}, model baru epoch {KUR['best_final']}. Karena data dan classifier kernel sama-sama berubah, "
         "perpindahan epoch ini tidak dapat diatribusikan ke salah satunya; yang jelas, permukaan skor di epoch 10 sampai 15 "
         "datar sehingga selisih kecil pada classifier cukup untuk memindahkan pilihan."),
("figure", "kurva", "fig07_kurva_training.png", "(a) chrF++ di validation set per epoch resep final (beam, tanpa rerank) pada data "
           "terkoreksi dan data sebelum perbaikan. (b) Skor pemilihan checkpoint; garis putus-putus menandai epoch terpilih."),
("h2", "Efek perbaikan typo"),
("para", f"Pada referensi test terkoreksi yang sama, model sebelum perbaikan mencapai chrF++ {n(TY['skor_lama']['all']['chrF++'])} "
         f"dan model final {n(TY['skor_baru']['all']['chrF++'])}; selisihnya {n(TY_D)} dengan confidence interval 90% "
         f"[{n(TY_CI[0])}; {n(TY_CI[1])}] yang {nol(*TY_CI)} ([[fig:typo]]a). Kedua model berbeda epoch terpilih dan bobot "
         "rerank, jadi perbandingan ini tidak mengisolasi efek data, dan tidak menunjukkan perubahan kualitas yang terdeteksi. "
         f"Efek yang terlihat ada di permukaan output: dari {TY['n_bentuk']} bentuk kata yang hilang dari data setelah "
         f"perbaikan, model lama masih menulis {TY['kontrol_lama']['n_output']} di antara 225 output kontrol (misalnya "
         f"*{TY['kontrol_lama']['contoh'][0][1][0]}*), sedangkan model final {TY['kontrol_baru']['n_output']} "
         "([[fig:typo]]b). Bagi pengguna demo, inilah perbedaan yang paling terlihat."),
("figure", "typo", "fig10_perbaikan_typo.png", "(a) chrF++ test model sebelum dan sesudah perbaikan data pada referensi "
           "terkoreksi yang sama. (b) Jumlah output kontrol yang memuat bentuk typo lama."),
("h2", "Eksperimen di validation set"),
("para", "Setelah resep final dibekukan, eksperimen berikut dijalankan hanya di validation set (175 kalimat) agar test set tidak "
         "dipakai berulang ([[tab:valid]]). Mengulang resep lama dengan tiga seed menghasilkan chrF++ "
         f"{n(min(m_['all'] for m_ in ms))} sampai {n(max(m_['all'] for m_ in ms))}; seed 42 mengulang training secara "
         "identik tetapi classifier kernel yang dilatih ulang memilih epoch lain. Jadi variasi terbesar berasal dari "
         "pemilih checkpoint, dan model final sebelum perbaikan berada di ujung atas sebaran validation set."),
("table", "valid", "Eksperimen pada validation set (chrF++)",
 ["Varian", "Semua", "Ngoko", "Krama", "Krama Alus", "Catatan"],
 VALID_ROWS, [5.4, 1.45, 1.3, 1.3, 1.5, 5.3],
 f"Model final dan pemenang validation set hanya punya chrF++ total di ringkasan kernel. Konverter Krama ke Krama Alus dengan "
 f"input referensi Krama mencapai chrF++ {n(V['konverter']['chrF_konverter'])} (salinan Krama {n(V['konverter']['chrF_salinan'])}) "
 f"dan juri Krama Alus {V['konverter']['juri_KA_konverter']}/{V['konverter']['n']}, tetapi audit kami menemukan fakta inti rusak "
 f"pada 13 dari 26 kalimat."),
("para", f"Data eksternal paling jelas membantu Ngoko ([[fig:forest]]). Gabungan semua data eksternal menaikkan chrF++ di validation set "
         f"{n(ext['semua']['all']['delta'])} poin (confidence interval 90% [{n(ext['semua']['all']['interval_90'][0])}; "
         f"{n(ext['semua']['all']['interval_90'][1])}]), hampir seluruhnya dari Ngoko ({n(ext['semua']['ngoko']['delta'])}), "
         "sesuai isi NusaX dan NusaTranslation yang berbentuk Ngoko. Untuk Krama dan Krama Alus, semua confidence interval memuat nol, "
         f"dan menambah epoch dari 15 ke 20 tidak mengubah chrF++ ({n(ext['ep20']['all']['delta'])}). Update step ikut "
         "bertambah bersama data, dan korpus NgokoKrama tidak berlisensi, sehingga varian ini tidak dijadikan model final."),
("figure", "forest", "fig08_forest_valid.png", "Selisih chrF++ di validation set (titik) dan bootstrap confidence interval 90% per grup untuk data "
           "eksternal (acuan: resep lama seed 42) dan 20 epoch (acuan: semua data, 15 epoch). Hijau: confidence interval di atas nol."),
("para", f"[[tab:neg]] meringkas upaya yang gagal di gerbangnya. NLLB-600M dengan resep yang sama mencapai chrF++ Ngoko "
         f"{n(V['nllb600']['ngoko'])}, lebih tinggi dari model sebelum perbaikan ({n(V['demo']['ngoko'])}), tetapi Krama Alus-nya "
         f"turun ke {n(V['nllb600']['krama_alus'])}. Konverter Krama ke Krama Alus menaikkan chrF++ dan akurasi tingkat, "
         "tetapi sering *menebak* kata alus (misalnya *pundhut*) yang mengubah fakta. LLM 4B dengan prompt masih banyak menulis "
         "bahasa Indonesia atau kata Jawa yang tidak berhubungan. Model back-translation Jawa ke Indonesia yang dipakai untuk "
         f"skor makna mencapai chrF++ {n(VL['reverse']['ep15'])} di validation set (20 epoch: {n(VL['reverse']['ep20'])}), cukup "
         "untuk lolos uji fakta sederhana tetapi tidak cukup untuk memperbaiki pilihan kandidat."),
("table", "neg", "Upaya yang tidak lolos gerbang (detail per varian di Lampiran A)",
 ["Varian", "Gerbang yang ditetapkan", "Hasil"],
 NEG_ROWS, [5.6, 5.0, 6.0], None),
("h2", "Analisis kesalahan"),
("para", f"**Kesalahan tingkat.** [[fig:konfusi]] membandingkan perilaku juri tetap pada referensi dan pada output model "
         f"final. Pada referensi Krama Alus, juri sudah salah pada {KA_REF[1]} dari {sum(KA_REF)} kalimat dan selalu "
         f"menebaknya sebagai Krama. Pada output, permintaan Krama Alus yang dinilai Krama turun dari {KA_B[1]} (beam 4) ke "
         f"{KA_R[1]} setelah rerank, dan tidak ada output yang dinilai Ngoko. Kesalahan tingkat yang tersisa hampir "
         "seluruhnya pertukaran Krama dan Krama Alus, dua tingkat yang kosakatanya paling banyak tumpang tindih. Panel "
         "referensi menunjukkan perilaku alat ukur, bukan pembagian kesalahan antara juri dan penerjemah."),
("figure", "konfusi", "fig09_confusion_juri.png", "Confusion matrix juri tetap: (a) pada 176 referensi test, (b) dan (c) pada "
           "225 output kontrol model final tanpa dan dengan rerank. Angka atas: jumlah; bawah: persen per baris."),
("para", f"**Kesalahan makna dan kosakata.** Akurasi tingkat tidak menjamin makna. [[fig:oov]] memperlihatkan bahwa chrF++ "
         f"per kalimat turun seiring proporsi token referensi yang tidak pernah muncul di training data: rata-ratanya "
         f"{n(OOV['bins'][0]['mean'], 1)} bila semua token pernah dilihat dan {n(OOV['bins'][-1]['mean'], 1)} bila lebih dari 40% "
         f"token out-of-vocabulary (Spearman {n(OOV['spearman'])}). Setelah panjang referensi dikendalikan dengan regresi linear, setiap "
         f"kenaikan 10 poin persentase token out-of-vocabulary menurunkan chrF++ {n(-REG['coef_per_10pp'])} poin (bootstrap confidence interval 90% per grup "
         f"[{n(REG['ci90'][0])}; {n(REG['ci90'][1])}], {n(int(REG['B']))} sampel). "
         "Kedua besaran dihitung terhadap satu referensi per kalimat, jadi sebagian penurunan bisa berasal dari referensi "
         "yang memakai sinonim; [[tab:contoh]] menunjukkan bahwa yang dominan adalah kata isi yang diganti."),
("figure", "oov", "fig11_oov_chrf.png", "(a) chrF++ per kalimat test model final terhadap proporsi token referensi di luar "
           "vocabulary training data. (b) Rata-rata chrF++ per kelompok proporsi beserta jumlah kalimat."),
("table", "contoh", "Contoh kesalahan model final (aturan pilih tetap: chrF++ terendah per tingkat, ditambah terendah di kelompok token out-of-vocabulary tertinggi)",
 ["Index", "Tingkat", "Sumber Indonesia", "Referensi", "Output model final", "chrF++", "Token out-of-vocabulary"],
 CONTOH_ROWS, [1.1, 1.5, 3.6, 3.6, 3.6, 1.3, 1.5],
 "Aturan pilih ditetapkan sebelum membaca contoh; nilai chrF++ dipakai untuk memilih, sedangkan kebenaran fakta "
 "diperiksa terhadap sumber Indonesia."),
("para", "Audit manual 27 output Krama Alus pada model sebelum perbaikan (Lampiran B) menemukan pola yang sama: 18 salah makna, "
         "5 salah makna sekaligus salah arah hormat, 1 salah tingkat saja, dan 3 lolos. Audit itu dilakukan dua asisten, "
         "bukan penutur asli, sehingga angkanya adalah taksonomi kerja."),
("h2", "Learning curve"),
("para", "Untuk menguji apakah kesalahan makna dibatasi jumlah data, resep lama dilatih ulang pada subset 25, 50, 75, dan "
         "100% grup training (diambil per grup, stratified menurut keberadaan Krama Alus, dua permutasi). chrF++ di validation set naik "
         f"dari {n(lc_mean(0.25))} ke {n(lc_mean(0.5))}, {n(lc_mean(0.75))}, dan {n(lc_mean(1.0))} ([[fig:lc]]a); Krama Alus "
         f"naik dari {n(lc_mean(0.25, 'krama_alus'))} ke {n(lc_mean(1.0, 'krama_alus'))}. Sebaliknya, akurasi Krama Alus "
         "menurut juri tetap sudah 0,93 sampai 0,96 sejak subset terkecil. Proporsi token referensi validation set yang tidak "
         "pernah muncul di training data turun dari 38% ke 23%, sejalan dengan [[fig:oov]]."),
("para", "Karena epoch dibuat tetap, subset kecil juga mendapat update step lebih sedikit [@haddow]. Kami menjalankan "
         "kontrol dengan jumlah update step terjadwal disamakan (1.905) dan rerank pada bobot titik akhir. Model 100% tetap unggul "
         f"{n(KL['gap']['f050_s1'])} dan {n(KL['gap']['f050_s0'])} chrF++ atas dua subset 50% (bootstrap confidence interval 90% "
         f"[{n(KL['boot']['f050_s1']['gap_boot_CI90'][0])}; {n(KL['boot']['f050_s1']['gap_boot_CI90'][1])}] dan "
         f"[{n(KL['boot']['f050_s0']['gap_boot_CI90'][0])}; {n(KL['boot']['f050_s0']['gap_boot_CI90'][1])}]), sedangkan "
         "menggandakan update step untuk subset 50% hanya menaikkan chrF++ sekitar 0,7 ([[fig:lc]]b)."),
("figure", "lc", "fig05_learning_curve.png", "(a) Learning curve chrF++ di validation set per tingkat (titik kecil: tiap permutasi subset). "
           "(b) Kontrol dengan jumlah update step disamakan."),

("h1", "Discussion"),
("para", "**Kontrol tingkat sudah tercapai; makna belum.** Hasil terpenting kami adalah pemisahan dua jenis kesalahan. "
         "Source tag dan rerank membuat model menuruti tingkat yang diminta pada sebagian besar permintaan, learning curve "
         "menunjukkan kepatuhan pada tag sudah jenuh pada beberapa ratus kalimat, dan confusion matrix menunjukkan kesalahan "
         "tingkat yang tersisa hampir hanya pertukaran Krama dan Krama Alus. Yang tersisa adalah kesalahan makna: model "
         "menulis kata yang *terdengar* alus tetapi salah isi, terutama pada kalimat dengan kosakata yang belum pernah dilihat. "
         "Fenomena ini dekat dengan hallucination dan penggantian isi pada NMT [@halluc; @needle]."),
("para", "**Mengapa trik decoding buntu.** Rerank hanya bisa memilih di antara kandidat yang dihasilkan model. Audit "
         "kandidat menunjukkan top-1 kehilangan fakta pada 15 dari 22 baris yang diaudit, dan hanya satu yang punya kandidat "
         "benar di pool beam 16. Skor back-translation lolos uji fakta (19 dari 20) tetapi tetap menurunkan chrF++ Krama Alus. "
         "Quality-aware decoding dan MBR [@qad; @mbr] mengandaikan pool kandidat yang cukup kaya; pada data sekecil ini "
         "pengandaian itu tidak terpenuhi. Perbaikan harus datang dari generator, bukan dari pemilih."),
("para", "**Data: jumlah, jenis, dan kebersihannya.** Learning curve dengan kontrol update step mendukung bahwa data paralel "
         "tambahan masih akan menaikkan kualitas, tetapi jenis data lebih menentukan daripada jumlahnya. Data eksternal Ngoko "
         "menaikkan Ngoko saja; Krama Alus sintetis menurunkan akurasi Krama Alus karena hanya mengganti kata tanpa mengubah "
         "struktur kalimat, sejalan dengan temuan bahwa augmentasi sintetis untuk formalitas bisa merugikan [@lee2023; @amazon]. "
         "Pseudo-label self-training lolos saringan tingkat tetapi banyak yang rusak maknanya, karena reranker tidak menilai "
         "makna. Perbaikan typo oleh penutur tidak mengubah skor secara terdeteksi, tetapi menghilangkan ejaan keliru dari "
         "output; untuk sistem yang dipakai orang, kebersihan data terlihat langsung meski tidak terlihat di metrik korpus. "
         "Data yang paling mungkin membantu adalah paralel Indonesia-Krama Alus yang ditulis atau diperiksa penutur, seperti "
         "yang dilakukan NusaWrites untuk bahasa daerah lain [@nusawrites]."),
("para", "**Mengapa LLM kecil belum cukup.** Qwen3 dan Gemma 3 berukuran 4B memperoleh 13 sampai 17 poin chrF++ dari tiga "
         "contoh di prompt, tetapi tetap jauh di bawah model 418M yang melalui fine-tuning. Pada bahasa daerah dengan data paralel "
         "sedikit, model kecil yang dilatih khusus masih lebih kuat daripada LLM umum berukuran sedang yang hanya diberi "
         "contoh; LLM komersial yang jauh lebih besar dilaporkan lebih baik pada dataset yang sama [@prayoga2026], tetapi "
         "kontaminasi data test belum dapat disingkirkan."),
("para", "**Keterbatasan.** Pertama, output belum dinilai penutur asli; audit makna dilakukan dua asisten. Kedua, juri tingkat "
         f"hanya {n(PRF['juri_tetap']['krama_alus']['R'])} recall pada referensi Krama Alus, sehingga akurasi Krama Alus "
         "cenderung under-estimate, dan classifier yang dipakai memilih checkpoint menjadi sumber variasi terbesar antar run. "
         "Ketiga, sebagian besar perbandingan hanya satu seed, test set berisi 27 kalimat Krama Alus, dan resep model final "
         "dipertahankan sesudah angka test tersedia, sehingga selisih kecil antar varian resep v2 tidak boleh dibaca sebagai "
         "peringkat. Keempat, dataset berisi kalimat pendek dari satu domain, sehingga kinerja pada kalimat panjang atau "
         "dialek belum diketahui."),

("h1", "Conclusion"),
("para", f"Kami membangun MT Indonesia ke Jawa yang tingkat tuturnya dapat dipilih lewat source tag. Resep fine-tuning "
         f"M2M100-418M dengan inisialisasi embedding tag, oversampling Krama Alus, multi-task Krama ke Krama Alus, dan rerank "
         f"classifier tingkat, dilatih pada data yang typo-nya diperbaiki penutur, mencapai chrF++ {c('demo')}, BLEU "
         f"{c('demo', m='BLEU')}, dan akurasi tingkat {a('demo')} (Krama Alus {a('demo', 'krama_alus')}) pada test set. Dari "
         "delapan keluarga metode yang dibandingkan, tidak ada yang secara meyakinkan lebih baik pada kualitas terjemahan dan "
         "akurasi Krama Alus sekaligus: varian dengan chrF++ lebih tinggi (NLLB-600M, self-training) lebih lemah di Krama "
         "Alus, dan LLM 4B dengan prompt tertinggal jauh. Kesalahan yang tersisa terutama kesalahan makna dan kosakata, bukan tingkat: chrF++ "
         "kalimat turun seiring banyaknya kata yang belum pernah dilihat, dan learning curve dengan kontrol update step "
         "menunjukkan kualitas masih naik bersama jumlah data paralel."),
("para", "Pekerjaan lanjutan yang kami sarankan: (1) evaluasi manusia oleh penutur Jawa dengan skala makna dan kesesuaian "
         "tingkat; (2) pengumpulan data paralel Indonesia-Krama Alus yang diperiksa penutur, termasuk kemungkinan memakai "
         "korpus NgokoKrama setelah lisensinya jelas [@yuliawati2025]; (3) metrik makna yang sadar arah hormat untuk "
         "menggantikan chrF++ sebagai penilai utama; dan (4) model yang lebih besar seperti NLLB atau LLM bahasa daerah "
         "[@nllb2024; @cendol] setelah data hormat yang cukup tersedia."),
("refs",),

("h1", "Lampiran A. Inventaris eksperimen"),
("para", f"[[tab:inv]] memetakan setiap folder *kaggle* di repositori ({len(INV)} folder) ke tempat hasilnya dilaporkan, "
         "atau ke alasan bila tidak dilaporkan sebagai baris tersendiri. Daftar ini diperiksa otomatis saat paper dibangun: "
         "build gagal bila ada folder tanpa baris."),
("table", "inv", "Inventaris eksperimen", ["Folder", "Metode", "Split", "Dilaporkan di", "Alasan"],
 INV_ROWS, [3.4, 5.2, 1.7, 2.6, 3.6], None),
("h1", "Lampiran B. Audit historis model sebelum perbaikan data"),
("para", "Audit manual 27 output Krama Alus berreferensi dibuat pada model final sebelum perbaikan data (berkas prediksi "
         "final_3lv_v2/output/pred_m2m_base_rerank2.0.csv). Label per kalimat dan cek silangnya tersimpan di catatan "
         "diskusi tanggal 22 November 2026 ([[fig:audit]]). Diagram fishbone ([[fig:fish]]) merangkum dugaan penyebab dari audit itu."),
("figure", "audit", "fig06_audit_ka.png", "Hasil audit manual 27 output Krama Alus model sebelum perbaikan data (test set)."),
("figure", "fish", "fig02_fishbone_krama_alus.png", "Diagram fishbone dugaan penyebab output Krama Alus yang salah makna atau salah tingkat."),
]
