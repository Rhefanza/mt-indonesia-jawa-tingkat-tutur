"""Gambar pengganti untuk Laporan UAS NLP (Revisi 2) di Google Docs.

Istilah internal ("resep v2", "juri", "pemenang", "kernel") diganti istilah yang dipakai di teks laporan
(metode usulan, fixed judge, judge per run). Angka Gambar 7 diambil dari Tabel 5 dan Tabel 8 laporan Revisi 2,
bukan dari data/results.json (yang masih memuat model sebelum perbaikan tahap 2).

Output: paper/output/gambar_revisi2/*.png
Jalankan: py -3.12 paper/script/figures_revisi2.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

import figures as F  # gaya (rcParams), warna, dan results.json yang sama dengan gambar lain

C, R, LVN = F.C, F.R, F.LVN
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "gambar_revisi2")
os.makedirs(OUT, exist_ok=True)


def save(fig, name):
    p = os.path.normpath(os.path.join(OUT, name))
    fig.savefig(p, bbox_inches="tight", facecolor="white", dpi=220)
    plt.close(fig)
    return p


def koma(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


# ---------------------------------------------------------------- Gambar 7: trade-off chrF++ vs akurasi Krama Alus
# (nomor baris, chrF++ test, akurasi Krama Alus, kelompok). Baris 1-3 tidak punya akurasi tingkat,
# baris 16 (lexicon post-editing) identik dengan baris 11 dan baris 21 (beam 8) hampir identik dengan baris 20,
# sehingga keduanya tidak digambar terpisah. Baris 23-27 (Cendol) dari kaggle/final_cendol_v2/output/tabel5_vs_cendol.json.
import json as _json
_CJ = {r["no"]: r for r in _json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kaggle",
       "final_cendol_v2", "output", "tabel5_vs_cendol.json"), encoding="utf-8"))}
T5 = [(4, 42.05, 0.267, "ft"), (5, 54.89, 0.267, "ft"), (6, 54.92, 0.253, "ft"), (7, 55.60, 0.271, "ft"),
      (8, 58.04, 0.698, "ft"), (9, 57.09, 0.556, "ft"),
      (10, 58.30, 0.747, "mu"), (11, 58.81, 0.867, "mu"), (12, 58.86, 0.920, "mu"), (13, 60.25, 0.787, "mu"),
      (14, 59.65, 0.880, "dt"), (15, 58.16, 0.920, "dt"),
      (17, 58.40, 0.827, "mu"), (18, 57.91, 0.893, "mu"), (19, 57.88, 0.787, "mu"), (20, 58.67, 0.773, "mu"),
      (22, 58.62, 0.867, "mu")] + [(n, _CJ[n]["chrF++"], _CJ[n]["ka"], "final" if n == 27 else "ml") for n in (23, 24, 25, 26, 27)]
T8 = [(28, 59.74, 0.880, "dt"), (29, 58.82, 0.827, "dt"), (30, 60.44, 0.853, "dt")]
KEL = {"ft": ("Fine-tuning (tahap awal)", "#4C78A8"), "mu": ("Metode usulan dengan M2M100 dan variannya", "#C0392B"),
       "final": ("Cendol mT5-base", "#F58518"), "dt": ("Data tambahan", "#2E8B57"),
       "ml": ("Cendol mT5-base", "#F58518")}


def gambar7():
    fig, (ax, az) = plt.subplots(1, 2, figsize=(7.4, 3.6), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.25]})
    ZX, ZY = (57.5, 63.5), (0.62, 0.95)
    zoff = {8: (7, -3), 10: (7, -3), 11: (7, 4), 12: (7, 2), 13: (7, -3), 14: (-14, 6), 15: (7, 2), 17: (7, 2),
            18: (7, 2), 19: (7, 2), 20: (-22, -10), 22: (-15, 3), 28: (6, 6), 29: (7, -5), 30: (7, -3),
            23: (6, 2), 24: (6, 3), 25: (-15, -3), 26: (6, -6), 27: (-30, 8)}
    for rows, mk in ((T5, "o"), (T8, "D")):
        for no, x, y, k in rows:
            col = KEL[k][1]
            for axx, big in ((ax, 46 if k == "final" else 22), (az, 95 if k == "final" else 40)):
                axx.scatter(x, y, s=big, marker=mk, color=col, edgecolor="black" if k == "final" else "white",
                            lw=0.8 if k == "final" else 0.6, zorder=3)
            lab = {27: "27 (model final)", 20: "20, 21"}.get(no, str(no))
            if ZX[0] <= x <= ZX[1] and ZY[0] <= y <= ZY[1]:
                az.annotate(lab, (x, y), xytext=zoff.get(no, (6, 2)),
                            textcoords="offset points", fontsize=7.5, fontweight="bold" if k == "final" else "normal")
            else:
                off = {6: (5, -9), 5: (-10, 3)}.get(no, (5, 2))
                ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", fontsize=7)
    ax.add_patch(Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False, ec="#555555", lw=0.8, ls="--"))
    ax.set_xlim(40, 65); ax.set_ylim(0.15, 1.0); az.set_xlim(*ZX); az.set_ylim(*ZY)
    for a in (ax, az):
        a.set_xlabel("chrF++ test (176 kalimat)")
        a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: koma(v)))
        a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: koma(v, 1) if v % 1 else f"{v:.0f}"))
    ax.set_ylabel("akurasi Krama Alus (75 request)")
    ax.set_title("(a) Semua varian"); az.set_title("(b) Perbesaran kotak putus-putus")
    for lab, col in [("Fine-tuning (tahap awal)", "#4C78A8"), ("Metode usulan dengan M2M100", "#C0392B"),
                     ("Data tambahan", "#2E8B57"), ("Cendol mT5-base", "#F58518")]:
        ax.scatter([], [], color=col, label=lab, s=22)
    ax.scatter([], [], marker="o", color="#777777", label="fixed judge (Tabel 5)", s=18)
    ax.scatter([], [], marker="D", color="#777777", label="judge per run (Tabel 8)", s=18)
    ax.legend(frameon=False, fontsize=6.1, loc="upper left")
    return save(fig, "gambar07_tradeoff.png")


# ---------------------------------------------------------------- Gambar 11: learning curve + kontrol update step
def gambar11():
    lc = R["valid"]["learning_curve"]; kl = R["valid"]["kontrol_langkah"]
    runs = {k: v for k, v in lc.items() if not k.startswith("_")}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True, gridspec_kw={"width_ratios": [1.5, 1]})
    for lv in ["all", "ngoko", "krama", "krama_alus"]:
        pts = sorted((v["n_kalimat"], v["chrF++"][lv]) for v in runs.values())
        fr = {}
        for n, c in pts:
            fr.setdefault(round(n, -1), []).append(c)
        xx = sorted(fr); yy = [np.mean(fr[k]) for k in xx]
        col = "#222222" if lv == "all" else C[lv]
        axs[0].plot(xx, yy, "-o", color=col, ms=3.5, lw=1.6 if lv == "all" else 1.1,
                    label="semua tingkat" if lv == "all" else LVN[lv])
        axs[0].scatter([p[0] for p in pts], [p[1] for p in pts], color=col, s=7, alpha=0.45)
    axs[0].set_xscale("log", base=2); axs[0].set_xticks([350, 700, 1050, 1395], ["350", "700", "1.050", "1.395"])
    axs[0].minorticks_off()
    axs[0].set_xlabel("kalimat training (subset per group)"); axs[0].set_ylabel("chrF++ validation (reranking)")
    axs[0].set_title("(a) Learning curve, 15 epoch"); axs[0].legend(frameon=False, fontsize=6.8, ncol=2)
    ak = kl["akhir"]
    names = ["f050_s0", "f050_s1", "f100"]; labs = ["50%\n(subset A)", "50%\n(subset B)", "100%"]
    vals = [ak[n]["all"]["chrF++"] for n in names]
    axs[1].bar(labs, vals, color=["#9DB4CC", "#9DB4CC", "#4C78A8"])
    for i, v in enumerate(vals):
        axs[1].text(i, v + 0.3, koma(v), ha="center", fontsize=7)
    axs[1].set_ylim(50, 65); axs[1].set_ylabel("chrF++ validation, epoch terakhir")
    axs[1].set_title("(b) Update step disamakan: 1.905")
    return save(fig, "gambar11_learning_curve.png")


# ---------------------------------------------------------------- Gambar 12: confusion matrix fixed judge
def gambar12():
    cm = R["analisis"]["cm"]  # angka sama dengan gambar lama; output = model data tahap 1 (sesuai caption dan teks)
    pan = [("referensi", "(a) Fixed judge pada reference test"), ("beam4", "(b) Model tahap 1, beam 4"),
           ("rerank", "(c) Model tahap 1, reranking")]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), constrained_layout=True)
    lab = ["Ngoko", "Krama", "Krama\nAlus"]
    for ax, (key, title) in zip(axs, pan):
        m = np.array(cm[key]); pr = m / m.sum(1, keepdims=True)
        ax.imshow(pr, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{m[i, j]}\n{pr[i, j] * 100:.0f}%", ha="center", va="center", fontsize=7,
                        color="white" if pr[i, j] > 0.6 else C["ink"])
        ax.set_xticks(range(3), lab, fontsize=7); ax.set_yticks(range(3), lab, fontsize=7)
        ax.set_title(title, fontsize=8.5); ax.set_xlabel("prediksi fixed judge", fontsize=7.5)
        for sp in ax.spines.values(): sp.set_visible(False)
    axs[0].set_ylabel("label reference", fontsize=7.5); axs[1].set_ylabel("tingkat yang diminta", fontsize=7.5)
    return save(fig, "gambar12_confusion_matrix.png")


# ---------------------------------------------------------------- Gambar 18: fishbone
def gambar18():
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.set_xlim(-2.9, 13.6); ax.set_ylim(0, 7); ax.axis("off")
    ax.annotate("", (11.2, 3.5), (-0.6, 3.5), arrowprops=dict(arrowstyle="-|>", lw=1.6, color=C["ink"]))
    ax.add_patch(FancyBboxPatch((11.25, 2.55), 2.15, 1.9, boxstyle="round,pad=0.03", fc="#FBE9E7", ec=C["accent"]))
    ax.text(12.32, 3.5, "Output\nKrama Alus\nsalah makna\natau tingkat", ha="center", va="center", fontsize=7.2, fontweight="bold")
    cats = [
        ("Data", 0.9, True, ["Krama Alus hanya\n210 kalimat train", "23% token reference valid\ntidak ada di train",
                             "kalimat pendek (rata-rata 8 kata)"]),
        ("Model", 5.2, True, ["cenderung menghasilkan\nKrama biasa","kata hormat berlebihan\n(dipunpundhut)",
                              "tidak ada sinyal makna"]),
        ("Decoding", 9.5, True, ["reranker hanya menilai tingkat", "candidate jarang memuat\nterjemahan yang benar"]),
        ("Evaluasi", 0.9, False, ["pemilihan checkpoint\ntidak stabil antar-run", "chrF++ tidak menilai\narah hormat",
                                  "recall fixed judge\nKrama Alus 0,89"]),
        ("Bahasa", 5.2, False, ["arah hormat\n(siapa yang dihormati)", "Krama Inggil vs Krama Andhap"]),
        ("Augmentasi", 9.5, False, ["pseudo-label berubah makna", "Krama Alus sintetis\nmasih berstruktur Krama"]),
    ]
    for name, x, top, items in cats:
        y0 = 6.4 if top else 0.6
        ax.plot([x, x + 1.3], [y0, 3.5], color=C["muted"], lw=1.1)
        ax.text(x - 0.05, y0 + (0.22 if top else -0.22), name, ha="center", va="bottom" if top else "top",
                fontsize=8.5, fontweight="bold", color=C["accent"])
        for i, it in enumerate(items):
            t = (i + 1) / (len(items) + 1)
            yy = y0 + (3.5 - y0) * t; xx = x + 1.3 * t
            ax.plot([xx - 0.25, xx], [yy, yy], color=C["muted"], lw=0.7)
            ax.text(xx - 0.3, yy, it, ha="right", va="center", fontsize=6.3, linespacing=1.05)
    return save(fig, "gambar18_fishbone.png")


if __name__ == "__main__":
    for f in (gambar7, gambar11, gambar12, gambar18):
        print(f())
