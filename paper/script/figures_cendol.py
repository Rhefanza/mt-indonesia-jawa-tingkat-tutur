"""Gambar laporan untuk model final Cendol mT5-base. Angka dari kaggle/final_cendol_v2/output/analisis_laporan.json,
analisis_per_tingkat.json, dan data/results.json (M2M100). Jalankan dari folder ini: py -3.12 figures_cendol.py"""
import html, json, os, re
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(H, "..", "..")
OUT = os.path.join(H, "..", "output", "gambar_revisi2")
J = lambda p: json.load(open(p, encoding="utf-8"))
CO = os.path.join(ROOT, "kaggle", "final_cendol_v2", "output")
A, P, R = J(os.path.join(CO, "analisis_laporan.json")), J(os.path.join(CO, "analisis_per_tingkat.json")), J(os.path.join(H, "data", "results.json"))
M4 = J(os.path.join(ROOT, "kaggle", "final_3lv_v2_typo_base", "output_v4", "metrics_m2m_base.json"))
LV, LN = ["ngoko", "krama", "krama_alus"], ["Ngoko", "Krama", "Krama Alus"]
CENDOL, M2M, INK = "#F58518", "#4C78A8", "#222222"
C = {"ngoko": "#4C78A8", "krama": "#F58518", "krama_alus": "#B279A2"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "savefig.dpi": 230})
ko = lambda v, d=1: f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def save(fig, name):
    p = os.path.join(OUT, name); fig.savefig(p, bbox_inches="tight", facecolor="white"); plt.close(fig); return p


def flowchart():
    """Menggambar ulang gambar01_flowchart.xml (draw.io) supaya PNG dan XML selalu sama isinya."""
    cells = {c.get("id"): c for c in ET.parse(os.path.join(OUT, "gambar01_flowchart.xml")).iter("mxCell")}
    fig, ax = plt.subplots(figsize=(7.6, 5.4)); box = {}
    for i, c in cells.items():
        g = c.find("mxGeometry")
        if c.get("vertex") != "1" or g is None: continue
        x, y, w, h = (float(g.get(k, 0)) for k in ("x", "y", "width", "height")); st = c.get("style"); box[i] = (x, y, w, h)
        kw = dict(fc="white", ec="black", lw=1.1)
        if "parallelogram" in st: ax.add_patch(Polygon([(x + 60, y), (x + w, y), (x + w - 60, y + h), (x, y + h)], closed=True, **kw))
        elif "rounded=1" in st: ax.add_patch(FancyBboxPatch((x + h / 2, y), w - h, h, boxstyle=f"round,pad=0,rounding_size={h / 2}", **kw)) if w <= h else ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2 - 1}", **kw))
        else: ax.add_patch(Rectangle((x, y), w, h, **kw))
        ax.text(x + w / 2, y + h / 2, re.sub(r"<br\s*/?>", "\n", html.unescape(c.get("value"))), ha="center", va="center", fontsize=7.2)
    for c in cells.values():
        if c.get("edge") != "1": continue
        (x, y, w, h), (X, Y, W, Hh) = box[c.get("source")], box[c.get("target")]
        if y + h <= Y: a, b = (max(x, X) / 2 + min(x + w, X + W) / 2,) * 2, None; p, q = (a[0], y + h), (a[0], Y)
        elif X >= x + w - 60: p, q = (x + w - (30 if "parallelogram" in cells[c.get("source")].get("style") else 0), y + h / 2), (X, Y + Hh / 2)
        else: p, q = (x, y + h / 2), (X + W, Y + Hh / 2)
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", lw=1.1, color="black", shrinkA=0, shrinkB=0))
    xs = [v[0] for v in box.values()] + [v[0] + v[2] for v in box.values()]; ys = [v[1] for v in box.values()] + [v[1] + v[3] for v in box.values()]
    ax.set_xlim(min(xs) - 10, max(xs) + 10); ax.set_ylim(max(ys) + 10, min(ys) - 10); ax.axis("off")
    return save(fig, "gambar01_flowchart.png")


def kurva():
    c = A["kurva"]; fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.4), constrained_layout=True)
    for ax, key, t, yl in zip(axs, ["train_loss", "valid_chrF++", "score"], ["(a) Train loss", "(b) chrF++ validation", "(c) Selection score"],
                              ["train loss", "chrF++ (greedy decoding)", "selection score"]):
        ax.plot([e["epoch"] for e in c], [e[key] for e in c], "-o", ms=2.8, lw=1.5, color=CENDOL)
        ax.axvline(A["metrics"]["best_epoch"], color=INK, ls="--", lw=0.9)
        ax.set_title(t); ax.set_xlabel("epoch"); ax.set_ylabel(yl); ax.set_xticks(range(1, 16, 2))
    return save(fig, "gambar08_kurva_cendol.png")


def learning_curve():
    """Learning curve Cendol (kaggle/cendol_pelengkap_v1): dua subset per ukuran, titik 100 persen = model final."""
    lc = J(os.path.join(ROOT, "kaggle", "cendol_pelengkap_v1", "output", "analisis.json"))["lc"]
    N = [349, 698, 1050, 1395]; K = [["f025_s0", "f025_s1"], ["f050_s0", "f050_s1"], ["f075_s0", "f075_s1"], ["f100"]]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), constrained_layout=True)
    for ax, m, t, yl in zip(axs, ["chrF++", "level_accuracy"], ["(a) chrF++ validation", "(b) Level accuracy validation"], ["chrF++ (reranking)", "level accuracy (fixed judge)"]):
        for l, n in zip([None] + LV, ["Semua tingkat"] + LN):
            k = m if l is None else f"{m}_{l}"; col = INK if l is None else C[l]
            ax.plot(N, [np.mean([lc[r][k] for r in g]) for g in K], "-o", ms=3.5, lw=1.9 if l is None else 1.2, color=col, label=n)
            for x, g in zip(N, K): ax.scatter([x] * len(g), [lc[r][k] for r in g], s=8, color=col, alpha=0.45)
        ax.set_xticks(N, ["25%", "50%", "75%", "100%"]); ax.set_xlabel("data train yang dipakai"); ax.set_ylabel(yl); ax.set_title(t)
    axs[1].set_ylim(0.6, 1.02); axs[1].yaxis.set_major_formatter(lambda v, _: ko(v)); h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False, fontsize=7.5)
    return save(fig, "gambar09_learning_curve_cendol.png")


def typo():
    t = R["analisis"]["typo"]; n = J(os.path.join(CO, "typo_v4.json")); fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), constrained_layout=True, gridspec_kw={"width_ratios": [1.7, 1]})
    x = np.arange(4); w = 0.36
    for k, (v, col, lab) in enumerate([(n["lama"], "#A9C1DB", "M2M100, data sebelum perbaikan"), (n["baru"], M2M, "M2M100, data sesudah perbaikan")]):
        b = axs[0].bar(x + (k - 0.5) * w, v, w, color=col, label=lab)
        for q, z in zip(b, v): axs[0].text(q.get_x() + w / 2, z + 0.5, ko(z), ha="center", fontsize=6.8)
    axs[0].set_xticks(x, ["Semua"] + LN); axs[0].set_ylim(40, 70); axs[0].set_ylabel("chrF++ test"); axs[0].legend(frameon=False, fontsize=6.8, loc="upper left"); axs[0].set_title("(a) chrF++ per tingkat")
    v = n["n_output"]; axs[1].bar(["sebelum", "sesudah"], v, color=["#A9C1DB", M2M], width=0.6)
    for i, z in enumerate(v): axs[1].text(i, z + 0.12, str(z), ha="center", fontsize=8)
    axs[1].set_ylim(0, max(v) + 1.2); axs[1].set_ylabel("jumlah output"); axs[1].set_title("(b) Output berisi typo lama")
    return save(fig, "gambar10_typo.png")


def _cm(ax, m, rows, cols, fs=7.5, pct=True, vmax=1):
    m = np.array(m, float); pr = m / m.sum(1, keepdims=True) if pct else m
    ax.imshow(pr, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{int(m[i, j])}\n{pr[i, j] * 100:.0f}%" if pct else f"{int(m[i, j])}", ha="center", va="center", fontsize=fs, color="white" if pr[i, j] > 0.6 * vmax else INK)
    ax.set_xticks(range(len(cols)), cols, fontsize=7); ax.set_yticks(range(len(rows)), rows, fontsize=7)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)


def konfusi():
    L = ["Ngoko", "Krama", "Krama\nAlus"]; fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.7), constrained_layout=True)
    for ax, m, t in zip(axs, [R["analisis"]["cm"]["referensi"], P["cm cendol_beam4"], P["cm cendol"]],
                        ["(a) Reference test", "(b) Cendol, beam search 4", "(c) Cendol, reranking (final)"]):
        _cm(ax, m, L, L); ax.set_title(t, fontsize=8.5); ax.set_xlabel("tingkat menurut fixed judge", fontsize=7.5)
    axs[0].set_ylabel("label reference", fontsize=7.5); axs[1].set_ylabel("tingkat yang diminta", fontsize=7.5)
    return save(fig, "gambar13_confusion_matrix.png")


def human():
    """Hasil human evaluation M2M100 (Tabel 13 laporan). Jumlah = persen x 75; output di luar tingkat yang diminta dari teks laporan."""
    fig = plt.figure(figsize=(7.6, 4.7), constrained_layout=True); gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
    a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[0, 1]); c = fig.add_subplot(gs[1, :])
    _cm(a, [[69, 0, 0, 6], [0, 74, 0, 1], [0, 6, 66, 3]], LN, LN + ["Campur"]); a.set_title("(a) Tingkat menurut annotator"); a.set_ylabel("tingkat yang diminta", fontsize=7.5)
    _cm(b, [[52, 66, 91], [3, 3, 10]], ["Tingkat\nsesuai", "Tingkat\ntidak sesuai"], ["Benar", "Sebagian benar", "Melenceng"], pct=False, vmax=95, fs=9); b.set_title("(b) Tingkat dan makna (jumlah output)")
    d = {"Krama Alus": [13.3, 26.7, 60.0], "Krama": [21.3, 40.0, 38.7], "Ngoko": [38.7, 25.3, 36.0], "Semua": [24.4, 30.7, 44.9]}
    for i, (k, v) in enumerate(d.items()):
        o = 0
        for z, col, t in zip(v, ["#08519C", "#6BAED6", "#D6E4F0"], ["white", "white", INK]):
            c.barh(i, z, left=o, color=col, height=0.62); c.text(o + z / 2, i, ko(z) + "%", ha="center", va="center", fontsize=7.5, color=t); o += z
    c.set_yticks(range(4), list(d)); c.set_xlim(0, 100); c.set_xticks([]); c.spines[["bottom", "left"]].set_visible(False); c.tick_params(length=0); c.set_title("(c) Nilai makna per tingkat")
    c.legend([Rectangle((0, 0), 1, 1, color=q) for q in ["#08519C", "#6BAED6", "#D6E4F0"]], ["Benar", "Sebagian benar", "Melenceng"], ncol=3, frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    return save(fig, "gambar14_human_evaluation.png")


def oov():
    o = A["oov_cendol"]; fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.3, 1]})
    for l, n in zip(LV, LN):
        p = [q for q in o["titik"] if q["level"] == l]; axs[0].scatter([q["oov"] * 100 for q in p], [q["chrf"] for q in p], s=10, alpha=0.75, color=C[l], label=n)
    axs[0].set_xlabel("token reference yang OOV (%)"); axs[0].set_ylabel("chrF++ kalimat"); axs[0].legend(frameon=False, fontsize=7, loc="upper right"); axs[0].set_title("(a) 176 kalimat test")
    b = o["bins"]; axs[1].bar(range(4), [q["mean"] for q in b], color=M2M)
    for i, q in enumerate(b): axs[1].text(i, q["mean"] + 1, ko(q["mean"]), ha="center", fontsize=7.5); axs[1].text(i, 4, f"n={q['n']}", ha="center", fontsize=7, color="white")
    axs[1].set_xticks(range(4), ["0%", "1–20%", "21–40%", "> 40%"]); axs[1].set_ylim(0, 88); axs[1].set_xlabel("token reference yang OOV"); axs[1].set_ylabel("rata-rata chrF++"); axs[1].set_title("(b) Rata-rata per kelompok")
    return save(fig, "gambar16_oov.png")


if __name__ == "__main__":
    import sys
    for n in sys.argv[1:] or ["flowchart", "kurva", "learning_curve", "typo", "konfusi", "human", "oov"]: print(globals()[n]())
