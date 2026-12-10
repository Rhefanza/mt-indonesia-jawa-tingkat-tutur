"""Gambar perbandingan model dasar yang dicoba: chrF++ test (176 kalimat) zero-shot dan sesudah metode tag dan rerank.

Sumber angka: Tabel 5 laporan (baris 2, 3, 13, 22, 27).
Catatan untuk caption (sengaja tidak ditulis di gambar): NLLB-200-600M dilatih pada data sebelum perbaikan typo, dan
zero-shot Cendol tidak diukur pada test.
Jalankan: py -3.12 paper/script/figure_perbandingan_model.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "gambar_revisi2")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})

# (nama, chrF++ zero-shot atau None, chrF++ metode tag dan rerank)
KUAL = [
    ("Cendol mT5-base\n(model final)", None, 62.59),
    ("NLLB-200-600M", 27.67, 60.25),
    ("M2M100-418M", 19.26, 58.62),
]
ZERO, FT, FINAL = "#C9D3DF", "#4C78A8", "#F58518"


def koma(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def main():
    fig, ax = plt.subplots(figsize=(6.4, 3.4), constrained_layout=True)
    for i, (_, z, ft) in enumerate(KUAL):
        atas = i if z is None else i + 0.2  # tanpa batang zero-shot, batang dipusatkan pada label
        ax.barh(atas, ft, height=0.38, color=FINAL if i == 0 else FT)
        ax.text(ft + 0.8, atas, koma(ft), va="center", fontsize=8)
        if z is not None:
            ax.barh(i - 0.2, z, height=0.38, color=ZERO)
            ax.text(z + 0.8, i - 0.2, koma(z), va="center", fontsize=8)
    ax.set_yticks(range(len(KUAL)), [k[0] for k in KUAL])
    ax.set_xlim(0, 70)
    ax.set_ylim(-0.5, 2.5)
    ax.set_xlabel("chrF++ test (176 kalimat)")
    fig.legend(handles=[Patch(color=ZERO, label="Zero-shot"),
                        Patch(color=FT, label="Metode tag dan rerank"),
                        Patch(color=FINAL, label="Metode tag dan rerank (model final)")],
               loc="outside lower center", fontsize=8, frameon=False, ncol=3)
    p = os.path.normpath(os.path.join(OUT, "gambar_perbandingan_model.png"))
    fig.savefig(p, bbox_inches="tight", facecolor="white", dpi=220)
    print(p)


if __name__ == "__main__":
    main()
