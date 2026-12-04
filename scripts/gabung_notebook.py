"""Gabungkan semua notebook eksperimen kaggle/*/ menjadi satu notebook.

Hasil: notebook/semua_eksperimen.ipynb (dibuat ulang setiap kali skrip dijalankan).
Urutan bagian mengikuti paper/script/data/inventaris.csv (kronologis), ditambah
scripts/build_lexicon_augment.ipynb sebelum final_3lv_merge karena merge memakai datanya.

Setiap sel kode diberi baris pertama `%%bagian <folder>`. Cell magic itu (didefinisikan
di sel pengatur) hanya menjalankan sel bila <folder> ada di JALANKAN, jadi "Run all"
tidak melatih semua model sekaligus.

Jalankan: py -3.12 scripts/gabung_notebook.py
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INV = ROOT / "paper" / "script" / "data" / "inventaris.csv"
OUT = ROOT / "notebook" / "semua_eksperimen.ipynb"
DIKECUALIKAN = {"demo", "demo_gradio_live", "notebook_laporan"}
LEKSIKON = ROOT / "scripts" / "build_lexicon_augment.ipynb"

LOKASI = {
    "tab:cmp": "Tabel perbandingan metode (Comparison Method)",
    "tab:inv": "Lampiran A, tabel inventaris eksperimen",
    "tab:hist": "Tabel hasil historis",
    "tab:neg": "Tabel hasil negatif",
    "tab:valid": "Tabel eksperimen pada data valid",
    "fig:lc": "Gambar learning curve",
    "fig:forest": "Gambar forest plot data eksternal",
    "para:reverse": "Paragraf model terjemahan balik",
}

_id = 0


def sel(tipe, teks, outputs=None):
    global _id
    _id += 1
    c = {"cell_type": tipe, "id": f"g{_id:04d}", "metadata": {}, "source": teks.splitlines(keepends=True)}
    if tipe == "code":
        c["execution_count"] = None
        c["outputs"] = outputs or []
    return c


def turunkan_judul(teks):
    """Judul markdown asli turun dua level supaya berada di bawah judul bagian."""
    return re.sub(r"(?m)^(#{1,4}) ", lambda m: "#" * min(len(m.group(1)) + 2, 6) + " ", teks)


def baca_bagian():
    bagian = []
    with open(INV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["folder"] in DIKECUALIKAN:
                continue
            if r["folder"] == "final_3lv_merge":
                bagian.append({
                    "folder": "build_lexicon_augment",
                    "nb": LEKSIKON,
                    "metode": "Persiapan data: leksikon antar tingkat, Krama Alus sintetis, dan data gabungan untuk final_3lv_merge",
                    "split": "-", "dimuat_di": "", "alasan": "dijalankan lokal, bukan kernel Kaggle",
                })
            nbs = sorted((ROOT / "kaggle" / r["folder"]).glob("*.ipynb"))
            assert len(nbs) == 1, (r["folder"], nbs)
            bagian.append({**r, "nb": nbs[0]})
    return bagian


def kepala(no, b):
    meta_path = b["nb"].parent / "kernel-metadata.json"
    baris = [f"## {no}. {b['folder']}", "", f"**Metode:** {b['metode']}", ""]
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        baris.append(f"- Kernel Kaggle: `{meta['id']}` (GPU: {'ya' if meta.get('enable_gpu') else 'tidak'})")
        src = meta.get("dataset_sources", []) + meta.get("kernel_sources", []) + meta.get("model_sources", [])
        if src:
            baris.append("- Input yang harus di-mount: " + ", ".join(f"`{s}`" for s in src))
    rel = b["nb"].relative_to(ROOT).as_posix()
    baris.append(f"- Notebook asli: `{rel}`; output tersimpan: `{b['nb'].parent.relative_to(ROOT).as_posix()}/output/`")
    if b["split"] and b["split"] != "-":
        baris.append(f"- Data yang dinilai: {b['split']}")
    lok = b["dimuat_di"]
    if lok in LOKASI:
        baris.append(f"- Di paper: {LOKASI[lok]}")
    if b["alasan"]:
        baris.append(f"- Catatan: {b['alasan']}")
    baris += ["", f"Untuk menjalankan bagian ini, isi `JALANKAN = {{\"{b['folder']}\"}}` di sel pengatur."]
    return "\n".join(baris)


PENGANTAR = """# Semua eksperimen: MT Indonesia ke Jawa dengan kontrol tingkat tutur

Notebook ini menggabungkan semua notebook eksperimen dari `kaggle/*/` menjadi satu file, berurutan kronologis
(baseline zero-shot, fine-tuning empat tingkat, tiga tingkat, resep final v2, eksperimen lanjutan, data eksternal,
LLM, dan model terjemahan balik). Isi kode tiap bagian sama dengan notebook aslinya; hanya baris `%%bagian` yang ditambahkan.

**Model final paper:** bagian `final_3lv_v2_typo_base` (M2M100-418M, resep v2, rerank bobot 1,0, data sesudah perbaikan typo).

**Cara menjalankan.** Setiap eksperimen aslinya adalah kernel Kaggle tersendiri (GPU T4, batas waktu per sesi), jadi notebook
ini tidak dirancang untuk melatih semuanya dalam satu sesi. Isi `JALANKAN` di sel pengatur dengan nama bagian yang ingin
dijalankan (satu bagian per sesi disarankan, karena variabel dan file `/kaggle/working` antarbagian bisa bertabrakan), mount
dataset yang disebut di kepala bagian itu, lalu "Run all". Sel bagian lain dilewati.

Tidak dimuat: `demo`, `demo_gradio_live` (antarmuka demo) dan `notebook_laporan` (penyajian ulang hasil), karena bukan eksperimen.
Notebook ini dibuat oleh `scripts/gabung_notebook.py`; ubah notebook asli lalu jalankan ulang skrip itu, jangan edit file ini langsung.
"""

PENGATUR = '''# Sel pengatur: isi dengan nama bagian yang ingin dijalankan, mis. {"final_3lv_v2_typo_base"}.
JALANKAN = set()

from IPython import get_ipython
from IPython.core.magic import register_cell_magic

@register_cell_magic
def bagian(line, cell):
    nama = line.strip()
    if nama not in JALANKAN:
        return
    hasil = get_ipython().run_cell(cell)
    hasil.raise_error()

if len(JALANKAN) > 1:
    print("Peringatan: lebih dari satu bagian aktif; variabel dan file output antarbagian bisa bertabrakan.")
print("Bagian aktif:", sorted(JALANKAN) or "tidak ada (semua sel eksperimen dilewati)")
'''


def main():
    bagian = baca_bagian()
    cells = [sel("markdown", PENGANTAR)]
    daftar = ["## Daftar isi", ""] + [
        f"{i}. `{b['folder']}`: {b['metode']}" for i, b in enumerate(bagian, 1)
    ]
    cells.append(sel("markdown", "\n".join(daftar)))
    cells.append(sel("code", PENGATUR))
    for i, b in enumerate(bagian, 1):
        cells.append(sel("markdown", kepala(i, b)))
        nb = json.loads(b["nb"].read_text(encoding="utf-8"))
        for c in nb["cells"]:
            teks = "".join(c["source"])
            if not teks.strip():
                continue
            if c["cell_type"] == "markdown":
                cells.append(sel("markdown", turunkan_judul(teks)))
            elif c["cell_type"] == "code":
                cells.append(sel("code", f"%%bagian {b['folder']}\n" + teks, c.get("outputs")))
    out = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    n_kode = sum(c["cell_type"] == "code" for c in cells)
    print(f"{OUT.relative_to(ROOT)}: {len(bagian)} bagian, {len(cells)} sel ({n_kode} kode)")


if __name__ == "__main__":
    main()
