"""Cek otomatis sebelum DOCX dibangun. Gagal = AssertionError."""
import os, re


def _texts(content):
    out = [content.TITLE, content.KEYWORDS] + list(content.ABSTRACT.values())
    for blk in content.BODY:
        for a in blk[1:]:
            if isinstance(a, str): out.append(a)
            elif isinstance(a, (list, tuple)):
                for x in a:
                    if isinstance(x, str): out.append(x)
                    elif isinstance(x, (list, tuple)): out += [str(y) for y in x]
    return out


def check_text(content):
    allt = "\n".join(_texts(content))
    assert "—" not in allt, "em dash ditemukan"
    assert not re.search(r"<[A-Za-z][^>]*>", allt.replace("<ngoko>", "").replace("<krama>", "").replace("<krama_alus>", "")), "placeholder <...> tersisa"
    kw = [k.strip() for k in content.KEYWORDS.split(";")]
    assert 1 <= len(kw) <= 5, "keywords harus 1-5"
    # istilah teknis tidak boleh diterjemahkan
    BAD = ["penyetelan halus", "pemeringkatan ulang", "titik periksa", "pencarian berkas", "kurva pembelajaran",
           "sumber terbuka", "penghalusan label", "penyematan", "pembelajaran mendalam", "pembelajaran mesin", "set data",
           "prapemrosesan", "pencilan", "kecocokan berlebih",
           # istilah evaluasi/data (revisi 2026-12-04, permintaan user): pakai bentuk Inggrisnya
           "set uji", "data uji", "kalimat uji", "referensi uji", "skor uji", "chrf++ uji", "set validasi",
           "chrf++ validasi", "gerbang validasi", "data latih", "kalimat latih", "kosakata latih", "terjemahan balik",
           "rerata makro", "pasca-proses", "langkah update", "interval kepercayaan", "ketepatan tingkat",
           "ketepatan krama", "token baru (", "pralatih", "setelan pelatihan"]
    # imbuhan Indonesia tidak ditempel ke kata Inggris (di-fine-tuning, di-oversampling)
    for m in re.finditer(r"(di|me|ter)-(fine|over|train|resize|rerank|tuning)", allt):
        raise AssertionError(f"imbuhan Indonesia pada kata Inggris: {m.group(0)!r}")
    # tanpa singkatan di deliverable (memori pengguna): KA, OS, CI90 di teks harus ditulis lengkap
    for sing in [" KA ", " KA)", "(KA", " OS ", "+ OS", "CI90"]:
        assert sing not in allt, f"singkatan di naskah: {sing!r}"
    for b in BAD:
        assert b not in allt.lower(), f"istilah teknis diterjemahkan: {b}"
    # label grafik ada di figures.py (tidak terbaca lewat teks PDF)
    fsrc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures.py"), encoding="utf-8").read().lower()
    for b in BAD:
        assert b not in fsrc, f"istilah teknis diterjemahkan di figures.py: {b}"
    return allt


def check_refs(content, references):
    allt = "\n".join(_texts(content))
    cited = set(re.findall(r"@\{([\w\-]+)\}", allt)) | {k.strip().lstrip("@") for g in re.findall(r"\[(@[^\]]+)\]", allt) for k in g.split(";")}
    unknown = cited - set(references.REFS)
    assert not unknown, f"sitasi tanpa entri: {unknown}"
    unused = set(references.REFS) - cited
    assert not unused, f"referensi tidak disitasi: {unused}"
    n = len(references.REFS); old = sum(int(r["year"]) < 2021 for r in references.REFS.values())
    assert n >= 30, f"referensi {n} < 30"
    assert old <= 5, f"referensi sebelum 2021: {old} > 5"


def check_figures(figures):
    names = os.listdir(figures.FIG)
    assert any("flowchart" in n for n in names), "flowchart tidak ada"
    assert any("fishbone" in n or "pohon" in n for n in names), "fishbone/pohon masalah tidak ada"
    for name, fig in figures.SAVED.items():
        fig.canvas.draw(); rend = fig.canvas.get_renderer()
        boxes = []
        for ax in fig.axes:
            for t in ax.texts + [ax.title, ax.xaxis.label, ax.yaxis.label]:
                if t.get_visible() and t.get_text().strip():
                    boxes.append((t.get_text()[:25], t.get_window_extent(rend)))
            leg = ax.get_legend()
            if leg: boxes.append(("legend", leg.get_window_extent(rend)))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i][1], boxes[j][1]
                ov = max(0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
                if ov > 0.15 * min(a.width * a.height, b.width * b.height):
                    raise AssertionError(f"{name}: teks tumpang-tindih '{boxes[i][0]}' x '{boxes[j][0]}'")


def check_body_refs(content):
    allt = "\n".join(_texts(content))
    keys = [("fig:" if b[0] == "figure" else "tab:") + b[1] for b in content.BODY if b[0] in ("figure", "table")]
    for k in keys:
        assert "[[" + k + "]]" in allt, f"{k} tidak dirujuk di teks"
    used = set(re.findall(r"\[\[((?:fig|tab):\w+)\]\]", allt))
    assert used <= set(keys), f"rujukan ke gambar/tabel yang tidak ada: {used - set(keys)}"
    assert not re.search(r"(Gambar|Tabel) \d", allt), "nomor gambar/tabel ditulis manual; pakai [[fig:..]]/[[tab:..]]"


def check_inventaris(content):
    """Diskusi 2026-12-04 kriteria 3: setiap folder kaggle/* punya tepat satu baris, tempat muat valid, alasan bila perlu."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    folders = {d for d in os.listdir(os.path.join(root, "kaggle")) if os.path.isdir(os.path.join(root, "kaggle", d))}
    rows = content.INV; names = [r["folder"] for r in rows]
    assert len(names) == len(set(names)), "baris inventaris duplikat"
    assert set(names) == folders, f"inventaris tidak cocok: kurang {folders - set(names)}, lebih {set(names) - folders}"
    keys = {("fig:" if b[0] == "figure" else "tab:") + b[1] for b in content.BODY if b[0] in ("figure", "table")}
    for r in rows:
        w = r["dimuat_di"]
        assert w in keys or w in ("para:reverse", "dikecualikan"), f"{r['folder']}: tempat muat {w} tidak ada di BODY"
        if w in ("tab:inv", "dikecualikan"):
            assert r["alasan"].strip(), f"{r['folder']}: alasan wajib diisi"


def check_angka(content):
    """Diagonal confusion matrix kontrol = ketepatan tingkat di tabel; regresi OOV harus tetap negatif (syarat gambar G5)."""
    cm = content.CM["rerank"]; la = content.T["demo"]["level_acc"]
    for i, lv in enumerate(["ngoko", "krama", "krama_alus"]):
        assert abs(cm[i][i] / sum(cm[i]) - la[lv]) < 1e-9, f"diagonal {lv} tidak sama dengan tabel"
    assert abs(sum(cm[i][i] for i in range(3)) / 225 - la["all"]) < 1e-9
    assert content.REG["ci90"][1] < 0, "CI90 koefisien OOV menyentuh nol: ganti gambar G5 dengan tabel deskriptif"


def run(content, references, figures):
    check_text(content); check_refs(content, references); check_figures(figures); check_body_refs(content)
    check_inventaris(content); check_angka(content)
    print("checks OK")
