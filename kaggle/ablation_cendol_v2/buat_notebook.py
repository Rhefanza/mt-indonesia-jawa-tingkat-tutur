"""Membuat ablation_cendol_v2.ipynb dari kode final_cendol_v2 (yang diubah hanya komponen metode). Jalankan dari root repo."""
import json
S = json.load(open("kaggle/final_cendol_v2/final_cendol_v2.ipynb", encoding="utf-8"))
code = "".join(S["cells"][1]["source"])

def ganti(a, b, n=1):
    global code
    assert code.count(a) == n, (code.count(a), a[:80]); code = code.replace(a, b)

def potong(awal, akhir, isi):
    global code
    assert code.count(awal) == 1 and code.count(akhir) == 1, (awal, akhir)
    i, j = code.index(awal), code.index(akhir); assert i < j
    code = code[:i] + isi + code[j:]

# 1) varian: komponen ditambah satu per satu; lr, label smoothing, epoch, seed, batch sama dengan model final
potong('VARIANTS = {"ref"', 'MEM = {"micro"', '''VARIANTS = {"T1_zeroshot": dict(_c, ls=0.1, os=1, prompt=P_OLD, tag=False, init=False, mt=False, zero=True),
            "T2_tanpa_tag": dict(_c, ls=0.1, os=1, prompt=P_OLD, tag=False, init=False, mt=False),
            "T3_level_tag": dict(_c, ls=0.1, os=1, prompt=P_LV, tag=True, init=False, mt=False),
            "T4_init_os5": dict(_c, ls=0.1, os=5, prompt=P_LV, tag=True, init=True, mt=False)}
# T5 (+ multi-task) dan T6 (+ reranking) = model final, sudah ada di kaggle/final_cendol_v2/output.
USE_TAG = True
''')
ganti('tag_src = lambda ind, level: f"{TAG[level]} {SRC_PREFIX.format(lv=LEVEL_NAME[level])}{ind}"',
      'tag_src = lambda ind, level: (f"{TAG[level]} " if USE_TAG else "") + SRC_PREFIX.format(lv=LEVEL_NAME[level]) + ind')
# 2) data tambahan tidak dipakai; reranker tidak dibutuhkan
potong('# ------------------------------------------------------------------ data tambahan', '# ------------------------------------------------------------------ MT\n', '')
potong('try:\n    rr_lp, rr_tok', 'MARK = {"ngoko"', '')
# 3) tag initialization dan multi-task menjadi pilihan
ganti('def load(mk):', 'def load(mk, init=True):')
ganti('    with torch.no_grad():\n        for l, words in INIT_WORDS.items():', '    with torch.no_grad():\n        for l, words in (INIT_WORDS.items() if init else ()):')
ganti('global USE_AMP, SRC_PREFIX\n', 'global USE_AMP, SRC_PREFIX, USE_TAG\n')
ganti('flags.get("amp", True), flags.get("prompt", "")\n', 'flags.get("amp", True), flags.get("prompt", ""); USE_TAG = flags["tag"]\n')
ganti('load(flags["model"])', 'load(flags["model"], flags["init"])')
ganti('jv_pairs = honor_pairs(flags["na"])', 'jv_pairs = honor_pairs(flags["na"]) if flags["mt"] else []')
potong('    if flags.get("aug"):', '    log(name, "pairs ID->JV"', '')
# 4) zero-shot: lewati training
ganti('    for ep in range(EPOCHS):\n', '    for ep in range(0 if flags.get("zero") else EPOCHS):\n')
ganti('    model.load_state_dict(best_state); model', '    if best_state is not None: model.load_state_dict(best_state)\n    model')
ganti('max(hist, key=lambda h: h["score"])["epoch"]', 'max(hist, key=lambda h: h["score"])["epoch"] if hist else 0')
# 5) decoding: beam 4 saja, sama untuk semua tahap (pembanding: beam 4 model final)
potong('    va_nb = nbest(', '    for k, v in dec.items():', '')
potong('    if best_dec != "beam4":\n        vh[', '    vh.to_csv(', '')
potong('    if best_dec != "beam4":\n        lam =', '    for k, r in results.items():', '')
potong('    mdir = f"{OUT}/model"', '    del model; torch.cuda.empty_cache()\n    return res', '')
ganti('"extra_data": AUG_INFO | {"nusax_rows": len(NUSAX)}, ', '')
ganti('"reranker": rr_info, ', '')
ganti('summary["runs"][name] = {"error": repr(e)}', 'summary["runs"][name] = {"error": repr(e)}; import gc; gc.collect(); torch.cuda.empty_cache()')
ganti('summary_cendol_v2.json', 'summary_ablation.json')
code = code.replace("# final_cendol_v2: resep", "# asal kode: final_cendol_v2, resep")
md = ("# Uji bertahap komponen pada Cendol mT5-base\n\nTahap 1 zero-shot, 2 fine-tuning tanpa tag, 3 + level tag dan nama tingkat di prompt, "
      "4 + tag initialization dan oversampling Krama Alus 5. Tahap 5 (+ multi-task) dan 6 (+ reranking) adalah model final yang sudah ada. "
      "Data, seed, epoch, learning rate, label smoothing, dan batch sama dengan model final. Decoding beam 4. Semua tahap ditetapkan sebelum run; tidak ada pemilihan di test.")
lin = lambda s: s.splitlines(keepends=True)
S["cells"] = [{"cell_type": "markdown", "metadata": {}, "source": lin(md)},
              {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lin(code)}]
json.dump(S, open("kaggle/ablation_cendol_v2/ablation_cendol_v2.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
m = json.load(open("kaggle/final_cendol_v2/kernel-metadata.json"))
m.update(id="mdevian/unggah-ungguh-ablation-cendol-v2", title="Unggah-Ungguh Ablation Cendol V2", code_file="ablation_cendol_v2.ipynb")
json.dump(m, open("kaggle/ablation_cendol_v2/kernel-metadata.json", "w"), indent=2)
compile(code, "nb", "exec"); print("ok", len(code.splitlines()))
