"""Uji bertahap komponen pada Cendol (test, fixed judge) + bootstrap grup selisih antar tahap (1.000x, seed 0).
Tahap 5 dan 6 = model final (final_cendol_v2). Jalankan dari root repo: py -3.12 kaggle/ablation_cendol_v2/analisis.py"""
import json, sys
import numpy as np, pandas as pd, sacrebleu
sys.path.insert(0, "scripts")
import juri_tetap as J
LV = J.LEVELS; A, F = "kaggle/ablation_cendol_v2/output", "kaggle/final_cendol_v2/output"
judges = J.get_judges(J.load3("train"))
chrf = lambda h, r: sacrebleu.corpus_chrf(list(h), [list(r)], word_order=2).score
bleu = lambda h, r: sacrebleu.corpus_bleu(list(h), [list(r)]).score
TAHAP = {"1 zero-shot": (A, "T1_zeroshot_beam4"), "2 fine-tuning tanpa tag": (A, "T2_tanpa_tag_beam4"), "3 + level tag": (A, "T3_level_tag_beam4"),
         "4 + tag initialization + oversampling": (A, "T4_init_os5_beam4"), "5 + multi-task": (F, "B_os5_ls_beam4"), "6 + reranking (final)": (F, "B_os5_ls_rerank0.5")}
T = pd.read_csv("data/unggah_ungguh/split/test.csv"); T = T[T.level.isin(LV)].reset_index(drop=True)
R, G = T.javanese.values, T.group.values
def boot(f, g):
    ug = np.unique(g); idx = {x: np.where(g == x)[0] for x in ug}; rng = np.random.default_rng(0)
    d = [f(np.concatenate([idx[x] for x in rng.choice(ug, len(ug))])) for _ in range(1000)]
    return [round(float(np.percentile(d, 5)), 3), round(float(np.percentile(d, 95)), 3)]
out, H, B, kunci = {}, {}, {}, None
for nm, (d, n) in TAHAP.items():
    p = pd.read_csv(f"{d}/pred_{n}.csv"); p = p[p.level.isin(LV)].reset_index(drop=True)
    assert (p["index"].values == T["index"].values).all() and (p.javanese.values == R).all()
    c = pd.read_csv(f"{d}/control_{n}.csv").fillna("")
    k = list(zip(c.indonesian, c.requested)); kunci = kunci or k; assert k == kunci and len(c) == 225
    H[nm] = p.hyp.fillna("").astype(str).values
    pr = np.mean([J.probs(j, c.output.astype(str).tolist()) for j in judges], 0).argmax(-1)
    B[nm] = (pr == c.requested.map(J.LID).values).astype(float); q = c.requested.values
    o = c.output.astype(object).to_numpy().reshape(-1, 3)
    out[nm] = {"chrF++": round(chrf(H[nm], R), 2), "BLEU": round(bleu(H[nm], R), 2), "level_accuracy": round(B[nm].mean(), 3),
               **{f"level_accuracy_{l}": round(B[nm][q == l].mean(), 3) for l in LV},
               **{f"chrF++_{l}": round(chrf(H[nm][T.level == l], R[T.level == l]), 2) for l in LV},
               "output_sama_di_tiga_tingkat": round(float(np.mean([len(set(x)) == 1 for x in o])), 3)}
kal = np.array([i for i, _ in kunci]); L = np.array([l for _, l in kunci]); nama = list(TAHAP); sel = {}
for a, b in zip(nama, nama[1:]):
    ka = L == "krama_alus"
    sel[f"{b} vs {a}"] = {
        "chrF++": [round(chrf(H[b], R) - chrf(H[a], R), 2), boot(lambda s: chrf(H[b][s], R[s]) - chrf(H[a][s], R[s]), G)],
        "level_accuracy": [round((B[b] - B[a]).mean(), 3), boot(lambda s: (B[b] - B[a])[s].mean(), kal)],
        "level_accuracy_krama_alus": [round((B[b] - B[a])[ka].mean(), 3), boot(lambda s: (B[b] - B[a])[ka][s].mean(), kal[ka])]}
res = {"tahap": out, "selisih_ci90": sel}
json.dump(res, open(f"{A}/analisis_ablation.json", "w"), indent=1, ensure_ascii=False)
print(pd.DataFrame(out).T.to_string()); print(json.dumps(sel, indent=1, ensure_ascii=False))
