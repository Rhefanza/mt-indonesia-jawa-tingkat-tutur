"""Selisih chrF++ test per tingkat + precision/recall/F1 level control Cendol final dengan fixed judge.
Bootstrap per group 1.000x (seed 0), protokol sama dengan analisis.py. Jalankan dari root: py -3.12 kaggle/final_cendol_v2/analisis_per_tingkat.py"""
import json, sys
import numpy as np, pandas as pd, sacrebleu
sys.path.insert(0, "scripts")
import juri_tetap as J
K = "kaggle"; LV = J.LEVELS
T = pd.read_csv("data/unggah_ungguh/split/test.csv"); T = T[T.level.isin(LV)].reset_index(drop=True)
F = {"cendol": "final_cendol_v2/output/%s_B_os5_ls_rerank0.5.csv", "cendol_beam4": "final_cendol_v2/output/%s_B_os5_ls_beam4.csv",
     "m2m": "final_3lv_v2_typo_base/output_v4/%s_m2m_base_rerank1.0.csv", "m2m_beam4": "final_3lv_v2_typo_base/output_v4/%s_m2m_base_beam4.csv"}
H = {}
for k, p in F.items():
    d = pd.read_csv(f"{K}/{p % 'pred'}"); d = d[d.level.isin(LV)].reset_index(drop=True)
    assert (d["index"].values == T["index"].values).all(); H[k] = d.hyp.fillna("").astype(str).values
R, g = T.javanese.values, T.group.values
c = lambda h, r: sacrebleu.corpus_chrf(list(h), [list(r)], word_order=2).score
def boot(a, b, m):
    a, b, r, gg = a[m], b[m], R[m], g[m]; ug = np.unique(gg); ix = {x: np.where(gg == x)[0] for x in ug}; rng = np.random.default_rng(0); d = []
    for _ in range(1000):
        s = np.concatenate([ix[x] for x in rng.choice(ug, len(ug))]); d.append(c(a[s], r[s]) - c(b[s], r[s]))
    return {"n": int(m.sum()), "selisih": round(c(a, r) - c(b, r), 2), "ci90": [round(float(np.percentile(d, q)), 2) for q in (5, 95)]}
out = {"cendol - m2m": {}, "cendol rerank - beam4": {}}
for l in ["semua"] + LV:
    m = np.ones(len(T), bool) if l == "semua" else (T.level == l).values
    out["cendol - m2m"][l] = boot(H["cendol"], H["m2m"], m); out["cendol rerank - beam4"][l] = boot(H["cendol"], H["cendol_beam4"], m)
judges = J.get_judges(None)
for k, p in F.items():
    d = pd.read_csv(f"{K}/{p % 'control'}").fillna(""); y = d.requested.map(J.LID).values
    P = np.mean([J.probs(j, d.output.tolist()) for j in judges], 0).argmax(-1); prf = {}
    for i, l in enumerate(LV):
        tp = ((P == i) & (y == i)).sum(); pr, rc = tp / (P == i).sum(), tp / (y == i).sum()
        prf[l] = [float(v) for v in (pr, rc, 2 * pr * rc / (pr + rc))]
    prf["macro"] = [float(np.mean([prf[l][j] for l in LV])) for j in range(3)]
    prf = {l: [round(v, 3) for v in x] for l, x in prf.items()}  # bulatkan hanya di akhir
    out["prf " + k] = prf; out["cm " + k] = pd.crosstab(y, P).values.tolist()
json.dump(out, open(f"{K}/final_cendol_v2/output/analisis_per_tingkat.json", "w"), indent=1)
for k, v in out.items(): print(k, v)
