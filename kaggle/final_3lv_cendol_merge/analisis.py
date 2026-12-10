"""Juri tetap + bootstrap grup untuk Cendol C_merge vs B_os5_ls (referensi lama, split v1).

Jalankan dari root repo: py -3.12 kaggle/final_3lv_cendol_merge/analisis.py
"""
import json, sys
import numpy as np, pandas as pd, sacrebleu
sys.path.insert(0, "scripts")
import juri_tetap as J

K = "kaggle"
SIS = {"C_merge rerank2.0 (pemenang valid run ini)": ("final_3lv_cendol_merge", "C_merge_rerank2.0"),
       "C_merge beam4": ("final_3lv_cendol_merge", "C_merge_beam4"),
       "B_os5_ls rerank8.0 (pemenang valid Cendol sebelumnya)": ("final_3lv_cendol_tune", "B_os5_ls_rerank8.0"),
       "B_os5_ls beam4": ("final_3lv_cendol_tune", "B_os5_ls_beam4")}
judges = J.get_judges(J.load3("train"))
chrf = lambda h, r: sacrebleu.corpus_chrf(list(h), [list(r)], word_order=2).score
P, out = {}, {}
for nm, (d, f) in SIS.items():
    p = pd.read_csv(f"{K}/{d}/output/pred_{f}.csv").fillna("")
    c = pd.read_csv(f"{K}/{d}/output/control_{f}.csv").fillna("")
    pr = np.mean([J.probs(j, list(c["output"])) for j in judges], 0).argmax(-1)
    acc, lv = J.accuracy(pr, c["requested"].map(J.LID))
    out[nm] = {"chrF++": round(chrf(p.hyp, p.javanese), 2), "BLEU": round(sacrebleu.corpus_bleu(list(p.hyp), [list(p.javanese)]).score, 2),
               "per_tingkat": {l: round(chrf(p[p.level == l].hyp, p[p.level == l].javanese), 2) for l in J.LEVELS},
               "juri_tetap": acc, "juri_tetap_lv": lv}
    P[nm] = p
a, b = list(SIS)[0], list(SIS)[2]
assert (P[a]["index"].values == P[b]["index"].values).all()
g = P[a].group.values; ug = np.unique(g); idx = {x: np.where(g == x)[0] for x in ug}; R = P[a].javanese.values
rng = np.random.default_rng(0); d = []
for _ in range(1000):
    s = np.concatenate([idx[x] for x in rng.choice(ug, len(ug))])
    d.append(chrf(P[a].hyp.values[s], R[s]) - chrf(P[b].hyp.values[s], R[s]))
out["selisih C_merge - B_os5_ls (test, referensi lama)"] = {"chrF++": round(out[a]["chrF++"] - out[b]["chrF++"], 2),
    "interval_90": [round(float(np.percentile(d, 5)), 2), round(float(np.percentile(d, 95)), 2)]}
json.dump(out, open(f"{K}/final_3lv_cendol_merge/output/analisis_juri_tetap.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
