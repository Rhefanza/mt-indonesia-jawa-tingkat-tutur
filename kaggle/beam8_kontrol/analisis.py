"""Nilai output kernel beam8_kontrol dengan juri tetap (ensemble 3 seed) dan bootstrap per grup.

Jalankan dari root repo: py -3.12 kaggle/beam8_kontrol/analisis.py
"""
import json, sys
import numpy as np, pandas as pd, sacrebleu
sys.path.insert(0, "scripts")
import juri_tetap as J

D = "kaggle/beam8_kontrol/output"
SIS = ["beam4", "beam8", "rerank1.0"]
judges = J.get_judges(J.load3("train"))
def ens(s): return np.mean([J.probs(j, list(s)) for j in judges], 0).argmax(-1)
chrf = lambda h, r: sacrebleu.corpus_chrf(list(h), [list(r)], word_order=2).score

out = {"valid": {}, "test": {}, "bootstrap_test": {}}
va = pd.read_csv(f"{D}/pred_valid.csv").fillna("")
for k in SIS:
    acc, lv = J.accuracy(ens(va[k]), va["level"].map(J.LID))
    out["valid"][k] = {"chrF++": round(chrf(va[k], va["javanese"]), 2), "juri_tetap": acc, "juri_tetap_lv": lv}
ct = pd.read_csv(f"{D}/control_test.csv").fillna("")
te = pd.read_csv(f"{D}/pred_test.csv").fillna("")
for k in SIS:
    acc, lv = J.accuracy(ens(ct[k]), ct["requested"].map(J.LID))
    out["test"][k] = {"chrF++": round(chrf(te[k], te["javanese"]), 2), "BLEU": round(sacrebleu.corpus_bleu(list(te[k]), [list(te["javanese"])]).score, 2),
                      "juri_tetap": acc, "juri_tetap_lv": lv}
g = te["group"].values; ug = np.unique(g); rng = np.random.default_rng(42)
idx = {x: np.where(g == x)[0] for x in ug}
for a, b in [("beam8", "beam4"), ("rerank1.0", "beam8"), ("rerank1.0", "beam4")]:
    d = []
    for _ in range(1000):
        s = np.concatenate([idx[x] for x in rng.choice(ug, len(ug))])
        d.append(chrf(te[a].values[s], te["javanese"].values[s]) - chrf(te[b].values[s], te["javanese"].values[s]))
    out["bootstrap_test"][f"{a}-{b}"] = {"selisih": round(out["test"][a]["chrF++"] - out["test"][b]["chrF++"], 2),
                                         "interval_90": [round(float(np.percentile(d, 5)), 2), round(float(np.percentile(d, 95)), 2)]}
json.dump(out, open(f"{D}/analisis_juri_tetap.json", "w"), indent=1)
print(json.dumps(out, indent=1))
