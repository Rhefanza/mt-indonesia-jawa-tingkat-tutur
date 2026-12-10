"""Cendol final (B_os5_ls, data terbaru) vs M2M100 model final, juri tetap + bootstrap grup (1.000x, seed 0).
Valid: prediksi pada tingkat referensi (juri menilai output = tingkat yang diminta). Test: chrF++ 176 kalimat + set kontrol.
Jalankan dari root repo: py -3.12 kaggle/final_cendol_v2/analisis.py"""
import json, sys
import numpy as np, pandas as pd, sacrebleu
sys.path.insert(0, "scripts")
import juri_tetap as J
LV = J.LEVELS; K = "kaggle"
judges = J.get_judges(J.load3("train"))
chrf = lambda h, r: sacrebleu.corpus_chrf(list(h), [list(r)], word_order=2).score
bleu = lambda h, r: sacrebleu.corpus_bleu(list(h), [list(r)]).score
def juri(out, req):
    pr = np.mean([J.probs(j, list(out)) for j in judges], 0).argmax(-1)
    return J.accuracy(pr, pd.Series(req).map(J.LID))
def boot(a, b, R, g):
    ug = np.unique(g); idx = {x: np.where(g == x)[0] for x in ug}; rng = np.random.default_rng(0); d = []
    for _ in range(1000):
        s = np.concatenate([idx[x] for x in rng.choice(ug, len(ug))]); d.append(chrf(a[s], R[s]) - chrf(b[s], R[s]))
    return [round(float(np.percentile(d, 5)), 2), round(float(np.percentile(d, 95)), 2)]
def ringkas(h, d, ctrl=None):
    r = {"chrF++": round(chrf(h, d.javanese), 2), "BLEU": round(bleu(h, d.javanese), 2),
         **{l: round(chrf(h[(d.level == l).values], d.javanese[d.level == l]), 2) for l in LV}}
    o, q = (ctrl["output"], ctrl["requested"]) if ctrl is not None else (h, d.level)
    r["juri_tetap"], lv = juri(o, q); r["juri_tetap_krama_alus"] = lv["krama_alus"]; return r
out = {}
# valid
V = pd.read_csv("data/unggah_ungguh/split/valid.csv"); V = V[V.level.isin(LV)].reset_index(drop=True)
cv = pd.read_csv(f"{K}/final_cendol_v2/output/pred_valid_B_os5_ls.csv").fillna("")
mv = pd.read_csv(f"{K}/beam8_kontrol/output/pred_valid.csv").fillna("")
assert (cv["index"].values == V["index"].values).all() and (mv["index"].values == V["index"].values).all()
hc, hm = cv["rerank0.5"].astype(str).values, mv["rerank1.0"].astype(str).values
out["valid"] = {"Cendol (rerank 0,5)": ringkas(hc, V), "M2M100 final (rerank 1,0)": ringkas(hm, V),
                "selisih_chrF++_ci90": boot(hc, hm, V.javanese.values, V.group.values)}
# test
T = pd.read_csv("data/unggah_ungguh/split/test.csv"); T = T[T.level.isin(LV)].reset_index(drop=True)
S = {"Cendol (rerank 0,5)": "final_cendol_v2/output/%s_B_os5_ls_rerank0.5.csv",
     "Cendol (beam 4)": "final_cendol_v2/output/%s_B_os5_ls_beam4.csv",
     "M2M100 final (rerank 1,0)": "final_3lv_v2_typo_base/output_v4/%s_m2m_base_rerank1.0.csv"}
H = {}
out["test"] = {}
for nm, p in S.items():
    d = pd.read_csv(f"{K}/{p % 'pred'}"); d = d[d.level.isin(LV)].reset_index(drop=True)
    assert (d["index"].values == T["index"].values).all()
    H[nm] = d.hyp.fillna("").astype(str).values
    out["test"][nm] = ringkas(H[nm], T, pd.read_csv(f"{K}/{p % 'control'}").fillna(""))
out["test"]["selisih_chrF++_ci90 Cendol - M2M100"] = boot(H["Cendol (rerank 0,5)"], H["M2M100 final (rerank 1,0)"], T.javanese.values, T.group.values)
json.dump(out, open(f"{K}/final_cendol_v2/output/analisis_juri_tetap.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
