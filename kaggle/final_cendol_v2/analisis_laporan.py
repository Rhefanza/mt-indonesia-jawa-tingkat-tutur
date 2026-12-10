"""Analisis laporan untuk model final Cendol: kurva training, pemilihan lambda, OOV, kata Krama Inggil, contoh kesalahan.
Metode sama dengan paper/script/analisis.py (yang menghitung M2M100). Jalankan dari root: py -3.12 kaggle/final_cendol_v2/analisis_laporan.py"""
import ast, json, re, sys
import numpy as np, pandas as pd
from sacrebleu.metrics import CHRF
LV = ["ngoko", "krama", "krama_alus"]; O = "kaggle/final_cendol_v2/output/"
T = pd.read_csv("data/unggah_ungguh/split/test.csv"); T = T[T.level.isin(LV)].reset_index(drop=True)
TR = pd.read_csv("data/unggah_ungguh/split/train.csv"); TR = TR[TR.level.isin(LV)]
tok = lambda s: re.findall(r"\w+", str(s).lower())
voc = {w for s in TR.javanese for w in tok(s)}; m = CHRF(word_order=2)

def pred(p):
    d = pd.read_csv(p); d = d[d.level.isin(LV)].reset_index(drop=True)
    assert (d["index"].values == T["index"].values).all(); return d.hyp.fillna("").astype(str)

def oov(h, B=10000):
    d = T.copy(); d["hyp"] = h; d["chrf"] = [m.sentence_score(a, [r]).score for a, r in zip(d.hyp, d.javanese)]
    ks = [tok(r) for r in d.javanese]; d["oov"] = [np.mean([w not in voc for w in t]) for t in ks]; d["ntok"] = [len(t) for t in ks]
    labs = ["0", "(0; 0,2]", "(0,2; 0,4]", "> 0,4"]; d["bin"] = pd.cut(d.oov, [-0.01, 0, 0.2, 0.4, 1.0], labels=labs)
    def coef(ix):
        X = np.column_stack([np.ones(len(ix)), d.oov.values[ix] * 10, d.ntok.values[ix]]); return np.linalg.lstsq(X, d.chrf.values[ix], rcond=None)[0][1]
    rng = np.random.default_rng(0); g = d.group.values; ug = np.unique(g); idx = {x: np.where(g == x)[0] for x in ug}
    bs = [coef(np.concatenate([idx[x] for x in rng.choice(ug, len(ug))])) for _ in range(B)]
    o = d.sort_values(["chrf", "index"]); pick = [int(o[o.level == l].iloc[0]["index"]) for l in LV]
    pick.append(int(o[(o.bin == labs[-1]) & ~o["index"].isin(pick)].iloc[0]["index"]))
    return {"bins": [{"bin": b, "n": int((d.bin == b).sum()), "mean": float(d.chrf[d.bin == b].mean())} for b in labs],
            "spearman": float(d.oov.rank().corr(d.chrf.rank())),
            "regresi": {"coef_per_10pp": float(coef(np.arange(len(d)))), "ci90": [float(np.percentile(bs, q)) for q in (5, 95)]},
            "contoh": [d[d["index"] == i][["index", "level", "indonesian", "javanese", "hyp", "chrf", "oov"]].iloc[0].to_dict() for i in pick],
            "titik": d[["level", "oov", "chrf"]].to_dict("records")}

def krama_inggil(ctl):
    c = pd.read_csv(ctl); out = [w for s in c[c.requested == "krama_alus"].output.fillna("") for w in tok(s)]
    ref = [w for s in TR[TR.level == "krama_alus"].javanese for w in tok(s)]
    W = ["dipunpundhut", "ngampil", "priksa", "panjenenganipun", "dhahar", "tindak", "sare", "ngandikanipun", "kagungan", "maringi", "dalem", "rawuh"]
    per = lambda L, w: 1000 * L.count(w) / len(L)
    return {"n_output": len(out), "n_ref": len(ref), "kata": {w: {"output": per(out, w), "ref": per(ref, w), "n_out": out.count(w), "n_ref": ref.count(w)} for w in W}}

if __name__ == "__main__":
    s = open(O + "unggah-ungguh-final-cendol-v2.log", encoding="utf-8").read().replace("\\n", "\n")
    ep = [ast.literal_eval(x) for x in re.findall(r"\] B_os5_ls (\{'epoch'.*?\})\n", s)]
    M = "kaggle/final_3lv_v2_typo_base/output_v4/"
    res = {"kurva": ep, "metrics": json.load(open(O + "metrics_B_os5_ls.json", encoding="utf-8")),
           "oov_cendol": oov(pred(O + "pred_B_os5_ls_rerank0.5.csv")), "oov_m2m": oov(pred(M + "pred_m2m_base_rerank1.0.csv")),
           "ki_cendol": krama_inggil(O + "control_B_os5_ls_rerank0.5.csv"), "ki_m2m": krama_inggil(M + "control_m2m_base_rerank1.0.csv"),
           "ki_m2m_lama": krama_inggil("kaggle/final_3lv_v2/output/control_m2m_base_rerank2.0.csv")}
    json.dump(res, open(O + "analisis_laporan.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for e in ep: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()})
    print(json.dumps(res["metrics"], ensure_ascii=False)[:2500])
    for k in ("oov_cendol", "oov_m2m"):
        r = dict(res[k]); r.pop("titik"); print(k, json.dumps(r, ensure_ascii=False, indent=0))
    for k in ("ki_cendol", "ki_m2m", "ki_m2m_lama"): print(k, {w: [round(x, 2) if isinstance(x, float) else x for x in v.values()] for w, v in res[k]["kata"].items()})
