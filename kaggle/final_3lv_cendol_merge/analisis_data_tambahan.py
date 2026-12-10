"""Pengaruh data tambahan (420 NusaX Ngoko + 213 Krama Alus sintetis) pada Cendol, per tingkat: C_merge rerank2.0 vs B_os5_ls rerank8.0.
Test, reference sesudah perbaikan, bootstrap per group CI90 (1.000 resample), level accuracy fixed judge pada 225 output kontrol.
Jalankan dari root repo: py -3.12 kaggle/final_3lv_cendol_merge/analisis_data_tambahan.py"""
import json, sys
import numpy as np, pandas as pd, sacrebleu
sys.path.insert(0, "scripts")
import juri_tetap as J
T = J.load3("test"); R, G, L = T.javanese.to_numpy(object), T.group.to_numpy(), T.level.to_numpy(object)
F = {"tanpa": ("final_3lv_cendol_tune", "B_os5_ls_rerank8.0"), "dengan": ("final_3lv_cendol_merge", "C_merge_rerank2.0")}
judges = J.get_judges(J.load3("train")); M = sacrebleu.CHRF(word_order=2); f = lambda s: M._compute_f_score(s.sum(0).tolist())
S, ok, C = {}, {}, {}
for k, (d, n) in F.items():
    p = pd.read_csv(f"kaggle/{d}/output/pred_{n}.csv").fillna(""); assert (p["index"].values == T["index"].values).all()
    S[k] = np.array(M._extract_corpus_statistics(p.hyp.tolist(), [R.tolist()]))
    assert abs(f(S[k]) - sacrebleu.corpus_chrf(p.hyp.tolist(), [R.tolist()], word_order=2).score) < 1e-6
    c = pd.read_csv(f"kaggle/{d}/output/control_{n}.csv").fillna(""); C[k] = c
    ok[k] = np.mean([J.probs(j, c.output.tolist()) for j in judges], 0).argmax(-1) == c.requested.map(J.LID).to_numpy()
assert (C["tanpa"].requested.values == C["dengan"].requested.values).all()
res = {}
for l in ["all"] + list(J.LEVELS):
    ix = np.arange(len(T)) if l == "all" else np.where(L == l)[0]; ug = np.unique(G[ix]); idx = {g: ix[G[ix] == g] for g in ug}; rng = np.random.default_rng(0)
    d = [f(S["dengan"][s]) - f(S["tanpa"][s]) for s in (np.concatenate([idx[x] for x in rng.choice(ug, len(ug))]) for _ in range(1000))]
    q = np.ones(len(ok["tanpa"]), bool) if l == "all" else (C["tanpa"].requested == l).to_numpy()
    res[l] = {"n": len(ix), "tanpa": round(f(S["tanpa"][ix]), 2), "dengan": round(f(S["dengan"][ix]), 2), "selisih": round(f(S["dengan"][ix]) - f(S["tanpa"][ix]), 2),
              "ci90": [round(float(np.percentile(d, z)), 2) for z in (5, 95)], "level_accuracy_tanpa": round(float(ok["tanpa"][q].mean()), 3), "level_accuracy_dengan": round(float(ok["dengan"][q].mean()), 3)}
json.dump(res, open("kaggle/final_3lv_cendol_merge/output/analisis_data_tambahan.json", "w"), indent=1)
for k, v in res.items(): print(k, v)
