"""Analisis cendol_pelengkap_v1: (A) Jawa -> Indonesia di test, bootstrap per group CI90; (B) learning curve Cendol di valid, fixed judge.
Jalankan dari root repo: py -3.12 kaggle/cendol_pelengkap_v1/analisis.py"""
import json, random, re, sys
import numpy as np, pandas as pd, sacrebleu
sys.path.insert(0, "scripts")
import juri_tetap as J
O, F = "kaggle/cendol_pelengkap_v1/output", "kaggle/final_cendol_v2/output"
LV = J.LEVELS
chrf = lambda h, r: sacrebleu.corpus_chrf(list(h), [list(r)], word_order=2).score
bleu = lambda h, r: sacrebleu.corpus_bleu(list(h), [list(r)]).score


def stat(h, r):
    """Statistik n-gram chrF++ per kalimat; jumlahnya per resample setara dengan corpus chrF++."""
    m = sacrebleu.CHRF(word_order=2)
    return m, np.array(m._extract_corpus_statistics(list(h), [list(r)]))


def boot(h, b, r, g):
    m, sh = stat(h, r); _, sb = stat(b, r); f = lambda s, ix: m._compute_f_score(s[ix].sum(0).tolist())
    semua = np.arange(len(r)); assert abs(f(sh, semua) - chrf(h, r)) < 1e-6 and abs(f(sb, semua) - chrf(b, r)) < 1e-6
    ug = np.unique(g); idx = {x: np.where(g == x)[0] for x in ug}; rng = np.random.default_rng(0); d = []
    for _ in range(1000):
        s = np.concatenate([idx[x] for x in rng.choice(ug, len(ug))]); d.append(f(sh, s) - f(sb, s))
    return [round(f(sh, semua) - f(sb, semua), 2), round(float(np.percentile(d, 5)), 2), round(float(np.percentile(d, 95)), 2)]


A = pd.read_csv(f"{O}/pred_balik_test.csv").fillna(""); M = pd.read_csv("kaggle/reverse_jv_id_test/output/pred_test_baru.csv").fillna("")
assert (A["index"].values == M["index"].values).all() and (A.indonesian.values == M.indonesian.values).all() and (A.javanese.values == M.javanese.values).all()
R, G, L = A.indonesian.to_numpy(object), A.group.to_numpy(), A.level.to_numpy(object)
S = {"cendol_zeroshot": A.hyp_zeroshot, "cendol": A.hyp, **{c: M[c] for c in M.columns if c in ("salin", "zeroshot", "base", "semua") or c.startswith("hyp")}}
S = {k: v.astype(str).to_numpy(object) for k, v in S.items()}
res = {"balik": {k: {"all": [round(chrf(h, R), 2), round(bleu(h, R), 2)], **{l: round(chrf(h[L == l], R[L == l]), 2) for l in LV}} for k, h in S.items()}}
res["balik_selisih_ci90"] = {f"cendol - {k}": {"all": boot(S["cendol"], h, R, G), **{l: boot(S["cendol"][L == l], h[L == l], R[L == l], G[L == l]) for l in LV}}
                             for k, h in S.items() if k != "cendol"}
judges = J.get_judges(J.load3("train"))
V = {f"{f}_s{s}": f"{O}/pred_valid_lc_{f}_s{s}.csv" for f in ("f025", "f050", "f075") for s in (0, 1)}
V["f100"] = f"{F}/pred_valid_B_os5_ls.csv"
res["lc"], P = {}, {}
for k, p in V.items():
    d = pd.read_csv(p).fillna(""); d = d[d.level.isin(LV)].reset_index(drop=True); P[k] = d
    h, r, l = d["rerank0.5"].astype(str).to_numpy(object), d.javanese.to_numpy(object), d.level.to_numpy(object)
    ok = np.mean([J.probs(j, list(h)) for j in judges], 0).argmax(-1) == np.array([J.LID[x] for x in l])
    res["lc"][k] = {"n": len(d), "chrF++": round(chrf(h, r), 2), **{f"chrF++_{x}": round(chrf(h[l == x], r[l == x]), 2) for x in LV},
                    "level_accuracy": round(ok.mean(), 3), **{f"level_accuracy_{x}": round(ok[l == x].mean(), 3) for x in LV}}
f = P["f100"]
assert all((P[k].javanese.values == f.javanese.values).all() for k in P)
res["lc_selisih_ci90"] = {f"f100 - {k}": boot(*[x["rerank0.5"].astype(str).to_numpy(object) for x in (f, P[k])], f.javanese.to_numpy(object), f.group.to_numpy()) for k in P if k != "f100"}
# OOV: proporsi token reference valid yang tidak pernah muncul di sisi Jawa subset train (subset sama dengan buat_notebook.py bagian B)
TR, VA = J.load3("train"), J.load3("valid"); tok = lambda t: re.findall(r"\w+", str(t).lower()); REF = [w for t in VA.javanese for w in tok(t)]
g_ka = sorted(TR.loc[TR.level == "krama_alus", "group"].unique()); g_no = [g for g in sorted(TR.group.unique()) if g not in set(g_ka)]
for k in res["lc"]:
    if k == "f100": t = TR
    else:
        frac, rng = int(k[1:4]) / 100, random.Random(int(k[-1])); pk, pn = g_ka[:], g_no[:]; rng.shuffle(pk); rng.shuffle(pn)
        t = TR[TR.group.isin(set(pk[:round(frac * len(pk))]) | set(pn[:round(frac * len(pn))]))]
    voc = {w for x in t.javanese for w in tok(x)}
    res["lc"][k] |= {"n_kalimat_train": len(t), "oov_token_reference": round(float(np.mean([w not in voc for w in REF])), 4)}
json.dump(res, open(f"{O}/analisis.json", "w"), indent=1, ensure_ascii=False)
for k in res: print("==", k); [print(" ", a, b) for a, b in res[k].items()]
