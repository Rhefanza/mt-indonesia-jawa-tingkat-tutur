"""Efek perbaikan typo (tabel laporan): model yang sama dilatih sebelum dan sesudah perbaikan data, dinilai pada test set.
Reference sesudah perbaikan dan fixed judge yang sama untuk semua baris; bootstrap per group 1.000 resample, CI90 (sesudah - sebelum).
Bentuk typo = kata Jawa yang ada di data sebelum perbaikan (commit ae2a2c5) dan tidak ada lagi sesudahnya; dihitung pada 225 output kontrol.
Jalankan dari root repo: py -3.12 kaggle/final_cendol_v2/analisis_typo.py"""
import io, json, re, subprocess, sys
import numpy as np, pandas as pd, sacrebleu
sys.path.insert(0, "scripts")
import juri_tetap as J
T = J.load3("test"); R, G, L = T.javanese.to_numpy(object), T.group.to_numpy(), T.level.to_numpy(object)
K = "kaggle/"; F = {
    "Cendol": ((K+"final_3lv_cendol_tune/output/", "B_os5_ls_rerank8.0"), (K+"final_cendol_v2/output/", "B_os5_ls_rerank0.5")),
    "Cendol tanpa reranking": ((K+"final_3lv_cendol_tune/output/", "B_os5_ls_beam4"), (K+"final_cendol_v2/output/", "B_os5_ls_beam4")),
    "M2M100": ((K+"final_3lv_v2/output/", "m2m_base_rerank2.0"), (K+"final_3lv_v2_typo_base/output_v4/", "m2m_base_rerank1.0")),
    "M2M100 tanpa reranking": ((K+"final_3lv_v2/output/", "m2m_base_beam4"), (K+"final_3lv_v2_typo_base/output_v4/", "m2m_base_beam4"))}
W = lambda s: re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", s.lower())
def vocab(get): return {w for n in ("train", "valid", "test") for s in get(n).javanese for w in W(s)}
git = lambda n: pd.read_csv(io.StringIO(subprocess.run(["git", "show", f"ae2a2c5:data/unggah_ungguh/split/{n}.csv"], capture_output=True, check=True).stdout.decode("utf-8")))
full = lambda n: pd.read_csv(f"data/unggah_ungguh/split/{n}.csv")
typo = vocab(git) - vocab(full)
o = git("test"); n = full("test"); print("bentuk typo", len(typo), "| baris test berubah: Indonesia", int((o.indonesian != n.indonesian).sum()), "Jawa", int((o.javanese != n.javanese).sum()))
judges = J.get_judges(J.load3("train")); M = sacrebleu.CHRF(word_order=2); f = lambda s: M._compute_f_score(s.sum(0).tolist())
ug = np.unique(G); idx = {g: np.where(G == g)[0] for g in ug}; rng = np.random.default_rng(0)
BS = [np.concatenate([idx[x] for x in rng.choice(ug, len(ug))]) for _ in range(1000)]
res = {"bentuk_typo": len(typo)}
for m, pair in F.items():
    S, r = [], {}
    for tag, (d, v) in zip(("sebelum", "sesudah"), pair):
        p = pd.read_csv(f"{d}pred_{v}.csv").fillna("").set_index("index"); assert set(p.index) == set(T["index"]); p = p.loc[T["index"]]; assert (p.level.values == L).all()
        h = p.hyp.astype(str).tolist(); s = np.array(M._extract_corpus_statistics(h, [R.tolist()])); S.append(s)
        c = pd.read_csv(f"{d}control_{v}.csv").fillna(""); assert len(c) == 225; ok = np.mean([J.probs(j, c.output.astype(str).tolist()) for j in judges], 0).argmax(-1) == np.array([J.LID[str(x).lower().replace(" ", "_")] for x in c.requested])
        hit = [sorted(set(W(str(x))) & typo) for x in c.output]
        r[tag] = {"varian": v, "chrF++": [round(f(s), 2)] + [round(f(s[L == l]), 2) for l in J.LEVELS], "bleu": round(sacrebleu.corpus_bleu(h, [R.tolist()]).score, 2), "level_accuracy_225": round(float(ok.mean()), 3), "output_memuat_typo": sum(map(bool, hit)), "typo": sorted({w for x in hit for w in x}), "hyp": h}
    r["output_test_sama"] = sum(a == b for a, b in zip(r["sebelum"].pop("hyp"), r["sesudah"].pop("hyp")))
    r["selisih"] = {}
    for k, mask in [("all", np.ones(len(L), bool))] + [(l, L == l) for l in J.LEVELS]:
        z = [f(S[1][b][mask[b]]) - f(S[0][b][mask[b]]) for b in BS]; r["selisih"][k] = [round(f(S[1][mask]) - f(S[0][mask]), 2), *(round(float(np.percentile(z, q)), 2) for q in (5, 95))]
    res[m] = r; print(m, json.dumps(r, ensure_ascii=False))
json.dump(res, open("kaggle/final_cendol_v2/output/analisis_typo.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
