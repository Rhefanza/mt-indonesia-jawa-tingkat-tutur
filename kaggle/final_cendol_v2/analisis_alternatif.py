"""Alternatif yang tidak dipakai di model final (tabel laporan): data tambahan pada Cendol dan M2M100, serta LLM 4B. Validation set, 175 kalimat.
Semua baris memakai reference sesudah perbaikan, fixed judge, dan bootstrap per group yang sama (1.000 resample, CI90, selisih terhadap model final).
Model selain Cendol final dilatih atau dijalankan sebelum perbaikan data. Jalankan dari root repo: py -3.12 kaggle/final_cendol_v2/analisis_alternatif.py"""
import json, sys
import numpy as np, pandas as pd, sacrebleu
sys.path.insert(0, "scripts")
import juri_tetap as J
V = J.load3("valid"); R, G, L = V.javanese.to_numpy(object), V.group.to_numpy(), V.level.to_numpy(object)
F = {"Cendol final": ("final_cendol_v2/output/pred_valid_B_os5_ls.csv", "rerank0.5"),
     "Cendol + NusaX + Krama Alus sintetis": ("final_3lv_cendol_merge/output/pred_valid_C_merge.csv", "rerank2.0"),
     "M2M100": ("data_eksternal_v1/output/valid_base_pilih.csv", "hyp"),
     "M2M100 + NusaX + NusaTranslation": ("data_eksternal_v1/output/valid_tanpa_ngokokrama_pilih.csv", "hyp"),
     "M2M100 + NusaX + NusaTranslation + NgokoKrama": ("data_eksternal_v1/output/valid_semua_pilih.csv", "hyp"),
     "Qwen3-4B zero-shot": ("pagar_llm_v1/output/valid_zero.csv", "hyp"), "Qwen3-4B tiga contoh": ("pagar_llm_v1/output/valid_few3.csv", "hyp"),
     "Gemma-3-4B zero-shot": ("pagar_llm_gemma/output/valid_zero.csv", "hyp"), "Gemma-3-4B tiga contoh": ("pagar_llm_gemma/output/valid_few3.csv", "hyp")}
judges = J.get_judges(J.load3("train")); M = sacrebleu.CHRF(word_order=2); f = lambda s: M._compute_f_score(s.sum(0).tolist())
ug = np.unique(G); idx = {g: np.where(G == g)[0] for g in ug}; rng = np.random.default_rng(0)
BS = [np.concatenate([idx[x] for x in rng.choice(ug, len(ug))]) for _ in range(1000)]
S, res = {}, {}
for k, (p, c) in F.items():
    d = pd.read_csv(f"kaggle/{p}").fillna("").set_index("index"); assert len(d) == 175 and set(d.index) == set(V["index"]), k
    d = d.loc[V["index"]]; assert (d.level.values == L).all(), k
    h = d[c].astype(str).tolist(); S[k] = np.array(M._extract_corpus_statistics(h, [R.tolist()]))
    ok = np.mean([J.probs(j, h) for j in judges], 0).argmax(-1) == np.array([J.LID[x] for x in L])
    b = [f(S[k][s]) - f(S["Cendol final"][s]) for s in BS]
    res[k] = {"chrF++": {"all": round(f(S[k]), 2), **{l: round(f(S[k][L == l]), 2) for l in J.LEVELS}},
              "level_accuracy": {"all": round(float(ok.mean()), 3), **{l: round(float(ok[L == l].mean()), 3) for l in J.LEVELS}},
              "selisih_vs_final": round(f(S[k]) - f(S["Cendol final"]), 2), "ci90": [round(float(np.percentile(b, q)), 2) for q in (5, 95)]}
for a, b in (("M2M100 + NusaX + NusaTranslation", "M2M100"), ("M2M100 + NusaX + NusaTranslation + NgokoKrama", "M2M100")):
    z = [f(S[a][s]) - f(S[b][s]) for s in BS]; res[a]["selisih_vs_tanpa_data_tambahan"] = [round(f(S[a]) - f(S[b]), 2), *(round(float(np.percentile(z, q)), 2) for q in (5, 95))]
json.dump(res, open("kaggle/final_cendol_v2/output/analisis_alternatif.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for k, v in res.items(): print(k, v)
