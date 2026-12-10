"""Perbandingan arsitektur pada referensi test terbaru (data/unggah_ungguh/split/test.csv) dengan juri tetap,
cara sama seperti Tabel 5 laporan (paper/script/collect.py): chrF++ per kalimat test, ketepatan tingkat pada set kontrol,
bootstrap grup 1.000x seed 0 terhadap model final. Jalankan dari root repo."""
import json, sys
import numpy as np, pandas as pd, sacrebleu
sys.path.insert(0, "scripts")
import juri_tetap as J
LV = J.LEVELS
TEST = pd.read_csv("data/unggah_ungguh/split/test.csv"); TEST = TEST[TEST.level.isin(LV)].reset_index(drop=True)
K = "kaggle"
SIS = [  # nama, file prediksi, file kontrol (kolom output), parameter
    ("M2M100-418M zero-shot", "baseline_zeroshot", None, "418 juta"),
    ("NLLB-200-600M zero-shot", "baseline_zeroshot_nllb", None, "600 juta"),
    ("M2M100-418M, resep usulan + reranking (model final)", "final_3lv_v2_typo_base/output_v4/pred_m2m_base_rerank1.0.csv",
     "final_3lv_v2_typo_base/output_v4/control_m2m_base_rerank1.0.csv", "418 juta"),
    ("M2M100-418M, resep usulan + reranking (model sebelum perbaikan data)", "final_3lv_v2/output/pred_m2m_base_rerank2.0.csv",
     "final_3lv_v2/output/control_m2m_base_rerank2.0.csv", "418 juta"),
    ("NLLB-200-600M, resep usulan + reranking", "final_3lv_v2/output/pred_nllb_na_rerank2.0.csv",
     "final_3lv_v2/output/control_nllb_na_rerank2.0.csv", "600 juta"),
    ("Cendol mT5-base + oversampling 5 + label smoothing + reranking", "final_3lv_cendol_tune/output/pred_B_os5_ls_rerank8.0.csv",
     "final_3lv_cendol_tune/output/control_B_os5_ls_rerank8.0.csv", "580 juta"),
    ("Cendol mT5-base + data tambahan (C_merge) + reranking", "final_3lv_cendol_merge/output/pred_C_merge_rerank2.0.csv",
     "final_3lv_cendol_merge/output/control_C_merge_rerank2.0.csv", "580 juta"),
]
chrf = lambda h, r: sacrebleu.corpus_chrf(list(h), [list(r)], word_order=2).score
def load(p):
    d = pd.read_csv(f"{K}/{p}"); d = d[d.level.isin(LV)].reset_index(drop=True)
    assert len(d) == 176 and (d["index"].values == TEST["index"].values).all(), p
    return d["hyp"].fillna("").astype(str).values
judges = J.get_judges(J.load3("train"))
g = TEST.group.values; ug = np.unique(g); idx = {x: np.where(g == x)[0] for x in ug}; R = TEST.javanese.values
H, out = {}, []
for nm, p, c, par in SIS:
    if p.startswith("baseline"):
        continue
    H[nm] = load(p)
fin = H[SIS[2][0]]
for nm, p, c, par in SIS:
    if nm not in H:
        continue
    h = H[nm]
    row = {"sistem": nm, "parameter": par, "chrF++": round(chrf(h, R), 2), "BLEU": round(sacrebleu.corpus_bleu(list(h), [list(R)]).score, 2),
           **{lv: round(chrf(h[TEST.level == lv], R[TEST.level == lv]), 2) for lv in LV}}
    ct = pd.read_csv(f"{K}/{c}").fillna("")
    pr = np.mean([J.probs(j, list(ct["output"])) for j in judges], 0).argmax(-1)
    row["ketepatan_tingkat"], lvacc = J.accuracy(pr, ct["requested"].map(J.LID)); row["ketepatan_krama_alus"] = lvacc["krama_alus"]
    if h is not fin:
        rng = np.random.default_rng(0); d = []
        for _ in range(1000):
            s = np.concatenate([idx[x] for x in rng.choice(ug, len(ug))])
            d.append(chrf(h[s], R[s]) - chrf(fin[s], R[s]))
        row["selisih_vs_final_ci90"] = [round(float(np.percentile(d, 5)), 2), round(float(np.percentile(d, 95)), 2)]
    out.append(row)
json.dump(out, open(f"{K}/final_3lv_cendol_merge/output/banding_model.json", "w"), indent=1, ensure_ascii=False)
for r in out: print(r)
