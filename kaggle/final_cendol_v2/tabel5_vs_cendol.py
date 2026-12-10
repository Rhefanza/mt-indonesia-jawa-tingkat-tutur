"""Tabel 5 laporan dengan acuan baru: Cendol mT5-base model final (final_cendol_v2, rerank 0,5).
chrF++/BLEU pada reference test terbaru; level accuracy fixed judge pada 225 output kontrol;
selisih chrF++ vs final: paired bootstrap per group 1.000x seed 0, persentil 5/95 (multi-seed: rata-rata selisih antar seed).
Jalankan dari root repo: py -3.12 kaggle/final_cendol_v2/tabel5_vs_cendol.py"""
import json, sys
import numpy as np, pandas as pd, sacrebleu
sys.path.insert(0, "scripts")
import juri_tetap as J
LV = J.LEVELS; K = "kaggle"
T = pd.read_csv("data/unggah_ungguh/split/test.csv"); T = T[T.level.isin(LV)].reset_index(drop=True); R = T.javanese.values
chrf = lambda h, r: sacrebleu.corpus_chrf(list(h), [list(r)], word_order=2).score
bleu = lambda h, r: sacrebleu.corpus_bleu(list(h), [list(r)]).score
F3M, F3N, S3 = "finetune_3lv_m2m100/output", "finetune_3lv_nllb/output", ["s42", "s13", "s2024"]
B8 = "beam8_kontrol/output/pred_test.csv"
ROWS = [  # no, nama, [(file, kolom)], [kontrol (file, kolom)]
 (1, "Salin input", [("baseline_zeroshot/output/predictions.csv", "hyp_copy")], None),
 (2, "M2M100 zero-shot", [("baseline_zeroshot/output/predictions.csv", "hyp_m2m100_418m")], None),
 (3, "NLLB zero-shot", [("baseline_zeroshot/output/predictions.csv", "hyp_nllb_600m")], None),
 (4, "M2M100 tanpa tag", [("finetune_m2m100/output/pred_m2m100_418m_no_tag.csv", "hyp")], None),
 (5, "M2M100 + tag", [("finetune_m2m100/output/pred_m2m100_418m_atomic.csv", "hyp")], None),
 (6, "NLLB + tag", [("finetune_nllb/output/pred_nllb_600m_atomic.csv", "hyp")], None),
 (7, "M2M100 tag 3 level", [(f"{F3M}/pred3_m2m100_418m_atomic_base_{s}.csv", "hyp") for s in S3], None),
 (8, "+ init + OS", [(f"{F3M}/pred3_m2m100_418m_atomic_init_os_{s}.csv", "hyp") for s in S3], None),
 (9, "NLLB init OS MT", [(f"{F3N}/pred3_nllb_600m_atomic_init_os_mt_{s}.csv", "hyp") for s in S3], None),
 (10, "v2 lama beam4", [("final_3lv_v2/output/pred_m2m_base_beam4.csv", "hyp")], None),
 (11, "v2 lama rerank", [("final_3lv_v2/output/pred_m2m_base_rerank2.0.csv", "hyp")], None),
 (12, "v2 na ls rerank", [("final_3lv_v2/output/pred_m2m_na_ls_rerank1.0.csv", "hyp")], None),
 (13, "NLLB v2", [("final_3lv_v2/output/pred_nllb_na_rerank2.0.csv", "hyp")], None),
 (14, "self-training", [("final_3lv_selftrain/output/pred_st_train_rerank0.5.csv", "hyp")], None),
 (15, "self-training nusax", [("final_3lv_selftrain/output/pred_st_train_nusax_rerank0.5.csv", "hyp")], None),
 (16, "post-editing", [("final_3lv_postedit/output/pred_rerank2.0_pe_trig_gain.csv", "hyp")], None),
 (17, "sebagian beam4", [("final_3lv_v2_typo_base/output/pred_m2m_base_beam4.csv", "hyp")], None),
 (18, "sebagian rerank", [("final_3lv_v2_typo_base/output/pred_m2m_base_rerank1.0.csv", "hyp")], None),
 (19, "win typo", [("final_3lv_v2_typo/output/pred_m2m_na_ls_beam4.csv", "hyp")], None),
 (20, "M2M final beam4", [(B8, "beam4")], None),
 (21, "M2M final beam8", [(B8, "beam8")], None),
 (22, "M2M100 metode usulan data final", [("final_3lv_v2_typo_base/output_v4/pred_m2m_base_rerank1.0.csv", "hyp")], None),
 (23, "Cendol nama tingkat di prompt (data sebelum perbaikan)", [("final_3lv_cendol_tune/output/pred_A_lvprompt_beam4.csv", "hyp")],
  ("final_3lv_cendol_tune/output/control_A_lvprompt_beam4.csv", "output")),
 (24, "Cendol os5 ls rerank (data sebelum perbaikan)", [("final_3lv_cendol_tune/output/pred_B_os5_ls_rerank8.0.csv", "hyp")],
  ("final_3lv_cendol_tune/output/control_B_os5_ls_rerank8.0.csv", "output")),
 (25, "Cendol + data tambahan (data sebelum perbaikan)", [("final_3lv_cendol_merge/output/pred_C_merge_rerank2.0.csv", "hyp")],
  ("final_3lv_cendol_merge/output/control_C_merge_rerank2.0.csv", "output")),
 (26, "Cendol final tanpa reranking beam4", [("final_cendol_v2/output/pred_B_os5_ls_beam4.csv", "hyp")],
  ("final_cendol_v2/output/control_B_os5_ls_beam4.csv", "output")),
 (27, "Cendol final", [("final_cendol_v2/output/pred_B_os5_ls_rerank0.5.csv", "hyp")],
  ("final_cendol_v2/output/control_B_os5_ls_rerank0.5.csv", "output")),
]
def load(p, c):
    d = pd.read_csv(f"{K}/{p}"); d = d[d.level.isin(LV)].reset_index(drop=True)
    assert len(d) == 176 and (d["index"].values == T["index"].values).all(), p
    return d[c].fillna("").astype(str).values
H = {no: [load(p, c) for p, c in fs] for no, _, fs, _ in ROWS}
fin = H[27][0]
g = T.group.values; ug = np.unique(g); idx = {x: np.where(g == x)[0] for x in ug}
rng = np.random.default_rng(0); SMP = [np.concatenate([idx[x] for x in rng.choice(ug, len(ug))]) for _ in range(1000)]
need_j = [r for r in ROWS if r[3]]
judges = J.get_judges(J.load3("train")) if need_j else None
out = []
for no, nm, fs, ct in ROWS:
    hs = H[no]
    r = {"no": no, "nama": nm, "chrF++": round(float(np.mean([chrf(h, R) for h in hs])), 2),
         "BLEU": round(float(np.mean([bleu(h, R) for h in hs])), 2)}
    if no != 27:
        d = [np.mean([chrf(h[s], R[s]) for h in hs]) - chrf(fin[s], R[s]) for s in SMP]
        r["ci90"] = [round(float(np.percentile(d, 5)), 2), round(float(np.percentile(d, 95)), 2)]
    if ct:
        c = pd.read_csv(f"{K}/{ct[0]}").fillna("")
        pr = np.mean([J.probs(j, list(c[ct[1]])) for j in judges], 0).argmax(-1)
        r["level_acc"], lv = J.accuracy(pr, c["requested"].map(J.LID)); r["ka"] = lv["krama_alus"]
    out.append(r); print(r, flush=True)
json.dump(out, open(f"{K}/final_cendol_v2/output/tabel5_vs_cendol.json", "w"), indent=1, ensure_ascii=False)
