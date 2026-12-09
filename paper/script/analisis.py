"""Analisis tambahan untuk revisi 2026-12-04 (keputusan diskusi
D:/claude/diskusi bro 1 dan bro 2/2026-12-04-revisi-paper-visual-dan-model-final.md, Ringkasan Akhir).

Dipanggil oleh collect.py -> results["analisis"]. Semua angka dihitung dari berkas mentah kaggle/*/output:
- kurva    : chrF++ valid per epoch dan skor komposit dari log kernel (G1)
- konfusi  : confusion matrix juri tetap pada referensi uji dan output kontrol model final (G3)
- prf      : precision/recall/F1 per tingkat juri tetap dan reranker pada referensi uji (tabel Comparison Method)
- typo     : model lama vs baru pada referensi uji terkoreksi + jumlah output berbentuk typo lama (G4)
- oov      : chrF++ kalimat vs proporsi token referensi di luar kosakata latih, regresi terkendali (G5)
- contoh   : contoh kesalahan dengan aturan pilih tetap (tabel contoh)
- valid_*  : kontras valid data eksternal / 20 epoch (G2), pagar LLM, reverse Jawa ke Indonesia
"""
import ast, json, os, re, subprocess
import numpy as np, pandas as pd

LV = ["ngoko", "krama", "krama_alus"]
FINAL = "final_3lv_v2_typo_base/output"
LAMA = "final_3lv_v2/output"
PR1_BASE = "b1863e8^1"  # commit sebelum merge PR #1 (perbaikan typo)


def _log_epochs(path, variant="m2m_base"):
    s = open(path, encoding="utf-8").read().replace("\\n", "\n")
    out = []
    for m in re.finditer(rf"\] {variant} (\{{'epoch'.*?\}})\n", s):
        d = ast.literal_eval(m.group(1))
        out.append({k: d[k] for k in ["epoch", "train_loss", "valid_chrF++", "valid_ctrl", "score"]})
    return out


def kurva(K):
    f = _log_epochs(os.path.join(K, FINAL, "unggah-ungguh-final-3lv-v2-typo-base.log"))
    f4 = _log_epochs(os.path.join(K, "final_3lv_v2_typo/output/unggah-ungguh-final-3lv-v2-typo.log"))
    lama = _log_epochs(os.path.join(K, LAMA, "unggah-ungguh-final-3lv-v2.log"))
    assert len(f) == len(f4) == len(lama) == 15
    assert [e["valid_chrF++"] for e in f] == [e["valid_chrF++"] for e in f4], "training data baru tidak identik"
    best = lambda h: max(h, key=lambda e: e["score"])["epoch"]
    return {"final": f, "final_run4": f4, "lama": lama, "best_final": best(f), "best_run4": best(f4), "best_lama": best(lama)}


def _cm(y, p):
    m = np.zeros((3, 3), int)
    for a, b in zip(y, p): m[a, b] += 1
    return m


def _prf(m):
    out = {}
    for i, lv in enumerate(LV):
        tp = m[i, i]; P = tp / max(m[:, i].sum(), 1); R = tp / max(m[i].sum(), 1)
        out[lv] = {"P": P, "R": R, "F1": 0 if P + R == 0 else 2 * P * R / (P + R), "n": int(m[i].sum())}
    out["makro"] = {k: float(np.mean([out[lv][k] for lv in LV])) for k in ["P", "R", "F1"]}
    out["akurasi"] = float(np.trace(m) / m.sum())
    return out


def _reranker_pred(sents):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    d = os.path.join("models", "reranker_final")
    assert os.path.exists(os.path.join(d, "model.safetensors")), \
        "unduh bobot reranker: kaggle kernels output mdevian/unggah-ungguh-final-3lv-v2-typo-base --file-pattern 'model/reranker/.*'"
    tok = AutoTokenizer.from_pretrained(d); mod = AutoModelForSequenceClassification.from_pretrained(d).eval()
    P = []
    with torch.no_grad():
        for i in range(0, len(sents), 32):
            enc = tok(sents[i:i + 32], truncation=True, max_length=64, padding=True, return_tensors="pt")
            P.append(mod(**enc).logits.argmax(-1).numpy())
    return np.concatenate(P)


def konfusi_prf(K, TEST, judges):
    J, js = judges()
    jp = lambda s: np.mean([J.probs(j, list(s)) for j in js], 0).argmax(-1)
    y = TEST.level.map({l: i for i, l in enumerate(LV)}).values
    m_ref = _cm(y, jp(TEST.javanese.astype(str)))
    rr = _reranker_pred(TEST.javanese.astype(str).tolist()); m_rr = _cm(y, rr)
    summ = json.load(open(os.path.join(K, FINAL, "summary_v2.json"), encoding="utf-8"))["reranker"]["per_class_acc_test"]
    for i, lv in enumerate(LV):  # cocokkan dengan angka kernel sebelum P/R/F1 reranker dipakai
        assert abs(m_rr[i, i] / m_rr[i].sum() - summ[lv]) < 0.006, (lv, m_rr[i, i] / m_rr[i].sum(), summ[lv])
    ctl = {}
    for dec in ["beam4", "rerank1.0"]:
        d = pd.read_csv(os.path.join(K, FINAL, f"control_m2m_base_{dec}.csv"))
        assert len(d) == 225 and (d.requested.value_counts() == 75).all()
        ctl[dec] = _cm(d.requested.map({l: i for i, l in enumerate(LV)}).values, jp(d.output.fillna("").astype(str)))
    return {"cm": {"referensi": m_ref.tolist(), "beam4": ctl["beam4"].tolist(), "rerank": ctl["rerank1.0"].tolist(),
                   "reranker_referensi": m_rr.tolist()},
            "prf": {"juri_tetap": _prf(m_ref), "reranker": _prf(m_rr)}}


def _old_forms(ROOT):
    """Bentuk kata yang hilang total dari kolom Jawa translation.csv sesudah PR #1."""
    tok = lambda s: re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", str(s).casefold())
    old = subprocess.check_output(["git", "-C", ROOT, "show", f"{PR1_BASE}:data/unggah_ungguh/translation.csv"]).decode("utf-8")
    from io import StringIO
    a = pd.read_csv(StringIO(old)); b = pd.read_csv(os.path.join(ROOT, "data/unggah_ungguh/translation.csv"))
    va = {w for s in a["javanese sentence"] for w in tok(s)}; vb = {w for s in b["javanese sentence"] for w in tok(s)}
    return sorted(va - vb), tok


def typo(K, ROOT, load_pred, scores, boot):
    forms, tok = _old_forms(ROOT)
    fs = set(forms); res = {"n_bentuk": len(forms), "bentuk": forms}
    for nm, path in [("lama", LAMA + "/control_m2m_base_rerank2.0.csv"), ("baru", FINAL + "/control_m2m_base_rerank1.0.csv")]:
        d = pd.read_csv(os.path.join(K, path))
        hit = [(r.output, sorted(fs & set(tok(r.output)))) for r in d.itertuples() if fs & set(tok(r.output))]
        res[f"kontrol_{nm}"] = {"n_output": len(hit), "contoh": hit}
    for nm, path in [("lama", LAMA + "/pred_m2m_base_rerank2.0.csv"), ("baru", FINAL + "/pred_m2m_base_rerank1.0.csv")]:
        h = load_pred(path); res[f"uji_{nm}"] = sum(bool(fs & set(tok(x))) for x in h)
    hl, hb = load_pred(LAMA + "/pred_m2m_base_rerank2.0.csv"), load_pred(FINAL + "/pred_m2m_base_rerank1.0.csv")
    res["skor_lama"] = scores(hl); res["skor_baru"] = scores(hb); res["boot_baru_min_lama"] = boot(hb, hl)
    return res


def oov(TEST, TRAIN, load_pred, B=10000):
    from sacrebleu.metrics import CHRF
    m = CHRF(word_order=2)
    voc = {w for s in TRAIN.javanese for w in re.findall(r"\w+", str(s).lower())}
    h = load_pred(FINAL + "/pred_m2m_base_rerank1.0.csv")
    d = TEST.copy(); d["hyp"] = h
    d["chrf"] = [m.sentence_score(x, [r]).score for x, r in zip(d.hyp, d.javanese)]
    toks = [re.findall(r"\w+", str(r).lower()) for r in d.javanese]
    d["oov"] = [np.mean([w not in voc for w in t]) for t in toks]; d["ntok"] = [len(t) for t in toks]
    edges = [-0.01, 0, 0.2, 0.4, 1.0]; labs = ["0", "(0; 0,2]", "(0,2; 0,4]", "> 0,4"]
    d["bin"] = pd.cut(d.oov, edges, labels=labs)
    bins = [{"bin": b, "n": int((d.bin == b).sum()), "mean": float(d.chrf[d.bin == b].mean()),
             "median": float(d.chrf[d.bin == b].median())} for b in labs]
    sp = float(d.oov.rank().corr(d.chrf.rank()))

    def coef(ix):
        X = np.column_stack([np.ones(len(ix)), d.oov.values[ix] * 10, d.ntok.values[ix]])
        return np.linalg.lstsq(X, d.chrf.values[ix], rcond=None)[0][1]
    rng = np.random.default_rng(0); g = d.group.values; ug = np.unique(g); idx = {x: np.where(g == x)[0] for x in ug}
    bs = [coef(np.concatenate([idx[x] for x in rng.choice(ug, len(ug))])) for _ in range(B)]
    reg = {"coef_per_10pp": float(coef(np.arange(len(d)))), "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
           "B": B, "n_grup": int(len(ug))}
    # contoh: aturan pilih tetap (diskusi [4]): chrF++ menaik, seri dipecah index, satu per tingkat + satu dari bin tertinggi
    o = d.sort_values(["chrf", "index"]); pick = []
    for lv in LV: pick.append(int(o[o.level == lv].iloc[0]["index"]))
    pick.append(int(o[(o.bin == labs[-1]) & ~o["index"].isin(pick)].iloc[0]["index"]))
    ex = [{k: (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer,)) else str(v)))
           for k, v in d[d["index"] == i][["index", "level", "indonesian", "javanese", "hyp", "chrf", "oov"]].iloc[0].items()}
          for i in pick]
    pts = d[["level", "oov", "chrf"]].to_dict("records")
    return {"bins": bins, "spearman": sp, "regresi": reg, "contoh": ex, "titik": pts}


def valid_lain(K):
    a = json.load(open(os.path.join(K, "data_eksternal_v1/output/analisis_valid.json"), encoding="utf-8"))
    e20 = json.load(open(os.path.join(K, "data_eksternal_ep20/output/banding_ep15_ep20.json"), encoding="utf-8"))
    kontras = [{"nama": f"+ {arm}", "acuan": "base 15 epoch", "arm": arm, **{lv: a[arm][lv] for lv in ["all"] + LV},
                "juri": a[arm]["juri_tetap"]} for arm in ["ngokokrama", "tanpa_ngokokrama", "semua"]]
    kontras.append({"nama": "20 epoch", "acuan": "semua 15 epoch", "arm": "ep20",
                    **{lv: {"chrF++": e20[f"id_jv/{lv}"]["ep20"], "delta": e20[f"id_jv/{lv}"]["selisih"],
                            "interval_90": e20[f"id_jv/{lv}"]["interval_90"]} for lv in ["all"] + LV},
                    "juri": e20["juri_tetap/ep20"]})
    base = {lv: a["base"][lv]["chrF++"] for lv in ["all"] + LV}
    llm = {}
    for nm, p in [("qwen", "pagar_llm_v1"), ("gemma", "pagar_llm_gemma")]:
        mf = json.load(open(os.path.join(K, p, "output/manifest.json"), encoding="utf-8"))
        llm[nm] = {"model": mf["model"].split("/")[-1] if "Qwen" in mf["model"] else "gemma-3-4b-it",
                   **{mode: {lv: mf["chrF++"][mode][lv]["chrF++"] for lv in LV} for mode in ["zero", "few3"]}}
    rev = {"ep15": e20["jv_id/all"]["ep15"], "ep20": e20["jv_id/all"]["ep20"], "ci_ep20": e20["jv_id/all"]["interval_90"]}
    # Model reverse yang dipakai sebagai skor makna di pool_makna_v1 (5 epoch), diukur ulang oleh reverse_jv_id/ukur_valid.py.
    # Berbeda dari ep15/ep20 di atas (model reverse-jv-id-v1 untuk demo).
    rev["skor_makna"] = json.load(open(os.path.join(K, "reverse_jv_id/metrics.json"), encoding="utf-8"))["fine_tuned"]["all"]["chrF++"]
    return {"kontras": kontras, "base": base, "llm": llm, "reverse": rev}


def run(K, ROOT, TEST, TRAIN, judges, load_pred, scores, boot):
    out = {"kurva": kurva(K)}
    out.update(konfusi_prf(K, TEST, judges))
    out["typo"] = typo(K, ROOT, load_pred, scores, boot)
    out["oov"] = oov(TEST, TRAIN, load_pred)
    out["valid_lain"] = valid_lain(K)
    return out
