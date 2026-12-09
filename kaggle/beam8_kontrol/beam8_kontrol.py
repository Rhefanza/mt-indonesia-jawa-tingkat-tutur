# beam8_kontrol: kontrol decoding untuk model final (kernel final_3lv_v2_typo_base, version 4).
# Pertanyaan: apakah kenaikan rerank berasal dari reranking atau dari lebar beam (4 -> 8)?
# Weights dimuat dari output kernel (disimpan fp16). Gerbang: beam 4 dan rerank 1.0 di test harus
# mereproduksi prediksi tersimpan (>= 95 % kalimat identik dan chrF++ dalam 0,3) sebelum angka beam 8 dipakai.
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sacrebleu", "sentencepiece"], check=False)

import glob, json, time, random, re, shutil, os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np, pandas as pd, torch, sacrebleu
import torch.nn.functional as F
from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)

NBEST, LAM, SEED, MAXLEN, CTRL_W = 8, 1.0, 42, 64, 30.0
OUT = "/kaggle/working"
dev = "cuda"
LEVELS = ["ngoko", "krama", "krama_alus"]
LID = {l: i for i, l in enumerate(LEVELS)}
TAG = {l: f"<{l}>" for l in LEVELS}
T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


find = lambda n: glob.glob(f"/kaggle/input/**/{n}.csv", recursive=True)[0]
SRC = os.path.dirname(glob.glob("/kaggle/input/**/demo_config.json", recursive=True)[0])
KOUT = os.path.dirname(SRC)
log("model dir", SRC, "output kernel", KOUT)
tr_raw = pd.read_csv(find("train"))
def _load3(n):
    d = pd.read_csv(find(n))
    d = d[d["level"].isin(LEVELS)].copy()
    d["label"] = d["level"].map(LID)
    return d.reset_index(drop=True)
tr, va, te = (_load3(n) for n in ["train", "valid", "test"])
log("data", len(tr), len(va), len(te), torch.cuda.get_device_name(0))
tag_src = lambda ind, level: f"{TAG[level]} {ind}"
def bleu(h, r): return sacrebleu.corpus_bleu(h, [r]).score
def chrf(h, r): return sacrebleu.corpus_chrf(h, [r], word_order=2).score
# ------------------------------------------------------------------ classifiers
def train_classifier(base, seed):
    ctok = AutoTokenizer.from_pretrained(base)
    cmod = AutoModelForSequenceClassification.from_pretrained(base, num_labels=len(LEVELS)).to(dev)
    seed_all(seed)
    opt = torch.optim.AdamW(cmod.parameters(), lr=5e-5)
    X, y = tr["javanese"].tolist(), tr["label"].tolist()
    for _ in range(4):
        cmod.train(); order = list(range(len(X))); random.shuffle(order)
        for i in range(0, len(order), 32):
            b = order[i:i + 32]
            enc = ctok([X[j] for j in b], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(dev)
            loss = cmod(**enc, labels=torch.tensor([y[j] for j in b], device=dev)).loss
            opt.zero_grad(); loss.backward(); opt.step()
    cmod.eval()

    def logprobs(sents):
        out = []
        for i in range(0, len(sents), 64):
            enc = ctok(sents[i:i + 64], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(dev)
            with torch.no_grad():
                out.append(F.log_softmax(cmod(**enc).logits.float(), -1).cpu())
        return torch.cat(out).numpy()

    info = {"base": base}
    for n, d in [("valid", va), ("test", te)]:
        p = logprobs(d["javanese"].tolist()).argmax(-1); y_ = d["label"].values
        info[f"acc_{n}"] = round(float((p == y_).mean()), 4)
        info[f"per_class_acc_{n}"] = {l: round(float((p[y_ == i] == i).mean()), 4) for i, l in enumerate(LEVELS)}
    log("classifier", info)
    return logprobs, ctok, cmod, info


judge_lp, _, _, judge_info = train_classifier("w11wo/javanese-distilbert-small", SEED)
classify = lambda s: judge_lp(s).argmax(-1).tolist()
# reranker tersimpan (bukan dilatih ulang) supaya rerank identik dengan model final
rr_tok = AutoTokenizer.from_pretrained(f"{SRC}/reranker")
rr_mod = AutoModelForSequenceClassification.from_pretrained(f"{SRC}/reranker").to(dev).eval()
def rr_lp(sents):
    out = []
    for i in range(0, len(sents), 64):
        enc = rr_tok(sents[i:i + 64], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(dev)
        with torch.no_grad():
            out.append(F.log_softmax(rr_mod(**enc).logits.float(), -1).cpu())
    return torch.cat(out).numpy()

cfg = json.load(open(f"{SRC}/demo_config.json"))
tok = AutoTokenizer.from_pretrained(SRC, src_lang=cfg["src_lang"], tgt_lang=cfg["tgt_lang"])
model = AutoModelForSeq2SeqLM.from_pretrained(SRC).float().to(dev).eval()
bos = tok.get_lang_id(cfg["tgt_lang"])
log("config", cfg["variant"], cfg["decode"], cfg.get("rerank_lambda"))
def translate(tok, model, bos, srcs, beams=4, bs=48):
    model.eval(); out = [None] * len(srcs)
    order = sorted(range(len(srcs)), key=lambda i: len(srcs[i]))
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        enc = tok([srcs[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            g = model.generate(**enc, forced_bos_token_id=bos, num_beams=beams, max_new_tokens=MAXLEN)
        for j, t in zip(idx, tok.batch_decode(g, skip_special_tokens=True)):
            out[j] = t
    return out


def seq_scores(tok, model, srcs, cands, chunk=16):
    """Rata-rata log-prob token kandidat (teacher forcing), dicicil supaya logits 128k-vocab muat."""
    out = []
    for i in range(0, len(srcs), chunk):
        enc = tok(srcs[i:i + chunk], text_target=cands[i:i + chunk], return_tensors="pt",
                  padding=True, truncation=True, max_length=MAXLEN).to(dev)
        labels = enc.pop("labels"); labels[labels == tok.pad_token_id] = -100
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            logits = model(**enc, labels=labels).logits
        nll = F.cross_entropy(logits.float().transpose(1, 2), labels, ignore_index=-100, reduction="none")
        m = (labels != -100).float()
        out += (-(nll * m).sum(1) / m.sum(1).clamp(min=1)).cpu().tolist()
        del logits, nll
    return np.array(out)


def nbest(tok, model, bos, srcs, k=NBEST, bs=8):
    """k kandidat (beam, tanpa output_scores supaya hemat memori) + skor log-prob ternormalisasi panjang."""
    model.eval(); out = [None] * len(srcs)
    order = sorted(range(len(srcs)), key=lambda i: len(srcs[i]))
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        enc = tok([srcs[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            g = model.generate(**enc, forced_bos_token_id=bos, num_beams=k, num_return_sequences=k, max_new_tokens=MAXLEN)
        txt = tok.batch_decode(g, skip_special_tokens=True)
        sc = seq_scores(tok, model, [srcs[j] for j in idx for _ in range(k)], txt)
        for n, j in enumerate(idx):
            out[j] = (txt[n * k:(n + 1) * k], sc[n * k:(n + 1) * k])
    torch.cuda.empty_cache()
    return out


def rerank(nb, levels, lam):
    """Pilih kandidat dengan skor model + lam * log P_reranker(tingkat diminta)."""
    flat = [t for c, _ in nb for t in c]
    lp = rr_lp(flat); res = []; p = 0
    for (c, s), l in zip(nb, levels):
        k = len(c); tot = s + lam * lp[p:p + k, LID[l]]; p += k
        res.append(c[int(np.argmax(tot))])
    return res


def ctrl_acc(hyps, levels):
    p = np.array(classify(hyps)); y = np.array([LID[l] for l in levels])
    return float((p == y).mean()), {l: round(float((p[y == i] == i).mean()), 4) for i, l in enumerate(LEVELS)}


def valid_score(h):
    c = chrf(h, va["javanese"].tolist()); a, alv = ctrl_acc(h, va["level"].tolist())
    return c + CTRL_W * a, round(c, 2), round(a, 4), alv



def metrik(h, d):
    r = {}
    for lv in LEVELS + ["all"]:
        m = (d["level"] == lv).values if lv != "all" else np.ones(len(d), bool)
        hh, rr = [x for x, k in zip(h, m) if k], d.loc[m, "javanese"].tolist()
        r[lv] = {"n": len(rr), "chrF++": round(chrf(hh, rr), 2), "BLEU": round(bleu(hh, rr), 2)}
    return r


hasil = {"judge": judge_info, "valid": {}, "test": {}, "gerbang": {}}
# ---- valid
va_src = [tag_src(s, l) for s, l in zip(va["indonesian"], va["level"])]
V = {"beam4": translate(tok, model, bos, va_src, 4), "beam8": translate(tok, model, bos, va_src, 8)}
va_nb = nbest(tok, model, bos, va_src)
V["nbest8_top1"] = [c[0] for c, _ in va_nb]
V["rerank1.0"] = rerank(va_nb, va["level"].tolist(), LAM)
for k, h in V.items():
    sc, c, a, alv = valid_score(h)
    hasil["valid"][k] = {"score": round(sc, 2), "chrF++": c, "ctrl": a, "ctrl_lv": alv, "per_tingkat": metrik(h, va)}
    log("valid", k, hasil["valid"][k]["score"], c, a, alv)
pd.DataFrame({"index": va["index"], "level": va["level"], "javanese": va["javanese"], **V}).to_csv(f"{OUT}/pred_valid.csv", index=False)

# ---- test (baris test) + set kontrol (setiap kalimat unik x 3 tingkat), seperti evaluate() di kernel asal
te_src = [tag_src(s, l) for s, l in zip(te["indonesian"], te["level"])]
u = sorted(te["indonesian"].unique()); req = [(s, l) for s in u for l in LEVELS]
c_src = [tag_src(s, l) for s, l in req]
T = {"beam4": translate(tok, model, bos, te_src, 4), "beam8": translate(tok, model, bos, te_src, 8)}
C = {"beam4": translate(tok, model, bos, c_src, 4), "beam8": translate(tok, model, bos, c_src, 8)}
T["rerank1.0"] = rerank(nbest(tok, model, bos, te_src), te["level"].tolist(), LAM)
C["rerank1.0"] = rerank(nbest(tok, model, bos, c_src), [l for _, l in req], LAM)
for k in T:
    p = classify(C[k]); y = [LID[l] for _, l in req]
    hasil["test"][k] = {"metrik": metrik(T[k], te), "ctrl_kernel_judge": round(float(np.mean([a == b for a, b in zip(p, y)])), 4)}
    log("test", k, hasil["test"][k])
pt = te.copy()
for k in T: pt[k] = T[k]
pt.to_csv(f"{OUT}/pred_test.csv", index=False)
pc = pd.DataFrame({"indonesian": [s for s, _ in req], "requested": [l for _, l in req], **C})
pc.to_csv(f"{OUT}/control_test.csv", index=False)

# ---- gerbang reproduksi terhadap prediksi tersimpan kernel asal
lolos = True
for k, f in [("beam4", "pred_m2m_base_beam4.csv"), ("rerank1.0", "pred_m2m_base_rerank1.0.csv")]:
    lama = pd.read_csv(glob.glob(f"{KOUT}/**/{f}", recursive=True)[0])["hyp"].fillna("").tolist()
    ident = float(np.mean([a == b for a, b in zip(T[k], lama)]))
    c_lama = round(chrf(lama, te["javanese"].tolist()), 2); c_baru = hasil["test"][k]["metrik"]["all"]["chrF++"]
    ok = ident >= 0.95 and abs(c_baru - c_lama) <= 0.3
    lolos &= ok
    hasil["gerbang"][k] = {"identik": round(ident, 4), "chrF++_tersimpan": c_lama, "chrF++_ulang": c_baru, "lolos": ok}
    log("gerbang", k, hasil["gerbang"][k])
hasil["gerbang"]["lolos"] = bool(lolos)
hasil["nbest8_top1_sama_dengan_beam8_valid"] = round(float(np.mean([a == b for a, b in zip(V["beam8"], V["nbest8_top1"])])), 4)
json.dump(hasil, open(f"{OUT}/hasil_beam8.json", "w"), indent=1, ensure_ascii=False)
log("GERBANG", "LOLOS" if lolos else "GAGAL"); log("SELESAI")
