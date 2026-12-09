"""Evaluasi test set model Jawa -> Indonesia (output kernel unggah-ungguh-reverse-jv-id-v1).

Sistem: salin input, M2M100-418M zero-shot, base (Unggah-Ungguh saja), semua (Unggah-Ungguh + data eksternal,
dipakai di demo). Beam 5, sama seperti validasi di kernel v1.
Gerbang: chrF++ valid (data lama) model base dan semua harus sama dengan manifest v1 (selisih <= 0,3; weights tersimpan fp16);
jika gagal, test tidak dihitung.
Test dihitung pada dua versi referensi: "baru" (dataset split-v2, sesudah perbaikan typo, dipakai di laporan)
dan "lama" (dataset split, sama dengan data training model).
Bootstrap berpasangan per group (1.000 resample, CI90) untuk selisih chrF++ antarsistem.
"""
import glob, json, os, sys, time, hashlib, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sacrebleu", "sentencepiece"], check=False)
import numpy as np, pandas as pd, torch, sacrebleu, transformers
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

OUT = os.environ.get("OUT", "/kaggle/working")
INP = os.environ.get("INP", "/kaggle/input")
DRY = os.environ.get("DRY") == "1"  # uji logika lokal tanpa model
LEVELS = ["ngoko", "krama", "krama_alus"]
BEAMS, MAXLEN, BS, NBOOT, SEED = 5, 64, 16, 1000, 42
VALID_V1 = {"base": 51.85, "semua": 55.72}  # manifest kernel reverse-jv-id-v1, beam 5
dev = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def split_path(name, baru):
    """Dataset split-v2 = referensi baru; dataset split (tanpa -v2) = referensi lama."""
    c = [p for p in glob.glob(f"{INP}/**/{name}.csv", recursive=True) if "/output" not in p and "model_" not in p]
    c = [p for p in c if ("split-v2" in p) == baru]
    assert len(c) == 1, (name, baru, c)
    return c[0]


def load(name, baru):
    d = pd.read_csv(split_path(name, baru))
    return d[d["level"].isin(LEVELS)].reset_index(drop=True)


def chrf(h, r): return sacrebleu.corpus_chrf(h, [r], word_order=2).score
def bleu(h, r): return sacrebleu.corpus_bleu(h, [r]).score


def metrik(df, h):
    res = {}
    for lv in ["all"] + LEVELS:
        ix = [i for i, l in enumerate(df["level"]) if lv in ("all", l)]
        a, r = [h[i] for i in ix], [df["indonesian"].iloc[i] for i in ix]
        res[lv] = {"n": len(a), "chrF++": round(chrf(a, r), 2), "BLEU": round(bleu(a, r), 2)}
    return res


def bootstrap(df, ha, hb):
    """Selisih chrF++ (a - b), resample group dengan pengembalian."""
    rng = np.random.default_rng(SEED)
    groups = df["group"].to_numpy(); ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    ref = df["indonesian"].tolist()
    d0 = chrf(ha, ref) - chrf(hb, ref); ds = []
    for _ in range(NBOOT):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug), replace=True)])
        r = [ref[i] for i in ii]
        ds.append(chrf([ha[i] for i in ii], r) - chrf([hb[i] for i in ii], r))
    lo, hi = np.percentile(ds, [5, 95])
    return {"selisih": round(d0, 2), "ci90": [round(lo, 2), round(hi, 2)], "signifikan": bool(lo > 0 or hi < 0)}


def translator(path):
    if DRY:
        return lambda srcs: [s[::-1] if path == "zeroshot" else s for s in srcs]
    tok = AutoTokenizer.from_pretrained(path, src_lang="jv", tgt_lang="id")
    model = AutoModelForSeq2SeqLM.from_pretrained(path).float().to(dev).eval()
    bos = tok.get_lang_id("id")

    def run(srcs):
        out = [None] * len(srcs); order = sorted(range(len(srcs)), key=lambda i: len(srcs[i]))
        for i in range(0, len(order), BS):
            ix = order[i:i + BS]
            enc = tok([srcs[j] for j in ix], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                g = model.generate(**enc, forced_bos_token_id=bos, num_beams=BEAMS, max_new_tokens=MAXLEN)
            for j, t in zip(ix, tok.batch_decode(g, skip_special_tokens=True)):
                out[j] = t
        return out
    return run


va_lama = load("valid", False)
te = {"baru": load("test", True), "lama": load("test", False)}
assert len(va_lama) == 175 and all(len(d) == 176 for d in te.values())
assert (te["baru"]["index"].values == te["lama"]["index"].values).all(), "urutan test lama/baru berbeda"
MAN = {"protokol": "evaluasi test reverse jv-id v1", "beams": BEAMS, "nboot": NBOOT, "device": dev,
       "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "sacrebleu": sacrebleu.__version__},
       "inputs": {f"test_{k}": sha(split_path("test", k == "baru")) for k in te} | {"valid_lama": sha(split_path("valid", False))},
       "beda_test_lama_baru": {c: int((te["baru"][c] != te["lama"][c]).sum()) for c in ["javanese", "indonesian"]}}
simpan = lambda: json.dump(MAN, open(f"{OUT}/hasil_test.json", "w"), indent=1, ensure_ascii=False)
log("data ok", MAN["beda_test_lama_baru"])

model_dir = {}
for arm in ["base", "semua"]:
    c = glob.glob(f"{INP}/**/model_{arm}/config.json", recursive=True)
    model_dir[arm] = os.path.dirname(c[0]) if c else ("dry" if DRY else None)
    assert model_dir[arm], f"model_{arm} tidak ditemukan"
model_dir["zeroshot"] = "zeroshot" if DRY else "facebook/m2m100_418M"

# Gerbang reproduksi di valid lama
MAN["gerbang"] = {}
hyp = {}
for arm in ["base", "semua", "zeroshot"]:
    tr_ = translator(model_dir[arm])
    if arm in VALID_V1:
        v = chrf(tr_(va_lama["javanese"].tolist()), va_lama["indonesian"].tolist())
        MAN["gerbang"][arm] = {"valid_chrF++": round(v, 2), "manifest_v1": VALID_V1[arm],
                               "lolos": DRY or abs(v - VALID_V1[arm]) <= 0.3}
        log("gerbang", arm, MAN["gerbang"][arm]); simpan()
    for k, d in te.items():
        hyp[(arm, k)] = tr_(d["javanese"].tolist())
    del tr_; torch.cuda.empty_cache() if dev == "cuda" else None

MAN["gerbang_lolos"] = all(g["lolos"] for g in MAN["gerbang"].values())
if not MAN["gerbang_lolos"]:
    simpan(); log("GERBANG GAGAL: test tidak dilaporkan"); raise SystemExit(0)

MAN["test"], MAN["bootstrap"] = {}, {}
for k, d in te.items():
    hyp[("salin", k)] = d["javanese"].tolist()
    MAN["test"][k] = {s: metrik(d, hyp[(s, k)]) for s in ["salin", "zeroshot", "base", "semua"]}
    MAN["bootstrap"][k] = {"semua_vs_base": bootstrap(d, hyp[("semua", k)], hyp[("base", k)]),
                           "semua_vs_zeroshot": bootstrap(d, hyp[("semua", k)], hyp[("zeroshot", k)])}
    p = d[["index", "group", "level", "javanese", "indonesian"]].copy()
    for s in ["zeroshot", "base", "semua"]:
        p[f"hyp_{s}"] = hyp[(s, k)]
    p.to_csv(f"{OUT}/pred_test_{k}.csv", index=False)
MAN["elapsed_s"] = round(time.time() - T0); simpan()
print(json.dumps({"test": MAN["test"], "bootstrap": MAN["bootstrap"]}, indent=1)); log("SELESAI")
