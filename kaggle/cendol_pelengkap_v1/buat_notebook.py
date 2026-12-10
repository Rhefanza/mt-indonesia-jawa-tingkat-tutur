"""Membuat cendol_pelengkap_v1.ipynb dari kode final_cendol_v2: (A) Cendol Jawa -> Indonesia, (B) learning curve Cendol (valid saja). Jalankan dari root repo."""
import json
S = json.load(open("kaggle/final_cendol_v2/final_cendol_v2.ipynb", encoding="utf-8"))
code = "".join(S["cells"][1]["source"])

def ganti(a, b, n=1):
    global code
    assert code.count(a) == n, (code.count(a), a[:80]); code = code.replace(a, b)

def potong(awal, akhir, isi):
    global code
    assert code.count(awal) == 1 and code.count(akhir) == 1, (awal, akhir)
    i, j = code.index(awal), code.index(akhir); assert i < j
    code = code[:i] + isi + code[j:]

potong('# ------------------------------------------------------------------ data tambahan', '# ------------------------------------------------------------------ MT\n', '')
# reranker model final (weights yang sama), bukan dilatih ulang
potong('try:\n    rr_lp, rr_tok', 'MARK = {"ngoko"', '''RR = os.path.dirname(glob.glob("/kaggle/input/**/model/reranker/config.json", recursive=True)[0])
_rt = AutoTokenizer.from_pretrained(RR); _rm = AutoModelForSequenceClassification.from_pretrained(RR).to(dev).float().eval()
def rr_lp(sents):
    out = []
    for i in range(0, len(sents), 64):
        enc = _rt(sents[i:i + 64], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(dev)
        with torch.no_grad(): out.append(F.log_softmax(_rm(**enc).logits.float(), -1).cpu())
    return torch.cat(out).numpy()
''')
potong('    if flags.get("aug"):', '    log(name, "pairs ID->JV"', '')
ganti('NBEST, LAMS = 16, [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]', 'NBEST, LAMS = 16, [0.5]')
# learning curve: hanya valid, beam 4 dan rerank lambda 0,5 (nilai model final, tidak dipilih ulang)
potong('    best_dec = max(dec,', '    res = {"variant"', '''    vh = va.copy(); vh["beam4"] = va_b4; vh["rerank0.5"] = rerank(va_nb, va["level"].tolist(), 0.5)
    vh.to_csv(f"{OUT}/pred_valid_{name}.csv", index=False)
''')
ganti('           "best_decode": best_dec, "test": results, "memori": dict(MEM)}', '           "memori": dict(MEM)}')
potong('    mdir = f"{OUT}/model"', '    del model; torch.cuda.empty_cache()\n    return res', '')
code = code[:code.index('summary = {"levels"')] + '''
# ---------------------------------------------------------------- (A) Jawa -> Indonesia
P_BALIK = "Terjemahkan dari bahasa Jawa ke bahasa Indonesia: "


def balik():
    """Cendol jv->id: lr, label smoothing, epoch, batch, seed = model final. Checkpoint = chrF++ greedy valid. Test beam 5, sekali."""
    global USE_AMP
    USE_AMP = False; seed_all(SEED); mic = 8
    tok = AutoTokenizer.from_pretrained(CFG["cendol"][0]); model = AutoModelForSeq2SeqLM.from_pretrained(CFG["cendol"][0]).float().to(dev)
    src = lambda d: [P_BALIK + s for s in d["javanese"]]
    tabel = lambda d, h: {l: {"n": int(m.sum()), "chrF++": round(chrf([x for x, k in zip(h, m) if k], d.loc[m, "indonesian"].tolist()), 2),
                              "BLEU": round(bleu([x for x, k in zip(h, m) if k], d.loc[m, "indonesian"].tolist()), 2)}
                          for l in ["all"] + LEVELS for m in [(d["level"] == l) if l != "all" else d["level"].notna()]}
    z = {"valid": translate(tok, model, None, src(va), 5, 16), "test": translate(tok, model, None, src(te), 5, 16)}
    pairs = list(zip(src(tr), tr["indonesian"])); pairs = list(dict.fromkeys(pairs))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    steps = EPOCHS * ((len(pairs) + BS - 1) // BS); sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    best, state, hist = -1, None, []
    for ep in range(1, EPOCHS + 1):
        model.gradient_checkpointing_enable(); model.config.use_cache = False; model.train(); random.shuffle(pairs); tot = 0.0
        for i in range(0, len(pairs), BS):
            b = pairs[i:i + BS]
            enc = tok([s for s, _ in b], text_target=[t for _, t in b], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(dev)
            lab = enc.pop("labels"); lab[lab == tok.pad_token_id] = -100; nt = (lab != -100).sum()
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(b), mic):
                lb = lab[j:j + mic]
                lg = model(**{k: v[j:j + mic] for k, v in enc.items()}, decoder_input_ids=model._shift_right(lb)).logits
                l = F.cross_entropy(lg.float().view(-1, lg.size(-1)), lb.reshape(-1), ignore_index=-100, label_smoothing=0.1, reduction="sum") / nt
                l.backward(); tot += l.item() * len(b); del lg, l
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        assert np.isfinite(tot), "loss tidak finite"
        c = chrf(translate(tok, model, None, src(va), 1), va["indonesian"].tolist())
        hist.append({"epoch": ep, "train_loss": round(tot / len(pairs), 4), "valid_chrF++": round(c, 2)}); log("balik", hist[-1])
        if c > best: best = c; state = {k: x.detach().to("cpu", copy=True) for k, x in model.state_dict().items()}
    model.load_state_dict(state); model.gradient_checkpointing_disable(); model.config.use_cache = True
    del state, opt, sched; import gc; gc.collect(); torch.cuda.empty_cache()
    res = {"arah": "jv->id", "n_pairs": len(pairs), "history": hist, "best_epoch": max(hist, key=lambda h: h["valid_chrF++"])["epoch"], "beams": 5}
    for n, d in [("valid", va), ("test", te)]:
        h = translate(tok, model, None, src(d), 5, 16)
        res[n] = {"zeroshot": tabel(d, z[n]), "finetuned": tabel(d, h)}
        p = d[["index", "group", "level", "javanese", "indonesian"]].copy(); p["hyp_zeroshot"] = z[n]; p["hyp"] = h
        p.to_csv(f"{OUT}/pred_balik_{n}.csv", index=False)
    json.dump(res, open(f"{OUT}/metrics_balik.json", "w"), indent=1); log("balik", res["valid"], res["test"])
    model.save_pretrained(f"{OUT}/model_balik"); tok.save_pretrained(f"{OUT}/model_balik")
    del model; gc.collect(); torch.cuda.empty_cache()


def aman(nama, f):
    try:
        return f()
    except Exception as e:
        import traceback, gc; traceback.print_exc(); gc.collect(); torch.cuda.empty_cache(); log("GAGAL", nama, repr(e)); return {"error": repr(e)}


aman("balik", balik)
# ---------------------------------------------------------------- (B) learning curve, subset sama dengan learning_curve_v2
TR, RAW, LC = tr, tr_raw, {"judge": judge_info, "runs": {}}
g_all = sorted(TR["group"].unique()); g_ka = sorted(TR.loc[TR["level"] == "krama_alus", "group"].unique())
g_no = [g for g in g_all if g not in set(g_ka)]
for ss in [0, 1]:
    for frac in [0.25, 0.5, 0.75]:
        rng = random.Random(ss); pk, pn = g_ka[:], g_no[:]; rng.shuffle(pk); rng.shuffle(pn)
        keep = set(pk[:round(frac * len(pk))]) | set(pn[:round(frac * len(pn))])
        tr, tr_raw = TR[TR["group"].isin(keep)].reset_index(drop=True), RAW[RAW["group"].isin(keep)]
        nm = f"lc_f{int(frac * 100):03d}_s{ss}"
        LC["runs"][nm] = aman(nm, lambda: run(nm, VARIANTS["B_os5_ls"])) | {"frac": frac, "sub_seed": ss, "n_kalimat": len(tr), "n_grup": len(keep)}
        json.dump(LC, open(f"{OUT}/metrics_lc.json", "w"), indent=1)
log("SELESAI")
'''
md = ("# Run pelengkap Cendol mT5-base\n\n(A) Jawa ke Indonesia: zero-shot dan fine-tuning 15 epoch, hanya data Unggah-Ungguh; checkpoint dipilih di validation set, test dinilai sekali. "
      "(B) Learning curve resep model final dengan 25, 50, dan 75 persen group train (dua subset), hanya validation set; titik 100 persen adalah model final. "
      "Subset group sama dengan learning_curve_v2.")
lin = lambda s: s.splitlines(keepends=True)
S["cells"] = [{"cell_type": "markdown", "metadata": {}, "source": lin(md)},
              {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lin(code)}]
json.dump(S, open("kaggle/cendol_pelengkap_v1/cendol_pelengkap_v1.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
m = json.load(open("kaggle/final_cendol_v2/kernel-metadata.json"))
m.update(id="mdevian/unggah-ungguh-cendol-pelengkap-v1", title="Unggah-Ungguh Cendol Pelengkap V1", code_file="cendol_pelengkap_v1.ipynb",
         kernel_sources=["mdevian/unggah-ungguh-final-cendol-v2"])
json.dump(m, open("kaggle/cendol_pelengkap_v1/kernel-metadata.json", "w"), indent=2)
compile(code, "nb", "exec"); print("ok", len(code.splitlines()))
