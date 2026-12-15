"""Train one configuration and write a JSON result.

Example:
  python -m ccl.train --task group --group UT3 --n_train 4096 --steps 3000 --out runs/x.json
  python -m ccl.train --task macro --D 2 --flat 0 --n_train 4096 --out runs/y.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from .data import (PAD, SEP, MacroSource, build_eq_dataset, build_group_dataset, build_macro_dataset,
                   eq_pool, group_vocab, macro_vocab, ChainSource, chain_vocab, build_chain_dataset,
                   chain_examples)
from .groups import get_group
from .model import GPT, LSTMLM

LN2 = math.log(2)


def collate(batch, device):
    T = max(len(t) for t, _ in batch)
    toks = torch.full((len(batch), T), PAD, dtype=torch.long)
    mask = torch.zeros((len(batch), T), dtype=torch.float)
    for i, (t, m) in enumerate(batch):
        toks[i, :len(t)] = torch.tensor(t)
        mask[i, :len(m)] = torch.tensor(m, dtype=torch.float)
    return toks.to(device), mask.to(device)


def seq_losses(model, toks, mask):
    """Per-sequence summed NLL (nats) over scored positions, and exact-match flags."""
    logits = model(toks[:, :-1], pad_mask=(toks[:, :-1] == PAD))
    tgt = toks[:, 1:]
    m = mask[:, :-1]
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none").view_as(m)
    seq_nll = (nll * m).sum(1)
    correct = ((logits.argmax(-1) == tgt) | (m == 0)).all(1)  # teacher-forced == greedy exact match
    return seq_nll, correct, m.sum(1)


@torch.no_grad()
def evaluate(model, data, device, bs=512):
    model.eval()
    tot_nll, tot_ok, tot_tok, n = 0.0, 0, 0.0, 0
    for i in range(0, len(data), bs):
        toks, mask = collate(data[i:i + bs], device)
        s, c, k = seq_losses(model, toks, mask)
        tot_nll += s.sum().item()
        tot_ok += c.sum().item()
        tot_tok += k.sum().item()
        n += len(s)
    model.train()
    return {"nll_bits_per_seq": tot_nll / n / LN2, "nll_bits_per_tok": tot_nll / tot_tok / LN2,
            "exact": tot_ok / n}


@torch.no_grad()
def field_exact(model, data, device, sep_id, n_fields=10, bs=512):
    sep = torch.tensor(sep_id if isinstance(sep_id, (list, tuple)) else [sep_id], device=device)
    """Exact match per output field (fields of the normal form separated by `sep_id`, e.g. ','),
    e.g. for UT3 fields are the (0,1), (0,2) [central], (1,2) matrix entries."""
    model.eval()
    ok = torch.zeros(n_fields)
    cnt = torch.zeros(n_fields)
    for i in range(0, len(data), bs):
        toks, mask = collate(data[i:i + bs], device)
        logits = model(toks[:, :-1], pad_mask=(toks[:, :-1] == PAD))
        tgt, m = toks[:, 1:], mask[:, :-1]
        right = (logits.argmax(-1) == tgt)
        # field index of each target token = number of separators among earlier target tokens
        is_sep = (torch.isin(tgt, sep) & (m > 0)).long()
        fid = (torch.cumsum(is_sep, 1) - is_sep).clamp(max=n_fields - 1)
        for f in range(n_fields):
            sel = (fid == f) & (m > 0)
            has = sel.any(1)
            good = (right | ~sel).all(1)
            ok[f] += (good & has).sum().item()
            cnt[f] += has.sum().item()
    model.train()
    return [round((ok[f] / cnt[f]).item(), 5) for f in range(n_fields) if cnt[f] > 0]


@torch.no_grad()
def gen_eval(model, data, G, target, vocab, device, bs=512):
    """Free-running (greedy) evaluation of T-nf outputs on `data` (no teacher forcing).

    Returns exact match of the whole output, the accuracy of the top-weight coordinate
    (overall and on examples whose top coordinate is nonzero), and per-field accuracy,
    all from the model's own generated output."""
    from .data import EOS
    model.eval()
    itos = vocab.itos
    nf_top = G.idx.index((0, G.n - 1)) if target == "nf" and hasattr(G, "idx") else None

    def fields(tok_ids):
        s = "".join(itos[t] for t in tok_ids).replace("|", ",")
        return s.split(",")

    def top_of(fs):
        if not fs:
            return None
        if target == "topfirst":
            return fs[0]
        return fs[nf_top] if (nf_top is not None and len(fs) > nf_top) else (fs[-1] if nf_top is None else None)

    by_len = {}
    for t, m in data:
        p = m.index(1) + 1                     # first target token position
        gold = t[p:]
        gold = gold[:gold.index(EOS)] if EOS in gold else gold
        by_len.setdefault(p, []).append((t[:p], gold))
    n = ok_exact = ok_top = n_nz = ok_top_nz = 0
    fok, fcnt = {}, {}
    for p, items in by_len.items():
        for i in range(0, len(items), bs):
            chunk = items[i:i + bs]
            src = torch.tensor([c[0] for c in chunk], device=device)
            max_new = max(len(c[1]) for c in chunk) + 4
            out = src
            for _ in range(max_new):
                if out.size(1) >= model.max_len:
                    break
                nxt = model(out)[:, -1].argmax(-1, keepdim=True)
                out = torch.cat([out, nxt], 1)
            gen = out[:, p:].tolist()
            for (s_, gold), g in zip(chunk, gen):
                g = g[:g.index(EOS)] if EOS in g else g
                n += 1
                ok_exact += int(g == gold)
                fg, fp = fields(gold), fields(g)
                tg, tp = top_of(fg), top_of(fp)
                ok_top += int(tp is not None and tp == tg)
                if tg is not None and tg != "0":
                    n_nz += 1
                    ok_top_nz += int(tp == tg)
                for j, v in enumerate(fg):
                    fcnt[j] = fcnt.get(j, 0) + 1
                    fok[j] = fok.get(j, 0) + int(j < len(fp) and fp[j] == v)
    model.train()
    return {"exact": ok_exact / n, "top_acc": ok_top / n, "n": n, "n_top_nonzero": n_nz,
            "top_acc_nonzero": (ok_top_nz / n_nz) if n_nz else None,
            "field_acc": [round(fok[j] / fcnt[j], 5) for j in sorted(fcnt)]}


def eq_one_side(ds):
    """T-eq control: keep only the FIRST word of each pair (BOS u SEP ans EOS). Above-chance accuracy
    measures how much the label leaks through the marginal distribution of single words."""
    out = []
    for t, _ in ds:
        s1 = t.index(SEP)
        toks = t[:s1 + 1] + t[-2:]
        out.append((toks, [0] * (len(toks) - 3) + [1, 1, 0]))
    return out


@torch.no_grad()
def eq_pipe_eval(model, G, pairs, evq, gv, device, bs=512):
    """Decide T-eq pairs with a T-nf model: generate the normal form of each word greedily and answer
    'yes' iff the two generated normal forms coincide. `pairs` is a T-eq dataset (eq vocabulary evq);
    the T-nf model uses the group vocabulary gv. Same evaluation pairs as the direct T-eq test."""
    from .data import EOS, BOS
    model.eval()
    yes = evq.stoi["yes"]
    words, labels = [], []
    for t, _ in pairs:
        s1 = t.index(SEP); s2 = t.index(SEP, s1 + 1)
        words += [[evq.itos[i] for i in t[1:s1]], [evq.itos[i] for i in t[s1 + 1:s2]]]
        labels.append(t[s2 + 1] == yes)
    srcs = [[BOS] + [gv.stoi[s] for s in w] + [SEP] for w in words]
    gens = [None] * len(srcs)
    by_len = {}
    for k, s in enumerate(srcs):
        by_len.setdefault(len(s), []).append(k)
    for p, ks in by_len.items():
        for i in range(0, len(ks), bs):
            chunk = ks[i:i + bs]
            out = torch.tensor([srcs[k] for k in chunk], device=device)
            while out.size(1) < model.max_len:
                nxt = model(out)[:, -1].argmax(-1, keepdim=True)
                out = torch.cat([out, nxt], 1)
                if bool((out[:, p:] == EOS).any(1).all()):
                    break
            for k, g in zip(chunk, out[:, p:].tolist()):
                gens[k] = tuple(g[:g.index(EOS)] if EOS in g else g)

    def widx(w):  # token string -> generator index (x{i} -> 2i, X{i} -> 2i+1)
        return [2 * int(s[1:]) + (1 if s[0] == "X" else 0) for s in w]
    gold = [tuple(gv.encode(G.nf_tokens(G.eval(widx(w))))) for w in words]
    n = len(labels)
    pred = [gens[2 * i] == gens[2 * i + 1] for i in range(n)]
    ok = [p == l for p, l in zip(pred, labels)]
    nf_ok = [g == h for g, h in zip(gens, gold)]
    pos = [i for i in range(n) if labels[i]]
    neg = [i for i in range(n) if not labels[i]]
    model.train()
    return {"acc": sum(ok) / n, "acc_pos": sum(ok[i] for i in pos) / max(1, len(pos)),
            "acc_neg": sum(ok[i] for i in neg) / max(1, len(neg)), "n": n,
            "nf_exact_word": sum(nf_ok) / len(nf_ok),
            "both_nf_exact": sum(nf_ok[2 * i] and nf_ok[2 * i + 1] for i in range(n)) / n}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["group", "macro", "eq", "chain"], required=True)
    p.add_argument("--pool_pairs", type=int, default=1 << 18, help="T-eq: target colliding pairs in train pool")
    p.add_argument("--cache_dir", default="runs/cache")
    p.add_argument("--group", default="Z2")
    p.add_argument("--L", type=int, default=32)
    p.add_argument("--target", default="nf",
                   help="T-nf output variant (UT_n only for non-nf)")
    p.add_argument("--fixed_length", type=int, default=0)
    # macro source
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--K_top", type=int, default=0, help="top-level macros (0 -> K)")
    p.add_argument("--m", type=int, default=3)
    p.add_argument("--D", type=int, default=2)
    p.add_argument("--zipf", type=float, default=1.0)
    p.add_argument("--n_top", type=int, default=8)
    p.add_argument("--flat", type=int, default=0)
    p.add_argument("--b", type=int, default=5, help="chain: body slots per macro")
    p.add_argument("--deep", type=int, default=2, help="chain: references to the level below per body")
    p.add_argument("--reuse_s", type=float, default=1.25, help="chain: Zipf exponent of child reuse")
    p.add_argument("--gen_test", type=int, default=0, help="chain: number of novel top macros for the generalisation test")
    p.add_argument("--n_sub", type=int, default=1, help="chain: pool size of argument substitutions (1 = verbatim)")
    p.add_argument("--regime", default="top", choices=["top", "all", "flat"], help="chain: training regime")
    p.add_argument("--src_seed", type=int, default=0)
    # training
    p.add_argument("--n_train", type=int, default=4096)
    p.add_argument("--n_test", type=int, default=2048)
    p.add_argument("--n_val", type=int, default=1024)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--compile", default="", help="torch.compile mode for the train step, e.g. reduce-overhead")
    p.add_argument("--epochs", type=float, default=0, help="if >0: steps = clip(epochs*N/bs, min_steps, steps)")
    p.add_argument("--min_steps", type=int, default=5000)
    p.add_argument("--patience", type=int, default=0, help="early stop after this many evals w/o val-exact gain (0=off)")
    p.add_argument("--arch", default="gpt", choices=["gpt", "lstm"])
    p.add_argument("--dump_preds", type=int, default=0, help="save per-example test correctness of the best checkpoint")
    p.add_argument("--save_model", default="", help="path to save the best-checkpoint state_dict")
    p.add_argument("--gen_eval", type=int, default=0,
                   help="group: free-running greedy evaluation of the best checkpoint on the fixed-length test")
    p.add_argument("--eq_one_side", type=int, default=0,
                   help="eq: control with only the first word of each pair as input (label leakage test)")
    p.add_argument("--eq_pipe_eval", type=int, default=0,
                   help="group: also decide the T-eq test pairs (same pairs as --task eq) by comparing the "
                        "greedily generated normal forms of the two words (best checkpoint)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    ok_targets = {"topfirst", "nf", "center", "center_hint", "abfirst", "byweight", "hint_all", "center_sign", "center_parity", "scratch4"}
    if not (a.target in ok_targets or (a.target.startswith("lay_") and a.target[4:].isdigit())
            or (a.target.startswith("coord_") and len(a.target) == 8 and a.target[6:].isdigit())):
        p.error(f"unknown --target {a.target}")

    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cuda":
        torch.set_float32_matmul_precision("high")  # TF32 tensor cores (fp32 was the H100 bottleneck)
    torch.manual_seed(a.seed)
    random.seed(a.seed)

    meta = {}
    if a.task == "group":
        G = get_group(a.group)
        vocab = group_vocab()
        tg = a.target
        train = build_group_dataset(G, a.n_train, a.L, 10_000 + a.seed, vocab, bool(a.fixed_length), tg)
        val = build_group_dataset(G, a.n_val, a.L, 55_555, vocab, bool(a.fixed_length), tg)
        test = build_group_dataset(G, a.n_test, a.L, 99_999, vocab, bool(a.fixed_length), tg)
        # extra test set: words of length exactly L (the hardest, least-overlapping slice)
        extra_tests = {"fixedL": build_group_dataset(G, a.n_test, a.L, 77_777, vocab, True, tg)}
        meta.update(group=G.name, growth=G.growth, degree=G.degree, n_gens=G.n_gens, target=tg)
        entropy_bits_per_seq = 0.0  # targets are deterministic functions of inputs
    elif a.task == "eq":
        G = get_group(a.group)
        vocab = group_vocab(eq=True)
        ptr = eq_pool(G, a.L, 11, a.pool_pairs, cache_dir=a.cache_dir)
        pva = eq_pool(G, a.L, 22, 1 << 13, cache_dir=a.cache_dir)
        pte = eq_pool(G, a.L, 33, 1 << 13, cache_dir=a.cache_dir)
        train = build_eq_dataset(ptr, a.n_train, 10_000 + a.seed, vocab)
        val = build_eq_dataset(pva, a.n_val, 55_555, vocab)
        test = build_eq_dataset(pte, a.n_test, 99_999, vocab)
        if a.eq_one_side:
            train, val, test = eq_one_side(train), eq_one_side(val), eq_one_side(test)
            meta.update(eq_one_side=1)
        extra_tests = {}
        meta.update(group=G.name, growth=G.growth, degree=G.degree, n_gens=G.n_gens,
                    pool_words=int(len(ptr["key"])), pool_pairs=int(ptr["pairs"]),
                    train_unique_frac=len({tuple(t) for t, _ in train}) / len(train))
        entropy_bits_per_seq = 0.0
    elif a.task == "chain":
        src = ChainSource(k=a.k, K=a.K, K_top=a.K_top or 1024, D=a.D, b=a.b, deep=a.deep, reuse_s=a.reuse_s,
                          zipf_s=a.zipf, regime=a.regime, seed=a.src_seed, n_sub=a.n_sub)
        vocab = chain_vocab(a.k, a.D)
        train = build_chain_dataset(src, a.n_train, 10_000 + a.seed, vocab, True)
        val = build_chain_dataset(src, a.n_val, 55_555, vocab, False)
        test = build_chain_dataset(src, a.n_test, 99_999, vocab, False)
        extra_tests = {}
        if a.gen_test and a.regime != "flat":
            gs, gbits = src.novel_tops(a.gen_test, 31_337)
            extra_tests["gen"] = chain_examples(gs, a.D, vocab)
            meta.update(gen_ref_bits=gbits)
        entropy_bits_per_seq = src.H_sample_bits
        meta.update(H_sample_bits=src.H_sample_bits, U=src.U, D=a.D, K=a.K, K_top=src.K_top, regime=a.regime, n_sub=a.n_sub, deep=a.deep, b=a.b, reuse_s=a.reuse_s,
                    n_train_seqs=len(train), train_tokens=sum(len(t) - 3 for t, _ in train))
    else:
        src = MacroSource(k=a.k, K=a.K, K_top=a.K_top, m=a.m, D=a.D, zipf_s=a.zipf, n_top=a.n_top,
                          flat=int(a.flat), seed=a.src_seed)
        vocab = macro_vocab(a.k)
        train = build_macro_dataset(src, a.n_train, 10_000 + a.seed, vocab)
        val = build_macro_dataset(src, a.n_val, 55_555, vocab)
        extra_tests = {}
        test = build_macro_dataset(src, a.n_test, 99_999, vocab)
        entropy_bits_per_seq = src.H_sample_bits
        meta.update(H_sample_bits=src.H_sample_bits, description_bits=src.description_bits(),
                    flat=a.flat, D=a.D, m=a.m, K=a.K, K_top=src.K_top, k=a.k)

    train_keys = {tuple(t) for t, _ in train}
    meta["test_overlap_frac"] = sum(tuple(t) in train_keys for t, _ in test) / len(test)
    # "novel": test examples whose input never occurs in training (removes memorisation credit)
    novel = [ex for ex in test if tuple(ex[0]) not in train_keys]
    if a.task in ("group", "eq") and novel:
        extra_tests["novel"] = novel
    for name, ds in extra_tests.items():
        meta[f"{name}_n"] = len(ds)
        meta[f"{name}_overlap_frac"] = sum(tuple(t) in train_keys for t, _ in ds) / len(ds)
    max_len = max(len(t) for t, _ in train + test + val + [x for d in extra_tests.values() for x in d]) + 1
    if a.arch == "lstm":
        model = LSTMLM(len(vocab), d=a.d, layers=a.layers, max_len=max_len).to(device)
    else:
        model = GPT(len(vocab), d=a.d, layers=a.layers, heads=a.heads, max_len=max_len).to(device)
    keep_state = bool(a.dump_preds or a.save_model or a.gen_eval or a.eq_pipe_eval)
    best_state = None
    if a.epochs > 0:
        a.steps = int(min(a.steps, max(a.min_steps, a.epochs * a.n_train / a.bs)))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98),
                            fused=(device == "cuda"))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))

    rng = random.Random(a.seed)
    history, best, best_nll = [], None, None
    # pre-tensorize the training set on the device once (padded to the max train length);
    # trailing PADs do not change causal predictions at earlier positions, so this is equivalent
    # to per-batch collation but avoids per-step Python/CPU work.
    train_toks, train_mask = collate(train, device)

    def loss_fn(toks, mask):
        s_, _, k_ = seq_losses(model, toks, mask)
        return s_.sum() / k_.sum()
    step_loss = torch.compile(loss_fn, mode=a.compile) if a.compile else loss_fn
    since_improve = 0
    t0 = time.time()
    for step in range(1, a.steps + 1):
        idx = torch.tensor([rng.randrange(len(train)) for _ in range(a.bs)], device=device)
        toks, mask = train_toks[idx], train_mask[idx]
        loss = step_loss(toks, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(model, test, device)
            ev["excess_bits_per_seq"] = ev["nll_bits_per_seq"] - entropy_bits_per_seq
            v = evaluate(model, val, device)
            ev["val_nll_bits_per_seq"] = v["nll_bits_per_seq"]
            ev["val_exact"] = v["exact"]
            for name, ds in extra_tests.items():
                e = evaluate(model, ds, device)
                ev[f"{name}_exact"] = e["exact"]
                ev[f"{name}_nll_bits_per_seq"] = e["nll_bits_per_seq"]
            if a.task == "group":
                ev["fixedL_field_exact"] = field_exact(model, extra_tests["fixedL"], device,
                                                    [vocab.stoi[","]] + ([vocab.stoi["|"]] if a.target != "nf" else []))
            ev["train_loss_bits_per_tok"] = loss.item() / LN2
            ev["step"] = step
            history.append(ev)
            # model selection on the validation split (not the test set):
            # primary = val exact match (NLL can keep rising from over-confidence while accuracy improves),
            # tie-break = val NLL. The NLL-selected checkpoint is kept as best_nll.
            if best is None or (ev["val_exact"], -ev["val_nll_bits_per_seq"]) > (best["val_exact"], -best["val_nll_bits_per_seq"]):
                since_improve = 0 if (best is None or ev["val_exact"] > best["val_exact"]) else since_improve + 1
                best = dict(ev)
                if keep_state:
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                since_improve += 1
            if best_nll is None or ev["val_nll_bits_per_seq"] < best_nll["val_nll_bits_per_seq"]:
                best_nll = dict(ev)
            if a.patience and step >= a.min_steps and (since_improve >= a.patience or ev["val_exact"] >= 0.999):
                break

    if keep_state and best_state is not None:
        model.load_state_dict(best_state)
        if a.save_model:
            os.makedirs(os.path.dirname(a.save_model) or ".", exist_ok=True)
            torch.save({"state": best_state, "args": vars(a), "vocab": len(vocab), "max_len": max_len}, a.save_model)
        if a.gen_eval and a.task == "group":
            meta["fixedL_gen"] = gen_eval(model, extra_tests["fixedL"], G, a.target, vocab, device)
        if a.eq_pipe_eval and a.task == "group" and a.target == "nf":
            evq = group_vocab(eq=True)
            pte = eq_pool(G, a.L, 33, 1 << 13, cache_dir=a.cache_dir)
            meta["eq_pipe"] = eq_pipe_eval(model, G, build_eq_dataset(pte, a.n_test, 99_999, evq), evq, vocab, device)
        if a.dump_preds:
            flags = []
            with torch.no_grad():
                model.eval()
                for i in range(0, len(test), 512):
                    toks, mask = collate(test[i:i + 512], device)
                    flags += seq_losses(model, toks, mask)[1].int().tolist()
            meta["test_preds"] = {"correct": flags, "tokens": [t for t, _ in test],
                                  "itos": list(vocab.itos)}
    res = {"args": vars(a), "meta": meta, "n_params": model.n_params(), "device": device,
           "seconds": time.time() - t0, "steps_run": step, "best": best, "best_nll": best_nll, "final": history[-1], "history": history}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"out": a.out, "best": best, "sec": round(res["seconds"], 1), "params": res["n_params"]}))


if __name__ == "__main__":
    main()
