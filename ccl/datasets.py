"""Construction of the train / val / test datasets of one run, shared by ccl.train and ccl.export_data.

No torch dependency (numpy is needed only for --task eq). Every dataset is a deterministic function of the
run arguments: there is no stored training data. Seeds:
  train  10_000 + seed      val  55_555      test  99_999      fixed-length test (group)  77_777
  novel top statements (chain, --gen_test)  31_337
  generator of the source (macro / chain)   --src_seed
  T-eq word pools: train 11, val 22, test 33 (cached in --cache_dir)
Because samples are drawn one after another from a single random stream, the training set for a smaller
n_train is the prefix of the training set for a larger n_train (all tasks except eq, which draws balanced
positive / negative pairs).
"""
from __future__ import annotations

from .data import (SEP, MacroSource, build_eq_dataset, build_group_dataset, build_macro_dataset,
                   eq_pool, group_vocab, macro_vocab, ChainSource, chain_vocab, build_chain_dataset,
                   chain_examples)
from .groups import get_group


def eq_one_side(ds):
    """T-eq control: keep only the FIRST word of each pair (BOS u SEP ans EOS). Above-chance accuracy
    measures how much the label leaks through the marginal distribution of single words."""
    out = []
    for t, _ in ds:
        s1 = t.index(SEP)
        toks = t[:s1 + 1] + t[-2:]
        out.append((toks, [0] * (len(toks) - 3) + [1, 1, 0]))
    return out


def build_data(a):
    """a: argparse.Namespace with the data arguments of ccl.train.
    Returns dict(train, val, test, extra_tests, vocab, meta, entropy_bits_per_seq, G)."""
    meta = {}
    G = None
    if a.task == "group":
        G = get_group(a.group)
        vocab = group_vocab()
        tg = a.target
        pos = bool(getattr(a, "positive", 0))   # words over the generators only (positive monoid)
        train = build_group_dataset(G, a.n_train, a.L, 10_000 + a.seed, vocab, bool(a.fixed_length), tg, pos)
        val = build_group_dataset(G, a.n_val, a.L, 55_555, vocab, bool(a.fixed_length), tg, pos)
        test = build_group_dataset(G, a.n_test, a.L, 99_999, vocab, bool(a.fixed_length), tg, pos)
        # extra test set: words of length exactly L (the hardest, least-overlapping slice)
        extra_tests = {"fixedL": build_group_dataset(G, a.n_test, a.L, 77_777, vocab, True, tg, pos)}
        meta.update(group=G.name, growth=G.growth, degree=G.degree, n_gens=G.n_gens, target=tg)
        if pos:
            meta["positive"] = 1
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
    return dict(train=train, val=val, test=test, extra_tests=extra_tests, vocab=vocab, meta=meta,
                entropy_bits_per_seq=entropy_bits_per_seq, G=G)
