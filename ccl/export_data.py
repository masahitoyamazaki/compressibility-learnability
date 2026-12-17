"""Write the datasets of ccl.train runs to disk as human-readable JSONL (see DATA.md).

ccl.train never reads stored data: it regenerates every dataset from the run arguments and fixed seeds
(ccl/datasets.py). This script writes exactly those datasets, using the same code.

  # one dataset, from the same arguments as ccl.train (no torch needed; numpy only for --task eq)
  python -m ccl.export_data one --task group --group UT3 --L 16 --n_train 4096 --seed 0 --out data/ut3_example

  # every dataset used by a set of runs (an index made by `index`), checked against the run JSONs
  python -m ccl.export_data index runs/p[1-9]* > runs_index.jsonl
  python -m ccl.export_data plan  runs_index.jsonl
  python -m ccl.export_data all   runs_index.jsonl --out ~/ccl_data_export --jobs 24

Layout written by `all` (one directory per data configuration, i.e. per set of data arguments):
  <task>/<config>/config.json          data arguments, runs that used it, files, prefix lengths, check results
  <task>/<config>/train_s<seed>.jsonl.gz       training set at the largest n_train used with that seed
                                               (group, macro, chain: smaller n_train = first lines)
  <task>/<config>/train_s<seed>_N<n>.jsonl.gz  eq only: one file per n_train (not a prefix family)
  <task>/<config>/val.jsonl.gz, test.jsonl.gz, test_<extra>.jsonl.gz
Each line: {"input": "...", "output": "..."}; tokens are separated by spaces.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import sys
from types import SimpleNamespace

from .data import BOS, EOS, PAD, SEP
from .datasets import build_data

# defaults of the data arguments of ccl.train (keep in sync with ccl/train.py)
DEFAULTS = dict(task="group", pool_pairs=1 << 18, cache_dir="runs/cache", group="Z2", L=32, target="nf",
                fixed_length=0, k=8, K=16, K_top=0, m=3, D=2, zipf=1.0, n_top=8, flat=0, b=5, deep=2,
                reuse_s=1.25, gen_test=0, n_sub=1, regime="top", src_seed=0, n_train=4096, n_test=2048,
                n_val=1024, seed=0, eq_one_side=0, positive=0)
# the arguments that determine the data, per task (n_train and seed are handled separately)
KEYS = {"group": ["group", "L", "target", "fixed_length", "positive", "n_val", "n_test"],
        "eq": ["group", "L", "pool_pairs", "eq_one_side", "n_val", "n_test"],
        "chain": ["D", "K", "K_top", "k", "b", "deep", "reuse_s", "zipf", "n_sub", "regime", "src_seed",
                  "gen_test", "n_val", "n_test"],
        "macro": ["D", "m", "K", "K_top", "k", "n_top", "zipf", "flat", "src_seed", "n_val", "n_test"]}
CHECK_TOL = 1e-12


def ns(args: dict, **over):
    d = dict(DEFAULTS)
    d.update({k: v for k, v in args.items() if k in DEFAULTS})
    d.update(over)
    return SimpleNamespace(**d)


def data_key(args: dict):
    a = ns(args)
    return (a.task,) + tuple((k, getattr(a, k)) for k in KEYS[a.task])


def config_name(key):
    task, *kv = key
    short = {"fixed_length": "fixL", "pool_pairs": "pool", "eq_one_side": "oneside", "src_seed": "src",
             "reuse_s": "reuse", "gen_test": "gen"}
    return "_".join(f"{short.get(k, k)}{v}" for k, v in kv if k not in ("n_val", "n_test", "positive")
                    or v != DEFAULTS[k])


def render(ex, itos):
    """(tokens, mask) -> {"input", "output"}. mask[i] = 1 means token i+1 is a prediction target."""
    toks, mask = ex
    first = mask.index(1)
    inp = [itos[t] for t in toks[1:first + 1] if t not in (BOS, PAD)]
    if inp and toks[first] == SEP:
        inp = inp[:-1]                       # drop the separator before the answer
    out = [itos[toks[i + 1]] for i in range(first, len(toks) - 1) if mask[i] and toks[i + 1] != EOS]
    return {"input": " ".join(inp), "output": " ".join(out)}


def write_jsonl(path, ds, itos):
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
        for ex in ds:
            f.write(json.dumps(render(ex, itos), ensure_ascii=False) + "\n")


def prefix_len(task, train, n, meta):
    """Number of leading lines of the largest training set that form the training set for n_train = n."""
    if task in ("group", "macro"):
        return n
    if task == "chain":                      # token budget n * U, see data.build_chain_dataset
        budget, used = n * meta["U"], 0
        for i, (t, _) in enumerate(train):
            if used >= budget:
                return i
            used += len(t) - 3
        return len(train)
    raise ValueError(task)


def overlap_checks(train, test, extra_tests, task):
    """Recompute the overlap fractions that ccl.train stores in meta (same definitions)."""
    keys = {tuple(t) for t, _ in train}
    out = {"test_overlap_frac": sum(tuple(t) in keys for t, _ in test) / len(test)}
    ext = dict(extra_tests)
    novel = [ex for ex in test if tuple(ex[0]) not in keys]
    if task in ("group", "eq") and novel:
        ext["novel"] = novel
    for name, ds in ext.items():
        out[f"{name}_overlap_frac"] = sum(tuple(t) in keys for t, _ in ds) / len(ds)
    if task == "eq":
        out["train_unique_frac"] = len(keys) / len(train)
    return out


def compare(got, want):
    bad = {k: (got.get(k), v) for k, v in want.items()
           if k in got and not (abs(got[k] - v) <= CHECK_TOL)}
    return bad


def export_config(job):
    """job = (key, runs, out_root, cache_dir). Writes one config directory; returns a summary dict."""
    key, runs, out_root, cache_dir = job
    task = key[0]
    d = os.path.join(out_root, task, config_name(key))
    os.makedirs(d, exist_ok=True)
    base = dict(key[1:])
    seeds = sorted({ns(r["args"]).seed for r in runs})
    cfg = {"task": task, "data_args": base, "runs": sorted(r["run"] for r in runs), "files": {}, "train": {},
           "check": {"n_runs": len(runs), "n_checked": 0, "mismatches": []}}
    first = True
    for s in seeds:
        rs = [r for r in runs if ns(r["args"]).seed == s]
        ntr = sorted({ns(r["args"]).n_train for r in rs})
        if task == "eq":
            per_n = {}
            for n in ntr:
                D_ = build_data(ns(dict(base, task=task), n_train=n, seed=s, cache_dir=cache_dir))
                fn = f"train_s{s}_N{n}.jsonl.gz"
                write_jsonl(os.path.join(d, fn), D_["train"], D_["vocab"].itos)
                per_n[n] = fn
                got = overlap_checks(D_["train"], D_["test"], D_["extra_tests"], task)
                for r in rs:
                    if ns(r["args"]).n_train == n:
                        cfg["check"]["n_checked"] += 1
                        bad = compare(got, r["check"])
                        if bad:
                            cfg["check"]["mismatches"].append({"run": r["run"], "diff": bad})
                if first:
                    first = False
                    _write_eval(d, D_, cfg)
            cfg["train"][str(s)] = {"files_by_n_train": {str(n): f for n, f in per_n.items()}}
            continue
        nmax = ntr[-1]
        D_ = build_data(ns(dict(base, task=task), n_train=nmax, seed=s, cache_dir=cache_dir))
        fn = f"train_s{s}.jsonl.gz"
        write_jsonl(os.path.join(d, fn), D_["train"], D_["vocab"].itos)
        lines = {n: prefix_len(task, D_["train"], n, D_["meta"]) for n in ntr}
        cfg["train"][str(s)] = {"file": fn, "max_n_train": nmax, "lines": len(D_["train"]),
                                "lines_for_n_train": {str(n): l for n, l in lines.items()}}
        for r in rs:
            n = ns(r["args"]).n_train
            got = overlap_checks(D_["train"][:lines[n]], D_["test"], D_["extra_tests"], task)
            if task == "chain":
                got["n_train_seqs"] = lines[n]
            cfg["check"]["n_checked"] += 1
            bad = compare(got, r["check"])
            if bad:
                cfg["check"]["mismatches"].append({"run": r["run"], "diff": bad})
        if first:
            first = False
            _write_eval(d, D_, cfg)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    return {"config": f"{task}/{config_name(key)}", "runs": len(runs),
            "checked": cfg["check"]["n_checked"], "mismatch": len(cfg["check"]["mismatches"])}


def _write_eval(d, D_, cfg):
    itos = D_["vocab"].itos
    for name, ds in [("val", D_["val"]), ("test", D_["test"])] + \
                    [(f"test_{k}", v) for k, v in D_["extra_tests"].items()]:
        write_jsonl(os.path.join(d, f"{name}.jsonl.gz"), ds, itos)
        cfg["files"][name] = {"file": f"{name}.jsonl.gz", "lines": len(ds)}
    cfg["files"]["vocab"] = list(itos)


# ---------------------------------------------------------------- CLI
def cmd_index(dirs):
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            r = json.load(open(f))
            m = r.get("meta", {})
            chk = {k: v for k, v in m.items() if k.endswith("overlap_frac") or k in ("n_train_seqs", "train_unique_frac")}
            print(json.dumps({"run": os.path.join(os.path.basename(os.path.normpath(d)), os.path.basename(f)),
                              "args": r["args"], "check": chk}))


def load_index(path):
    groups = {}
    for line in open(path):
        r = json.loads(line)
        groups.setdefault(data_key(r["args"]), []).append(r)
    return groups


def cmd_plan(path):
    groups = load_index(path)
    tot = {}
    for key, runs in groups.items():
        t = key[0]
        seeds = {ns(r["args"]).seed for r in runs}
        if t == "eq":
            lines = sum(ns(r["args"]).n_train for r in {(ns(r["args"]).seed, ns(r["args"]).n_train): r
                                                         for r in runs}.values())
        else:
            lines = sum(max(ns(r["args"]).n_train for r in runs if ns(r["args"]).seed == s) for s in seeds)
        c = tot.setdefault(t, [0, 0, 0])
        c[0] += 1; c[1] += len(runs); c[2] += lines
    for t, (nc, nr, nl) in sorted(tot.items()):
        print(f"{t:6s} configs {nc:5d}  runs {nr:6d}  train lines (n_train units) {nl:,}")


def cmd_all(a):
    from multiprocessing import Pool
    groups = load_index(a.index)
    if a.only:
        groups = {k: v for k, v in groups.items() if k[0] in a.only.split(",")}
    jobs = sorted(((k, v, a.out, a.cache_dir) for k, v in groups.items()),
                  key=lambda j: -max(ns(r["args"]).n_train for r in j[1]))
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "export_log.jsonl"), "a")
    nmis = 0
    with Pool(a.jobs) as pool:
        for i, res in enumerate(pool.imap_unordered(export_config, jobs), 1):
            log.write(json.dumps(res) + "\n"); log.flush()
            nmis += res["mismatch"]
            print(f"[{i}/{len(jobs)}] {res['config']}  runs {res['runs']}  checked {res['checked']}  "
                  f"mismatch {res['mismatch']}", flush=True)
    print(f"done: {len(jobs)} configs, runs with mismatching overlap statistics: {nmis}")


def cmd_one(argv):
    p = argparse.ArgumentParser(prog="ccl.export_data one")
    for k, v in DEFAULTS.items():
        p.add_argument(f"--{k}", type=type(v), default=v)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    D_ = build_data(a)
    os.makedirs(a.out, exist_ok=True)
    itos = D_["vocab"].itos
    write_jsonl(os.path.join(a.out, f"train_s{a.seed}.jsonl.gz"), D_["train"], itos)
    cfg = {"task": a.task, "data_args": {k: getattr(a, k) for k in KEYS[a.task]}, "files": {},
           "train": {str(a.seed): {"file": f"train_s{a.seed}.jsonl.gz", "n_train": a.n_train,
                                   "lines": len(D_["train"])}}}
    _write_eval(a.out, D_, cfg)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    print(f"wrote {a.out}: train {len(D_['train'])} lines, val {len(D_['val'])}, test {len(D_['test'])}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("one", "index", "plan", "all"):
        print(__doc__); return
    cmd, rest = argv[0], argv[1:]
    if cmd == "one":
        return cmd_one(rest)
    if cmd == "index":
        return cmd_index(rest)
    if cmd == "plan":
        return cmd_plan(rest[0])
    p = argparse.ArgumentParser(prog="ccl.export_data all")
    p.add_argument("index")
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--cache_dir", default="runs/cache")
    p.add_argument("--only", default="", help="comma-separated tasks, e.g. group,macro")
    cmd_all(p.parse_args(rest))


if __name__ == "__main__":
    main()
