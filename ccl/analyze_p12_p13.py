"""Tables for package 12 (positive monoids, tab:positive) and package 13 (chain source at 25M, tab:scalechain).

    python -m ccl.analyze_p12_p13 [--base runs]

Package 12: N* (90% fixedL_exact, `best`, median-seed curve, log-linear interpolation) for T-nf on the positive
monoids (runs/p12) and on the groups (128x4, fixed-step; p4i for Z4; p3B/p8a/p9b for UT3; p3B/p4probe/p8b for UT4;
p7d/p8c for UT5; repeated runs of a seed pooled, as in tab:scale).
Package 13: reduction (%) in the NLL of novel statements (`best_nll.gen_nll_bits_per_seq`), top vs all, median of
2 run seeds, for 128x4 (runs/p6) and 512x8 (runs/c6chain).
"""
import argparse, glob, json
from collections import defaultdict
from statistics import median

from ccl.analyze_p9 import n_star, fmt_n

BASE = {"Z4": ["p4i"], "UT3": ["p3B", "p8a", "p9b"], "UT4": ["p3B", "p4probe", "p8b"], "UT5": ["p7d", "p8c"]}


def tnf_ok(r, L, positive):
    a = r["args"]
    return (a.get("task", "group") == "group" and a.get("target") == "nf" and a["L"] == L and a.get("d") == 128
            and a.get("layers") == 4 and a.get("patience") == 0 and a.get("steps") == 20000
            and int(a.get("positive", 0)) == positive and a.get("arch", "gpt") == "gpt" and "fixedL_exact" in r["best"])


def nstar(files, g, L, positive):
    D = defaultdict(list)
    for f in files:
        r = json.load(open(f))
        if r["meta"].get("group") == g and tnf_ok(r, L, positive):
            D[r["args"]["n_train"]].append(r["best"]["fixedL_exact"])
    return n_star([(n, median(v)) for n, v in sorted(D.items())])


def chain(pat):
    D = defaultdict(list)
    for f in glob.glob(pat):
        r = json.load(open(f)); a = r["args"]
        D[(a["D"], a["n_sub"], a["regime"], a["n_train"])].append(r["best_nll"]["gen_nll_bits_per_seq"])
    return D


def main():
    p = argparse.ArgumentParser(); p.add_argument("--base", default="runs"); b = p.parse_args().base
    print("## tab:positive\n\n| group | L=8 group | monoid | ratio | L=16 group | monoid | ratio |\n|---|---|---|---|---|---|---|")
    for g, ds in BASE.items():
        cells = []
        for L in (8, 16):
            x = nstar([f for d in ds for f in glob.glob(f"{b}/{d}/*.json")], g, L, 0)
            y = nstar(glob.glob(f"{b}/p12/{g}_pos_L{L}_*.json"), g, L, 1)
            cells += [fmt_n(x), fmt_n(y), f"{y / x:.2f}"]
        print(f"| {g} | " + " | ".join(cells) + " |")
    print("\n## tab:scalechain (reduction %, top -> all)\n\n| source | size | 2^10 | 2^12 | 2^15 |\n|---|---|---|---|---|")
    for D in (4, 5):
        for ns in (1, 64):
            for name, X in (("0.8M", chain(f"{b}/p6/D{D}_K16_sub{ns}_*.json")), ("25M", chain(f"{b}/c6chain/D{D}_K16_sub{ns}_*.json"))):
                red = []
                for N in (1024, 4096, 32768):
                    t, a = median(X[(D, ns, "top", N)]), median(X[(D, ns, "all", N)])
                    red.append(f"{100 * (t - a) / t:.0f}")
                print(f"| D={D}, n_sub={ns} | {name} | " + " | ".join(red) + " |")


if __name__ == "__main__":
    main()
