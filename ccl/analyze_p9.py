"""Package-9 tables (controls and robustness checks).

    python3 -m ccl.analyze_p9 [--base BASE_RUNS_DIR] > runs/p9_tables.md

P9 runs are read from runs/p9*. Baselines from earlier packages (p3C, p4g, p6, p8b) are read from --base
(default: runs). All numbers are medians over seeds. N* is the smallest N at which the seed-median curve
reaches the threshold, log-linearly interpolated (same rule as ccl.analyze.n_star).
"""
import argparse
import math, glob, json, math, os
from collections import defaultdict
from statistics import median

THR = 0.9


def n_star(points, thr=THR):
    prev = None
    for N, acc in sorted(points):
        if acc >= thr:
            if prev is None or prev[1] >= thr:
                return float(N)
            N0, a0 = prev
            t = (thr - a0) / (acc - a0)
            return math.exp(math.log(N0) + t * (math.log(N) - math.log(N0)))
        prev = (N, acc)
    return math.inf


def fmt_n(x):
    if math.isinf(x):
        return ">"
    return f"{x / 1000:.1f}k" if x >= 1000 else f"{x:.0f}"


def load(pat, key, val):
    """{key: {N: [values over seeds]}}"""
    D = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(pat):
        r = json.load(open(f))
        k = key(r)
        if k is not None:
            D[k][r["args"]["n_train"]].append(val(r))
    return D


def med_curve(d):
    return [(n, median(v)) for n, v in sorted(d.items())]


def nstar_cell(d):
    c = med_curve(d)
    x = n_star(c)
    return fmt_n(x) if not math.isinf(x) else f"> ({c[-1][1]:.2f})"


def top_nz(r):
    return r["meta"]["fixedL_gen"]["top_acc_nonzero"]


def section_a(base):
    print("## A. UT4: top coordinate first, auxiliary layers after (p9a)\n")
    print("N* at which the greedily generated top coordinate is correct on 90% of fixed-length test words with a")
    print("nonzero top coordinate (the metric of tab:scaffold). '> (x)' = not reached; x = median accuracy at the largest N.\n")
    key = lambda r: (r["args"]["target"], r["args"]["L"])
    D = {**load(f"{base}/p8b/*.json", key, top_nz), **load("runs/p9a/*.json", key, top_nz)}
    rows = [("nf", "full normal form (P8)"), ("byweight", "layers by weight, then top (P8)"),
            ("topfirst", "**top first, then the same layers (P9)**"), ("center", "top coordinate only (P8)")]
    print("| target | L=8 | L=16 |\n|---|---|---|")
    for t, name in rows:
        print(f"| {name} | " + " | ".join(nstar_cell(D[(t, L)]) if (t, L) in D else "–" for L in (8, 16)) + " |")
    print("\nMedian accuracy (top coordinate, nonzero cases) by N:\n")
    Ns = sorted({n for k in D for n in D[k]})
    print("| target | L | " + " | ".join(f"2^{int(math.log2(n))}" for n in Ns) + " |")
    print("|---|---|" + "---|" * len(Ns))
    for t, _ in rows:
        for L in (8, 16):
            if (t, L) in D:
                c = dict(med_curve(D[(t, L)]))
                print(f"| {t} | {L} | " + " | ".join(f"{c[n]:.2f}" if n in c else "" for n in Ns) + " |")
    print()


def section_g(base):
    print("## G. UT4: single-coordinate targets (p9g)\n")
    print("Same input, output = one integer. Metric: exact match of the generated integer on the fixed-length test")
    print("(all words, including zeros). 'center' (top, weight 3) is from P8.\n")
    key = lambda r: (r["args"]["target"], r["args"]["L"])
    val = lambda r: r["meta"]["fixedL_gen"]["exact"]
    D = {**load(f"{base}/p8b/*.json", lambda r: key(r) if r["args"]["target"] == "center" else None, val),
         **load("runs/p9g/*.json", key, val)}
    print("| target | weight | L=8 | L=16 |\n|---|---|---|---|")
    for t, w in [("coord_01", 1), ("coord_02", 2), ("center", 3)]:
        print(f"| {t} | {w} | " + " | ".join(nstar_cell(D[(t, L)]) if (t, L) in D else "–" for L in (8, 16)) + " |")
    print("\nSame, restricted to words whose requested coordinate is nonzero (removes the 'always 0' advantage):\n")
    D2 = {**load(f"{base}/p8b/*.json", lambda r: key(r) if r["args"]["target"] == "center" else None, top_nz),
          **load("runs/p9g/*.json", key, top_nz)}
    print("| target | weight | L=8 | L=16 |\n|---|---|---|---|")
    for t, w in [("coord_01", 1), ("coord_02", 2), ("center", 3)]:
        print(f"| {t} | {w} | " + " | ".join(nstar_cell(D2[(t, L)]) if (t, L) in D2 else "–" for L in (8, 16)) + " |")
    print()


def section_bc():
    print("## B. T-eq on identical evaluation pairs (p9b)\n")
    print("Both arms: Protocol II, the same test pairs. 'pipeline' = a T-nf model generates the normal form of each")
    print("word greedily and the two outputs are compared. 'direct' = a yes/no model. Accuracy; chance = 0.5.\n")
    pipe = load("runs/p9b/*_nfpipe_*.json", lambda r: (r["args"]["group"], r["args"]["L"]),
                lambda r: r["meta"]["eq_pipe"]["acc"])
    dire = load("runs/p9b/*_eqdirect_*.json", lambda r: (r["args"]["group"], r["args"]["L"]),
                lambda r: r["best"]["exact"])
    print("| group | L | N* pipeline | N* direct | acc pipeline / direct at N=2^13 | at N=2^17 |")
    print("|---|---|---|---|---|---|")
    for G in ["UT3", "F2", "BS12", "Lamplighter"]:
        for L in (8, 12):
            p, d = dict(med_curve(pipe[(G, L)])), dict(med_curve(dire[(G, L)]))
            print(f"| {G} | {L} | {nstar_cell(pipe[(G, L)])} | {nstar_cell(dire[(G, L)])} | "
                  f"{p[2**13]:.2f} / {d[2**13]:.2f} | {p[2**17]:.2f} / {d[2**17]:.2f} |")
    print("\n## C. One-sided control (p9c)\n")
    print("T-eq with only the first word as input. Any accuracy above 0.5 would mean the pair construction leaks the label.\n")
    one = load("runs/p9c/*.json", lambda r: (r["args"]["group"], r["args"]["L"]), lambda r: r["best"]["exact"])
    allv = [v for d in one.values() for vs in d.values() for v in vs]
    print("| group | L | N=2^13 | 2^15 | 2^17 | two-sided direct at 2^17 |\n|---|---|---|---|---|---|")
    for G in ["UT3", "F2", "BS12", "Lamplighter"]:
        for L in (8, 12):
            c, d = dict(med_curve(one[(G, L)])), dict(med_curve(dire[(G, L)]))
            print(f"| {G} | {L} | " + " | ".join(f"{c[n]:.3f}" for n in (2**13, 2**15, 2**17)) + f" | {d[2**17]:.2f} |")
    print(f"\nAll {len(allv)} one-sided runs: min {min(allv):.3f}, max {max(allv):.3f}, median {median(allv):.3f}"
          " (test set 2048 pairs: ±0.022 is the 2σ band around 0.5).\n")


def section_e(base):
    print("## E. Chain source, other generator seeds (p9e)\n")
    print("NLL (bits) of 2048 novel top-level statements, best-NLL checkpoint, median of seeds. top / all = training on")
    print("top-level statements only / on all levels at the same token budget. src 0 is P6.\n")
    key = lambda r: (r["meta"]["D"], r["meta"]["n_sub"], r["args"].get("src_seed", 0), r["meta"]["regime"])
    val = lambda r: r["best_nll"]["gen_nll_bits_per_seq"]
    D = {**load(f"{base}/p6/*.json", lambda r: key(r) if r["meta"]["K"] == 16 and r["meta"]["deep"] == 2 else None, val),
         **load("runs/p9e/*.json", key, val)}
    Ns = [2**10, 2**12, 2**15]
    print("| D | renamed (n_sub) | src | " + " | ".join(f"N=2^{int(math.log2(n))} top / all" for n in Ns) + " | gain at 2^10 |")
    print("|---|---|---|" + "---|" * len(Ns) + "---|")
    for D_ in (3, 4, 5):
        for ns in (1, 64):
            for src in (0, 1, 2):
                if (D_, ns, src, "top") not in D:
                    continue
                t, a = dict(med_curve(D[(D_, ns, src, "top")])), dict(med_curve(D[(D_, ns, src, "all")]))
                g = 1 - a[2**10] / t[2**10]
                print(f"| {D_} | {ns} | {src} | " + " | ".join(f"{t[n]:.1f} / {a[n]:.1f}" for n in Ns) + f" | {100*g:+.0f}% |")
    # seed-wise wins
    print()
    for src in (0, 1, 2):
        win = tot = 0
        R = defaultdict(dict)
        pats = [f"{base}/p6/*.json"] if src == 0 else ["runs/p9e/*.json"]
        for pat in pats:
            for f in glob.glob(pat):
                r = json.load(open(f))
                m = r["meta"]
                if r["args"].get("src_seed", 0) != src or m["K"] != 16 or m["deep"] != 2 or m["D"] not in (3, 4, 5):
                    continue
                if r["args"]["n_train"] < 2**10:
                    continue
                R[(m["D"], m["n_sub"], r["args"]["n_train"], r["args"]["seed"])][m["regime"]] = val(r)
        for v in R.values():
            if "top" in v and "all" in v:
                tot += 1
                win += v["all"] < v["top"]
        print(f"- src {src}: 'all' beats 'top' in {win} of {tot} seed-wise comparisons (N ≥ 2^10, D = 3–5).")
    print()


def section_fh(base):
    print("## F. E1 hierarchical vs flat, other generator seeds (p9f)\n")
    print("Excess loss (bits/sample above the exact entropy), best-NLL checkpoint, median of 2 seeds. src 0 is P3-C.\n")
    key = lambda r: (r["meta"]["D"], r["meta"]["K_top"], r["args"].get("src_seed", 0), r["meta"]["flat"])
    val = lambda r: r["best_nll"]["excess_bits_per_seq"]
    z1 = lambda r: key(r) if r["args"]["zipf"] == 1.0 else None
    D = {**load(f"{base}/p3C/*.json", z1, val), **load(f"{base}/p4g/*.json", z1, val),
         **load("runs/p9f/*.json", key, val), **load("runs/p9h/*.json", lambda r: key(r) if True else None, val)}
    Ns = [2**8, 2**10, 2**12]
    print("| (D, K_top) | src | " + " | ".join(f"N=2^{int(math.log2(n))} hier / block-flat / flat" for n in Ns) + " |")
    print("|---|---|" + "---|" * len(Ns))
    for cfg in [(3, 256), (3, 1024)]:
        for src in (0, 1, 2):
            cells = []
            for n in Ns:
                vals = []
                for fl in (0, 2, 1):
                    d = D.get((*cfg, src, fl))
                    vals.append(f"{median(d[n]):.1f}" if d and n in d else "–")
                cells.append(" / ".join(vals))
            print(f"| {cfg} | {src} | " + " | ".join(cells) + " |")
    print("\n## H. Block-flat control (p9h)\n")
    print("flat=2: the same level-1 macros as the hierarchical source, random top codewords over them (reuse only at")
    print("level 1). Same entropy as the other two. N_2 = N at which the median excess falls to 2 bits/sample.\n")

    def n2(d):
        # log-log interpolation, as in the paper (app:aggregation) and ccl/analyze_e1_cost.py
        from .analyze_e1_cost import n2 as n2_loglog
        x = n2_loglog(med_curve(d))
        return fmt_n(x)
    print("| (D, K_top) | N=2^8 hier / block-flat / flat | N=2^10 | N=2^12 | N_2 hier / block-flat / flat |")
    print("|---|---|---|---|---|")
    for cfg in [(3, 256), (3, 1024), (4, 256), (4, 1024)]:
        row = []
        for n in (2**8, 2**10, 2**12):
            row.append(" / ".join(f"{median(D[(*cfg, 0, fl)][n]):.1f}" if (*cfg, 0, fl) in D and n in D[(*cfg, 0, fl)]
                                  else "–" for fl in (0, 2, 1)))
        row.append(" / ".join(n2(D[(*cfg, 0, fl)]) if (*cfg, 0, fl) in D else "–" for fl in (0, 2, 1)))
        print(f"| {cfg} | " + " | ".join(row) + " |")
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="runs")
    a = p.parse_args()
    print("# Package 9 tables (generated by ccl/analyze_p9.py)\n")
    section_a(a.base)
    section_g(a.base)
    section_bc()
    section_e(a.base)
    section_fh(a.base)


if __name__ == "__main__":
    main()
