"""Aggregate run JSONs: tables + figures.

  python -m ccl.analyze runs/pilot  [--thr 0.9]

Outputs <dir>/summary.md, <dir>/fig_groups.png, <dir>/fig_macro.png
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def n_star(points, thr):
    """Smallest N reaching exact >= thr, log-linearly interpolated. points: [(N, acc)]."""
    pts = sorted(points)
    prev = None
    for N, acc in pts:
        if acc >= thr:
            if prev is None or prev[1] >= thr:
                return float(N), False
            (N0, a0) = prev
            t = (thr - a0) / (acc - a0)
            return math.exp(math.log(N0) + t * (math.log(N) - math.log(N0))), False
        prev = (N, acc)
    return float("inf"), True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--thr", type=float, default=0.9)
    a = p.parse_args()
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.dir, "*.json")))]
    lines = [f"# Summary of {a.dir}  ({len(runs)} runs)\n"]

    # ---- groups
    g = defaultdict(list)  # (group, L) -> [(N, best dict, overlap)]
    info = {}
    for r in runs:
        if r["args"]["task"] != "group":
            continue
        key = (r["meta"]["group"], r["args"]["L"])
        g[key].append((r["args"]["n_train"], r["best"], r["meta"]["test_overlap_frac"]))
        info[r["meta"]["group"]] = (r["meta"]["growth"], r["meta"]["degree"], r["meta"]["n_gens"])
    if g:
        metrics = [m for m in ("exact", "novel_exact", "fixedL_exact")
                   if all(m in x[1] for v in g.values() for x in v)]
        Ls = sorted({k[1] for k in g})
        Ns = sorted({x[0] for v in g.values() for x in v})
        groups = sorted({k[0] for k in g})
        nstar = {}
        for met in metrics:
            lines.append(f"## E2 group word problems: `{met}` at the selected checkpoint (N* threshold {a.thr})\n")
            lines.append("| group | growth | d | L | " + " | ".join(f"N={n}" for n in Ns) + " | N* | test∩train |")
            lines.append("|" + "---|" * (len(Ns) + 6))
            for (G, L) in sorted(g, key=lambda k: (str(info[k[0]][1]), k[0], k[1])):
                pts = {x[0]: x for x in g[(G, L)]}
                ns, cens = n_star([(x[0], x[1][met]) for x in g[(G, L)]], a.thr)
                nstar[(met, G, L)] = (ns, cens, min(Ns), max(Ns))
                cells = [f"{pts[n][1][met]:.3f}" if n in pts else "" for n in Ns]
                ov = max(x[2] for x in g[(G, L)])
                gr, d, k = info[G]
                floor = pts[min(pts)][1][met] >= a.thr
                lab = f">{max(Ns)}" if cens else (f"<={min(Ns)}" if floor else f"{ns:.0f}")
                lines.append(f"| {G} | {gr} | {d} | {L} | " + " | ".join(cells) + f" | {lab} | {ov:.2f} |")
            lines.append("")
        # kappa fit: log N* vs log L, uncensored points only
        lines.append("## N*(L) power-law fits  (N* ∝ L^kappa, uncensored points only)\n")
        lines.append("| metric | group | points | kappa |")
        lines.append("|---|---|---|---|")
        for met in metrics:
            for G in groups:
                pts = [(L, nstar[(met, G, L)][0]) for L in Ls if (met, G, L) in nstar
                       and not nstar[(met, G, L)][1] and nstar[(met, G, L)][0] > nstar[(met, G, L)][2]]
                if len(pts) >= 2:
                    xs = [math.log(L) for L, _ in pts]; ys = [math.log(n) for _, n in pts]
                    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
                    kap = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
                    lines.append(f"| {met} | {G} | {len(pts)} | {kap:.2f} |")
        lines.append("")
        fig, axes = plt.subplots(len(metrics), len(Ls), figsize=(4.5 * len(Ls), 3.6 * len(metrics)), squeeze=False)
        for row, met in zip(axes, metrics):
            for ax, L in zip(row, Ls):
                for G in groups:
                    if (G, L) not in g:
                        continue
                    pts = sorted(g[(G, L)], key=lambda x: x[0])
                    ax.plot([x[0] for x in pts], [x[1][met] for x in pts], marker="o", label=G)
                ax.set_xscale("log")
                ax.set_xlabel("training examples N")
                ax.set_ylabel(met)
                ax.set_title(f"L ≤ {L}" if met != "fixedL_exact" else f"length = {L}")
                ax.axhline(a.thr, ls=":", c="gray")
                ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(a.dir, "fig_groups.png"), dpi=130)

    # ---- macros
    m = defaultdict(list)
    for r in runs:
        if r["args"]["task"] != "macro":
            continue
        cfg = f"D{r['meta']['D']} K{r['meta']['K']} Ktop{r['meta'].get('K_top', r['meta']['K'])}"
        m[(cfg, r["meta"]["flat"])].append((r["args"]["n_train"], r["best"]["excess_bits_per_seq"],
                                     r["meta"]["H_sample_bits"], r["meta"]["description_bits"]))
    if m:
        lines.append("## E1 macro corpora: excess loss above true entropy (bits per sample)\n")
        lines.append("| codebook | description bits | H(sample) bits | N | excess bits/sample |")
        lines.append("|---|---|---|---|---|")
        fig, ax = plt.subplots(figsize=(5, 4))
        for cfg, flat in sorted(m):
            pts = sorted(m[(cfg, flat)])
            lab = f"{cfg} " + ("flat (control)" if flat else "hierarchical")
            for N, ex, H, db in pts:
                lines.append(f"| {lab} | {db:.0f} | {H:.1f} | {N} | {ex:.2f} |")
            ax.plot([x[0] for x in pts], [max(x[1], 1e-3) for x in pts], marker="o", label=lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("training samples N")
        ax.set_ylabel("excess loss (bits/sample)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(a.dir, "fig_macro.png"), dpi=130)
        lines.append("")
    open(os.path.join(a.dir, "summary.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
