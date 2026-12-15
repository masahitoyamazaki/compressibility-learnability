"""Seed-aware N*(L) analysis for a sweep directory (e.g. runs/p1).

  python -m ccl.analyze_nstar runs/p1 [--thr 0.9] [--metric fixedL_exact]

For each (group, L): mean metric over seeds at each N -> N* by log-linear interpolation;
per-seed N* for spread. Fit N* ∝ L^kappa over uncensored L (N* strictly inside the N grid).
"""
import argparse, glob, json, math, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analyze import n_star

PRED = {  # group: (d, h, c)
    "Z2": (2, 2, 1), "Z3": (3, 3, 1), "Z4": (4, 4, 1), "Z6": (6, 6, 1),
    "UT3": (4, 3, 2), "UT4": (10, 6, 3), "UT5": (20, 10, 4),
}


def fit(Ls, Ns):
    x, y = np.log(Ls), np.log(Ns)
    A = np.vstack([x, np.ones_like(x)]).T
    k, b = np.linalg.lstsq(A, y, rcond=None)[0]
    return k


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--thr", type=float, default=0.9)
    p.add_argument("--metric", default="fixedL_exact")
    a = p.parse_args()
    data = defaultdict(lambda: defaultdict(list))  # (G,L) -> N -> [metric per seed]
    by_seed = defaultdict(lambda: defaultdict(dict))  # (G,L) -> seed id -> N -> metric
    fields = defaultdict(lambda: defaultdict(list))
    for f in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
        r = json.load(open(f))
        G, L, N = r["meta"]["group"], r["args"]["L"], r["args"]["n_train"]
        if a.metric not in r["best"]:
            continue  # e.g. novel view empty when every test input was seen in training
        data[(G, L)][N].append(r["best"][a.metric])
        by_seed[(G, L)][r["args"]["seed"]][N] = r["best"][a.metric]
        if "fixedL_field_exact" in r["best"]:
            fields[(G, L)][N].append(r["best"]["fixedL_field_exact"])
    groups = sorted({g for g, _ in data}, key=lambda g: (g not in PRED, PRED.get(g, (99,))[0], g))
    Ls = sorted({l for _, l in data})
    Ngrid = sorted({n for v in data.values() for n in v})
    lo, hi = min(Ngrid), max(Ngrid)
    out = [f"# N*(L) from {a.dir}  metric={a.metric}  thr={a.thr}\n"]
    out.append("| group | d | h | c | " + " | ".join(f"L={L}" for L in Ls) + " | kappa (fit) | d/2 | h/2 | c/2 |")
    out.append("|" + "---|" * (len(Ls) + 8))
    res = {}
    for G in groups:
        row, pts = [], []
        for L in Ls:
            if (G, L) not in data:
                row.append(""); continue
            curve = [(N, float(np.mean(v))) for N, v in sorted(data[(G, L)].items())]
            ns, cens = n_star(curve, a.thr)
            # per-seed N*: curves are assembled by the seed id stored in each run (args.seed), not by
            # file order (fixed 2026-12-03: the old code paired list positions, which mixed seeds).
            per = [n_star(sorted(c.items()), a.thr)[0] for _, c in sorted(by_seed[(G, L)].items())]
            n_cens = sum(1 for x in per if not math.isfinite(x))
            floor = curve[0][1] >= a.thr
            if cens:
                row.append(f">{hi} [{n_cens}/{len(per)}]")
            elif floor:
                row.append(f"≤{lo}")
            else:
                fin = [x for x in per if math.isfinite(x)]
                spread = f"±{np.std(np.log2(fin)):.2f}" if len(fin) > 1 else ""
                cs = f" [{n_cens}/{len(per)}]" if n_cens else ""
                row.append((f"{ns:.0f} ({spread})" if spread else f"{ns:.0f}") + cs)
                pts.append((L, ns))
            res[(G, L)] = (ns, cens, floor)
        kap = fit([x for x, _ in pts], [y for _, y in pts]) if len(pts) >= 3 else float("nan")
        d, h, c = PRED.get(G, ("exp", "-", "-"))
        pr = (f"{d/2:g} | {h/2:g} | {c/2:g}" if G in PRED else "- | - | -")
        out.append(f"| {G} | {d} | {h} | {c} | " + " | ".join(row) + f" | {kap:.2f} (n={len(pts)}) | {pr} |")
    out.append("\nCells: N* from seed-mean curve (± = std of log2 N* across the seeds that reach the threshold, "
               "seeds matched by their seed id; [k/n] = k of n seeds never reach it within the grid). "
               "Fit uses uncensored, non-floor L only.\n")

    # per-field breakdown for nilpotent groups at the largest N, fixed-length view
    out.append("## Per-coordinate exact match (fixed length L), seed mean, at N=" + str(hi // 8) + "\n")
    for G in [g for g in groups if g.startswith("UT")]:
        out.append(f"**{G}** fields = strictly-upper matrix entries, row-major\n")
        for L in Ls:
            v = fields.get((G, L), {}).get(hi // 8)
            if v:
                out.append(f"- L={L}: " + ", ".join(f"{x:.3f}" for x in np.mean(np.array(v), 0)))
        out.append("")

    # figure: N*(L) log-log
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for G in groups:
        xs = [L for L in Ls if (G, L) in res and not res[(G, L)][1] and not res[(G, L)][2]]
        ys = [res[(G, L)][0] for L in xs]
        ax = axes[0] if G in PRED else axes[1]
        if xs:
            ax.plot(xs, ys, marker="o", label=G)
    for ax, t in zip(axes, ["polynomial growth", "exponential growth"]):
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("word length L"); ax.set_ylabel(f"N* ({a.metric} ≥ {a.thr})"); ax.set_title(t)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.dir, f"fig_nstar_{a.metric}.png"), dpi=130)
    txt = "\n".join(out)
    open(os.path.join(a.dir, f"nstar_{a.metric}.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
