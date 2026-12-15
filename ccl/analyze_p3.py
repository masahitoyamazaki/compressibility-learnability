"""Package-3 tables: median-seed N* (90%) for P3-A (protocol x lr), P3-B (target variants), P3-C (E1).

  python -m ccl.analyze_p3 > runs/p3_tables.md
"""
import glob, json, math
from collections import defaultdict
import numpy as np
from .analyze import n_star


def nstar_table(pat, key, metric, thr=0.9, lower_is_better=False):
    D = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(pat):
        r = json.load(open(f))
        v = r["best"].get(metric) if not lower_is_better else r["best_nll"].get(metric)
        if v is None:
            continue
        D[key(r)][r["args"]["n_train"]].append(v)
    out = {}
    for k, d in D.items():
        c = [(N, float(np.median(v))) for N, v in sorted(d.items())]
        ns, cens = n_star(c, thr)
        seeds = [len(v) for v in d.values()]
        out[k] = (ns, cens, c[0][1] >= thr, min(seeds), c)
    return out


def fmt(ns, cens, floor, hi):
    if cens:
        return f">{hi // 1024}k"
    if floor:
        return "floor"
    return f"{ns / 1000:.1f}k"


def kappa(pts):
    if len(pts) < 2:
        return float("nan")
    x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    return float(np.polyfit(x, y, 1)[0])


def main():
    print("# Package 3 tables (median over seeds; N* at 90%, fixed-length exact)\n")
    # ---- A
    t = nstar_table("runs/p3A/*.json", lambda r: (r["meta"]["group"], r["args"]["L"], r["args"]["lr"]), "fixedL_exact")
    print("## P3-A: fixed 40k steps, no early stopping\n")
    print("| group | L | lr=3e-4 | lr=1e-3 | lr=3e-3 | seeds |\n|---|---|---|---|---|---|")
    for G in ["UT4", "UT5", "Lamplighter"]:
        for L in [16, 24]:
            cells = [t.get((G, L, lr)) for lr in [3e-4, 1e-3, 3e-3]]
            print(f"| {G} | {L} | " + " | ".join(fmt(*c[:3], 2 ** 19) if c else "" for c in cells)
                  + f" | {min(c[3] for c in cells if c) if any(cells) else 0} |")
    # ---- B
    t = nstar_table("runs/p3B/*.json", lambda r: (r["meta"]["group"], r["args"]["target"], r["args"]["L"]), "fixedL_exact")
    print("\n## P3-B: output variants (20k steps, no early stopping, lr 1e-3)\n")
    print("| group | target | L=8 | L=16 | L=24 | L=32 | kappa |\n|---|---|---|---|---|---|---|")
    for G in ["UT3", "UT4"]:
        for tg in ["nf", "center", "center_hint", "abfirst"]:
            row, pts = [], []
            for L in [8, 16, 24, 32]:
                c = t.get((G, tg, L))
                row.append(fmt(*c[:3], 2 ** 17) if c else "")
                if c and not c[1] and not c[2]:
                    pts.append((L, c[0]))
            print(f"| {G} | {tg} | " + " | ".join(row) + f" | {kappa(pts):.2f} |")
    # ---- C: excess loss at each N, hierarchical vs flat
    print("\n## P3-C: E1 excess loss (bits/sample, best-NLL checkpoint, median over seeds)\n")
    D = defaultdict(lambda: defaultdict(list))
    desc = {}
    for f in glob.glob("runs/p3C/*.json"):
        r = json.load(open(f))
        m = r["meta"]
        k = (m["D"], m["K"], m["K_top"], m["flat"])
        D[k][r["args"]["n_train"]].append(r["best_nll"]["excess_bits_per_seq"])
        desc[k] = (m["description_bits"], m["H_sample_bits"])
    Ns = sorted({n for d in D.values() for n in d})
    print("| D | K | K_top | flat | desc bits | H bits | " + " | ".join(f"N=2^{int(math.log2(n))}" for n in Ns) + " |")
    print("|" + "---|" * (6 + len(Ns)))
    for k in sorted(D):
        print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {desc[k][0]:.0f} | {desc[k][1]:.1f} | "
              + " | ".join(f"{np.median(D[k][n]):.1f}" if n in D[k] else "" for n in Ns) + " |")


if __name__ == "__main__":
    main()
