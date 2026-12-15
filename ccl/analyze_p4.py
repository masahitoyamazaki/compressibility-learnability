"""Package-4 tables (median-seed N* at 90%, fixedL_exact).
  python -m ccl.analyze_p4
"""
import glob, json, sys
from .analyze_p3 import nstar_table, fmt, kappa


def table(title, specs, Ls, hi=2 ** 17):
    print(f"\n## {title}\n")
    print("| run | " + " | ".join(f"L={L}" for L in Ls) + " | kappa |\n|" + "---|" * (len(Ls) + 2))
    for name, t, G in specs:
        row, pts = [], []
        for L in Ls:
            c = t.get((G, L))
            row.append(fmt(*c[:3], hi) if c else "")
            if c and not c[1] and not c[2]:
                pts.append((L, c[0]))
        print(f"| {name} | " + " | ".join(row) + f" | {kappa(pts):.2f} |")


def main():
    k = lambda r: (r["meta"]["group"], r["args"]["L"])
    lstm = nstar_table("runs/p4a/*.json", k, "fixedL_exact")
    p1 = nstar_table("runs/p1/*.json", k, "fixedL_exact")
    p3b = nstar_table("runs/p3B/*.json", lambda r: (r["meta"]["group"], r["args"]["L"]) if r["args"]["target"] == "nf" else None, "fixedL_exact")
    sp = nstar_table("runs/p4e/*.json", k, "fixedL_exact")
    specs = []
    for G in ["Z2", "Z4", "UT3", "UT4", "F2", "Lamplighter"]:
        specs += [(f"{G} LSTM d256x2 (P4a)", lstm, G), (f"{G} GPT P1 (Prot. I)", p1, G)]
        if G in ("UT3", "UT4"):
            specs.append((f"{G} GPT P3-B nf (Prot. II)", p3b, G))
    table("P4a: LSTM vs transformer (T-nf)", specs, [8, 12, 16, 24, 32])
    specs = []
    for G in ["UT3", "UT4", "F2", "BS12", "Lamplighter"]:
        specs += [(f"{G} scratch4 (P4e)", sp, G), (f"{G} nf P1 (Prot. I)", p1, G)]
        if G in ("UT3", "UT4"):
            specs.append((f"{G} nf P3-B (Prot. II)", p3b, G))
    table("P4e: scratchpad (prefix normal forms at quarters) vs direct", specs, [8, 16, 24, 32])


if __name__ == "__main__":
    main()
