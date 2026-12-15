"""Package-5 tables: chain source v2, excess bits/sample on top-level samples (best-NLL, median over seeds).
  python -m ccl.analyze_p5
"""
import glob, json
from collections import defaultdict
import numpy as np


def load(pat, key):
    D = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(pat):
        r = json.load(open(f))
        D[key(r)][r["args"]["n_train"]].append(r["best_nll"]["excess_bits_per_seq"])
    return D


def show(title, D):
    Ns = sorted({n for d in D.values() for n in d})
    print(f"\n## {title}\n\n| config | " + " | ".join(f"2^{n.bit_length() - 1}" for n in Ns) + " |\n|" + "---|" * (len(Ns) + 1))
    for k in sorted(D, key=str):
        print(f"| {k} | " + " | ".join(f"{np.median(D[k][n]):.1f}" + ("" if len(D[k][n]) > 1 else "*") if n in D[k] else ""
                                      for n in Ns) + " |")


def main():
    m = lambda r: r["meta"]
    show("p5k: macros per intermediate level (D=4, deep=2)",
         load("runs/p5k/*.json", lambda r: (m(r)["K"], m(r)["reuse_s"], m(r)["regime"])))
    show("p4h reference (K=16, D=4)", load("runs/p4h/D4_*.json", lambda r: (16, 1.25, m(r)["regime"])))
    show("p5s: instantiation (K=16, deep=2)",
         load("runs/p5s/*.json", lambda r: (m(r)["D"], m(r)["n_sub"], m(r)["regime"])))
    show("p4h reference (n_sub=1)", load("runs/p4h/D[345]_*.json", lambda r: (m(r)["D"], 1, m(r)["regime"])))
    show("p5d: thin chains (deep=1, b=4)",
         load("runs/p5d/*.json", lambda r: (m(r)["D"], m(r)["U"], m(r)["regime"])))
    print("\n(* = one seed only)")


if __name__ == "__main__":
    main()
