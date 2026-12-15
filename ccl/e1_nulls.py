"""Nulls (b) and (c) for E1: corpus statistics of hierarchical vs flat sources.

(b) Cagnetta et al.: learning-curve exponent alpha = gamma / (2 beta), from the decay of the
    n-gram conditional entropy (H_n - H_inf ~ n^-gamma) and of token correlations (I(t) ~ t^-beta).
(c) Zipf-quanta null: depends only on the Zipf law over top symbols, identical for both sources.
"""
import math, random, sys
from collections import Counter
import numpy as np
from .data import MacroSource


def corpus(src, n, seed=0):
    rng = random.Random(seed)
    return [src.sample(rng) for _ in range(n)]


def mi_curve(seqs, k, tmax):
    out = []
    for t in range(1, tmax + 1):
        c = np.zeros((k, k))
        for s in seqs:
            a = np.asarray(s)
            np.add.at(c, (a[:-t], a[t:]), 1)
        p = c / c.sum(); pa, pb = p.sum(1), p.sum(0)
        nz = p > 0
        out.append(float((p[nz] * np.log2(p[nz] / np.outer(pa, pb)[nz])).sum()))
    return out


def cond_entropy(seqs, nmax):
    out = []
    for n in range(0, nmax + 1):
        ctx, joint = Counter(), Counter()
        for s in seqs:
            for i in range(n, len(s)):
                c = tuple(s[i - n:i]); ctx[c] += 1; joint[c + (s[i],)] += 1
        tot = sum(joint.values())
        h = -sum(v / tot * math.log2(v / ctx[key[:-1]]) for key, v in joint.items())
        out.append(h)
    return out


def slope(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    m = ys > 1e-6
    return -float(np.polyfit(np.log(xs[m]), np.log(ys[m]), 1)[0])


def main():
    cfgs = [(2, 16, 16, 8), (2, 16, 256, 4), (3, 16, 256, 4), (3, 16, 1024, 4)]
    print("| D | K_top | flat | beta (MI decay) | gamma (cond. entropy decay) | alpha=gamma/2beta | H_rate (bits/token, n=6) |")
    print("|---|---|---|---|---|---|---|")
    for D, K, Kt, nt in cfgs:
        for flat in [0, 1]:
            src = MacroSource(k=8, K=K, K_top=Kt, m=3, D=D, zipf_s=1.0, n_top=nt, flat=bool(flat), seed=0)
            seqs = corpus(src, 40000)
            mi = mi_curve(seqs, 8, 32)
            beta = slope(range(1, 33), mi)
            H = cond_entropy(seqs[:20000], 6)
            hinf = src.H_sample_bits / len(seqs[0])
            gamma = slope(range(1, 7), [h - hinf for h in H[1:]])
            print(f"| {D} | {Kt} | {flat} | {beta:.2f} | {gamma:.2f} | {gamma / (2 * beta):.2f} | {H[-1]:.3f} |", flush=True)


if __name__ == "__main__":
    main()
