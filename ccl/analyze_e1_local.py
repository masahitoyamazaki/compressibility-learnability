"""Local statistics of E1 sources, hierarchical vs entropy-matched flat (referee comment 6).

  python -m ccl.analyze_e1_local [--tokens 2000000] [--src_seeds 0,1,2]

The two sources have the same codeword lengths, the same frequencies and the same exact entropy, but
the generator also changes local token statistics. We report, from a long sample of the token stream:
  H1   unigram entropy (bits/token)
  H2|1 conditional entropy of a token given the previous one
  H3|2 conditional entropy given the previous two
and, over the codebook (Zipf-weighted where stated):
  pre_m   number of distinct length-m prefixes among the K_top codewords (in the hierarchical source the
          first m primitives are one level-1 macro, so there are at most K of them)
  sub_m   number of distinct aligned length-m blocks over all codewords
"""
import argparse, math, random
from collections import Counter
from .data import MacroSource

CONFIGS = [(2, 16, 16, 8), (2, 16, 256, 4), (3, 16, 256, 4), (3, 16, 1024, 4), (4, 16, 256, 2), (4, 16, 1024, 2)]


def cond_entropy(stream, order):
    ctx, joint = Counter(), Counter()
    for i in range(order, len(stream)):
        c = tuple(stream[i - order:i])
        ctx[c] += 1
        joint[c + (stream[i],)] += 1
    n = sum(joint.values())
    h = -sum(v / n * math.log2(v / n) for v in joint.values())
    hc = -sum(v / n * math.log2(v / n) for v in ctx.values()) if order else 0.0
    return h - hc


def stats(src, n_tokens, seed=123):
    rng = random.Random(seed)
    stream = []
    while len(stream) < n_tokens:
        for r in rng.choices(range(src.K_top), weights=src.probs, k=src.n_top):
            stream.extend(src.codebook[r])
    m = src.m
    pre = len({c[:m] for c in src.codebook})
    sub = len({c[i:i + m] for c in src.codebook for i in range(0, len(c), m)})
    return {"H1": cond_entropy(stream, 0), "H2|1": cond_entropy(stream, 1), "H3|2": cond_entropy(stream, 2),
            "pre_m": pre, "sub_m": sub}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=2_000_000)
    p.add_argument("--src_seeds", default="0")
    a = p.parse_args()
    print("| (D,K_top) | src_seed | source | desc. bits | H1 | H2|1 | H3|2 | distinct m-prefixes | distinct aligned m-blocks |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (D, K, Kt, nt) in CONFIGS:
        for ss in [int(x) for x in a.src_seeds.split(",")]:
            for flat in ([0, 1, 2] if D >= 3 else [0, 1]):
                src = MacroSource(k=8, K=K, m=3, D=D, zipf_s=1.0, n_top=nt, flat=flat, seed=ss, K_top=Kt)
                s = stats(src, a.tokens)
                print(f"| ({D},{Kt}) | {ss} | {['hier', 'flat', 'block-flat'][flat]} | {src.description_bits():.0f} | {s['H1']:.3f} | {s['H2|1']:.3f} | "
                      f"{s['H3|2']:.3f} | {s['pre_m']} | {s['sub_m']} |", flush=True)


if __name__ == "__main__":
    main()
