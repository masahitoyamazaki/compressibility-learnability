"""Finite-length coverage baselines under the *actual* training distribution.

Training words: length uniform in {1..L}, letters uniform (data.sample_word, fixed_length=False).
Test words: fixed length L (as in the fixedL test of train.py).

A *joint coverage* learner answers a test word correctly iff its exact target (normal form) occurred
among the training targets (H2a).  A *coordinate-wise coverage* learner answers correctly iff, for every
output coordinate, the test value occurred at that coordinate in training (H2a'; Z^k and UT_n only,
coordinates = the serialized entries).  We stream training words and record both accuracies at N = 2^k.

    python -m ccl.coverage --group UT4 --L 16 --nmax_log2 22 --out runs/cov/UT4_L16.json
"""
import argparse, json, random, time
import numpy as np
from .groups import get_group, Zk, UT


def batch_eval(G, words, lens):
    """Vectorized evaluation for Z^k and UT_n. words: (B, L) int, lens: (B,). Returns (B, n_coords) int64."""
    B, L = words.shape
    gen, inv = words // 2, words % 2
    s = np.where(inv == 1, -1, 1)
    if isinstance(G, Zk):
        v = s * (np.arange(L)[None, :] < lens[:, None])
        return np.stack([(v * (gen == i)).sum(1) for i in range(G.k)], 1).astype(np.int64)
    n = G.n
    M = np.tile(np.eye(n, dtype=np.int64), (B, 1, 1))
    ar = np.arange(B)
    for t in range(L):
        act = t < lens
        g = gen[:, t]
        upd = M[ar, :, g] * (s[:, t] * act)[:, None]       # s * column g, zero if inactive
        M[ar, :, g + 1] += upd
    return np.stack([M[:, i, j] for (i, j) in G.idx], 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True)
    p.add_argument("--L", type=int, required=True)
    p.add_argument("--nmax_log2", type=int, default=22)
    p.add_argument("--n_test", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=1 << 15)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    G = get_group(a.group)
    vec = isinstance(G, (Zk, UT))
    rng = np.random.default_rng(a.seed)
    k2 = 2 * G.n_gens
    t0 = time.time()

    # ---- test set (fixed length L)
    if vec:
        T = batch_eval(G, rng.integers(0, k2, (a.n_test, a.L)), np.full(a.n_test, a.L))
        tkeys = [r.tobytes() for r in T]
    else:
        prng = random.Random(a.seed + 77)
        tkeys = [tuple(G.nf_tokens(G.eval([prng.randrange(k2) for _ in range(a.L)]))) for _ in range(a.n_test)]
    pos = {}
    for i, k in enumerate(tkeys):
        pos.setdefault(k, []).append(i)
    joint = np.zeros(a.n_test, bool)
    if vec:
        span = 2 * a.L ** max(1, G.n - 1 if isinstance(G, UT) else 1) + 1   # |coord| <= L^(weight) bound
        encode = lambda X: ((X + span // 2) * (span ** np.arange(X.shape[1]))).sum(1) if span ** X.shape[1] < 2 ** 62 \
            else np.array([hash(r.tobytes()) for r in X])
        ttest = encode(T)
        need = [set(T[:, c].tolist()) for c in range(T.shape[1])]
        seen = [set() for _ in range(T.shape[1])]

    out, done, next_ck = [], 0, 1
    prng = random.Random(a.seed + 1)
    while done < (1 << a.nmax_log2):
        B = min(a.chunk, (1 << a.nmax_log2) - done, max(next_ck - done, 1))
        if vec:
            lens = rng.integers(1, a.L + 1, B)
            X = batch_eval(G, rng.integers(0, k2, (B, a.L)), lens)
            joint |= np.isin(ttest, encode(X))
            for c in range(X.shape[1]):
                seen[c].update(set(np.unique(X[:, c]).tolist()) & need[c])
        else:
            for _ in range(B):
                w = [prng.randrange(k2) for _ in range(prng.randint(1, a.L))]
                idx = pos.get(tuple(G.nf_tokens(G.eval(w))))
                if idx is not None:
                    joint[idx] = True
        done += B
        if done == next_ck:
            rec = {"N": done, "joint": float(joint.mean())}
            if vec:
                ok = np.ones(a.n_test, bool)
                for c in range(T.shape[1]):
                    ok &= np.isin(T[:, c], list(seen[c]))
                rec["coord"] = float(ok.mean())
            out.append(rec)
            next_ck *= 2
    json.dump({"group": a.group, "L": a.L, "n_test": a.n_test, "seed": a.seed, "train_len": "uniform 1..L",
               "curve": out, "seconds": time.time() - t0}, open(a.out, "w"))


if __name__ == "__main__":
    main()
