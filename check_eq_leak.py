"""T-eq one-word leak (paper sec:teq, "One word alone"): majority-label lookup from the element of u.
Run from research/: python check_eq_leak.py  (no GPU; builds the eq pools, a few minutes per group).
Output 2026-12-15: F2 L8 0.647, F2 L12 0.598, Lamplighter L8/L12 0.566, UT3 L8 0.542, BS12 L8 0.519."""
import sys, collections, numpy as np
sys.path.insert(0, ".")
from ccl.data import eq_pool, build_eq_dataset, group_vocab, SEP
from ccl.groups import get_group
v = group_vocab(eq=True); yes = v.stoi["yes"]
cache = "runs/cache"
for gname, L in [("F2", 8), ("F2", 12), ("Lamplighter", 8), ("Lamplighter", 12), ("UT3", 8), ("BS12", 8)]:
    G = get_group(gname)
    ptr = eq_pool(G, L, 11, 1 << 18, cache_dir=cache); pte = eq_pool(G, L, 33, 1 << 13, cache_dir=cache)
    def first(ds):
        out = []
        for t, _ in ds:
            s = t.index(SEP); out.append((tuple(t[1:s]), t[-2] == yes))
        return out
    tr = first(build_eq_dataset(ptr, 1 << 17, 10000, v)); te = first(build_eq_dataset(pte, 2048, 99999, v))
    # Bayes-optimal one-word predictor using the ELEMENT of u (normal form), fitted on train
    def key(w): x = G.eval([ {**{v.stoi[f"x{i}"]: 2*i for i in range(6)}, **{v.stoi[f"X{i}"]: 2*i+1 for i in range(6)}}[c] for c in w]); return G.normal_form(x)
    cnt = collections.defaultdict(lambda: [0, 0])
    for w, y in tr: cnt[key(w)][y] += 1
    acc = np.mean([ (cnt[key(w)][1] >= cnt[key(w)][0]) == y if key(w) in cnt else (y == True) * 0 + 0.5 for w, y in te])
    # hypothesis: share of test-positive first words whose element never occurs in train negatives
    only_pos = np.mean([cnt[key(w)][0] == 0 for w, y in te if y])
    only_neg = np.mean([cnt[key(w)][1] == 0 for w, y in te if not y])
    print(f"{gname} L={L}: element-of-u predictor acc={acc:.3f}; test positives whose element never appears in a train negative={only_pos:.2f}; test negatives whose element never in a train positive={only_neg:.2f}", flush=True)
