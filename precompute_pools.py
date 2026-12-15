"""Precompute T-eq pools (train/val/test) for all (group, L) in parallel, so sweep jobs only load them."""
import itertools, sys
from multiprocessing import Pool
from ccl.groups import get_group
from ccl.data import eq_pool
from gpu_sweep_p2 import eq_groups, Ls

def work(args):
    G, L, s, t = args
    p = eq_pool(get_group(G), L, s, t, cache_dir="runs/cache")
    return G, L, s, len(p["key"]), int(p["pairs"])

if __name__ == "__main__":
    jobs = [(G, L, s, t) for G, L in itertools.product(eq_groups, Ls)
            for s, t in ((11, 1 << 18), (22, 1 << 13), (33, 1 << 13))]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as pool:
        for r in pool.imap_unordered(work, jobs):
            print(*r, flush=True)
