"""Package 2 (after RESULTS_P1.md):
 (A) T-eq: binary 'u == v in G?' for independent random words of length L.
     Positives are collisions; negatives share the abelianization (non-abelian G).
     This removes the output-length confound of T-nf.
 (B) Capacity check for the T-nf cells censored in P1: d256x6, plus d128x4 with the N ceiling raised to 2^19.
Seed-major order, so partial results are usable early. Resumable (existing outputs are skipped).

  python precompute_pools.py 16                 # pool precompute (CPU only)
  python gpu_sweep_p2.py > p2_cmds.txt
"""
import itertools, sys
PY = "~/.venvs/ccl/bin/python"
# later flags override earlier ones (argparse), so task-specific args come after COMMON
COMMON = ("--epochs 100 --min_steps 5000 --patience 5 --eval_every 1000 "
          "--compile reduce-overhead --device cuda")
Ls = [4, 6, 8, 12, 16, 24, 32]
eq_groups = ["Z2", "Z4", "UT3", "F2", "BS12", "Lamplighter"]
cap_groups = ["UT4", "UT5", "BS12", "Lamplighter"]
cap_Ls = [12, 16, 24, 32]

def job(out, args):
    return f"[ -f {out} ] || {PY} -m ccl.train {COMMON} {args} --out {out} > /dev/null 2>> runs/p2_err.txt"

if __name__ == "__main__":
  for s in (0, 1, 2):
      for G, L, k in itertools.product(eq_groups, Ls, range(8, 18)):
          N = 2 ** k
          print(job(f"runs/p2eq/{G}_L{L}_N{N}_s{s}.json",
                    f"--task eq --group {G} --L {L} --n_train {N} --steps 20000 --min_steps 10000 --patience 10 --seed {s}"))
      for G, L, k in itertools.product(cap_groups, cap_Ls, range(12, 20)):
          N = 2 ** k
          print(job(f"runs/p2cap/{G}_L{L}_N{N}_d256x6_s{s}.json",
                    f"--task group --group {G} --L {L} --n_train {N} --steps 40000 --d 256 --layers 6 --heads 8 --seed {s}"))
      for G, L, k in itertools.product(cap_groups, cap_Ls, (18, 19)):
          N = 2 ** k
          print(job(f"runs/p2cap/{G}_L{L}_N{N}_d128x4_s{s}.json",
                    f"--task group --group {G} --L {L} --n_train {N} --steps 40000 --seed {s}"))
