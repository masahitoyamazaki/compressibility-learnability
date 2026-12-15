"""Emit the full Track-A sweep as one shell command per line (for a GPU cluster / job array).

  python make_sweep.py > sweep_commands.txt
  # then e.g.:  cat sweep_commands.txt | xargs -P 8 -I{} sh -c "{}"

Design (see research_brief v0.2):
  E2 main: N*(L) — for each group and word length L, train at log-spaced N and find the
           smallest N reaching 90% exact match. Prediction H2a: N*(L) ∝ L^{d/2}.
  E1 main: excess loss vs N for hierarchical vs flat codebooks over depth D.
"""
import itertools

PY = "python"
STEPS = 20000
SEEDS = [0, 1, 2]

groups = ["Z2", "Z3", "Z4", "Z6", "UT3", "UT4", "F2", "BS12", "Lamplighter", "S4", "A5"]
Ls = [4, 6, 8, 12, 16, 24, 32]
Ns = [2 ** k for k in range(8, 20)]        # 256 ... 524288
model_sizes = [(128, 4), (256, 6)]         # (d, layers) — check the d-dependence is not a capacity artifact

for G, L, N, (d, nl), s in itertools.product(groups, Ls, Ns, model_sizes, SEEDS):
    out = f"runs/e2/{G}_L{L}_N{N}_d{d}x{nl}_s{s}.json"
    print(f"{PY} -m ccl.train --task group --group {G} --L {L} --n_train {N} --steps {STEPS} "
          f"--d {d} --layers {nl} --seed {s} --eval_every 1000 --out {out}")

# E1: (D, K, K_top, n_top). K_top >> K gives a large hierarchical/flat description-length gap at equal entropy.
E1_CFGS = [(2, 16, 16, 8), (2, 16, 256, 4), (3, 16, 256, 4), (3, 16, 1024, 4)]
for (D, K, Kt, nt), flat, N, zipf, s in itertools.product(E1_CFGS, [0, 1], [2 ** k for k in range(8, 18)], [0.5, 1.0, 1.5], SEEDS):
    out = f"runs/e1/D{D}_K{K}_Kt{Kt}_flat{flat}_z{zipf}_N{N}_s{s}.json"
    print(f"{PY} -m ccl.train --task macro --D {D} --m 3 --K {K} --K_top {Kt} --n_top {nt} --k 8 --zipf {zipf} "
          f"--flat {flat} --n_train {N} --steps {STEPS} --seed {s} --eval_every 1000 --out {out}")
