"""Package 1 for a single GPU box: N*(L) for the polynomial-growth panel (test of H2a / H2b / H2a'),
then exponential-growth groups. Ordered seed-major so partial results are usable early.

Throughput notes (H100 NVL, 0.8M-param model): the bottlenecks were kernel-launch overhead and FP32 matmuls.
  --compile reduce-overhead (CUDA graphs): 3.2x per job; TF32 is enabled in train.py on CUDA;
  NVIDIA MPS lets ~24 processes share the GPU. Step budget = 100 epochs clipped to [5000, 20000],
  with early stopping (patience 5 evals) once val exact match plateaus or reaches 0.999.

  ./run_p1.sh        # starts MPS + the sweep under nohup; resumable (existing outputs are skipped)
"""
import itertools
PY = "~/.venvs/ccl/bin/python"
STEPS, EVAL = 20000, 1000
poly = ["Z2", "Z3", "Z4", "Z6", "UT3", "UT4", "UT5"]
expo = ["F2", "BS12", "Lamplighter"]
Ls = [4, 6, 8, 12, 16, 24, 32]
Ns = [2 ** k for k in range(8, 18)]
for groups in (poly, expo):
    for s in (0, 1, 2):
        for G, L, N in itertools.product(groups, Ls, Ns):
            out = f"runs/p1/{G}_L{L}_N{N}_s{s}.json"
            print(f"[ -f {out} ] || {PY} -m ccl.train --task group --group {G} --L {L} --n_train {N} "
                  f"--steps {STEPS} --epochs 100 --min_steps 5000 --patience 5 --eval_every {EVAL} "
                  f"--compile reduce-overhead --seed {s} --device cuda --out {out} > /dev/null 2>> runs/p1_err.txt")
