"""Package 8: re-evaluation of the scaffold experiments with a common metric (review of v0.7).
Protocol II (20k steps, lr 1e-3). Every run adds --gen_eval 1: free-running greedy decoding of the best
checkpoint on the fixed-length test, giving top-coordinate accuracy from the model's own output (overall and
on words with a nonzero top coordinate), whole-output exact match and per-field accuracy.
  a  UT3 L=16, all 6 output variants, 3 seeds, N=2^8..2^17
  b  UT4 L=8,16, all 6 variants, 3 seeds, N=2^8..2^19; models at N=2^17 saved for probing (same checkpoints)
  c  UT5 L=8,16, all 6 variants, 3 seeds, N=2^8..2^19
  d  UT5 layer ablations: output only weight-2 / weight-3 / weights 2+3 / weights 1+2 before the top coordinate
"""
PY = "~/.venvs/ccl/bin/python -m ccl.train"
BASE = "--device cuda --eval_every 1000 --patience 0 --epochs 0 --compile reduce-overhead --steps 20000 --gen_eval 1"
V = ["nf", "abfirst", "byweight", "center", "center_hint", "hint_all"]
N17 = [2 ** k for k in range(8, 18)]
N19 = [2 ** k for k in range(8, 20)]
J = []
for s in [0, 1, 2]:
    for t in V:
        for N in N17:
            J.append(f"{PY} --task group --group UT3 --L 16 --n_train {N} --target {t} --seed {s} {BASE} --out runs/p8a/UT3_{t}_L16_N{N}_s{s}.json")
    for L in [8, 16]:
        for t in V:
            for N in N19:
                sv = f" --save_model runs/p8probe/UT4_{t}_L{L}_s{s}.pt" if N == 2 ** 17 else ""
                J.append(f"{PY} --task group --group UT4 --L {L} --n_train {N} --target {t} --seed {s} {BASE}{sv} --out runs/p8b/UT4_{t}_L{L}_N{N}_s{s}.json")
    for L in [8, 16]:
        for t in V + ["lay_2", "lay_3", "lay_23", "lay_12"]:
            for N in N19:
                d = "p8c" if t in V else "p8d"
                J.append(f"{PY} --task group --group UT5 --L {L} --n_train {N} --target {t} --seed {s} {BASE} --out runs/{d}/UT5_{t}_L{L}_N{N}_s{s}.json")
open("queue/p8_0reeval.txt", "w").write("\n".join(J) + "\n"); print(len(J))
