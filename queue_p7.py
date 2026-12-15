"""Package 7: fill the empty cells of the paper figures. Protocol II (20k steps, lr 1e-3, no early stopping).
  a  T-nf panel at L=24 for Z2, Z4, F2, Lamplighter, BS12 (fig:nstar had L=24 only for UT3)          2 seeds, N=2^8..2^17
  b  UT4 T-nf at L=24, 32 (Protocol II had only L=8,16)                                              3 seeds, N=2^8..2^19
  c  extend N to 2^18, 2^19 where N* was censored at 2^17 (Lamplighter L=32, BS12 L=32)             2 seeds
  d  UT5 output variants (scaffold; fig:scaffold had only UT3/UT4)                                   3 seeds, L=8,16, N=2^8..2^19
"""
PY = "~/.venvs/ccl/bin/python -m ccl.train"
BASE = "--device cuda --eval_every 1000 --patience 0 --epochs 0 --compile reduce-overhead --steps 20000"
N17 = [2 ** k for k in range(8, 18)]
N19 = [2 ** k for k in range(8, 20)]
J = []
for s in [0, 1]:
    for G in ["Z2", "Z4", "F2", "Lamplighter", "BS12"]:
        for N in N17:
            J.append(f"{PY} --task group --group {G} --L 24 --n_train {N} --target nf --seed {s} {BASE} --out runs/p7a/{G}_L24_N{N}_s{s}.json")
    for G in ["Lamplighter", "BS12"]:
        for N in [2 ** 18, 2 ** 19]:
            J.append(f"{PY} --task group --group {G} --L 32 --n_train {N} --target nf --seed {s} {BASE} --out runs/p7c/{G}_L32_N{N}_s{s}.json")
for s in [0, 1, 2]:
    for L in [24, 32]:
        for N in N19:
            J.append(f"{PY} --task group --group UT4 --L {L} --n_train {N} --target nf --seed {s} {BASE} --out runs/p7b/UT4_L{L}_N{N}_s{s}.json")
for s in [0, 1, 2]:
    for L in [8, 16]:
        for t in ["nf", "abfirst", "byweight", "center", "center_hint", "hint_all"]:
            for N in N19:
                J.append(f"{PY} --task group --group UT5 --L {L} --n_train {N} --target {t} --seed {s} {BASE} --out runs/p7d/UT5_{t}_L{L}_N{N}_s{s}.json")
open("queue/p7_0fill.txt", "w").write("\n".join(J) + "\n"); print(len(J))
