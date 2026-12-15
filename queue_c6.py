"""Write the C6 job files (larger models; paper claim C6).

    python queue_c6.py 512 1e-3 > queue/c6_d512.txt     # ~25M parameters (512 x 8, 8 heads)
    python queue_c6.py 768 3e-4 > queue/c6_d768.txt     # ~85M parameters (768 x 12, 12 heads)

Learning rates were chosen by a calibration on UT4 L16 nf N=2^15 and UT3 L16 nf N=2^13
(lr in {1e-4, 3e-4, 1e-3}, seed 0, 20k steps; runs/c6cal/). Everything else is Protocol II.
Best exact (1e-4 / 3e-4 / 1e-3):  25M  UT3 .907/.922/.956  UT4 .978/.974/.983  -> 1e-3
                                  85M  UT3 .836/.904/.917  UT4 .960/.968/.936  -> 3e-4
The 85M runs on gpu-ut add --compile reduce-overhead (no effect on results).
"""
import sys

ARCH = {512: (8, 8), 768: (12, 12)}
d, lr = int(sys.argv[1]), sys.argv[2]
layers, heads = ARCH[d]
PY = "~/.venvs/ccl/bin/python -m ccl.train"
cells = [(g, L, "nf") for g in ("Z6", "UT3", "UT4", "UT5") for L in (8, 16)]
cells += [("UT4", 16, "center"), ("UT4", 16, "topfirst")]
for s in (0, 1, 2):
    for G, L, t in cells:
        for k in range(8, 20):
            N = 2 ** k
            print(f"{PY} --task group --group {G} --L {L} --n_train {N} --target {t} --gen_eval 1 --seed {s} "
                  f"--device cuda --eval_every 1000 --patience 0 --epochs 0 --steps 20000 --lr {lr} "
                  f"--d {d} --layers {layers} --heads {heads} --out runs/c6/{G}_{t}_L{L}_N{N}_d{d}_s{s}.json")
