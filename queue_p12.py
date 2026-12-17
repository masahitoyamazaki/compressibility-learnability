"""Package 12: T-nf on positive monoids (words over the generators only, no inverse letters).

    python queue_p12.py > queue/p12_positive.txt

Aksenov et al. (2603.20396, Sec. 4.3) model mathematics with monoids rather than groups, because in a group
nearly cancelling macros make every element short ("cancellation trick"). Our word problems use groups, so their
inputs contain cancellation. Package 12 repeats the T-nf cells of the Protocol II panel with --positive 1, i.e. on
the positive monoids of Z^4, H_3 = UT_3, UT_4 and UT_5 (for UT_3 this is the nonnegative Heisenberg monoid),
to test whether the ordering of the groups depends on cancellation.

Same model and protocol as the group baselines (p4i for Z^4, p3B/p8a/p9b for UT_3, p3B/p4probe/p8b for UT_4,
p7d/p8c for UT_5): 128 x 4, lr 1e-3, 20k steps, no early stopping, N = 2^8 .. 2^19, seeds 0-2.
"""
PY = "~/.venvs/ccl/bin/python -m ccl.train"
BASE = "--device cuda --eval_every 1000 --patience 0 --epochs 0 --steps 20000 --compile reduce-overhead"
for s in (0, 1, 2):
    for G in ("Z4", "UT3", "UT4", "UT5"):
        for L in (8, 16):
            for k in range(8, 20):
                N = 2 ** k
                print(f"{PY} --task group --group {G} --L {L} --target nf --positive 1 --n_train {N} --seed {s} {BASE} "
                      f"--out runs/p12/{G}_pos_L{L}_N{N}_s{s}.json")
