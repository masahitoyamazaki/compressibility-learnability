#!/bin/bash
# Pilot P2 (local, Apple M2/MPS). Purpose: validate the pipeline end to end and look for a first
# qualitative signal. NOT the real sweep (that goes to the collaborator's GPUs).
# Usage: bash pilot_sweep.sh  (from research/)
PY=${PY:-$HOME/.venvs/ccl/bin/python}
OUT=runs/pilot
mkdir -p $OUT
STEPS=2000
# E2: sample complexity at two word lengths, groups with growth deg 2, 4, 4 (Heisenberg), exp
for L in 8 16; do
  for G in Z2 UT3 Z4 F2 BS12; do
    for N in 512 2048 8192; do
      f=$OUT/g_${G}_L${L}_N${N}.json
      [ -f $f ] && continue
      $PY -m ccl.train --task group --group $G --L $L --n_train $N --steps $STEPS --eval_every 250 --out $f 2>/dev/null | tail -1
    done
  done
done
# E1: hierarchical vs flat codebook (same entropy, same codeword lengths)
for FLAT in 0 1; do
  for N in 256 1024 4096; do
    f=$OUT/m_flat${FLAT}_N${N}.json
    [ -f $f ] && continue
    $PY -m ccl.train --task macro --D 2 --m 3 --K 16 --k 8 --flat $FLAT --n_train $N --steps $STEPS --eval_every 250 --out $f 2>/dev/null | tail -1
  done
done
echo PILOT_DONE
