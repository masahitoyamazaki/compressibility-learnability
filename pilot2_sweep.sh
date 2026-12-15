#!/bin/bash
# Pilot v2: d-matched contrast Z^4 vs H_3 (UT3), with val split + novel/fixed-L test sets;
# E1 with wide top level (D=3, K=16, K_top=256) -> ~6x description-length gap at equal entropy.
PY=~/.venvs/ccl/bin/python
OUT=runs/pilot2; mkdir -p $OUT
for L in 8 16 24; do for G in Z4 UT3; do for N in 256 512 1024 2048 4096 8192 16384; do
  f=$OUT/g_${G}_L${L}_N${N}.json; [ -f $f ] && continue
  $PY -m ccl.train --task group --group $G --L $L --n_train $N --steps 3000 --eval_every 250 --out $f
done; done; done
for N in 256 1024 4096 16384; do for F in 0 1; do
  f=$OUT/m_D3Kt256_flat${F}_N${N}.json; [ -f $f ] && continue
  $PY -m ccl.train --task macro --D 3 --K 16 --K_top 256 --n_top 4 --flat $F --n_train $N --steps 4000 --eval_every 250 --out $f
done; done
echo PILOT2_DONE
