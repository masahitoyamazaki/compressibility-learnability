# Summary of runs/pilot  (36 runs)

## E2 group word problems: `exact` at the selected checkpoint (N* threshold 0.9)

| group | growth | d | L | N=512 | N=2048 | N=8192 | N* | test∩train |
|---|---|---|---|---|---|---|---|---|
| Z2 | poly | 2 | 8 | 0.969 | 1.000 | 1.000 | <=512 | 0.61 |
| Z2 | poly | 2 | 16 | 0.917 | 0.997 | 0.998 | <=512 | 0.27 |
| UT3 | poly | 4 | 8 | 0.648 | 0.926 | 0.995 | 1796 | 0.61 |
| UT3 | poly | 4 | 16 | 0.314 | 0.746 | 0.981 | 5080 | 0.27 |
| Z4 | poly | 4 | 8 | 0.958 | 0.998 | 0.999 | <=512 | 0.39 |
| Z4 | poly | 4 | 16 | 0.851 | 0.991 | 0.999 | 831 | 0.18 |
| BS12 | exp | None | 8 | 0.538 | 0.797 | 0.944 | 5392 | 0.61 |
| BS12 | exp | None | 16 | 0.245 | 0.427 | 0.800 | >8192 | 0.27 |
| F2 | exp | None | 8 | 0.583 | 0.892 | 0.991 | 2288 | 0.61 |
| F2 | exp | None | 16 | 0.306 | 0.510 | 0.919 | 7670 | 0.27 |

## N*(L) power-law fits  (N* ∝ L^kappa, uncensored points only)

| metric | group | points | kappa |
|---|---|---|---|
| exact | F2 | 2 | 1.75 |
| exact | UT3 | 2 | 1.50 |

## E1 macro corpora: excess loss above true entropy (bits per sample)

| codebook | description bits | H(sample) bits | N | excess bits/sample |
|---|---|---|---|---|
| D2 K16 Ktop16 hierarchical | 336 | 27.2 | 256 | 10.97 |
| D2 K16 Ktop16 hierarchical | 336 | 27.2 | 1024 | 2.22 |
| D2 K16 Ktop16 hierarchical | 336 | 27.2 | 4096 | 0.31 |
| D2 K16 Ktop16 flat (control) | 432 | 27.2 | 256 | 16.72 |
| D2 K16 Ktop16 flat (control) | 432 | 27.2 | 1024 | 1.58 |
| D2 K16 Ktop16 flat (control) | 432 | 27.2 | 4096 | 0.24 |
