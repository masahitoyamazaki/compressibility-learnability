# Evaluation: complete, reproducible procedures

How every reported number is obtained from trained models: evaluation sets, metrics, checkpoint
selection, aggregation over seeds and N, baselines and auxiliary analyses, and which runs and
quantity enter each table/figure. Mirrors the appendix "Evaluation: complete procedures" of the
paper. Data: `DATA_GENERATION.md`. Model and training: `TRAINING.md`.
If this file and the code disagree, the code is authoritative.

---

## 0. Where things are in the code

| What | Code |
|---|---|
| Periodic evaluation, metrics | `ccl/train.py`: `seq_losses`, `evaluate`, `field_exact` |
| Checkpoint selection (`best`, `best_nll`) | `ccl/train.py` `main()` training loop |
| Free-running greedy eval / T-eq via NF | `ccl/train.py`: `gen_eval`, `eq_pipe_eval`; one-sided: `eq_one_side` |
| N\* interpolation | `ccl/analyze.py`: `n_star` |
| Seed-mean N\*(L) tables, κ, per-seed spread | `ccl/analyze_nstar.py` |
| Median-seed tables | `ccl/analyze_p3.py` (`nstar_table`, `kappa`), `ccl/analyze_p4.py`, `ccl/analyze_p5.py` |
| Figures | `make_figures.py` → `../paper/figures/*.pdf` |
| Coverage baselines | `ccl/coverage.py` (runs → `runs/cov/`), `ccl/analyze_cov.py` |
| E1 local statistics | `ccl/analyze_e1_local.py` (→ `runs/e1_local_stats.md`) |
| Linear probes | `ccl/probe_ut4.py` (→ `runs/p4probe_table.md`, `runs/p8probe_table.md`) |
| (not used in the paper) Cagnetta-type exponents | `ccl/e1_nulls.py` |

---

## 1. Evaluation sets

Generated as in `DATA_GENERATION.md`; seeds fixed (§1.1 there); independent of run seed `s` and of N.

| Set | JSON prefix | Size | Content |
|---|---|---|---|
| validation | `val_` | 1024 | training distribution; used **only** for checkpoint selection (and early stopping in the early-stopping protocol) |
| test | (none) | 2048 | training distribution. T-nf: lengths uniform 1..L. T-eq: pairs from test pool (c=33). E1: source samples. Chain: top-level samples only |
| fixed-length | `fixedL_` | 2048 | T-nf words of length exactly L (seed 77777). Default view for N\* |
| novel | `novel_` | varies | T-nf / T-eq test examples whose full token sequence (input and target) does not occur in training (equivalent to an unseen input except in the one-word T-eq control, where one word can carry either label); size `meta.novel_n` |
| novel statements | `gen_` | 2048 | chain source (`--gen_test`), new top-level macros not in training |

Also recorded: `meta.test_overlap_frac`, `meta.<set>_overlap_frac` (fraction of inputs seen in training).

---

## 2. Metrics (`ccl/train.py`)

Model in `eval()` mode, batches of 512. T(x) = target positions of sequence x (loss mask = 1).

- **NLL** `nll_bits_per_seq`: Σ_{i∈T(x)} −log2 p(t_{i+1} | t_≤i), averaged over the set.
  `nll_bits_per_tok`: total / total number of target positions.
- **Excess** `excess_bits_per_seq` (test only): `nll_bits_per_seq` − exact entropy per sequence
  (E1: n_top·H(p); chain: H(p); E2: 0). = KL(source‖model) ≥ 0 up to finite-test-set noise.
- **Exact match** `exact` (teacher forcing): a sequence counts iff at every i ∈ T(x) the argmax
  (ties → lowest token id, `torch.argmax`) equals t_{i+1}. Equal to greedy-decoding exact match
  (if all teacher-forced predictions are right, greedy reproduces the answer; otherwise both fail at
  the first wrong position). For T-eq this is the accuracy of the `yes`/`no` token (+ `<eos>`).
- **Per-field exact** `fixedL_field_exact` (T-nf): output split at `,` (and `|` for non-`nf`
  targets); a field is correct iff all its tokens are (teacher forcing). For UT_n `nf`: matrix
  entries in row-major order.

---

## 3. When, and on which checkpoint

Evaluated every 1000 updates and after the last update, on all sets.

- `best`: max `val_exact`; ties → lower `val_nll_bits_per_seq`; exact tie → earlier evaluation.
  **Used for E2.**
- `best_nll`: min `val_nll_bits_per_seq`. **Used for E1 and the chain source.**
- Reported test numbers = values recorded on test / fixedL / novel / gen **at** the selected
  evaluation. Test sets never influence selection.

### 3.1 Free-running evaluation (`--gen_eval 1`; `meta.fixedL_gen`)
Weights of `best` restored. For each fixed-length test word: greedy generation after the input, for
(longest gold answer in the batch + 4) tokens, cut at first `<eos>`. Top coordinate read from the
generated tokens at its place in the variant's format (`topfirst`: first field; `nf` for UT_n:
entry (1,n); other variants: last field; `|` treated as a field separator). Correct iff equal to
gold as a string. Reports `exact`, `top_acc`, `top_acc_nonzero` (words with top ≠ 0; headline
metric of Table "One metric for all output variants" and Fig. "scaffold"), `field_acc`.

### 3.2 T-eq through normal forms (`--eq_pipe_eval 1`; `meta.eq_pipe`)
T-nf `nf` model, best weights. Pairs = T-eq test pairs (pool c=33, T=2^13; `build_eq_dataset`
seed 99999, n_test). Generate both NFs greedily; `yes` iff identical token strings. Reports
`acc`, `acc_pos`, `acc_neg`, `nf_exact_word`, `both_nf_exact`.

### 3.3 One-sided control (`--eq_one_side 1`)
T-eq with the second word removed (train and test); accuracy above 0.5 = label leakage from one word.

---

## 4. Aggregation over seeds and N

- **Curves**: for a configuration and each grid N, collect the selected quantity over run seeds;
  seed-**mean** curve (`analyze_nstar.py`) or seed-**median** curve (`analyze_p3.py`,
  `analyze_p4.py`, `analyze_cov.py`, `make_figures.py`). Which one per table: §7.
- **N\*** (`n_star`, threshold 0.9): first grid N_1 with curve ≥ 0.9; with previous grid point N_0
  (value a_0 < 0.9 ≤ a_1): `log N* = log N_0 + (0.9 − a_0)/(a_1 − a_0) · (log N_1 − log N_0)`.
  Never reaches 0.9 → censored (`> N_max`). Already ≥ 0.9 at smallest N → grid floor (`≤ N_min`).
  Later dips below 0.9 are ignored (first crossing).
- **Per-seed N\*_s**: same on one seed's curve (seeds matched by `args.seed`); spread = std of
  log2 N\*_s over seeds that reach 0.9; `[k/n]` = censored seeds.
- **κ**: least-squares slope of log N\* vs log L over L with finite, non-floor N\* (≥ 3 points);
  report the fitted L-range (κ is range-sensitive).
- **N_2 (E1)**: N where the median-seed excess curve falls to 2 bits/sample, interpolated linearly in
  log N **and** log(excess) between the bracketing grid points (`ccl/analyze_e1_cost.py`, also used
  for the block-flat table in `runs/p9_tables.md`), e.g. (D,K_top)=(3,1024): 6.0k hier / 11.5k flat.
- **Plot conventions**: Fig. N\*: floor plotted at N_min; censored = open marker at N_max + upward
  arrow. Fig. E1: excess < 0.05 drawn at 0.05. Fig. scaffold: band = min..max over seeds.

---

## 5. Baselines and auxiliary analyses

### 5.1 Finite-length coverage baselines (`ccl/coverage.py`, `ccl/analyze_cov.py`)
```
python -m ccl.coverage --group UT4 --L 16 --nmax_log2 23 --seed 0 --out runs/cov/UT4_L16_s0.json
```
Run for all 12 groups × L ∈ {4,8,16,24,32} × seed ∈ {0,1,2} (180 files in `runs/cov/`).
1. Test: 20000 words of length exactly L, uniform letters. Training stream: words as in T-nf
   training (length uniform 1..L, uniform letters). Z^d, UT_n: both from
   `np.random.default_rng(seed)` (test first; training in chunks of 2^15, each chunk draws B
   lengths and B×L letters, letters beyond the length ignored). Other groups: test from
   `random.Random(seed+77)`, stream from `random.Random(seed+1)`.
2. Joint coverage at N: fraction of test words whose NF occurs among the NFs of the first N
   training words (= memorizing learner).
3. Coordinate-wise coverage at N (Z^d, UT_n): fraction of test words such that every coordinate's
   test value occurs at that coordinate among the first N training words.
4. Recorded at N = 2^0..2^23; per-seed baseline N\* by `n_star` (0.9); report median over 3 seeds;
   joint coverage that never reaches 0.9: report median accuracy at 2^23.
Paper's measured column = N\* of Table "N\*(L)" (package 1).

### 5.2 E1 local statistics (`python -m ccl.analyze_e1_local --src_seeds 0,1,2`)
Per source (configs (2,16),(2,256),(3,256),(3,1024),(4,256),(4,1024); hier, flat, and block-flat for
D ≥ 3): concatenate samples from `random.Random(123)` into a stream of ≥ 2,000,000 tokens
(cross-sample transitions included). Plug-in H1, H2|1, H3|2 from empirical counts. Over the
codebook: number of distinct length-m prefixes, number of distinct aligned length-m blocks.

### 5.3 E1 cost versus description length (`python -m ccl.analyze_e1_cost > runs/e1_cost.md`)
For every E1 source of generator seed 0 (28 hierarchical and flat sources): N_2 as in §4, and
C = ∫₀^{2^17} excess(N) dN by the trapezoidal rule on the grid of N, with the excess at N = 2^8
extended down to N = 0. Least-squares fits of log N_2 and log C against log B (B = description
bits) give N_2 ∝ B^0.35 and C ∝ B^0.48; C/B for every source is listed.

### 5.4 Linear probes (`python -m ccl.probe_ut4 'runs/p8probe/*.pt'`)
6000 fixed-length UT4 words, `build_group_dataset(G, 6000, L, 4242, vocab, True, target)`.
Features: hidden state after each block (before final LN) at the last input position (token before
the first target) + constant 1. For each weight w ∈ {1,2,3}: ridge `β = (HᵀH + 1e-2·I)⁻¹HᵀY`
(penalty on all coefficients incl. intercept) on words 0..3999; R² on 4000..5999 pooled over that
weight's coordinates. Report best layer per model, median (min..max) over seeds.
The probed model checkpoints (`*.pt`) are not in this repository (size); the resulting R² values are
in `runs/p4probe_table.md` and `runs/p8probe_table.md`.

---

## 6. Rebuilding the paper's numbers

From the repository root:

```bash
python -m ccl.analyze_nstar runs/p1 --metric fixedL_exact      # Table N*(L), seed mean
python -m ccl.analyze_nstar runs/p2eq --metric exact           # Table T-eq, seed mean
python -m ccl.analyze_p3 > runs/p3_tables.md                   # protocol calibration, E1 (median)
python -m ccl.analyze_p4                                       # LSTM, scratchpad (median)
python -m ccl.analyze_p5 > runs/p5_tables.md                   # chain-source variants (median)
python -m ccl.analyze_cov                                      # coverage baselines vs measured
python -m ccl.analyze_e1_local --src_seeds 0,1,2               # E1 local statistics
python -m ccl.analyze_e1_cost > runs/e1_cost.md                # E1 N_2 and cost vs description length
python -m ccl.analyze_p9 > runs/p9_tables.md                   # package 9 (top first, T-eq pairs, seeds)
python -m ccl.probe_ut4 'runs/p8probe/*.pt'                    # probes
python make_figures.py                                         # all figures
python mathlib/analyze_graph.py                                # Mathlib statistics (needs the extracted graph)
```

---

## 7. Sources of the tables and figures

| Paper item | Runs | Quantity (checkpoint) | Aggregation | Script |
|---|---|---|---|---|
| Tab. E1 (`tab:e1`), Fig. E1 (`fig:e1`) | `runs/p3C`, `p4f`, `p4g`, `p9h` (block-flat) | test excess (`best_nll`); N_2 | median of 2 seeds | `analyze_e1_cost.py`, `analyze_p3.py`, `make_figures.py` |
| E1 cost vs description length (text) | `runs/p3C`, `p4f`, `p4g` | N_2, C, C/B | median of 2 seeds | `analyze_e1_cost.py` |
| E1 generator seeds, block-flat (text, appendix) | `runs/p9f`, `p9h` | test excess (`best_nll`) | median of 2 seeds | `analyze_p9.py` |
| Tab. N\*(L) (`tab:p1`) | `runs/p1` | `fixedL_exact` (`best`); N\* | seed mean, 3 seeds | `analyze_nstar.py` |
| Fig. N\* (`fig:nstar`) | `runs/p4i`, `p3B` (nf), `p7a`, `p7b`, `p7c` | `fixedL_exact` (`best`); N\* | median | `make_figures.py` |
| Tab. coverage (`tab:coverage`) | `runs/p1`; `runs/cov` | as above; coverage curves | measured: seed mean (Tab. N\*(L)); coverage: median of 3 seeds | `analyze_cov.py` |
| Tab. LSTM (`tab:lstm`) | `runs/p4a`; fixed-step panel | `fixedL_exact` (`best`); N\* | median of 2–3 seeds | `analyze_p4.py` |
| Scratchpad (appendix) | `runs/p4e` | answer field of `best.fixedL_field_exact` (teacher-forced; the prefix states are given) | seed mean | `analyze_nstar.py` (field columns) |
| Single-entry targets (`fig:coord`) | `runs/p8b` + `p10a` (corner, top-only `UT4_center_L*`), `p9g` (weight 1, 2) | `fixedL_exact` (`best`); `meta.fixedL_gen` | median of 6 seeds (corner) or 3 seeds | `analyze_p9.py`, `make_figures.py` |
| Tab./Fig. scaffold (`tab:scaffold`, `fig:scaffold`) | `runs/p8a`–`p8d`, `p9a` (top first), `p10a` (top only, seeds 3–5) | `meta.fixedL_gen.top_acc_nonzero` (`best` weights) | median of 3 seeds | `make_figures.py` |
| Tab. T-eq (`tab:teq`) | `runs/p2eq` | test `exact` (`best`); N\* | seed mean, 3 seeds | `analyze_nstar.py --metric exact` |
| Tab./Fig. T-eq pipeline vs direct (`tab:teqpipe`, `fig:teqpipe`) | `runs/p9b`, `p9c` (one-sided control) | `meta.eq_pipe.acc` (pipeline), test `exact` (direct) | median of 3 seeds | `analyze_p9.py`, `make_figures.py` |
| Tab. chain (`tab:chain`), Fig. chain left | `runs/p4h` | test excess (`best_nll`) | median of 2 seeds | `analyze_p5.py`-style, `make_figures.py` |
| Chain source, other library seeds (appendix) | `runs/p9e` | `gen_nll_bits_per_seq` (`best_nll`) | median of 2 seeds | `analyze_p9.py` |
| Tab. chaingen (`tab:chaingen`), Fig. chain right | `runs/p6` | `gen_nll_bits_per_seq` (`best_nll`); ref. `meta.gen_ref_bits` | median of 2 seeds | `make_figures.py` |
| Tab. scale (`tab:scale`) | `runs/c6` (512×8, 768×12); 128×4: `p3B`, `p4i`, `p7d`, `p8a`–`p8c`, `p9b`, `p4probe` | `fixedL_exact` (`best`); N\*; `meta.fixedL_gen.top_acc_nonzero` | median of 3 seeds (128×4: repeated runs of a seed pooled) | (median-seed `nstar_table`) |
| Tab. positive monoids (`tab:positive`) | `runs/p12`; groups as in Tab. scale (`p4i` for Z4) | `fixedL_exact` (`best`); N\* | median of 3 seeds (2 for Z4 groups) | `analyze_p12_p13.py` |
| Tab. chain at 25M (`tab:scalechain`) | `runs/p6`, `runs/c6chain` | `gen_nll_bits_per_seq` (`best_nll`) | median of 2 seeds | `analyze_p12_p13.py` |
| Tab. protocol (`tab:protocol`) | `runs/p1`, `p3A` | `fixedL_exact` (`best`); N\* | median | `analyze_p3.py` |
| Tab. capacity (`tab:cap`) | `runs/p1`, `p2cap` | `fixedL_exact` (`best`); N\* | median of 3 seeds | (median-seed `nstar_table`) |
| Probes (text, §"Supervising the lower layers") | `runs/p4probe`, `p8probe` (`.pt`, not in the repository) | R² | median over seeds | `probe_ut4.py`; values in `runs/p8probe_table.md` |
| Mathlib statistics, `fig:mathlib` | `mathlib/out/mathlib_stats.json` | depth, wrapped/unwrapped length, reuse | — | `mathlib/analyze_graph.py` |
