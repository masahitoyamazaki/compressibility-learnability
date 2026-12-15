# Data generation: complete, reproducible procedures

This file specifies every dataset used in the paper exactly as the code builds it, so that any
training / validation / test set can be regenerated token by token from a run's command line.
It mirrors Appendix E ("Data generation: complete procedures") of `paper/main.tex`; if the two
disagree, the code (`ccl/data.py`, `ccl/groups.py`, `ccl/datasets.py`, `ccl/train.py`) is authoritative.
Model and training: `TRAINING.md` (Appendix F). Evaluation and analysis: `EVALUATION.md` (Appendix G).

**No dataset is stored on disk.** `ccl/train.py` regenerates all data at the start of every run
from seeded pseudo-random generators. The only cache is the optional T-eq pool cache
(`runs/cache/eqpool_*.npz`, written by `eq_pool` / `precompute_pools.py`), which holds exactly
what `eq_pool` would recompute.

Requirements: Python >= 3.8 (`ccl/data.py` uses `math.comb`), PyTorch, NumPy.

---

## 0. Where things are in the code

| What | Code |
|---|---|
| Entry point, seeds, dataset assembly | `ccl/train.py` `main()` (entry point, seeds); `ccl/datasets.py` `build_data` (dataset assembly) |
| Vocabularies, specials | `ccl/data.py`: `SPECIALS`, `Vocab`, `group_vocab`, `macro_vocab`, `chain_vocab` |
| E1 library + sampling | `ccl/data.py`: `MacroSource`, `build_macro_dataset`, `sardinas_patterson` |
| E2 T-nf | `ccl/data.py`: `sample_word`, `make_nf_example`, `target_tokens`, `build_group_dataset` |
| E2 T-eq | `ccl/data.py`: `eq_pool`, `build_eq_dataset`; `ccl/datasets.py`: `eq_one_side` |
| Groups, normal forms, abelianizations | `ccl/groups.py` (`REGISTRY`, `get_group`) |
| Chain source | `ccl/data.py`: `ChainSource`, `build_chain_dataset`, `chain_examples`, `ChainSource.novel_tops` |
| Sweeps (exact command lines per package) | `gpu_sweep_p1.py` … `gpu_sweep_p4.py`, `queue_p4g.py` … `queue_p9.py` |
| Per-run record | every `runs/**/<run>.json` stores `args` (the full parsed command line) |

---

## 1. Conventions common to all tasks

### 1.1 Random number generators and seeds

Every dataset uses its **own** generator, created from a fixed integer seed and used for nothing
else: Python `random.Random(seed)` (Mersenne Twister) everywhere, except T-eq examples, which use
NumPy `np.random.default_rng(seed)`. A dataset therefore does not depend on anything drawn before it
(global `random.seed` / `torch.manual_seed` do not affect data).

`s` = run seed (`--seed`, 0/1/2 in sweeps; 3/4/5 for package 10); `σ` = source seed (`--src_seed`, default 0), which fixes
the macro library of E1 and of the chain source.

| Object | Seed | Size (default) |
|---|---|---|
| Macro library (E1, chain source) | `σ` | — |
| Chain-source renaming pool (`n_sub > 1`) | `σ + 7919` | `n_sub` permutations |
| Training set | `10000 + s` | `N` = `--n_train` (chain source: token budget, §5) |
| Validation set | `55555` | `--n_val` = 1024 |
| Test set | `99999` | `--n_test` = 2048 |
| Fixed-length test set (T-nf, words of length exactly L) | `77777` | `--n_test` = 2048 |
| T-eq word pools train / val / test | `11` / `22` / `33` | §4 |
| Novel top-level statements (chain source) | `31337` | `--gen_test` (2048 in sweeps) |
| Mini-batch indices | `s` | 128 per step |
| Model initialization | `torch.manual_seed(s)` | — |

Consequences:
- Validation and test sets do **not** depend on `s` or `N`: all models of one configuration are
  selected and scored on identical examples.
- They do depend on the configuration (group, `L`, `--fixed_length`, `--target`, `σ`, library
  parameters, chain `--regime` = flat vs. not).
- Validation/test sets are **not** deduplicated against training. The "novel" test view
  (`meta.novel_*`) is the subset of test examples whose input sequence does not occur in training;
  `meta.test_overlap_frac` records the overlap.

### 1.2 Sequences, vocabularies, loss masks

An example is `(tokens, mask)`. Sequences start with `<bos>`, end with `<eos>`; `<sep>` separates
input from output. `mask[t] = 1` means **token `t+1` is a target** (its prediction from position `t`
enters the loss and exact match).

Vocabularies (order = token ids):
- All tasks: `<pad>`=0, `<bos>`=1, `<sep>`=2, `<eos>`=3.
- E2 (shared by all groups): `x0 X0 x1 X1 … x5 X5` (generator i, inverse), digits `0`–`9`, `-`,
  `,`, `|`, `/`, `e`, `g0 … g11`; T-eq appends `yes`, `no`. (43 tokens; 45 for T-eq.)
- E1: `p0 … p{k-1}`.
- Chain source: `p0 … p{k-1}`, then `L1 … L{D}`.

Integers: decimal, one token per character, sign as a separate `-` token (`-12` → `- 1 2`).

### 1.3 Mini-batches

The training set is fixed before training. Each step, `random.Random(s)` draws 128 indices
independently and uniformly from the N training examples (with replacement); the sequences are
right-padded with `<pad>`. No epochs, no reshuffling.

---

## 2. E1: hierarchical macro corpora (`--task macro`)

Parameters: `k` primitives (`--k`, 8), depth `D` (`--D`), `K` macros on levels 1..D-1 (`--K`, 16),
`K_top` macros on level D (`--K_top`; 0 means K), definition length `m` (`--m`, 3), Zipf exponent
`s_Z` (`--zipf`), `n_top` top-level macros per sample (`--n_top`).

### 2.1 Library, hierarchical source (`--flat 0`)
With `R = random.Random(σ)`:
1. Level 0 = primitives `0..k-1`.
2. For ℓ = 1..D: `n_ℓ = K` (ℓ < D) or `K_top` (ℓ = D); `P` = list of level-(ℓ-1) strings.
   Repeat until level ℓ has `n_ℓ` macros: draw an m-tuple of indices `(i_1..i_m)`, each uniform in
   `0..|P|-1`; if this tuple was already drawn at this level, discard it; else append the macro whose
   unwrapped string is `P[i_1] + … + P[i_m]`. (= n_ℓ distinct tuples uniformly without replacement.)
3. The level-D strings (length `m^D`) are the **codebook**; rank r = creation order (r = 1..K_top).
4. Sardinas–Patterson unique-decodability check; on failure repeat 1–3 continuing the stream of `R`
   (≤ 1000 attempts). For the hierarchical source the first attempt always succeeds (distinct tuples ⇒
   distinct equal-length codewords ⇒ uniquely decodable).

### 2.2 Flat control (`--flat 1`)
With the same `R`: codebook = `K_top` strings of length `m^D`, each symbol uniform over the k
primitives; no lower levels. If not all distinct, redraw the whole codebook (continuing stream).

### 2.3 Block-flat control (`--flat 2`, package 9)
Level 1 built exactly as in 2.1 (same stream ⇒ same K level-1 macros). Each of the `K_top`
codewords = independent string of `m^(D-1)` level-1 macros drawn uniformly; repeated index strings
are discarded. No reuse above level 1.

### 2.4 Sampling
`p_r = r^(-s_Z) / Σ_{r'=1}^{K_top} r'^(-s_Z)`. A sample (with the dataset's generator) = `n_top`
ranks drawn i.i.d. from p (`rng.choices`), codewords concatenated.
Sequence: `<bos> p… p… <eos>` (n_top·m^D primitive tokens). Mask: every token after `<bos>`
(including `<eos>`) is a target. Exact entropy per sample: `n_top · H(p)` bits.

### 2.5 Configurations used (k=8, m=3, K=16)
- Package 3 (`runs/p3C`): `(D, K_top, n_top)` ∈ {(2,16,8), (2,256,4), (3,256,4), (3,1024,4)},
  `s_Z = 1`, flat ∈ {0,1}, N = 2^8..2^17, s ∈ {0,1}.
- Package 4f: same four sources, `s_Z` ∈ {0.5, 1.5}.
- Package 4g: `(4,256,2)`, `(4,1024,2)`, `s_Z = 1`.
- Package 9: block-flat (`--flat 2`) for D = 3, 4; `σ` ∈ {1, 2}.

Example:
```
python -m ccl.train --task macro --D 3 --m 3 --K 16 --K_top 256 --n_top 4 --k 8 --zipf 1.0 \
  --flat 0 --n_train 4096 --steps 20000 --seed 0 --out run.json
```

---

## 3. E2: T-nf (`--task group`)

### 3.1 Words
A group with g generators has letters `0..2g-1`: letter `2i` = generator i (token `x{i}`),
`2i+1` = its inverse (token `X{i}`). A word: length n uniform in `{1..L}` (`rng.randint(1, L)`),
or n = L for the fixed-length test set / `--fixed_length 1`; then n letters uniform in `0..2g-1`.
Evaluation: left to right, right multiplication by one generator at a time from the identity.

### 3.2 Groups, representations, output tokens (`ccl/groups.py`)
- **Z^d** (`Z2 Z3 Z4 Z6`): unit vectors; element = integer vector; output `c1 , c2 , … , cd`.
- **UT_n(Z)** (`UT3 UT4 UT5`): generators `E_{i,i+1}`; right-multiplying by `E_{i,i+1}^{±1}` adds ±
  column i to column i+1. Element = entries above the diagonal in row-major order
  `(1,2),(1,3),…,(1,n),(2,3),…,(n-1,n)`; output these separated by `,`.
  For H3 = UT3 this is `(x, z, y)`: word `x0 x1 x0 X1 x1` (= x y x y⁻¹ y) → `2 , 1 , 1`.
- **BS(1,2)** (`BS12`): letters 0,1 = a^{±1}; 2,3 = t^{±1}. Element = affine map u ↦ 2^k u + q,
  stored `(k, q)` with q an exact dyadic `Fraction`; a^{±1}: q ↦ q ± 2^k; t^{±1}: k ↦ k ± 1.
  With q = r/2^v in lowest terms, output `k | r / v`.
- **Z2 ≀ Z** (`Lamplighter`): letters 0 **and** 1 both toggle the lamp at the cursor (a = a⁻¹);
  2,3 move the cursor ±1. Element = (set of lit positions, cursor c); output `c |` then lit positions
  ascending, separated by `,`.
- **F2** (`F2`): freely reduced word (append letter; cancel against last letter if inverse).
  Output one token per letter, `g{j}` for letter j ∈ 0..3, or `e` for the identity.
- **S4, A5** (implemented, not trained): generators (1 2), (1 2 3 4) and (1 2 3), (1 2 3 4 5);
  `x·g` = apply x then g; output images of 1..n.

### 3.3 Sequence
`<bos> word <sep> [extra input] target… <eos>`; target tokens and `<eos>` are masked in.
Extra input is empty except for the hint variants.

### 3.4 Output variants (`--target`, `target_tokens` in `ccl/data.py`)
For UT_n: weight-w layer = entries (i, i+w) row-major; top coordinate = entry (1, n).
Integer lists separated by `,`; layers separated by `|`.

| `--target` | extra input | output |
|---|---|---|
| `nf` | — | full normal form |
| `center` | — | top coordinate |
| `center_hint` | weight-1 layer, `|` | top coordinate |
| `hint_all` | all coordinates of weight < n-1 (row-major), `|` | top coordinate |
| `abfirst` | — | weight-1 layer `|` top |
| `byweight` | — | layers 1, 2, …, n-1 |
| `lay_<w1><w2>…` | — | layer w1 `|` layer w2 `|` … `|` top (e.g. `lay_2` = w2→top) |
| `topfirst` | — | top, then `| layer 1`, …, `| layer n-2` |
| `coord_<i><j>` | — | single entry (i+1, j+1) (0-based digits in the name) |
| `center_sign` / `center_parity` | — | `1` if top > 0 / top odd, else `0` |
| `scratch4` (any group) | — | NF of prefixes of length ⌊nq/4⌋, q=1,2,3 (n = word length), each followed by `|`, then NF of the word |

Example:
```
python -m ccl.train --task group --group UT4 --L 16 --target nf --n_train 32768 --steps 20000 \
  --seed 0 --out run.json
```

---

## 4. E2: T-eq (`--task eq`)

### 4.1 Word pools (`eq_pool`)
Pool for (G, L, seed c, target T), generator `random.Random(c)`:
- Generate words of length exactly L, letters uniform, in chunks of 2^15.
- For each word record: element id (via normal form) and abelianization id:
  Z^d → the vector; UT_n → weight-1 layer; F2 → exponent sums; BS12 → t-exponent k;
  Lamplighter → (#lit lamps mod 2, cursor).
- Keep a running count of colliding pairs (unordered pairs of pool words with equal element).
  Stop at the end of the first chunk where the count ≥ T, or when the pool has 2^22 words.
- Train pool: c = 11, T = 2^18 (`--pool_pairs`); val pool: c = 22, T = 2^13; test pool: c = 33,
  T = 2^13. (Independent of the run seed s.)

### 4.2 Examples (`build_eq_dataset`, `np.random.default_rng(seed)`)
For j = 0..N-1, with n_g = number of pool words with element g:
1. **Even j (positive)**: pick element g with prob ∝ C(n_g, 2); pick two distinct pool indices with
   element g uniformly; if the two words are equal as strings, redraw. Label `yes`.
2. **Odd j (negative)**: word weight = n_{ḡ(w)} - 1. Keep abelianization classes containing ≥ 2
   distinct elements among positive-weight words (abelian G: one class with all positive-weight
   words). Pick a class ∝ total weight; pick u, v independently with replacement ∝ weight; if same
   element, redraw. Label `no`.
3. Swap u, v with probability 1/2.

Sequence: `<bos> u <sep> v <sep> label <eos>`; only `label` and `<eos>` are targets.
One-sided control (`--eq_one_side 1`): `<bos> u <sep> label <eos>`.

---

## 5. Chain source (`--task chain`)

Parameters: k = 8, depth D, K per intermediate level, K_top = 1024, b slots per definition
(`--b`), δ references to the level below (`--deep`); default b = 5, δ = 2; thin chains b = 4, δ = 1;
reuse exponent s_r = 1.25 (`--reuse_s`; package 5 also runs K = 1024 with s_r = 0.5); top Zipf exponent 1 (`--zipf`); renaming pool size
`--n_sub` (default 1); `--regime` ∈ {top, all, flat}.

### 5.1 Library (`ChainSource.__init__`, `_make`)
With `R = random.Random(σ)`:
1. If n_sub > 1: renaming pool from `random.Random(σ + 7919)`: identity, then n_sub - 1 shuffles of
   `0..k-1`.
2. For ℓ = 1..D: `n_ℓ = K` (ℓ < D) or `K_top` (ℓ = D); `P` = level-(ℓ-1) strings (primitives for
   ℓ = 1). Weights `w_r = 1` for ℓ = 1, `w_r = (r+1)^(-s_r)` (r = 0..|P|-1) for ℓ ≥ 2.
   Repeat until level ℓ has n_ℓ macros:
   a. reference slots = `R.sample(range(b), δ)`;
   b. for positions 0..b-1 in order: reference slot → r ~ w (`R.choices`), and if n_sub > 1 a
      permutation π uniform from the pool; append P[r] with primitives renamed by π.
      Otherwise append one uniform primitive;
   c. discard if the resulting primitive string already exists at level ℓ.
3. Lengths: U_1 = b, U_ℓ = δ·U_{ℓ-1} + (b - δ); U = U_D (b=5, δ=2: 13, 29, 61, 125, 253 for D = 2..6).
4. `--regime flat`: continuing with R, replace level D by K_top distinct uniform primitive strings of
   length U.

Note: at ℓ = 1 references point to primitives with uniform weight, so a level-1 definition is just
b uniform primitives.

### 5.2 Samples (`build_chain_dataset`)
- Top-level sample: level-D string of rank r with prob ∝ r^(-1).
- Training set with budget N (`--n_train`): repeat until ≥ N·U primitive tokens produced:
  `top`/`flat` → a top-level sample; `all` → level ℓ uniform in 1..D, then a top-level sample if
  ℓ = D, else a uniformly random level-ℓ macro.
- Validation: 1024 top-level samples; test: 2048 top-level samples.
- Sequence: `<bos> L{ℓ} p… <eos>`; the level token is not a target, all later tokens are.

### 5.3 Novel statements (`novel_tops`, `--gen_test 2048`)
`random.Random(31337)`; new level-D strings generated by step 2 (same weights and renaming pool);
keep if not in the library and not already kept, until 2048 collected. Reference code length
(`meta.gen_ref_bits`) = mean of −log2 of the generating-process probability:
log2 C(b, δ) for slots + (−log2(w_r/Σw)) per reference + log2 n_sub per renaming + log2 k per primitive.

Example:
```
python -m ccl.train --task chain --D 4 --K 16 --K_top 1024 --b 5 --deep 2 --reuse_s 1.25 \
  --zipf 1.0 --n_sub 1 --regime all --n_train 4096 --gen_test 2048 --steps 20000 --seed 0 --out run.json
```

---

## 6. Regenerating a dataset without training

```python
# run from the repository root with Python >= 3.8
import random
from ccl.data import (MacroSource, macro_vocab, build_macro_dataset,
                      group_vocab, build_group_dataset, eq_pool, build_eq_dataset,
                      ChainSource, chain_vocab, build_chain_dataset)
from ccl.groups import get_group

s = 0  # run seed
# E1 (package 3, D=3, K_top=256)
src = MacroSource(k=8, K=16, K_top=256, m=3, D=3, zipf_s=1.0, n_top=4, flat=0, seed=0)
train = build_macro_dataset(src, 4096, 10_000 + s, macro_vocab(8))
# T-nf
G, v = get_group("UT3"), group_vocab()
train = build_group_dataset(G, 4096, 16, 10_000 + s, v, False, "nf")
fixedL = build_group_dataset(G, 2048, 16, 77_777, v, True, "nf")
# T-eq
ve = group_vocab(eq=True)
train = build_eq_dataset(eq_pool(G, 8, 11, 1 << 18), 4096, 10_000 + s, ve)
# chain source
cs = ChainSource(k=8, K=16, K_top=1024, D=4, b=5, deep=2, reuse_s=1.25, zipf_s=1.0, regime="all", seed=0, n_sub=1)
train = build_chain_dataset(cs, 4096, 10_000 + s, chain_vocab(8, 4), True)
# each element is (token_ids, mask); decode with vocab.itos
```

## 7. Sweeps

Every result JSON stores `args` (the full command line). Full sweeps: `gpu_sweep_p1.py` …
`gpu_sweep_p4.py`, `queue_p4g.py` … `queue_p9.py` (one per package; see Table "Index of runs" in the
paper). Defaults when not on the command line: `n_val=1024`, `n_test=2048`, `σ=0`, `k=8`, `m=3`, `K=16`,
`pool_pairs=2^18`.
