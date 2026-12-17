"""Datasets: group word problems (E2) and hierarchical macro corpora (E1).

Every dataset yields (tokens: List[int], loss_mask: List[int]); the mask marks
positions whose *next-token prediction* is scored (target positions).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from .groups import Group, int_tokens

SPECIALS = ["<pad>", "<bos>", "<sep>", "<eos>"]
PAD, BOS, SEP, EOS = range(4)


class Vocab:
    def __init__(self, extra: Sequence[str]):
        self.itos = list(SPECIALS) + [t for t in extra if t not in SPECIALS]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, toks: Sequence[str]) -> List[int]:
        return [self.stoi[t] for t in toks]


# ---------------------------------------------------------------------------
# E2: group word problems
# ---------------------------------------------------------------------------
def gen_symbol(idx: int) -> str:
    i, inv = divmod(idx, 2)
    return f"X{i}" if inv else f"x{i}"


def group_vocab(max_gens: int = 6, eq: bool = False) -> Vocab:
    """Shared vocabulary across all groups (so models/metrics are comparable)."""
    toks = [gen_symbol(i) for i in range(2 * max_gens)]
    toks += [str(d) for d in range(10)] + ["-", ",", "|", "/", "e"]
    toks += [f"g{i}" for i in range(2 * max_gens)]
    if eq:
        toks += ["yes", "no"]
    return Vocab(toks)


# ---------------------------------------------------------------------------
# T-eq: are two independent random words equal in G?
# ---------------------------------------------------------------------------
def eq_pool(G: Group, L: int, seed: int, target_pairs: int, max_words: int = 1 << 22,
            chunk: int = 1 << 15, cache_dir: str = ""):
    """Pool of fixed-length-L random words with element ids and abelianization ids.

    Grows until the number of colliding (equal-element) pairs >= target_pairs or max_words.
    Returns dict(words uint8 [M,L], key int64 [M], ab int64 [M]). Cached as .npz if cache_dir.
    """
    import numpy as np
    import os
    fn = os.path.join(cache_dir, f"eqpool_{G.name}_L{L}_s{seed}_t{target_pairs}.npz") if cache_dir else ""
    if fn and os.path.exists(fn):
        z = np.load(fn)
        return {k: z[k] for k in z.files}
    rng = random.Random(seed)
    keys, abs_ = {}, {}
    W, K, A = [], [], []
    count = {}
    pairs = 0
    while len(W) < max_words and pairs < target_pairs:
        for _ in range(chunk):
            w = [rng.randrange(2 * G.n_gens) for _ in range(L)]
            x = G.eval(w)
            k = keys.setdefault(G.normal_form(x), len(keys))
            a = abs_.setdefault(G.abelianization(x), len(abs_))
            c = count.get(k, 0)
            pairs += c
            count[k] = c + 1
            W.append(w); K.append(k); A.append(a)
    out = {"words": np.array(W, dtype=np.uint8), "key": np.array(K, dtype=np.int64),
           "ab": np.array(A, dtype=np.int64), "pairs": np.array(pairs)}
    if fn:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = fn + f".tmp{os.getpid()}.npz"
        np.savez(tmp, **out)
        os.replace(tmp, fn)
    return out


def build_eq_dataset(pool, n: int, seed: int, vocab: Vocab):
    """Balanced T-eq examples from a pool.

    Positive: (u, v) uniform over pool pairs with equal element (u != v as strings).
    Negative: same abelianization, different element. To remove the 'near identity => positive'
    shortcut, u and v in negatives are each drawn with weight (n_key - 1), i.e. with the same
    element-marginal as in positives (prob ∝ p(g)^2 per side).
    Format: BOS u SEP v SEP answer EOS; only the answer (and EOS) are scored.
    """
    import numpy as np
    rs = np.random.default_rng(seed)
    words, key, ab = pool["words"], pool["key"], pool["ab"]
    order = np.argsort(key, kind="stable")
    ks, starts, cnts = np.unique(key[order], return_index=True, return_counts=True)
    multi = cnts >= 2
    bw = (cnts * (cnts - 1) / 2.0) * multi
    if bw.sum() == 0:
        raise RuntimeError("pool has no collisions; increase pool size")
    bp = bw / bw.sum()
    # per-word weight for negatives: n_key - 1
    nk = np.zeros(key.max() + 1, dtype=np.int64)
    nk[ks] = cnts
    wweight = (nk[key] - 1).astype(float)
    # group words with positive weight by abelianization
    by_ab = {}
    for i in np.nonzero(wweight > 0)[0]:
        by_ab.setdefault(int(ab[i]), []).append(i)
    by_ab = {a: np.array(ix) for a, ix in by_ab.items() if len(np.unique(key[ix])) >= 2}
    if not by_ab:  # abelian G: G^ab = G, so no hard negatives exist; use any different element
        by_ab = {0: np.nonzero(wweight > 0)[0]}
    ab_keys = np.array(list(by_ab.keys()))
    ab_w = np.array([wweight[by_ab[a]].sum() for a in ab_keys])
    ab_p = ab_w / ab_w.sum()
    yes, no, SEPt = vocab.stoi["yes"], vocab.stoi["no"], SEP
    tok = lambda w: [vocab.stoi[gen_symbol(int(i))] for i in w]
    data = []
    for j in range(n):
        if j % 2 == 0:
            while True:
                b = rs.choice(len(ks), p=bp)
                ix = order[starts[b]: starts[b] + cnts[b]]
                u, v = rs.choice(ix, 2, replace=False)
                if not np.array_equal(words[u], words[v]):
                    break
            ans = yes
        else:
            while True:
                a = ab_keys[rs.choice(len(ab_keys), p=ab_p)]
                ix = by_ab[int(a)]
                pw = wweight[ix] / wweight[ix].sum()
                u, v = rs.choice(ix, 2, replace=True, p=pw)
                if key[u] != key[v]:
                    break
            ans = no
        if rs.random() < 0.5:
            u, v = v, u
        toks = [BOS] + tok(words[u]) + [SEPt] + tok(words[v]) + [SEPt, ans, EOS]
        mask = [0] * (len(toks) - 3) + [1, 1, 0]
        data.append((toks, mask))
    return data


def sample_word(rng: random.Random, n_gens: int, L: int, fixed_length: bool, positive: bool = False) -> List[int]:
    """Letters uniform over S and S^-1 (letter 2i = generator i, 2i+1 = its inverse). With positive=True only
    the generators are used (words of the positive monoid, no cancellation); the default path is unchanged."""
    n = L if fixed_length else rng.randint(1, L)
    if positive:
        return [2 * rng.randrange(n_gens) for _ in range(n)]
    return [rng.randrange(2 * n_gens) for _ in range(n)]


def _join(vals) -> List[str]:
    out = []
    for j, c in enumerate(vals):
        if j:
            out.append(",")
        out += int_tokens(c)
    return out


def top_coords(G: Group, x) -> List[int]:
    """Highest-commutator-weight Mal'cev coordinates of a UT_n element (the centre of UT_n)."""
    return [v for (i, j), v in zip(G.idx, x) if j - i == G.n - 1]


def target_tokens(G: Group, x, target: str) -> Tuple[List[str], List[str]]:
    """(extra source tokens, target tokens) for T-nf variants.

    nf          : full normal form (default)
    center      : centre coordinate(s) only (UT_n)
    center_hint : centre only, with the abelianization given in the input
    abfirst     : abelianization first, then the centre (abelian part as an explicit scratchpad)
    """
    if target == "nf":
        return [], G.nf_tokens(x)
    if target == "byweight":  # all coordinates, grouped by commutator weight, layers separated by "|"
        out = []
        for w in range(1, G.n):
            if w > 1:
                out.append("|")
            out += _join([v for (i, j), v in zip(G.idx, x) if j - i == w])
        return [], out
    if target.startswith("lay_"):  # output the listed commutator-weight layers (in that order), then the top coordinate
        out = []
        for w in (int(c) for c in target[4:]):
            out += _join([v for (i, j), v in zip(G.idx, x) if j - i == w]) + ["|"]
        return [], out + _join(top_coords(G, x))
    if target == "topfirst":  # top coordinate FIRST, then the lower layers by weight (same auxiliary targets
        # as byweight, but produced after the top, so they cannot be used as context when generating it)
        out = _join(top_coords(G, x))
        for w in range(1, G.n - 1):
            out += ["|"] + _join([v for (i, j), v in zip(G.idx, x) if j - i == w])
        return [], out
    if target.startswith("coord_"):  # one coordinate only: matrix entry (i, j), 0-based, e.g. coord_01
        i, j = int(target[6]), int(target[7])
        return [], _join([x[G.idx.index((i, j))]])
    if target == "hint_all":  # every non-top coordinate given as input; output the top coordinate
        return _join([v for (i, j), v in zip(G.idx, x) if j - i < G.n - 1]) + ["|"], _join(top_coords(G, x))
    if target in ("center_sign", "center_parity"):  # one bit about the centre (UT_3)
        c = top_coords(G, x)[0]
        bit = (c > 0) if target == "center_sign" else (c % 2 == 1)
        return [], ["1" if bit else "0"]
    ab, top = list(G.abelianization(x)), top_coords(G, x)
    if target == "center":
        return [], _join(top)
    if target == "center_hint":
        return _join(ab) + ["|"], _join(top)
    if target == "abfirst":
        return [], _join(ab) + ["|"] + _join(top)
    raise ValueError(target)


def make_nf_example(G: Group, word: List[int], vocab: Vocab, target: str = "nf") -> Tuple[List[int], List[int]]:
    x = G.eval(word)
    if target == "scratch4":  # chain of thought: normal forms of the prefixes at 1/4, 1/2, 3/4, then the answer
        n = len(word)
        tgt_toks = []
        for q in (1, 2, 3):
            tgt_toks += G.nf_tokens(G.eval(word[: (n * q) // 4])) + ["|"]
        extra, tgt_toks = [], tgt_toks + G.nf_tokens(x)
    else:
        extra, tgt_toks = target_tokens(G, x, target)
    src = [BOS] + vocab.encode([gen_symbol(i) for i in word]) + [SEP] + vocab.encode(extra)
    tgt = vocab.encode(tgt_toks) + [EOS]
    toks = src + tgt
    # mask[t] = 1 if token t+1 is a target (we predict toks[t+1] from position t)
    mask = [0] * (len(src) - 1) + [1] * len(tgt) + [0]
    return toks, mask


def build_group_dataset(G: Group, n: int, L: int, seed: int, vocab: Vocab,
                        fixed_length: bool = False, target: str = "nf", positive: bool = False):
    rng = random.Random(seed)
    data = []
    for _ in range(n):
        w = sample_word(rng, G.n_gens, L, fixed_length, positive)
        data.append(make_nf_example(G, w, vocab, target))
    return data


# ---------------------------------------------------------------------------
# E1: hierarchical macro corpora
# ---------------------------------------------------------------------------
def sardinas_patterson(code: Sequence[Tuple[int, ...]]) -> bool:
    """Return True iff the (finite) code is uniquely decodable."""
    C = set(code)
    if len(C) != len(code):
        return False

    def dangling(A, B):
        out = set()
        for a in A:
            for b in B:
                if len(a) < len(b) and b[:len(a)] == a:
                    out.add(b[len(a):])
        return out

    S = dangling(C, C)
    seen = set()
    while S:
        if S & C:
            return False
        key = frozenset(S)
        if key in seen:
            return True
        seen.add(key)
        S = dangling(C, S) | dangling(S, C)
    return True


@dataclass
class MacroSource:
    """Hierarchical macro library + i.i.d. Zipf sampling of top-level symbols.

    Level 0: k primitives. Level l (1..D-1): K macros, each a random string of m
    symbols drawn uniformly from level l-1. Level D (top): K_top macros (default K).
    The top-level codebook consists of the level-D macros expanded to primitives
    (length m^D). K_top >> K makes many codewords share few sub-macros, which is
    where the hierarchical / flat description-length gap becomes large.

    flat=True gives the entropy-matched control: identical codeword lengths and
    sampling distribution, but every top-level codeword is an independent random
    primitive string (no shared sub-structure).
    """

    k: int = 8
    K: int = 16
    m: int = 3
    D: int = 2
    zipf_s: float = 1.0
    n_top: int = 8          # top-level symbols per sample
    flat: bool = False
    seed: int = 0
    K_top: int = 0          # 0 -> K
    codebook: List[Tuple[int, ...]] = field(default_factory=list)
    probs: List[float] = field(default_factory=list)
    levels: List[List[Tuple[int, ...]]] = field(default_factory=list)

    def __post_init__(self):
        if not self.K_top:
            self.K_top = self.K
        rng = random.Random(self.seed)
        for attempt in range(1000):
            if self.flat == 2:
                # block-flat control: the same level-1 macros as the hierarchical
                # source (same random stream), but each top codeword is an independent random string of
                # m^(D-1) level-1 macros, so there is no reuse above level 1. Local statistics up to the
                # block length match the hierarchical source; only deeper reuse is removed.
                prev = [(i,) for i in range(self.k)]
                lev1, seen_parts = [], set()
                while len(lev1) < self.K:
                    idx = tuple(rng.randrange(len(prev)) for _ in range(self.m))
                    if idx in seen_parts:
                        continue
                    seen_parts.add(idx)
                    lev1.append(tuple(s for i in idx for s in prev[i]))
                nb, code, seen_c = self.m ** (self.D - 1), [], set()
                while len(code) < self.K_top:
                    idx = tuple(rng.randrange(self.K) for _ in range(nb))
                    if idx in seen_c:
                        continue
                    seen_c.add(idx)
                    code.append(tuple(s for i in idx for s in lev1[i]))
                levels = [lev1]
            elif self.flat:
                L = self.m ** self.D
                code = [tuple(rng.randrange(self.k) for _ in range(L)) for _ in range(self.K_top)]
                levels = []
            else:
                prev = [(i,) for i in range(self.k)]
                levels = []
                for lev in range(self.D):
                    cur = []
                    n_lev = self.K_top if lev == self.D - 1 else self.K
                    if n_lev > len(prev) ** self.m:
                        raise ValueError("level too wide for distinct macros")
                    seen_parts = set()
                    while len(cur) < n_lev:  # distinct sub-macro tuples -> distinct codewords
                        idx = tuple(rng.randrange(len(prev)) for _ in range(self.m))
                        if idx in seen_parts:
                            continue
                        seen_parts.add(idx)
                        cur.append(tuple(s for i in idx for s in prev[i]))
                    levels.append(cur)
                    prev = cur
                code = prev
            if sardinas_patterson(code):
                break
        else:
            raise RuntimeError("could not sample a uniquely decodable codebook")
        self.codebook = code
        self.levels = levels
        w = [1.0 / (r + 1) ** self.zipf_s for r in range(self.K_top)]
        Z = sum(w)
        self.probs = [x / Z for x in w]

    # exact entropy (bits) of one sample = n_top * H(p), valid because the code is UD
    @property
    def H_symbol_bits(self) -> float:
        return -sum(p * math.log2(p) for p in self.probs if p > 0)

    @property
    def H_sample_bits(self) -> float:
        return self.n_top * self.H_symbol_bits

    def description_bits(self) -> float:
        """Bits to write down the source's codebook (a crude MDL proxy)."""
        if self.flat == 2:
            return self.K * self.m * math.log2(self.k) + self.K_top * self.m ** (self.D - 1) * math.log2(self.K)
        if self.flat:
            return self.K_top * (self.m ** self.D) * math.log2(self.k)
        bits = 0.0
        alph = self.k
        for lev, cur in enumerate(self.levels):
            bits += len(cur) * self.m * math.log2(alph)
            alph = len(cur)
        return bits

    def sample(self, rng: random.Random) -> List[int]:
        syms = rng.choices(range(self.K_top), weights=self.probs, k=self.n_top)
        out = []
        for s in syms:
            out.extend(self.codebook[s])
        return out


def macro_vocab(k: int) -> Vocab:
    return Vocab([f"p{i}" for i in range(k)])


def build_macro_dataset(src: MacroSource, n: int, seed: int, vocab: Vocab):
    rng = random.Random(seed)
    data = []
    for _ in range(n):
        s = src.sample(rng)
        toks = [BOS] + vocab.encode([f"p{i}" for i in s]) + [EOS]
        mask = [1] * (len(toks) - 1) + [0]  # score every next-token incl. EOS
        data.append((toks, mask))
    return data


# ---------------------------------------------------------------------------
# E1-ML: a Mathlib-like chain hierarchy (calibrated on the Mathlib graph, RESULTS_MATHLIB.md)
# ---------------------------------------------------------------------------
class ChainSource:
    """Deep, narrow hierarchy: every level-l macro body has `b` slots, of which `deep` are
    references to level l-1 macros (the dominant chain; Mathlib median = 2) and the rest are
    primitives (shallow padding). Children are chosen with a Zipf law of exponent `reuse_s`
    (Mathlib in-degree CCDF ~ k^-0.8  ->  s = 1/0.8 = 1.25). Unwrapped length grows by ~deep
    per level (Mathlib: 2.3x per level). Levels 1..D-1 have K macros, level D has K_top macros
    sampled with Zipf(zipf_s); all top codewords have equal length and are distinct, so the
    entropy of a top sample is exactly H(p).

    regime: "top"  - training samples are unwrapped top-level macros only
            "all"  - samples are unwrapped macros from a uniformly random level 1..D
                     (intermediate "lemmas" stated on their own), same token budget
            "flat" - entropy-matched control: random top codewords of the same length
    Every sample starts with a level token Lℓ (the declaration header); it is not scored.

    n_sub > 1 ("instantiation"): every reference in a body carries a substitution, a permutation
    of the k primitives drawn uniformly from a fixed pool of n_sub permutations (the first is the
    identity), and the child's expansion enters the parent with that renaming applied, like a lemma
    used with different arguments. The intermediate macros then occur in the expanded top statements
    mostly in renamed form (the identity is drawn with probability 1/n_sub, so some occurrences are
    verbatim); standalone statements ("all") show them in canonical form.
    n_sub = 1 reproduces the original generator exactly (same random stream).
    """

    def __init__(self, k=8, K=16, K_top=1024, D=4, b=5, deep=2, reuse_s=1.25, zipf_s=1.0,
                 regime="top", seed=0, n_sub=1):
        self.k, self.K, self.K_top, self.D, self.b, self.deep = k, K, K_top, D, b, deep
        self.regime = regime
        rng = random.Random(seed)
        subs = [tuple(range(k))]
        if n_sub > 1:
            srng = random.Random(seed + 7919)
            while len(subs) < n_sub:
                q = list(range(k)); srng.shuffle(q); subs.append(tuple(q))
        prev = [(i,) for i in range(k)]
        self.levels = []
        for lev in range(1, D + 1):
            n_lev = K_top if lev == D else K
            if lev == 1:
                w = [1.0] * len(prev)
            else:
                w = [1.0 / (r + 1) ** reuse_s for r in range(len(prev))]
            self._subs, self._w = subs, w
            cur, seen = [], set()
            while len(cur) < n_lev:
                s, _ = self._make(rng, prev)
                if s in seen:
                    continue
                seen.add(s)
                cur.append(s)
            self.levels.append(cur)
            prev = cur
        self.U = len(prev[0])
        if regime == "flat":
            seen, code = set(), []
            while len(code) < K_top:
                s = tuple(rng.randrange(k) for _ in range(self.U))
                if s not in seen:
                    seen.add(s); code.append(s)
            self.levels[-1] = code
        wt = [1.0 / (r + 1) ** zipf_s for r in range(K_top)]
        Z = sum(wt)
        self.probs = [x / Z for x in wt]
        self.H_sample_bits = -sum(p * math.log2(p) for p in self.probs)

    def _make(self, rng, prev):
        """One macro body over `prev` (same random stream as the original generator).
        Returns the expansion and log2 of its probability under the generating process."""
        k, b, deep, subs, w = self.k, self.b, self.deep, self._subs, self._w
        n_sub = len(subs)
        lp = -math.log2(math.comb(b, deep))
        slots = rng.sample(range(b), deep)
        out = []
        W = sum(w)
        for j in range(b):
            if j in slots:
                c = rng.choices(range(len(prev)), weights=w)[0]
                lp += math.log2(w[c] / W)
                if n_sub > 1:
                    sg = subs[rng.randrange(n_sub)]
                    lp -= math.log2(n_sub)
                    out.extend(sg[t] for t in prev[c])
                else:
                    out.extend(prev[c])
            else:
                out.append(rng.randrange(k))
                lp -= math.log2(k)
        return tuple(out), lp

    def novel_tops(self, n, seed):
        """n fresh top-level macros from the same generating process, none in the training codebook
        (compositional generalisation test). Returns the strings and the mean generating-process
        code length (bits), an upper bound on their conditional entropy given 'new top'."""
        assert self.regime != "flat"
        rng = random.Random(seed)
        book, out, seen, bits = set(self.levels[-1]), [], set(), []
        while len(out) < n:
            s, lp = self._make(rng, self.levels[-2])
            if s in book or s in seen:
                continue
            seen.add(s); out.append(s); bits.append(-lp)
        return out, float(sum(bits) / len(bits))

    def sample_top(self, rng):
        return self.D, self.levels[-1][rng.choices(range(self.K_top), weights=self.probs)[0]]

    def sample_train(self, rng):
        if self.regime != "all":
            return self.sample_top(rng)
        lev = rng.randint(1, self.D)
        if lev == self.D:
            return self.sample_top(rng)
        return lev, rng.choice(self.levels[lev - 1])


def chain_vocab(k: int, D: int) -> Vocab:
    return Vocab([f"p{i}" for i in range(k)] + [f"L{l}" for l in range(1, D + 1)])


def chain_examples(strings, lev, vocab: Vocab):
    out = []
    for s in strings:
        toks = [BOS, vocab.stoi[f"L{lev}"]] + vocab.encode([f"p{i}" for i in s]) + [EOS]
        out.append((toks, [0] + [1] * (len(toks) - 2) + [0]))
    return out


def build_chain_dataset(src: ChainSource, n_top_equiv: int, seed: int, vocab: Vocab, train: bool):
    """train=True: samples from the training regime until the token budget n_top_equiv * U is used.
    train=False: n_top_equiv top-level samples (evaluation)."""
    rng = random.Random(seed)
    data, used, budget = [], 0, n_top_equiv * src.U
    while (used < budget) if train else (len(data) < n_top_equiv):
        lev, s = src.sample_train(rng) if train else src.sample_top(rng)
        toks = [BOS, vocab.stoi[f"L{lev}"]] + vocab.encode([f"p{i}" for i in s]) + [EOS]
        mask = [0] + [1] * (len(toks) - 2) + [0]  # level token not scored; primitives + EOS scored
        data.append((toks, mask))
        used += len(s)
    return data
