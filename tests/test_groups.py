"""Correctness tests. Run:  python -m tests.test_groups   (from research/)"""
import random

from ccl.groups import REGISTRY, Group, get_group
from ccl.data import MacroSource, sardinas_patterson, group_vocab, build_group_dataset


def check_group(name, trials=300, L=20, seed=0):
    G = get_group(name)
    rng = random.Random(seed)
    e = G.normal_form(G.identity())
    for _ in range(trials):
        w = [rng.randrange(2 * G.n_gens) for _ in range(rng.randint(0, L))]
        x = G.normal_form(G.eval(w))
        # w w^-1 = e
        assert G.normal_form(G.eval(w + Group.inverse_word(w))) == e, (name, w)
        # relator insertion at random position leaves the element unchanged
        for r in G.relators():
            assert G.normal_form(G.eval(r)) == e, (name, "relator not trivial", r)
            pos = rng.randint(0, len(w))
            w2 = w[:pos] + r + w[pos:]
            assert G.normal_form(G.eval(w2)) == x, (name, w, r, pos)
        # conjugated relator insertion
        if G.relators():
            r = rng.choice(G.relators())
            u = [rng.randrange(2 * G.n_gens) for _ in range(rng.randint(0, 5))]
            pos = rng.randint(0, len(w))
            w3 = w[:pos] + u + r + Group.inverse_word(u) + w[pos:]
            assert G.normal_form(G.eval(w3)) == x, (name, "conj")
        # tokens round trip through vocab
        group_vocab().encode(G.nf_tokens(G.eval(w)))
    return True


def check_nontrivial(name, seed=1):
    """Sanity: different random words usually give different elements (not a trivial group)."""
    G = get_group(name)
    rng = random.Random(seed)
    nfs = {G.normal_form(G.eval([rng.randrange(2 * G.n_gens) for _ in range(12)])) for _ in range(200)}
    assert len(nfs) > 10, (name, len(nfs))


def check_specific():
    # Heisenberg: [x0, x1] = central element with corner entry 1
    H = get_group("UT3")
    c = H.eval([0, 2, 1, 3])
    assert c == (0, 1, 0), c
    # BS(1,2): t a t^-1 = a^2
    B = get_group("BS12")
    assert B.eval([2, 0, 3]) == B.eval([0, 0])
    # A5 / S4 orders via closure
    for name, order in [("S4", 24), ("A5", 60)]:
        G = get_group(name)
        seen = {G.identity()}
        frontier = [G.identity()]
        while frontier:
            nxt = []
            for x in frontier:
                for i in range(2 * G.n_gens):
                    y = G.mul_gen(x, i)
                    if y not in seen:
                        seen.add(y)
                        nxt.append(y)
            frontier = nxt
        assert len(seen) == order, (name, len(seen))
    # growth sanity: ball sizes for Z2 match 2r^2+2r+1
    Z = get_group("Z2")
    ball = {Z.identity()}
    frontier = [Z.identity()]
    for r in range(1, 6):
        nxt = []
        for x in frontier:
            for i in range(4):
                y = Z.mul_gen(x, i)
                if y not in ball:
                    ball.add(y)
                    nxt.append(y)
        frontier = nxt
        assert len(ball) == 2 * r * r + 2 * r + 1


def check_macros():
    assert sardinas_patterson([(0,), (0, 1), (1, 1)]) is True   # UD (suffix code)
    assert sardinas_patterson([(0,), (0, 1), (1,)]) is False    # 01 = 0.1
    for flat in (False, True):
        s = MacroSource(k=8, K=16, m=3, D=2, flat=flat, seed=3)
        assert all(len(c) == 9 for c in s.codebook)
        assert sardinas_patterson(s.codebook)
    h = MacroSource(seed=3)
    f = MacroSource(seed=3, flat=True)
    assert abs(h.H_sample_bits - f.H_sample_bits) < 1e-12
    assert h.description_bits() < f.description_bits()


if __name__ == "__main__":
    for name in REGISTRY:
        check_group(name)
        check_nontrivial(name) if name not in () else None
        print("ok", name)
    check_specific()
    print("ok specific")
    check_macros()
    print("ok macros")
    v = group_vocab()
    for name in REGISTRY:
        G = get_group(name)
        d = build_group_dataset(G, 2000, 32, 0, v)
        lens = [len(t) for t, _ in d]
        tl = [sum(m) for _, m in d]
        print(f"{name:12s} seq_len max {max(lens):4d}  mean target len {sum(tl)/len(tl):6.1f}")


def test_abelianization_and_eq():
    import random as _r
    from ccl.data import eq_pool, build_eq_dataset, group_vocab
    rng = _r.Random(0)
    for name in ["Z2", "Z4", "UT3", "UT4", "F2", "BS12", "Lamplighter"]:
        G = get_group(name)
        # abelianization is a homomorphism-invariant: relators map to the identity image
        e_ab = G.abelianization(G.identity())
        for r in G.relators():
            assert G.abelianization(G.eval(r)) == e_ab, (name, r)
        # commutators lie in the kernel
        for _ in range(20):
            u = [rng.randrange(2 * G.n_gens) for _ in range(5)]
            v = [rng.randrange(2 * G.n_gens) for _ in range(5)]
            c = u + v + G.inverse_word(u) + G.inverse_word(v)
            assert G.abelianization(G.eval(c)) == e_ab, name
        pool = eq_pool(G, 8, 1, 2000)
        vocab = group_vocab(eq=True)
        data = build_eq_dataset(pool, 200, 0, vocab)
        yes = vocab.stoi["yes"]
        inv = {i: s for s, i in vocab.stoi.items()}
        for toks, mask in data:
            sep = [i for i, t in enumerate(toks) if t == 2]
            dec = lambda seg: [ (int(inv[t][1:]) * 2 + (inv[t][0] == "X")) for t in seg]
            u, v = dec(toks[1:sep[0]]), dec(toks[sep[0] + 1:sep[1]])
            same = G.normal_form(G.eval(u)) == G.normal_form(G.eval(v))
            assert same == (toks[-2] == yes), name
            if not name.startswith("Z"):  # abelian groups: negatives cannot share G^ab
                assert G.abelianization(G.eval(u)) == G.abelianization(G.eval(v)), name
        assert abs(sum(t[-2] == yes for t, _ in data) / len(data) - 0.5) < 0.01
    print("abelianization / T-eq ok")


if __name__ == "__main__":
    test_abelianization_and_eq()
