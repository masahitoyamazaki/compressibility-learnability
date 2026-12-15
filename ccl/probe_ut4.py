"""Linear probes on saved UT4 models (L=8 and 16, N=2^17, several seeds): can the weight-k coordinates be read out
linearly from the residual stream at the last input position (<sep> / last hint token)?"""
import glob, json, sys
import numpy as np, torch
from .data import build_group_dataset, group_vocab, SEP
from .groups import get_group
from .model import GPT
from .train import collate

G = get_group("UT4"); vocab = group_vocab()


def coords_of(toks):
    # recompute the element from the input word
    itos = vocab.itos
    w = []
    for t in toks[1:]:
        if t == SEP:
            break
        s = itos[t]
        i = int(s[1:]); w.append(2 * i + (1 if s[0] == "X" else 0))
    return G.eval(w)


weights = [j - i for (i, j) in G.idx]
print("| model | L | seed | layer | R2 weight1 | R2 weight2 | R2 weight3 |\n|---|---|---|---|---|---|---|")
summary = {}
for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "runs/p4probe/*.pt")):
    ck = torch.load(f, map_location="cpu")
    a = ck["args"]
    m = GPT(ck["vocab"], d=a["d"], layers=a["layers"], heads=a["heads"], max_len=ck["max_len"])
    m.load_state_dict(ck["state"]); m.eval()
    data = build_group_dataset(G, 6000, a["L"], 4242, vocab, True, a["target"])
    Y = np.array([coords_of(t) for t, _ in data], dtype=float)  # (01)(02)(03)(12)(13)(23)
    toks, mask = collate(data, "cpu")
    # position of the last input token = position before the first scored target
    pos = mask.argmax(1)
    with torch.no_grad():
        _, hid = m(toks, pad_mask=(toks == 0), return_hidden=True)
    for li, h in enumerate(hid):
        H = h[torch.arange(len(pos)), pos].numpy()
        H = np.hstack([H, np.ones((len(H), 1))])
        tr, te = slice(0, 4000), slice(4000, 6000)
        r2 = []
        for wgt in [1, 2, 3]:
            cols = [c for c, w in enumerate(weights) if w == wgt]
            Yt = Y[:, cols]
            beta = np.linalg.solve(H[tr].T @ H[tr] + 1e-2 * np.eye(H.shape[1]), H[tr].T @ Yt[tr])
            pred = H[te] @ beta
            r2.append(1 - ((pred - Yt[te]) ** 2).sum() / ((Yt[te] - Yt[te].mean(0)) ** 2).sum())
        print(f"| {a['target']} | {a['L']} | {a['seed']} | {li + 1} | {r2[0]:.2f} | {r2[1]:.2f} | {r2[2]:.2f} |")
        k = (a["target"], a["L"], a["seed"])
        summary[k] = [max(x, y) for x, y in zip(summary.get(k, [-9] * 3), r2)]
print("\n## best layer, median over seeds (min..max)\n\n| model | L | seeds | R2 w1 | R2 w2 | R2 w3 |\n|---|---|---|---|---|---|")
for tg, L in sorted({(k[0], k[1]) for k in summary}):
    v = np.array([summary[k] for k in summary if k[:2] == (tg, L)])
    cell = lambda j: f"{np.median(v[:, j]):.2f} ({v[:, j].min():.2f}..{v[:, j].max():.2f})"
    print(f"| {tg} | {L} | {len(v)} | {cell(0)} | {cell(1)} | {cell(2)} |")
