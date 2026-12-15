"""Paper figures from run JSONs (Protocol II data only).  python make_figures.py  -> ../paper/figures/*.pdf"""
import glob, json, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ccl.analyze import n_star

OUT = "../paper/figures"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # fixed categorical order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
                     "lines.markersize": 4.5, "legend.frameon": False, "font.family": "serif",
                     "mathtext.fontset": "cm", "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


def curves(pat, key, metric, which="best"):
    D = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(pat):
        r = json.load(open(f))
        k = key(r)
        if k is None:
            continue
        D[k][r["args"]["n_train"]].append(r[which][metric])
    return {k: [(n, float(np.median(v))) for n, v in sorted(d.items())] for k, d in D.items()}


def label_end(ax, x, y, s, color=INK, dx=1.08, **kw):
    ax.annotate(s, (x, y), xytext=(x * dx, y), color=INK, va="center", fontsize=8, **kw)


# ---------------- Fig: N* vs L
def fig_nstar():
    k = lambda r: (r["meta"]["group"], r["args"]["L"])
    src = {**curves("runs/p4i/*.json", k, "fixedL_exact"),
           **curves("runs/p3B/*.json", lambda r: k(r) if r["args"]["target"] == "nf" else None, "fixedL_exact"),
           **curves("runs/p7a/*.json", k, "fixedL_exact"), **curves("runs/p7b/*.json", k, "fixedL_exact")}
    for key, c in curves("runs/p7c/*.json", k, "fixedL_exact").items():  # N extended to 2^19
        src[key] = sorted(src[key] + c)
    groups = [("Z2", r"$\mathbb{Z}^2$", "o"), ("Z4", r"$\mathbb{Z}^4$", "s"), ("UT3", r"$H_3=\mathrm{UT}_3$", "^"),
              ("UT4", r"$\mathrm{UT}_4$", "v"), ("F2", r"$F_2$", "D"), ("Lamplighter", "lamplighter", "P")]
    fig, ax = plt.subplots(figsize=(4.2, 3.1))
    for i, (G, name, mk) in enumerate(groups):
        pts, lb = [], []
        for L in [8, 16, 24, 32]:
            c = src.get((G, L))
            if not c:
                continue
            ns, cens = n_star(c, 0.9)
            if c[0][1] >= 0.9:
                ns = c[0][0]  # at the grid floor: plot as upper bound
            if not cens:
                pts.append((L, ns))
            else:
                lb.append((L, c[-1][0]))  # not reached within the grid: N* > N_max
        x, y = zip(*pts)
        ax.plot(x, y, marker=mk, color=C[i], label=name)
        for L, nmax in lb:  # lower bound: open marker + arrow, dotted link to last finite point
            ax.plot([x[-1], L], [y[-1], nmax], ls=":", color=C[i], lw=1.2)
            ax.plot([L], [nmax], marker=mk, mfc="white", mec=C[i], ls="none")
            ax.annotate("", xy=(L, nmax * 1.9), xytext=(L, nmax * 1.12),
                        arrowprops=dict(arrowstyle="-|>", color=C[i], lw=1.0, mutation_scale=7))
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks([8, 16, 24, 32]); ax.set_xticklabels(["8", "16", "24", "32"]); ax.minorticks_off()
    ax.set_xlim(7, 36); ax.set_ylim(top=2.5e6); ax.set_xlabel("word length $L$"); ax.set_ylabel(r"$N^*$ (samples to 90% exact match)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.8)
    fig.savefig(f"{OUT}/fig_nstar.pdf"); plt.close(fig)


# ---------------- Fig: scaffold (learning curves for output variants)
def fig_scaffold():
    """P8: free-running greedy accuracy of the top coordinate, on test words whose top coordinate is nonzero."""
    D = defaultdict(lambda: defaultdict(list))
    for f in glob.glob("runs/p8[abcd]/*.json") + glob.glob("runs/p9a/*.json") + glob.glob("runs/p10a/*.json"):
        r = json.load(open(f))
        D[(r["meta"]["group"], r["args"]["target"], r["args"]["L"])][r["args"]["n_train"]].append(
            r["meta"]["fixedL_gen"]["top_acc_nonzero"])
    sty = {"nf": ("full normal form", C[0], "o", "-"), "abfirst": ("abelian part, then top", C[1], "s", "-"),
           "byweight": ("all layers by weight, then top", C[2], "^", "-"),
           "center": ("top coordinate only", C[3], "v", "-"),
           "center_hint": ("abelian part given, top out", C[4], "D", "-"),
           "hint_all": ("all lower layers given, top out", C[5], "P", "-"),
           "topfirst": ("top first, then all layers", INK, "*", "--"),
           "lay_2": ("weight 2, then top", C[6], "o", "-"), "lay_23": ("weights 2, 3, then top", C[7], "s", "-"),
           "lay_12": ("weights 1, 2, then top", C[6], "x", "--"), "lay_3": ("weight 3, then top", INK2, "v", "--")}
    std = ["nf", "abfirst", "byweight", "center", "center_hint", "hint_all"]
    lay = ["byweight", "lay_23", "lay_2", "lay_12", "lay_3", "center"]
    panels = [("UT3", 16, std, r"(a) $H_3$, $L=16$"), ("UT4", 8, std + ["topfirst"], r"(b) $\mathrm{UT}_4$, $L=8$"),
              ("UT4", 16, std + ["topfirst"], r"(c) $\mathrm{UT}_4$, $L=16$"), ("UT5", 16, std, r"(d) $\mathrm{UT}_5$, $L=16$"),
              ("UT5", 8, lay, r"(e) $\mathrm{UT}_5$, $L=8$: which layers"),
              ("UT5", 16, lay, r"(f) $\mathrm{UT}_5$, $L=16$: which layers")]
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.9), sharey=True)
    axs = axs.ravel()
    seen = {}
    for ax, (G, L, vs, title) in zip(axs, panels):
        for tg in vs:
            d = D.get((G, tg, L))
            if not d:
                continue
            name, col, mk, ls = sty[tg]
            x = sorted(d); v = [np.array(d[n]) for n in x]
            ax.fill_between(x, [a.min() for a in v], [a.max() for a in v], color=col, alpha=0.12, lw=0)
            h, = ax.plot(x, [np.median(a) for a in v], marker=mk, color=col, ls=ls, lw=1.3, ms=3.5)
            seen.setdefault(tg, h)
        ax.axhline(0.9, color=INK2, lw=0.8, ls=":")
        ax.set_xscale("log", base=2); ax.set_title(title, fontsize=8, color=INK)
        ax.set_ylim(0, 1.02)
        if G == "UT3" or L == 8 and G == "UT5":
            pass
    for i in (3, 4, 5):
        axs[i].set_xlabel("training samples $N$")
    axs[0].set_ylabel("top coordinate correct\n(nonzero cases)"); axs[3].set_ylabel("top coordinate correct\n(nonzero cases)")
    fig.tight_layout()
    order = std + ["topfirst", "lay_23", "lay_2", "lay_12", "lay_3"]
    fig.legend([seen[t] for t in order], [sty[t][0] for t in order], loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.15), fontsize=7.2)
    fig.savefig(f"{OUT}/fig_scaffold.pdf"); plt.close(fig)


# ---------------- Fig: E1 hierarchical vs flat
def fig_e1():
    kk = lambda r: (r["meta"]["D"], r["meta"]["K_top"], r["args"]["zipf"], r["meta"]["flat"])
    src = {**curves("runs/p3C/*.json", kk, "excess_bits_per_seq", "best_nll"),
           **curves("runs/p4g/*.json", kk, "excess_bits_per_seq", "best_nll"),
           **curves("runs/p9h/*.json", lambda r: kk(r) if r["args"].get("src_seed", 0) == 0 else None,
                    "excess_bits_per_seq", "best_nll")}  # block-flat (flat=2), package 9
    from matplotlib.lines import Line2D
    panels = [(r"(a) $K_{\rm top}=256$ fixed, depth $D$ varied",
               [((2, 256), "$D=2$"), ((3, 256), "$D=3$"), ((4, 256), "$D=4$")]),
              (r"(b) $D=4$ fixed, $K_{\rm top}$ varied",
               [((4, 256), r"$K_{\rm top}=256$"), ((4, 1024), r"$K_{\rm top}=1024$")])]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for p, (ax, (title, sets)) in enumerate(zip(axs, panels)):
        for i, ((D, Kt), name) in enumerate(sets):
            col = C[i] if p == 0 else C[3 + i]
            for flat, ls, mk in [(0, "-", "o"), (2, ":", "^"), (1, "--", "x")]:
                if (D, Kt, 1.0, flat) not in src:
                    continue
                c = [(n, max(e, 0.05)) for n, e in src[(D, Kt, 1.0, flat)]]
                x, y = zip(*c)
                ax.plot(x, y, ls=ls, marker=mk, color=col, label=name if flat == 0 else None)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel("training samples $N$"); ax.set_title(title, fontsize=8.5, color=INK)
        l1 = ax.legend(loc="upper right", fontsize=7.5)
        ax.add_artist(l1)
    axs[0].set_ylabel("excess loss (bits/sample)")
    fig.legend([Line2D([], [], color=INK2, marker="o"), Line2D([], [], color=INK2, ls=":", marker="^"),
                Line2D([], [], color=INK2, ls="--", marker="x")],
               ["hierarchical", "block-flat (shared level-1 parts only)", "flat (same entropy)"],
               loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.14), fontsize=7.5)
    fig.savefig(f"{OUT}/fig_e1.pdf"); plt.close(fig)


# ---------------- Fig: UT4 single-coordinate targets (packages 8, 9)
def fig_coord():
    D = defaultdict(lambda: defaultdict(list))
    # corner: top-only runs (UT4_center_L*, not UT4_center_hint_*), seeds 0-2 (package 8) and 3-5 (package 10)
    for f in (glob.glob("runs/p9g/*.json") + glob.glob("runs/p8b/UT4_center_L*.json")
              + glob.glob("runs/p10a/UT4_center_L*.json")):
        r = json.load(open(f))
        g = r["meta"]["fixedL_gen"]
        k = (r["args"]["target"], r["args"]["L"])
        D[k + ("all",)][r["args"]["n_train"]].append(g["exact"])
        D[k + ("nz",)][r["args"]["n_train"]].append(g["top_acc_nonzero"])
    sty = [("coord_01", "weight 1: entry $(1,2)$", C[0], "o"), ("coord_02", "weight 2: entry $(1,3)$", C[1], "s"),
           ("center", "weight 3: entry $(1,4)$", C[7], "^")]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, L in zip(axs, (8, 16)):
        for t, name, col, mk in sty:
            for which, ls in [("all", "-"), ("nz", "--")]:
                d = D.get((t, L, which))
                if not d:
                    continue
                x = sorted(d); v = [np.array(d[n]) for n in x]
                if which == "all":
                    ax.fill_between(x, [a.min() for a in v], [a.max() for a in v], color=col, alpha=0.12, lw=0)
                ax.plot(x, [np.median(a) for a in v], marker=mk, color=col, ls=ls, lw=1.3, ms=3.5,
                        mfc=col if which == "all" else "white", label=name if which == "all" else None)
        ax.axhline(0.9, color=INK2, lw=0.8, ls=":")
        ax.set_xscale("log", base=2); ax.set_ylim(0, 1.02)
        ax.set_xlabel("training samples $N$"); ax.set_title(rf"$\mathrm{{UT}}_4$, $L={L}$", fontsize=8.5)
    axs[0].set_ylabel("requested entry correct")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=m) for _, _, c, m in sty]
    h += [Line2D([], [], color=INK2, ls="-"), Line2D([], [], color=INK2, ls="--", marker="o", mfc="white")]
    fig.legend(h, [s[1] for s in sty] + ["all test words", "words with the entry nonzero"], loc="lower center",
               ncol=5, bbox_to_anchor=(0.5, -0.1), fontsize=7.2)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_coord.pdf"); plt.close(fig)


# ---------------- Fig: T-eq on identical pairs (package 9)
def fig_teqpipe():
    def load(pat, val):
        D = defaultdict(lambda: defaultdict(list))
        for f in glob.glob(pat):
            r = json.load(open(f))
            D[(r["args"]["group"], r["args"]["L"])][r["args"]["n_train"]].append(val(r))
        return D
    pipe = load("runs/p9b/*_nfpipe_*.json", lambda r: r["meta"]["eq_pipe"]["acc"])
    dire = load("runs/p9b/*_eqdirect_*.json", lambda r: r["best"]["exact"])
    one = load("runs/p9c/*.json", lambda r: r["best"]["exact"])
    groups = [("UT3", r"$H_3$"), ("F2", r"$F_2$"), ("BS12", r"$BS(1,2)$"), ("Lamplighter", "lamplighter")]
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.9), sharex=True, sharey=True)
    arms = [(pipe, "compare generated normal forms", C[0], "o", "-"), (dire, "decide directly (yes/no)", C[1], "s", "-"),
            (one, "first word only (control)", INK2, "x", ":")]
    hs = []
    for i, L in enumerate((8, 12)):
        for j, (G, name) in enumerate(groups):
            ax = axs[i, j]
            for D, lab, col, mk, ls in arms:
                d = D.get((G, L))
                if not d:
                    continue
                x = sorted(d); v = [np.array(d[n]) for n in x]
                ax.fill_between(x, [a.min() for a in v], [a.max() for a in v], color=col, alpha=0.12, lw=0)
                h, = ax.plot(x, [np.median(a) for a in v], marker=mk, color=col, ls=ls, lw=1.3, ms=3.2, label=lab)
                if i == 0 and j == 0:
                    hs.append(h)
            ax.axhline(0.9, color=INK2, lw=0.8, ls=":"); ax.axhline(0.5, color=GRID, lw=1.0)
            ax.set_xscale("log", base=2); ax.set_ylim(0.4, 1.02)
            ax.set_title(f"{name}, $L={L}$", fontsize=8)
            if i == 1:
                ax.set_xlabel("training samples $N$")
        axs[i, 0].set_ylabel("accuracy on the same pairs")
    fig.tight_layout()
    fig.legend(hs, [a[1] for a in arms], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=7.5)
    fig.savefig(f"{OUT}/fig_teqpipe.pdf"); plt.close(fig)


# ---------------- Fig: chain source
def fig_chain():
    m = lambda r: r["meta"]
    a = curves("runs/p4h/*.json", lambda r: (m(r)["D"], m(r)["regime"]), "excess_bits_per_seq", "best_nll")
    g = curves("runs/p6/*.json", lambda r: (m(r)["D"], m(r)["n_sub"], m(r)["K"], m(r)["deep"], m(r)["regime"]),
               "gen_nll_bits_per_seq", "best_nll")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax = axs[0]
    Ds = [2, 3, 4, 5, 6]
    for i, (r, name, mk) in enumerate([("top", "hierarchical, top-level data", "o"),
                                       ("all", "hierarchical, all levels", "s"), ("flat", "flat control", "x")]):
        y = [dict(a[(D, r)])[4096] for D in Ds]
        ax.plot(Ds, y, marker=mk, color=[C[0], C[2], C[1]][i], label=name)
    ax.set_yscale("log"); ax.set_xticks(Ds)
    ax.set_xticklabels([f"{D}\n({U})" for D, U in zip(Ds, [13, 29, 61, 125, 253])])
    ax.set_xlabel("depth $D$ (unwrapped length $U$)"); ax.set_ylabel(r"excess loss at $N=2^{12}$ (bits)")
    ax.set_title("fitting the corpus: depth is almost free", fontsize=8.5)
    ax.legend(fontsize=7.2)
    ax = axs[1]
    for i, (key, name) in enumerate([((4, 1, 16, 2), "verbatim"), ((4, 64, 16, 2), "renamed instances")]):
        for r, ls, mk in [("top", "--", "x"), ("all", "-", "o")]:
            x, y = zip(*g[key + (r,)])
            ax.plot(x, y, ls=ls, marker=mk, color=C[i * 2],
                    label=f"{name}, {'top-level data' if r == 'top' else 'all levels'}")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("token budget $N$ (top-level samples)"); ax.set_ylabel("NLL, novel statements (bits)")
    ax.set_title(r"new compositions ($D=4$): lemmas help", fontsize=8.5)
    ax.legend(fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout(w_pad=2)
    fig.savefig(f"{OUT}/fig_chain.pdf"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in [fig_nstar, fig_scaffold, fig_e1, fig_chain, fig_coord, fig_teqpipe]:
        f(); print("ok", f.__name__)
