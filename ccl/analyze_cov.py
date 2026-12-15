"""Compare finite-length coverage baselines (runs/cov) with measured N* (Protocol II panel)."""
import glob, json, math, sys
from collections import defaultdict
import numpy as np
from .analyze import n_star

cov = defaultdict(lambda: defaultdict(list))
for f in glob.glob("runs/cov/*.json"):
    d = json.load(open(f))
    for kind in ("joint", "coord"):
        if kind in d["curve"][0]:
            ns, cens = n_star([(c["N"], c[kind]) for c in d["curve"]], 0.9)
            cov[(d["group"], d["L"])][kind].append(ns)
            cov[(d["group"], d["L"])][kind + "_at_max"].append(d["curve"][-1][kind])


def meas(pats=("runs/p4i/*.json", "runs/p3B/*.json", "runs/p7a/*.json", "runs/p7b/*.json", "runs/p7c/*.json")):
    D = defaultdict(lambda: defaultdict(list))
    for p in pats:
        for f in glob.glob(p):
            r = json.load(open(f))
            if r["args"].get("target", "nf") != "nf":
                continue
            D[(r["meta"]["group"], r["args"]["L"])][r["args"]["n_train"]].append(r["best"]["fixedL_exact"])
    out = {}
    for k, d in D.items():
        ns, c = n_star([(n, float(np.median(v))) for n, v in sorted(d.items())], 0.9)
        out[k] = (ns, c, max(d))
    return out


M = meas()
M1 = meas(("runs/p1/*.json",))
fmt = lambda x: ">2^23" if not math.isfinite(x) else (f"{x/1e3:.1f}k" if x >= 1e3 else f"{x:.0f}")
print("| group | L | measured N* (Prot. I) | measured N* (Prot. II) | coord-coverage N* | joint-coverage N* (acc at 2^23) |")
print("|---|---|---|---|---|---|")
for (g, L) in sorted(cov, key=lambda k: (["Z2","Z3","Z4","Z6","UT3","UT4","UT5","F2","BS12","Lamplighter","S4","A5"].index(k[0]), k[1])):
    c = cov[(g, L)]
    m = M.get((g, L))
    ms = "—" if m is None else (f">{fmt(m[2])}" if m[1] else fmt(m[0]))
    m1 = M1.get((g, L))
    ms1 = "—" if m1 is None else (f">{fmt(m1[2])}" if m1[1] else fmt(m1[0]))
    co = fmt(np.median(c["coord"])) if "coord" in c else "—"
    jo = fmt(np.median(c["joint"])) + ("" if math.isfinite(np.median(c["joint"])) else f" ({np.median(c['joint_at_max']):.2f})")
    print(f"| {g} | {L} | {ms1} | {ms} | {co} | {jo} |")
