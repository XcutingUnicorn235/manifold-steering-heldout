# useful7 readout. Usage: python u7_readout.py <dir with <task>_L<layer>.json> [tasks...]
# Exact / snap per (task, layer, mode), 95% CI crossed over held-out classes (h) and base-prompt ids (4000 draws), cells pooled
# over seeds; clock: hour-mod-12 and, for opp, share of outputs equal to h + 12 (AM/PM of the target). Selected periods per seed.
import sys, glob, json, os, re, collections, numpy as np
rng = np.random.default_rng(0)


def crossed(rows, f):
    hs = sorted({r["h"] for r in rows}); bs = sorted({r["base"] for r in rows})
    M = np.full((len(hs), len(bs)), np.nan); C = np.zeros_like(M)
    S = np.zeros_like(M)
    for r in rows:
        i, j = hs.index(r["h"]), bs.index(r["base"]); S[i, j] += f(r); C[i, j] += 1
    pt = np.mean([f(r) for r in rows]); b = []
    for _ in range(4000):
        ri = rng.integers(0, len(hs), len(hs)); cj = rng.integers(0, len(bs), len(bs))
        s = S[np.ix_(ri, cj)].sum(); c = C[np.ix_(ri, cj)].sum()
        if c: b.append(s / c)
    return pt, np.percentile(b, 2.5), np.percentile(b, 97.5)


files = sorted(glob.glob(f"{sys.argv[1]}/*_L*.json"))
want = sys.argv[2:]
for f in files:
    D = json.load(open(f)); t, L, N = D["task"], D["layer"], D["N"]
    if want and t not in want: continue
    rows = D["rows"]; modes = list(dict.fromkeys(r["mode"] for r in rows))
    print(f"## {t} L{L}  clean acc {D['clean_acc']:.3f}  cells {len(D['cells'])}  held-out classes {len({r['h'] for r in rows})}")
    for m in modes:
        o = [r for r in rows if r["mode"] == m]
        ex = crossed(o, lambda r: float(r["top"] == r["h"]))
        sn = np.mean([r["top"] in (r["left"], r["right"]) for r in o])
        s = f"  {m:7s} n {len(o):4d} exact {ex[0]:.3f} [{ex[1]:.3f}, {ex[2]:.3f}]  snap {sn:.3f}"
        if N == 24:
            e12 = crossed(o, lambda r: float(r["top"] % 12 == r["h"] % 12)); s += f"  hour-mod-12 {e12[0]:.3f} [{e12[1]:.3f}, {e12[2]:.3f}]"
            if m == "opp":
                hit = [r for r in o if r["top"] % 12 == r["h"] % 12]
                s += f"  opp: top = h+12 {np.mean([r['top'] == (r['h'] + 12) % 24 for r in o]):.3f}, of hour-right {np.mean([r['top'] == (r['h'] + 12) % 24 for r in hit]) if hit else float('nan'):.3f}"
        print(s)
    first = collections.Counter(); allp = []
    for k, v in D["sel"].items():
        p = v["cyc8"]; allp.append(p)
        if p: first[round(p[0], 1)] += 1
    print(f"  cyc8 first period per anchor set: {dict(first)}  (n sets {len(D['sel'])})")
    print(f"  cyc8 period sets: {[ [round(x, 2) for x in p] for p in allp][:20]}")
