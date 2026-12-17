# S12 readout (= s13_readout.py generalised to rows x columns): held-out exact per chart with cell-, prompt- and crossed 95% CIs
# (2000 bootstrap draws), paired differences, snapping stats, CV selection and LOAO hit rates.
# Usage: python s12_readout.py <json> [<json> ...]   -> also writes s12_summary.json next to the first json
import sys, json, os
import numpy as np
from collections import Counter
from scipy.stats import spearmanr

SMOOTH = ["spline_rm", "spline_cm", "chord_rm", "chord_cm", "gp2d"]
FAKE = ["fakecol", "fakerow", "fakeboth"]
ORDER = ["cent", "auto", "rc", "row", "col", "fakecol", "fakerow", "fakeboth", "gp2d", "spline_rm", "spline_cm", "chord_rm", "chord_cm"]


def boot(rows, val, kind, B=2000, rng=None):
    cells = sorted({(d["seed"], d["h"]) for d in rows}); bases = sorted({d["base"] for d in rows})
    ci = {c: i for i, c in enumerate(cells)}; bi = {b: i for i, b in enumerate(bases)}
    cI = np.array([ci[(d["seed"], d["h"])] for d in rows]); bI = np.array([bi[d["base"]] for d in rows]); v = np.array(val, float)
    out = []
    for _ in range(B):
        wc = np.bincount(rng.integers(0, len(cells), len(cells)), minlength=len(cells)) if kind in ("cell", "crossed") else np.ones(len(cells))
        wb = np.bincount(rng.integers(0, len(bases), len(bases)), minlength=len(bases)) if kind in ("prompt", "crossed") else np.ones(len(bases))
        w = wc[cI] * wb[bI]
        out.append((w * v).sum() / max(w.sum(), 1e-9))
    return np.percentile(out, [2.5, 97.5])


def main(fn):
    D = json.load(open(fn)); L = D["layer"]; rows = D["rows"]; sel = D["sel"]; NF, NR = D["NF"], D["NR"]; rng = np.random.default_rng(0)
    oidx = lambda c, k: c if k == "rm" else (c % NF) * NR + c // NF
    print(f"===== {D['concept']} Layer {L}  ({os.path.basename(fn)})  {NR} rows x {NF} cols, clean acc {D['clean_acc']:.3f}  rows {len(rows)}")
    by = {m: [d for d in rows if d["mode"] == m] for m in ORDER}
    key = lambda d: (d["seed"], d["h"], d["base"])
    ex = {m: {key(d): int(d["top"] == d["h"]) for d in by[m]} for m in ORDER}
    print(f"{'chart':10s} {'exact':>6s} {'crossed CI':>16s} {'cell CI':>16s} {'prompt CI':>16s} {'row':>6s} {'col':>6s} {'anchor':>7s} {'nbr':>6s}")
    summ = {}
    for m in ORDER:
        o = by[m]; v = [int(d["top"] == d["h"]) for d in o]; e = np.mean(v)
        cr = boot(o, v, "crossed", rng=rng); ce = boot(o, v, "cell", rng=rng); pp = boot(o, v, "prompt", rng=rng)
        rc = np.mean([d["top"] // NF == d["h"] // NF for d in o]); fc = np.mean([d["top"] % NF == d["h"] % NF for d in o])
        an = np.mean([d["anchor"] for d in o]); nb = ""
        if m.startswith("chord") or m.startswith("spline"):
            k = m.split("_")[1]; hits = []
            for d in o:
                A = sel[str(d["seed"])]["anchors"]; oa = sorted(A, key=lambda a: oidx(a, k)); x = oidx(d["h"], k)
                lo = [a for a in oa if oidx(a, k) < x]; hi = [a for a in oa if oidx(a, k) > x]
                hits.append(d["top"] in (([lo[-1]] if lo else []) + ([hi[0]] if hi else [])))
            nb = f"{np.mean(hits):.3f}"
        summ[m] = (float(e), [float(cr[0]), float(cr[1])], float(rc), float(fc), float(an))
        print(f"{m:10s} {e:6.3f} [{cr[0]:.3f}, {cr[1]:.3f}] [{ce[0]:.3f}, {ce[1]:.3f}] [{pp[0]:.3f}, {pp[1]:.3f}] {rc:6.3f} {fc:6.3f} {an:7.3f} {nb:>6s}")
    best_s = max(SMOOTH, key=lambda m: summ[m][0]); best_f = max(FAKE, key=lambda m: summ[m][0])
    pairs = {}
    for a, b in [("auto", best_s), ("auto", best_f), ("rc", "row"), ("rc", "col")]:
        ks = sorted(set(ex[a]) & set(ex[b])); o = [dict(seed=k[0], h=k[1], base=k[2]) for k in ks]
        v = [ex[a][k] - ex[b][k] for k in ks]; cr = boot(o, v, "crossed", rng=rng)
        pairs[f"{a}-{b}"] = (float(np.mean(v)), [float(cr[0]), float(cr[1])])
        print(f"paired {a} - {b}: {np.mean(v):+.3f} crossed CI [{cr[0]:+.3f}, {cr[1]:+.3f}]")
    cnt = Counter(v['auto'] for v in sel.values())
    print("CV selection per seed: " + ", ".join(f"s{s} {v['auto']}" for s, v in sel.items()) + f"  -> {cnt.most_common()}")
    for s, v in sel.items():
        print(f"  seed {s} CV ranking: " + " < ".join(f"{k} {e:.1f}" for k, e in sorted(v["cv"].items(), key=lambda z: z[1])[:4]))
    ks = list(next(iter(sel.values()))["loao"].keys())
    lo = {k: float(np.mean([v["loao"][k] for v in sel.values()])) for k in ks}
    print("LOAO hit rate (mean over seeds): " + " ".join(f"{k} {lo[k]:.3f}" for k in ks))
    kk = list(ks)
    sp = spearmanr([lo[k] for k in kk], [summ[k][0] for k in kk])[0]
    print(f"Spearman(LOAO hit, held-out exact) over {len(kk)} charts: {sp:.3f}")
    return f"{D['concept']}_L{L}", dict(charts=summ, pairs=pairs, cv=dict(cnt), loao=lo, spearman=float(sp), clean=D["clean_acc"], NR=NR, NF=NF)


if __name__ == "__main__":
    res = dict(main(f) for f in sys.argv[1:])
    json.dump(res, open(os.path.join(os.path.dirname(sys.argv[1]), "s12_summary.json"), "w"), indent=1)
