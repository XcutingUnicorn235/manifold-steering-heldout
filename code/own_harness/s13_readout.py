# S13 readout: held-out exact per chart with cell-clustered, prompt-clustered and crossed 95% CIs (2000 bootstrap draws),
# paired differences, snapping stats, CV selection and LOAO hit rates. Usage: python s13_readout.py <json> [<json> ...]
import sys, json
import numpy as np
from collections import Counter

NF = 4
SMOOTH = ["spline_rm", "spline_fm", "chord_rm", "chord_fm", "gp2d"]
FAKE = ["fakeform", "fakeroot", "fakeboth"]
ORDER = ["cent", "auto", "rf", "rfi", "root", "form", "fakeform", "fakeroot", "fakeboth", "gp2d", "spline_rm", "spline_fm",
         "chord_rm", "chord_fm"]


def oidx(c, kind): return c if kind == "rm" else (c % NF) * 20 + c // NF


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
    D = json.load(open(fn)); L = D["layer"]; rows = D["rows"]; sel = D["sel"]; rng = np.random.default_rng(0)
    print(f"===== Layer {L}  ({fn})  clean acc {D['clean_acc']:.3f}  rows {len(rows)}")
    by = {m: [d for d in rows if d["mode"] == m] for m in ORDER}
    key = lambda d: (d["seed"], d["h"], d["base"])
    ex = {m: {key(d): int(d["top"] == d["h"]) for d in by[m]} for m in ORDER}
    print(f"{'chart':10s} {'exact':>6s} {'crossed CI':>16s} {'cell CI':>16s} {'prompt CI':>16s} {'root':>6s} {'form':>6s} {'anchor':>7s} {'nbr':>6s}")
    summ = {}
    for m in ORDER:
        o = by[m]; v = [int(d["top"] == d["h"]) for d in o]; e = np.mean(v)
        cr = boot(o, v, "crossed", rng=rng); ce = boot(o, v, "cell", rng=rng); pp = boot(o, v, "prompt", rng=rng)
        rc = np.mean([d["top"] // NF == d["h"] // NF for d in o]); fc = np.mean([d["top"] % NF == d["h"] % NF for d in o])
        an = np.mean([d["anchor"] for d in o])
        nb = ""
        if m.startswith("chord") or m.startswith("spline"):
            k = m.split("_")[1]; hits = []
            for d in o:
                A = sel[str(d["seed"])]["anchors"]; oa = sorted(A, key=lambda a: oidx(a, k)); x = oidx(d["h"], k)
                lo = [a for a in oa if oidx(a, k) < x]; hi = [a for a in oa if oidx(a, k) > x]
                nbrs = ([lo[-1]] if lo else []) + ([hi[0]] if hi else [])
                hits.append(d["top"] in nbrs)
            nb = f"{np.mean(hits):.3f}"
        summ[m] = (e, cr)
        print(f"{m:10s} {e:6.3f} [{cr[0]:.3f}, {cr[1]:.3f}] [{ce[0]:.3f}, {ce[1]:.3f}] [{pp[0]:.3f}, {pp[1]:.3f}] {rc:6.3f} {fc:6.3f} {an:7.3f} {nb:>6s}")
    best_s = max(SMOOTH, key=lambda m: summ[m][0]); best_f = max(FAKE, key=lambda m: summ[m][0])
    for a, b in [("auto", best_s), ("auto", best_f), ("rf", "root"), ("rf", "form"), ("rfi", "rf")]:
        ks = sorted(set(ex[a]) & set(ex[b])); o = [dict(seed=k[0], h=k[1], base=k[2]) for k in ks]
        v = [ex[a][k] - ex[b][k] for k in ks]; cr = boot(o, v, "crossed", rng=rng)
        print(f"paired {a} - {b}: {np.mean(v):+.3f} crossed CI [{cr[0]:+.3f}, {cr[1]:+.3f}]")
    print("CV selection per seed: " + ", ".join(f"s{s} {v['auto']}" for s, v in sel.items()) +
          f"  -> {Counter(v['auto'] for v in sel.values()).most_common()}")
    for s, v in sel.items():
        print(f"  seed {s} CV ranking: " + " < ".join(f"{k} {e:.1f}" for k, e in sorted(v["cv"].items(), key=lambda z: z[1])[:5]))
    ks = list(next(iter(sel.values()))["loao"].keys())
    print("LOAO hit rate (mean over seeds): " + " ".join(f"{k} {np.mean([v['loao'][k] for v in sel.values()]):.3f}" for k in ks))
    from scipy.stats import spearmanr
    xs = [np.mean([v["loao"][k] for v in sel.values()]) for k in ks]; ys = [summ[k][0] for k in ks]
    print(f"Spearman(LOAO hit, held-out exact) over {len(ks)} charts: {spearmanr(xs, ys)[0]:.3f}")
    return L, summ


if __name__ == "__main__":
    res = [main(f) for f in sys.argv[1:]]
    json.dump({str(L): {m: [s[0], list(s[1])] for m, s in summ.items()} for L, summ in res},
              open(sys.argv[1].rsplit("/", 1)[0] + "/s13_summary.json", "w"))
