# S16 readout: exact / snap with 95% crossed CIs (held-out cells x base-prompt ids resampled independently), paired diffs, figure.
# Usage: python s16_readout.py <dir with s16_ages_L28.jsonl and s16_months_L28.jsonl> [png]
import sys, json, os
import numpy as np

D = sys.argv[1]; PNG = sys.argv[2] if len(sys.argv) > 2 else None
M = ["chord", "spline", "hats", "auto8", "pbgeo", "pbspl", "pbpath", "fwhats", "fwauto8", "pboracle", "cent"]
NB = 2000
TITLE = os.environ.get("S16_TITLE", "S16: held-out exact, Euclidean vs Fisher / pullback interpolation from anchors")


def load(c):
    f = os.path.join(D, f"s16_{c}_L28.jsonl")
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else []


def mats(R, key):
    bases = sorted({b for r in R for b in r["base"]}); bi = {b: i for i, b in enumerate(bases)}
    out = {}
    for m in M:
        X = np.full((len(R), len(bases)), np.nan)
        for i, r in enumerate(R):
            h = r["v"] if r["concept"] == "ages" else r["t"]
            lo = r["va"] if r["concept"] == "ages" else r["t"] - 1; hi = r["vb"] if r["concept"] == "ages" else r["t"] + 1
            for b, tp in zip(r["base"], r["top"][m]):
                X[i, bi[b]] = float(tp == h) if key == "exact" else float(tp in (lo, hi))
        out[m] = X
    return out


def est(X, wc, wp):
    W = wc[:, None] * wp[None, :] * ~np.isnan(X); return np.nansum(np.nan_to_num(X) * W) / W.sum()


def boot(Xs, seed=0):
    rng = np.random.default_rng(seed); n, p = Xs[0].shape; res = []
    for _ in range(NB):
        wc = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        wp = np.bincount(rng.integers(0, p, p), minlength=p).astype(float)
        res.append([est(X, wc, wp) for X in Xs])
    return np.array(res)


def ci(a): return np.percentile(a, [2.5, 97.5])


summary = {}
for c in ("ages", "months"):
    R = load(c)
    if not R: continue
    E = mats(R, "exact"); Sn = mats(R, "snap"); one = (np.ones(len(R)), None)
    print(f"\n== {c}: {len(R)} cells, seeds {sorted({r['seed'] for r in R})}")
    B = boot([E[m] for m in M] + [Sn[m] for m in M])
    summary[c] = {}
    for k, m in enumerate(M):
        n_, p_ = E[m].shape
        pe = est(E[m], np.ones(n_), np.ones(p_)); ps = est(Sn[m], np.ones(n_), np.ones(p_))
        lo, hi = ci(B[:, k]); slo, shi = ci(B[:, len(M) + k])
        ph = np.mean([r["ph"][m] for r in R]); dc = np.median([r["dist_cent"][m] for r in R])
        summary[c][m] = dict(exact=pe, lo=lo, hi=hi, snap=ps, slo=slo, shi=shi, ph=ph)
        print(f"  {m:9s} exact {pe:.3f} [{lo:.3f}, {hi:.3f}]  snap {ps:.3f} [{slo:.3f}, {shi:.3f}]  mean p(h) {ph:.3f}  "
              f"median |z - cent|/gap {dc:.2f}")
    print("  paired differences (exact, crossed CI):")
    for a, b in [("pbgeo", "spline"), ("pbspl", "spline"), ("pbpath", "spline"), ("fwhats", "hats"), ("fwauto8", "auto8"),
                 ("fwhats", "spline"), ("auto8", "spline"), ("pbgeo", "auto8"), ("pboracle", "spline")]:
        d = B[:, M.index(a)] - B[:, M.index(b)]; pt = summary[c][a]["exact"] - summary[c][b]["exact"]
        print(f"    {a} - {b}: {pt:+.3f} [{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}]")
    q = {k: np.mean([r["q_h"][k] for r in R]) for k in ("pbgeo", "pbspl", "pboracle")}
    print("  target mass on h (mean over cells x prompts): " + " ".join(f"{k} {v:.3f}" for k, v in q.items()))
    for k in ("pbgeo", "pbspl", "pboracle", "pbpath"):
        L0 = np.median([r["loss"][k][0] for r in R]); L1 = np.median([r["loss"][k][1] for r in R])
        print(f"  loss {k}: median start {L0:.4f} -> end {L1:.4f}")
    php = np.array([r["path_ph"] for r in R]); print("  Fisher-geodesic path: mean p(h) per point " +
                                                     " ".join(f"{x:.3f}" for x in php.mean(0)) + f"; mean per-cell max {php.max(1).mean():.3f}")
    print(f"  gate (cent exact >= .80): {'PASS' if summary[c]['cent']['exact'] >= .80 else 'FAIL'}")
    summary[c]["_n"] = len(R)

if PNG and summary:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    show = ["spline", "chord", "pbgeo", "pbspl", "pbpath", "fwhats", "auto8", "fwauto8", "pboracle", "cent"]
    lab = {"spline": "Euclid.\nspline", "chord": "chord", "pbgeo": "pullback\nFR-geodesic\nmidpoint", "pbspl": "pullback\nbelief\nspline",
           "pbpath": "Fisher\ngeodesic\npath", "fwhats": "Fisher-\nweighted\nfit", "auto8": "auto8\n(CV chart)",
           "fwauto8": "Fisher-\nweighted\nauto8", "pboracle": "pullback\nto true\n(oracle)", "cent": "true\ncentroid"}
    col = {"spline": "#888888", "chord": "#888888", "pbgeo": "#c0392b", "pbspl": "#c0392b", "pbpath": "#c0392b", "fwhats": "#c0392b",
           "auto8": "#2a7ab9", "fwauto8": "#2a7ab9", "pboracle": "#bbbbbb", "cent": "#bbbbbb"}
    cs = [c for c in ("ages", "months") if c in summary]
    fig, axs = plt.subplots(1, len(cs), figsize=(6.5 * len(cs), 4.2), squeeze=False)
    for ax, c in zip(axs[0], cs):
        s = summary[c]; x = np.arange(len(show))
        v = [s[m]["exact"] for m in show]; e = np.array([[s[m]["exact"] - s[m]["lo"], s[m]["hi"] - s[m]["exact"]] for m in show]).T
        ax.bar(x, v, color=[col[m] for m in show], yerr=e, capsize=3)
        ax.plot(x, [s[m]["snap"] for m in show], "k_", ms=14, mew=2, label="snap to a neighbouring anchor")
        ax.set_xticks(x); ax.set_xticklabels([lab[m] for m in show], fontsize=7); ax.set_ylim(0, 1.05)
        ax.set_ylabel("held-out exact (top-1)"); ax.set_title(f"{c}, Llama-3.1-8B L28, {s['_n']} held-out cells")
        ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.suptitle(TITLE,
                 fontsize=10)
    fig.tight_layout(); fig.savefig(PNG, dpi=150); print("saved", PNG)
