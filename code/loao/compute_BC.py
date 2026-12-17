# Strata B (age, t1 harness: I20 designs, I08 ablations) and C (months, s06 harness), nested + non-nested LOAO and outcomes.
# Output: out_B.json, out_C.json.
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from scipy.interpolate import CubicSpline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lc_lib import *
from cyc_lib import *

TL = os.environ["OWN_RUNS_DIR"]  # outputs of the own-harness runs (i09, t2, pulled_fixmu, pulled_t1c, s12, s13)
HERE = os.path.dirname(os.path.abspath(__file__))
FAMS = ["10", "5", "3.33", "2.5", "2"]


def family(T):
    for c, nm in ((10.0, "10"), (5.0, "5"), (10.0 / 3, "3.33"), (2.5, "2.5"), (2.0, "2")):
        if abs(T - c) <= 0.1 * c: return nm
    return "long" if T > 10.5 else "other"


_H = {}
def ages():
    if "a" not in _H:
        z = np.load(f"{TL}/i09/pulled/nat_ages.npz"); _H["a"] = (z["L28"].astype(np.float64), z["y"])
    return _H["a"]


def t1_C(Avals):
    H, res = ages(); m = np.isin(res, Avals); mu = H[m].mean(0); U = np.linalg.svd(H[m] - mu, full_matrices=False)[2][:64]
    Z = (H - mu) @ U.T; return np.stack([Z[res == v].mean(0) for v in range(10, 101)])


def lookup_pred(A, Ca, Avals, K, t, tval):
    def B_(vi, vv):
        oh = np.zeros((len(vv), 10)); oh[np.arange(len(vv)), np.asarray(vv) % 10] = 1
        return np.concatenate([hats(np.asarray(vi, float), K), oh], 1)
    m0 = Ca.mean(0); B = B_(A, Avals); G = B.T @ B; W = np.linalg.solve(G + penalty(G, len(K)), B.T @ (Ca - m0))
    return m0 + B_([t], [tval])[0] @ W


def i20_task(name):
    d = json.load(open(f"{TL}/t2/pulled/i20.json"))["designs"][name]; Av = d["anchors"]; C = t1_C(Av)
    Aidx = np.array([v - 10 for v in Av], float); Ca = C[[v - 10 for v in Av]]; Avals = np.array(Av)
    def charts(A, Y, vals, t, tval, sel):
        m0 = Y.mean(0); S = sel[1]; K = knots(0.0, 90.0, S); per = sel[2]
        return {"auto8": m0 + predict(t, K, per, fit(A, Y - m0, K, per))[0], "lookup": lookup_pred(A, Y, vals, K, t, tval),
                "chord": chord_pred(A, Y, t)[0]}
    sel_all = select12(Aidx, Ca - Ca.mean(0), 0.0, 90.0, GRID_AUTO)
    nest = {c: [] for c in ("auto8", "lookup", "chord")}; non = {c: [] for c in nest}
    for i in range(1, len(Av) - 1):
        k = np.array([j for j in range(len(Av)) if j != i]); A, Y, vals = Aidx[k], Ca[k], Avals[k]
        sel = select12(A, Y - Y.mean(0), 0.0, 90.0, GRID_AUTO)
        for store, s in ((nest, sel), (non, sel_all)):
            for c, p in charts(A, Y, vals, Aidx[i], Avals[i], s).items():
                store[c].append(int(np.argmin(((Ca - p) ** 2).sum(1)) == i))
    return dict(design=name, nested={c: float(np.mean(x)) for c, x in nest.items()}, nonnested={c: float(np.mean(x)) for c, x in non.items()},
                exact=d["exact"], n_anchor=len(Av))


def i08_task(args):
    sd, = args
    anc = anchors_half(sd); C = t1_C([10 + a for a in anc]); A = np.array(anc, float); Ca = C[anc]
    def var(Ax, Yx, t, sel):
        m0 = Yx.mean(0); S = sel[1]; K = knots(0.0, 90.0, S); out = {}; nK = len(K)
        for ch, P0 in (("auto8", list(sel[2])), ("f10", [10.0, 5.0, 10.0 / 3, 2.5, 2.0])):
            W = fit(Ax, Yx - m0, K, P0); b = basis([float(t)], K, P0)[0]
            def zero(drop):
                bb = b.copy()
                for T in drop:
                    j = P0.index(T); bb[nK + 2 * j: nK + 2 * j + 2] = 0
                return m0 + bb @ W
            def refit(drop):
                P = [T for T in P0 if T not in drop]; return m0 + predict(t, K, P, fit(Ax, Yx - m0, K, P))[0]
            out[f"{ch}|full"] = m0 + b @ W
            groups = {f: tuple(T for T in P0 if family(T) == f) for f in FAMS}
            groups["dec"] = tuple(T for T in P0 if T <= 10.5); groups["all"] = tuple(P0)
            if ch == "auto8": groups["long"] = tuple(T for T in P0 if T > 10.5)
            for g, s in groups.items():
                out[f"{ch}|zero|{g}"] = zero(s); out[f"{ch}|refit|{g}"] = refit(s)
        return out
    sel_all = select12(A, Ca - Ca.mean(0), 0.0, 90.0, GRID_AUTO)
    nest, non = {}, {}
    for i in range(1, len(anc) - 1):
        k = np.array([j for j in range(len(anc)) if j != i]); Ax, Yx = A[k], Ca[k]
        sel = select12(Ax, Yx - Yx.mean(0), 0.0, 90.0, GRID_AUTO)
        for store, s in ((nest, sel), (non, sel_all)):
            for c, p in var(Ax, Yx, A[i], s).items():
                store.setdefault(c, []).append(int(np.argmin(((Ca - p) ** 2).sum(1)) == i))
    # outcomes for this seed, mapped to the same variant names
    rec = json.load(open(f"{TL}/pulled_fixmu/i08_L28.json"))["seeds"][str(sd)]
    names = {}
    for ch, P0 in (("auto8", rec["periods"]), ("f10", [10.0, 5.0, 10.0 / 3, 2.5, 2.0])):
        names[f"{ch}|full"] = f"{ch}|full"
        for f in FAMS:
            s = [T for T in P0 if family(T) == f]
            if len(s) == 1:
                for md in ("zero", "refit"): names[f"{ch}|{md}|{f}"] = f"{ch}|{md}|{s[0]:g}"
        for g in (["dec", "all", "long"] if ch == "auto8" else ["dec", "all"]):
            if g == "long" and not any(T > 10.5 for T in P0): continue
            for md in ("zero", "refit"): names[f"{ch}|{md}|{g}"] = f"{ch}|{md}|G:{g}"
    hits = {}
    for v, c in rec["cells"].items():
        for ours, theirs in names.items():
            if theirs in c["top"]:
                h = hits.setdefault(ours, [0, 0]); h[0] += sum(int(x == int(v)) for x in c["top"][theirs]); h[1] += len(c["top"][theirs])
    return dict(seed=sd, nested={c: float(np.mean(x)) for c, x in nest.items()}, nonnested={c: float(np.mean(x)) for c, x in non.items()},
                hits=hits, sel_all=[sel_all[1], sel_all[2]], saved_sel=[rec["S"], rec["periods"]])


def fit_cyc_fixed(v, Ya, N, s1p, s2S, s2p, ww):
    v = np.asarray(v, float)
    Wc = cfit(v, Ya, N, None, s1p); Wh = cfit(v, Ya, N, s2S, s2p); Ww = cfit(v, Ya, N, None, ww)
    o = np.argsort(v); vs, Ys = v[o], Ya[o]
    sp = CubicSpline(np.concatenate([vs, [vs[0] + N]]), np.concatenate([Ys, Ys[:1]]), bc_type="periodic")
    def chord(h):
        pos = (vs - vs[0]) % N; x = (float(h) - vs[0]) % N; j = np.searchsorted(pos, x); lo = (j - 1) % len(vs); hi = j % len(vs)
        a, b = pos[lo], (pos[hi] if hi != 0 else N); t = (x - a) / (b - a); return (1 - t) * Ys[lo] + t * Ys[hi]
    return {"chord": chord, "spline": lambda h: sp(h if h > vs[0] else h + N), "cyc8": lambda h: (fourier([h], s1p) @ Wc)[0],
            "chats": lambda h: (cbasis([h], N, s2S, s2p) @ Wh)[0], "cwrong": lambda h: (fourier([h], ww) @ Ww)[0]}


def months_task(args):
    L, key = args
    z = np.load(f"{TL}/i09/pulled/nat_months.npz"); X = z[f"L{L}"].astype(np.float64); y = z["y"]; ok = z["pred"] == y
    A = json.loads(key.split("|")[1]); N = 12
    mu, U, Ya = s06_basis_and_Y(X, y, ok, A); v = np.array(A, float)
    f_all, s1a, s2a = fit_cyc_charts(v, Ya, N)
    nest, non = {}, {}
    for i in range(len(A)):
        k = np.array([j for j in range(len(A)) if j != i]); vr, Yr = v[k], Ya[k]
        f, s1, s2 = fit_cyc_charts(vr, Yr, N)
        g = fit_cyc_fixed(vr, Yr, N, s1a[2], s2a[1], s2a[2], wrong_periods(N, len(s1a[2])))
        if s2a[1] is not None and len(np.arange(0, N, s2a[1])) > len(vr): g.pop("chats")   # fixed S no longer fittable
        for store, fs in ((nest, f), (non, g)):
            for c, fn in fs.items():
                store.setdefault(c, []).append(int(np.argmin(((Ya - fn(v[i])) ** 2).sum(1)) == i))
    return dict(L=L, key=key, nested={c: float(np.mean(x)) for c, x in nest.items()}, nonnested={c: float(np.mean(x)) for c, x in non.items()})


if __name__ == "__main__":
    d20 = json.load(open(f"{TL}/t2/pulled/i20.json"))["designs"]
    keysC = []
    for L in (28, 20):
        dj = json.load(open(f"{TL}/pulled_t1c/out8b/months_L{L}.json")); keysC += [(L, k) for k in dj["sel"]]
    with Pool(12) as pool:
        rB20 = pool.map_async(i20_task, list(d20)); rB08 = pool.map_async(i08_task, [(s,) for s in range(5, 10)])
        rC = pool.map_async(months_task, keysC)
        out_B = dict(i20=rB20.get(), i08=rB08.get()); json.dump(out_B, open(os.path.join(HERE, "out_B.json"), "w"), indent=0)
        print("done B", flush=True)
        resC = rC.get()
    # months outcomes per (L, anchor set): rows -> exact per mode; weights = number of evaluated targets per set
    outC = {}
    for L in (28, 20):
        dj = json.load(open(f"{TL}/pulled_t1c/out8b/months_L{L}.json"))
        ex = {}
        for r in dj["rows"]:
            e = ex.setdefault(r["mode"], [0, 0]); e[0] += int(r["top"] == r["h"]); e[1] += 1
        outC[L] = dict(exact={m: e[0] / e[1] for m, e in ex.items()}, sets=[r for r in resC if r["L"] == L], cells=dj["cells"])
    json.dump(outC, open(os.path.join(HERE, "out_C.json"), "w"), indent=0)
    print("done C", flush=True)
