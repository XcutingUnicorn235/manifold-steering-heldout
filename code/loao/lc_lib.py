# LOAO calibration library (review/loao_calib). numpy ports of the chart code that produced the held-out numbers:
#   causalab age runs (r17 / r18 / fx1 / fx3 / fx5): replicate_ms/afit4,6,9,10,11,12,13_patch.py  (coordinate v = idx + 10)
#   t1 harness (I08 / I20):                         review/today_line1/t1_run.py + t2/t2_run.py   (coordinate v = idx, fit on Y - mean)
#   s06 harness (months, cyclic):                   review/today_line1/s06_run.py
# Every port is checked against the saved selections / path points in check_*.py before use.
import math, json, random
import numpy as np

GRID12 = [round(2.0 + 0.05 * i, 2) for i in range(561)]
GRID_AUTO = GRID12 + [48.0, 60.0, 100.0]
WRONG12 = [7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0, 31.0]
DECW = lambda T: any(abs(T - c) <= 0.1 * c for c in (10.0, 5.0, 10.0 / 3, 2.5, 2.0))
GRID_NODEC = [T for T in GRID_AUTO if not DECW(T)]
FAM18 = {"d10": lambda T: abs(T - 10) <= 0.5, "d5": lambda T: abs(T - 5) <= 0.25, "d3": lambda T: abs(T - 10 / 3) <= 0.17,
         "d25": lambda T: abs(T - 2.5) <= 0.125, "d2": lambda T: abs(T - 2) <= 0.1, "dall": DECW}
SS = (5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 90.0)


def anchors_half(sd, n=91):
    r = random.Random(sd); i = list(range(1, n - 1)); r.shuffle(i); return sorted([0, n - 1] + i[:(n - 2) // 2])


# ------------------------------------------------------------------ linear charts (hats + periods), afit4 / compute_r10 form
def knots(vmin, vmax, S):
    k = [vmin + S * i for i in range(int((vmax - vmin) // S) + 1)]
    if vmax - k[-1] > 1e-9: k.append(vmax)
    return np.array(k, float)


def hats(v, K):
    v = np.asarray(v, float); cols = []
    for j in range(len(K)):
        c = np.zeros_like(v)
        if j > 0:
            m = (v >= K[j - 1]) & (v <= K[j]); c[m] = (v[m] - K[j - 1]) / (K[j] - K[j - 1])
        if j < len(K) - 1:
            m = (v >= K[j]) & (v <= K[j + 1]); c[m] = np.maximum(c[m], (K[j + 1] - v[m]) / (K[j + 1] - K[j]))
        cols.append(c[:, None])
    return np.concatenate(cols, 1)


def basis(v, K, periods):
    v = np.asarray(v, float)
    cols = [hats(v, K)] if K is not None else [np.ones((len(v), 1))]
    for T in periods: cols += [np.cos(2 * np.pi * v / T)[:, None], np.sin(2 * np.pi * v / T)[:, None]]
    return np.concatenate(cols, 1)


def penalty(G, nK):
    p = G.shape[-1]; lam = 1e-3 * np.trace(G, axis1=-2, axis2=-1) / p          # scalar or (b,)
    D = np.zeros((max(nK - 2, 0), p))
    for i in range(nK - 2): D[i, i], D[i, i + 1], D[i, i + 2] = 1, -2, 1
    base = 1e-6 * np.eye(p) + (D.T @ D if nK > 2 else 0.0)
    return np.multiply.outer(lam, base) if np.ndim(lam) else lam * base


def fit(v, Y, K, periods):
    B = basis(v, K, periods); G = B.T @ B; nK = len(K) if K is not None else 0
    return np.linalg.solve(G + penalty(G, nK), B.T @ Y)


def predict(t, K, periods, W):
    return basis(np.atleast_1d(np.asarray(t, float)), K, periods) @ W


def cv_batch(v, Y, K, chosen, cands, cyc=False):
    """closed-form LOO CV (afit6 _cvfast12) of hats(K) + chosen + [T] for every T in cands (array). Returns (len(cands),)."""
    B0 = basis(v, K, chosen); n = len(v); nK = len(K) if K is not None else 0
    T = np.asarray(cands, float)
    if len(T) == 0:
        B = B0[None]
    else:
        ang = 2 * np.pi * np.asarray(v, float)[None, :] / T[:, None]
        B = np.concatenate([np.broadcast_to(B0, (len(T),) + B0.shape), np.cos(ang)[..., None], np.sin(ang)[..., None]], 2)
    G = np.einsum('bnp,bnq->bpq', B, B)
    Mi = np.linalg.solve(G + penalty(G, nK), np.transpose(B, (0, 2, 1)))   # (b, p, n)
    H = B @ Mi
    R = Y[None] - H @ Y[None]
    e = R / np.clip(1 - np.einsum('bii->bi', H), 1e-9, None)[..., None]
    idx = slice(None) if cyc else slice(1, n - 1)
    return (e[:, idx] ** 2).sum((1, 2))


def cv_one(v, Y, K, periods, cyc=False):
    return float(cv_batch(v, Y, K, periods[:-1], periods[-1:], cyc)[0]) if periods else float(cv_batch(v, Y, K, [], [], cyc)[0])


def select12(v, Y, vmin, vmax, grid, cap=8, stop=0.98, Ss=SS, sfix=None):
    """afit6 _select12 (non-cyclic). Ties: python min over an ordered dict = first minimum = np.argmin."""
    grid = np.asarray(grid, float); best = None
    for S in ([sfix] if sfix is not None else Ss):
        K = knots(vmin, vmax, S)
        if len(K) > len(v) - 2: continue
        chosen = []; cur = cv_one(v, Y, K, []); trail = [f"S={S} none {cur:.1f}"]
        while len(chosen) < cap:
            ok = np.array([all(abs(T - c) > 0.01 for c in chosen) for T in grid])
            cand = grid[ok]; sc = cv_batch(v, Y, K, chosen, cand)
            j = int(np.argmin(sc))
            if sc[j] > stop * cur: break
            chosen.append(float(cand[j])); cur = float(sc[j]); trail.append(f"+{cand[j]} {cur:.1f}")
        if best is None or cur < best[0]: best = (cur, S, chosen, trail)
    return best


# lookup (afit9 _fit17_lookup / afit11 _fit19_lk): hats + one-hot units digit (+ periods), ridge lam*1e-3*I, no 2nd-diff penalty
def b_lk(v, K, periods=(), u=None):
    v = np.asarray(v, float); uu = (np.round(v).astype(int) % 10) if u is None else np.asarray(u)
    oh = np.zeros((len(v), 10)); oh[np.arange(len(v)), uu] = 1.0
    cols = [hats(v, K), oh]
    for T in periods: cols += [np.cos(2 * np.pi * v / T)[:, None], np.sin(2 * np.pi * v / T)[:, None]]
    return np.concatenate(cols, 1)


def fit_lk(v, Y, K, periods=()):
    B = b_lk(v, K, periods); G = B.T @ B; lam = 1e-3 * np.trace(G) / G.shape[0]
    return np.linalg.solve(G + lam * 1e-3 * np.eye(G.shape[0]), B.T @ Y)


# GP (afit10 _gp18_fit): constant mean, Gaussian kernel, ell / lam by closed-form LOO over interior anchors
def gp_fit(v, Y):
    v = np.asarray(v, float); ym = Y.mean(0, keepdims=True); Yc = Y - ym; best = None
    for ell in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0):
        Kx = np.exp(-0.5 * (v[:, None] - v[None]) ** 2 / ell ** 2)
        for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            H = Kx @ np.linalg.inv(Kx + lam * np.eye(len(v)))
            e = (Yc - H @ Yc) / np.clip(1 - np.diag(H), 1e-9, None)[:, None]
            cv = float((e[1:-1] ** 2).sum())
            if best is None or cv < best[0]: best = (cv, ell, lam)
    cv, ell, lam = best
    Kx = np.exp(-0.5 * (v[:, None] - v[None]) ** 2 / ell ** 2)
    alpha = np.linalg.solve(Kx + lam * np.eye(len(v)), Yc)
    return dict(v=v, ym=ym, alpha=alpha, ell=ell, lam=lam, cv=cv)


def gp_pred(g, t):
    t = np.atleast_1d(np.asarray(t, float))
    return np.exp(-0.5 * (t[:, None] - g["v"][None]) ** 2 / g["ell"] ** 2) @ g["alpha"] + g["ym"]


def chord_pred(v, Y, t):
    v = np.asarray(v, float); t = np.atleast_1d(np.asarray(t, float))
    return np.stack([np.interp(t, v, Y[:, d]) for d in range(Y.shape[1])], 1)


# ------------------------------------------------------------------ scoring
def auroc(pos, neg):
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    gt = (pos[:, None] > neg[None]).sum(); eq = (pos[:, None] == neg[None]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y)[0])
