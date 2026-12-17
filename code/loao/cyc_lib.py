# numpy port of review/today_line1/s06_run.py cyclic charts (months, N = 12), batched CV for the greedy period search.
import numpy as np
from scipy.interpolate import CubicSpline

GRID_C = [round(2.0 + 0.05 * i, 2) for i in range(561)] + [40.0, 48.0, 60.0]
WRONG_C = [7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0, 31.0, 37.0, 41.0]


def fourier(v, per):
    v = np.asarray(v, float); cols = [np.ones_like(v)]
    for T in per: cols += [np.cos(2 * np.pi * v / T), np.sin(2 * np.pi * v / T)]
    return np.stack(cols, 1)


def chats(v, N, S):
    v = np.asarray(v, float); K = np.arange(0, N, S)
    d = (v[:, None] - K[None]) % N; d = np.minimum(d, N - d)
    return np.clip(1 - d / S, 0, None)


def cbasis(v, N, S, per):
    B = fourier(v, per)
    return B if S is None else np.concatenate([chats(v, N, S), B[:, 1:]], 1)


def _pen(G, N, S):
    p = G.shape[-1]; lam = 1e-3 * np.trace(G, axis1=-2, axis2=-1) / p
    base = 1e-6 * np.eye(p)
    if S is not None:
        nk = len(np.arange(0, N, S)); D = np.zeros((nk, p))
        for i in range(nk): D[i, i], D[i, (i + 1) % nk], D[i, (i + 2) % nk] = 1, -2, 1
        base = base + D.T @ D
    return np.multiply.outer(lam, base) if np.ndim(lam) else lam * base


def cfit(v, Y, N, S, per):
    B = cbasis(v, N, S, per); G = B.T @ B
    return np.linalg.solve(G + _pen(G, N, S), B.T @ Y)


def ccv_batch(v, Y, N, S, chosen, cands):
    B0 = cbasis(v, N, S, chosen); T = np.asarray(cands, float)
    if len(T) == 0:
        B = B0[None]
    else:
        ang = 2 * np.pi * np.asarray(v, float)[None, :] / T[:, None]
        B = np.concatenate([np.broadcast_to(B0, (len(T),) + B0.shape), np.cos(ang)[..., None], np.sin(ang)[..., None]], 2)
    G = np.einsum('bnp,bnq->bpq', B, B)
    Mi = np.linalg.solve(G + _pen(G, N, S), np.transpose(B, (0, 2, 1)))
    H = B @ Mi; R = Y[None] - H @ Y[None]
    e = R / np.clip(1 - np.einsum('bii->bi', H), 1e-9, None)[..., None]
    return (e ** 2).sum((1, 2))


def select_cyc(v, Y, N, Ss, grid=GRID_C, cap=8):
    grid = np.asarray(grid, float); best = None
    for S in Ss:
        chosen = []; cur = float(ccv_batch(v, Y, N, S, [], [])[0]); trail = [f"S={S} none {cur:.2f}"]
        while len(chosen) < cap:
            ok = np.array([all(abs(T - c) > 0.01 for c in chosen) for T in grid]); cand = grid[ok]
            sc = ccv_batch(v, Y, N, S, chosen, cand); j = int(np.argmin(sc))
            if sc[j] > 0.98 * cur: break
            chosen.append(float(cand[j])); cur = float(sc[j]); trail.append(f"+{cand[j]} {cur:.2f}")
        if best is None or cur < best[0]: best = (cur, S, chosen, trail)
    return best


def wrong_periods(N, k):
    div = [N / j for j in range(1, 7)]
    ok = [T for T in WRONG_C if all(abs(T - d) > 0.1 * d for d in div)]
    return ok[:max(k, 1)]


def chats_Ss(N, nA):
    return [S for S in (3, 4, 6, 8, 12) if N % S == 0 and N / S <= nA - 2] or [None]


def s06_basis_and_Y(X, y, ok, A):
    msk = np.isin(y, A) & ok; mu = X[msk].mean(0); U = np.linalg.svd(X[msk] - mu, full_matrices=False)[2][:64]
    cen = lambda c: X[(y == c) & ok].mean(0) if ((y == c) & ok).any() else X[y == c].mean(0)
    Ya = (np.stack([cen(a) for a in A]) - mu) @ U.T
    return mu, U, Ya


def fit_cyc_charts(v, Ya, N):
    """the five s06 charts fitted on anchors (v, Ya); returns dict of predict-functions and the selections."""
    v = np.asarray(v, float)
    s1 = select_cyc(v, Ya, N, [None]); s2 = select_cyc(v, Ya, N, chats_Ss(N, len(v)))
    Wc = cfit(v, Ya, N, None, s1[2]); Wh = cfit(v, Ya, N, s2[1], s2[2]); ww = wrong_periods(N, len(s1[2]))
    Ww = cfit(v, Ya, N, None, ww)
    o = np.argsort(v); vs, Ys = v[o], Ya[o]
    sp = CubicSpline(np.concatenate([vs, [vs[0] + N]]), np.concatenate([Ys, Ys[:1]]), bc_type="periodic")

    def chord(h):
        h = float(h); pos = (vs - vs[0]) % N; x = (h - vs[0]) % N
        j = np.searchsorted(pos, x)
        lo = (j - 1) % len(vs); hi = j % len(vs)
        a, b = pos[lo], pos[hi] if hi != 0 else N
        t = (x - a) / (b - a); return (1 - t) * Ys[lo] + t * Ys[hi]
    f = {"chord": chord,
         "spline": lambda h: sp(h if h > vs[0] else h + N),
         "cyc8": lambda h: (fourier([h], s1[2]) @ Wc)[0],
         "chats": lambda h: (cbasis([h], N, s2[1], s2[2]) @ Wh)[0],
         "cwrong": lambda h: (fourier([h], ww) @ Ww)[0]}
    return f, s1, s2


def s06_charts(X, y, ok, A, N):
    mu, U, Ya = s06_basis_and_Y(X, y, ok, A)
    f, s1, s2 = fit_cyc_charts(A, Ya, N)
    return dict(mu=mu, U=U, Ya=Ya, f=f, s1=s1, s2=s2)
