# I09 local side: label-free discovery (persistent-cohomology circular coordinates), label-free charts, steering plan, readout.
# Pre-registration: (internal notes, not included) section I09.
# python i09_analyze.py plan    -> pulled/plan.npz (+ pulled/meta.pkl), prints Step-1 discovery
# python i09_analyze.py readout -> prints all Step-2 tables (needs pulled/steer_out.npz)
import sys, os, pickle, random
import numpy as np
from ripser import ripser
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__)); PUL = os.path.join(HERE, "pulled")
LAYERS = [28, 20]
COORD = os.environ.get("I09_COORD", "tda")  # tda = registered H1; pca2 = amendment A2 (atan2(PC1, PC0))
SUF = "" if COORD == "tda" else "_" + COORD
if COORD != "tda": LAYERS = [28]
NCLS = {"wd_en": 7, "months": 12}
VALS = list(range(10, 101))


# ------------------------------------------------------------------ discovery
def pca(X, k):
    mu = X.mean(0); Xc = X - mu
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    return mu, Vt[:k], Xc @ Vt[:k].T


def circ_coords(Y, p=47, perc=0.5):
    """de Silva-Morozov-Vejdemo-Johansson circular coordinate from the most persistent H1 class of the Rips filtration of Y."""
    res = ripser(Y, maxdim=1, coeff=p, do_cocycles=True)
    dgm = res["dgms"][1]; cocs = res["cocycles"][1]
    if len(dgm) == 0: return None
    pers = dgm[:, 1] - dgm[:, 0]; o = np.argsort(-pers); i = o[0]
    ratio = float(pers[o[0]] / pers[o[1]]) if len(o) > 1 else float("inf")
    b, d = dgm[i]; r = b + perc * (d - b)
    D = res["dperm2all"]; n = len(Y)
    A = np.triu(D < r, 1); I, J = np.where(A)
    coc = cocs[i]; val = coc[:, 2].astype(int).copy(); val[val > (p - 1) / 2] -= p
    z = {}
    for a, c, v in zip(coc[:, 0].astype(int), coc[:, 1].astype(int), val):
        if a < c: z[(a, c)] = z.get((a, c), 0) + v
        else: z[(c, a)] = z.get((c, a), 0) - v
    zv = np.array([z.get((a, c), 0) for a, c in zip(I, J)], float)
    m = len(I)
    d0 = coo_matrix((np.r_[-np.ones(m), np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[I, J])), shape=(m, n)).tocsr()
    f = lsqr(d0, zv, atol=1e-10, btol=1e-10, iter_lim=20000)[0]
    th = np.mod(2 * np.pi * f, 2 * np.pi)
    ncomp, lab = connected_components(coo_matrix((np.ones(m), (I, J)), shape=(n, n)), directed=False)
    if ncomp > 1:  # points outside the main component take the coordinate of their nearest main-component point
        main = np.argmax(np.bincount(lab)); mi = np.where(lab == main)[0]
        for k in np.where(lab != main)[0]: th[k] = th[mi[np.argmin(D[k, mi])]]
    return dict(theta=th, birth=float(b), death=float(d), ratio=ratio, ncomp=int(ncomp), pers=float(pers[i]))


def R_align(th, phi):
    return float(max(abs(np.mean(np.exp(1j * (th - phi)))), abs(np.mean(np.exp(1j * (th + phi))))))


def fisher_lee(a, b):
    n = len(a); num = 0.0; s1 = 0.0; s2 = 0.0
    sa = np.sin(a[:, None] - a[None]); sb = np.sin(b[:, None] - b[None])
    iu = np.triu_indices(n, 1)
    return float((sa[iu] * sb[iu]).sum() / np.sqrt((sa[iu] ** 2).sum() * (sb[iu] ** 2).sum()))


def hats(v, K):
    cols = []
    for j in range(len(K)):
        c = np.zeros_like(v, dtype=float)
        if j > 0:
            m = (v >= K[j - 1]) & (v <= K[j]); c[m] = (v[m] - K[j - 1]) / (K[j] - K[j - 1])
        if j < len(K) - 1:
            m = (v >= K[j]) & (v <= K[j + 1]); c[m] = np.maximum(c[m], (K[j + 1] - v[m]) / (K[j + 1] - K[j]))
        if j == 0: c[v < K[0]] = 1
        if j == len(K) - 1: c[v > K[-1]] = 1
        cols.append(c[:, None])
    return np.concatenate(cols, 1)


def qknots(s, n=10):
    return np.unique(np.quantile(s, np.linspace(0, 1, n)))


def discover_ages(X):
    mu, V, P16 = pca(X, 16); s = P16[:, 0].copy()
    K = qknots(s); B = hats(s, K); W = np.linalg.lstsq(B, P16, rcond=None)[0]; R = P16 - B @ W
    _, _, Y = pca(R, 8)
    cc = circ_coords(Y)
    return s, K, cc


def circmean(t):
    return float(np.mod(np.angle(np.mean(np.exp(1j * np.asarray(t)))), 2 * np.pi))


def cdist(a, b):
    d = np.abs(np.mod(a - b, 2 * np.pi)); return np.minimum(d, 2 * np.pi - d)


# ------------------------------------------------------------------ charts
def fb(th, J):
    cols = [np.ones_like(th)]
    for j in range(1, J + 1): cols += [np.cos(j * th), np.sin(j * th)]
    return np.stack(cols, 1)


def ridge_cv(B, Y):
    G = B.T @ B; lam = 1e-6 * np.trace(G) / G.shape[0]
    Mi = np.linalg.solve(G + lam * np.eye(G.shape[0]), B.T); W = Mi @ Y
    H = B @ Mi; e = (Y - H @ Y) / np.clip(1 - np.diag(H), 1e-9, None)[:, None]
    return W, float((e ** 2).sum())


def fit_cyc(th, Y):
    best = None
    for J in range(1, 5):
        W, cv = ridge_cv(fb(th, J), Y)
        if best is None or cv < best[2]: best = (J, W, cv)
    J, W, _ = best
    return dict(J=J, f=lambda t, J=J, W=W: fb(np.atleast_1d(np.asarray(t, float)), J) @ W)


def ab(s, th, K, J):
    B = hats(s, K)
    if J > 0: B = np.concatenate([B, fb(th, J)[:, 1:]], 1)
    return B


def fit_age(s, th, K, Y, Js=range(0, 6)):
    best = None
    for J in Js:
        W, cv = ridge_cv(ab(s, th, K, J), Y)
        if best is None or cv < best[2]: best = (J, W, cv)
    J, W, _ = best
    return dict(J=J, f=lambda ss, tt, J=J, W=W: ab(np.atleast_1d(np.asarray(ss, float)), np.atleast_1d(np.asarray(tt, float)), K, J) @ W)


def knn_map(th_nat, out_nat, k=7):
    def M(t):
        res = []
        for x in np.atleast_1d(t):
            nn = np.argsort(cdist(th_nat, x))[:k]; v, c = np.unique(out_nat[nn], return_counts=True); res.append(int(v[np.argmax(c)]))
        return np.array(res)
    return M


def dihedral(perm):
    N = len(perm)
    for sh in range(N):
        if all(perm[k] == (k + sh) % N for k in range(N)) or all(perm[k] == (sh - k) % N for k in range(N)): return True
    return False


def arc_shuffle(th, N, seed):
    rng = np.random.default_rng(100 + seed)
    while True:
        perm = rng.permutation(N)
        if not dihedral(perm): break
    k = np.floor(th / (2 * np.pi / N)).astype(int) % N
    return np.mod(2 * np.pi * perm[k] / N + (th - 2 * np.pi * k / N), 2 * np.pi), perm


def rand_basis(d, seed=0):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, 64))); return Q.T


def anchors_for(sd):
    r_ = random.Random(sd); i_ = list(range(1, 90)); r_.shuffle(i_); return sorted([0, 90] + i_[:44])


# ------------------------------------------------------------------ plan
class Plan:
    def __init__(s): s.rows = []; s.bases = {}; s.nb = 0

    def basis(s, U, mu):
        b = s.nb; s.bases[b] = (U.astype(np.float16), mu.astype(np.float32)); s.nb += 1; return b

    def add(s, task, L, b, bases, Z, key):
        for bi in bases: s.rows.append((task, L, b, int(bi), np.asarray(Z, np.float32), key))

    def save(s, fn):
        d = dict(task=np.array([r[0] for r in s.rows]), layer=np.array([r[1] for r in s.rows]), basis=np.array([r[2] for r in s.rows]),
                 base=np.array([r[3] for r in s.rows]), Z=np.stack([r[4] for r in s.rows]).astype(np.float32))
        for b, (U, mu) in s.bases.items(): d[f"U_{b}"] = U; d[f"mu_{b}"] = mu
        np.savez(fn, **d)
        return [(r[0], r[1], r[3], r[5]) for r in s.rows]


def bases_for(pred, target, keep_idx, n=16):
    pool = list(np.random.default_rng(0).choice(keep_idx, size=min(20, len(keep_idx)), replace=False))
    return [b for b in pool if pred[b] != target][:n]


def build():
    pl = Plan(); disc = {}
    for task in (("wd_en", "months", "ages") if COORD == "tda" else ("wd_en", "months")):
        D = np.load(os.path.join(PUL, f"nat_{task}.npz")); y = D["y"]; pred = D["pred"]
        for L in LAYERS:
            X = D[f"L{L}"].astype(np.float64); n = len(X); idx_all = np.arange(n)
            mu64, U64, Y64 = pca(X, 64); Ur = rand_basis(X.shape[1])
            bB = pl.basis(U64, mu64); bR = pl.basis(Ur, mu64)
            if task != "ages":
                N = NCLS[task]; phi = 2 * np.pi * y / N
                sens = {}
                for k in (4, 8, 16):
                    _, _, Yk = pca(X, k)
                    cc = circ_coords(Yk) if COORD == "tda" else dict(theta=np.mod(np.arctan2(Yk[:, 1], Yk[:, 0]), 2 * np.pi), ratio=0.0, ncomp=0)
                    sens[k] = (R_align(cc["theta"], phi), cc["ratio"], cc)
                cc = sens[8][2]; th = cc["theta"]
                disc[(task, L)] = dict(R=sens[8][0], ratio=cc["ratio"], FL=abs(fisher_lee(th, phi)), R4=sens[4][0], R16=sens[16][0],
                                       ncomp=cc["ncomp"], theta=th)
                print(f"D {task} L{L}: R {sens[8][0]:.3f} |FL| {disc[(task, L)]['FL']:.3f} bar ratio {cc['ratio']:.2f} ncomp {cc['ncomp']}"
                      f" | R(k=4) {sens[4][0]:.3f} R(k=16) {sens[16][0]:.3f}", flush=True)
                # ---- T1 in-sample
                grid = 2 * np.pi * (np.arange(4 * N) + 0.5) / (4 * N)
                outs = sorted(set(pred.tolist()))
                nodes = np.array([circmean(th[pred == o]) for o in outs])
                conds = {"blind": th}
                conds["pshuf"] = np.random.default_rng(7).permutation(th)
                for sd in range(3): conds[f"ashuf{sd}"] = arc_shuffle(th, N, sd)[0]
                for cn, tc in conds.items():
                    ch = fit_cyc(tc, Y64); M = knn_map(tc, pred)
                    nd = nodes if cn == "blind" else np.array([circmean(tc[pred == o]) for o in outs])
                    for j, t in enumerate(grid):
                        tgt = int(M(t)[0]); bs = bases_for(pred, tgt, idx_all)
                        pl.add(task, L, bB, bs, ch["f"](t)[0], ("T1", cn, "grid", j, tgt))
                        if cn == "blind": pl.add(task, L, bR, bs, ch["f"](t)[0], ("T1", "rand", "grid", j, tgt))
                    for j, (o, t) in enumerate(zip(outs, nd)):
                        bs = bases_for(pred, o, idx_all)
                        pl.add(task, L, bB, bs, ch["f"](t)[0], ("T1", cn, "node", j, int(o)))
                        if cn == "blind":
                            pl.add(task, L, bR, bs, ch["f"](t)[0], ("T1", "rand", "node", j, int(o)))
                            pl.add(task, L, bB, bs, Y64[pred == o].mean(0), ("T1", "cent", "node", j, int(o)))
                    if cn == "blind": disc[(task, L)]["J"] = ch["J"]
                # supervised reference: Fourier chart in the true label, label class at grid points
                chs = fit_cyc(phi, Y64)
                for j, t in enumerate(grid):
                    tgt = int(np.round(t * N / (2 * np.pi) - 0.0)) % N
                    tgt = int(np.floor(t * N / (2 * np.pi) + 0.5)) % N
                    bs = bases_for(pred, tgt, idx_all); pl.add(task, L, bB, bs, chs["f"](t)[0], ("T1", "sup", "grid", j, tgt))
                # ---- T2 held out (output-defined, label-free)
                for o in outs:
                    keep = np.where(pred != o)[0]
                    if (pred == o).sum() < 3: continue
                    Xk = X[keep]; muK, UK, YK = pca(Xk, 64); _, _, Y8 = pca(Xk, 8)
                    tk = circ_coords(Y8)["theta"] if COORD == "tda" else np.mod(np.arctan2(Y8[:, 1], Y8[:, 0]), 2 * np.pi)
                    srt = np.sort(tk); gaps = np.diff(np.r_[srt, srt[0] + 2 * np.pi]); g = int(np.argmax(gaps))
                    a0 = srt[g]; gap = gaps[g]
                    ch = fit_cyc(tk, YK); bK = pl.basis(UK, muK)
                    bs = bases_for(pred, o, keep)
                    for f in (.1, .3, .5, .7, .9):
                        pl.add(task, L, bK, bs, ch["f"](a0 + f * gap)[0], ("T2", "blind", f"f{f}", int(o), int(o)))
                    pl.add(task, L, bR, bs, ch["f"](a0 + .5 * gap)[0] + 0 * muK[:64], ("T2", "rand", "f0.5", int(o), int(o)))
                    # neighbours: majority output of the 7 kept prompts nearest each gap edge
                    Mk = knn_map(tk, pred[keep]); gL = int(Mk(a0)[0]); gR = int(Mk(a0 + gap)[0])
                    pl.add(task, L, bK, bs, (YK[pred[keep] == gL].mean(0) + YK[pred[keep] == gR].mean(0)) / 2, ("T2", "chord", "f0.5", int(o), int(o)))
                    pl.add(task, L, bK, bs, (X[pred == o].mean(0) - muK) @ UK.T, ("T2", "cent", "c", int(o), int(o)))
                    disc.setdefault(("T2", task, L), {})[int(o)] = dict(R_keep=R_align(tk, phi[keep]), gap=float(gap), gL=gL, gR=gR, J=ch["J"])
            else:
                s, K, cc = discover_ages(X); th = cc["theta"]
                phi = 2 * np.pi * (y % 10) / 10; rho = abs(spearmanr(s, y)[0])
                _, _, Y8 = pca(X, 8); cu = circ_coords(Y8)
                disc[(task, L)] = dict(R=R_align(th, phi), rho=rho, ratio=cc["ratio"], R_unf=R_align(cu["theta"], phi), ratio_unf=cu["ratio"],
                                       FL=abs(fisher_lee(th[:400], phi[:400])), theta=th, s=s)
                print(f"D ages L{L}: |Spearman(s, answer)| {rho:.3f}  R(theta, units) {disc[(task, L)]['R']:.3f} bar ratio {cc['ratio']:.2f}"
                      f" ncomp {cc['ncomp']} | unfactored R {disc[(task, L)]['R_unf']:.3f} ratio {cu['ratio']:.2f}", flush=True)
                # s in PCA-64 coords is PC1 of PCA-16 = PC1 of PCA-64 (same centred SVD) -> use Y64[:,0] for s
                s64 = Y64[:, 0]; K64 = qknots(s64)
                ch = fit_age(s64, th, K64, Y64); disc[(task, L)]["J"] = ch["J"]
                outs = sorted(set(pred.tolist()))
                for j, o in enumerate(outs):
                    m = pred == o
                    if m.sum() < 2: continue
                    bs = bases_for(pred, o, idx_all)
                    z = ch["f"](s64[m].mean(), circmean(th[m]))[0]
                    pl.add(task, L, bB, bs, z, ("T1", "blind", "node", j, int(o)))
                    pl.add(task, L, bR, bs, z, ("T1", "rand", "node", j, int(o)))
                    pl.add(task, L, bB, bs, Y64[m].mean(0), ("T1", "cent", "node", j, int(o)))
                for sd in (5, 6):
                    anc = anchors_for(sd); av = [VALS[i] for i in anc]
                    keep = np.where(np.isin(pred, av))[0]; Xk = X[keep]; pk = pred[keep]
                    muK, UK, YK = pca(Xk, 64); sK, KK, ccK = discover_ages(Xk); tK = ccK["theta"]
                    sK = YK[:, 0]; KK = qknots(sK)
                    chB = fit_age(sK, tK, KK, YK); chL = fit_age(sK, tK, KK, YK, Js=[0])
                    bK = pl.basis(UK, muK)
                    disc.setdefault(("T2", "ages", L), {})[sd] = dict(R_keep=R_align(tK, 2 * np.pi * (y[keep] % 10) / 10),
                                                                     rho_keep=abs(spearmanr(sK, y[keep])[0]), J=chB["J"])
                    tg = [VALS[aa + 1] for aa, bb in zip(anc, anc[1:]) if bb - aa == 2]
                    for v in tg:
                        mL = pk == v - 1; mR = pk == v + 1
                        if mL.sum() == 0 or mR.sum() == 0 or (pred == v).sum() == 0: continue
                        ss = (sK[mL].mean() + sK[mR].mean()) / 2
                        tt = float(np.mod(np.angle(np.exp(1j * circmean(tK[mL])) + np.exp(1j * circmean(tK[mR]))), 2 * np.pi))
                        bs = bases_for(pred, v, keep)
                        zb = chB["f"](ss, tt)[0]
                        pl.add(task, L, bK, bs, zb, ("T2", "blind", sd, v, v))
                        pl.add(task, L, bK, bs, chL["f"](ss, tt)[0], ("T2", "line", sd, v, v))
                        pl.add(task, L, bK, bs, (YK[mL].mean(0) + YK[mR].mean(0)) / 2, ("T2", "chord", sd, v, v))
                        pl.add(task, L, bR, bs, zb, ("T2", "rand", sd, v, v))
                        pl.add(task, L, bK, bs, (X[pred == v].mean(0) - muK) @ UK.T, ("T2", "cent", sd, v, v))
    meta = pl.save(os.path.join(PUL, f"plan{SUF}.npz"))
    for k in list(disc):
        if isinstance(disc[k], dict): disc[k] = {a: b for a, b in disc[k].items()}
    pickle.dump(dict(meta=meta, disc=disc), open(os.path.join(PUL, f"meta{SUF}.pkl"), "wb"))
    print("plan rows", len(meta), "bases", pl.nb, flush=True)


# ------------------------------------------------------------------ readout
def boot(H, n=2000, seed=0):
    """H: list of 1-D arrays (one per cell). Mean over cells of the cell mean; CI resampling cells then bases."""
    rng = np.random.default_rng(seed); m = float(np.mean([h.mean() for h in H])); bs = []
    for _ in range(n):
        ci = rng.integers(0, len(H), len(H)); bs.append(np.mean([H[c][rng.integers(0, len(H[c]), len(H[c]))].mean() for c in ci]))
    return m, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def bootdiff(Ha, Hb, n=2000, seed=0):
    rng = np.random.default_rng(seed); m = float(np.mean([a.mean() - b.mean() for a, b in zip(Ha, Hb)])); bs = []
    for _ in range(n):
        ci = rng.integers(0, len(Ha), len(Ha)); acc = []
        for c in ci:
            k = rng.integers(0, len(Ha[c]), len(Ha[c])); acc.append(Ha[c][k].mean() - Hb[c][k].mean())
        bs.append(np.mean(acc))
    return m, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def readout():
    M = pickle.load(open(os.path.join(PUL, f"meta{SUF}.pkl"), "rb")); meta = M["meta"]; disc = M["disc"]
    top = np.load(os.path.join(PUL, f"steer_out{SUF}.npz"))["top"]
    cells = {}
    for (task, L, base, key), t in zip(meta, top):
        hit = int(t == key[4])
        cells.setdefault((task, L, key[0], key[1], key[2]), {}).setdefault(key[3], []).append(hit)
    def H(task, L, T, c, w):
        d = cells.get((task, L, T, c, w), {}); return [np.array(d[k]) for k in sorted(d, key=str)]
    fmt = lambda r: f"{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]"
    for L in LAYERS:
        print(f"\n===== L{L}")
        for task in ("wd_en", "months"):
            dd = disc[(task, L)]
            print(f"{task}: discovery R {dd['R']:.3f} |FL| {dd['FL']:.3f} ratio {dd['ratio']:.2f} J {dd.get('J')}")
            for w in ("grid", "node"):
                for c in ("blind", "rand", "pshuf", "ashuf0", "ashuf1", "ashuf2", "sup", "cent"):
                    h = H(task, L, "T1", c, w)
                    if h: print(f"  T1 {w:4s} {c:7s} agreement {fmt(boot(h))}  (cells {len(h)})")
                hb = H(task, L, "T1", "blind", w)
                for c in ("rand", "pshuf", "ashuf0", "ashuf1", "ashuf2"):
                    hc = H(task, L, "T1", c, w)
                    if hc and len(hc) == len(hb): print(f"  T1 {w:4s} blind - {c:7s} {fmt(bootdiff(hb, hc))}")
                # pooled ashuf
                ha = [np.concatenate([a, b, c]) for a, b, c in zip(H(task, L, "T1", "ashuf0", w), H(task, L, "T1", "ashuf1", w), H(task, L, "T1", "ashuf2", w))]
                hb3 = [np.concatenate([b, b, b]) for b in hb]
                if ha: print(f"  T1 {w:4s} blind - ashuf(pooled 3 seeds) {fmt(bootdiff(hb3, ha))}")
            t2 = disc.get(("T2", task, L), {})
            print(f"  T2 refits: R_keep median {np.median([v['R_keep'] for v in t2.values()]):.3f} (min {min(v['R_keep'] for v in t2.values()):.3f})")
            for c, w in (("blind", "f0.5"), ("chord", "f0.5"), ("rand", "f0.5"), ("cent", "c")):
                h = H(task, L, "T2", c, w); print(f"  T2 {c:6s} exact {fmt(boot(h))} (cells {len(h)})")
            fs = [H(task, L, "T2", "blind", f"f{f}") for f in (.1, .3, .5, .7, .9)]
            ever = [np.max(np.stack([fs[i][c] for i in range(5)]), 0) for c in range(len(fs[0]))]
            print(f"  T2 blind hit-ever over 5-point sweep {fmt(boot(ever))}; per point " + " ".join(f"{np.mean([x.mean() for x in f_]):.3f}" for f_ in fs))
            hb, hc = H(task, L, "T2", "blind", "f0.5"), H(task, L, "T2", "chord", "f0.5")
            print(f"  T2 blind - chord {fmt(bootdiff(hb, hc))}")
        if ("ages", L) not in disc: continue
        dd = disc[("ages", L)]
        print(f"ages: |Spearman| {dd['rho']:.3f} R(units) {dd['R']:.3f} ratio {dd['ratio']:.2f} unfactored R {dd['R_unf']:.3f} J {dd.get('J')}")
        for c in ("blind", "rand", "cent"):
            h = H("ages", L, "T1", c, "node"); print(f"  T1 node {c:6s} exact {fmt(boot(h))} (cells {len(h)})")
        hb = H("ages", L, "T1", "blind", "node"); print(f"  T1 blind - rand {fmt(bootdiff(hb, H('ages', L, 'T1', 'rand', 'node')))}")
        t2 = disc.get(("T2", "ages", L), {})
        for sd, v in t2.items(): print(f"  T2 refit s{sd}: R_keep {v['R_keep']:.3f} rho_keep {v['rho_keep']:.3f} J {v['J']}")
        for c in ("blind", "line", "chord", "rand", "cent"):
            h = [x for sd in (5, 6) for x in H("ages", L, "T2", c, sd)]
            print(f"  T2 {c:6s} exact {fmt(boot(h))} (cells {len(h)})")
        hb = [x for sd in (5, 6) for x in H("ages", L, "T2", "blind", sd)]
        for c in ("chord", "line"):
            hc = [x for sd in (5, 6) for x in H("ages", L, "T2", c, sd)]; print(f"  T2 blind - {c} {fmt(bootdiff(hb, hc))}")
        # snap diagnostics for ages T2
    snap = {}
    for (task, L, base, key), t in zip(meta, top):
        if task == "ages" and key[0] == "T2": snap.setdefault((L, key[1]), []).append(int(t in (key[4] - 1, key[4] + 1)))
    print("\nages T2 snap (output = v-1 or v+1): " + "; ".join(f"L{L} {c} {np.mean(v):.3f}" for (L, c), v in sorted(snap.items())))


if __name__ == "__main__":
    if sys.argv[1] == "plan": build()
    elif sys.argv[1] == "readout": readout()
