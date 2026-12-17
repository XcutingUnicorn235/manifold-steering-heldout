# 2026-12-11 S16 (never_run_master row S16 = method_mining_12-07 §3 E; self_review_round3:68 "dismissed by reasoning").
# Question: do anchor fits / interpolations under the pulled-back output (Fisher / Hellinger) geometry reach held-out values where
# the Euclidean spline snaps? Predictions + criteria: (internal notes, not included) section S16 (written before outcome runs).
# Harness: ages = review/today_line1/t1_run.py (TPL, anchors_for, 10..100, all-sample centroids, anchors-only PCA-64, readout =
# argmax over number tokens 0..199, pool 32 rng0, first 16 with answer != v); months = review/today_line1/s06_run.py (fx4 anchors,
# correct-sample centroids, anchors-only PCA-64, restricted greedy decode over the 12 month strings, pool 20 rng0, first 16 != h).
# Both: Llama-3.1-8B bf16, L28, last prompt token, hook h' = h + U^T (z - U (h - mu)) (identical algebra in both harnesses).
# Methods at the held-out value h between gap-2 anchors a = h-1, b = h+1 (all anchors-only unless marked):
#   chord, spline (Euclidean interpolating spline), hats (CV knots only), auto8 (CV knots + CV periods), cent (gate; uses h's label)
#   pbgeo   : pullback toward the Fisher-Rao (Hellinger) geodesic midpoint of the two anchor output distributions (per base prompt)
#   pbspl   : pullback toward the belief-manifold point at h: spline through the anchors' sqrt-probabilities (output space), at h
#   pbpath  : discrete Fisher geodesic between the anchor centroids (min sum of squared Hellinger steps, endpoints fixed, 9 points,
#             init = Euclidean spline), point at the nominal coordinate of h (index 4)
#   fwhats / fwauto8 : anchor regression with the residual of each anchor weighted by its pulled-back Fisher metric J^T F J
#             (PCA coords, averaged over 16 fixed prompts, trace-normalised to 64, + 0.01 I), same knots / periods as hats / auto8
#   pboracle: CONTROL (uses h's label): pullback toward the output distribution at h's true centroid (is h reachable by the optimiser?)
# Output distribution for all Fisher / pullback objects = the class tokens (ages: number tokens 0..199; months: first token of each
# month string) + one "other" bucket. Pullback loss = mean over base prompts of KL(target || p(z)); Adam on all 64 PCA coords,
# init = Euclidean spline point at h, 80 steps, lr 0.03 * ||b - a||.
# Usage: python s16_run.py ages "5,6,7,8,9" OUT [maxcells]     python s16_run.py months "0,...,39" OUT [maxcells]
import sys, os, json, time, random
import numpy as np, torch
from scipy.interpolate import CubicSpline
sys.argv_saved = list(sys.argv); sys.argv = sys.argv[:1]
import s06_run as S
import t1_run as T1
sys.argv = sys.argv_saved

STEPS, LRF, NPATH, BETA = 80, 0.03, 9, 0.01
_FPREF = None


def rlogp(prompts, Z, cats, grad=False, bs=160):
    """restricted log-probs (B, len(cats)+1) at the next position, z written at the last prompt token of layer S.HOOK['L']"""
    outs = []
    for i in range(0, len(prompts), bs):
        seqs = prompts[i:i + bs]; L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), S.tok.pad_token_id); am = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs): ids[j, L - len(s):] = torch.tensor(s); am[j, L - len(s):] = 1
        if Z is not None: S.HOOK.update(on=True, pos=torch.full((len(seqs),), L - 1, device="cuda"), z=Z[i:i + bs])
        with torch.set_grad_enabled(grad):
            lg = S.model(input_ids=ids.cuda(), attention_mask=am.cuda(), logits_to_keep=1).logits[:, -1].float()
            lp = torch.log_softmax(lg, -1)
            lc = lp[:, cats]
            oth = torch.log(torch.clamp(1 - lc.exp().sum(-1), min=1e-12))
            outs.append(torch.cat([lc, oth[:, None]], 1))
        S.HOOK["on"] = False
    return torch.cat(outs)


class Pref:
    """KV-cache of prompts[:-1] (left-padded); each call runs only the last prompt token with z written at layer L (pos 0).
    Pure speed-up: identical computation to rlogp up to bf16 numerics (checked at start, printed)."""
    def __init__(self, prompts):
        Lp = max(len(s) - 1 for s in prompts); B = len(prompts)
        ids = torch.full((B, Lp), S.tok.pad_token_id); am = torch.zeros((B, Lp + 1), dtype=torch.long)
        for j, s in enumerate(prompts):
            ids[j, Lp - (len(s) - 1):] = torch.tensor(s[:-1]); am[j, Lp - (len(s) - 1):] = 1
        self.last = torch.tensor([[s[-1]] for s in prompts]).cuda(); self.am = am.cuda(); self.Lp = Lp; self.B = B
        S.HOOK["on"] = False
        with torch.no_grad():
            self.cache = S.model(input_ids=ids.cuda(), attention_mask=am[:, :Lp].cuda(), use_cache=True, logits_to_keep=1).past_key_values

    def logp(self, Z, cats, grad=False):
        S.HOOK.update(on=True, pos=torch.zeros(self.B, dtype=torch.long, device="cuda"), z=Z)
        try:
            with torch.set_grad_enabled(grad):
                lg = S.model(input_ids=self.last, attention_mask=self.am, past_key_values=self.cache, use_cache=True,
                             logits_to_keep=1).logits[:, -1].float()
                lp = torch.log_softmax(lg, -1); lc = lp[:, cats]
                oth = torch.log(torch.clamp(1 - lc.exp().sum(-1), min=1e-12))
                return torch.cat([lc, oth[:, None]], 1)
        finally:
            S.HOOK["on"] = False; self.cache.crop(self.Lp)
            for ly in self.cache.layers:  # drop autograd history left by the cropped (grad-carrying) entries
                ly.keys = ly.keys.detach(); ly.values = ly.values.detach()


def tz(x): return torch.tensor(np.asarray(x), dtype=torch.float32, device="cuda")


def pull(target_lp, Pb, cats, z0, gap):
    """minimise mean_j KL(q_j || p(z)_j) over a single z (64), init z0. target_lp: (16, C+1) log-probs."""
    z = torch.tensor(z0, dtype=torch.float32, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([z], lr=LRF * gap); q = target_lp.exp(); tr = []; pf = Pref(Pb)
    for it in range(STEPS):
        opt.zero_grad()
        lp = pf.logp(z[None].expand(len(Pb), -1), cats, grad=True)
        loss = (q * (target_lp - lp)).sum(-1).mean(); loss.backward(); opt.step(); tr.append(float(loss.detach()))
    return z.detach().cpu().numpy().astype(np.float64), tr


def geo_path(za, zb, init, Pb, cats, gap):
    """discrete Fisher geodesic: minimise sum_k mean_j H^2(p_k, p_k+1), endpoints fixed. init: (NPATH, 64)."""
    w = torch.tensor(init[1:-1], dtype=torch.float32, device="cuda", requires_grad=True)
    ea, eb = tz(za)[None], tz(zb)[None]; opt = torch.optim.Adam([w], lr=LRF * gap); tr = []; nb = len(Pb)
    pf = Pref([Pb[j] for _ in range(NPATH) for j in range(nb)])
    for it in range(STEPS):
        opt.zero_grad()
        Pz = torch.cat([ea, w, eb])  # (NPATH, 64)
        Z = Pz[:, None, :].expand(NPATH, nb, -1).reshape(-1, Pz.shape[1])
        lp = pf.logp(Z, cats, grad=True).reshape(NPATH, nb, -1)
        sq = (lp / 2).exp(); h2 = 1 - (sq[1:] * sq[:-1]).sum(-1)  # (NPATH-1, nb)
        loss = h2.mean(1).sum(); loss.backward(); opt.step(); tr.append(float(loss.detach()))
    return torch.cat([ea, w.detach(), eb]).cpu().numpy().astype(np.float64), tr


def fisher(Zs, Pf, cats, eps):
    """pulled-back Fisher metric (64x64) at each z in Zs, averaged over prompts Pf, by forward differences."""
    out = []; d = Zs.shape[1]; nb = len(Pf)
    global _FPREF
    if _FPREF is None: _FPREF = Pref([Pf[j] for _ in range(d + 1) for j in range(nb)])
    for z in Zs:
        Zp = np.concatenate([z[None], z[None] + eps * np.eye(d)])  # (d+1, d)
        Z = np.repeat(Zp, nb, 0)
        with torch.no_grad():
            lp = _FPREF.logp(tz(Z), cats).double().reshape(d + 1, nb, -1)
        J = (lp[1:] - lp[:1]) / eps  # (d, nb, C+1)
        p = lp[0].exp()  # (nb, C+1)
        G = torch.einsum("kjc,jc,ljc->kl", J, p, J) / nb
        m = torch.einsum("kjc,jc->kj", J, p)
        G = G - (m @ m.T) / nb
        out.append(G.cpu().numpy())
    return out


def wfit(B, Pen, Y, Gs):
    """minimise sum_i (y_i - W^T b_i)^T G_i (y_i - W^T b_i) + tr(W^T Pen W) (Pen: m x m, applied per output dim)."""
    n, m = B.shape; d = Y.shape[1]
    A = np.kron(Pen, np.eye(d)); rhs = np.zeros(m * d)
    for i in range(n):
        A += np.kron(np.outer(B[i], B[i]), Gs[i]); rhs += np.kron(B[i], Gs[i] @ Y[i])
    return np.linalg.solve(A, rhs).reshape(m, d)


def gnorm(G):
    G = 0.5 * (G + G.T); return G * (G.shape[0] / max(np.trace(G), 1e-12)) + BETA * np.eye(G.shape[0])


def months_pen(v, N, Sk, per):
    B = S.basis(v, N, Sk, per); G = B.T @ B; lam = 1e-3 * np.trace(G) / G.shape[0]; P = 1e-6 * lam * np.eye(G.shape[0])
    if Sk is not None:
        nk = len(np.arange(0, N, Sk)); D = np.zeros((nk, G.shape[0]))
        for i in range(nk): D[i, i], D[i, (i + 1) % nk], D[i, (i + 2) % nk] = 1, -2, 1
        P = P + lam * D.T @ D
    return B, P


def setup_ages():
    rows = [dict(r=e + n, text=T1.TPL.format(e=e, n=n)) for e in range(1, 100) for n in range(1, 11) if 10 <= e + n <= 100]
    P = [S.tok(r["text"]).input_ids for r in rows]; y = np.array([r["r"] for r in rows])
    cats = [S.tok.encode(str(n), add_special_tokens=False) for n in range(200)]
    assert all(len(c) == 1 for c in cats); cats = [c[0] for c in cats]
    return P, y, cats


def acts_at(P, L):
    H = []
    for i in range(0, len(P), 32):
        seqs = P[i:i + 32]; Lm = max(map(len, seqs))
        ids = torch.full((len(seqs), Lm), S.tok.pad_token_id); am = torch.zeros_like(ids)
        for j, s in enumerate(seqs): ids[j, Lm - len(s):] = torch.tensor(s); am[j, Lm - len(s):] = 1
        with torch.no_grad():
            hs = S.model(input_ids=ids.cuda(), attention_mask=am.cuda(), output_hidden_states=True).hidden_states
        H.append(hs[L + 1][:, -1].float().cpu())
    return torch.cat(H).numpy().astype(np.float64)


def main():
    concept, seeds, outdir = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
    maxcells = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
    L = 28; os.makedirs(outdir, exist_ok=True)
    S.load()
    for p_ in S.model.parameters(): p_.requires_grad_(False)
    for i, lay in enumerate(S.model.model.layers):
        lay.register_forward_hook(lambda m, a, o, i=i: S.hook_fn(m, a, o) if S.HOOK.get("L") == i else o)
    S.HOOK["L"] = L
    log = open(f"{outdir}/s16_{concept}_log.txt", "a")
    pr = lambda *a: (print(*a, flush=True), print(*a, file=log, flush=True))
    torch.manual_seed(0)
    if concept == "ages":
        P, y, cats = setup_ages()
        S.HOOK["on"] = False
        lp0 = rlogp(P, None, cats)
        pred = lp0[:, :200].argmax(1).cpu().numpy(); ok = pred == y
        pr(f"{time.strftime('%H:%M:%S', time.gmtime())} ages clean acc {ok.mean():.3f} ({len(P)} prompts)")
        X = acts_at(P, L)
        rng = np.random.default_rng(0); pool = [int(i) for i in rng.choice(np.where(ok)[0], 32, replace=False)]
        VALS = T1.VALS; N = None
        cells = []
        for sd in seeds:
            anc = T1.anchors_for(sd)
            for aa, bb in zip(anc, anc[1:]):
                if bb - aa == 2: cells.append((sd, aa + 1, anc))
        lab = lambda t: VALS[t]  # class label (number) of index t
    else:
        rows, cls, P, C, pred, y = S.clean("months"); ok = pred == y; N = len(cls)
        cats = [c[0] for c in C]; assert len(set(cats)) == N, "month first tokens not unique"
        pr(f"{time.strftime('%H:%M:%S', time.gmtime())} months clean acc {ok.mean():.3f}")
        X = acts_at(P, L)
        rng0 = np.random.default_rng(0); cor = np.where(ok)[0]
        pool = [int(i) for i in rng0.choice(cor, size=min(20, len(cor)), replace=False)]
        cells = []
        for sd in seeds:
            r = random.Random(sd); i_ = list(range(1, N - 1)); r.shuffle(i_); A = sorted([0, N - 1] + i_[:(N - 2) // 2])
            for h in range(1, N - 1):
                if h not in A and h - 1 in A and h + 1 in A: cells.append((sd, h, A))
        lab = lambda t: t
    cells = cells[:maxcells]; pr(f"  cells {len(cells)}")
    _chk = [P[b] for b in pool[:8]]; _z = torch.randn(8, 64, device="cuda") * 3
    _mu = X[np.isin(y, y[pool[:8]])].mean(0); _U = np.linalg.svd(X[:400] - X[:400].mean(0), full_matrices=False)[2][:64]
    S.HOOK.update(U=tz(_U), mu=tz(_mu))
    with torch.no_grad():
        _d = (rlogp(_chk, _z, cats).exp() - Pref(_chk).logp(_z, cats).exp()).abs().max()
    pr(f"  cache-vs-full check: max |dp| = {float(_d):.4f}")
    Pf = [P[b] for b in pool[:16]]  # fixed prompts for the Fisher metric at the anchors (label-free)
    fout = open(f"{outdir}/s16_{concept}_L{L}.jsonl", "a"); cache = {}
    for ci, (sd, t, A) in enumerate(cells):
        t0 = time.time(); key = (sd, tuple(A))
        if key not in cache:
            if concept == "ages":
                av = [VALS[i] for i in A]; m = np.isin(y, av); mu = X[m].mean(0)
                U = np.linalg.svd(X[m] - mu, full_matrices=False)[2][:64]
                Zall = (X - mu) @ U.T; Cn = np.stack([Zall[y == v].mean(0) for v in VALS])
                Av = np.array(A, float); Ca = Cn[A]; m0 = Ca.mean(0)
                sel = T1.select(Av, Ca - m0, 0.0, 90.0, T1.GRID); Sk = sel[1]; K = T1.knots(0.0, 90.0, Sk); per = list(sel[2])
                W8 = T1.fitW(Av, Ca - m0, K, per); Wh = T1.fitW(Av, Ca - m0, K, [])
                B8 = T1.basis(Av, K, per); P8 = T1.pen(B8, len(K))[1]; Bh = T1.basis(Av, K, []); Ph = T1.pen(Bh, len(K))[1]
                sp = CubicSpline(Av, Ca)
                f8 = lambda tt, W=W8: m0 + T1.basis(np.array([float(tt)]), K, per)[0] @ W
                fh = lambda tt, W=Wh: m0 + T1.basis(np.array([float(tt)]), K, [])[0] @ W
                Yfit = Ca - m0; cent = lambda tt: Cn[tt]
                spl = lambda tt: sp(float(tt))
                bspl = lambda tt, M: CubicSpline(Av, M)(float(tt))  # belief spline over anchor coordinate
                info = dict(S=Sk, periods=per)
            else:
                hc = lambda c: (X[(y == c) & ok].mean(0) if ((y == c) & ok).any() else X[y == c].mean(0))
                msk = np.isin(y, A) & ok; mu = X[msk].mean(0); U = np.linalg.svd(X[msk] - mu, full_matrices=False)[2][:64]
                Ya = np.stack([hc(a) for a in A]) - mu; Ya = Ya @ U.T; Av = np.array(A, float); Ca = Ya; m0 = np.zeros(Ya.shape[1])
                Ss = [s_ for s_ in (3, 4, 6, 8, 12) if N % s_ == 0 and N / s_ <= len(A) - 2] or [None]
                s2 = S.select(Av, Ya, N, Ss, S.GRID); Sk, per = s2[1], list(s2[2])
                W8 = S.cv_fit(Av, Ya, N, Sk, per, False); Wh = S.cv_fit(Av, Ya, N, Sk, [], False)
                B8, P8 = months_pen(Av, N, Sk, per); Bh, Ph = months_pen(Av, N, Sk, [])
                xs = np.concatenate([Av, [Av[0] + N]]); sp = CubicSpline(xs, np.concatenate([Ya, Ya[:1]]), bc_type="periodic")
                f8 = lambda tt, W=W8: (S.basis(np.array([float(tt)]), N, Sk, per) @ W)[0]
                fh = lambda tt, W=Wh: (S.basis(np.array([float(tt)]), N, Sk, []) @ W)[0]
                Yfit = Ya; cent = lambda tt: (hc(tt) - mu) @ U.T
                spl = lambda tt: sp(float(tt))
                bspl = lambda tt, M: CubicSpline(xs, np.concatenate([M, M[:1]]), bc_type="periodic")(float(tt))
                info = dict(S=Sk, periods=per)
            S.HOOK.update(U=tz(U), mu=tz(mu))
            gaps = np.linalg.norm(np.diff(Ca, axis=0), axis=1); eps = 0.05 * float(np.median(gaps))
            tf = time.time(); Gs = [gnorm(G) for G in fisher(Ca, Pf, cats, eps)]
            Yc = Yfit
            Wf8 = wfit(B8, P8, Yc, Gs); Wfh = wfit(Bh, Ph, Yc, Gs)
            if concept == "ages":
                ff8 = lambda tt, W=Wf8: m0 + T1.basis(np.array([float(tt)]), K, per)[0] @ W
                ffh = lambda tt, W=Wfh: m0 + T1.basis(np.array([float(tt)]), K, [])[0] @ W
            else:
                ff8 = lambda tt, W=Wf8: (S.basis(np.array([float(tt)]), N, Sk, per) @ W)[0]
                ffh = lambda tt, W=Wfh: (S.basis(np.array([float(tt)]), N, Sk, []) @ W)[0]
            # Euclidean vs Fisher fit difference on the anchors themselves (sanity: the weighted fit changes something)
            cache = {key: dict(mu=mu, U=U, Ca=Ca, Av=Av, f8=f8, fh=fh, ff8=ff8, ffh=ffh, spl=spl, bspl=bspl, cent=cent, info=info,
                               gap_med=float(np.median(gaps)), tfish=time.time() - tf)}
            pr(f"  seed {sd} S={info['S']} periods {info['periods']} fisher {time.time() - tf:.0f}s eps {eps:.3f}")
        c = cache[key]; S.HOOK.update(U=tz(c["U"]), mu=tz(c["mu"]))
        ia, ib = list(A).index(t - 1), list(A).index(t + 1); za, zb = c["Ca"][ia], c["Ca"][ib]; gap = float(np.linalg.norm(zb - za))
        v = lab(t); va, vb = lab(t - 1), lab(t + 1)
        if concept == "ages":
            base = [b for b in pool if y[b] != v][:16]; hcat = v; acat, bcat = va, vb
        else:
            base = [b for b in pool if y[b] != t][:16]; hcat = t; acat, bcat = t - 1, t + 1
        Pb = [P[b] for b in base]; nb = len(Pb)
        with torch.no_grad():
            la = rlogp(Pb, tz(np.repeat(za[None], nb, 0)), cats); lb = rlogp(Pb, tz(np.repeat(zb[None], nb, 0)), cats)
            zc = c["cent"](t); lc = rlogp(Pb, tz(np.repeat(zc[None], nb, 0)), cats)
            # belief manifold through all anchors (per base prompt), sqrt-probabilities
            nA = len(c["Ca"]); ZA = np.repeat(c["Ca"], nb, 0)
            lA = rlogp([Pb[j] for _ in range(nA) for j in range(nb)], tz(ZA), cats).reshape(nA, nb, -1)
        sqA = (lA / 2).exp().double().cpu().numpy()  # (nA, nb, C+1)
        qs = np.clip(c["bspl"](t, sqA.reshape(nA, -1)).reshape(nb, -1), 0, None) ** 2; qs = qs / qs.sum(1, keepdims=True)
        lq_spl = torch.log(torch.clamp(torch.tensor(qs, device="cuda", dtype=torch.float32), min=1e-12))
        qg = (((la / 2).exp() + (lb / 2).exp()) / 2) ** 2; qg = qg / qg.sum(1, keepdim=True); lq_geo = torch.log(qg.clamp(min=1e-12))
        z_spl = c["spl"](t)
        z_geo, tr_geo = pull(lq_geo, Pb, cats, z_spl, gap)
        z_bsp, tr_bsp = pull(lq_spl, Pb, cats, z_spl, gap)
        z_orc, tr_orc = pull(lc, Pb, cats, z_spl, gap)
        init = np.stack([c["spl"](t - 1 + 2 * k / (NPATH - 1)) for k in range(NPATH)]); init[0], init[-1] = za, zb
        path, tr_path = geo_path(za, zb, init, Pb, cats, gap)
        tgt = {"chord": (za + zb) / 2, "spline": z_spl, "hats": c["fh"](t), "auto8": c["f8"](t), "cent": zc,
               "pbgeo": z_geo, "pbspl": z_bsp, "pbpath": path[(NPATH - 1) // 2], "fwhats": c["ffh"](t), "fwauto8": c["ff8"](t),
               "pboracle": z_orc}
        names = list(tgt)
        Zs = np.stack([tgt[k] for k in names for _ in range(nb)]); Ps = [Pb[j] for _ in names for j in range(nb)]
        with torch.no_grad():
            lpe = rlogp(Ps, tz(Zs), cats).reshape(len(names), nb, -1).cpu().numpy()
        if concept == "ages":
            top = lpe[:, :, :200].argmax(-1)
        else:
            top = np.array(S.decode(Ps, C, tz(Zs), L)).reshape(len(names), nb)
        # path diagnostics: held-out probability along the Fisher geodesic path
        with torch.no_grad():
            lpp = rlogp([Pb[j] for _ in range(NPATH) for j in range(nb)], tz(np.repeat(path, nb, 0)), cats).reshape(NPATH, nb, -1)
        php = lpp[:, :, hcat].exp().mean(1).cpu().numpy()
        rec = dict(concept=concept, layer=L, seed=sd, t=t, v=int(v), va=int(va), vb=int(vb), base=base, gap=gap,
                   info=c["info"], top={k: top[i].tolist() for i, k in enumerate(names)},
                   ph={k: float(np.exp(lpe[i, :, hcat]).mean()) for i, k in enumerate(names)},
                   pa={k: float(np.exp(lpe[i, :, acat]).mean()) for i, k in enumerate(names)},
                   pb={k: float(np.exp(lpe[i, :, bcat]).mean()) for i, k in enumerate(names)},
                   dist_cent={k: float(np.linalg.norm(tgt[k] - zc) / gap) for k in names},
                   dist_spline={k: float(np.linalg.norm(tgt[k] - z_spl) / gap) for k in names},
                   q_h={"pbgeo": float(qg[:, hcat].mean()), "pbspl": float(qs[:, hcat].mean()), "pboracle": float(lc[:, hcat].exp().mean())},
                   loss={"pbgeo": [tr_geo[0], tr_geo[-1]], "pbspl": [tr_bsp[0], tr_bsp[-1]], "pboracle": [tr_orc[0], tr_orc[-1]],
                         "pbpath": [tr_path[0], tr_path[-1]]}, path_ph=php.tolist())
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        ex = {k: float(np.mean(top[i] == hcat)) for i, k in enumerate(names)}
        pr(f"cell {ci} s{sd} v{v} {time.time() - t0:.0f}s | " + " ".join(f"{k} {e:.2f}" for k, e in ex.items()) +
           f" | q_h geo {rec['q_h']['pbgeo']:.3f} spl {rec['q_h']['pbspl']:.3f} | maxp(h) path {php.max():.3f}")
    pr(f"{time.strftime('%H:%M:%S', time.gmtime())} done")


if __name__ == "__main__":
    main()
