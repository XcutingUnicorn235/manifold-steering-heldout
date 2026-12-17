# Row 3a (isometry / EBC as predictors). Usage: CAUSALAB_DIR=<causalab clone> python fix1211_r18_extra.py <r18 run outputs dir>
# Every number in the r18 results comes from this script. Charts are rebuilt locally with the SAME patch code that ran on the pods
# (afit chain compiled from replicate_ms/*_patch.py) and the pods' saved period selections; the rebuild is checked against the
# pipeline's saved path points (pair_grid_points).
import sys, os, json, random, glob, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r18_lib import *
from causalab.methods.spline.belief_fit import _load_spline_checkpoint
from scipy.signal import lombscargle, find_peaks

HERE = os.path.dirname(os.path.abspath(__file__)); PATCHES = os.path.join(os.path.dirname(HERE), "causalab_patches")
PM = os.path.join(HERE, "_pm_chain.py")
src = open(os.path.join(CL, "causalab/analyses/path_steering/path_mode.py"), encoding="utf8").read()
for f in ["polyline", "loo", "kfit", "afit"] + [f"afit{k}" for k in range(2, 11)]:
    src += "\n" + open(os.path.join(PATCHES, f"{f}_patch.py"), encoding="utf8").read()
open(PM, "w", encoding="utf8").write(src)
spec = importlib.util.spec_from_file_location("pmchain", PM); pm = importlib.util.module_from_spec(spec)
sys.modules["pmchain"] = pm; spec.loader.exec_module(pm)

ROOT = sys.argv[1]
SUB = "path_steering/pca_k64/L28_last_token/spline_s0.0/result/paths"
VG = torch.arange(1000, 10001, dtype=torch.float64) / 100.0     # value grid 10.00 .. 100.00
RIGHT, WRONG = ["auto8", "cent"], ["spline", "chord", "wrong8", "nodec", "gp"]
DENSE = ["spline", "chord", "auto8", "wrong8", "nodec", "gp", "cent", "lookup"]
LOPO = ["auto8", "d10", "d5", "d3", "d25", "d2", "dall"]
POD = {"llama": "a", "olmo": "b"}


def anchors(sd):
    r = random.Random(sd); i = list(range(1, 90)); r.shuffle(i); return sorted([0, 90] + i[:44])


def centroids(sub):
    F = load_file(f"{sub}/features/training_features.safetensors")["features"].double()
    td = json.load(open(f"{sub}/train_dataset.json"))
    lab = torch.tensor([int(e["input"]["result"]) - 10 for e in td])[:F.shape[0]]
    C = torch.stack([F[lab == c].mean(0) for c in range(91)]); return C


def arclen_D(curve, idx):
    cum = torch.cat([torch.zeros(1, dtype=torch.float64), (curve[1:] - curve[:-1]).norm(dim=1).cumsum(0)])
    s = cum[idx].numpy(); return np.abs(s[:, None] - s[None])


def iso(DX, DY):
    a, b = np.triu_indices(DX.shape[0], 1); return float(np.corrcoef(DX[a, b], DY[a, b])[0, 1])


def pw_linear(vals, pts, vg):   # piecewise-linear curve through pts at values vals, evaluated on vg
    return torch.stack([torch.from_numpy(np.interp(vg.numpy(), vals, pts[:, d].numpy())) for d in range(pts.shape[1])], 1)


def sel(pod, run, tag, key):
    f = f"{pod}/sel12_{run}_{tag}_0.json" if key == "auto" else f"{pod}/sel18_{run}_{tag}_{key}.json"
    if key == "auto" and not os.path.exists(f):
        f = f"{pod}/sel18_{run}_{tag}_auto.json"
    return json.load(open(f))


def charts(pod, run, tag, anc, C, am, pre):
    v = torch.tensor([10.0 + a for a in anc], dtype=torch.float64); Y = C[anc]
    K_ = lambda S: pm._knots11(10.0, 100.0, S)
    out, info = {}, {}
    cv, S, per, trail = sel(pod, run, tag, "auto"); K = K_(S); info["auto8"] = (S, per)
    W = pm._fit11(v, Y, K, per); out["auto8"] = pm._b11(VG, K, per) @ W; info["W_auto"] = (K, per, W)
    wp = pm._WRONG12[:max(len(per), 1)]; out["wrong8"] = pm._b11(VG, K, wp) @ pm._fit11(v, Y, K, wp)
    if tag != "full":
        cvn, Sn, pn, _ = sel(pod, run, tag, "nodec"); Kn = K_(Sn); info["nodec"] = (Sn, pn)
        out["nodec"] = pm._b11(VG, Kn, pn) @ pm._fit11(v, Y, Kn, pn)
        g = pm._gp18_fit(v, Y); info["gp"] = (g["ell"], g["lam"]); out["gp"] = pm._gp18_pred(g, VG)
        sp = refit(am, anc)
        out["chord"] = pw_linear(v.numpy(), Y, VG)
    else:
        sp = am
        out["fsmooth"] = pm._b11(VG, K_(10.0), []) @ pm._fit11(v, Y, K_(10.0), [])
        out["fauto"] = out.pop("auto8"); out.pop("wrong8")
    with torch.no_grad():
        dec = sp.decode(VG[:, None].to(am.control_points.dtype)).double() * (pre["std"].double() + 1e-6) + pre["mean"].double()
    out["fspline" if tag == "full" else "spline"] = dec
    out["cent"] = pw_linear(np.arange(10.0, 101.0), C, VG)
    return out, info


def dist_metrics(pdist, pairs, n_mid):
    """pdist (n_pairs, steps, prompts, 91). Returns per-(pair) arrays."""
    p = pdist.double(); other = (1 - p.sum(-1, keepdim=True)).clamp(min=0)
    a92 = torch.cat([p, other], -1).argmax(-1)            # (n, s, q)
    a91 = p.argmax(-1)
    ci = torch.tensor([a for a, b in pairs]); cj = torch.tensor([b for a, b in pairs]); mid = ci + 1
    S = p.shape[1]
    r = dict(
        legib=(a92[:, 1:S - 1] < 91).double().mean((1, 2)),
        end=(a92[:, -1] == cj[:, None]).double().mean(1),
        visit=(a92[:, 1:S - 1] == mid[:, None, None]).any(1).double().mean(1),
        exact=(a91[:, n_mid] == mid[:, None]).double().mean(1))
    q = p[:, n_mid] / p[:, n_mid].sum(-1, keepdim=True)
    ev = (q * torch.arange(10.0, 101.0, dtype=torch.float64)).sum(-1)
    r["evmae"] = (ev - (10.0 + mid)[:, None]).abs().mean(1)
    return r


def boot_ci(per_seed_vals, B=2000, rs=0):
    """per_seed_vals: list of 1-D arrays (one per seed). Two-stage bootstrap: seeds, then pairs within seed."""
    g = np.random.default_rng(rs); k = len(per_seed_vals); m = []
    for _ in range(B):
        ss = g.integers(0, k, k)
        m.append(np.concatenate([x[g.integers(0, len(x), len(x))] for x in (per_seed_vals[s] for s in ss)]).mean())
    return np.percentile(m, [2.5, 97.5])


def auroc(right, wrong, higher_better):
    s = 0.0
    for x in right:
        for y in wrong:
            s += 1.0 if (x > y) == higher_better and x != y else (0.5 if x == y else 0.0)
    return s / (len(right) * len(wrong))


cells = {}      # (model, seed) -> {chart: {metric: value}}
perpair = {}    # (model, chart, metric) -> list over seeds of per-pair arrays
extra = {}
print(f"r18 readout over {ROOT}")
for model in ["llama", "olmo"]:
    pod = f"{ROOT}/{POD[model]}"
    if not os.path.isdir(pod):
        print("missing", pod); continue
    bm = _load_spline_checkpoint(glob.glob(f"{pod}/o18_om/*/result/manifold_spline")[0])[0]
    WU = load_file(f"{pod}/wu_{model}.safetensors") if os.path.exists(f"{pod}/wu_{model}.safetensors") else None
    for sd in range(5):
        dD = f"{pod}/o18_D_L28_s{sd}"
        if not os.path.isdir(dD):
            print(f"[{model} s{sd}] missing"); continue
        tag = f"s{sd}"; run = f"r18_{model}_L28_{tag}"; anc = anchors(sd)
        C = centroids(f"{dD}/sub"); am, _, pre = _load_spline_checkpoint(f"{dD}/am/manifold_spline")
        crv, info = charts(pod, run, tag, anc, C, am, pre)
        bm_a = refit(bm, anc)
        DYa = belief_DY(bm_a); DYf = belief_DY(bm)[np.ix_(anc, anc)]
        idx = torch.tensor([a * 100 for a in anc])
        res = {}
        for ch in DENSE:
            f = f"{dD}/{SUB}/afit10_{ch}_{tag}/pair_distributions.safetensors"
            T = load_file(f); pd_ = T["pair_distributions"]; gp_ = T["pair_grid_points"].double()
            pairs = json.load(open(f.replace("pair_distributions.safetensors", "pairs.json")))["pairs"]
            assert all(a in anc and b in anc and b - a == 2 for a, b in pairs)
            r = dist_metrics(pd_, pairs, 8)
            r["ebc_a"] = ebc(pd_, bm_a).double(); r["ebc_f"] = ebc(pd_, bm).double()
            mid = [a + 1 for a, b in pairs]
            r["geo"] = torch.tensor([float((gp_[k, 8] - C[m]).norm() / (C[b] - C[a]).norm()) for k, ((a, b), m) in enumerate(zip(pairs, mid))])
            m = {k: float(x.mean()) for k, x in r.items()}; m["geo"] = float(r["geo"].median())
            if ch in crv:
                m["iso_a"] = iso(arclen_D(crv[ch], idx), DYa); m["iso_f"] = iso(arclen_D(crv[ch], idx), DYf)
                if ch not in ("chord", "cent", "spline"):   # rebuild check vs the pipeline's path points (interior steps)
                    vv = torch.tensor([10.0 + a + 2 * t for (a, b) in pairs for t in np.linspace(0, 1, 17)[1:-1]])
                    rb = crv[ch][((vv - 10) * 100).round().long()]
                    m["rebuild_err"] = float((rb - gp_[:, 1:-1].reshape(-1, gp_.shape[-1])).norm(dim=1).max() / gp_.norm(dim=-1).mean())
            res[ch] = m
            for k, x in r.items():
                perpair.setdefault((model, ch, k), {})[sd] = x.numpy()
        # leave-one-period-family-out (3 steps)
        for ch in LOPO:
            f = f"{pod}/o18_P_L28_{tag}/{SUB}/afit10_{ch}_{tag}/pair_distributions.safetensors"
            if not os.path.exists(f):
                continue
            pd_ = load_file(f)["pair_distributions"]; pairs = json.load(open(f.replace("pair_distributions.safetensors", "pairs.json")))["pairs"]
            res.setdefault("P_" + ch, {})["exact"] = float(dist_metrics(pd_, pairs, 1)["exact"].mean())
        # lemma: random-ripple chart (auto8's coefficients, periods replaced by random non-decimal periods)
        K, per, W = info["W_auto"]; g = np.random.default_rng(sd); isos = []
        for _ in range(20):
            rp = []
            while len(rp) < len(per):
                T = float(g.uniform(2.0, 30.0))
                if not pm._DECW14(T):
                    rp.append(T)
            isos.append(iso(arclen_D(pm._b11(VG, K, rp) @ W, idx), DYa))
        res["ripple"] = {"iso_a": float(np.mean(isos)), "iso_a_min": float(np.min(isos)), "iso_a_max": float(np.max(isos))}
        # variance shares of the decimal periodic part (auto8 fit, at the anchors)
        v = torch.tensor([10.0 + a for a in anc], dtype=torch.float64); B = pm._b11(v, K, per); nh = len(K)
        Yc = C[anc] - C[anc].mean(0)
        def share(cols, M=None):
            P = B[:, cols] @ W[cols]; P = P - P.mean(0)
            if M is not None:
                return float((P @ M.T).pow(2).sum() / (Yc @ M.T).pow(2).sum())
            return float(P.pow(2).sum() / Yc.pow(2).sum())
        dec_cols = [c for i, T in enumerate(per) if pm._DECW14(T) for c in (nh + 2 * i, nh + 2 * i + 1)]
        M = None
        if WU is not None:
            R = load_file(f"{dD}/sub/rotation.safetensors")["rotation_matrix"].double()
            M = (WU["wu"].double() * WU["gamma"].double()[None]) @ R; M = M - M.mean(0, keepdim=True)
        sh = {"eucl_dec": share(dec_cols), "read_dec": share(dec_cols, M) if M is not None else float("nan")}
        # post hoc (deviation note 15:1x): orthogonalised share and incremental R^2 of the decimal columns
        Bh = B[:, :nh]; Hh = Bh @ torch.linalg.pinv(Bh)
        Pd = B[:, dec_cols] @ W[dec_cols]; Po = Pd - Hh @ Pd; Po = Po - Po.mean(0)
        sh["eucl_dec_orth"] = float(Po.pow(2).sum() / Yc.pow(2).sum())
        if M is not None:
            sh["read_dec_orth"] = float((Po @ M.T).pow(2).sum() / (Yc @ M.T).pow(2).sum())
        nd = [T for T in per if not pm._DECW14(T)]
        def r2(pp):
            Bp = pm._b11(v, K, pp); Fp = Bp @ pm._fit11(v, C[anc], K, pp); return 1 - float((C[anc] - Fp).pow(2).sum() / Yc.pow(2).sum())
        sh["incR2_dec"] = r2(per) - r2(nd)
        if M is not None:
            def r2m(pp):
                Bp = pm._b11(v, K, pp); Fp = Bp @ pm._fit11(v, C[anc], K, pp)
                return 1 - float(((C[anc] - Fp) @ M.T).pow(2).sum() / (Yc @ M.T).pow(2).sum())
            sh["incR2_dec_read"] = r2m(per) - r2m(nd)
        for i, T in enumerate(per):
            sh[f"eucl_T{T}"] = share([nh + 2 * i, nh + 2 * i + 1])
            if M is not None:
                sh[f"read_T{T}"] = share([nh + 2 * i, nh + 2 * i + 1], M)
        # grid-free Lomb-Scargle on the residual of the hats-only fit (same S)
        Rr = (C[anc] - pm._b11(v, K, []) @ pm._fit11(v, C[anc], K, [])).numpy()
        fr = np.arange(1 / 90, 0.5, 0.0005); pw = sum(lombscargle(v.numpy(), Rr[:, d], 2 * np.pi * fr, precenter=True) for d in range(Rr.shape[1]))
        pk, _ = find_peaks(pw); top = pk[np.argsort(pw[pk])[::-1][:5]]
        extra[(model, sd)] = dict(info={k: info[k] for k in ("auto8", "nodec", "gp")}, share=sh, ls_top5=[round(float(1 / fr[i]), 2) for i in top])
        cells[(model, sd)] = res

# ---------------- print ----------------
MET = [("exact", "held-out exact", True), ("visit", "visit-interm.", True), ("legib", "legibility", True), ("end", "top-1@end", True),
       ("iso_a", "isometry (anc belief)", True), ("iso_f", "isometry (all belief)", True), ("ebc_a", "EBC (anc belief)", False),
       ("ebc_f", "EBC (all belief)", False), ("geo", "geo err (med)", False), ("evmae", "EV MAE", False)]
for model in ["llama", "olmo"]:
    sds = sorted(s for (m, s) in cells if m == model)
    if not sds:
        continue
    print(f"\n=== {model} L28, anchors-only PCA, seeds {sds}: mean over seeds (seeds 1-4 mean in brackets)")
    print(f"{'chart':8s} " + " ".join(f"{h[:13]:>14s}" for _, h, _ in MET))
    for ch in DENSE:
        row = []
        for k, _, _ in MET:
            xs = [cells[(model, s)][ch].get(k) for s in sds]
            if any(x is None for x in xs):
                row.append(f"{'-':>14s}"); continue
            x14 = [cells[(model, s)][ch][k] for s in sds if s > 0]
            row.append(f"{np.mean(xs):7.3f}[{np.mean(x14):.3f}]" if x14 else f"{np.mean(xs):14.3f}")
        print(f"{ch:8s} " + " ".join(row))
    print("ripple   isometry (anc belief) mean of 20 draws per seed: " + " ".join(f"s{s} {cells[(model, s)]['ripple']['iso_a']:.4f} [{cells[(model, s)]['ripple']['iso_a_min']:.4f},{cells[(model, s)]['ripple']['iso_a_max']:.4f}]" for s in sds))
    print("L1 per seed: |ripple - auto8| isometry (anc belief): " + " ".join(f"s{s} {abs(cells[(model, s)]['ripple']['iso_a'] - cells[(model, s)]['auto8']['iso_a']):.4f}" for s in sds)
          + " | spline - auto8: " + " ".join(f"{cells[(model, s)]['spline']['iso_a'] - cells[(model, s)]['auto8']['iso_a']:+.4f}" for s in sds))
    hit = lambda e: sum(any(abs(p - T) <= .05 * T for p in e["ls_top5"]) for T in (10.0, 5.0, 2.5, 2.0))
    print("L2 per seed: # of {10, 5, 2.5, 2} (+-5%) in Lomb-Scargle top 5: " + " ".join(f"s{s} {hit(extra[(model, s)])}" for s in sds))
    print("rebuild max rel err (local chart vs pipeline path points): " + " ".join(f"{ch} {max(cells[(model, s)][ch].get('rebuild_err', 0) for s in sds):.1e}" for ch in DENSE))
    # paired CIs
    for k, lab in [("ebc_a", "EBC anc"), ("ebc_f", "EBC all"), ("exact", "exact"), ("visit", "visit")]:
        d = [perpair[(model, "spline", k)][s] - perpair[(model, "auto8", k)][s] for s in sds]
        lo, hi = boot_ci(d); print(f"  spline - auto8 {lab}: {np.concatenate(d).mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    for ch in ["spline", "auto8", "cent"]:
        lo, hi = boot_ci([perpair[(model, ch, "exact")][s] for s in sds]); print(f"  exact {ch}: {np.concatenate([perpair[(model, ch, 'exact')][s] for s in sds]).mean():.3f} [{lo:.3f}, {hi:.3f}]")
    print("  leave-one-period-family-out, held-out exact (3 steps), per seed:")
    for ch in LOPO:
        xs = [cells[(model, s)].get("P_" + ch, {}).get("exact") for s in sds]
        print(f"    {ch:6s} " + " ".join("  -  " if x is None else f"{x:.3f}" for x in xs) + (f"   mean {np.mean([x for x in xs if x is not None]):.3f}" if any(x is not None for x in xs) else ""))
    for s in sds:
        e = extra[(model, s)]
        print(f"  s{s}: auto8 S,periods {e['info']['auto8']}; nodec {e['info']['nodec']}; gp ell,lam {e['info']['gp']}")
        print(f"       shares: " + " ".join(f"{k} {x:.4f}" for k, x in e["share"].items()))
        print(f"       Lomb-Scargle top-5 periods: {e['ls_top5']}")

print("\n=== AUROC right {auto8, cent} vs wrong {spline, chord, wrong8, nodec, gp}, pooled over all (model, seed) cells")
for k, h, hb in MET:
    R_ = [cells[c][ch][k] for c in cells for ch in RIGHT if k in cells[c][ch]]
    W_ = [cells[c][ch][k] for c in cells for ch in WRONG if k in cells[c][ch]]
    if R_ and W_:
        print(f"  {h:24s} AUROC {auroc(R_, W_, hb):.3f}   (n right {len(R_)}, n wrong {len(W_)}; right mean {np.mean(R_):.3f}, wrong mean {np.mean(W_):.3f})")
R_ = [cells[c][ch]["iso_a"] for c in cells for ch in ["auto8"]]; W_ = [cells[c][ch]["iso_a"] for c in cells for ch in ["spline", "chord", "wrong8", "nodec", "gp"]]
print(f"  isometry (anc), auto8 only vs wrong: AUROC {auroc(R_, W_, True):.3f}")

# ---------------- full-data arm ----------------
for model in ["llama", "olmo"]:
    pod = f"{ROOT}/{POD[model]}"; dF = f"{pod}/o18_full_L28"
    if not os.path.isdir(dF):
        continue
    bm = _load_spline_checkpoint(glob.glob(f"{pod}/o18_om/*/result/manifold_spline")[0])[0]
    C = centroids(f"{dF}/sub"); am, _, pre = _load_spline_checkpoint(f"{dF}/am/manifold_spline")
    anc = list(range(91)); crv, info = charts(pod, f"r18_{model}_L28_full", "full", anc, C, am, pre)
    DY = belief_DY(bm); idx = torch.tensor([a * 100 for a in anc])
    print(f"\n=== FULL-DATA arm {model} L28 (all-class PCA, all 91 fitted; pairs (a, a+2), a even; a+1 is fitted). fauto S,periods {info['auto8']}")
    for ch in ["fspline", "fsmooth", "fauto", "chord", "cent"]:
        f = f"{dF}/{SUB}/afit10_{ch}_full/pair_distributions.safetensors"
        if not os.path.exists(f):
            print("  missing", ch); continue
        T = load_file(f); pd_ = T["pair_distributions"]; pairs = json.load(open(f.replace("pair_distributions.safetensors", "pairs.json")))["pairs"]
        r = dist_metrics(pd_, pairs, 8); e = float(ebc(pd_, bm).mean())
        isoc = iso(arclen_D(crv[ch], idx), DY) if ch in crv else float("nan")
        print(f"  {ch:8s} node-exact {float(r['exact'].mean()):.3f}  visit {float(r['visit'].mean()):.3f}  legib {float(r['legib'].mean()):.3f}  "
              f"top1@end {float(r['end'].mean()):.3f}  EBC {e:.3f}  isometry {isoc:.4f}  EV MAE {float(r['evmae'].mean()):.3f}  (n pairs {len(pairs)})")


# ======================= 12-11 fix1211 additions (internal notes, not included) =======================
# (1) chart-family bootstrap of the R2 AUROCs (review C W3); (2) label-free leave-one-anchor-out (LOAO) diagnostic for every chart
# (review C "single additional result"; needs anchor centroids only, no base-10 knowledge); (3) the base-10 certificate of
# ideation_r2/causal_offline/geodec2.py recomputed here per (model, seed, chart) so it can enter the same bootstrap.
print("\n\n######## fix1211 additions")
LOAO_CH = ["auto8", "wrong8", "nodec", "gp", "spline", "chord"]
loao = {}   # (model, sd) -> chart -> dict(hit, rel)
cert = {}   # (model, sd) -> chart -> decoder-predicted reach rate at the held-out nominal step


def _ridge(X, y, lam):
    Xm = X.mean(0); ym = y.mean(0); Xc = X - Xm
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym)); return lambda Z: (Z - Xm) @ W + ym


for model in ["llama", "olmo"]:
    pod = f"{ROOT}/{POD[model]}"
    for sd in range(5):
        dD = f"{pod}/o18_D_L28_s{sd}"
        tag = f"s{sd}"; run = f"r18_{model}_L28_{tag}"; anc = anchors(sd)
        C = centroids(f"{dD}/sub"); am, _, pre = _load_spline_checkpoint(f"{dD}/am/manifold_spline")
        cvA, S, per, _ = sel(pod, run, tag, "auto"); K = pm._knots11(10.0, 100.0, S); wp = pm._WRONG12[:max(len(per), 1)]
        cvN, Sn, pn, _ = sel(pod, run, tag, "nodec"); Kn = pm._knots11(10.0, 100.0, Sn)
        res = {ch: dict(hit=[], rel=[]) for ch in LOAO_CH}
        for i in range(1, len(anc) - 1):
            a = anc[i]; rest = [b for b in anc if b != a]; v = torch.tensor([10.0 + b for b in rest], dtype=torch.float64); Y = C[rest]
            t = torch.tensor([10.0 + a], dtype=torch.float64)
            pred = {"auto8": pm._b11(t, K, per) @ pm._fit11(v, Y, K, per), "wrong8": pm._b11(t, K, wp) @ pm._fit11(v, Y, K, wp),
                    "nodec": pm._b11(t, Kn, pn) @ pm._fit11(v, Y, Kn, pn), "gp": pm._gp18_pred(pm._gp18_fit(v, Y), t),
                    "chord": pw_linear(v.numpy(), Y, t)}
            with torch.no_grad():
                sp = refit(am, rest)
                pred["spline"] = sp.decode(t[:, None].to(am.control_points.dtype)).double() * (pre["std"].double() + 1e-6) + pre["mean"].double()
            gap = 0.5 * float((C[a] - C[anc[i - 1]]).norm() + (C[anc[i + 1]] - C[a]).norm())
            for ch, p in pred.items():
                p = p.reshape(-1)
                d = (C[anc] - p[None]).norm(dim=1)
                res[ch]["hit"].append(float(anc[int(d.argmin())] == a)); res[ch]["rel"].append(float((p - C[a]).norm()) / gap)
        loao[(model, sd)] = {ch: dict(hit=np.mean(r["hit"]), rel=np.median(r["rel"])) for ch, r in res.items()}
        # base-10 certificate (geodec2.py logic) at the nominal middle step of each gap-2 pair
        F = load_file(f"{dD}/sub/features/training_features.safetensors")["features"].double().numpy()
        lab = np.array([int(e["input"]["result"]) - 10 for e in json.load(open(f"{dD}/sub/train_dataset.json"))])[:F.shape[0]]
        A = np.array(anc); isA = np.isin(lab, A)
        mag = _ridge(F[isA], lab[isA].astype(float), 1.0)
        U = np.zeros((len(F), 10)); U[np.arange(len(F)), (lab + 10) % 10] = 1; up = _ridge(F[isA], U[isA], 1.0)
        cert[(model, sd)] = {}
        for ch in RIGHT + WRONG:
            f = f"{dD}/{SUB}/afit10_{ch}_{tag}/pair_distributions.safetensors"
            P_ = load_file(f)["pair_grid_points"].double().numpy(); pairs = json.load(open(f.replace("pair_distributions.safetensors", "pairs.json")))["pairs"]
            pts = P_[:, P_.shape[1] // 2]; held = np.array([ci + 1 for ci, cj in pairs]); m_ = mag(pts); u_ = up(pts).argmax(1)
            dec = np.array([min([k for k in range(91) if (k + 10) % 10 == uu], key=lambda k: abs(k - mm)) for mm, uu in zip(m_, u_)])
            cert[(model, sd)][ch] = float((dec == held).mean())

print("\n=== (2) label-free leave-one-anchor-out (LOAO): refit each chart without one interior anchor, predict that anchor's centroid.")
print("    hit = the prediction's nearest anchor centroid is the left-out anchor; rel = median ||pred - true|| / mean neighbour gap.")
print("    (auto8/wrong8/nodec keep the periods selected on all anchors; the selection itself used LOO CV, so auto8 is slightly optimistic.)")
for model in ["llama", "olmo"]:
    print(f"  {model}: " + " | ".join(f"{ch} hit {np.mean([loao[(model, s)][ch]['hit'] for s in range(5)]):.3f} rel {np.mean([loao[(model, s)][ch]['rel'] for s in range(5)]):.2f}" for ch in LOAO_CH))
    print(f"  {model} held-out exact (same cells): " + " | ".join(f"{ch} {np.mean([cells[(model, s)][ch]['exact'] for s in range(5)]):.3f}" for ch in LOAO_CH))
for key, hb in (("hit", True), ("rel", False)):
    R_ = [loao[c]["auto8"][key] for c in loao]; W_ = [loao[c][ch][key] for c in loao for ch in ["spline", "chord", "wrong8", "nodec", "gp"]]
    print(f"  AUROC LOAO {key} (auto8 vs spline/chord/wrong8/nodec/gp; cells = model x seed): {auroc(R_, W_, hb):.3f}")
xs = [(loao[c][ch]["hit"], cells[c][ch]["exact"]) for c in loao for ch in LOAO_CH]
print(f"  Spearman(LOAO hit, held-out exact) over {len(xs)} chart cells: {__import__('scipy.stats', fromlist=['spearmanr']).spearmanr([x for x, y in xs], [y for x, y in xs])[0]:.3f}")

print("\n=== (1) chart-family bootstrap of AUROC (right {auto8, cent} vs wrong {spline, chord, wrong8, nodec, gp}); resample families")
print("    with replacement within each group and (model, seed) cells with replacement; 2000 draws; 95% percentile CI")
g = np.random.default_rng(1211); keys = list(cells)
MB = [("iso_a", "isometry (anchors ref.)", True), ("ebc_a", "EBC (anchors ref.)", False), ("legib", "legibility", True),
      ("end", "top-1@end", True), ("cert", "base-10 certificate", True)]
def getv(c, ch, k):
    return cert[c][ch] if k == "cert" else cells[c][ch].get(k)
for k, h, hb in MB:
    pt = auroc([getv(c, ch, k) for c in keys for ch in RIGHT], [getv(c, ch, k) for c in keys for ch in WRONG], hb); bs = []
    for _ in range(2000):
        cc = [keys[j] for j in g.integers(0, len(keys), len(keys))]; rr = [RIGHT[j] for j in g.integers(0, 2, 2)]; ww = [WRONG[j] for j in g.integers(0, 5, 5)]
        bs.append(auroc([getv(c, ch, k) for c in cc for ch in rr], [getv(c, ch, k) for c in cc for ch in ww], hb))
    print(f"  {h:26s} AUROC {pt:.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
# LOAO hit with the same family bootstrap (cent has no LOAO: it uses held-out centroids; right group = auto8 only)
pt = auroc([loao[c]["auto8"]["hit"] for c in keys], [loao[c][ch]["hit"] for c in keys for ch in WRONG], True); bs = []
for _ in range(2000):
    cc = [keys[j] for j in g.integers(0, len(keys), len(keys))]; ww = [WRONG[j] for j in g.integers(0, 5, 5)]
    bs.append(auroc([loao[c]["auto8"]["hit"] for c in cc], [loao[c][ch]["hit"] for c in cc for ch in ww], True))
print(f"  {'LOAO hit (auto8 only)':26s} AUROC {pt:.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
