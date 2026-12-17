"""R3 controls (internal notes, not included), written 21:02:49 UTC 2026-12-11 before any run).
Control A: capacity-matched lookups (lkS5, lkcs, lkS5p, lkcv) vs lklong / auto8; autoS5.
Control B: anchor-set variance: R3 seeds 5-9 + fresh seeds 100-129 (+ I20 rand46 s1-s3 on Llama), all non-anchor targets.
Own harness = review/today_line1/t1_run_fixmu.py (corrected F1 hook) with chart code verbatim from compute_r10 / causalab afit patches.

python r3c_run.py --model unsloth/Meta-Llama-3.1-8B --seeds 5,6,7,8,9,100,...,129 --i20 1 --out DIR
"""
import argparse, json, os, time, random
import numpy as np, torch
from scipy.interpolate import BSpline
from transformers import AutoModelForCausalLM, AutoTokenizer

GRID = [round(2.0 + 0.05 * i, 2) for i in range(561)] + [48.0, 60.0, 100.0]
VALS = list(range(10, 101))
TPL = "Alice is {e} years old. Bob is {n} years older than Alice. Q: How old is Bob?\nA: Bob is "
SS = (5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 90.0)
V0, V1 = 10.0, 100.0


# ------------------------------------------------------------------ chart code (verbatim logic of compute_r10 / afit4,6,9,11)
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


def per_cols(v, periods):
    v = np.asarray(v, float); cols = []
    for T in periods: cols += [np.cos(2 * np.pi * v / T)[:, None], np.sin(2 * np.pi * v / T)[:, None]]
    return cols


def onehot(v):
    v = np.asarray(v, float); oh = np.zeros((len(v), 10)); oh[np.arange(len(v)), np.round(v).astype(int) % 10] = 1; return oh


def bspl(v, df):
    """cubic B-spline basis, df functions, uniform interior knots on [V0, V1] (partition of unity -> spans constants)."""
    v = np.asarray(v, float); n_int = df - 4; inner = list(np.linspace(V0, V1, n_int + 2)[1:-1]) if n_int > 0 else []
    t = np.array([V0] * 4 + inner + [V1] * 4); vv = np.clip(v, V0, V1 - 1e-9)
    return np.stack([BSpline(t, np.eye(df)[j], 3, extrapolate=False)(vv) for j in range(df)], 1)


def pen(B, nK):  # second-difference penalty on the first nK (hat) columns + tiny ridge (= afit4 _fit11 / compute_r10 pen)
    G = B.T @ B; lam = 1e-3 * np.trace(G) / G.shape[0]; P_ = 1e-6 * lam * np.eye(G.shape[0])
    if nK > 2:
        D = np.zeros((nK - 2, B.shape[1]))
        for i in range(nK - 2): D[i, i], D[i, i + 1], D[i, i + 2] = 1, -2, 1
        P_ = P_ + lam * D.T @ D
    return G, P_


def ridge(B):  # afit9 _fit17_lookup / afit11 _fit19_lk: ridge only, lam * 1e-3
    G = B.T @ B; lam = 1e-3 * np.trace(G) / G.shape[0]; return G, lam * 1e-3 * np.eye(G.shape[0])


def cv_from(B, G, P_, Kg):
    H = B @ np.linalg.solve(G + P_, B.T); I_H = np.eye(B.shape[0]) - H; r2 = np.einsum('ij,jk,ik->i', I_H, Kg, I_H)
    e = r2 / np.clip(1 - np.diag(H), 1e-9, None) ** 2
    return float(e[1:-1].sum())


def cvp(v, Kg, K, periods):
    B = np.concatenate([hats(v, K)] + per_cols(v, periods), 1); G, P_ = pen(B, len(K)); return cv_from(B, G, P_, Kg)


def select(v, Y, Ss=SS, cap=8):
    Kg = Y @ Y.T; best = None
    for S in Ss:
        K = knots(V0, V1, S)
        if len(K) > len(v) - 2: continue
        chosen = []; cur = cvp(v, Kg, K, [])
        while len(chosen) < cap:
            sc = {T: cvp(v, Kg, K, chosen + [T]) for T in GRID if all(abs(T - c) > 0.01 for c in chosen)}
            T = min(sc, key=sc.get)
            if sc[T] > 0.98 * cur: break
            chosen.append(T); cur = sc[T]
        if best is None or cur < best[0]: best = (cur, S, chosen)
    return best


def family(T):
    for c, nm in ((10.0, "10"), (5.0, "5"), (10.0 / 3, "3.33"), (2.5, "2.5"), (2.0, "2")):
        if abs(T - c) <= 0.1 * c: return nm
    return "long" if T > 10.5 else "other"


class Chart:
    """basis(v) -> design row(s); fitted with 'pen' (nK hats penalised) or 'ridge'."""
    def __init__(self, bfun, v, Y, how, nK=0):
        self.bfun = bfun; B = bfun(v)
        G, P_ = pen(B, nK) if how == "pen" else ridge(B)
        self.W = np.linalg.solve(G + P_, B.T @ Y)

    def __call__(self, x): return self.bfun(np.array([float(x)]))[0] @ self.W


def build_charts(v, Y):
    info = {}
    cvv, S, per = select(v, Y); K = knots(V0, V1, S); lng = [T for T in per if T > 10.5]
    info.update(S=S, periods=per, families=[family(T) for T in per], long=lng)
    ch = {}
    ch["auto8"] = Chart(lambda x, K=K, p=per: np.concatenate([hats(x, K)] + per_cols(x, p), 1), v, Y, "pen", len(K))
    ch["lookup"] = Chart(lambda x, K=K: np.concatenate([hats(x, K), onehot(x)], 1), v, Y, "ridge")
    ch["lklong"] = Chart(lambda x, K=K, p=lng: np.concatenate([hats(x, K), onehot(x)] + per_cols(x, p), 1), v, Y, "ridge")
    K5 = knots(V0, V1, 5.0)
    ch["lkS5"] = Chart(lambda x, K=K5: np.concatenate([hats(x, K), onehot(x)], 1), v, Y, "ridge")
    ch["lkS5p"] = Chart(lambda x, K=K5: np.concatenate([hats(x, K), onehot(x)], 1), v, Y, "pen", len(K5))
    df = len(K) + 2 * len(lng); info["cs_df"] = df; info["lklong_smooth_cols"] = df; info["lkS5_smooth_cols"] = len(K5)
    ch["lkcs"] = Chart(lambda x, df=df: np.concatenate([bspl(x, df), onehot(x)], 1), v, Y, "ridge")
    Kg = Y @ Y.T; best = None
    for S2 in SS:
        K2 = knots(V0, V1, S2)
        if len(K2) > len(v) - 2: continue
        B = np.concatenate([hats(v, K2), onehot(v)], 1); G, P_ = ridge(B); e = cv_from(B, G, P_, Kg)
        if best is None or e < best[0]: best = (e, S2)
    info["lkcv_S"] = best[1]; Kc = knots(V0, V1, best[1])
    ch["lkcv"] = Chart(lambda x, K=Kc: np.concatenate([hats(x, K), onehot(x)], 1), v, Y, "ridge")
    _, S5, per5 = select(v, Y, Ss=(5.0,)); info["autoS5_periods"] = per5; info["autoS5_families"] = [family(T) for T in per5]
    ch["autoS5"] = Chart(lambda x, K=K5, p=per5: np.concatenate([hats(x, K)] + per_cols(x, p), 1), v, Y, "pen", len(K5))
    return ch, info


# ------------------------------------------------------------------ model + hook (t1_run_fixmu.py, F1 form)
tok = model = None; ST = {"cap": None, "write": None, "pos": None}; CAPS = {}; NUMTOK = None


def load(mid, L):
    global tok, model, NUMTOK
    tok = AutoTokenizer.from_pretrained(mid); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    for p in model.parameters(): p.requires_grad_(False)
    model.model.layers[L].register_forward_hook(lambda m, a, o: hook(L, o))
    ids = []
    for n in range(0, 200):
        t = tok.encode(str(n), add_special_tokens=False); assert len(t) == 1, (n, t); ids.append(t[0])
    NUMTOK = torch.tensor(ids, device="cuda")


def hook(i, out):
    hs = out[0] if isinstance(out, tuple) else out
    b = torch.arange(hs.shape[0], device=hs.device)
    if ST["cap"]: CAPS.setdefault(i, []).append(hs[b, ST["pos"]].float().cpu())
    w = ST["write"]
    if w is not None:
        x = hs[b, ST["pos"]].float()
        x = x + (w["Z"] - (x - w["mu"]) @ w["U"].T) @ w["U"]
        hs = hs.clone(); hs[b, ST["pos"]] = x.to(hs.dtype)
        return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
    return out


def run(items, Z=None, wr=None, cap=False, bs=256):
    out = []
    for i in range(0, len(items), bs):
        ch = items[i:i + bs]; Lm = max(len(s) for s in ch)
        ids = torch.full((len(ch), Lm), tok.pad_token_id); am = torch.zeros_like(ids)
        for j, s in enumerate(ch): ids[j, Lm - len(s):] = torch.tensor(s); am[j, Lm - len(s):] = 1
        ST["pos"] = torch.full((len(ch),), Lm - 1, device="cuda"); ST["cap"] = cap
        if Z is not None:
            ST["write"] = dict(U=wr["U"], mu=wr["mu"], Z=torch.tensor(np.asarray(Z[i:i + bs]), dtype=torch.float32, device="cuda"))
        with torch.no_grad():
            lg = model(input_ids=ids.cuda(), attention_mask=am.cuda()).logits[:, -1].float()
        ST["write"] = None; ST["cap"] = False
        out.append(lg[:, NUMTOK].argmax(1).cpu())
    return torch.cat(out).numpy()


def anchors_for(sd):  # r17 / fx1 / I08 rule, returned as ages
    r_ = random.Random(sd); i_ = list(range(1, 90)); r_.shuffle(i_); return [VALS[a] for a in sorted([0, 90] + i_[:44])]


def i20_rand46(sd):  # t2_run.designs() rand46_s{sd}
    r = random.Random(1000 * 46 + sd); inner = r.sample(range(11, 100), 44); return sorted([10, 100] + inner)


CONDS = ["cent", "auto8", "lookup", "lklong", "lkS5", "lkcs", "lkS5p", "lkcv", "autoS5"]


GH = GRES = None


def prep(name, Av):
    """CPU part for one anchor set (run in a fork pool): anchors-only PCA, centroids, charts, chart points at every target."""
    H, res_ = GH, GRES
    m = np.isin(res_, Av); mu = H[m].mean(0); U = np.linalg.svd(H[m] - mu, full_matrices=False)[2][:64]
    Zall = (H - mu) @ U.T; C = {v: Zall[res_ == v].mean(0) for v in VALS}
    v = np.array(Av, float); Ca = np.stack([C[x] for x in Av]); m0 = Ca.mean(0)
    ch, info = build_charts(v, Ca - m0)
    tg = [x for x in range(11, 100) if x not in Av]
    gap2 = [x for x in tg if (x - 1) in Av and (x + 1) in Av]
    pts_all = {}
    for x in tg:
        pts = {"cent": C[x]}
        for c in CONDS[1:]: pts[c] = m0 + ch[c](x)
        pts_all[x] = pts
    return mu, U, info, tg, gap2, pts_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--layer", type=int, default=28)
    ap.add_argument("--seeds", required=True); ap.add_argument("--i20", type=int, default=0); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(0)
    load(a.model, a.layer)
    rows = [dict(e=e, n=n, r=e + n, text=TPL.format(e=e, n=n)) for e in range(1, 100) for n in range(1, 11) if 10 <= e + n <= 100]
    items = [tok(r["text"]).input_ids for r in rows]
    CAPS.clear(); pred = run(items, cap=True); H = torch.cat(CAPS[a.layer]).double().numpy(); CAPS.clear()
    res_ = np.array([r["r"] for r in rows]); acc = float((pred == res_).mean())
    print(f"clean accuracy {acc:.3f} ({len(rows)} prompts)", flush=True)
    rng = np.random.default_rng(0); ok = np.where(pred == res_)[0]; pool = [int(i) for i in rng.choice(ok, 32, replace=False)]
    sets = [(f"s{s}", anchors_for(int(s))) for s in a.seeds.split(",")]
    if a.i20: sets += [(f"i20rand46_s{k}", i20_rand46(k)) for k in (1, 2, 3)]
    fn = os.path.join(a.out, f"r3c_{a.model.split('/')[-1]}_L{a.layer}.json")
    out = dict(model=a.model, layer=a.layer, clean_acc=acc, pool=pool, sets={})
    if os.path.exists(fn): out = json.load(open(fn))
    global GH, GRES
    GH, GRES = H, res_
    todo = [(n_, A_) for n_, A_ in sets if n_ not in out["sets"]]
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("fork").Pool(int(os.environ.get("NPROC", "8"))) as P_:
        preps = P_.starmap(prep, todo)
    print(f"charts for {len(todo)} sets in {time.time() - t0:.0f}s", flush=True)
    for (name, Av), (mu, U, info, tg, gap2, pts_all) in zip(todo, preps):
        t0 = time.time()
        wr = dict(U=torch.tensor(U, dtype=torch.float32, device="cuda"), mu=torch.tensor(mu, dtype=torch.float32, device="cuda"))
        zs, its, keys = [], [], []
        for x in tg:
            base = [b for b in pool if res_[b] != x][:16]
            for c in CONDS:
                for b in base: zs.append(pts_all[x][c]); its.append(items[b]); keys.append((c, x, b))
        top = run(its, Z=np.stack(zs), wr=wr)
        cells = {}
        for (c, x, b), tp in zip(keys, top): cells.setdefault(c, {}).setdefault(str(x), []).append([int(b), int(tp)])
        ex = {c: float(np.mean([np.mean([tp == x for _, tp in cells[c][str(x)]]) for x in tg])) for c in CONDS}
        ex2 = {c: float(np.mean([np.mean([tp == x for _, tp in cells[c][str(x)]]) for x in gap2])) for c in CONDS} if gap2 else {}
        out["sets"][name] = dict(anchors=Av, targets=tg, gap2=gap2, info=info, cells=cells, exact_all=ex, exact_gap2=ex2)
        json.dump(out, open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn)
        print(f"{name}: S {info['S']} per {[round(p, 2) for p in info['periods']]} lkcv_S {info['lkcv_S']} df {info['cs_df']} "
              f"autoS5 {[round(p, 2) for p in info['autoS5_periods']]} | gap2 n={len(gap2)} "
              + " ".join(f"{c} {ex2.get(c, float('nan')):.3f}" for c in CONDS) + f" | all n={len(tg)} auto8 {ex['auto8']:.3f} "
              f"lookup {ex['lookup']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    print("R3C DONE", flush=True)


if __name__ == "__main__":
    main()
