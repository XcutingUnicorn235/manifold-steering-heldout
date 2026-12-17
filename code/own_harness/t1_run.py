"""today line 1, items I08 and M05 (internal notes, not included), sections I08 / M05). Llama-3.1-8B, own hook.
Chart code = pilot_spherical/compute_r10.py (GRID, knots, hats, basis, pen, cv, select), copied verbatim below.
Harness = pilot_spherical/compute_g10.py (age task text, anchors rule, anchors-only PCA-64, centroids over all class samples,
intervention h' = h - U U^T (h - mu) + U z at one position of one layer, readout = argmax over number tokens).

python t1_run.py i08 --out DIR        I08: harmonic ablations of the auto8 and f10 charts, L28 last token, seeds 5-9
python t1_run.py m05 --out DIR        M05: cross-template transfer of source-fitted chart points (operand token, L8/L12; L28 last)
"""
import argparse, json, os, time, random, itertools
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ------------------------------------------------------------------ chart code (verbatim from compute_r10.py)
GRID = [round(2.0 + 0.05 * i, 2) for i in range(561)] + [48.0, 60.0, 100.0]


def knots(vmin, vmax, S):
    k = [vmin + S * i for i in range(int((vmax - vmin) // S) + 1)]
    if vmax - k[-1] > 1e-9: k.append(vmax)
    return np.array(k, float)


def hats(v, K):
    cols = []
    for j in range(len(K)):
        c = np.zeros_like(v, dtype=float)
        if j > 0:
            m = (v >= K[j - 1]) & (v <= K[j]); c[m] = (v[m] - K[j - 1]) / (K[j] - K[j - 1])
        if j < len(K) - 1:
            m = (v >= K[j]) & (v <= K[j + 1]); c[m] = np.maximum(c[m], (K[j + 1] - v[m]) / (K[j + 1] - K[j]))
        cols.append(c[:, None])
    return np.concatenate(cols, 1)


def basis(v, K, periods):
    cols = [hats(v, K)]
    for T in periods: cols += [np.cos(2 * np.pi * v / T)[:, None], np.sin(2 * np.pi * v / T)[:, None]]
    return np.concatenate(cols, 1)


def pen(B, nK):
    G = B.T @ B; lam = 1e-3 * np.trace(G) / G.shape[0]; P_ = 1e-6 * lam * np.eye(G.shape[0])
    if nK > 2:
        D = np.zeros((nK - 2, B.shape[1]))
        for i in range(nK - 2): D[i, i], D[i, i + 1], D[i, i + 2] = 1, -2, 1
        P_ = P_ + lam * D.T @ D
    return G, P_


def cv(v, Kgram, K, periods):
    B = basis(v, K, periods); G, P_ = pen(B, len(K)); H = B @ np.linalg.solve(G + P_, B.T)
    I_H = np.eye(len(v)) - H; r2 = np.einsum('ij,jk,ik->i', I_H, Kgram, I_H)
    e = r2 / np.clip(1 - np.diag(H), 1e-9, None) ** 2
    return float(e[1:-1].sum())


def select(v, Y, vmin, vmax, grid, cap=8):
    Kg = Y @ Y.T; best = None
    for S in (5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 90.0):
        K = knots(vmin, vmax, S)
        if len(K) > len(v) - 2: continue
        chosen = []; cur = cv(v, Kg, K, []); trail = [f"S={S} none {cur:.4g}"]
        while len(chosen) < cap:
            sc = {T: cv(v, Kg, K, chosen + [T]) for T in grid if all(abs(T - c) > 0.01 for c in chosen)}
            T = min(sc, key=sc.get)
            if sc[T] > 0.98 * cur: break
            chosen.append(T); cur = sc[T]; trail.append(f"+{T} {cur:.4g}")
        if best is None or cur < best[0]: best = (cur, S, chosen, trail)
    return best


def fitW(v, Y, K, periods):
    B = basis(v, K, periods); G, P_ = pen(B, len(K)); return np.linalg.solve(G + P_, B.T @ Y)


def family(T):
    for c, nm in ((10.0, "10"), (5.0, "5"), (10.0 / 3, "3.33"), (2.5, "2.5"), (2.0, "2")):
        if abs(T - c) <= 0.1 * c: return nm
    return "long" if T > 10.5 else "other"


# ------------------------------------------------------------------ model + hook
tok = model = None
ST = {"cap": None, "L": None, "write": None}   # cap: set of layers to capture; write: dict(L, pos, Z, U, mu)
CAPS = {}


def load(mid):
    global tok, model
    tok = AutoTokenizer.from_pretrained(mid); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda").eval()
    for i, lay in enumerate(model.model.layers): lay.register_forward_hook(lambda m, a, o, i=i: hook(i, o))


def hook(i, out):
    hs = out[0] if isinstance(out, tuple) else out
    b = torch.arange(hs.shape[0], device=hs.device)
    if ST["cap"] is not None and i in ST["cap"]:
        CAPS.setdefault(i, []).append(hs[b, ST["pos"]].float().cpu())
    w = ST["write"]
    if w is not None and w["L"] == i:
        x = hs[b, ST["pos"]].float()
        x = x + (w["Z"] - (x - w["mu"]) @ w["U"].T) @ w["U"]  # FIXED 12-11 (internal notes, not included): s06 form, no extra + mu; w["U"]: (64, d)
        hs = hs.clone(); hs[b, ST["pos"]] = x.to(hs.dtype)
        return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
    return out


NUMTOK = None


def numtoks():
    global NUMTOK
    ids = []
    for n in range(0, 200):
        t = tok.encode(str(n), add_special_tokens=False); assert len(t) == 1, (n, t); ids.append(t[0])
    NUMTOK = torch.tensor(ids, device="cuda")


def run(items, Z=None, wr=None, cap=None, bs=128):
    """items: list of (ids, off) with off = tokens after the target position (0 = last token). Z: (n, 64) array or None.
    wr: dict(L, U (64,d) tensor, mu (d,) tensor). Returns argmax over number tokens 0..199 (ints)."""
    out = []
    for i in range(0, len(items), bs):
        ch = items[i:i + bs]; Lm = max(len(s) for s, _ in ch)
        ids = torch.full((len(ch), Lm), tok.pad_token_id); am = torch.zeros_like(ids)
        for j, (s, _) in enumerate(ch): ids[j, Lm - len(s):] = torch.tensor(s); am[j, Lm - len(s):] = 1
        ST["pos"] = torch.tensor([Lm - 1 - o for _, o in ch], device="cuda"); ST["cap"] = cap
        if Z is not None:
            ST["write"] = dict(L=wr["L"], U=wr["U"], mu=wr["mu"], Z=torch.tensor(np.asarray(Z[i:i + bs]), dtype=torch.float32, device="cuda"))
        with torch.no_grad():
            lg = model(input_ids=ids.cuda(), attention_mask=am.cuda()).logits[:, -1].float()
        ST["write"] = None; ST["cap"] = None
        out.append(lg[:, NUMTOK].argmax(1).cpu())
    return torch.cat(out).numpy()


def enc_at(text, x_char_start, x_str):
    e = tok(text, return_offsets_mapping=True); ids = e.input_ids; om = e.offset_mapping
    idx = [k for k, (a, b) in enumerate(om) if a <= x_char_start < b]
    assert len(idx) == 1, (text, x_char_start); k = idx[0]
    assert tok.decode([ids[k]]).strip() == x_str, (tok.decode([ids[k]]), x_str)
    return ids, len(ids) - 1 - k


def anchors_for(sd):
    r_ = random.Random(sd); i_ = list(range(1, 90)); r_.shuffle(i_); return sorted([0, 90] + i_[:44])  # indices into 10..100


def pca_from(H, cls, anc_vals):
    m = np.isin(cls, anc_vals); mu = H[m].mean(0)
    U = np.linalg.svd(H[m] - mu, full_matrices=False)[2][:64]  # (64, d)
    return mu, U


def tens(mu, U):
    return torch.tensor(U, dtype=torch.float32, device="cuda"), torch.tensor(mu, dtype=torch.float32, device="cuda")


VALS = list(range(10, 101))
TPL = "Alice is {e} years old. Bob is {n} years older than Alice. Q: How old is Bob?\nA: Bob is "


# ------------------------------------------------------------------ I08
def i08(a):
    rows = [dict(e=e, n=n, r=e + n, text=TPL.format(e=e, n=n)) for e in range(1, 100) for n in range(1, 11) if 10 <= e + n <= 100]
    items = [(tok(r["text"]).input_ids, 0) for r in rows]
    CAPS.clear(); pred = run(items, cap={a.layer})
    H = torch.cat(CAPS[a.layer]).double().numpy(); CAPS.clear()
    res_ = np.array([r["r"] for r in rows]); acc = float((pred == res_).mean())
    print(f"I08 clean accuracy {acc:.3f} ({len(rows)} prompts)", flush=True)
    rng = np.random.default_rng(0); ok = np.where(pred == res_)[0]; pool = [int(i) for i in rng.choice(ok, 32, replace=False)]
    out = dict(layer=a.layer, clean_acc=acc, pool=pool, seeds={})
    for sd in [int(s) for s in a.seeds.split(",")]:
        anc = anchors_for(sd); mu, U = pca_from(H, res_, [VALS[i] for i in anc])
        Zall = (H - mu) @ U.T; C = np.stack([Zall[res_ == v].mean(0) for v in VALS])
        sp = float(np.median(np.linalg.norm(np.diff(C, axis=0), axis=1)))
        A = np.array(anc, float); Ca = C[anc]; m0 = Ca.mean(0)
        sel = select(A, Ca - m0, 0.0, 90.0, GRID); S = sel[1]; K = knots(0.0, 90.0, S); per = list(sel[2])
        tg = [aa + 1 for aa, bb in zip(anc, anc[1:]) if bb - aa == 2]
        print(f"s{sd}: S={S} periods {per} families {[family(T) for T in per]} targets {len(tg)} spacing {sp:.3f}", flush=True)
        charts = {"auto8": per, "f10": [10.0, 5.0, 10.0 / 3, 2.5, 2.0]}
        Ut, mut = tens(mu, U); wr = dict(L=a.layer, U=Ut, mu=mut)
        conds = []  # (name, z-function of target index t)
        conds.append(("cent", lambda t: C[t])); conds.append(("chord", lambda t: (C[t - 1] + C[t + 1]) / 2))
        meta = {}
        for ch, P0 in charts.items():
            nK = len(K); W = fitW(A, Ca - m0, K, P0)
            def pt(t, W=W, P=P0, drop=()):
                B = basis(np.array([float(t)]), K, P)[0].copy()
                for T in drop:
                    j = P.index(T); B[nK + 2 * j: nK + 2 * j + 2] = 0
                return m0 + B @ W
            def refit(t, P0=P0, drop=()):
                P = [T for T in P0 if T not in drop]; W2 = fitW(A, Ca - m0, K, P)
                return m0 + basis(np.array([float(t)]), K, P)[0] @ W2
            conds.append((f"{ch}|full", lambda t, pt=pt: pt(t)))
            sets = [(T,) for T in P0] + list(itertools.combinations(P0, 2))
            dec = tuple(T for T in P0 if T <= 10.5); lng = tuple(T for T in P0 if T > 10.5)
            groups = {"dec": dec, "all": tuple(P0)}
            if lng: groups["long"] = lng
            for s_ in sets:
                lab = "+".join(f"{T:g}" for T in s_)
                conds.append((f"{ch}|zero|{lab}", lambda t, pt=pt, s_=s_: pt(t, drop=s_)))
                conds.append((f"{ch}|refit|{lab}", lambda t, refit=refit, s_=s_: refit(t, drop=s_)))
            for g, s_ in groups.items():
                conds.append((f"{ch}|zero|G:{g}", lambda t, pt=pt, s_=s_: pt(t, drop=s_)))
                conds.append((f"{ch}|refit|G:{g}", lambda t, refit=refit, s_=s_: refit(t, drop=s_)))
            for T in P0:  # matched-norm random displacement control for each single zero-ablation
                lab = f"{T:g}"
                def rnd(t, pt=pt, T=T):
                    d = np.linalg.norm(pt(t) - pt(t, drop=(T,)))
                    g = np.random.default_rng(1000 * sd + 7 * t + int(100 * T)).standard_normal(64); g /= np.linalg.norm(g)
                    return pt(t) + d * g
                conds.append((f"{ch}|rand|{lab}", rnd))
            meta[ch] = dict(periods=P0, families=[family(T) for T in P0])
        rec = dict(S=S, periods=per, spacing=sp, targets=[VALS[t] for t in tg], meta=meta, cells={})
        for t in tg:
            v = VALS[t]; base = [b for b in pool if res_[b] != v][:16]
            zs = []; its = []; names = []
            norms = {}; ncr = {}
            for nm, f in conds:
                z = f(t); zs += [z] * len(base); its += [items[b] for b in base]; names.append(nm)
                ncr[nm] = VALS[int(np.argmin(np.linalg.norm(C - z, axis=1)))]
                norms[nm] = float(np.linalg.norm(z - conds[2][1](t)) / sp) if nm != "cent" else 0.0
            top = run(its, Z=np.stack(zs), wr=wr).reshape(len(conds), len(base))
            rec["cells"][str(v)] = dict(base=base, base_ans=[int(res_[b]) for b in base],
                                        top={nm: top[k].tolist() for k, nm in enumerate(names)}, ncr=ncr, dist_from_auto8full=norms)
            ex = {nm: float(np.mean(top[k] == v)) for k, nm in enumerate(names)}
            print(f"  s{sd} v{v}: cent {ex['cent']:.2f} chord {ex['chord']:.2f} auto8 {ex['auto8|full']:.2f} f10 {ex['f10|full']:.2f} "
                  f"auto8-dec {ex['auto8|zero|G:dec']:.2f}", flush=True)
        out["seeds"][str(sd)] = rec
        fn = os.path.join(a.out, f"i08_L{a.layer}.json"); json.dump(out, open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn)
    print("I08 DONE", flush=True)


# ------------------------------------------------------------------ M05
NAMES_S = ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry", "Irene", "Jack", "Kate", "Liam", "Mia", "Noah",
           "Olivia", "Peter"]
NAMES_T = ["Maria", "Tom", "Sara", "James", "Lucy", "Mark", "Nina", "Paul"]


def src_rows():
    rows = []
    for i, N in enumerate(NAMES_S):
        M = NAMES_S[(i + 1) % 16]
        for x in VALS:
            pre = f"{N} is "; text = pre + f"{x} years old. {M} is 3 years older than {N}. Q: How old is {M}?\nA: {M} is "
            rows.append(dict(x=x, text=text, xs=len(pre), ans=x + 3))
    return rows


SH = {"next": "Q: Maria is 23 years old. How old will Maria be next year?\nA: 24\nQ: Tom is 57 years old. How old will Tom be next year?\nA: 58\n"
              "Q: Sara is 39 years old. How old will Sara be next year?\nA: 40\n",
      "plus": "Q: What is 23 plus 4?\nA: 27\nQ: What is 57 plus 6?\nA: 63\nQ: What is 39 plus 2?\nA: 41\n",
      "ago": "Q: Maria is 41 years old. How old was Maria 3 years ago?\nA: 38\nQ: Tom is 72 years old. How old was Tom 5 years ago?\nA: 67\n"
             "Q: Sara is 30 years old. How old was Sara 4 years ago?\nA: 26\n"}


def tgt_rows(T):
    rows = []
    for x in VALS:
        for j in range(8):
            N = NAMES_T[j]; y = j + 2
            if T == "next": q = f"Q: {N} is "; rest = f"{x} years old. How old will {N} be next year?\nA: "; f = lambda v: v + 1
            elif T == "plus": q = "Q: What is "; rest = f"{x} plus {y}?\nA: "; f = lambda v, y=y: v + y
            else: q = f"Q: {N} is "; rest = f"{x} years old. How old was {N} {y} years ago?\nA: "; f = lambda v, y=y: v - y
            pre = SH[T] + q; rows.append(dict(x=x, y=y, text=pre + rest, xs=len(pre), ans=f(x), f=f))
    return rows


def m05(a):
    layers = [int(s) for s in a.layers.split(",")]; seeds = [int(s) for s in a.seeds.split(",")]
    out = dict(layers=layers, seeds=seeds, clean={}, cells={})
    fn = os.path.join(a.out, "m05.json")
    # source activations at the x token (operand) and, for L28-last, the paper task at the last token
    sr = src_rows(); sit = [enc_at(r["text"], r["xs"], str(r["x"])) for r in sr]
    CAPS.clear(); run(sit, cap=set(layers)); HS = {L: torch.cat(CAPS[L]).double().numpy() for L in layers}; CAPS.clear()
    sx = np.array([r["x"] for r in sr])
    prow = [dict(r=e + n, text=TPL.format(e=e, n=n)) for e in range(1, 100) for n in range(1, 11) if 10 <= e + n <= 100]
    CAPS.clear(); pp = run([(tok(r["text"]).input_ids, 0) for r in prow], cap={28})
    H28 = torch.cat(CAPS[28]).double().numpy(); CAPS.clear(); r28 = np.array([r["r"] for r in prow])
    out["clean"]["paper_L28"] = float((pp == r28).mean())
    for T in ("next", "plus", "ago"):
        tr = tgt_rows(T)
        tit = [enc_at(r["text"], r["xs"], str(r["x"])) for r in tr]
        CAPS.clear(); pred = run(tit, cap=set(layers)); HT = {L: torch.cat(CAPS[L]).double().numpy() for L in layers}; CAPS.clear()
        ans = np.array([r["ans"] for r in tr]); tx = np.array([r["x"] for r in tr]); acc = float((pred == ans).mean())
        out["clean"][T] = acc; print(f"M05 template {T}: clean accuracy {acc:.3f}", flush=True)
        ok = np.where(pred == ans)[0]; pool = [int(i) for i in np.random.default_rng(0).choice(ok, min(60, len(ok)), replace=False)]
        lastit = [(tok(r["text"]).input_ids, 0) for r in tr]
        for sd in seeds:
            anc = anchors_for(sd); av = [VALS[i] for i in anc]; A = np.array(anc, float)
            tg = [aa + 1 for aa, bb in zip(anc, anc[1:]) if bb - aa == 2]
            settings = [(f"L{L}op", L, HS[L], sx, HT[L], tit) for L in layers] + [("L28last", 28, H28, r28, None, lastit)]
            for tagL, L, Hs, cs, Ht, its_all in settings:
                charts = {}
                for side, Hx, cx in (("src", Hs, cs), ("tgt", Ht, tx)):
                    if Hx is None: continue
                    mu, U = pca_from(Hx, cx, av); Z = (Hx - mu) @ U.T; C = np.stack([Z[cx == v].mean(0) for v in VALS])
                    Ca = C[anc]; m0 = Ca.mean(0); sel = select(A, Ca - m0, 0.0, 90.0, GRID); K = knots(0.0, 90.0, sel[1])
                    W = fitW(A, Ca - m0, K, sel[2]); ch = m0 + basis(np.arange(91, dtype=float), K, sel[2]) @ W
                    charts[side] = dict(mu=mu, U=U, C=C, chart=ch, S=sel[1], per=list(sel[2]))
                    print(f"  {T} s{sd} {tagL} {side}: S={sel[1]} periods {sel[2]}", flush=True)
                modes = [("cent_src", "src", lambda c, t: c["C"][t]), ("auto8_src", "src", lambda c, t: c["chart"][t]),
                         ("chord_src", "src", lambda c, t: (c["C"][t - 1] + c["C"][t + 1]) / 2)]
                if "tgt" in charts:
                    modes += [("cent_tgt", "tgt", lambda c, t: c["C"][t]), ("auto8_tgt", "tgt", lambda c, t: c["chart"][t])]
                for side in charts:
                    sides_modes = [m for m in modes if m[1] == side]
                    Ut, mut = tens(charts[side]["mu"], charts[side]["U"]); wr = dict(L=L, U=Ut, mu=mut)
                    zs = []; its = []; keys = []
                    for t in tg:
                        v = VALS[t]; base = [b for b in pool if abs(tr[b]["x"] - v) > 2][:16]
                        for mn, _, f in sides_modes:
                            z = f(charts[side], t)
                            for b in base: zs.append(z); its.append(its_all[b]); keys.append((mn, v, b))
                    top = run(its, Z=np.stack(zs), wr=wr)
                    for (mn, v, b), tp in zip(keys, top):
                        r = tr[b]; f = r["f"]
                        out["cells"].setdefault(f"{T}|{tagL}|s{sd}|{mn}", []).append(
                            dict(v=v, b=b, xb=r["x"], y=r["y"], top=int(tp), fv=f(v), flo=f(v - 1), fhi=f(v + 1), fb=f(r["x"])))
                for mn, side, _ in modes:
                    if side not in charts: continue
                    c = out["cells"][f"{T}|{tagL}|s{sd}|{mn}"]
                    ex = np.mean([d["top"] == d["fv"] for d in c]); cp = np.mean([d["top"] == d["v"] for d in c])
                    sn = np.mean([d["top"] in (d["flo"], d["fhi"]) for d in c]); bb = np.mean([d["top"] == d["fb"] for d in c])
                    print(f"  {T} s{sd} {tagL} {mn:9s} n {len(c)} exact f(v) {ex:.3f} snap {sn:.3f} base {bb:.3f} copy v {cp:.3f}", flush=True)
                out.setdefault("sel", {})[f"{T}|{tagL}|s{sd}"] = {k: dict(S=v["S"], per=v["per"]) for k, v in charts.items()}
            json.dump(out, open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn)
    print("M05 DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what"); ap.add_argument("--out", default="/workspace/t1/out")
    ap.add_argument("--model", default="unsloth/Meta-Llama-3.1-8B"); ap.add_argument("--layer", type=int, default=28)
    ap.add_argument("--layers", default="8,12"); ap.add_argument("--seeds", default="5,6,7,8,9")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(0)
    load(a.model); numtoks(); t0 = time.time()
    if a.what == "i08": i08(a)
    elif a.what == "m05": m05(a)
    elif a.what == "probe":  # clean accuracy only + timing (no steering)
        for T in ("next", "plus", "ago"):
            tr = tgt_rows(T); tit = [enc_at(r["text"], r["xs"], str(r["x"])) for r in tr]
            pred = run(tit); ans = np.array([r["ans"] for r in tr]); print(T, "clean", float((pred == ans).mean()), flush=True)
        sr = src_rows(); [enc_at(r["text"], r["xs"], str(r["x"])) for r in sr]; print("source tokenization ok", flush=True)
    print(f"elapsed {time.time() - t0:.0f}s", flush=True)
