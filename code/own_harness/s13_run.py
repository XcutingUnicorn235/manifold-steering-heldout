# 2026-12-11 S13 (E1): non-numeric compositional concept, verb root (20) x form (4) = 80 cells, Llama-3.1-8B.
# Own-hook implementation of the v3 App A protocol (same hook / restricted decode / anchors-only PCA-64 as review/useful7/u7_run.py).
# Charts fitted on ANCHOR cells only, steer to held-out cells. Factor charts = ridge on one-hot factor codes (LOO-chosen lambda,
# as pilot_spherical/discover1000.py); structure chosen by leave-one-anchor-out CV among candidates incl. capacity-matched fakes.
# Usage: python s13_run.py probe
#        python s13_run.py run <layers> <seeds> <outdir>
import sys, json, os, time, random
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from scipy.interpolate import CubicSpline

MID = os.environ.get("S13_MODEL", "unsloth/Meta-Llama-3.1-8B")
NL = "\n"
REG = [("walk", "walks", "walked", "walking"), ("play", "plays", "played", "playing"), ("jump", "jumps", "jumped", "jumping"),
       ("work", "works", "worked", "working"), ("talk", "talks", "talked", "talking"), ("help", "helps", "helped", "helping"),
       ("call", "calls", "called", "calling"), ("open", "opens", "opened", "opening"), ("start", "starts", "started", "starting"),
       ("turn", "turns", "turned", "turning")]
IRR = [("run", "runs", "ran", "running"), ("sing", "sings", "sang", "singing"), ("eat", "eats", "ate", "eating"),
       ("write", "writes", "wrote", "writing"), ("drive", "drives", "drove", "driving"), ("speak", "speaks", "spoke", "speaking"),
       ("give", "gives", "gave", "giving"), ("take", "takes", "took", "taking"), ("think", "thinks", "thought", "thinking"),
       ("buy", "buys", "bought", "buying")]
ROOTS = REG + IRR; NR, NF = 20, 4; N = NR * NF
IRRF = np.array([0] * 10 + [1] * 10)
FNAME = ["base form", "third-person singular", "past tense", "-ing form"]
SHOTS = ('Q: What is the past tense of "cook"?' + NL + "A: cooked" + NL +
         'Q: What is the -ing form of "climbs"?' + NL + "A: climbing" + NL +
         'Q: What is the base form of "brought"?' + NL + "A: bring" + NL +
         'Q: What is the third-person singular of "laughing"?' + NL + "A: laughs" + NL)
TPL = ['Q: What is the {F} of "{s}"?', 'Q: Give the {F} of the verb "{s}".', 'Q: Write "{s}" in the {F}.']
cid = lambda r, f: r * NF + f          # cell id, root-major
rof = lambda c: (c // NF, c % NF)


def task():
    rows = []
    for r in range(NR):
        for f in range(NF):
            for g in range(NF):
                if g == f: continue
                for tp in TPL:
                    rows.append((SHOTS + tp.format(F=FNAME[f], s=ROOTS[r][g]) + NL + "A:", cid(r, f)))
    return rows, [" " + ROOTS[c // NF][c % NF] for c in range(N)]


tok = model = None
HOOK = {"on": False}


def load():
    global tok, model
    tok = AutoTokenizer.from_pretrained(MID); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.bfloat16, device_map="cuda").eval()


def hook_fn(mod, inp, out):
    if not HOOK["on"]: return out
    h = out[0] if isinstance(out, tuple) else out
    pos, Z, U, mu = HOOK["pos"], HOOK["z"], HOOK["U"], HOOK["mu"]
    b = torch.arange(h.shape[0], device=h.device)
    x = h[b, pos].float(); x = x + (Z - (x - mu) @ U.T) @ U
    h = h.clone(); h[b, pos] = x.to(h.dtype)
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


def decode(prompts, C1, Z=None, bs=64):
    """single-token classes: top-1 among class first tokens at the last prompt position"""
    res = []
    for i in range(0, len(prompts), bs):
        seqs = prompts[i:i + bs]; L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id); am = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs): ids[j, L - len(s):] = torch.tensor(s); am[j, L - len(s):] = 1
        if Z is not None: HOOK.update(on=True, pos=torch.full((len(seqs),), L - 1, device="cuda"), z=Z[i:i + bs].cuda())
        with torch.no_grad(): lg = model(input_ids=ids.cuda(), attention_mask=am.cuda()).logits[:, -1].float()
        HOOK["on"] = False
        res += lg[:, C1].argmax(1).tolist()
    return res


# ------------------------------------------------------------------ charts
def onehot(lbl, K):
    M = np.zeros((len(lbl), K)); M[np.arange(len(lbl)), lbl] = 1; return M


LAMS = [1e-3, 1e-2, 1e-1, 1, 10, 100]


def make_struct(seed):
    rg = np.random.default_rng(1000 + seed)
    fake4 = rg.integers(0, 4, N); fake20 = rg.permutation(np.arange(N) % 20)
    cells = np.arange(N); r, f = cells // NF, cells % NF
    return {"none": [], "root": [(r, NR)], "form": [(f, NF)], "rf": [(r, NR), (f, NF)],
            "rfi": [(r, NR), (f, NF), (f + NF * IRRF[r], 2 * NF)], "irrform": [(f + NF * IRRF[r], 2 * NF)],
            "fakeform": [(r, NR), (fake4, 4)], "fakeroot": [(fake20, 20), (f, NF)], "fakeboth": [(fake20, 20), (fake4, 4)]}


def Xof(parts, cells):
    cells = np.asarray(cells, int)
    if not parts: return np.zeros((len(cells), 0))
    return np.concatenate([onehot(l[cells], K) for l, K in parts], 1)


def _X1(parts, cells):
    X = Xof(parts, cells); return np.concatenate([np.ones((len(X), 1)), X], 1)


def loo_err(X1, Y, lam):  # exact LOO residuals of ridge with an unpenalised intercept
    Pn = lam * np.eye(X1.shape[1]); Pn[0, 0] = 1e-9
    H = X1 @ np.linalg.solve(X1.T @ X1 + Pn, X1.T)
    e = (Y - H @ Y) / np.clip(1 - np.diag(H), 1e-9, None)[:, None]
    return float((e ** 2).sum())


def fit_factor(parts, A, Ya):
    X1 = _X1(parts, A)
    e = {lam: loo_err(X1, Ya, lam) for lam in LAMS}; lam = min(e, key=e.get)
    Pn = lam * np.eye(X1.shape[1]); Pn[0, 0] = 1e-9
    b = np.linalg.solve(X1.T @ X1 + Pn, X1.T @ Ya)
    return e[lam], (lambda cs: _X1(parts, cs) @ b)


def order_idx(c, kind):  # 1-D class order for the smooth charts
    r, f = rof(c); return c if kind == "rm" else f * NR + r


def fit_spline(A, Ya, kind):
    o = np.array([order_idx(a, kind) for a in A]); s = np.argsort(o)
    sp = CubicSpline(o[s], Ya[s], bc_type="natural")
    return lambda cs: sp(np.array([order_idx(c, kind) for c in cs], float))


def fit_chord(A, Ya, kind):
    o = np.array([order_idx(a, kind) for a in A]); s = np.argsort(o); oo, YY = o[s], Ya[s]
    def f(cs):
        out = []
        for c in cs:
            x = order_idx(c, kind); j = np.searchsorted(oo, x)
            if j == 0: out.append(YY[0])
            elif j >= len(oo): out.append(YY[-1])
            else: t = (x - oo[j - 1]) / (oo[j] - oo[j - 1]); out.append((1 - t) * YY[j - 1] + t * YY[j])
        return np.array(out)
    return f


def gp_K(P, Q, ls): return np.exp(-((P[:, None] - Q[None]) ** 2).sum(-1) / (2 * ls ** 2))


def fit_gp(A, Ya):
    P = np.array([rof(a) for a in A], float); m0 = Ya.mean(0); Yc = Ya - m0; best = None
    for ls in (0.5, 1, 2, 4):
        for lam in (1e-3, 1e-2, 1e-1, 1):
            K = gp_K(P, P, ls); H = K @ np.linalg.inv(K + lam * np.eye(len(A)))
            e = (((Yc - H @ Yc) / np.clip(1 - np.diag(H), 1e-9, None)[:, None]) ** 2).sum()
            if best is None or e < best[0]: best = (e, ls, lam)
    _, ls, lam = best; al = np.linalg.solve(gp_K(P, P, ls) + lam * np.eye(len(A)), Yc)
    return lambda cs: m0 + gp_K(np.array([rof(c) for c in cs], float), P, ls) @ al


def chart_fns(A, Ya, S, auto_key):
    F = {"spline_rm": fit_spline(A, Ya, "rm"), "spline_fm": fit_spline(A, Ya, "fm"),
         "chord_rm": fit_chord(A, Ya, "rm"), "chord_fm": fit_chord(A, Ya, "fm"), "gp2d": fit_gp(A, Ya)}
    for k in ("root", "form", "rf", "rfi", "fakeform", "fakeroot", "fakeboth"): F[k] = fit_factor(S[k], A, Ya)[1]
    F["auto"] = F[auto_key] if auto_key in F else fit_factor(S[auto_key], A, Ya)[1]
    return F


def loao(A, Ya, S, auto_key):
    """label-free check: leave one anchor out, refit, is the prediction's nearest anchor centroid the left-out anchor?"""
    hits = {}
    for i, a in enumerate(A):
        keep = [j for j in range(len(A)) if j != i]
        Fi = chart_fns([A[j] for j in keep], Ya[keep], S, auto_key)
        for k, fn in Fi.items():
            p = fn([a])[0]; d = ((Ya - p) ** 2).sum(1)
            hits.setdefault(k, []).append(int(d.argmin() == i))
    return {k: float(np.mean(v)) for k, v in hits.items()}


def anchors_for(seed):
    r = random.Random(seed)
    while True:
        idx = list(range(N)); r.shuffle(idx); A = sorted(idx[:N // 2])
        if len({a // NF for a in A}) == NR and len({a % NF for a in A}) == NF: return A


def run(layers, seeds, outdir):
    os.makedirs(outdir, exist_ok=True)
    rows, cls = task(); P = [tok(t).input_ids for t, _ in rows]
    C1 = [tok(c, add_special_tokens=False).input_ids for c in cls]; assert all(len(c) == 1 for c in C1); C1 = [c[0] for c in C1]
    y = np.array([l for _, l in rows]); pred = np.array(decode(P, C1)); ok = pred == y
    log = open(f"{outdir}/s13_log.txt", "a")
    pr = lambda *a: (print(*a, flush=True), print(*a, file=log, flush=True))
    pr(f"{time.strftime('%H:%M:%S', time.gmtime())} N {N} prompts {len(rows)} clean acc {ok.mean():.3f} "
       f"root-correct {np.mean(pred // NF == y // NF):.3f} form-correct {np.mean(pred % NF == y % NF):.3f}")
    pr("  per-form clean acc " + " ".join(f"{FNAME[f]} {ok[y % NF == f].mean():.3f}" for f in range(NF)) +
       f" | regular {ok[IRRF[y // NF] == 0].mean():.3f} irregular {ok[IRRF[y // NF] == 1].mean():.3f}")
    pr("  cells with 0 correct prompts: " + str([cls[c] for c in range(N) if not ok[y == c].any()]))
    acts = {L: [] for L in layers}
    for i in range(0, len(P), 32):
        seqs = P[i:i + 32]; Lm = max(map(len, seqs))
        ids = torch.full((len(seqs), Lm), tok.pad_token_id); am = torch.zeros_like(ids)
        for j, s in enumerate(seqs): ids[j, Lm - len(s):] = torch.tensor(s); am[j, Lm - len(s):] = 1
        with torch.no_grad(): hs = model(input_ids=ids.cuda(), attention_mask=am.cuda(), output_hidden_states=True).hidden_states
        for L in layers: acts[L].append(hs[L + 1][:, -1].float().cpu())
    acts = {L: torch.cat(v).numpy().astype(np.float64) for L, v in acts.items()}
    rng0 = np.random.default_rng(0); pool = list(rng0.permutation(np.where(ok)[0]))
    CANDS = ["none", "root", "form", "rf", "rfi", "irrform", "fakeform", "fakeroot", "fakeboth"]
    MODES = ["cent", "auto", "rf", "rfi", "root", "form", "fakeform", "fakeroot", "fakeboth", "gp2d", "spline_rm", "spline_fm",
             "chord_rm", "chord_fm"]
    for L in layers:
        HOOK["L"] = L; X = acts[L]
        cent = lambda c: X[(y == c) & ok].mean(0) if ((y == c) & ok).any() else X[y == c].mean(0)
        out = []; sel = {}
        for sd in seeds:
            A = anchors_for(sd); S = make_struct(sd)
            msk = np.isin(y, A) & ok; mu = X[msk].mean(0); U = np.linalg.svd(X[msk] - mu, full_matrices=False)[2][:64]
            Ya = np.stack([cent(a) for a in A]) - mu; Ya = Ya @ U.T
            cv = {k: fit_factor(S[k], A, Ya)[0] for k in CANDS}; auto_key = min(cv, key=cv.get)
            lo = loao(A, Ya, S, auto_key)
            sel[sd] = dict(anchors=A, cv=cv, auto=auto_key, loao=lo)
            pr(f"L{L} seed {sd} auto={auto_key} CV " + " ".join(f"{k} {v:.1f}" for k, v in sorted(cv.items(), key=lambda z: z[1])))
            pr(f"L{L} seed {sd} LOAO " + " ".join(f"{k} {v:.2f}" for k, v in lo.items()))
            F = chart_fns(A, Ya, S, auto_key)
            HOOK.update(U=torch.tensor(U, dtype=torch.float32, device="cuda"), mu=torch.tensor(mu, dtype=torch.float32, device="cuda"))
            held = [c for c in range(N) if c not in A]
            Zs, Ps, tags = [], [], []
            for h in held:
                hr, hf = rof(h)
                base = [b for b in pool if y[b] // NF != hr and y[b] % NF != hf][:16]
                tg = {m: (F[m]([h])[0] if m != "cent" else (cent(h) - mu) @ U.T) for m in MODES}
                for m in MODES:
                    for b in base: Zs.append(tg[m]); Ps.append(P[b]); tags.append((m, h, int(b)))
            res = decode(Ps, C1, torch.tensor(np.array(Zs), dtype=torch.float32))
            for (m, h, b), t in zip(tags, res):
                out.append(dict(layer=L, seed=sd, h=h, mode=m, base=b, base_ans=int(y[b]), top=int(t), anchor=int(t in A)))
        for m in MODES:
            o = [d for d in out if d["mode"] == m]
            ex = np.mean([d["top"] == d["h"] for d in o]); rc = np.mean([d["top"] // NF == d["h"] // NF for d in o])
            fc = np.mean([d["top"] % NF == d["h"] % NF for d in o]); an = np.mean([d["anchor"] for d in o])
            ba = np.mean([d["top"] == d["base_ans"] for d in o])
            pr(f"L{L} {m:9s} n {len(o):5d} exact {ex:.3f} root {rc:.3f} form {fc:.3f} out=anchor {an:.3f} out=base {ba:.3f}")
        json.dump(dict(layer=L, clean_acc=float(ok.mean()), rows=out, sel={str(k): v for k, v in sel.items()}, cls=cls),
                  open(f"{outdir}/s13_L{L}.json", "w"))
    pr(f"{time.strftime('%H:%M:%S', time.gmtime())} done")


if __name__ == "__main__":
    load()
    for i, lay in enumerate(model.model.layers):
        lay.register_forward_hook(lambda m, a, o, i=i: hook_fn(m, a, o) if HOOK.get("L") == i else o)
    if sys.argv[1] == "probe":
        rows, cls = task(); P = [tok(t).input_ids for t, _ in rows]
        C1 = [tok(c, add_special_tokens=False).input_ids for c in cls]; print("multi-token classes:", [c for c, i in zip(cls, C1) if len(i) != 1])
        C1 = [c[0] for c in C1]; y = np.array([l for _, l in rows]); pred = np.array(decode(P, C1))
        print(f"prompts {len(rows)} clean acc {(pred == y).mean():.3f}"); print(repr(rows[0][0][-120:]), "->", cls[rows[0][1]])
        for f in range(NF): print(FNAME[f], f"{(pred == y)[y % NF == f].mean():.3f}")
        bad = [(cls[a], cls[b]) for a, b in zip(y, pred) if a != b][:30]; print("errors:", bad)
    else:
        run([int(x) for x in sys.argv[2].split(",")], [int(x) for x in sys.argv[3].split(",")], sys.argv[4])
