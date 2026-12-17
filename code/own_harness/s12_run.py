# 2026-12-11 S12: S13 protocol (review/today_line1/s13/s13_run.py) on three other non-numeric compositional concepts, Llama-3.1-8B.
# Concepts (rows x columns): country x attribute (capital / language / currency), word x language (French / German / Spanish /
# Italian translation), adjective x degree (base / comparative / superlative). Same hook, restricted decode (top-1 among the class
# FIRST tokens; first tokens must be distinct), anchors-only PCA-64, charts fitted on anchor cells only, structure chosen by
# leave-one-anchor-out CV among candidates incl. capacity-matched fakes, label-free LOAO check, true-centroid gate.
# Pre-registered stimulus filter (internal notes, not included) S12): (1) drop rows whose answers' first tokens collide with an
# earlier kept class or with each other; (2) clean decode; drop rows with any cell below .5 clean accuracy; re-decode once.
# Usage: python s12_run.py probe <concept>
#        python s12_run.py run <concept> <layers> <seeds> <outdir>
import sys, json, os, time, random
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from scipy.interpolate import CubicSpline

MID = os.environ.get("S13_MODEL", "unsloth/Meta-Llama-3.1-8B")
NL = "\n"

# ------------------------------------------------------------------ concepts
COUNTRY = [("Japan", "Tokyo", "Japanese", "yen"), ("China", "Beijing", "Chinese", "yuan"), ("Russia", "Moscow", "Russian", "ruble"),
           ("South Korea", "Seoul", "Korean", "won"), ("Poland", "Warsaw", "Polish", "zloty"), ("Turkey", "Ankara", "Turkish", "lira"),
           ("Sweden", "Stockholm", "Swedish", "krona"), ("Hungary", "Budapest", "Hungarian", "forint"),
           ("Thailand", "Bangkok", "Thai", "baht"), ("Vietnam", "Hanoi", "Vietnamese", "dong"), ("Brazil", "Brasilia", "Portuguese", "real"),
           ("India", "New Delhi", "Hindi", "rupee"), ("Israel", "Jerusalem", "Hebrew", "shekel"), ("the Czech Republic", "Prague", "Czech", "koruna"),
           ("Egypt", "Cairo", "Arabic", "pound"), ("Greece", "Athens", "Greek", "euro"), ("Mexico", "Mexico City", "Spanish", "peso"),
           ("Kenya", "Nairobi", "Swahili", "shilling"), ("Bangladesh", "Dhaka", "Bengali", "taka"), ("Malaysia", "Kuala Lumpur", "Malay", "ringgit")]
C_TPL = [['Q: What is the capital of {c}?', 'Q: Name the capital city of {c}.', 'Q: Which city is the capital of {c}?'],
         ['Q: What is the official language of {c}?', 'Q: Which language is mainly spoken in {c}?', 'Q: People in {c} mostly speak which language?'],
         ['Q: What is the currency of {c}?', 'Q: Which currency is used in {c}?', 'Q: What money do people use in {c}?']]
C_SHOTS = ['Q: What is the capital of Germany?' + NL + 'A: Berlin' + NL + 'Q: What is the official language of Italy?' + NL + 'A: Italian' + NL +
           'Q: What is the currency of the United States?' + NL + 'A: dollar' + NL,
           'Q: Which currency is used in Switzerland?' + NL + 'A: franc' + NL + 'Q: Name the capital city of Australia.' + NL + 'A: Canberra' + NL +
           'Q: Which language is mainly spoken in Germany?' + NL + 'A: German' + NL,
           'Q: People in France mostly speak which language?' + NL + 'A: French' + NL + 'Q: What money do people use in Australia?' + NL +
           'A: dollar' + NL + 'Q: Which city is the capital of Canada?' + NL + 'A: Ottawa' + NL]

WORDS = [("dog", "chien", "Hund", "perro", "cane"), ("water", "eau", "Wasser", "agua", "acqua"), ("tree", "arbre", "Baum", "árbol", "albero"),
         ("red", "rouge", "rot", "rojo", "rosso"), ("horse", "cheval", "Pferd", "caballo", "cavallo"), ("apple", "pomme", "Apfel", "manzana", "mela"),
         ("church", "église", "Kirche", "iglesia", "chiesa"), ("milk", "lait", "Milch", "leche", "latte"), ("black", "noir", "schwarz", "negro", "nero"),
         ("night", "nuit", "Nacht", "noche", "notte"), ("head", "tête", "Kopf", "cabeza", "testa"), ("fish", "poisson", "Fisch", "pez", "pesce"),
         ("bird", "oiseau", "Vogel", "pájaro", "uccello"), ("flower", "fleur", "Blume", "flor", "fiore"), ("day", "jour", "Tag", "día", "giorno"),
         ("egg", "oeuf", "Ei", "huevo", "uovo"), ("woman", "femme", "Frau", "mujer", "donna"), ("man", "homme", "Mann", "hombre", "uomo"),
         ("school", "école", "Schule", "escuela", "scuola"), ("key", "clé", "Schlüssel", "llave", "chiave")]
LANGS = ["French", "German", "Spanish", "Italian"]
W_TPL = ['Q: What is the {L} word for "{s}"?', 'Q: Translate "{s}" into {L}.', 'Q: How do you say "{s}" in {L}?']
W_SHOTS = ('Q: What is the French word for "cat"?' + NL + 'A: chat' + NL + 'Q: What is the German word for "libro"?' + NL + 'A: Buch' + NL +
           'Q: What is the Spanish word for "Haus"?' + NL + 'A: casa' + NL + 'Q: What is the Italian word for "moon"?' + NL + 'A: luna' + NL)

ADJ = [("good", "better", "best"), ("bad", "worse", "worst"), ("big", "bigger", "biggest"), ("hot", "hotter", "hottest"),
       ("happy", "happier", "happiest"), ("easy", "easier", "easiest"), ("large", "larger", "largest"), ("tall", "taller", "tallest"),
       ("small", "smaller", "smallest"), ("fast", "faster", "fastest"), ("old", "older", "oldest"), ("young", "younger", "youngest"),
       ("cold", "colder", "coldest"), ("long", "longer", "longest"), ("strong", "stronger", "strongest"), ("hard", "harder", "hardest"),
       ("dark", "darker", "darkest"), ("rich", "richer", "richest"), ("deep", "deeper", "deepest"), ("slow", "slower", "slowest")]
A_FN = ["base form", "comparative", "superlative"]
A_TPL = ['Q: What is the {F} of "{s}"?', 'Q: Give the {F} of the adjective "{s}".', 'Q: Write "{s}" in the {F}.',
         'Q: What is the {F} form of "{s}"?']
A_SHOTS = ('Q: What is the comparative of "wide"?' + NL + 'A: wider' + NL + 'Q: What is the superlative of "thinner"?' + NL + 'A: thinnest' + NL +
           'Q: What is the base form of "brightest"?' + NL + 'A: bright' + NL + 'Q: What is the comparative of "cleanest"?' + NL + 'A: cleaner' + NL)


def concept(name):
    """returns row names, col names, answers[r][c], prompts[r][c] (list of strings)"""
    if name == "country":
        rn = [x[0] for x in COUNTRY]; cn = ["capital", "language", "currency"]
        ans = [list(x[1:]) for x in COUNTRY]
        pr = [[[sh + tp.format(c=x[0]) + NL + "A:" for sh in C_SHOTS for tp in C_TPL[a]] for a in range(3)] for x in COUNTRY]
    elif name == "translate":
        rn = [x[0] for x in WORDS]; cn = LANGS; ans = [list(x[1:]) for x in WORDS]
        pr = [[[W_SHOTS + tp.format(L=LANGS[l], s=src) + NL + "A:" for src in [x[0]] + [x[1 + g] for g in range(4) if g != l] for tp in W_TPL]
               for l in range(4)] for x in WORDS]
    elif name == "adjective":
        rn = [x[0] for x in ADJ]; cn = ["base", "comparative", "superlative"]; ans = [list(x) for x in ADJ]
        pr = [[[A_SHOTS + tp.format(F=A_FN[f], s=x[g]) + NL + "A:" for g in range(3) if g != f for tp in A_TPL] for f in range(3)] for x in ADJ]
    return rn, cn, ans, pr


tok = model = None
HOOK = {"on": False}
NR = NF = N = None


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


def build(name, log=print):
    """pre-registered stimulus filter; returns kept row names, col names, class strings, rows=(token ids, cell), C1"""
    global NR, NF, N
    rn, cn, ans, pr = concept(name); NF = len(cn)
    seen = set(); keep = []
    for r in range(len(rn)):
        ft = [tok(" " + a, add_special_tokens=False).input_ids[0] for a in ans[r]]
        if len(set(ft)) == NF and not (set(ft) & seen): keep.append(r); seen |= set(ft)
        else: log(f"  filter1 drop {rn[r]} (first-token collision) {[tok.decode([t]) for t in ft]}")

    def mk(kp):
        rows = [(tok(p).input_ids, i * NF + f) for i, r in enumerate(kp) for f in range(NF) for p in pr[r][f]]
        cls = [" " + ans[r][f] for r in kp for f in range(NF)]
        C1 = [tok(c, add_special_tokens=False).input_ids[0] for c in cls]
        return rows, cls, C1
    rows, cls, C1 = mk(keep); y = np.array([c for _, c in rows]); pred = np.array(decode([p for p, _ in rows], C1))
    log(f"  filter2 pass-1 clean acc {np.mean(pred == y):.3f} on {len(keep)} rows")
    keep2 = []
    for i, r in enumerate(keep):
        accs = [np.mean(pred[y == i * NF + f] == i * NF + f) for f in range(NF)]
        if min(accs) >= .5: keep2.append(r)
        else: log(f"  filter2 drop {rn[r]} cell accs {[round(a, 2) for a in accs]}")
    rows, cls, C1 = mk(keep2); NR = len(keep2); N = NR * NF
    log(f"  kept {NR} rows x {NF} cols = {N} cells; multi-token classes {sum(len(tok(c, add_special_tokens=False).input_ids) > 1 for c in cls)}")
    return [rn[r] for r in keep2], cn, cls, rows, C1


rof = lambda c: (c // NF, c % NF)


def onehot(lbl, K):
    M = np.zeros((len(lbl), K)); M[np.arange(len(lbl)), lbl] = 1; return M


LAMS = [1e-3, 1e-2, 1e-1, 1, 10, 100]


def make_struct(seed):
    rg = np.random.default_rng(1000 + seed)
    fakeC = rg.integers(0, NF, N); fakeR = rg.permutation(np.arange(N) % NR)
    cells = np.arange(N); r, f = cells // NF, cells % NF
    return {"none": [], "row": [(r, NR)], "col": [(f, NF)], "rc": [(r, NR), (f, NF)],
            "fakecol": [(r, NR), (fakeC, NF)], "fakerow": [(fakeR, NR), (f, NF)], "fakeboth": [(fakeR, NR), (fakeC, NF)]}


def Xof(parts, cells):
    cells = np.asarray(cells, int)
    if not parts: return np.zeros((len(cells), 0))
    return np.concatenate([onehot(l[cells], K) for l, K in parts], 1)


def _X1(parts, cells):
    X = Xof(parts, cells); return np.concatenate([np.ones((len(X), 1)), X], 1)


def loo_err(X1, Y, lam):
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


def order_idx(c, kind):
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


FACT = ("row", "col", "rc", "fakecol", "fakerow", "fakeboth")


def chart_fns(A, Ya, S, auto_key):
    F = {"spline_rm": fit_spline(A, Ya, "rm"), "spline_cm": fit_spline(A, Ya, "cm"),
         "chord_rm": fit_chord(A, Ya, "rm"), "chord_cm": fit_chord(A, Ya, "cm"), "gp2d": fit_gp(A, Ya)}
    for k in FACT: F[k] = fit_factor(S[k], A, Ya)[1]
    F["auto"] = F[auto_key] if auto_key in F else fit_factor(S[auto_key], A, Ya)[1]
    return F


def loao(A, Ya, S, auto_key):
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


def run(name, layers, seeds, outdir):
    os.makedirs(outdir, exist_ok=True)
    log = open(f"{outdir}/s12_{name}_log.txt", "a")
    pr = lambda *a: (print(*a, flush=True), print(*a, file=log, flush=True))
    pr(f"{time.strftime('%H:%M:%S', time.gmtime())} concept {name}")
    rnames, cnames, cls, rows, C1 = build(name, pr)
    P = [p for p, _ in rows]; y = np.array([c for _, c in rows]); pred = np.array(decode(P, C1)); ok = pred == y
    pr(f"{time.strftime('%H:%M:%S', time.gmtime())} {name} N {N} prompts {len(rows)} clean acc {ok.mean():.3f} "
       f"row-correct {np.mean(pred // NF == y // NF):.3f} col-correct {np.mean(pred % NF == y % NF):.3f}")
    pr("  per-col clean acc " + " ".join(f"{cnames[f]} {ok[y % NF == f].mean():.3f}" for f in range(NF)))
    pr("  rows: " + ", ".join(rnames))
    acts = {L: [] for L in layers}
    for i in range(0, len(P), 32):
        seqs = P[i:i + 32]; Lm = max(map(len, seqs))
        ids = torch.full((len(seqs), Lm), tok.pad_token_id); am = torch.zeros_like(ids)
        for j, s in enumerate(seqs): ids[j, Lm - len(s):] = torch.tensor(s); am[j, Lm - len(s):] = 1
        with torch.no_grad(): hs = model(input_ids=ids.cuda(), attention_mask=am.cuda(), output_hidden_states=True).hidden_states
        for L in layers: acts[L].append(hs[L + 1][:, -1].float().cpu())
    acts = {L: torch.cat(v).numpy().astype(np.float64) for L, v in acts.items()}
    rng0 = np.random.default_rng(0); pool = list(rng0.permutation(np.where(ok)[0]))
    CANDS = ["none", "row", "col", "rc", "fakecol", "fakerow", "fakeboth"]
    MODES = ["cent", "auto", "rc", "row", "col", "fakecol", "fakerow", "fakeboth", "gp2d", "spline_rm", "spline_cm", "chord_rm", "chord_cm"]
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
            pr(f"{name} L{L} seed {sd} auto={auto_key} CV " + " ".join(f"{k} {v:.1f}" for k, v in sorted(cv.items(), key=lambda z: z[1])))
            pr(f"{name} L{L} seed {sd} LOAO " + " ".join(f"{k} {v:.2f}" for k, v in lo.items()))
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
            pr(f"{name} L{L} {m:9s} n {len(o):5d} exact {ex:.3f} row {rc:.3f} col {fc:.3f} out=anchor {an:.3f}")
        json.dump(dict(concept=name, layer=L, NR=NR, NF=NF, clean_acc=float(ok.mean()), rows=out, sel={str(k): v for k, v in sel.items()},
                       cls=cls, row_names=rnames, col_names=cnames), open(f"{outdir}/s12_{name}_L{L}.json", "w"))
    pr(f"{time.strftime('%H:%M:%S', time.gmtime())} {name} done")


if __name__ == "__main__":
    load()
    for i, lay in enumerate(model.model.layers):
        lay.register_forward_hook(lambda m, a, o, i=i: hook_fn(m, a, o) if HOOK.get("L") == i else o)
    if sys.argv[1] == "probe":
        rn, cn, cls, rows, C1 = build(sys.argv[2])
        y = np.array([c for _, c in rows]); pred = np.array(decode([p for p, _ in rows], C1))
        print(f"{sys.argv[2]}: prompts {len(rows)} clean acc {(pred == y).mean():.3f}")
        print(repr(tok.decode(rows[0][0])[-160:]), "->", cls[rows[0][1]])
        print("errors:", [(cls[a], cls[b]) for a, b in zip(y, pred) if a != b][:30])
    else:
        for name in sys.argv[2].split(","):
            run(name, [int(x) for x in sys.argv[3].split(",")], [int(x) for x in sys.argv[4].split(",")], sys.argv[5])
