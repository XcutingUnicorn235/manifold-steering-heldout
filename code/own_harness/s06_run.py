# 2026-12-11 S06 (today line 1): copy of review/useful7/u7_run.py with a 4-bit loader switch (U7_4BIT=1 or a bnb-4bit repo); protocol unchanged.
# 2026-12-11 useful7 (S01 clock 12h/24h, S03 pitch class, S04 weekdays zh/ja): held-out steering on cyclic concepts,
# own-hook re-implementation of the v3 App A protocol (internal notes, not included). Llama-3.1-8B, last prompt token.
# Usage: python u7_run.py probe <task...>            clean accuracy only (no steering, no activations)
#        python u7_run.py run <task> <layers> <seeds|loo> <outdir>
# Protocol: class centroids = mean last-token activation over correctly answered prompts of that class; anchors-only PCA-64
# (fitted on the anchor classes' samples); intervention h' = h + U^T (z - U (h - mu)) at the last prompt position of layer L
# (out-of-subspace part kept); charts fitted on anchor centroids in PCA coords; readout = restricted greedy decode over the class
# strings (top-1 class); exact = top-1 is the held-out class. Base prompts: fixed pool of 20 correct prompts (rng 0), first 16
# whose answer differs from the held-out class (and, clock12, from its hour mod 12) are used per cell.
import sys, json, math, random, os, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from scipy.interpolate import CubicSpline

MID = os.environ.get("U7_MODEL", "unsloth/Meta-Llama-3.1-8B")
NL = "\n"


# ------------------------------------------------------------------ tasks (cyclic, N classes, class index = cyclic position)
def h12(h):
    return f"{(h - 1) % 12 + 1} {'AM' if h < 12 else 'PM'}" if h % 12 else f"12 {'AM' if h < 12 else 'PM'}"


def task_clock(fmt):  # pilot_spherical/geom.py clock_task (the prompts behind the 24 -> 12 fold observation)
    if fmt == "12":
        show = h12
        shots = "Q: What time is it 3 hours after 10 AM?" + NL + "A: 1 PM" + NL + \
                "Q: What time is it 5 hours after 9 PM?" + NL + "A: 2 AM" + NL + \
                "Q: What time is it 2 hours after 4 AM?" + NL + "A: 6 AM" + NL
    else:
        show = lambda h: f"{h:02d}:00"
        shots = "Q: What time is it 3 hours after 10:00?" + NL + "A: 13:00" + NL + \
                "Q: What time is it 5 hours after 21:00?" + NL + "A: 02:00" + NL + \
                "Q: What time is it 2 hours after 04:00?" + NL + "A: 06:00" + NL
    tpls = ["What time is it {n} hours after {t}?", "If it is {t} now, what time will it be in {n} hours?",
            "Add {n} hours to {t}. What time is it?"]
    rows = []
    for s in range(24):
        for n in range(1, 7):
            for tp in tpls:
                rows.append((shots + "Q: " + tp.format(n=n, t=show(s)) + NL + "A: ", (s + n) % 24))
    return rows, [show(h) for h in range(24)]


NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def task_notes(v):
    rows = []
    if v in ("A", "D"):  # A: geom.py original (interval names, 3 shots); D: same questions, 10 shots (amendment S03-A)
        shots = "Q: What note is a perfect fifth above D?" + NL + "A: A" + NL + "Q: What note is a major third above E?" + NL + \
                "A: G#" + NL + "Q: What note is a semitone above B?" + NL + "A: C" + NL
        ints = [("a semitone", 1), ("a whole tone", 2), ("a minor third", 3), ("a major third", 4), ("a perfect fourth", 5),
                ("a perfect fifth", 7)]
        if v == "D":
            sh = [("a perfect fifth", "D"), ("a major third", "E"), ("a semitone", "B"), ("a whole tone", "F#"), ("a minor third", "A"),
                  ("a perfect fourth", "C#"), ("a semitone", "G"), ("a major third", "A#"), ("a perfect fifth", "F"), ("a whole tone", "D#")]
            K = dict(ints)
            shots = "".join(f"Q: What note is {nm} above {s0}?" + NL + f"A: {NOTES[(NOTES.index(s0) + K[nm]) % 12]}" + NL for nm, s0 in sh)
        for si, s in enumerate(NOTES):
            for nm, k in ints:
                for tp in ["What note is {i} above {s}?", "Which note lies {i} above {s}?"]:
                    rows.append((shots + "Q: " + tp.format(i=nm, s=s) + NL + "A:", (si + k) % 12))
    else:  # B: semitone counts as digits, 6 shots; C: B + the chromatic scale stated once
        sh = [(2, 3), (9, 4), (11, 1), (5, 7), (7, 5), (0, 10)]
        pre = ("The twelve notes in order are C, C#, D, D#, E, F, F#, G, G#, A, A#, B, and then C again." + NL + NL) if v == "C" else ""
        shots = pre + "".join(f"Q: What note is {n} semitones above {NOTES[s]}?" + NL + f"A: {NOTES[(s + n) % 12]}" + NL for s, n in sh)
        for si, s in enumerate(NOTES):
            for n in range(1, 12):
                rows.append((shots + f"Q: What note is {n} semitones above {s}?" + NL + "A:", (si + n) % 12))
    return rows, [" " + x + NL for x in NOTES]


EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ZH = ["一", "二", "三", "四", "五", "六", "日"]
JA = ["月", "火", "水", "木", "金", "土", "日"]
WEN = ["one", "two", "three", "four", "five", "six"]
WZH = ["一", "两", "三", "四", "五", "六"]


def task_weekdays(lang):
    rows = []
    sh = [(0, 2), (4, 3), (6, 1)]
    if lang == "en":
        tp = ["What day is {n} days after {d}?", "If today is {d}, what day will it be in {n} days?", "{n} days after {d} is which day?"]
        f = lambda d, n, i: "Q: " + tp[i].format(n=WEN[n - 1], d=EN[d]) + NL + "A:"
        shots = "".join(f(d, n, 0) + " " + EN[(d + n) % 7] + NL for d, n in sh)
        cls = [" " + x for x in EN]
    elif lang == "zh":
        tp = ["星期{d}之后{n}天是星期几？", "如果今天是星期{d}，{n}天后是星期几？", "从星期{d}往后数{n}天，是星期几？"]
        f = lambda d, n, i: "问：" + tp[i].format(n=WZH[n - 1], d=ZH[d]) + NL + "答：星期"
        shots = "".join(f(d, n, 0) + ZH[(d + n) % 7] + NL for d, n in sh)
        cls = [x + NL for x in ZH]
    else:
        tp = ["{d}曜日の{n}日後は何曜日ですか？", "今日が{d}曜日なら、{n}日後は何曜日ですか？", "{d}曜日から{n}日たつと何曜日ですか？"]
        f = lambda d, n, i: "質問：" + tp[i].format(n=n, d=JA[d]) + NL + "答え："
        shots = "".join(f(d, n, 0) + JA[(d + n) % 7] + "曜日" + NL for d, n in sh)
        cls = [x + "曜日" + NL for x in JA]
    for d in range(7):
        for n in range(1, 7):
            for i in range(3):
                rows.append((shots + f(d, n, i), (d + n) % 7))
    return rows, cls


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def task_months():  # causalab months preset (fidelity anchor vs App A fx4)
    rows = [(f"Q: What month is {WEN[n - 1] if n <= 6 else 'seven'} months after {MONTHS[e]}?" + NL + "A:", (e + n) % 12)
            for e in range(12) for n in range(1, 8)]
    return rows, [" " + m for m in MONTHS]


def get_task(name):
    if name == "months": return task_months()
    if name in ("clock12", "clock24"): return task_clock(name[5:])
    if name.startswith("notes"): return task_notes(name[5:])
    if name.startswith("wd_"): return task_weekdays(name[3:])
    raise ValueError(name)


# ------------------------------------------------------------------ model, hook, restricted greedy decode
tok = model = None
HOOK = {"on": False}


def load():
    global tok, model
    tok = AutoTokenizer.from_pretrained(MID); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    if os.environ.get("U7_4BIT") == "1" and "bnb-4bit" not in MID:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(MID, quantization_config=q, torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
    else:  # bf16, or a pre-quantized bnb-4bit repo (its own quantization_config)
        model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
    print("loaded", MID, "4bit" if (os.environ.get("U7_4BIT") == "1" or "bnb-4bit" in MID) else "bf16",
          f"layers {len(model.model.layers)}", f"mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)


def hook_fn(mod, inp, out):
    if not HOOK["on"]: return out
    h = out[0] if isinstance(out, tuple) else out
    pos, Z = HOOK["pos"], HOOK["z"]  # pos: (B,) positions; Z: (B, k) targets in PCA coords (float32)
    U, mu = HOOK["U"], HOOK["mu"]
    b = torch.arange(h.shape[0], device=h.device)
    x = h[b, pos].float()
    x = x + (Z - (x - mu) @ U.T) @ U
    h = h.clone(); h[b, pos] = x.to(h.dtype)
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


def decode(prompts, cls_ids, Z=None, layer=None, bs=48):
    """prompts: list of token-id lists; cls_ids: list of class token-id lists. Z: None or (B, k) tensor. Returns top-1 class."""
    B = len(prompts); pref = [[] for _ in range(B)]; cand = [list(range(len(cls_ids))) for _ in range(B)]
    res = [None] * B
    while True:
        need = []
        for r in range(B):
            if res[r] is not None: continue
            while len(cand[r]) > 1 and len({cls_ids[c][len(pref[r])] for c in cand[r]}) == 1:  # forced token
                pref[r].append(cls_ids[cand[r][0]][len(pref[r])])
            if len(cand[r]) == 1: res[r] = cand[r][0]; continue
            need.append(r)
        if not need: return res
        for i in range(0, len(need), bs):
            rr = need[i:i + bs]; seqs = [prompts[r] + pref[r] for r in rr]; L = max(map(len, seqs))
            ids = torch.full((len(rr), L), tok.pad_token_id); am = torch.zeros((len(rr), L), dtype=torch.long)
            for j, s in enumerate(seqs): ids[j, L - len(s):] = torch.tensor(s); am[j, L - len(s):] = 1
            if Z is not None:
                HOOK.update(on=True, pos=torch.tensor([L - 1 - len(pref[r]) for r in rr], device="cuda"), z=Z[rr].cuda())
            with torch.no_grad():
                lg = model(input_ids=ids.cuda(), attention_mask=am.cuda()).logits[:, -1].float().cpu()
            HOOK["on"] = False
            for j, r in enumerate(rr):
                nxt = sorted({cls_ids[c][len(pref[r])] for c in cand[r]})
                t = nxt[int(lg[j, nxt].argmax())]
                cand[r] = [c for c in cand[r] if cls_ids[c][len(pref[r])] == t]; pref[r].append(t)


def encode(rows, cls):
    P = [tok(t).input_ids for t, _ in rows]  # with BOS
    C = [tok(c, add_special_tokens=False).input_ids for c in cls]
    return P, C


def clean(name):
    rows, cls = get_task(name); P, C = encode(rows, cls)
    pred = decode(P, C); y = [l for _, l in rows]
    return rows, cls, P, C, np.array(pred), np.array(y)


# ------------------------------------------------------------------ charts (in PCA coords, cyclic index 0..N-1)
GRID = [round(2.0 + 0.05 * i, 2) for i in range(561)] + [40.0, 48.0, 60.0]
WRONG = [7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0, 31.0, 37.0, 41.0]


def fourier(v, per):
    cols = [np.ones_like(v)]
    for T in per: cols += [np.cos(2 * np.pi * v / T), np.sin(2 * np.pi * v / T)]
    return np.stack(cols, 1)


def hats(v, N, S):  # cyclic piecewise-linear hats, knots every S on the N-cycle
    K = np.arange(0, N, S)
    d = (v[:, None] - K[None]) % N; d = np.minimum(d, N - d)
    return np.clip(1 - d / S, 0, None)


def basis(v, N, S, per):
    B = fourier(v, per)
    return B if S is None else np.concatenate([hats(v, N, S), B[:, 1:]], 1)


def cv_fit(v, Y, N, S, per, want_cv=True):
    B = basis(v, N, S, per); G = B.T @ B; lam = 1e-3 * np.trace(G) / G.shape[0]; P = 1e-6 * lam * np.eye(G.shape[0])
    if S is not None:
        nk = len(np.arange(0, N, S)); D = np.zeros((nk, G.shape[0]))
        for i in range(nk): D[i, i], D[i, (i + 1) % nk], D[i, (i + 2) % nk] = 1, -2, 1
        P = P + lam * D.T @ D
    Mi = np.linalg.solve(G + P, B.T); W = Mi @ Y
    if not want_cv: return W
    H = B @ Mi; R = Y - H @ Y; e = R / np.clip(1 - np.diag(H), 1e-9, None)[:, None]
    return float((e ** 2).sum())


def select(v, Y, N, Ss, grid, cap=8):
    best = None
    for S in Ss:
        chosen = []; cur = cv_fit(v, Y, N, S, []); trail = [f"S={S} none {cur:.2f}"]
        while len(chosen) < cap:
            sc = {T: cv_fit(v, Y, N, S, chosen + [T]) for T in grid if all(abs(T - c) > 0.01 for c in chosen)}
            T = min(sc, key=sc.get)
            if sc[T] > 0.98 * cur: break
            chosen.append(T); cur = sc[T]; trail.append(f"+{T} {cur:.2f}")
        if best is None or cur < best[0]: best = (cur, S, chosen, trail)
    return best


def wrong_periods(N, k):
    div = [N / j for j in range(1, 7)]
    ok = [T for T in WRONG if all(abs(T - d) > 0.1 * d for d in div)]
    return ok[:max(k, 1)]


# ------------------------------------------------------------------ run
def run(name, layers, spec, outdir):
    os.makedirs(outdir, exist_ok=True)
    rows, cls, P, C, pred, y = clean(name); N = len(cls)
    acc = float((pred == y).mean()); ok = pred == y
    log = open(f"{outdir}/{name}_log.txt", "a")
    pr = lambda *a: (print(*a, flush=True), print(*a, file=log, flush=True))
    pr(f"{time.strftime('%H:%M:%S', time.gmtime())} task {name} N {N} prompts {len(rows)} clean acc {acc:.3f}")
    if name == "clock12": pr(f"  clean hour-mod-12 acc {float((pred % 12 == y % 12).mean()):.3f}")
    # activations at all requested layers
    acts = {L: [] for L in layers}
    for i in range(0, len(P), 32):
        seqs = P[i:i + 32]; Lm = max(map(len, seqs))
        ids = torch.full((len(seqs), Lm), tok.pad_token_id); am = torch.zeros_like(ids)
        for j, s in enumerate(seqs): ids[j, Lm - len(s):] = torch.tensor(s); am[j, Lm - len(s):] = 1
        with torch.no_grad():
            hs = model(input_ids=ids.cuda(), attention_mask=am.cuda(), output_hidden_states=True).hidden_states
        for L in layers: acts[L].append(hs[L + 1][:, -1].float().cpu())
    acts = {L: torch.cat(v).numpy().astype(np.float64) for L, v in acts.items()}
    rng0 = np.random.default_rng(0); cor = np.where(ok)[0]
    pool = list(rng0.choice(cor, size=min(20, len(cor)), replace=False))
    # cells
    if spec == "loo":
        cells = [("loo", h, sorted(set(range(N)) - {h})) for h in range(N)]
    elif isinstance(spec, tuple):  # ("fx4", seeds): App A anchor rule, endpoints + random half of interior, no wrap
        cells = []
        for sd in spec[1]:
            r = random.Random(sd); i = list(range(1, N - 1)); r.shuffle(i); A = sorted([0, N - 1] + i[:(N - 2) // 2])
            for h in range(1, N - 1):
                if h not in A and h - 1 in A and h + 1 in A: cells.append((sd, h, A))
    else:
        cells = []
        for sd in spec:
            r = random.Random(sd); idx = list(range(N)); r.shuffle(idx); A = sorted(idx[:N // 2])
            for h in range(N):
                if h not in A and (h - 1) % N in A and (h + 1) % N in A: cells.append((sd, h, A))
    pr(f"  cells {len(cells)}")
    d24 = None
    for L in layers:
        HOOK["L"] = L; X = acts[L]
        cent_all = np.stack([X[(y == c) & ok].mean(0) if ((y == c) & ok).any() else X[y == c].mean(0) for c in range(N)])
        # ring check (all-class centroids, Spearman with cyclic distance hypotheses)
        from scipy.stats import spearmanr
        D = np.linalg.norm(cent_all[:, None] - cent_all[None], axis=-1); iu = np.triu_indices(N, 1)
        hyp = {}
        i_ = np.arange(N); dN = np.abs(i_[:, None] - i_[None]); hyp[f"{N}-cycle"] = np.minimum(dN, N - dN)
        if N == 24:
            m = i_ % 12; d = np.abs(m[:, None] - m[None]); hyp["12-cycle(AM=PM)"] = np.minimum(d, 12 - d)
            hyp["AM/PM"] = ((i_[:, None] >= 12) != (i_[None] >= 12)).astype(float)
        if N == 12:
            fp = np.empty(12, int); fp[(np.arange(12) * 7) % 12] = np.arange(12)
            d = np.abs(fp[:, None] - fp[None]); hyp["fifths"] = np.minimum(d, 12 - d)
        pr(f"L{L} RSA " + " ".join(f"{k} {spearmanr(D[iu], v[iu])[0]:.3f}" for k, v in hyp.items()))
        out = []; selcache = {}
        modes = ["chord", "spline", "cyc8", "chats", "cwrong", "cent"] + (["opp"] if N == 24 else [])
        for (sd, h, A) in cells:
            key = (sd, tuple(A))
            if key not in selcache:
                msk = np.isin(y, A) & ok
                mu = X[msk].mean(0); U = np.linalg.svd(X[msk] - mu, full_matrices=False)[2][:64]
                Yc = np.stack([(X[(y == a) & ok].mean(0) if ((y == a) & ok).any() else X[y == a].mean(0)) for a in A]) - mu
                Ya = Yc @ U.T; v = np.array(A, float)
                s1 = select(v, Ya, N, [None], GRID)
                Ss = [S for S in (3, 4, 6, 8, 12) if N % S == 0 and N / S <= len(A) - 2] or [None]
                s2 = select(v, Ya, N, Ss, GRID)
                pr(f"  L{L} seed {sd} anchors {A} cyc8 periods {s1[2]} | chats S={s2[1]} periods {s2[2]}")
                Wc = cv_fit(v, Ya, N, None, s1[2], False); Wh = cv_fit(v, Ya, N, s2[1], s2[2], False)
                Ww = cv_fit(v, Ya, N, None, wrong_periods(N, len(s1[2])), False)
                xs = np.concatenate([v, [v[0] + N]]); ys = np.concatenate([Ya, Ya[:1]])
                sp = CubicSpline(xs, ys, bc_type="periodic")
                selcache[key] = dict(mu=mu, U=U, Ya=Ya, v=v, s1=s1, s2=s2, Wc=Wc, Wh=Wh, Ww=Ww, ww=wrong_periods(N, len(s1[2])), sp=sp)
            S_ = selcache[key]; mu, U = S_["mu"], S_["U"]
            hv = np.array([float(h)])
            ia = list(A).index((h - 1) % N); ib = list(A).index((h + 1) % N)
            hc = lambda c: (X[(y == c) & ok].mean(0) if ((y == c) & ok).any() else X[y == c].mean(0))
            tgt = {"chord": (S_["Ya"][ia] + S_["Ya"][ib]) / 2,
                   "spline": S_["sp"](h if h > S_["v"][0] else h + N),
                   "cyc8": (fourier(hv, S_["s1"][2]) @ S_["Wc"])[0],
                   "chats": (basis(hv, N, S_["s2"][1], S_["s2"][2]) @ S_["Wh"])[0],
                   "cwrong": (fourier(hv, S_["ww"]) @ S_["Ww"])[0],
                   "cent": (hc(h) - mu) @ U.T}
            if N == 24: tgt["opp"] = (hc((h + 12) % 24) - mu) @ U.T
            base = [b for b in pool if y[b] != h and not (N == 24 and y[b] % 12 == h % 12)][:16]
            HOOK.update(U=torch.tensor(U, dtype=torch.float32, device="cuda"), mu=torch.tensor(mu, dtype=torch.float32, device="cuda"))
            Zs = []; Ps = []; tags = []
            for m in modes:
                for b in base: Zs.append(tgt[m]); Ps.append(P[b]); tags.append((m, int(b)))
            res = decode(Ps, C, torch.tensor(np.array(Zs), dtype=torch.float32), L)
            for (m, b), r in zip(tags, res):
                out.append(dict(layer=L, seed=sd, h=h, mode=m, base=b, base_ans=int(y[b]), top=int(r),
                                left=(h - 1) % N, right=(h + 1) % N))
        for m in modes:
            o = [d for d in out if d["mode"] == m]
            ex = np.mean([d["top"] == d["h"] for d in o]); sn = np.mean([d["top"] in (d["left"], d["right"]) for d in o])
            ex12 = np.mean([d["top"] % 12 == d["h"] % 12 for d in o]) if N == 24 else float("nan")
            pr(f"L{L} {m:7s} n {len(o):4d} exact {ex:.3f} snap {sn:.3f}" + (f" hour-mod-12 {ex12:.3f}" if N == 24 else ""))
        json.dump(dict(task=name, layer=L, clean_acc=acc, N=N, cells=[(str(a), b, c) for a, b, c in cells], rows=out,
                       sel={f"{k[0]}|{list(k[1])}": dict(cyc8=v["s1"][2], chats_S=v["s2"][1], chats=v["s2"][2]) for k, v in selcache.items()}),
                  open(f"{outdir}/{name}_L{L}.json", "w"))
    pr(f"{time.strftime('%H:%M:%S', time.gmtime())} done {name}")


if __name__ == "__main__":
    load()
    model.model.layers  # noqa
    for i, lay in enumerate(model.model.layers): lay.register_forward_hook(lambda m, a, o, i=i: hook_fn(m, a, o) if HOOK.get("L") == i else o)
    if sys.argv[1] == "probe":
        for t in sys.argv[2:]:
            rows, cls, P, C, pred, y = clean(t)
            print(f"{t:10s} N {len(cls)} prompts {len(rows)} clean acc {(pred == y).mean():.3f}" +
                  (f" hour-mod-12 {(pred % 12 == y % 12).mean():.3f}" if t == "clock12" else ""), flush=True)
            print(repr(rows[0][0][-160:]), "->", repr(cls[rows[0][1]]), flush=True)
    else:
        name, layers, spec, outdir = sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4], sys.argv[5]
        spec = "loo" if spec == "loo" else (("fx4", [int(x) for x in spec[4:].split(",")]) if spec.startswith("fx4:") else [int(x) for x in spec.split(",")])
        run(name, layers, spec, outdir)
