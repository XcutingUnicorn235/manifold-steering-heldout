"""today line 1, batch t2: items I04, I20 (row C, sampling / aliasing law, GPU part), M03.
Pre-registration: (internal notes, not included) sections I04 / I20 / M03. Llama-3.1-8B (unsloth mirror) bf16, own hook.
Harness, chart code and hook = review/today_line1/t1_run.py (imported unchanged; = compute_r10 chart code + compute_g10 harness).

python t2_run.py i04 --out DIR     I04: chords between true centroids of two ages sharing a units digit; switch points (L28, L20)
python t2_run.py i20 --out DIR     I20-C: held-out exactness across 25 anchor designs (regular / random / jittered / coprime / greedy)
python t2_run.py m03 --out DIR     M03: eq_c / eq_r / eq_o transplant on 5 tasks (compute vs copy x range x operand format)
"""
import argparse, json, os, time, random, itertools
import numpy as np, torch
import t1_run as T
from scipy.interpolate import CubicSpline

VALS = T.VALS
TPL = T.TPL


def run_p(items, Z=None, wr=None, cap=None, bs=128):
    """Like t1_run.run, but returns probabilities (softmax over the FULL vocabulary) of the number tokens 0..199: (n, 200)."""
    out = []
    for i in range(0, len(items), bs):
        ch = items[i:i + bs]; Lm = max(len(s) for s, _ in ch)
        ids = torch.full((len(ch), Lm), T.tok.pad_token_id); am = torch.zeros_like(ids)
        for j, (s, _) in enumerate(ch): ids[j, Lm - len(s):] = torch.tensor(s); am[j, Lm - len(s):] = 1
        T.ST["pos"] = torch.tensor([Lm - 1 - o for _, o in ch], device="cuda"); T.ST["cap"] = cap
        if Z is not None:
            T.ST["write"] = dict(L=wr["L"], U=wr["U"], mu=wr["mu"], Z=torch.tensor(np.asarray(Z[i:i + bs]), dtype=torch.float32, device="cuda"))
        with torch.no_grad():
            lg = T.model(input_ids=ids.cuda(), attention_mask=am.cuda()).logits[:, -1].float()
        T.ST["write"] = None; T.ST["cap"] = None
        out.append(torch.softmax(lg, -1)[:, T.NUMTOK].cpu())
    return torch.cat(out).numpy()


def age_rows():
    return [dict(r=e + n, text=TPL.format(e=e, n=n)) for e in range(1, 100) for n in range(1, 11) if 10 <= e + n <= 100]


def collect(rows, layers):
    items = [(T.tok(r["text"]).input_ids, 0) for r in rows]
    T.CAPS.clear(); P = run_p(items, cap=set(layers)); H = {L: torch.cat(T.CAPS[L]).double().numpy() for L in layers}; T.CAPS.clear()
    return items, P.argmax(1), H


def save(obj, fn):
    json.dump(obj, open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn)


# ------------------------------------------------------------------ I04
def i04(a):
    layers = [28, 20]; rows = age_rows(); res_ = np.array([r["r"] for r in rows])
    items, pred, H = collect(rows, layers); acc = float((pred == res_).mean()); print(f"I04 clean {acc:.3f}", flush=True)
    rng = np.random.default_rng(0); ok = np.where(pred == res_)[0]; pool = [int(i) for i in rng.choice(ok, 64, replace=False)]
    out = dict(clean=acc, layers={}, nsteps=a.nsteps)
    pairs = []
    for u in range(10):
        vs = [v for v in VALS if v % 10 == u]
        for x, y in itertools.combinations(vs, 2):
            if y - x >= 40: pairs.append((x, y))
    print(f"I04 pairs {len(pairs)}", flush=True)
    ts = np.linspace(0, 1, a.nsteps)
    for L in layers:
        mu, U = T.pca_from(H[L], res_, VALS)                       # all-class PCA-64 (no held-out class here)
        Zall = (H[L] - mu) @ U.T; C = np.stack([Zall[res_ == v].mean(0) for v in VALS])
        Ut, mut = T.tens(mu, U); wr = dict(L=L, U=Ut, mu=mut)
        # gate: true centroid of every value
        zs, its, keys = [], [], []
        for k, v in enumerate(VALS):
            base = [b for b in pool if res_[b] != v][:16]
            for b in base: zs.append(C[k]); its.append(items[b]); keys.append(v)
        top = run_p(its, Z=np.stack(zs), wr=wr).argmax(1)
        cent = float(np.mean(top == np.array(keys))); print(f"I04 L{L} cent {cent:.3f}", flush=True)
        rec = dict(cent=cent, cent_by_v={str(v): float(np.mean(top[np.array(keys) == v] == v)) for v in VALS}, pairs={})
        zs, its, keys = [], [], []
        for (x, y) in pairs:
            u = x % 10; base = [b for b in pool if res_[b] % 10 != u][:16]
            for t in ts:
                z = (1 - t) * C[x - 10] + t * C[y - 10]
                for b in base: zs.append(z); its.append(items[b])
            keys.append((x, y, base))
        top = run_p(its, Z=np.stack(zs), wr=wr).argmax(1)
        k0 = 0
        for (x, y, base) in keys:
            n = len(ts) * len(base); tp = top[k0:k0 + n].reshape(len(ts), len(base)); k0 += n
            # parameter-free predictions from centroids: projection coordinate of each same-units class, nearest-centroid reader
            d = C[y - 10] - C[x - 10]; proj = {w: float((C[w - 10] - C[x - 10]) @ d / (d @ d)) for w in range(x, y + 1, 10)}
            nc = [VALS[int(np.argmin(np.linalg.norm(C - ((1 - t) * C[x - 10] + t * C[y - 10]), axis=1)))] for t in ts]
            rec["pairs"][f"{x}-{y}"] = dict(top=(tp + 0).tolist(), base_ans=[int(res_[b]) for b in base], proj=proj, nc=nc)
        print(f"I04 L{L} pairs done", flush=True)
        out["layers"][str(L)] = rec; save(out, os.path.join(a.out, "i04.json"))
    print("I04 DONE", flush=True)


# ------------------------------------------------------------------ I20 (row C)
def kappa_mat(A):
    """Design matrix on anchor values A (ages): hats with knot spacing 30 on [10, 100] (4 columns) + Z_10 Fourier basis
    (cos/sin at 10, 5, 10/3, 2.5; cos at 2) = 13 columns, each column normalised on A."""
    A = np.asarray(A, float); K = np.array([0, 30, 60, 90], float)
    cols = [T.hats(A - 10, K)]
    for P in (10, 5, 10 / 3, 2.5): cols += [np.cos(2 * np.pi * A / P)[:, None], np.sin(2 * np.pi * A / P)[:, None]]
    cols.append(np.cos(np.pi * A)[:, None]); B = np.concatenate(cols, 1)
    return B / np.clip(np.linalg.norm(B, axis=0, keepdims=True), 1e-12, None)


FULL_SMIN = None


def kappa(A):
    global FULL_SMIN
    if FULL_SMIN is None: FULL_SMIN = np.linalg.svd(kappa_mat(VALS), compute_uv=False).min()
    return float(np.linalg.svd(kappa_mat(A), compute_uv=False).min() / FULL_SMIN)


def greedy(m):
    A = [10, 100]; cand = [v for v in range(11, 100)]
    while len(A) < m:
        best = None
        for c in cand:
            if c in A: continue
            B = kappa_mat(A + [c]); s = np.linalg.slogdet(B.T @ B + 1e-6 * np.eye(B.shape[1]))[1]
            if best is None or s > best[0]: best = (s, c)
        A.append(best[1])
    return sorted(A)


def designs():
    D = {}
    for k in (2, 3, 4, 5, 7): D[f"reg{k}"] = sorted(set(list(range(10, 101, k)) + [100]))
    for m in (15, 20, 30, 46):
        for sd in (1, 2, 3):
            r = random.Random(1000 * m + sd); inner = r.sample(range(11, 100), m - 2); D[f"rand{m}_s{sd}"] = sorted([10, 100] + inner)
    for k in (3, 5):
        for sd in (1, 2):
            r = random.Random(77 * k + sd); A = [10, 100]
            for lo in range(10, 100, k):
                hi = min(lo + k - 1, 99); c = r.randint(max(lo, 11), hi) if hi >= max(lo, 11) else None
                if c is not None: A.append(c)
            D[f"jit{k}_s{sd}"] = sorted(set(A))
    D["cop3u7"] = sorted(set([10, 100] + [v for v in range(10, 101) if v % 3 == 0 or v % 7 == 0]))
    D["cop4u9"] = sorted(set([10, 100] + [v for v in range(10, 101) if v % 4 == 0 or v % 9 == 0]))
    for m in (15, 20): D[f"greedy{m}"] = greedy(m)
    return D


def lookup_fit(Aidx, Ca, m0, K, Avals):
    """CV knots + one-hot units digit (all 10 digits; an unseen digit gets coefficient ~0 through the tiny ridge)."""
    def B_(v_idx, v_val):
        oh = np.zeros((len(v_val), 10)); oh[np.arange(len(v_val)), np.asarray(v_val) % 10] = 1
        return np.concatenate([T.hats(np.asarray(v_idx, float), K), oh], 1)
    B = B_(Aidx, Avals); G, P_ = T.pen(B, len(K)); W = np.linalg.solve(G + P_, B.T @ (Ca - m0))
    return lambda vi, vv: m0 + B_([vi], [vv])[0] @ W


def i20(a):
    L = 28; rows = age_rows(); res_ = np.array([r["r"] for r in rows])
    items, pred, H = collect(rows, [L]); H = H[L]; acc = float((pred == res_).mean()); print(f"I20 clean {acc:.3f}", flush=True)
    rng = np.random.default_rng(0); ok = np.where(pred == res_)[0]; pool = [int(i) for i in rng.choice(ok, 32, replace=False)]
    D = designs(); out = dict(clean=acc, designs={})
    only = a.only.split(",") if a.only else None
    for name, Av in D.items():
        if only and name not in only: continue
        t0 = time.time()
        Aidx = [v - 10 for v in Av]; mu, U = T.pca_from(H, res_, Av)
        Zall = (H - mu) @ U.T; C = np.stack([Zall[res_ == v].mean(0) for v in VALS])
        A = np.array(Aidx, float); Ca = C[Aidx]; m0 = Ca.mean(0)
        sel = T.select(A, Ca - m0, 0.0, 90.0, T.GRID); S = sel[1]; K = T.knots(0.0, 90.0, S); per = list(sel[2])
        W = T.fitW(A, Ca - m0, K, per); look = lookup_fit(Aidx, Ca, m0, K, Av)
        tg = [v for v in range(11, 100) if v not in Av]
        Ut, mut = T.tens(mu, U); wr = dict(L=L, U=Ut, mu=mut)
        conds = ["cent", "auto8", "lookup", "chord"]
        zs, its, keys = [], [], []
        for v in tg:
            lo = max(x for x in Av if x < v); hi = min(x for x in Av if x > v); tt = (v - lo) / (hi - lo)
            zz = dict(cent=C[v - 10], auto8=m0 + T.basis(np.array([float(v - 10)]), K, per)[0] @ W, lookup=look(v - 10, v),
                      chord=(1 - tt) * C[lo - 10] + tt * C[hi - 10])
            base = [b for b in pool if res_[b] != v][:16]
            for c in conds:
                for b in base: zs.append(zz[c]); its.append(items[b]); keys.append((c, v))
        top = run_p(its, Z=np.stack(zs), wr=wr).argmax(1)
        cells = {}
        for (c, v), tp in zip(keys, top): cells.setdefault(c, {}).setdefault(str(v), []).append(int(tp))
        ex = {c: float(np.mean([np.mean(np.array(cells[c][str(v)]) == v) for v in tg])) for c in conds}
        anc_units = sorted(set(v % 10 for v in Av))
        out["designs"][name] = dict(anchors=Av, m=len(Av), kappa=kappa(Av), S=S, periods=per, anc_units=anc_units,
                                    targets=tg, exact=ex, cells=cells)
        print(f"I20 {name}: m {len(Av)} kappa {kappa(Av):.3f} S {S} per {[round(p, 2) for p in per]} | "
              + " ".join(f"{c} {ex[c]:.3f}" for c in conds) + f" ({time.time() - t0:.0f}s)", flush=True)
        save(out, os.path.join(a.out, "i20.json"))
    print("I20 DONE", flush=True)


# ------------------------------------------------------------------ M03
W1 = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
      "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def word(n):
    if n <= 20: return W1[n]
    t = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}[n // 10]
    return t if n % 10 == 0 else f"{t}-{W1[n % 10]}"


NM = ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry", "Irene", "Jack"]
SHOTS = [(31, 46), (57, 68), (72, 39), (84, 53), (65, 97), (43, 76), (38, 91), (59, 82)]


def m03_rows(task):
    R = []
    if task == "age_comp":
        R = [dict(r=x["r"], text=x["text"]) for x in age_rows()]
    elif task == "age_copy":   # answer copied from context, with a distractor age
        rr = random.Random(5)
        for v in VALS:
            for j in range(10):
                x = rr.choice([u for u in VALS if abs(u - v) >= 5]); A_, B_ = NM[j], NM[(j + 3) % 10]
                if j % 2: R.append(dict(r=v, text=f"{B_} is {x} years old. {A_} is {v} years old. Q: How old is {A_}?\nA: {A_} is "))
                else: R.append(dict(r=v, text=f"{A_} is {v} years old. {B_} is {x} years old. Q: How old is {A_}?\nA: {A_} is "))
    elif task == "age_copy0":  # copy, no distractor (amendment: age_copy failed the clean gate, .554)
        for v in VALS:
            for j in range(10):
                A_ = NM[j]; R.append(dict(r=v, text=f"{A_} is {v} years old. Q: How old is {A_}?\nA: {A_} is "))
    elif task == "age_copy1":  # copy with a non-age distractor sentence
        for v in VALS:
            for j in range(10):
                A_, B_ = NM[j], NM[(j + 3) % 10]
                R.append(dict(r=v, text=f"{A_} is {v} years old. {B_} lives next door. Q: How old is {A_}?\nA: {A_} is "))
    elif task == "int_comp_w":   # Route B integer preset text: number (1-9) added to entity (1-15), words -> digits
        for e in range(1, 16):
            for n in range(1, 10): R.append(dict(r=e + n, text=f"Q: What is {W1[n]} added to {W1[e]}?\nA: "))
    elif task == "int_comp_d":   # same, digit operands
        for e in range(1, 16):
            for n in range(1, 10): R.append(dict(r=e + n, text=f"Q: What is {n} added to {e}?\nA: "))
    elif task == "int_copy_w":   # word -> digits, no computation (2-shot, shots outside 2-24)
        for v in range(2, 25):
            for (p, q) in SHOTS:
                R.append(dict(r=v, text=f"Q: What is {word(p)} in digits?\nA: {p}\nQ: What is {word(q)} in digits?\nA: {q}\n"
                                        f"Q: What is {word(v)} in digits?\nA: "))
    return R


def m03(a):
    L = 28; out = dict(tasks={})
    for task in a.tasks.split(","):
        rows = m03_rows(task); res_ = np.array([r["r"] for r in rows]); vals = sorted(set(res_.tolist()))
        items, pred, H = collect(rows, [L]); H = H[L]; acc = float((pred == res_).mean())
        mu, U = T.pca_from(H, res_, vals); Zall = (H - mu) @ U.T; C = np.stack([Zall[res_ == v].mean(0) for v in vals])
        x = np.array(vals, float)
        O = np.zeros_like(C)
        for i in range(1, len(vals) - 1):
            keep = [j for j in range(len(vals)) if j != i]; O[i] = CubicSpline(x[keep], C[keep], axis=0, bc_type="natural")(x[i])
        inner = list(range(1, len(vals) - 1)); rr = random.Random(0); pairs = []
        while len(pairs) < 60:
            i, j = rr.sample(inner, 2)
            if (i, j) not in pairs: pairs.append((i, j))
        rng = np.random.default_rng(0); ok = np.where(pred == res_)[0]; pool = [int(i) for i in rng.choice(ok, min(64, len(ok)), replace=False)]
        Ut, mut = T.tens(mu, U); wr = dict(L=L, U=Ut, mu=mut)
        zs, its, keys = [], [], []
        geo = []
        for (i, j) in pairs:
            cv_, cw = C[i], C[j]; dr = (cw - O[j]) - (cv_ - O[i]); do = O[j] - O[i]; Ln = np.linalg.norm(cw - cv_)
            dirs = dict(eq_c=cw - cv_, eq_r=Ln * dr / np.linalg.norm(dr), eq_o=Ln * do / np.linalg.norm(do))
            geo.append(dict(L=float(Ln), dr=float(np.linalg.norm(dr)), do=float(np.linalg.norm(do)),
                            cos=float(dr @ do / np.linalg.norm(dr) / np.linalg.norm(do))))
            base = [b for b in pool if res_[b] not in (vals[i], vals[j])][:16]
            for md, d in dirs.items():
                for s in (1.0, 2.0):
                    for b in base: zs.append(cv_ + s * d); its.append(items[b]); keys.append((vals[i], vals[j], md, s))
        P = run_p(its, Z=np.stack(zs), wr=wr)
        cells = {}
        for (v, w, md, s), p in zip(keys, P):
            cells.setdefault(f"{v}>{w}|{md}|{s:g}", []).append([int(p.argmax()), float(p[w]), float(p[v])])
        rec = dict(clean=acc, vals=vals, pairs=[(vals[i], vals[j]) for i, j in pairs], geo=geo, cells=cells,
                   loo_resid_share=float(np.mean(np.linalg.norm(C[1:-1] - O[1:-1], axis=1) / np.linalg.norm(C[1:-1] - C.mean(0), axis=1))))
        # quick summary
        def st(md, s): return [np.mean([c[1] for c in cells[f"{vals[i]}>{vals[j]}|{md}|{s:g}"]]) for i, j in pairs]
        def t1(md, s): return np.mean([np.mean([c[0] == vals[j] for c in cells[f"{vals[i]}>{vals[j]}|{md}|{s:g}"]]) for i, j in pairs])
        o1, r1 = np.array(st("eq_o", 1)), np.array(st("eq_r", 1))
        print(f"M03 {task}: clean {acc:.3f} n {len(rows)} classes {len(vals)} | s=1 top1=w c {t1('eq_c', 1):.3f} r {t1('eq_r', 1):.3f} "
              f"o {t1('eq_o', 1):.3f} | o>r {int((o1 > r1).sum())}/60", flush=True)
        out["tasks"][task] = rec; save(out, os.path.join(a.out, "m03.json"))
    print("M03 DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what"); ap.add_argument("--out", default="/workspace/t2g/out")
    ap.add_argument("--model", default="unsloth/Meta-Llama-3.1-8B"); ap.add_argument("--nsteps", type=int, default=33)
    ap.add_argument("--only", default=""); ap.add_argument("--tasks", default="age_comp,int_comp_w,int_comp_d,age_copy,int_copy_w")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(0)
    if a.what == "designs":   # offline: print designs and kappa (no model)
        for k, v in designs().items(): print(k, len(v), f"kappa {kappa(v):.3f}", sorted(set(x % 10 for x in v)), v)
        raise SystemExit
    T.load(a.model); T.numtoks(); t0 = time.time()
    if a.what == "i04": i04(a)
    elif a.what == "i20": i20(a)
    elif a.what == "m03": m03(a)
    elif a.what == "probe":
        for task in a.tasks.split(","):
            rows = m03_rows(task); items = [(T.tok(r["text"]).input_ids, 0) for r in rows]
            pred = run_p(items).argmax(1); print(task, len(rows), "clean", float((pred == np.array([r["r"] for r in rows])).mean()), flush=True)
    print(f"elapsed {time.time() - t0:.0f}s", flush=True)
