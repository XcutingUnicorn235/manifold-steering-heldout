"""2026-12-11 obsolete rerun readout (internal notes, not included) for the causalab jobs of job_ob.sh.
Usage: python ob_readout.py <root containing oob_<job>_<model>_L<L>_<tag>/path_steering> [job filter]
exact = top-1 at the held-out step(s) equals the held-out class (gap-2: step 1 = ci+1; gap-3: steps 1, 2 = ci+1, ci+2).
CIs (2000 reps): value-clustered (resample held-out values), prompt-clustered (resample base-prompt columns), crossed (both).
Paired differences (auto8 - x etc.) use the same crossed resampling on matched cells. 'anchor' = top-1 is an endpoint class.
"""
import sys, glob, json, os, re, numpy as np
from safetensors.numpy import load_file
root = sys.argv[1]; filt = sys.argv[2] if len(sys.argv) > 2 else ''; rng = np.random.default_rng(0)
cells = {}  # (job, model, L, mode) -> list of (seed, pair, held value, step, exact vector over prompts, anchor vector)
for d in sorted(glob.glob(f'{root}/**/oob_*_L*_*', recursive=True)):
    m_ = re.search(r'oob_(\w+?)_(llama|olmo)_L(\d+)_(\w+)$', d)
    if not m_ or filt not in m_.group(1): continue
    job, model, L, tg = m_.groups()
    for f in glob.glob(f'{d}/**/paths/*/pair_distributions.safetensors', recursive=True):
        mode = os.path.basename(os.path.dirname(f))
        if mode != 'linear_subspace' and not mode.endswith('_' + tg): continue
        mode = re.sub('_' + tg + '$', '', mode).replace('linear_subspace', 'chord')
        D = load_file(f)['pair_distributions'].astype(float); pairs = json.load(open(f.replace('pair_distributions.safetensors', 'pairs.json')))['pairs']
        for p, (ci, cj) in enumerate(pairs):
            top = D[p].argmax(-1)  # [steps, prompts]
            for s in range(1, cj - ci):
                cells.setdefault((job, model, int(L), mode), []).append(
                    (tg, p, ci + s, s, (top[s] == ci + s).astype(float), ((top[s] == ci) | (top[s] == cj)).astype(float)))


def boot(X, vals, reps=2000):
    u = np.unique(vals); idx = {a: np.where(vals == a)[0] for a in u}; bv, bp, bx = [], [], []
    for _ in range(reps):
        rows = np.concatenate([idx[a] for a in rng.choice(u, len(u))]); cols = rng.integers(0, X.shape[1], X.shape[1])
        bv.append(X[rows].mean()); bp.append(X[:, cols].mean()); bx.append(X[np.ix_(rows, cols)].mean())
    q = lambda b: (np.percentile(b, 2.5), np.percentile(b, 97.5))
    return X.mean(), q(bv), q(bp), q(bx)


groups = sorted({k[:3] for k in cells})
for g in groups:
    print(f'===== {g[0]} {g[1]} L{g[2]}')
    modes = sorted(k[3] for k in cells if k[:3] == g)
    for m in modes:
        R = cells[g + (m,)]; X = np.stack([r[4] for r in R]); A = np.stack([r[5] for r in R]); v = np.array([r[2] for r in R])
        mu, cv, cp, cx = boot(X, v); seeds = sorted({r[0] for r in R})
        extra = ''
        if g[0] == 'gap3':
            for s in (1, 2):
                sel = np.array([r[3] == s for r in R]); extra += f'  step{s} {X[sel].mean():.3f}'
        print(f'{m:16s} seeds {len(seeds)} cells {len(R):3d} prompts {X.shape[1]}  exact {mu:.3f}  value [{cv[0]:.3f}, {cv[1]:.3f}]  '
              f'prompt [{cp[0]:.3f}, {cp[1]:.3f}]  crossed [{cx[0]:.3f}, {cx[1]:.3f}]  anchor {A.mean():.2f}{extra}')
    ref = next((r for r in ('afit6_auto8', 'afit7_cfull', 'afit14_hfull') if r in modes), None)
    if ref:
        base = {(r[0], r[1], r[3]): r for r in cells[g + (ref,)]}
        for m in modes:
            if m == ref: continue
            M = [(base[(r[0], r[1], r[3])], r) for r in cells[g + (m,)] if (r[0], r[1], r[3]) in base]
            if not M: continue
            X = np.stack([a[4] - b[4] for a, b in M]); v = np.array([a[2] for a, b in M]); mu, cv, cp, cx = boot(X, v)
            print(f'   paired {ref} - {m:16s} {mu:+.3f}  value [{cv[0]:+.3f}, {cv[1]:+.3f}]  crossed [{cx[0]:+.3f}, {cx[1]:+.3f}]')
