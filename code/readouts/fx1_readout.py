# 12-11 fx1 readout (internal notes, not included) + crossed CIs for r17. Usage:
#   python fx1_readout.py <model label> <dir1> [<dir2> ...]   dirs hold o17_main_L*_s*/o17_chim_* (r17) and/or ofx_main_*/ofx_chim_* (fx1)
# Exact = top-1 among ages 10-100 equals the held-out value at the middle step, per (seed, pair, base prompt).
# CIs (95%, 4000 draws): value = clustered by held-out value (as r17); prompt = clustered by base prompt; crossed = values and prompts
# resampled independently (two-way cluster bootstrap).
import sys, glob, json, os, re, numpy as np
from safetensors.numpy import load_file
lab = sys.argv[1]; roots = sys.argv[2:]; V0 = 10; VMAX = 100; B = 4000
OFF = [-27, -23, -19, -17, -16, -14, -13, -12, -11, -9, -8, -7, -6, -4, -3, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 19, 23, 27]


def load(pat):
    for r in roots:
        for f in sorted(glob.glob(f'{r}/{pat}/**/paths/*/pair_distributions.safetensors', recursive=True)):
            mode = os.path.basename(os.path.dirname(f)); sd = re.search(r'_s(\d+)$', mode).group(1)
            D = load_file(f)['pair_distributions'].astype(float); pairs = json.load(open(f.replace('pair_distributions.safetensors', 'pairs.json')))['pairs']
            src = 'r17' if 'o17_' in f else ('fx2' if 'ofx2_' in f else ('fx3' if 'ofx3_' in f else 'fx1'))
            yield src + ':' + re.sub(r'_s\d+$', '', mode), sd, D, pairs


def cis(X, vals, rng):
    """X: (cells, prompts) array of per-prompt scores; vals: held-out value of each cell. Returns mean, value CI, prompt CI, crossed CI."""
    X = np.asarray(X, float); vals = np.asarray(vals); u = np.unique(vals); idx = {k: np.where(vals == k)[0] for k in u}; nP = X.shape[1]
    bv, bp, bx = [], [], []
    for _ in range(B):
        rows = np.concatenate([idx[k] for k in rng.choice(u, len(u))]); cols = rng.integers(0, nP, nP)
        bv.append(X[rows].mean()); bp.append(X[:, cols].mean()); bx.append(X[np.ix_(rows, cols)].mean())
    q = lambda b: (np.percentile(b, 2.5), np.percentile(b, 97.5))
    return X.mean(), q(bv), q(bp), q(bx)


def fmt(m, v, p, x, sg=False):
    f = (lambda z: f'{z:+.3f}') if sg else (lambda z: f'{z:.3f}')
    return f'{f(m)}  value [{f(v[0])}, {f(v[1])}]  prompt [{f(p[0])}, {f(p[1])}]  crossed [{f(x[0])}, {f(x[1])}]'


rng = np.random.default_rng(0)
hit = {}
for mode, sd, D, pairs in load('o*_main_L*_s*'):
    for p, (ci, cj) in enumerate(pairs):
        v1 = V0 + ci + 1; top = D[p].argmax(-1)[1] + V0     # (prompts,)
        hit.setdefault(mode, {})[(sd, ci)] = ((top == v1).astype(float), v1)
print(f'## {lab}: exact held-out at the middle step')
for m in sorted(hit):
    k = sorted(hit[m]); X = [hit[m][c][0] for c in k]; vv = [hit[m][c][1] for c in k]
    print(f'{m:22s} cells {len(k):3d} seeds {sorted({c[0] for c in k})}  ' + fmt(*cis(X, vv, rng)))
REF = [m for m in sorted(hit) if m.endswith(':afit6_auto8')]  # 12-11: any source (r17, fx1, fx2, fx3)
print(f'## {lab}: paired differences (matched on seed, pair, prompt)')
for ref in REF:
    for m in sorted(hit):
        if m == ref: continue
        k = sorted(set(hit[ref]) & set(hit[m]))
        if not k: continue
        X = [hit[ref][c][0] - hit[m][c][0] for c in k]; vv = [hit[m][c][1] for c in k]
        print(f'{ref} - {m:22s} cells {len(k):3d}  ' + fmt(*cis(X, vv, rng), sg=True))
# 12-11 (fx2/fx3): within-source comparisons against the lookup and the helix
for src in sorted({m.split(':')[0] for m in hit}):
    for a_, b_ in (('afit11_lklong', 'afit9_lookup'), ('afit11_dec', 'afit9_lookup'), ('afit11_lk100', 'afit9_lookup'),
                   ('afit12_lfreq8', 'afit9_lookup'), ('afit12_lfreq4', 'afit9_helix'), ('afit9_lookup', 'afit9_helix'),
                   ('afit12_lfreq8', 'afit12_lfreq4')):
        ma, mb = f'{src}:{a_}', f'{src}:{b_}'
        if ma in hit and mb in hit:
            k = sorted(set(hit[ma]) & set(hit[mb])); X = [hit[ma][c][0] - hit[mb][c][0] for c in k]; vv = [hit[ma][c][1] for c in k]
            print(f'{ma} - {mb}  cells {len(k):3d}  ' + fmt(*cis(X, vv, rng), sg=True))
if 'fx1:afit9_lookup' in hit and 'r17:afit9_helix' in hit:
    for m in ('fx1:afit11_lk100', 'fx1:afit11_f10', 'fx1:afit9_lookup'):
        if m not in hit: continue
        k = sorted(set(hit[m]) & set(hit['r17:afit9_helix'])); X = [hit[m][c][0] - hit['r17:afit9_helix'][c][0] for c in k]; vv = [hit[m][c][1] for c in k]
        print(f'{m} - r17:afit9_helix  cells {len(k):3d}  ' + fmt(*cis(X, vv, rng), sg=True))
for a_, b_ in (('fx1:afit11_lklong', 'fx1:afit9_lookup'), ('fx1:afit11_dec', 'fx1:afit9_lookup'), ('fx1:afit11_f10', 'fx1:afit9_lookup'),
               ('fx1:afit11_lk100', 'fx1:afit9_lookup'), ('fx1:afit9_lookup', 'r17:afit9_lookup')):
    if a_ in hit and b_ in hit:
        k = sorted(set(hit[a_]) & set(hit[b_])); X = [hit[a_][c][0] - hit[b_][c][0] for c in k]; vv = [hit[a_][c][1] for c in k]
        print(f'{a_} - {b_}  cells {len(k):3d}  ' + fmt(*cis(X, vv, rng), sg=True))


def nearest_units(v1, u):
    return min([x for x in range(V0, VMAX + 1) if x % 10 == u], key=lambda x: (abs(x - v1), x))


print(f'## {lab}: chimera sweeps (deciding steps: c != n); per-prompt indicators, CIs as above')
chim = {}
for mode, sd, D, pairs in load('o*_chim_L*_s*'):
    for p, (ci, cj) in enumerate(pairs):
        v1 = V0 + ci + 1; top = D[p].argmax(-1) + V0
        for k, d in enumerate(OFF):
            v2 = v1 + d if V0 <= v1 + d <= VMAX else v1 - d; u2 = v2 % 10; c = 10 * (v1 // 10) + u2; n = nearest_units(v1, u2); t = top[k + 1]
            chim.setdefault(mode, []).append(dict(v1=v1, dec=c != n, c=(t == c).astype(float), n=(t == n).astype(float),
                                                  u=(t % 10 == u2).astype(float), b=(t == v2).astype(float), kk=(u2 - v1 % 10) % 10, err=(t - v1).astype(float)))
for m, R in sorted(chim.items()):
    Dd = [r for r in R if r['dec']]
    print(f'-- {m}: steps {len(R)}, deciding {len(Dd)}')
    for key in ('n', 'c'):
        print(f'   deciding share {key}: ' + fmt(*cis([r[key] for r in Dd], [r['v1'] for r in Dd], rng)))
    print(f'   deciding paired n - c: ' + fmt(*cis([r['n'] - r['c'] for r in Dd], [r['v1'] for r in Dd], rng), sg=True))
    for key in ('u', 'n', 'b'):
        print(f'   all steps share {key}: ' + fmt(*cis([r[key] for r in R], [r['v1'] for r in R], rng)))
    print('   B4 mean output - v1 by (u2-u1) mod 10 = 1..4: ' + ' '.join(f"{np.mean([r['err'].mean() for r in R if r['kk'] == kk]):+.2f}" for kk in (1, 2, 3, 4))
          + ' | 6..9: ' + ' '.join(f"{np.mean([r['err'].mean() for r in R if r['kk'] == kk]):+.2f}" for kk in (6, 7, 8, 9)))
