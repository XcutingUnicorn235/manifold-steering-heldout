# quick O3/O4 grid readout on an OLMo pod (run from /workspace/causalab with uv run). Same metrics as (internal notes, not included).
import glob, json, numpy as np
from safetensors.numpy import load_file
def load(m):
    f = glob.glob(f'artifacts/graph_walk/olmo2_7b/grid_5x5/path_steering/**/paths/{m}/pair_distributions.safetensors', recursive=True)
    if not f: return None, None
    return load_file(f[0])['pair_distributions'].astype(np.float32), json.load(open(f[0].replace('pair_distributions.safetensors', 'pairs.json')))
def nbf(pj):
    V = np.array([[float(x) for x in q.strip('()').split(',')] for q in pj['values']])
    return V, (lambda i: [j for j in range(len(V)) if np.abs(V[i] - V[j]).sum() == 1])
out = {}
for m in ['geometric', 'linear_subspace', 'loo']:
    D, pj = load(m)
    if D is None: continue
    V, nb = nbf(pj); vals = []
    for k, (a, b) in enumerate(pj['pairs']):
        mid = (V[a] + V[b]) / 2; v = int(np.argmin(np.abs(V - mid).sum(1)))
        vals.append(D[k, D.shape[1] // 2].mean(0)[nb(v)].sum())
    out[m] = float(np.mean(vals)); print(f'O3 {m}: N(v) mass at midpoint {np.mean(vals):.3f} (n={len(vals)}, steps={D.shape[1]})')
if 'loo' in out and 'geometric' in out: print(f'O3 loo/geometric ratio {out["loo"]/out["geometric"]:.3f} (pred < 0.3)')
E = {m: load(m) for m in ['eq_c', 'eq_r', 'eq_o']}
if E['eq_r'][0] is not None:
    pj = E['eq_c'][1]; V, nb = nbf(pj); pairs = pj['pairs']
    for si, s in [(2, 1.0), (4, 2.0)]:
        mw = {m: np.array([E[m][0][k, si].mean(0)[nb(w)].sum() for k, (v, w) in enumerate(pairs)]) for m in E}
        print(f'O4 s={s}: N(w) mass eq_c {mw["eq_c"].mean():.3f} eq_r {mw["eq_r"].mean():.3f} eq_o {mw["eq_o"].mean():.3f}; eq_r > eq_o on {int((mw["eq_r"] > mw["eq_o"]).sum())}/{len(pairs)} (pred >= 14/18)')
