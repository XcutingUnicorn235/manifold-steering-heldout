# Item 3 evaluation, CORRECTED readout (post-hoc, 12-08 ~13:05): the grid task's output is the set of valid NEIGHBOURS of the
# current node (causal_models.py raw_output), so "the model is at v" means probability mass on N(v), not on v itself.
# p(v) at the midpoint is instead the signature of being at an endpoint (v is the common neighbour of ci and cj).
import json, sys, numpy as np
from safetensors.torch import load_file
from scipy.stats import wilcoxon
root = sys.argv[1]; roots = sys.argv[1:]
modes = ['geometric', 'linear_subspace', 'loo']
D = {}
for m in modes:
    for r in roots:
        try:
            D[m] = load_file(f'{r}/paths/{m}/pair_distributions.safetensors')['pair_distributions'].float().numpy(); pj = json.load(open(f'{r}/paths/{m}/pairs.json')); break
        except Exception: pass
V = np.array([[float(x) for x in s.strip('()').split(',')] for s in pj['values']]); n = len(V)
nb = lambda i: [j for j in range(n) if np.abs(V[i]-V[j]).sum() == 1]
pairs = pj['pairs']
def hell(p, q): return float(np.sqrt(0.5*((np.sqrt(p)-np.sqrt(q))**2).sum()))
# sanity: at the endpoints (steps 0 and -1), mass on the endpoint's neighbours
for m in D:
    d = D[m]; e = [d[k, 0].mean(0)[nb(ci)].sum() for k, (ci, cj) in enumerate(pairs)] + [d[k, -1].mean(0)[nb(cj)].sum() for k, (ci, cj) in enumerate(pairs)]
    print(f'{m:16s} sanity: mass on N(endpoint) at the endpoints, mean {np.mean(e):.3f}')
mid = D['geometric'].shape[1] // 2
out = {}
for m in D:
    d = D[m]; rows = []
    for k, (ci, cj) in enumerate(pairs):
        v = int(np.argmin(np.abs(V - (V[ci]+V[cj])/2).sum(1)))
        p = d[k, mid].mean(0); g = D['geometric'][k, mid].mean(0)
        u = np.zeros(n); u[nb(v)] = 1/len(nb(v))
        rows.append((p[nb(v)].sum(), p[v], hell(p, g), hell(p, u)))
    out[m] = np.array(rows)
    r = out[m]
    print(f'{m:16s} midpoint: mass on N(v) {r[:,0].mean():.3f}   p(v) {r[:,1].mean():.3f}   Hellinger to geometric-midpoint {r[:,2].mean():.3f}   Hellinger to uniform-over-N(v) {r[:,3].mean():.3f}')
if 'loo' in out:
    G, L, O = out['geometric'][:,0], out['linear_subspace'][:,0], out['loo'][:,0]
    print('\nmass on N(v): loo vs linear diff %.3f (loo>lin %d/18, wilcoxon p=%.3g); loo / geometric = %.2f (wilcoxon p=%.3g)' % ((O-L).mean(), (O>L).sum(), wilcoxon(O, L).pvalue, O.mean()/G.mean(), wilcoxon(O, G).pvalue))
    gap = (O-L)/(G-L); print('share of the linear->geometric gap closed by loo (per pair, median): %.2f; mean of totals: %.2f' % (np.median(gap), (O.mean()-L.mean())/(G.mean()-L.mean())))
    print('\nper pair (ci,cj) v | mass on N(v) geo lin loo | p(v) geo lin loo')
    for k, (ci, cj) in enumerate(pairs):
        v = int(np.argmin(np.abs(V - (V[ci]+V[cj])/2).sum(1)))
        print(f"({ci:2d},{cj:2d}) {v:2d} | {out['geometric'][k,0]:.2f} {out['linear_subspace'][k,0]:.2f} {out['loo'][k,0]:.2f} | {out['geometric'][k,1]:.2f} {out['linear_subspace'][k,1]:.2f} {out['loo'][k,1]:.2f}")
