# 12-11 fix1211 fx4 readout (internal notes, not included), fx4). Usage: python fx4_readout.py <dir with ofx4_<task>_L*_s*>
# Exact = top-1 class index at the middle step (3-step path between anchors ci, ci+2) equals the held-out class ci+1.
# CIs (95%, 4000 draws) crossed over held-out classes and base prompts. Also: top-1 = one of the two anchors.
import sys, glob, json, os, re, numpy as np
from safetensors.numpy import load_file
rng = np.random.default_rng(0)
for task in ("alphabet", "months"):
    hit, snap = {}, {}
    for f in sorted(glob.glob(f"{sys.argv[1]}/ofx4_{task}_L*_s*/**/paths/*/pair_distributions.safetensors", recursive=True)):
        mode = re.sub(r"_s\d+$", "", os.path.basename(os.path.dirname(f))); sd = re.search(r"_s(\d+)$", os.path.dirname(f)).group(1)
        D = load_file(f)["pair_distributions"].astype(float); pairs = json.load(open(f.replace("pair_distributions.safetensors", "pairs.json")))["pairs"]
        for p, (ci, cj) in enumerate(pairs):
            top = D[p].argmax(-1)[1]
            hit.setdefault(mode, {})[(sd, ci)] = (top == ci + 1).astype(float)
            snap.setdefault(mode, {})[(sd, ci)] = ((top == ci) | (top == cj)).astype(float)
    if not hit: continue
    print(f"## {task}")
    for m in sorted(hit):
        k = sorted(hit[m]); X = np.array([hit[m][c] for c in k]); vals = np.array([c[1] for c in k]); u = np.unique(vals)
        b = []
        for _ in range(4000):
            rows = np.concatenate([np.where(vals == x)[0] for x in rng.choice(u, len(u))]); cols = rng.integers(0, X.shape[1], X.shape[1])
            b.append(X[np.ix_(rows, cols)].mean())
        S = np.array([snap[m][c] for c in k])
        print(f"{m:16s} cells {len(k):3d} seeds {sorted({c[0] for c in k})} classes {len(u)}  exact {X.mean():.3f} crossed [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]  top-1 = an anchor {S.mean():.3f}")
