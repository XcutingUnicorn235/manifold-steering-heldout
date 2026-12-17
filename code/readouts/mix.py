import sys, glob, json, numpy as np
from safetensors.numpy import load_file
root=sys.argv[1]
for mode in ['spline','chord','auto8','cent']:
    tvs=[]; evs=[]
    for f in sorted(glob.glob(f'{root}/o18_D_L28_s*/**/paths/afit10_{mode}_s*/pair_distributions.safetensors', recursive=True)):
        D=load_file(f)['pair_distributions'].astype(float); D=D/D.sum(-1,keepdims=True)
        pairs=json.load(open(f.replace('pair_distributions.safetensors','pairs.json')))['pairs']
        for p,(ci,cj) in enumerate(pairs):
            if cj-ci!=2: continue
            A=D[p,0]; B=D[p,-1]   # prompts x 91
            for t in range(1,16):
                X=D[p,t]; ws=np.linspace(0,1,101)
                tv=min(0.5*np.abs(X-((1-w)*A+w*B)).sum(-1).mean() for w in ws)
                tvs.append((t,tv))
            ev=(D[p]*np.arange(91)).sum(-1).mean(1); evs.append(ev-ev[0])
    tvs=np.array(tvs); E=np.mean(evs,0)
    print(f'{mode}: mean TV(step, best mixture of endpoints) {tvs[:,1].mean():.3f}; at middle steps 7-9 {tvs[(tvs[:,0]>=7)&(tvs[:,0]<=9),1].mean():.3f}; E[value]-E0 along path (steps 0,4,8,12,16):', ' '.join(f'{E[i]:.2f}' for i in [0,4,8,12,16]))
