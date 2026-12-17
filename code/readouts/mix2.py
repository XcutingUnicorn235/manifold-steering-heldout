import sys, glob, json, numpy as np
from safetensors.numpy import load_file
root=sys.argv[1]
ws=np.linspace(0,1,101)
for mode in ['spline','chord']:
    ta=[];tg=[];tl=[]; hg=[]; ha=[]; ho=[]
    for f in sorted(glob.glob(f'{root}/o18_D_L28_s*/**/paths/afit10_{mode}_s*/pair_distributions.safetensors', recursive=True)):
        D=load_file(f)['pair_distributions'].astype(float); D=np.clip(D/D.sum(-1,keepdims=True),1e-12,1)
        pairs=json.load(open(f.replace('pair_distributions.safetensors','pairs.json')))['pairs']
        for p,(ci,cj) in enumerate(pairs):
            if cj-ci!=2: continue
            A=D[p,0]; B=D[p,-1]; LA=np.log(A); LB=np.log(B)
            for t in range(6,11):
                X=D[p,t]
                best_a=min((0.5*np.abs(X-((1-w)*A+w*B)).sum(-1).mean(),w) for w in ws)
                def geo(w):
                    L=(1-w)*LA+w*LB; G=np.exp(L-L.max(-1,keepdims=True)); return G/G.sum(-1,keepdims=True)
                best_g=min((0.5*np.abs(X-geo(w)).sum(-1).mean(),w) for w in ws)
                ta.append(best_a[0]); tg.append(best_g[0])
                h=ci+1
                ha.append(((1-best_a[1])*A+best_a[1]*B)[:,h].mean()); hg.append(geo(best_g[1])[:,h].mean()); ho.append(X[:,h].mean())
    print(f'{mode}: middle steps 6-10: TV to best ARITHMETIC mixture {np.mean(ta):.3f}; to best GEOMETRIC (log-linear) mixture {np.mean(tg):.3f}; p(held-out): observed {np.mean(ho):.3f}, arith-pred {np.mean(ha):.3f}, geo-pred {np.mean(hg):.3f}')
