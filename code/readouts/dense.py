import sys, glob, json, re, numpy as np
from safetensors.numpy import load_file
V0=10
root=sys.argv[1]
for mode in ['spline','chord','gp','auto8','cent']:
    mx=[]; curves=[]; ev_err=[]; entropy=[]
    for f in sorted(glob.glob(f'{root}/o18_D_L28_s*/**/paths/afit10_{mode}_s*/pair_distributions.safetensors', recursive=True)):
        D=load_file(f)['pair_distributions'].astype(float)
        pairs=json.load(open(f.replace('pair_distributions.safetensors','pairs.json')))['pairs']
        D=D/D.sum(-1,keepdims=True)
        for p,(ci,cj) in enumerate(pairs):
            if cj-ci!=2: continue
            h=ci+1  # held-out index
            ph=D[p,:,:,h]   # steps x prompts
            pl=D[p,:,:,ci]; pu=D[p,:,:,cj]
            mx.append(ph.mean(1).max())
            curves.append(np.stack([pl.mean(1),ph.mean(1),pu.mean(1)]))
            vals=np.arange(D.shape[-1])
            ev=(D[p]*vals).sum(-1).mean(1)   # expected index per step
            n=D.shape[1]; nominal=np.linspace(ci,cj,n)
            ev_err.append(np.abs(ev-nominal).max())
    if not curves: continue
    C=np.mean(curves,0)
    print(f'{mode}: pairs {len(mx)}  mean max_step p(held-out) {np.mean(mx):.3f}  median {np.median(mx):.3f}  frac pairs max>0.2 {np.mean(np.array(mx)>0.2):.2f}')
    n=C.shape[1]; idx=[0,n//4,n//2-1,n//2,n//2+1,3*n//4,n-1]
    print('   step  ', ' '.join(f'{i:5d}' for i in idx))
    for nm,row in zip(['p_low','p_held','p_up'],C): print('  ',nm, ' '.join(f'{row[i]:.3f}' for i in idx))
