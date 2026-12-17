"""Readout for review/r3_controls (internal notes, not included). CPU only.
python r3c_readout.py pulled/r3c_Meta-Llama-3.1-8B_L28.json pulled/r3c_OLMo-2-1124-7B_L28.json > pulled/readout.txt
CIs: crossed (targets x pool prompts, 2000 draws) for fixed anchor sets; anchor-set level (two-stage: seeds, then targets) for seed groups.
"""
import sys, json, numpy as np

R3 = ["s5", "s6", "s7", "s8", "s9"]; FRESH = [f"s{k}" for k in range(100, 130)]; I20 = [f"i20rand46_s{k}" for k in (1, 2, 3)]
CH = ["cent", "auto8", "lookup", "lklong", "lkS5", "lkcs", "lkS5p", "lkcv", "autoS5"]
DEC = {"10", "5", "3.33", "2.5", "2"}
NB = 2000


def cells(d, sets, which, cond):
    """list of (set, target, {pool_id: hit})"""
    out = []
    for s in sets:
        r = d["sets"][s]; tg = r["gap2"] if which == "gap2" else r["targets"]
        for x in tg: out.append((s, x, {b: float(tp == x) for b, tp in r["cells"][cond][str(x)]}))
    return out


def mean_cells(cs):
    return float(np.mean([np.mean(list(h.values())) for _, _, h in cs]))


def crossed(d, sets, which, ca, cb=None, seed=0):
    """crossed bootstrap over targets (pooled over sets) and pool prompts; returns point, lo, hi for ca or ca - cb"""
    A = cells(d, sets, which, ca); B = cells(d, sets, which, cb) if cb else None
    pool = d["pool"]; pidx = {b: i for i, b in enumerate(pool)}
    n = len(A); M = np.full((n, len(pool)), np.nan)
    for i, (_, _, h) in enumerate(A):
        for b, v in h.items(): M[i, pidx[b]] = v
    if B:
        for i, (_, _, h) in enumerate(B):
            for b, v in h.items(): M[i, pidx[b]] -= v
    pt = float(np.nanmean(np.nanmean(M, 1)))
    rng = np.random.default_rng(seed); bs = []
    for _ in range(NB):
        ti = rng.integers(0, n, n); w = np.bincount(rng.integers(0, len(pool), len(pool)), minlength=len(pool)).astype(float)
        X = M[ti]; Wm = np.where(np.isnan(X), 0, w[None]); Xv = np.nan_to_num(X)
        den = Wm.sum(1); ok = den > 0
        bs.append(float(np.mean((Xv * Wm).sum(1)[ok] / den[ok])))
    return pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def per_set(d, s, which, ca, cb=None):
    r = d["sets"][s]; tg = r["gap2"] if which == "gap2" else r["targets"]
    f = lambda c, x: np.mean([tp == x for _, tp in r["cells"][c][str(x)]])
    return [f(ca, x) - (f(cb, x) if cb else 0) for x in tg]


def anchorset(d, sets, which, ca, cb=None, seed=0):
    """two-stage bootstrap: resample anchor sets, then targets within each set. Returns mean of per-set means, CI, SD over sets."""
    V = [np.array(per_set(d, s, which, ca, cb)) for s in sets]; V = [v for v in V if len(v)]
    m = np.array([v.mean() for v in V]); rng = np.random.default_rng(seed); bs = []
    for _ in range(NB):
        si = rng.integers(0, len(V), len(V))
        bs.append(np.mean([V[i][rng.integers(0, len(V[i]), len(V[i]))].mean() for i in si]))
    return float(m.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(m.std(ddof=1)), m


def fmt(t): return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]" if len(t) >= 3 else str(t)


def counted(d, sets):
    return [s for s in sets if s in d["sets"] and d["sets"][s]["gap2"] and d["sets"][s]["exact_gap2"]["cent"] >= .80]


def full_dec(d, s): return DEC <= set(d["sets"][s]["info"]["families"])


def report(fn):
    d = json.load(open(fn)); nm = d["model"].split("/")[-1]
    print(f"\n######## {nm} L{d['layer']}  clean accuracy {d['clean_acc']:.3f}  sets {len(d['sets'])}")
    print("\n## per anchor set: S, periods, long, lkcv S, cs df, autoS5 periods | gap-2 n, exact per chart | all n, auto8 / lookup / lklong")
    for s in [x for x in R3 + FRESH + I20 if x in d["sets"]]:
        r = d["sets"][s]; i = r["info"]; e2 = r["exact_gap2"]; ea = r["exact_all"]
        print(f"{s:14s} S {i['S']:4.0f} per {[round(p, 2) for p in i['periods']]} fullDEC {int(full_dec(d, s))} long {len(i['long'])} "
              f"lkcvS {i['lkcv_S']:.0f} df {i['cs_df']} autoS5 {[round(p, 2) for p in i['autoS5_periods']]}")
        print(f"{'':14s} gap2 n={len(r['gap2']):2d} " + " ".join(f"{c} {e2.get(c, float('nan')):.3f}" for c in CH)
              + f" | all n={len(r['targets'])} auto8 {ea['auto8']:.3f} lookup {ea['lookup']:.3f} lklong {ea['lklong']:.3f} lkS5 {ea['lkS5']:.3f} cent {ea['cent']:.3f}")
    # ---------------- Control A on R3 seeds
    print(f"\n## Control A, R3 seeds 5-9, gap-2 targets (crossed CI over targets x prompts)")
    rs = counted(d, R3); print(f"counted seeds: {rs}")
    for c in CH: print(f"  {c:8s} {fmt(crossed(d, rs, 'gap2', c))}")
    for a, b in [("lklong", "lookup"), ("lklong", "lkS5"), ("lklong", "lkcs"), ("lklong", "lkS5p"), ("lklong", "lkcv"),
                 ("auto8", "lkS5"), ("auto8", "lkcs"), ("auto8", "lookup"), ("auto8", "lklong"), ("lkS5", "lookup"), ("lkcs", "lookup"),
                 ("autoS5", "auto8")]:
        print(f"  {a} - {b}: {fmt(crossed(d, rs, 'gap2', a, b))}")
    print(f"  autoS5 selects a period > 10.5 in {sum(any(p > 10.5 for p in d['sets'][s]['info']['autoS5_periods']) for s in rs)} of {len(rs)} seeds")
    # ---------------- Control A + B on fresh seeds
    fs = counted(d, FRESH); nf = [s for s in FRESH if s in d["sets"]]
    print(f"\n## Fresh seeds 100-129: {len(nf)} run, {len(fs)} counted (gap-2 cent >= .80); not counted: "
          f"{[(s, round(d['sets'][s]['exact_gap2'].get('cent', float('nan')), 3)) for s in nf if s not in fs]}")
    for which in ("gap2", "all"):
        print(f"-- {which} targets, anchor-set-level CI (two-stage: sets, then targets); SD = SD of per-set means")
        for c in CH:
            m, lo, hi, sd, v = anchorset(d, fs, which, c)
            print(f"  {c:8s} {m:.3f} [{lo:.3f}, {hi:.3f}] SD {sd:.3f}  min {v.min():.3f} q25 {np.percentile(v, 25):.3f} "
                  f"median {np.median(v):.3f} q75 {np.percentile(v, 75):.3f} max {v.max():.3f}")
        for a, b in [("lklong", "lookup"), ("lklong", "lkS5"), ("lklong", "lkcs"), ("lklong", "lkcv"), ("auto8", "lookup"),
                     ("auto8", "lkS5"), ("auto8", "lkcs"), ("auto8", "lklong")]:
            m, lo, hi, sd, v = anchorset(d, fs, which, a, b)
            print(f"  {a} - {b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] SD {sd:.3f}; positive in {int((v > 0).sum())}/{len(v)} sets")
    # all vs gap2 paired over sets
    g = np.array([np.mean(per_set(d, s, "gap2", "auto8")) for s in fs]); al = np.array([np.mean(per_set(d, s, "all", "auto8")) for s in fs])
    rng = np.random.default_rng(1); bs = [np.mean((al - g)[rng.integers(0, len(g), len(g))]) for _ in range(NB)]
    print(f"  auto8 all - gap2 (paired over sets): {np.mean(al - g):+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    fd = [s for s in fs if full_dec(d, s)]; nd = [s for s in fs if not full_dec(d, s)]
    print(f"  full decimal set (10, 5, 10/3, 2.5, 2 within 10%) recovered in {len(fd)}/{len(fs)} counted fresh sets")
    for lab, ss in (("full", fd), ("not full", nd)):
        if ss:
            for which in ("gap2", "all"):
                m, lo, hi, sd, v = anchorset(d, ss, which, "auto8")
                print(f"    {lab:8s} {which:4s} auto8 {m:.3f} [{lo:.3f}, {hi:.3f}] (n sets {len(ss)}); lookup {anchorset(d, ss, which, 'lookup')[0]:.3f}")
    print(f"  long periods (> 10.5) selected in {sum(len(d['sets'][s]['info']['long']) > 0 for s in fs)}/{len(fs)} fresh sets; S distribution "
          f"{ {S: sum(d['sets'][s]['info']['S'] == S for s in fs) for S in sorted(set(d['sets'][s]['info']['S'] for s in fs))} }")
    print(f"  autoS5 long period in {sum(any(p > 10.5 for p in d['sets'][s]['info']['autoS5_periods']) for s in fs)}/{len(fs)} fresh sets")
    r3m = np.mean([np.mean(per_set(d, s, 'gap2', 'auto8')) for s in rs])
    med = np.median([np.mean(per_set(d, s, 'gap2', 'auto8')) for s in fs])
    print(f"  R3 seeds 5-9 gap-2 auto8 mean of per-seed means {r3m:.3f} vs fresh median {med:.3f}; "
          f"rank: {sum(np.mean(per_set(d, s, 'gap2', 'auto8')) < r3m for s in fs)}/{len(fs)} fresh sets below")
    # 35 sets pooled (R3 + fresh) anchor-set CI
    allc = rs + fs
    for which in ("gap2", "all"):
        m, lo, hi, sd, v = anchorset(d, allc, which, "auto8")
        print(f"  R3 + fresh ({len(allc)} sets) {which}: auto8 {m:.3f} [{lo:.3f}, {hi:.3f}] SD {sd:.3f}")
    # ---------------- gap decomposition
    print("\n## Gap decomposition (auto8 exact)")
    for lab, ss, which in (("R3 seeds 5-9, gap-2 (own harness)", rs, "gap2"), ("R3 seeds 5-9, all targets", rs, "all"),
                           ("fresh seeds, gap-2", fs, "gap2"), ("fresh seeds, all targets", fs, "all")):
        print(f"  {lab:38s} pooled-target mean {mean_cells(cells(d, ss, which, 'auto8')):.3f}; mean of per-set means "
              f"{np.mean([np.mean(per_set(d, s, which, 'auto8')) for s in ss]):.3f}")
    ii = [s for s in I20 if s in d["sets"]]
    for s in ii:
        r = d["sets"][s]
        print(f"  {s}: all {r['exact_all']['auto8']:.3f} gap-2 {r['exact_gap2']['auto8']:.3f} (n {len(r['gap2'])}) lookup all {r['exact_all']['lookup']:.3f} "
              f"fullDEC {int(full_dec(d, s))} per {[round(p, 2) for p in r['info']['periods']]}")
    if ii:
        print(f"  I20 rand46 3 draws: all mean {np.mean([d['sets'][s]['exact_all']['auto8'] for s in ii]):.3f}; gap-2 mean "
              f"{np.mean([d['sets'][s]['exact_gap2']['auto8'] for s in ii]):.3f}")


for fn in sys.argv[1:]: report(fn)
