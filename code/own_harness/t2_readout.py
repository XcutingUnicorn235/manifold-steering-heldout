"""Readout for t2_run.py (I04 / I20 / M03). python t2_readout.py {i04,i20,m03} DIR   -> prints; writes PNG to ../"""
import sys, json, os, math
import numpy as np
from scipy.stats import spearmanr, binomtest
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

what, D = sys.argv[1], sys.argv[2]
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
rng = np.random.default_rng(0)


def boot(groups, f, B=2000):
    """groups: list of per-pair arrays; f(list) -> scalar. Percentile CI over pairs."""
    n = len(groups); vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n); vals.append(f([groups[i] for i in idx]))
    return np.percentile(vals, [2.5, 97.5])


if what == "i04":
    R = json.load(open(os.path.join(D, "i04.json"))); ns = R["nsteps"]; ts = np.linspace(0, 1, ns)
    print(f"clean {R['clean']:.3f}")
    figdat = {}
    for L, rec in R["layers"].items():
        print(f"\n=== L{L}: gate cent {rec['cent']:.3f} ({'PASS' if rec['cent'] >= .8 else 'FAIL'})")
        reach, units, per_pair = [], [], []
        allb = []
        for key, p in rec["pairs"].items():
            x, y = map(int, key.split("-")); u = x % 10; tp = np.array(p["top"]); nc = np.array(p["nc"])
            inner = tp[1:-1]
            units.append(np.mean(inner % 10 == u))
            for w in range(x + 10, y, 10): reach.append(max(np.mean(tp[s] == w) for s in range(ns)))
            rows = []
            for w in range(x, y, 10):
                c = w + 5
                tobs = np.mean([(np.sum(tp[:, j] < c) - 0.5) / (ns - 1) for j in range(tp.shape[1])])
                tlin = (c - x) / (y - x); tgeo = math.log(math.sqrt(w * (w + 10)) / x) / math.log(y / x)
                tpr = (p["proj"][str(w)] + p["proj"][str(w + 10)]) / 2; tnc = (np.sum(nc < c) - 0.5) / (ns - 1)
                rows.append([tobs, tlin, tgeo, tpr, tnc, x, y, w])
            per_pair.append(np.array(rows)); allb += rows
        A = np.array(allb); reach = np.array(reach)
        print(f"I04-a intermediates reached (top-1 on >= .5 of prompts at some step): {np.mean(reach >= .5):.3f} of {len(reach)} "
              f"(mean max share {reach.mean():.3f})")
        print(f"I04-b units kept on interior steps: {np.mean(units):.3f} (min pair {np.min(units):.3f})")
        names = ["lin", "geo", "proj", "nc"]
        mae = {nm: np.mean(np.abs(A[:, 0] - A[:, k + 1])) for k, nm in enumerate(names)}
        bias = {nm: np.mean(A[:, 0] - A[:, k + 1]) for k, nm in enumerate(names)}
        for nm in names:
            print(f"  MAE {nm} {mae[nm]:.4f}  mean signed (obs - pred) {bias[nm]:+.4f}")
        f = lambda k1, k2: (lambda G: np.mean(np.abs(np.concatenate(G)[:, 0] - np.concatenate(G)[:, k2])) -
                            np.mean(np.abs(np.concatenate(G)[:, 0] - np.concatenate(G)[:, k1])))
        d_gl = mae["geo"] - mae["lin"]; ci = boot(per_pair, f(1, 2))
        print(f"I04-c MAE geo - MAE lin {d_gl:+.4f} CI [{ci[0]:+.4f}, {ci[1]:+.4f}]")
        best = 1 if mae["lin"] <= mae["geo"] else 2
        ci2 = boot(per_pair, f(best, 3)); print(f"I04-d MAE proj - MAE {names[best - 1]} {mae['proj'] - mae[names[best - 1]]:+.4f} CI [{ci2[0]:+.4f}, {ci2[1]:+.4f}]")
        # split by low vs high end (where lin and geo differ most)
        lo = A[:, 7] < 40
        print(f"  boundaries with w < 40: n {lo.sum()}, MAE lin {np.mean(np.abs(A[lo, 0] - A[lo, 1])):.4f} geo {np.mean(np.abs(A[lo, 0] - A[lo, 2])):.4f}")
        # pair 20-80 profile
        p = rec["pairs"]["20-80"]; tp = np.array(p["top"]); print("  pair 20-80, median output per step:", [int(np.median(tp[s])) for s in range(ns)])
        print("  pair 20-80, share of prompts at the modal output:", [round(float(np.mean(tp[s] == np.bincount(tp[s]).argmax())), 2) for s in range(ns)])
        figdat[L] = (A, rec)
    A, rec = figdat["28"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    p = rec["pairs"]["20-80"]; tp = np.array(p["top"])
    for v in range(20, 81, 10): ax[0].plot(ts, np.mean(tp == v, 1), label=str(v))
    ax[0].plot(ts, 1 - np.mean(tp % 10 == 0, 1), "k:", label="units != 0")
    for v in range(30, 80, 10):
        ax[0].axvline((v - 20) / 60, color="0.7", lw=.5)
    ax[0].set_xlabel("t along chord c(20) -> c(80)"); ax[0].set_ylabel("share of 16 prompts"); ax[0].legend(fontsize=7, ncol=2)
    ax[0].set_title("Llama-3.1-8B L28, chord 20->80 (grey: linear midpoints)", fontsize=9)
    ax[1].scatter(A[:, 1], A[:, 0], s=6, alpha=.5, label=f"linear (MAE {np.mean(np.abs(A[:, 0] - A[:, 1])):.3f})")
    ax[1].scatter(A[:, 2], A[:, 0], s=6, alpha=.5, label=f"log (MAE {np.mean(np.abs(A[:, 0] - A[:, 2])):.3f})")
    ax[1].scatter(A[:, 3], A[:, 0], s=6, alpha=.5, label=f"centroid proj. (MAE {np.mean(np.abs(A[:, 0] - A[:, 3])):.3f})")
    ax[1].plot([0, 1], [0, 1], "k-", lw=.6); ax[1].set_xlabel("predicted switch t"); ax[1].set_ylabel("observed switch t")
    ax[1].legend(fontsize=7); ax[1].set_title("156 same-units pairs, all boundaries, L28", fontsize=9)
    plt.tight_layout(); fn = os.path.join(FIG, "i04_switch_points.png"); plt.savefig(fn, dpi=130); print("fig", fn)

elif what == "i20":
    R = json.load(open(os.path.join(D, "i20.json"))); print(f"clean {R['clean']:.3f}")
    rows = []
    print("design | m | kappa | units seen | S | periods | cent | auto8 | lookup | chord | auto8 on unseen-units targets")
    un_a, un_l, un_n = 0, 0, 0
    for nm, d in R["designs"].items():
        ex = d["exact"]; seen = set(d["anc_units"]); uns = [v for v in d["targets"] if v % 10 not in seen]
        ua = [np.mean(np.array(d["cells"]["auto8"][str(v)]) == v) for v in uns]; ul = [np.mean(np.array(d["cells"]["lookup"][str(v)]) == v) for v in uns]
        un_a += sum(ua); un_l += sum(ul); un_n += len(uns)
        sa = [np.mean(np.array(d["cells"]["auto8"][str(v)]) == v) for v in d["targets"] if v % 10 in seen]
        print(f"{nm} | {d['m']} | {d['kappa']:.3f} | {len(seen)} | {d['S']} | {[round(p, 2) for p in d['periods']]} | {ex['cent']:.3f} | "
              f"{ex['auto8']:.3f} | {ex['lookup']:.3f} | {ex['chord']:.3f} | {np.mean(ua) if ua else float('nan'):.3f} (n {len(uns)}); seen-units auto8 {np.mean(sa):.3f}")
        rows.append((nm, d["m"], d["kappa"], ex["cent"], ex["auto8"], ex["lookup"], ex["chord"]))
    cnt = [r for r in rows if r[3] >= .8]
    print(f"counted designs (cent >= .80): {len(cnt)} / {len(rows)}; failing: {[r[0] for r in rows if r[3] < .8]}")
    rho = spearmanr([r[2] for r in cnt], [r[4] for r in cnt]); print(f"I20-Q1 Spearman(kappa, auto8) {rho.statistic:.3f} (p {rho.pvalue:.2g}); "
          f"lookup {spearmanr([r[2] for r in cnt], [r[5] for r in cnt]).statistic:.3f}")
    print(f"I20-Q2 unseen-units targets: auto8 {un_a / max(un_n, 1):.3f}, lookup {un_l / max(un_n, 1):.3f} (n {un_n} target-design cells)")
    for m in (15, 20, 30, 46):
        xs = [r for r in rows if r[0].startswith(f"rand{m}_")]; print(f"I20-Q4 rand{m}: auto8 mean {np.mean([r[4] for r in xs]):.3f} "
                                                                         f"{[round(r[4], 3) for r in xs]}; lookup {np.mean([r[5] for r in xs]):.3f}")
    fam = lambda n: n.split("_")[0].rstrip("0123456789") if not n.startswith("rand") else "rand"
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4)); cols = {"reg": "C0", "rand": "C1", "jit": "C2", "cop": "C3", "greedy": "C4"}
    for r in rows:
        f_ = [k for k in cols if r[0].startswith(k)][0]
        for j, a_ in ((4, ax[0]), (5, ax[1])):
            a_.scatter(r[2], r[j], c=cols[f_], s=25, marker="o" if r[3] >= .8 else "x"); a_.annotate(r[0], (r[2], r[j]), fontsize=5)
    for a_, t_ in ((ax[0], "auto8 (CV chart)"), (ax[1], "lookup (CV knots + one-hot units)")):
        a_.set_xlabel("kappa (design conditioning; 0 = a units digit missing)"); a_.set_ylabel("held-out exact top-1"); a_.set_title(f"{t_}, Llama-3.1-8B L28, age", fontsize=9)
        a_.set_ylim(-.03, 1.03)
    for f_, c_ in cols.items(): ax[0].scatter([], [], c=c_, label=f_)
    ax[0].legend(fontsize=7); plt.tight_layout(); fn = os.path.join(FIG, "i20_anchor_designs.png"); plt.savefig(fn, dpi=130); print("fig", fn)

elif what == "m03":
    R = json.load(open(os.path.join(D, "m03.json")))
    print("task | clean | classes | eq_c top1=w s1 | eq_r / eq_o top1=w s1 | o>r on p(w) s1 | sign p | verdict | s2: o>r, p | |dr|/|do| median | cos(dr,do)")
    fig, ax = plt.subplots(figsize=(8, 4)); xs = []
    for task, r in R["tasks"].items():
        vals = r["vals"]; prs = r["pairs"]
        def pw(md, s): return np.array([np.mean([c[1] for c in r["cells"][f"{v}>{w}|{md}|{s:g}"]]) for v, w in prs])
        def t1(md, s): return np.mean([np.mean([c[0] == w for c in r["cells"][f"{v}>{w}|{md}|{s:g}"]]) for v, w in prs])
        res = {}
        for s in (1, 2):
            o, rr = pw("eq_o", s), pw("eq_r", s); n_o = int((o > rr).sum()); n_r = int((rr > o).sum())
            p = binomtest(n_o, n_o + n_r).pvalue if n_o + n_r else 1.0
            res[s] = (n_o, n_r, p, "position" if (n_o > n_r and p < .05) else "residual" if (n_r > n_o and p < .05) else "neither")
        gate = r["clean"] >= .8 and t1("eq_c", 1) >= .8
        g = r["geo"]; rat = np.median([x["dr"] / x["do"] for x in g]); cs = np.median([x["cos"] for x in g])
        print(f"{task} | {r['clean']:.3f} | {len(vals)} | {t1('eq_c', 1):.3f} | {t1('eq_r', 1):.3f} / {t1('eq_o', 1):.3f} | "
              f"{res[1][0]}/{res[1][0] + res[1][1]} | {res[1][2]:.2g} | {res[1][3] if gate else 'NOT COUNTED (gate)'} | "
              f"{res[2][0]}/{res[2][0] + res[2][1]}, {res[2][2]:.2g} {res[2][3]} | {rat:.2f} | {cs:+.2f} | LOO-resid share {r['loo_resid_share']:.2f}")
        xs.append((task, res[1][0] / 60, gate))
    ax.bar(range(len(xs)), [x[1] for x in xs], color=["C0" if x[2] else "0.7" for x in xs]); ax.axhline(.5, color="k", lw=.6)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels([x[0] for x in xs], fontsize=8)
    ax.set_ylabel("share of 60 pairs with eq_o > eq_r on p(w), s=1"); ax.set_title("M03: position (above .5) vs residual (below), Llama-3.1-8B L28, own hook", fontsize=9)
    plt.tight_layout(); fn = os.path.join(FIG, "m03_position_vs_residual.png"); plt.savefig(fn, dpi=130); print("fig", fn)
