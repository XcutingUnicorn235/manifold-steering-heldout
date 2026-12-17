# Assemble cells (strata A-D, F) from out_A/out_B/out_C + grid jsons; pre-registered endpoints (internal notes, not included); figure.
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lc_lib import auroc, spearman
HERE = os.path.dirname(os.path.abspath(__file__))
TL = os.environ["OWN_RUNS_DIR"]  # outputs of the own-harness runs (i09, t2, pulled_fixmu, pulled_t1c, s12, s13)


def fam(ch):
    c = ch.split("|")[0] if "|" in ch else ch
    if ch.startswith(("spline", "chord")): return "spline / chord"
    if ch in ("gp", "gp2d"): return "GP smoother"
    if ch in ("wrong8", "cwrong") or ch.startswith("fake"): return "wrong periods / fake factors"
    if "|zero|" in ch or "|refit|" in ch or ch in ("d10", "d5", "d3", "d25", "d2", "dall"): return "harmonic ablations"
    if ch in ("auto8", "nodec", "cyc8", "chats", "shuf8") or ch.endswith("|full") and c == "auto8": return "CV-selected periods"
    if ch in ("root", "form", "rf", "rfi", "row", "col", "rc"): return "factor (grid) charts"
    return "fixed decimal / lookup charts"


cells = []   # dict(stratum, cluster, name, chart, loao, loao_nn, exact)
A = json.load(open(f"{HERE}/out_A.json"))
runs = {"r18": (range(0, 5), ["spline", "chord", "auto8", "wrong8", "nodec", "gp", "lookup"]),
        "r18P": (range(0, 5), ["d10", "d5", "d3", "d25", "d2", "dall"]),
        "r17": (range(5, 10), ["auto8", "lookup", "helix", "wrong8", "spline"]),
        "fx1": (range(5, 10), ["smooth", "f10", "lk100", "dec", "lklong"])}
for run, (sds, chs) in runs.items():
    for model in ("llama", "olmo"):
        rs = [r for r in A["loao"] if r["model"] == model and r["seed"] in sds and not r["shuf"]]
        for ch in chs:
            cells.append(dict(stratum="A", cluster=f"age|{model}", name=f"A:{run}:{model}:{ch}", chart=ch,
                              loao=np.mean([r["nested"][ch] for r in rs]), loao_nn=np.mean([r["nonnested"][ch] for r in rs]),
                              exact=A["exact"][f"{run}|{model}|{ch}"]))
rs = [r for r in A["loao"] if r["shuf"]]
cells.append(dict(stratum="A", cluster="age|llama", name="A:g14:llama:shuf8", chart="shuf8", loao=np.mean([r["nested"]["auto8"] for r in rs]),
                  loao_nn=np.mean([r["nonnested"]["auto8"] for r in rs]), exact=A["exact"]["g14|llama|shuf8"]))

B = json.load(open(f"{HERE}/out_B.json"))
for r in B["i20"]:
    st = "B" if r["exact"]["cent"] >= .80 else "F"
    for ch in ("auto8", "lookup", "chord"):
        cells.append(dict(stratum=st, cluster="age|llama", name=f"B:I20:{r['design']}:{ch}", chart=ch, loao=r["nested"][ch],
                          loao_nn=r["nonnested"][ch], exact=r["exact"][ch]))
var = sorted(set(k for r in B["i08"] for k in r["hits"]))
for v in var:
    rs = [r for r in B["i08"] if v in r["hits"]]
    h = sum(r["hits"][v][0] for r in rs); n = sum(r["hits"][v][1] for r in rs)
    cells.append(dict(stratum="B", cluster="age|llama", name=f"B:I08:{v}", chart=v, loao=np.mean([r["nested"][v] for r in rs]),
                      loao_nn=np.mean([r["nonnested"][v] for r in rs]), exact=h / n, nseeds=len(rs)))

C = json.load(open(f"{HERE}/out_C.json"))
for L, d in C.items():
    w = {}
    for sd, h, Al in d["cells"]: w[f"{sd}|{Al}"] = w.get(f"{sd}|{Al}", 0) + 1
    sets = [s for s in d["sets"] if w.get(s["key"], 0) > 0]
    ww = np.array([w[s["key"]] for s in sets], float)
    for ch in ("chord", "spline", "cyc8", "chats", "cwrong"):
        nn = [(s["nonnested"].get(ch), wi) for s, wi in zip(sets, ww) if ch in s["nonnested"]]
        cells.append(dict(stratum="C", cluster="months|llama", name=f"C:months:L{L}:{ch}", chart=ch,
                          loao=float(np.average([s["nested"][ch] for s in sets], weights=ww)),
                          loao_nn=float(np.average([x for x, _ in nn], weights=[y for _, y in nn])), exact=d["exact"][ch]))

auto_cells = []
files = sorted(glob.glob(f"{TL}/s13/pulled/s13_L*.json")) + sorted(glob.glob(f"{TL}/s12/pulled/s12_*_L*.json"))
for f in files:
    d = json.load(open(f)); concept = d.get("concept", "verb"); L = d["layer"]
    ex = {}
    for r in d["rows"]:
        e = ex.setdefault(r["mode"], [0, 0]); e[0] += int(r["top"] == r["h"]); e[1] += 1
    ex = {m: e[0] / e[1] for m, e in ex.items()}
    st = "D" if ex["cent"] >= .80 else "F"
    for m in ex:
        if m == "cent": continue
        lo = float(np.mean([d["sel"][s]["loao"][m] for s in d["sel"]]))
        c = dict(stratum=st, cluster=f"{concept}|llama", name=f"D:{concept}:L{L}:{m}", chart=m, loao=lo, loao_nn=lo, exact=ex[m])
        (auto_cells if m == "auto" else cells).append(c)
json.dump(cells, open(f"{HERE}/cells.json", "w"), indent=0, default=float)

# ------------------------------------------------------------------ endpoints
def boot(cs, key="loao", B=2000, rs=1211):
    g = np.random.default_rng(rs); cl = sorted(set(c["cluster"] for c in cs)); by = {k: [c for c in cs if c["cluster"] == k] for k in cl}
    au, sp, drop = [], [], 0
    for _ in range(B):
        dr = [c for k in g.choice(cl, len(cl)) for c in by[k]]
        x = np.array([c[key] for c in dr]); y = np.array([c["exact"] for c in dr])
        pos, neg = x[y >= .5], x[y < .5]
        if len(pos) and len(neg): au.append(auroc(pos, neg))
        else: drop += 1
        if len(set(x)) > 1 and len(set(y)) > 1: sp.append(spearman(x, y))
    return np.percentile(au, [2.5, 97.5]) if au else (np.nan, np.nan), np.percentile(sp, [2.5, 97.5]) if sp else (np.nan, np.nan), drop


def stats(cs, key="loao", ci=True):
    x = np.array([c[key] for c in cs]); y = np.array([c["exact"] for c in cs])
    a = auroc(x[y >= .5], x[y < .5]); s = spearman(x, y) if len(set(x)) > 1 else np.nan
    out = dict(n=len(cs), npos=int((y >= .5).sum()), nclus=len(set(c["cluster"] for c in cs)), auroc=a, spear=s)
    if ci:
        (al, ah), (sl, sh), drop = boot(cs, key); out.update(au_ci=(al, ah), sp_ci=(sl, sh), drop=drop)
    return out


def fmt(s):
    t = f"n {s['n']} cells ({s['npos']} with exact >= .5), {s['nclus']} clusters: AUROC {s['auroc']:.3f}"
    if "au_ci" in s: t += f" [{s['au_ci'][0]:.3f}, {s['au_ci'][1]:.3f}]"
    t += f", Spearman {s['spear']:.3f}"
    if "sp_ci" in s: t += f" [{s['sp_ci'][0]:.3f}, {s['sp_ci'][1]:.3f}]"
    if s.get("drop"): t += f" (AUROC draws dropped: {s['drop']})"
    return t


P = [c for c in cells if c["stratum"] in "ABCD"]
lines = []
pr = lambda *a: (print(*a), lines.append(" ".join(str(x) for x in a)))
pr("PRIMARY (A+B+C+D, nested LOAO):", fmt(stats(P)))
e1 = stats(P); ok1 = e1["auroc"] >= .85 and e1["au_ci"][0] >= .70; ok2 = e1["spear"] >= .60 and e1["sp_ci"][0] >= .40
pr(f"E1 {'SUCCESS' if ok1 else 'FAIL'}; E2 {'SUCCESS' if ok2 else 'FAIL'}")
pr("S4 same cells, NON-nested LOAO:", fmt(stats(P, "loao_nn")))
for nm, sub in [("S1 age only (A+B)", [c for c in P if c["stratum"] in "AB"]), ("S1 numeric (A+B+C)", [c for c in P if c["stratum"] in "ABC"]),
                ("S5 A", [c for c in P if c["stratum"] == "A"]), ("S5 B", [c for c in P if c["stratum"] == "B"]),
                ("S5 B I20", [c for c in P if c["name"].startswith("B:I20")]), ("S5 B I08", [c for c in P if c["name"].startswith("B:I08")]),
                ("S5 C months", [c for c in P if c["stratum"] == "C"]), ("S5 D grids", [c for c in P if c["stratum"] == "D"])]:
    if sub: pr(nm + ":", fmt(stats(sub, ci=len(set(c["cluster"] for c in sub)) > 1)), "| non-nested AUROC/Spearman",
               f"{stats(sub, 'loao_nn', False)['auroc']:.3f} / {stats(sub, 'loao_nn', False)['spear']:.3f}")
mid = [c for c in P if .10 <= c["exact"] <= .90]
pr("S2 intermediate (exact in [.10, .90]):", fmt(stats(mid)))
x = np.array([c["loao"] for c in P]); y = np.array([c["exact"] for c in P])
tp = ((x >= .5) & (y >= .5)).sum(); fp = ((x >= .5) & (y < .5)).sum(); fn = ((x < .5) & (y >= .5)).sum(); tn = ((x < .5) & (y < .5)).sum()
pr(f"S3 rule LOAO >= .50: sensitivity {tp / (tp + fn):.3f} ({tp}/{tp + fn}), specificity {tn / (tn + fp):.3f} ({tn}/{tn + fp}), accuracy {(tp + tn) / len(x):.3f}")
pr("  false certifications (LOAO >= .5, exact < .5): " + "; ".join(f"{c['name']} (LOAO {c['loao']:.2f}, exact {c['exact']:.3f})" for c in P if c["loao"] >= .5 and c["exact"] < .5))
pr("  misses (LOAO < .5, exact >= .5): " + "; ".join(f"{c['name']} (LOAO {c['loao']:.2f}, exact {c['exact']:.3f})" for c in P if c["loao"] < .5 and c["exact"] >= .5))
for lo, hi in [(0, .25), (.25, .5), (.5, .75), (.75, 1.01)]:
    s = [c["exact"] for c in P if lo <= c["loao"] < hi]
    pr(f"S7 LOAO in [{lo}, {min(hi, 1)}{')' if hi < 1 else ']'}: n {len(s)}, mean exact {np.mean(s) if s else float('nan'):.3f}, share exact >= .5 {np.mean(np.array(s) >= .5) if s else float('nan'):.3f}")
F = [c for c in cells if c["stratum"] == "F"]
pr("S6 failed-gate stratum (descriptive):", fmt(stats(F, ci=False)) if F else "none")
pr("grid 'auto' (non-nested structure choice, gate-passing):", fmt(stats([c for c in auto_cells if c["stratum"] == "D"], ci=False)))
pr("age-cell detail (nested / non-nested LOAO, exact):")
for c in P:
    if c["stratum"] == "A" or c["name"].startswith("B:I08") or c["stratum"] == "C":
        pr(f"  {c['name']:34s} {c['loao']:.3f} / {c['loao_nn']:.3f}  exact {c['exact']:.3f}")
open(f"{HERE}/analyze_out.txt", "w", encoding="utf8").write("\n".join(lines) + "\n")

# ------------------------------------------------------------------ figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fams = ["CV-selected periods", "fixed decimal / lookup charts", "harmonic ablations", "spline / chord", "GP smoother",
        "wrong periods / fake factors", "factor (grid) charts"]
cols = ["#1f77b4", "#2ca02c", "#9467bd", "#d62728", "#ff7f0e", "#7f7f7f", "#17becf"]
mk = {"A": "o", "B": "s", "C": "^", "D": "D"}
fig, ax = plt.subplots(figsize=(7.2, 5.6))
rng = np.random.default_rng(0)
for f, col in zip(fams, cols):
    for st in "ABCD":
        cs = [c for c in P if fam(c["chart"]) == f and c["stratum"] == st]
        if cs:
            ax.scatter([c["loao"] + rng.uniform(-.008, .008) for c in cs], [c["exact"] for c in cs], s=22, c=col, marker=mk[st], alpha=.75,
                       edgecolors="none", label=None)
for f, col in zip(fams, cols): ax.scatter([], [], c=col, s=30, label=f)
for st, nm in [("A", "age, causalab (A)"), ("B", "age, own harness (B)"), ("C", "months (C)"), ("D", "grids (D)")]:
    ax.scatter([], [], marker=mk[st], c="k", s=30, label=nm)
ax.axhline(.5, ls=":", c="k", lw=.8); ax.axvline(.5, ls=":", c="k", lw=.8)
ax.set_xlabel("label-free LOAO hit rate (nested CV, anchors only)"); ax.set_ylabel("held-out exact (measured steering)")
ax.set_title(f"LOAO vs held-out exact, {len(P)} gate-passing cells\nAUROC {e1['auroc']:.3f}, Spearman {e1['spear']:.3f} (Llama-3.1-8B / OLMo-2-7B)", fontsize=10)
ax.legend(fontsize=7, loc="upper left", framealpha=.9); ax.set_xlim(-.03, 1.03); ax.set_ylim(-.03, 1.03)
fig.tight_layout(); fig.savefig(f"{HERE}/loao_vs_heldout.png", dpi=160)
print("figure saved")
