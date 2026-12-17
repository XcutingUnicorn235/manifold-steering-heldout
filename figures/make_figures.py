"""Figures 1 and 2. Every plotted number is parsed from a file in results/readouts at run time.
Run: python figures/make_figures.py   (writes fig1_crossfade.png and fig2_heldout_by_chart.png next to this script)
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results" / "readouts"
OUT = HERE

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, DARK, LIGHT = "#9a9a9a", "#444444", "#d0d0d0"
TXT = "#191919"
plt.rcParams.update({"font.size": 16, "font.family": "DejaVu Sans", "axes.edgecolor": "#888888",
                     "axes.labelcolor": TXT, "xtick.color": TXT, "ytick.color": TXT,
                     "axes.spines.top": False, "axes.spines.right": False})

ROW = re.compile(r"^(\S+)\s+cells\s+\d+\s+seeds\s+\[[^\]]*\]\s+([\d.]+)\s+value.*crossed \[([\d.]+), ([\d.]+)\]")
ROW_X1 = re.compile(r"^(\S+)\s+seeds.*exact ([\d.]+)\s+value.*crossed \[([\d.]+), ([\d.]+)\]")


def read_rows(path, pat=ROW):
    rows = {}
    for line in (RES / path).read_text(encoding="utf-8").splitlines():
        m = pat.match(line)
        if m and " - " not in line:
            tag = m.group(1).split(":")[-1]
            rows[tag] = tuple(float(x) for x in m.groups()[1:])
    if not rows:
        raise SystemExit(f"no rows parsed from {path}")
    return rows


def bars(ax, groups, series, colors, labels, hatches=None):
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        vals = [g[1].get(s) for g in groups]
        v = np.array([np.nan if t is None else t[0] for t in vals])
        lo = np.array([np.nan if t is None else t[0] - t[1] for t in vals])
        hi = np.array([np.nan if t is None else t[2] - t[0] for t in vals])
        xs = x - 0.4 + w * (i + 0.5)
        ax.bar(xs, v, w * 0.9, color=colors[i], label=labels[i], edgecolor="white", linewidth=1.5,
               hatch=(hatches[i] if hatches else None))
        ax.errorbar(xs, v, yerr=[lo, hi], fmt="none", ecolor=TXT, elinewidth=1.4, capsize=3)
        for xi, vi, hi_ in zip(xs, v, hi):
            if not np.isnan(vi):
                ax.text(xi, vi + hi_ + 0.02, f"{vi:.2f}".lstrip("0") if vi < 1 else "1.0", ha="center",
                        va="bottom", fontsize=14, color=TXT)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_ylabel("exact held-out output (top-1)")
    ax.yaxis.grid(True, color="#eeeeee")
    ax.set_axisbelow(True)



def read_crossfade():
    txt = (RES / "fix1211_crossfade_out.txt").read_text(encoding="utf-8").splitlines()
    data, block, chart = {}, None, None
    for line in txt:
        m = re.match(r"##### (\w) dense", line)
        if m:
            block = {"a": "Llama-3.1-8B", "b": "OLMo-2-7B"}[m.group(1)]
            continue
        if line.startswith("#####") or line.startswith("####"):
            block = None
            continue
        if block is None:
            continue
        m = re.match(r"(\w+): pairs (\d+)\s+mean max_step p\(held-out\) ([\d.]+)", line)
        if m:
            chart = m.group(1)
            data.setdefault(block, {})[chart] = {"peak": float(m.group(3)), "pairs": int(m.group(2))}
            continue
        parts = line.split()
        if parts and parts[0] in ("step", "p_low", "p_held", "p_up"):
            data[block][chart][parts[0]] = [float(x) for x in parts[1:]]
    return data



# ---------- Figure 1: cross-fade along the path (row 1b) ----------
d = read_crossfade()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
for ax, chart, title in zip(axes, ["spline", "auto8"],
                            ["authors' spline, refit on anchors", "units-digit chart, same anchors"]):
    r = d["Llama-3.1-8B"][chart]
    st = np.array(r["step"]) / 16
    ax.plot(st, r["p_low"], color=ORANGE, lw=2.5, marker="o", ms=7, label="lower anchor value")
    ax.plot(st, r["p_held"], color=BLUE, lw=3.5, marker="o", ms=8, label="held-out value")
    ax.plot(st, r["p_up"], color=AQUA, lw=2.5, marker="o", ms=7, label="upper anchor value")
    ax.set_title(f"{title}\nmean per-pair held-out peak {r['peak']:.3f}".replace("0.", "."), fontsize=15, color=TXT)
    ax.set_xlabel("position along the path", fontsize=16)
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color="#eeeeee")
axes[0].set_ylabel("mean probability")
axes[0].legend(frameon=False, fontsize=15, ncol=3, loc="lower center", bbox_to_anchor=(1.05, 1.25))
o = d["OLMo-2-7B"]
fig.text(0.5, -0.16,
         f"0 = lower anchor a, 1 = upper anchor a+2; held-out value a+1. Llama-3.1-8B L28, age task, PCA fitted on anchors only,\n"
         f"{d['Llama-3.1-8B']['spline']['pairs']} gap-2 pairs pooled over 5 anchor sets (seeds 0-4). Units-digit chart = smooth part + periods chosen by "
         f"leave-one-anchor-out CV. OLMo-2-7B peaks: spline {o['spline']['peak']:.3f}, units-digit chart {o['auto8']['peak']:.3f}".replace(" 0.", " ."),
         ha="center", fontsize=12, color="#666666")
fig.savefig(OUT / "fig1_crossfade.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- Figure 2: held-out age by chart (row 2a) ----------
L = read_rows("r17_llama_crossed.txt")
O = read_rows("r17_olmo_crossed.txt")
series = ["afit6_spline", "afit6_wrong8", "afit9_helix", "afit9_lookup", "afit6_auto8", "afit6_cent"]
labels = ["authors' spline (refit on anchors)", "wrong periods (7, 11, 13...)", "helix (2, 5, 10, 100)",
          "smooth part + one-hot units digit", "smooth part + periods chosen by CV", "true centroid of held-out age"]
colors = [DARK, GRAY, ORANGE, AQUA, BLUE, LIGHT]
fig, ax = plt.subplots(figsize=(11.5, 4.6))
bars(ax, [("Llama-3.1-8B, layer 28", L), ("OLMo-2-7B, layer 28", O)], series, colors, labels)
ax.legend(frameon=False, fontsize=13, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.25))
fig.text(0.5, -0.09, "Age 10-100, anchors = 10, 100 + random half (seeds 5-9), PCA fitted on anchors only, 58 gap-2 held-out ages x 16 prompts; 95% CI over held-out ages and prompts.\nHelix = Kantamneni & Tegmark's periods, fitted here on our anchors at the last token (not their setup). All charts fitted on the same anchors (the true centroid is the reference, not a chart).",
         ha="center", fontsize=12, color="#666666")
fig.savefig(OUT / "fig2_heldout_by_chart.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("ok")
