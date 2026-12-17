# Stratum A (age, causalab, L28, Llama / OLMo): nested and non-nested LOAO per chart + held-out exact from the saved pair files.
# Output: out_A.json. Usage: python compute_A.py
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from scipy.interpolate import CubicSpline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lc_lib import *

RMS = os.environ["PIPELINE_RUNS_DIR"]  # pulled pipeline outputs (pulled_r17, pulled_r18, pulled_fx1, pulled_fx5)
SUB = "path_steering/pca_k64/L28_last_token/spline_s0.0/result/paths"
POD = {"llama": "a", "olmo": "b"}
HERE = os.path.dirname(os.path.abspath(__file__))
CH_AUTO = ["auto8", "wrong8", "lookup", "helix", "smooth", "f10", "lk100", "dec", "lklong", "d10", "d5", "d3", "d25", "d2", "dall"]
CHARTS = CH_AUTO + ["nodec", "gp", "spline", "chord"]


def get_C(model, sd):
    from safetensors.torch import load_file
    d = f"{RMS}/pulled_r18/{POD[model]}/o18_D_L28_s0/sub"
    X = load_file(f"{d}/features/raw_features.safetensors")["features"].double().numpy()
    lab = np.array([int(e["input"]["result"]) - 10 for e in json.load(open(f"{d}/train_dataset.json"))])
    anc = anchors_half(sd); m = np.isin(lab, anc)
    Vt = np.linalg.svd(X[m] - X[m].mean(0), full_matrices=False)[2][:64]
    F = X @ Vt.T
    return np.stack([F[lab == c].mean(0) for c in range(91)]), anc


def preds(v, Y, t, sel, seln):
    """predictions at value t of every chart fitted on (v, Y) with auto selection sel and nodec selection seln."""
    _, S, per, _ = sel; K = knots(10.0, 100.0, S); out = {}
    def lin(P): return predict(t, K, P, fit(v, Y, K, P))[0]
    out["auto8"] = lin(per); out["wrong8"] = lin(WRONG12[:max(len(per), 1)])
    out["lookup"] = (b_lk([t], K) @ fit_lk(v, Y, K))[0]
    out["helix"] = lin([2.0, 5.0, 10.0, 100.0]); out["smooth"] = lin([]); out["f10"] = lin([10.0, 5.0, 10.0 / 3, 2.5, 2.0])
    out["lk100"] = (b_lk([t], K, [100.0]) @ fit_lk(v, Y, K, [100.0]))[0]
    out["dec"] = lin([T for T in per if T <= 10.5])
    lg = [T for T in per if T > 10.5]; out["lklong"] = (b_lk([t], K, lg) @ fit_lk(v, Y, K, lg))[0]
    for k, f in FAM18.items(): out[k] = lin([T for T in per if not f(T)])
    _, Sn, pn, _ = seln; Kn = knots(10.0, 100.0, Sn); out["nodec"] = predict(t, Kn, pn, fit(v, Y, Kn, pn))[0]
    out["gp"] = gp_pred(gp_fit(v, Y), t)[0]
    out["spline"] = CubicSpline(v, Y, bc_type="natural")(t)
    out["chord"] = chord_pred(v, Y, t)[0]
    return out


def loao_task(args):
    model, sd, shuf = args
    C, anc = get_C(model, sd); v = np.array([10.0 + a for a in anc]); Y = C[anc]
    if shuf: Y = Y[np.random.RandomState(sd).permutation(len(anc))]
    sel_all = select12(v, Y, 10.0, 100.0, GRID_AUTO); seln_all = select12(v, Y, 10.0, 100.0, GRID_NODEC)
    nest = {c: [] for c in CHARTS}; non = {c: [] for c in CHARTS}
    for i in range(1, len(anc) - 1):
        keep = np.array([j for j in range(len(anc)) if j != i]); vr, Yr = v[keep], Y[keep]
        sel = select12(vr, Yr, 10.0, 100.0, GRID_AUTO); seln = select12(vr, Yr, 10.0, 100.0, GRID_NODEC)
        for store, s1, s2 in ((nest, sel, seln), (non, sel_all, seln_all)):
            P = preds(vr, Yr, v[i], s1, s2)
            for c, p in P.items():
                store[c].append(int(np.argmin(((Y - p) ** 2).sum(1)) == i))
    return dict(model=model, seed=sd, shuf=shuf, sel_all=[sel_all[1], sel_all[2]],
                nested={c: float(np.mean(x)) for c, x in nest.items()}, nonnested={c: float(np.mean(x)) for c, x in non.items()})


def exact_file(f, n_mid):
    from safetensors.torch import load_file
    T = load_file(f)["pair_distributions"].double().numpy()    # (pairs, steps, prompts, 91)
    pairs = json.load(open(f.replace("pair_distributions.safetensors", "pairs.json")))["pairs"]
    a = T.argmax(-1)[:, n_mid]                                  # (pairs, prompts)
    hits = np.concatenate([(a[k] == ci + 1).astype(float) for k, (ci, cj) in enumerate(pairs)])
    return float(hits.sum()), int(hits.size)


def exacts():
    E = {}   # (run, model, chart) -> [hits, n]
    def add(key, f, n_mid):
        if not os.path.exists(f): print("missing", f); return
        h, n = exact_file(f, n_mid); e = E.setdefault(key, [0.0, 0]); e[0] += h; e[1] += n
    for model in ("llama", "olmo"):
        for sd in range(5):
            base = f"{RMS}/pulled_r18/{POD[model]}"
            for ch in ["spline", "chord", "auto8", "wrong8", "nodec", "gp", "lookup"]:
                add(("r18", model, ch), f"{base}/o18_D_L28_s{sd}/{SUB}/afit10_{ch}_s{sd}/pair_distributions.safetensors", 8)
            for ch in ["d10", "d5", "d3", "d25", "d2", "dall"]:
                add(("r18P", model, ch), f"{base}/o18_P_L28_s{sd}/{SUB}/afit10_{ch}_s{sd}/pair_distributions.safetensors", 1)
        for sd in range(5, 10):
            for ch, pre in [("auto8", "afit6"), ("spline", "afit6"), ("wrong8", "afit6"), ("helix", "afit9"), ("lookup", "afit9")]:
                add(("r17", model, ch), f"{RMS}/pulled_r17/{model}/o17_main_L28_s{sd}/{SUB}/{pre}_{ch}_s{sd}/pair_distributions.safetensors", 1)
            for ch in ["smooth", "f10", "lk100", "dec", "lklong"]:
                add(("fx1", model, ch), f"{RMS}/pulled_fx1/{model}/ofx_main_L28_s{sd}/{SUB}/afit11_{ch}_s{sd}/pair_distributions.safetensors", 1)
    for sd in (5, 6, 7):
        add(("g14", "llama", "shuf8"), f"{RMS}/pulled_fx5/g14/ofx5_g14_L28_s{sd}/{SUB}/afit13_shuf8_s{sd}/pair_distributions.safetensors", 1)
        add(("g14", "llama", "auto8_chk"), f"{RMS}/pulled_fx5/g14/ofx5_g14_L28_s{sd}/{SUB}/afit6_auto8_s{sd}/pair_distributions.safetensors", 1)
    return {"|".join(k): v[0] / v[1] for k, v in E.items()}


def spline_check():
    """our natural cubic spline vs the pipeline's saved r18 spline path points (Llama s0), rotation-invariant comparison."""
    from safetensors.torch import load_file
    C, anc = get_C("llama", 0)
    d = f"{RMS}/pulled_r18/a/o18_D_L28_s0"
    F = load_file(f"{d}/sub/features/training_features.safetensors")["features"].double().numpy()
    lab = np.array([int(e["input"]["result"]) - 10 for e in json.load(open(f"{d}/sub/train_dataset.json"))])
    Cs = np.stack([F[lab == c].mean(0) for c in range(91)])
    Q = np.linalg.svd(C.T @ Cs); R = Q[0] @ Q[2]
    gp_ = load_file(f"{d}/{SUB}/afit10_spline_s0/pair_distributions.safetensors")["pair_grid_points"].double().numpy()
    pairs = json.load(open(f"{d}/{SUB}/afit10_spline_s0/pairs.json"))["pairs"]
    v = np.array([10.0 + a for a in anc]); sp = CubicSpline(v, C[anc], bc_type="natural")
    err = max(np.abs(sp(10.0 + ci + 2 * t) @ R - gp_[k, s]).max() for k, (ci, cj) in enumerate(pairs)
              for s, t in enumerate(np.linspace(0, 1, 17)) if 0 < s < 16)
    return float(err / np.abs(gp_).max())


if __name__ == "__main__":
    print("spline port vs pipeline path points, max rel err:", spline_check(), flush=True)
    ex = exacts(); print("exacts:", json.dumps({k: round(v, 3) for k, v in ex.items()}), flush=True)
    tasks = [(m, s, False) for m in ("llama", "olmo") for s in range(10)] + [("llama", s, True) for s in (5, 6, 7)]
    with Pool(23) as pool:
        res = pool.map(loao_task, tasks)
    json.dump(dict(exact=ex, loao=res), open(os.path.join(HERE, "out_A.json"), "w"), indent=0)
    print("done A", flush=True)
