# 12-09 core batch after round 6 (internal notes, not included). Appended AFTER afit_patch.py.
# afit_<wrong|auto|tcx|hybx>_<k3|k7|r50>:
#   wrong = hats + period-4 cos + period-7 cos/sin + period-13 cos/sin (same column count as hybrid)
#   auto  = hats + periods chosen on the anchor centroids only (greedy forward selection, leave-one-anchor-out CV)
#   tcx   = true centroids recomputed WITHOUT the 16 steering base prompts (/workspace/L/eval_prompts_<task>.json)
#   hybx  = hybrid fitted on anchor centroids recomputed without those prompts
import os as _os9, glob as _glob9
_log9 = _lg4.getLogger("afit2_patch")
_CAND9 = [2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 25, 30, 50]
_WRONG9 = [(4, True), (7, False), (13, False)]
_HYB9 = [(2, True), (5, False), (10, False)]


def _spec9(periods):
    return [(T, T == 2) for T in periods]


def _pbasis9(v, spec):
    K = torch.arange(10.0, 101.0, 10.0, dtype=v.dtype)
    cols = [(1 - (v[:, None] - K[None]).abs() / 10).clamp(min=0)]
    for T, cos_only in spec:
        cols.append(torch.cos(2 * math.pi * v / T)[:, None])
        if not cos_only:
            cols.append(torch.sin(2 * math.pi * v / T)[:, None])
    return torch.cat(cols, 1)


def _pfit9(v, Y, spec):
    B = _pbasis9(v, spec); D = torch.zeros(8, B.shape[1], dtype=B.dtype)
    for i in range(8):
        D[i, i], D[i, i + 1], D[i, i + 2] = 1, -2, 1
    lam = 1e-3 * torch.trace(B.T @ B) / B.shape[1]
    return torch.linalg.solve(B.T @ B + lam * D.T @ D + 1e-6 * lam * torch.eye(B.shape[1], dtype=B.dtype), B.T @ Y)


def _pcv9(v, Y, spec):
    e = 0.0
    for i in range(1, len(v) - 1):
        m = torch.ones(len(v), dtype=torch.bool); m[i] = False
        e += float(((_pbasis9(v[i:i + 1], spec) @ _pfit9(v[m], Y[m], spec) - Y[i]) ** 2).sum())
    return e


def _pselect9(v, Y):
    chosen = []; best = _pcv9(v, Y, []); trail = [f"none {best:.1f}"]
    while len(chosen) < 4:
        sc = {T: _pcv9(v, Y, _spec9(chosen + [T])) for T in _CAND9 if T not in chosen}
        T = min(sc, key=sc.get)
        if sc[T] > 0.98 * best:
            break
        chosen.append(T); best = sc[T]; trail.append(f"+{T} {best:.1f}")
    return chosen, trail


def _excl_centroids9(pca_ref, std_mean, std_std):
    task = _os9.environ.get("AFIT_TASK", "age")
    ds = _glob9.glob(f"artifacts/natural_domains_arithmetic/*/{task}/subspace/pca_k64/result/train_dataset.json")
    assert len(ds) == 1, f"afit2: expected one train_dataset for {task}, found {ds}"
    rows = _json8.load(open(ds[0]))
    from safetensors.torch import load_file as _lf9
    Fm = _lf9(_os9.path.join(_os9.path.dirname(ds[0]), "features", "training_features.safetensors"))["features"].double()
    lab = [int(r["input"]["result"]) for r in rows]
    ex = {(e["entity"], e["number"]) for e in _json8.load(open(f"/workspace/L/eval_prompts_{task}.json"))}
    keep = torch.tensor([(str(r["input"]["entity"]), str(r["input"]["number"])) not in ex for r in rows])
    vals = sorted(set(lab)); labt = torch.tensor(lab)
    C_all = torch.stack([Fm[labt == v].mean(0) for v in vals])
    C_ex = torch.stack([Fm[(labt == v) & keep].mean(0) for v in vals])
    ref = pca_ref.double().cpu(); best = None
    for name, f in [("raw", lambda C: C), ("std", lambda C: (C - std_mean.double().cpu()) / std_std.double().cpu())]:
        err = float((f(C_all) - ref).norm() / ref.norm())
        _log9.info("afit2: centroid reconstruction (%s) rel err %.2e; excluded %d of %d samples", name, err, int((~keep).sum()), len(rows))
        if err < 1e-3:
            best = f(C_ex)
    assert best is not None, "afit2: could not reproduce the pipeline centroids from training features"
    return best


@dataclass
class AFit2Mode(AFitMode):
    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        n = pca.shape[0]; anc = _afit_anchors(self.tag, n)
        assert ci in anc and cj in anc and cj > ci and not any(ci < a < cj for a in anc) and n_steps == cj - ci + 1, \
            f"{self.label}: pair ({ci},{cj}) must be consecutive anchors and n_steps {n_steps} == gap+1"
        key = (self.fit, self.tag)
        if key not in self._cache:
            v = torch.tensor([10.0 + a for a in anc], dtype=torch.float64)
            if self.fit in ("tcx", "hybx"):
                if "Cex" not in self._cache:
                    self._cache["Cex"] = _excl_centroids9(self._pca, self.std_mean, self.std_std)
                Cex = self._cache["Cex"]
                self._cache[key] = ("cent", Cex) if self.fit == "tcx" else (_HYB9, _pfit9(v, Cex[anc], _HYB9))
            else:
                if self.fit == "wrong":
                    spec = _WRONG9
                else:
                    chosen, trail = _pselect9(v, pca[anc].double().cpu())
                    spec = _spec9(chosen)
                    _log9.info("%s: AUTO periods chosen on anchors: %s | %s", self.label, chosen, " -> ".join(trail))
                    with open(f"/workspace/L/auto_periods_{self.tag}.log", "a") as fh:
                        fh.write(f"{_os9.environ.get('AFIT_RUN', '')} {self.label} {chosen} {' -> '.join(trail)}\n")
                self._cache[key] = (spec, _pfit9(v, pca[anc].double().cpu(), spec))
            _log9.info("%s: fitted on %d anchors of %d classes", self.label, len(anc), n)
        spec, W = self._cache[key]
        if spec == "cent":
            out = W[ci:cj + 1].clone().to(start.device, start.dtype)
        else:
            vv = torch.arange(10.0 + ci, 10.0 + cj + 1, dtype=torch.float64)
            out = (_pbasis9(vv, spec) @ W).to(start.device, start.dtype)
        out[0] = start; out[-1] = end
        return out


_orig_resolve_afit2 = resolve_path_modes
_NEW9 = ("wrong", "auto", "tcx", "hybx")


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    new = [str(m) for m in path_modes_cfg if str(m).startswith("afit_") and str(m).split("_")[1] in _NEW9]
    rest = [m for m in path_modes_cfg if str(m) not in new]
    out = _orig_resolve_afit2(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in new:
        _, fit, tag = lab.split("_")
        out.append(AFit2Mode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                             manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                             std_std=st[-2].featurizer._std, fit=fit, tag=tag))
    return out
