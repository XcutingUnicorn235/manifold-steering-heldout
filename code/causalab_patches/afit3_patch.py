# 12-09 round-7 lever (internal notes, not included): hours task, data-driven chart. Appended AFTER afit2_patch.py.
# afit3_<spline|auto|wrong>_s<seed>: anchors = /workspace/L/hanc_s<seed>.json (class idx 0..n-1), path between consecutive anchors
# (gap 2, n_steps 3). Coordinate = class idx. auto: [1] + cos/sin(2 pi idx / T), T greedily chosen by leave-one-anchor-out CV from
# {2.00, 2.25, ..., 30.00} U {48}; wrong: same number of periods from (7, 11, 13, 17).
_log10 = _lg4.getLogger("afit3_patch")
_GRID10 = [2.0 + 0.25 * i for i in range(113)] + [48.0]
_WRONG10 = [7.0, 11.0, 13.0, 17.0]


def _fb10(v, periods):
    cols = [torch.ones_like(v)[:, None]]
    for T in periods:
        cols += [torch.cos(2 * math.pi * v / T)[:, None], torch.sin(2 * math.pi * v / T)[:, None]]
    return torch.cat(cols, 1)


def _ffit10(v, Y, periods):
    B = _fb10(v, periods); G = B.T @ B
    return torch.linalg.solve(G + 1e-6 * torch.trace(G) / G.shape[0] * torch.eye(G.shape[0], dtype=G.dtype), B.T @ Y)


def _fcv10(v, Y, periods):
    e = 0.0
    for i in range(len(v)):
        m = torch.ones(len(v), dtype=torch.bool); m[i] = False
        e += float(((_fb10(v[i:i + 1], periods) @ _ffit10(v[m], Y[m], periods) - Y[i]) ** 2).sum())
    return e


def _fselect10(v, Y):
    chosen = []; best = _fcv10(v, Y, []); trail = [f"none {best:.1f}"]
    while len(chosen) < 4:
        sc = {T: _fcv10(v, Y, chosen + [T]) for T in _GRID10 if all(abs(T - c) > 0.01 for c in chosen)}
        T = min(sc, key=sc.get)
        if sc[T] > 0.98 * best:
            break
        chosen.append(T); best = sc[T]; trail.append(f"+{T} {best:.1f}")
    return chosen, trail


@dataclass
class AFit3Mode(LeaveOneOutMode):
    fit: str = "auto"
    tag: str = "s0"

    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        n = pca.shape[0]; anc = _json8.load(open(f"/workspace/L/hanc_{self.tag}.json"))
        assert ci in anc and cj in anc and cj > ci and not any(ci < a < cj for a in anc) and n_steps == cj - ci + 1, \
            f"{self.label}: pair ({ci},{cj}) must be consecutive anchors and n_steps {n_steps} == gap+1"
        key = (self.fit, self.tag)
        cps = self.manifold.control_points
        if key not in self._cache:
            if self.fit == "spline":
                from causalab.methods.spline.manifold import SplineManifold
                m = self.manifold
                self._cache[key] = SplineManifold(
                    control_points=m.control_points[anc].clone(), target_points=m.target_points[anc].clone(),
                    intrinsic_dim=m._intrinsic_dim, ambient_dim=m._ambient_dim, smoothness=m.smoothness,
                    periodic_dims=list(m._periodic_dims) or None, periods=list(m._periods) or None,
                    spline_method=m.spline_method, sphere_project=m._sphere_project,
                ).to(cps.device)
                _log10.info("%s: spline refit on %d anchors; periodic_dims=%s periods=%s; cps[0..3]=%s", self.label, len(anc),
                            list(m._periodic_dims), list(m._periods), cps[:4, 0].tolist())
            else:
                v = torch.tensor([float(a) for a in anc], dtype=torch.float64); Y = pca[anc].double().cpu()
                if self.fit == "auto":
                    per, trail = _fselect10(v, Y)
                    _log10.info("%s: AUTO periods chosen on anchors: %s | %s", self.label, per, " -> ".join(trail))
                    with open("/workspace/L/hours_auto_periods.log", "a") as fh:
                        fh.write(f"{_os9.environ.get('AFIT_RUN', '')} {self.label} {per} {' -> '.join(trail)}\n")
                    self._cache[("nper", self.tag)] = len(per)
                else:
                    k = self._cache.get(("nper", self.tag))
                    if k is None:
                        per0, _ = _fselect10(v, Y); k = len(per0)
                    per = _WRONG10[:max(k, 1)]
                    _log10.info("%s: WRONG periods %s", self.label, per)
                self._cache[key] = (per, _ffit10(v, Y, per))
        if self.fit == "spline":
            a = torch.linspace(0, 1, n_steps, device=cps.device, dtype=cps.dtype)
            u = cps[ci][None] + a[:, None] * (cps[cj] - cps[ci])[None]
            out = self._decode(self._cache[key], u).to(start.device, start.dtype)
        else:
            per, W = self._cache[key]
            vv = torch.arange(float(ci), float(cj) + 1, dtype=torch.float64)
            out = (_fb10(vv, per) @ W).to(start.device, start.dtype)
        out[0] = start; out[-1] = end
        return out


_orig_resolve_afit3 = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    new = [str(m) for m in path_modes_cfg if str(m).startswith("afit3_")]
    rest = [m for m in path_modes_cfg if str(m) not in new]
    out = _orig_resolve_afit3(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in new:
        _, fit, tag = lab.split("_")
        out.append(AFit3Mode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                             manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                             std_std=st[-2].featurizer._std, fit=fit, tag=tag))
    return out
