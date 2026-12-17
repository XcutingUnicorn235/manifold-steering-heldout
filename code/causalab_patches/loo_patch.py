# Item 3 (12-08): held-out node test on the grid task. Predictions: (internal notes, not included)
# Appended to causalab/analyses/path_steering/path_mode.py AFTER polyline_patch.py. Adds path mode "loo":
# for a pair whose midpoint in intrinsic (grid) coordinates is a node v, refit the authors' spline on all other
# nodes (same class and settings), take the geodesic between the two endpoints in intrinsic coordinates, decode with
# the refitted spline and un-standardize to PCA space. Steered through the PCA stage, like polyline / linear_subspace.
import logging as _lg4
_log4 = _lg4.getLogger("loo_patch")


@dataclass
class LeaveOneOutMode(PathMode):
    manifold: Any = None
    std_mean: Tensor | None = None
    std_std: Tensor | None = None
    _pca: Tensor | None = None
    _cache: dict | None = None

    def select_centroids(self, *, intrinsic: Tensor, raw: Tensor, pca: Tensor) -> Tensor:
        self._pca = pca
        self._cache = {}
        # sanity: the full spline decoded at its control points must give back the PCA centroids (row alignment)
        cps = self.manifold.control_points
        dec = self._decode(self.manifold, cps).to(pca.device, pca.dtype)
        err = float((dec - pca).norm(dim=1).max() / pca.norm(dim=1).mean())
        _log4.info("loo: full-spline decode at control points vs PCA centroids, max rel err %.2e", err)
        return pca

    def _decode(self, m, u):
        dev = m.control_points.device
        with torch.no_grad():
            return m.decode(u.to(dev, m.control_points.dtype)) * (self.std_std.to(dev) + 1e-6) + self.std_mean.to(dev)

    def _loo_manifold(self, v):
        if v not in self._cache:
            from causalab.methods.spline.manifold import SplineManifold
            m = self.manifold
            keep = [i for i in range(m.control_points.shape[0]) if i != v]
            self._cache[v] = SplineManifold(
                control_points=m.control_points[keep].clone(), target_points=m.target_points[keep].clone(),
                intrinsic_dim=m._intrinsic_dim, ambient_dim=m._ambient_dim, smoothness=m.smoothness,
                periodic_dims=list(m._periodic_dims) or None, periods=list(m._periods) or None,
                spline_method=m.spline_method, sphere_project=m._sphere_project,
            ).to(m.control_points.device)
            _log4.info("loo: refitted spline without node %d (%d control points)", v, len(keep))
        return self._cache[v]

    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin())
        cj = int((pca - end[None]).norm(dim=1).argmin())
        cps = self.manifold.control_points
        ui, uj = cps[ci], cps[cj]
        dmid = (cps - (ui + uj)[None] / 2).norm(dim=1)
        v = int(dmid.argmin())
        if float(dmid[v]) > 1e-6 or v in (ci, cj):
            v = None   # not a pair straddling a node: plain refit-free geodesic (logged)
            _log4.warning("loo: pair (%d,%d) has no node at its midpoint; using the full spline", ci, cj)
        m = self.manifold if v is None else self._loo_manifold(v)
        a = torch.linspace(0, 1, n_steps, device=cps.device, dtype=cps.dtype)
        u = ui[None] + a[:, None] * (uj - ui)[None]
        out = self._decode(m, u).to(start.device, start.dtype)
        if v is not None:
            mid = n_steps // 2
            full_mid = self._decode(self.manifold, cps[v][None]).to(out.device, out.dtype)[0]
            _log4.info("loo: pair (%d,%d) node %d: |loo(mid) - centroid(v)| / |centroid(v)| = %.3f",
                       ci, cj, v, float((out[mid] - full_mid).norm() / full_mid.norm()))
        out[0] = start; out[-1] = end
        return out


_orig_resolve_loo = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    rest = [m for m in path_modes_cfg if str(m) != "loo"]
    out = _orig_resolve_loo(rest, composed_featurizer) if rest else []
    if "loo" in [str(m) for m in path_modes_cfg]:
        st = composed_featurizer.stages
        out.append(LeaveOneOutMode(label="loo", centroid_space="pca", path_kind="linear",
                                   featurizer_override=st[0], manifold=st[-1].featurizer.manifold,
                                   std_mean=st[-2].featurizer._mean, std_std=st[-2].featurizer._std))
    return out
