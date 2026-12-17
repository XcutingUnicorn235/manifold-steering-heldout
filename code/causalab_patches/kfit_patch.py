

# 12-09 dense-number held-out test (internal notes, not included). Appended AFTER loo_patch.py.
# kspline<k>: spline refit on every k-th class (anchors), decoded between two consecutive anchors; num_steps must be k+1.
# truecent: the true PCA centroids of classes ci..cj in order; num_steps must be cj-ci+1.
_log7 = _lg4.getLogger("kfit_patch")


@dataclass
class KFitMode(LeaveOneOutMode):
    k: int = 0
    true_path: bool = False

    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        cps = self.manifold.control_points
        assert cps.shape[1] == 1 and bool((cps[1:, 0] > cps[:-1, 0]).all()), "expects 1-D increasing control points"
        if self.true_path:
            assert n_steps == abs(cj - ci) + 1, f"truecent: n_steps {n_steps} != {abs(cj - ci) + 1}"
            idx = list(range(ci, cj + 1)) if cj > ci else list(range(ci, cj - 1, -1))
            return pca[idx].clone()
        k = self.k
        assert ci % k == 0 and cj % k == 0 and abs(cj - ci) == k and n_steps == k + 1, \
            f"kspline{k}: pair ({ci},{cj}) must be consecutive anchors and n_steps {n_steps} == k+1"
        if k not in self._cache:
            from causalab.methods.spline.manifold import SplineManifold
            m = self.manifold; keep = [i for i in range(cps.shape[0]) if i % k == 0]
            self._cache[k] = SplineManifold(
                control_points=m.control_points[keep].clone(), target_points=m.target_points[keep].clone(),
                intrinsic_dim=m._intrinsic_dim, ambient_dim=m._ambient_dim, smoothness=m.smoothness,
                periodic_dims=list(m._periodic_dims) or None, periods=list(m._periods) or None,
                spline_method=m.spline_method, sphere_project=m._sphere_project,
            ).to(cps.device)
            _log7.info("kspline%d: refitted spline on %d anchors (of %d classes)", k, len(keep), cps.shape[0])
        a = torch.linspace(0, 1, n_steps, device=cps.device, dtype=cps.dtype)
        u = cps[ci][None] + a[:, None] * (cps[cj] - cps[ci])[None]
        out = self._decode(self._cache[k], u).to(start.device, start.dtype)
        held = list(range(min(ci, cj) + 1, max(ci, cj)))
        rel = [float((out[j] - pca[ci + (j if cj > ci else -j)]).norm() / pca[ci + (j if cj > ci else -j)].norm()) for j in range(1, n_steps - 1)]
        _log7.info("kspline%d: pair (%d,%d): |decoded - true centroid|/|true| at held-out steps: %s", k, ci, cj,
                   " ".join(f"{x:.3f}" for x in rel))
        out[0] = start; out[-1] = end
        return out


_orig_resolve_kfit = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    names = [str(m) for m in path_modes_cfg]
    rest = [m for m in path_modes_cfg if not (str(m).startswith("kspline") or str(m) == "truecent")]
    out = _orig_resolve_kfit(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in names:
        if lab.startswith("kspline") or lab == "truecent":
            out.append(KFitMode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                                manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                                std_std=st[-2].featurizer._std, k=int(lab[7:]) if lab.startswith("kspline") else 0,
                                true_path=(lab == "truecent")))
    return out
