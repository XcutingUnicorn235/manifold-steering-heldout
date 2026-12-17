

# 12-09 P2b' strict leave-out (internal notes, not included), "P2b' strict leave-out rerun"). Appended AFTER scan_patch.py.
# Mode "strict_scan_v<v>": same 9x9 lattice as loo_scan around node v, but node v's 40 training samples are removed from
# EVERYTHING upstream: PCA rotation R'_v, standardisation mean/std, spline targets (precomputed by strict_prep.py into
# $STRICT_DIR/strict_v<v>.safetensors). Decoded points are in R'_v coordinates; steering goes through a SubspaceFeaturizer
# with R'_v (base's out-of-subspace part kept, as in loo_scan). Only pairs straddling v are allowed.
import os as _os6
_log6 = _lg4.getLogger("strict_patch")


@dataclass
class StrictScanMode(LatticeScanMode):
    v: int = -1
    R: Tensor | None = None
    s_mean: Tensor | None = None
    s_std: Tensor | None = None
    Z: Tensor | None = None
    centre: tuple = (0.0, 0.0)   # lattice centre offset in node spacings (strict_pt_v<v>: the pre-selected point)
    M: Tensor | None = None   # R'^T W: R' coordinates -> coordinates of the installed (re-parametrized) rotation W

    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        from causalab.methods.spline.manifold import SplineManifold
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin())
        cj = int((pca - end[None]).norm(dim=1).argmin())
        m = self.manifold; cps = m.control_points; dev = cps.device
        ui, uj = cps[ci], cps[cj]
        dmid = (cps - (ui + uj)[None] / 2).norm(dim=1)
        v = int(dmid.argmin())
        assert float(dmid[v]) < 1e-6 and v == self.v, f"{self.label}: pair ({ci},{cj}) straddles node {v}, not {self.v}"
        Z = self.Z.to(dev, cps.dtype)
        # sanity: the authors' spline targets vs standardized PCA centroids (convention check, should be ~1e-6)
        tp_err = float((m.target_points - ((pca.to(dev, cps.dtype) - self.std_mean.to(dev)) / self.std_std.to(dev))).abs().max())
        keep = [i for i in range(cps.shape[0]) if i != v]
        ms = SplineManifold(
            control_points=cps[keep].clone(), target_points=Z[keep].clone(),
            intrinsic_dim=m._intrinsic_dim, ambient_dim=m._ambient_dim, smoothness=m.smoothness,
            periodic_dims=list(m._periodic_dims) or None, periods=list(m._periods) or None,
            spline_method=m.spline_method, sphere_project=m._sphere_project,
        ).to(dev)
        K = int(round(n_steps ** 0.5)); assert K * K == n_steps
        dd = (cps[:, None] - cps[None]).norm(dim=-1); spacing = float(dd[dd > 1e-6].min())
        off = torch.linspace(-self.half, self.half, K, device=dev, dtype=cps.dtype) * spacing
        g = torch.stack(torch.meshgrid(off, off, indexing="ij"), -1).reshape(-1, 2)
        g = g + torch.tensor(self.centre, device=dev, dtype=cps.dtype) * spacing
        mu, sd = self.s_mean.to(dev, cps.dtype), self.s_std.to(dev, cps.dtype)
        with torch.no_grad():
            interp = float((ms.decode(cps[keep]) - Z[keep]).abs().max())
            out = ms.decode(cps[v][None] + g) * (sd + 1e-6) + mu
        held = Z[v] * (sd + 1e-6) + mu   # v's own centroid in R'_v coordinates (never used to fit)
        _log6.info("%s: pair (%d,%d) node %d K=%d spacing %.4f | target convention err %.2e | strict spline interp err %.2e | "
                   "|centre - heldout centroid(v)|/|centroid(v)| = %.3f", self.label, ci, cj, v, K, spacing, tp_err, interp,
                   float((out[n_steps // 2] - held).norm() / held.norm()))
        # the orthogonal parametrization stores W != R' (same span, other basis): express the points in W coordinates
        out = out @ self.M.to(dev, out.dtype)
        return out.to(start.device, start.dtype)


_orig_resolve_strict = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    names = [str(m) for m in path_modes_cfg]
    PT = {6: (-0.75, -0.75), 18: (1.0, 0.75)}   # 12-09 confirmatory test: offsets selected by the strict scan on the old 5 prompts
    rest = [m for m in path_modes_cfg if not (str(m).startswith("strict_scan_v") or str(m).startswith("strict_pt_v"))]
    out = _orig_resolve_strict(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in names:
        if not (lab.startswith("strict_scan_v") or lab.startswith("strict_pt_v")):
            continue
        pt = lab.startswith("strict_pt_v")
        v = int(lab[len("strict_pt_v" if pt else "strict_scan_v"):])
        from safetensors.torch import load_file as _ld6
        from causalab.methods.trained_subspace.subspace import SubspaceFeaturizer
        d = _ld6(_os6.path.join(_os6.environ["STRICT_DIR"], f"strict_v{v}.safetensors"))
        assert int(d["v"][0]) == v
        R = d["R"].float()
        fz = SubspaceFeaturizer(rotation_subspace=R, trainable=False, id=f"strict_pca_v{v}")
        Rw = fz.featurizer.rotate.weight.detach().float().cpu()
        M = R.T @ Rw
        sv = torch.linalg.svdvals(M)
        _log6.info("%s: R' installed, |W - R'| max %.2e, orthonormal err %.2e, span(W) vs span(R') singular values min %.6f max %.6f, "
                   "stage0 type %s", lab, float((Rw - R).abs().max()), float((Rw.T @ Rw - torch.eye(R.shape[1])).abs().max()),
                   float(sv.min()), float(sv.max()), type(st[0]).__name__)
        assert float(sv.min()) > 0.999, "installed rotation does not span R'"
        # authors' stage 0 for comparison: does its stored weight equal the rotation it was built from?
        try:
            W0 = st[0].featurizer.rotate.weight.detach().float().cpu()
            _log6.info("authors' stage0 W: orthonormal err %.2e", float((W0.T @ W0 - torch.eye(W0.shape[1])).abs().max()))
        except Exception as e:
            _log6.info("authors' stage0 W not readable: %s", e)
        out.append(StrictScanMode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=fz,
                                  manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                                  std_std=st[-2].featurizer._std, refit=True, v=v, R=R, s_mean=d["mean"].float(),
                                  s_std=d["std"].float(), Z=d["Z"].float(), M=M,
                                  half=0.25 if pt else 1.0, centre=PT[v] if pt else (0.0, 0.0)))
    return out
