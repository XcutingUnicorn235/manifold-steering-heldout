# 12-09 helix/dense lever (internal notes, not included). Appended AFTER kfit_patch.py.
# afit_<spline|helix>_<k3|k7|r50>: fit on an anchor set (classes idx%3==0, idx%7==0, or /workspace/L/r50.json), path between two
# consecutive anchors with one step per class (n_steps = gap + 1). Class idx i <-> age value 10 + i (age task, classes 10..100).
_log8 = _lg4.getLogger("afit_patch")
import json as _json8
import math  # 12-11 fix1211 O9: moved up from below _helix_basis (no behaviour change)


def _afit_anchors(tag, n):
    if tag == "r50":
        return _json8.load(open("/workspace/L/r50.json"))
    k = int(tag[1:]); return [i for i in range(n) if i % k == 0]


def _helix_basis(v):
    z = (v - 55.0) / 45.0
    cols = [torch.ones_like(v), z, torch.cos(math.pi * v)]
    for T in (5.0, 10.0, 100.0):
        cols += [torch.cos(2 * math.pi * v / T), torch.sin(2 * math.pi * v / T)]
    return torch.stack(cols, 1)



def _hybrid_basis(v):
    K = torch.arange(10.0, 101.0, 10.0, dtype=v.dtype)
    hats = (1 - (v[:, None] - K[None]).abs() / 10).clamp(min=0)
    per = torch.stack([torch.cos(math.pi * v), torch.cos(2 * math.pi * v / 5), torch.sin(2 * math.pi * v / 5),
                       torch.cos(2 * math.pi * v / 10), torch.sin(2 * math.pi * v / 10)], 1)
    return torch.cat([hats, per], 1)


def _hybrid_fit(v, Y):
    B = _hybrid_basis(v); nh = 10; D = torch.zeros(nh - 2, B.shape[1], dtype=B.dtype)
    for i in range(nh - 2):
        D[i, i], D[i, i + 1], D[i, i + 2] = 1, -2, 1
    lam = 1e-3 * torch.trace(B.T @ B) / B.shape[1]
    return torch.linalg.solve(B.T @ B + lam * D.T @ D, B.T @ Y)


@dataclass
class AFitMode(LeaveOneOutMode):
    fit: str = "spline"
    tag: str = "k3"

    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        cps = self.manifold.control_points; n = cps.shape[0]
        anc = _afit_anchors(self.tag, n)
        assert ci in anc and cj in anc and cj > ci and not any(ci < a < cj for a in anc) and n_steps == cj - ci + 1, \
            f"{self.label}: pair ({ci},{cj}) must be consecutive anchors and n_steps {n_steps} == gap+1"
        key = (self.fit, self.tag)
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
            elif self.fit == "hybrid":
                v = torch.tensor([10.0 + a for a in anc], dtype=torch.float64)
                self._cache[key] = _hybrid_fit(v, pca[anc].double().cpu())
            else:
                v = torch.tensor([10.0 + a for a in anc], dtype=torch.float64)
                W = torch.linalg.lstsq(_helix_basis(v), pca[anc].double().cpu()).solution
                self._cache[key] = W
            _log8.info("%s: fitted on %d anchors of %d classes; cps[0..2]=%s", self.label, len(anc), n, cps[:3, 0].tolist())
        if self.fit == "spline":
            a = torch.linspace(0, 1, n_steps, device=cps.device, dtype=cps.dtype)
            u = cps[ci][None] + a[:, None] * (cps[cj] - cps[ci])[None]
            out = self._decode(self._cache[key], u).to(start.device, start.dtype)
        else:
            v = torch.arange(10.0 + ci, 10.0 + cj + 1, dtype=torch.float64)
            bf = _hybrid_basis if self.fit == "hybrid" else _helix_basis
            out = (bf(v) @ self._cache[key]).to(start.device, start.dtype)
        rel = [float((out[j] - pca[ci + j]).norm() / (pca[cj] - pca[ci]).norm()) for j in range(1, n_steps - 1)]
        _log8.info("%s: pair (%d,%d): |path - true centroid| / anchor gap at held-out steps: %s", self.label, ci, cj,
                   " ".join(f"{x:.3f}" for x in rel))
        out[0] = start; out[-1] = end
        return out


_orig_resolve_afit = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    names = [str(m) for m in path_modes_cfg]
    rest = [m for m in path_modes_cfg if not str(m).startswith("afit_")]
    out = _orig_resolve_afit(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in names:
        if lab.startswith("afit_"):
            _, fit, tag = lab.split("_")
            out.append(AFitMode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                                manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                                std_std=st[-2].featurizer._std, fit=fit, tag=tag))
    return out
