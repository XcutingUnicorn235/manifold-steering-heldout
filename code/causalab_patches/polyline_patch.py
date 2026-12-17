# Appended to causalab/analyses/path_steering/path_mode.py on the pod (12-07, our controls).
# Adds path modes that walk the PCA-subspace centroids one node at a time:
#   polyline          : nodes in concept order (cyclic tasks take the shorter way round)
#   polyline_shuf<S>  : nodes in a random order (seed S), same rule
# Each segment is a straight line in the PCA subspace; points are spaced evenly in arc length.
# The featurizer is the PCA stage, exactly like the built-in "linear_subspace" mode, so the
# off-subspace residual is kept from the base prompt as in every other mode.
import os as _os
import numpy as _np


@dataclass
class OrderedPolylineMode(PathMode):
    order: list | None = None          # node index -> position in the walk order
    cyclic: bool = False
    shuffle_seed: int | None = None
    _all: Tensor | None = None

    def select_centroids(self, *, intrinsic: Tensor, raw: Tensor, pca: Tensor) -> Tensor:
        self._all = pca
        if self.shuffle_seed is not None:
            nW = pca.shape[0]; perm = _np.random.RandomState(self.shuffle_seed).permutation(nW)
            self.order = [0] * nW
            for p, node in enumerate(perm): self.order[int(node)] = p
        return pca

    def _curve(self):
        """Nodes in walk order (closed if cyclic), segment lengths and cumulative arc length."""
        n = self._all.shape[0]
        order = self.order if self.order is not None else list(range(n))
        walk = [None] * n
        for node, p in enumerate(order): walk[p] = node
        if self.cyclic: walk = walk + [walk[0]]
        nodes = self._all[walk]
        seg = (nodes[1:] - nodes[:-1]).norm(dim=1)
        cum = torch.cat([torch.zeros(1, device=nodes.device, dtype=nodes.dtype), seg.cumsum(0)])
        return nodes, seg, cum

    def _arc_pos(self, x, nodes, seg, cum) -> float:
        """Arc-length position of a point that lies on the curve (nodes or interior points built by this mode)."""
        x = x.to(nodes.device, nodes.dtype)
        d = nodes[1:] - nodes[:-1]
        t = (((x[None] - nodes[:-1]) * d).sum(1) / (seg ** 2).clamp(min=1e-24)).clamp(0, 1)
        proj = nodes[:-1] + t[:, None] * d
        err = ((proj - x[None]) ** 2).sum(1)
        k = int(err.argmin())
        assert float(err[k]) < 1e-6 * (1 + float((x ** 2).sum())), "point is not on the polyline"
        return float(cum[k] + t[k] * seg[k])

    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        # Walk along the polyline curve from start to end (shorter way round if cyclic), evenly spaced in arc length.
        nodes, seg, cum = self._curve()
        L = float(cum[-1])
        sa, sb = self._arc_pos(start, nodes, seg, cum), self._arc_pos(end, nodes, seg, cum)
        if self.cyclic:
            d = (sb - sa) % L
            if d > L / 2: d -= L
            t = torch.remainder(sa + torch.linspace(0, d, n_steps, device=nodes.device, dtype=nodes.dtype), L)
        else:
            t = torch.linspace(sa, sb, n_steps, device=nodes.device, dtype=nodes.dtype)
        k = torch.clamp(torch.searchsorted(cum, t, right=True) - 1, 0, len(seg) - 1)
        w = ((t - cum[k]) / seg[k].clamp(min=1e-12)).unsqueeze(1)
        out = nodes[k] * (1 - w) + nodes[k + 1] * w
        out[0] = start.to(out.device, out.dtype); out[-1] = end.to(out.device, out.dtype)   # exact endpoints
        return out.to(start.dtype)


_orig_resolve = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    cyclic = _os.environ.get("POLY_CYCLIC", "0") == "1"
    pca_override = composed_featurizer.stages[0] if isinstance(composed_featurizer, ComposedFeaturizer) else None
    std = [m for m in path_modes_cfg if not str(m).startswith("polyline")]
    out = _orig_resolve(std, composed_featurizer) if std else []
    for m in path_modes_cfg:
        m = str(m)
        if m == "polyline":
            out.append(OrderedPolylineMode(label="polyline", centroid_space="pca", path_kind="linear", featurizer_override=pca_override, cyclic=cyclic))
        elif m.startswith("polyline_shuf"):
            seed = int(m[len("polyline_shuf"):])
            out.append(OrderedPolylineMode(label=m, centroid_space="pca", path_kind="linear", featurizer_override=pca_override, shuffle_seed=seed, cyclic=cyclic))
    return out
