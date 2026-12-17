# 12-09 soundness amendment A1 (internal notes, not included): digit chimera. Appended AFTER afit4.
# afit5_chim_<tag>: gap-2 pairs; middle step = hat part of auto4 at v1 + periodic part at v2 = v1 +- 13.
@dataclass
class AFit5Mode(AFit4Mode):
    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        n = pca.shape[0]; anc = _json8.load(open(f"/workspace/L/a4_{self.tag}.json")); V0 = float(_os9.environ.get("AFIT_V0", "10"))
        assert cj - ci == 2 and n_steps == 3 and ci in anc and cj in anc
        if ("chim", self.tag) not in self._cache:
            v = torch.tensor([V0 + a for a in anc], dtype=torch.float64); Y = pca[anc].double().cpu()
            cv, S, per, trail = _select11(v, Y, V0, V0 + n - 1, False)
            K = _knots11(V0, V0 + n - 1, S); W = _fit11(v, Y, K, per)
            _log11.info("%s: CHIM S=%s periods=%s", self.label, S, per)
            self._cache[("chim", self.tag)] = (K, per, W)
        K, per, W = self._cache[("chim", self.tag)]
        v1 = V0 + ci + 1; v2 = v1 + 13 if v1 + 13 <= V0 + n - 1 else v1 - 13
        h = _b11(torch.tensor([v1], dtype=torch.float64), K, [])
        p = _b11(torch.tensor([v2], dtype=torch.float64), K, per)[:, len(K):]
        mid = (h @ W[:len(K)] + p @ W[len(K):])[0].to(start.device, start.dtype)
        out = torch.stack([start, mid, end]); return out


_orig_resolve_afit5 = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    new = [str(m) for m in path_modes_cfg if str(m).startswith("afit5_")]
    rest = [m for m in path_modes_cfg if str(m) not in new]
    out = _orig_resolve_afit5(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in new:
        _, fit, tag = lab.split("_")
        out.append(AFit5Mode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                             manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                             std_std=st[-2].featurizer._std, fit=fit, tag=tag))
    return out
