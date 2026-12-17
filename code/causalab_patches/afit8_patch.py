# 12-09 round-9 Amendment W (internal notes, not included): wide (+-10%) exclusion windows. Appended AFTER afit7. afit8_<cnohourw|cnodecw>_<tag>.
_HOURW14 = lambda T: any(abs(T - c) <= 0.1 * c for c in (60.0, 40.0, 30.0, 20.0, 15.0, 12.0))
_DECW14 = lambda T: any(abs(T - c) <= 0.1 * c for c in (10.0, 5.0, 10.0 / 3, 2.5, 2.0))


@dataclass
class AFit8Mode(AFit4Mode):
    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        n = pca.shape[0]; anc = _json8.load(open(f"/workspace/L/a4_{self.tag}.json"))
        assert ci in anc and cj in anc and cj > ci and not any(ci < a < cj for a in anc) and n_steps == cj - ci + 1, \
            f"{self.label}: pair ({ci},{cj}) must be consecutive anchors and n_steps {n_steps} == gap+1"
        V0 = float(_os9.environ.get("AFIT_V0", "0")); N = float(n)
        key = (self.fit, self.tag)
        if key not in self._cache:
            v = torch.tensor([V0 + a for a in anc], dtype=torch.float64); Y = pca[anc].double().cpu()
            ex = _HOURW14 if self.fit == "cnohourw" else _DECW14
            grid = [T for T in _GRID13 if not ex(T)]
            f = f"/workspace/L/sel13_{_os9.environ.get('AFIT_RUN', '')}_{self.tag}_{self.fit}.json"
            if _os9.path.exists(f):
                sel = tuple(_json8.load(open(f)))
            else:
                sel = _select13(v, Y, N, grid); _json8.dump(list(sel), open(f, "w"))
                with open("/workspace/L/auto7.log", "a") as fh:
                    fh.write(f"{_os9.environ.get('AFIT_RUN', '')} {self.label}: SELECT[{self.fit}] S={sel[1]} periods={sel[2]} | {' -> '.join(sel[3])}\n")
            cv, S, per, trail = sel
            self._cache[key] = (S, per, _fit13(v, Y, N, S, per))
        S, per, W = self._cache[key]
        vv = torch.tensor([V0 + i for i in range(ci, cj + 1)], dtype=torch.float64)
        out = (_cb13(vv, N, S, per) @ W).to(start.device, start.dtype)
        out[0] = start; out[-1] = end
        return out


_orig_resolve_afit8 = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    new = [str(m) for m in path_modes_cfg if str(m).startswith("afit8_")]
    rest = [m for m in path_modes_cfg if str(m) not in new]
    out = _orig_resolve_afit8(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in new:
        _, fit, tag = lab.split("_")
        out.append(AFit8Mode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                             manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                             std_std=st[-2].featurizer._std, fit=fit, tag=tag))
    return out
