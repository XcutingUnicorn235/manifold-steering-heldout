# 12-11 fix1211 batch 2 (internal notes, not included), fx5). Appended AFTER afit12. (1) Environment knobs for the auto8 selection
# (_select12 is looked up at call time, so this redefinition applies to afit6/afit9/afit11/afit12 modes): AFIT_SFIX = force the knot
# spacing S; AFIT_STOP = stop factor (default .98: stop when the CV gain is < 2%). Unset -> original behaviour. (2) Mode
# afit13_shuf8_<tag>: K&T-style shuffled-label control: the anchor centroids are permuted among the anchors (numpy seed = tag
# number) before selection and fit; the path is then evaluated as afit6.
_orig_select12_13 = _select12


def _select12(v, Y, vmin, vmax, cyc, grid, cap=8):
    sfix = _os9.environ.get("AFIT_SFIX", ""); stop = float(_os9.environ.get("AFIT_STOP", "0.98"))
    if not sfix and stop == 0.98:
        return _orig_select12_13(v, Y, vmin, vmax, cyc, grid, cap)
    Ss = [None] if cyc else ([float(sfix)] if sfix else [5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 90.0])
    best = None
    for S in Ss:
        K = None if S is None else _knots11(vmin, vmax, S)
        if K is not None and len(K) > len(v) - 2:
            continue
        chosen = []; cur = _cvfast12(v, Y, K, [], cyc); trail = [f"S={S} none {cur:.1f}"]
        while len(chosen) < cap:
            sc = {T: _cvfast12(v, Y, K, chosen + [T], cyc) for T in grid if all(abs(T - c) > 0.01 for c in chosen)}
            T = min(sc, key=sc.get)
            if sc[T] > stop * cur:
                break
            chosen.append(T); cur = sc[T]; trail.append(f"+{T} {cur:.1f}")
        if best is None or cur < best[0]:
            best = (cur, S, chosen, trail)
    return best


class AFit13Mode(AFit6Mode):
    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        n = pca.shape[0]; anc = _json8.load(open(f"/workspace/L/a4_{self.tag}.json"))
        assert ci in anc and cj in anc and cj > ci and not any(ci < a < cj for a in anc) and n_steps == cj - ci + 1
        V0 = float(_os9.environ.get("AFIT_V0", "10")); key = (self.fit, self.tag)
        if key not in self._cache:
            import numpy as _np13
            perm = _np13.random.RandomState(int(self.tag.lstrip("s"))).permutation(len(anc))
            v = torch.tensor([V0 + a for a in anc], dtype=torch.float64); Y = pca[anc].double().cpu()[torch.tensor(perm)]
            sel = _select12(v, Y, V0, V0 + n - 1, False, _GRID12 + [48.0, 60.0, 100.0])
            K = None if sel[1] is None else _knots11(V0, V0 + n - 1, sel[1])
            _log12.info("%s: shuffled-label selection S=%s periods=%s", self.label, sel[1], sel[2])
            with open("/workspace/L/shuf.log", "a") as fh:
                fh.write(f"{_os9.environ.get('AFIT_RUN', '')} {self.label}: S={sel[1]} periods={sel[2]}\n")
            self._cache[key] = (K, sel[2], _fit11(v, Y, K, sel[2]))
        K, per, W = self._cache[key]
        vv = torch.tensor([V0 + i for i in range(ci, cj + 1)], dtype=torch.float64)
        out = (_b11(vv, K, per) @ W).to(start.device, start.dtype)
        out[0] = start; out[-1] = end
        return out


_orig_resolve_afit13 = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    new = [str(m) for m in path_modes_cfg if str(m).startswith("afit13_")]
    rest = [m for m in path_modes_cfg if str(m) not in new]
    out = _orig_resolve_afit13(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in new:
        _, fit, tag = lab.split("_")
        out.append(AFit13Mode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                              manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                              std_std=st[-2].featurizer._std, fit=fit, tag=tag))
    return out
