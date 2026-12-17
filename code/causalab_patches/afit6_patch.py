# 12-09 round-8 batch (internal notes, not included). Appended AFTER afit5. Anchors /workspace/L/a4_<tag>.json; coordinate v = idx + AFIT_V0.
# afit6_<auto8|full10|wrong8|cyc8|cwrong8|spline|cent>_<tag>. Closed-form LOO CV for the ridge smoother (e_i = r_i / (1 - H_ii)).
_log12 = _lg4.getLogger("afit6_patch")
_GRID12 = [round(2.0 + 0.05 * i, 2) for i in range(561)]
_WRONG12 = [7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0, 31.0]


def _cvfast12(v, Y, K, periods, cyc):
    B = _b11(v, K, periods); G = B.T @ B; lam = 1e-3 * torch.trace(G) / G.shape[0]
    P = 1e-6 * lam * torch.eye(G.shape[0], dtype=G.dtype)
    if K is not None and len(K) > 2:
        D = torch.zeros(len(K) - 2, B.shape[1], dtype=B.dtype)
        for i in range(len(K) - 2):
            D[i, i], D[i, i + 1], D[i, i + 2] = 1, -2, 1
        P = P + lam * D.T @ D
    Mi = torch.linalg.solve(G + P, B.T); H = B @ Mi; R = Y - H @ Y
    e = R / (1 - torch.diagonal(H)).clamp_min(1e-9)[:, None]
    idx = slice(None) if cyc else slice(1, len(v) - 1)
    return float((e[idx] ** 2).sum())


def _select12(v, Y, vmin, vmax, cyc, grid, cap=8):
    Ss = [None] if cyc else [5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 90.0]
    best = None
    for S in Ss:
        K = None if S is None else _knots11(vmin, vmax, S)
        if K is not None and len(K) > len(v) - 2:
            continue
        chosen = []; cur = _cvfast12(v, Y, K, [], cyc); trail = [f"S={S} none {cur:.1f}"]
        while len(chosen) < cap:
            sc = {T: _cvfast12(v, Y, K, chosen + [T], cyc) for T in grid if all(abs(T - c) > 0.01 for c in chosen)}
            T = min(sc, key=sc.get)
            if sc[T] > 0.98 * cur:
                break
            chosen.append(T); cur = sc[T]; trail.append(f"+{T} {cur:.1f}")
        if best is None or cur < best[0]:
            best = (cur, S, chosen, trail)
    return best


@dataclass
class AFit6Mode(AFit4Mode):
    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        if self.fit in ("spline", "cent"):
            return super().build_path(start, end, n_steps, manifold_obj=manifold_obj, oversteer_frac=oversteer_frac,
                                      oversteer_steps=oversteer_steps)
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        n = pca.shape[0]; anc = _json8.load(open(f"/workspace/L/a4_{self.tag}.json"))
        assert ci in anc and cj in anc and cj > ci and not any(ci < a < cj for a in anc) and n_steps == cj - ci + 1, \
            f"{self.label}: pair ({ci},{cj}) must be consecutive anchors and n_steps {n_steps} == gap+1"
        V0 = float(_os9.environ.get("AFIT_V0", "10")); cyc = self.fit in ("cyc8", "cwrong8")
        key = (self.fit, self.tag)
        if key not in self._cache:
            v = torch.tensor([V0 + a for a in anc], dtype=torch.float64); Y = pca[anc].double().cpu()
            grid = _GRID12 + ([40.0, 48.0, 60.0] if cyc else [48.0, 60.0, 100.0])
            sk = ("sel12", self.tag, cyc)
            _f12 = f"/workspace/L/sel12_{_os9.environ.get('AFIT_RUN', '')}_{self.tag}_{int(cyc)}.json"
            if sk not in self._cache and _os9.path.exists(_f12):
                self._cache[sk] = tuple(_json8.load(open(_f12)))
            if sk not in self._cache:
                self._cache[sk] = _select12(v, Y, V0, V0 + n - 1, cyc, grid, cap=int(_os9.environ.get("AFIT_CAP", "8")))
                _json8.dump(list(self._cache[sk]), open(_f12, 'w'))
                cv, S, per, trail = self._cache[sk]
                msg = f"{self.label}: SELECT S={S} periods={per} | {' -> '.join(trail)}"
                _log12.info(msg)
                with open("/workspace/L/auto6.log", "a") as fh:
                    fh.write(f"{_os9.environ.get('AFIT_RUN', '')} {msg}\n")
            cv, S, per, trail = self._cache[sk]
            K = None if S is None else _knots11(V0, V0 + n - 1, S)
            if self.fit == "full10":
                per = [10.0, 5.0, 10.0 / 3, 2.5, 2.0]
            elif self.fit in ("wrong8", "cwrong8"):
                per = _WRONG12[:max(len(per), 1)]
            _log12.info("%s: S=%s periods=%s", self.label, S, per)
            self._cache[key] = (K, per, _fit11(v, Y, K, per))
        K, per, W = self._cache[key]
        vv = torch.tensor([V0 + i for i in range(ci, cj + 1)], dtype=torch.float64)
        out = (_b11(vv, K, per) @ W).to(start.device, start.dtype)
        out[0] = start; out[-1] = end
        return out


_orig_resolve_afit6 = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    new = [str(m) for m in path_modes_cfg if str(m).startswith("afit6_")]
    rest = [m for m in path_modes_cfg if str(m) not in new]
    out = _orig_resolve_afit6(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in new:
        _, fit, tag = lab.split("_")
        out.append(AFit6Mode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                             manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                             std_std=st[-2].featurizer._std, fit=fit, tag=tag))
    return out
