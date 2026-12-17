# 12-09 round-9 ablation (internal notes, not included). Appended AFTER afit6. Cyclic tasks only (minutes2: 60 classes, AFIT_V0=0).
# afit7_<cfull|cnohour|cnodec|cwrong|spline|cent>_<tag>: cyclic piecewise-linear hats (spacing S chosen by closed-form LOO CV from
# {5, 6, 10, 12, 15, 20, 30}) jointly with up to 8 periods from the continuous grid {2.00, 2.05, ..., 30} U {40, 48, 60};
# cnohour removes the hour-cycle periods from the grid, cnodec removes the decimal ones; cwrong = cfull's S + same number of wrong periods.
_log13 = _lg4.getLogger("afit7_patch")
_GRID13 = [round(2.0 + 0.05 * i, 2) for i in range(561)] + [40.0, 48.0, 60.0]
_HOUR13 = lambda T: abs(T - 60) <= 1.0 or abs(T - 30) <= 1.0 or any(abs(T - c) <= 0.5 for c in (40.0, 20.0, 15.0, 12.0))
_DEC13 = lambda T: abs(T - 10) <= 0.25 or abs(T - 5) <= 0.25 or any(abs(T - c) <= 0.1 for c in (10.0 / 3, 2.5, 2.0))
_WRONG13 = [7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0, 31.0]


def _chats13(v, N, S):
    K = [S * j for j in range(int(round(N / S)))]
    cols = []
    for k in K:
        d = torch.remainder(v - k, N); d = torch.minimum(d, N - d)
        cols.append(torch.clamp(1 - d / S, min=0)[:, None])
    return torch.cat(cols, 1)


def _cb13(v, N, S, periods):
    cols = [_chats13(v, N, S)]
    for T in periods:
        cols += [torch.cos(2 * math.pi * v / T)[:, None], torch.sin(2 * math.pi * v / T)[:, None]]
    return torch.cat(cols, 1)


def _pen13(B, m):
    G = B.T @ B; lam = 1e-3 * torch.trace(G) / G.shape[0]
    P = 1e-6 * lam * torch.eye(G.shape[0], dtype=G.dtype)
    D = torch.zeros(m, B.shape[1], dtype=B.dtype)
    for i in range(m):  # cyclic second differences on the hat coefficients
        D[i, i], D[i, (i + 1) % m], D[i, (i + 2) % m] = 1, -2, 1
    return G, P + lam * D.T @ D


def _cv13(v, Y, N, S, periods):
    B = _cb13(v, N, S, periods); G, P = _pen13(B, int(round(N / S)))
    H = B @ torch.linalg.solve(G + P, B.T); R = Y - H @ Y
    e = R / (1 - torch.diagonal(H)).clamp_min(1e-9)[:, None]
    return float((e ** 2).sum())


def _fit13(v, Y, N, S, periods):
    B = _cb13(v, N, S, periods); G, P = _pen13(B, int(round(N / S)))
    return torch.linalg.solve(G + P, B.T @ Y)


def _select13(v, Y, N, grid, cap=8):
    best = None
    for S in (5.0, 6.0, 10.0, 12.0, 15.0, 20.0, 30.0):
        if N / S > len(v) - 2:
            continue
        chosen = []; cur = _cv13(v, Y, N, S, []); trail = [f"S={S} none {cur:.1f}"]
        while len(chosen) < cap:
            sc = {T: _cv13(v, Y, N, S, chosen + [T]) for T in grid if all(abs(T - c) > 0.01 for c in chosen)}
            T = min(sc, key=sc.get)
            if sc[T] > 0.98 * cur:
                break
            chosen.append(T); cur = sc[T]; trail.append(f"+{T} {cur:.1f}")
        if best is None or cur < best[0]:
            best = (cur, S, chosen, trail)
    return best


@dataclass
class AFit7Mode(AFit4Mode):
    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        if self.fit in ("spline", "cent"):
            return super().build_path(start, end, n_steps, manifold_obj=manifold_obj, oversteer_frac=oversteer_frac,
                                      oversteer_steps=oversteer_steps)
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        n = pca.shape[0]; anc = _json8.load(open(f"/workspace/L/a4_{self.tag}.json"))
        assert ci in anc and cj in anc and cj > ci and not any(ci < a < cj for a in anc) and n_steps == cj - ci + 1, \
            f"{self.label}: pair ({ci},{cj}) must be consecutive anchors and n_steps {n_steps} == gap+1"
        V0 = float(_os9.environ.get("AFIT_V0", "0")); N = float(n)
        key = (self.fit, self.tag)
        if key not in self._cache:
            v = torch.tensor([V0 + a for a in anc], dtype=torch.float64); Y = pca[anc].double().cpu()
            base = "cfull" if self.fit == "cwrong" else self.fit
            grid = [T for T in _GRID13 if not (base == "cnohour" and _HOUR13(T)) and not (base == "cnodec" and _DEC13(T))]
            f = f"/workspace/L/sel13_{_os9.environ.get('AFIT_RUN', '')}_{self.tag}_{base}.json"
            if _os9.path.exists(f):
                sel = tuple(_json8.load(open(f)))
            else:
                sel = _select13(v, Y, N, grid); _json8.dump(list(sel), open(f, "w"))
                msg = f"{self.label}: SELECT[{base}] S={sel[1]} periods={sel[2]} | {' -> '.join(sel[3])}"
                _log13.info(msg)
                with open("/workspace/L/auto7.log", "a") as fh:
                    fh.write(f"{_os9.environ.get('AFIT_RUN', '')} {msg}\n")
            cv, S, per, trail = sel
            if self.fit == "cwrong":
                per = _WRONG13[:max(len(per), 1)]
            _log13.info("%s: S=%s periods=%s", self.label, S, per)
            self._cache[key] = (S, per, _fit13(v, Y, N, S, per))
        S, per, W = self._cache[key]
        vv = torch.tensor([V0 + i for i in range(ci, cj + 1)], dtype=torch.float64)
        out = (_cb13(vv, N, S, per) @ W).to(start.device, start.dtype)
        out[0] = start; out[-1] = end
        return out


_orig_resolve_afit7 = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    new = [str(m) for m in path_modes_cfg if str(m).startswith("afit7_")]
    rest = [m for m in path_modes_cfg if str(m) not in new]
    out = _orig_resolve_afit7(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in new:
        _, fit, tag = lab.split("_")
        out.append(AFit7Mode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                             manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                             std_std=st[-2].featurizer._std, fit=fit, tag=tag))
    return out
