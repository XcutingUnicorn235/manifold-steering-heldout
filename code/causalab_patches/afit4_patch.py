# 12-09 round-7 soundness bundle + hours retry (internal notes, not included), (internal notes, not included). Appended AFTER afit3.
# afit4_<spline|auto|wrong|cent>_<tag>: anchors /workspace/L/a4_<tag>.json (class idx); coordinate v = idx + AFIT_V0 (default 10).
# auto: knot spacing S (CV over AFIT_S list) jointly with greedy periods from a continuous grid; AFIT_CYC=1 -> no hats (constant only).
_log11 = _lg4.getLogger("afit4_patch")
_GRID11 = [2.0 + 0.25 * i for i in range(113)] + [48.0, 100.0]
_WRONG11 = [7.0, 11.0, 13.0, 17.0]


def _knots11(vmin, vmax, S):
    k = [vmin + S * i for i in range(int((vmax - vmin) // S) + 1)]
    if vmax - k[-1] > 1e-9:
        k.append(vmax)
    return torch.tensor(k, dtype=torch.float64)


def _hats11(v, K):
    cols = []
    for j in range(len(K)):
        c = torch.zeros_like(v)
        if j > 0:
            m = (v >= K[j - 1]) & (v <= K[j]); c[m] = ((v[m] - K[j - 1]) / (K[j] - K[j - 1]))
        if j < len(K) - 1:
            m = (v >= K[j]) & (v <= K[j + 1]); c[m] = torch.maximum(c[m], (K[j + 1] - v[m]) / (K[j + 1] - K[j]))
        cols.append(c[:, None])
    return torch.cat(cols, 1)


def _b11(v, K, periods):
    cols = [_hats11(v, K)] if K is not None else [torch.ones_like(v)[:, None]]
    for T in periods:
        cols += [torch.cos(2 * math.pi * v / T)[:, None], torch.sin(2 * math.pi * v / T)[:, None]]
    return torch.cat(cols, 1)


def _fit11(v, Y, K, periods):
    B = _b11(v, K, periods); G = B.T @ B; lam = 1e-3 * torch.trace(G) / G.shape[0]
    P = 1e-6 * lam * torch.eye(G.shape[0], dtype=G.dtype)
    if K is not None and len(K) > 2:
        D = torch.zeros(len(K) - 2, B.shape[1], dtype=B.dtype)
        for i in range(len(K) - 2):
            D[i, i], D[i, i + 1], D[i, i + 2] = 1, -2, 1
        P = P + lam * D.T @ D
    return torch.linalg.solve(G + P, B.T @ Y)


def _cv11(v, Y, K, periods, cyc):
    e = 0.0; idx = range(len(v)) if cyc else range(1, len(v) - 1)
    for i in idx:
        m = torch.ones(len(v), dtype=torch.bool); m[i] = False
        e += float(((_b11(v[i:i + 1], K, periods) @ _fit11(v[m], Y[m], K, periods) - Y[i]) ** 2).sum())
    return e


def _select11(v, Y, vmin, vmax, cyc):
    Ss = [None] if cyc else [float(x) for x in _os9.environ.get("AFIT_S", "5,10,15,20,30,45,90").split(",")]
    best = None
    for S in Ss:
        K = None if S is None else _knots11(vmin, vmax, S)
        if K is not None and len(K) > len(v) - 2:
            continue
        chosen = []; cur = _cv11(v, Y, K, [], cyc); trail = [f"S={S} none {cur:.1f}"]
        while len(chosen) < 4:
            sc = {T: _cv11(v, Y, K, chosen + [T], cyc) for T in _GRID11 if all(abs(T - c) > 0.01 for c in chosen)}
            T = min(sc, key=sc.get)
            if sc[T] > 0.98 * cur:
                break
            chosen.append(T); cur = sc[T]; trail.append(f"+{T} {cur:.1f}")
        if best is None or cur < best[0]:
            best = (cur, S, chosen, trail)
    return best


@dataclass
class AFit4Mode(LeaveOneOutMode):
    fit: str = "auto"
    tag: str = "s0"

    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        n = pca.shape[0]; anc = _json8.load(open(f"/workspace/L/a4_{self.tag}.json"))
        assert ci in anc and cj in anc and cj > ci and not any(ci < a < cj for a in anc) and n_steps == cj - ci + 1, \
            f"{self.label}: pair ({ci},{cj}) must be consecutive anchors and n_steps {n_steps} == gap+1"
        V0 = float(_os9.environ.get("AFIT_V0", "10")); cyc = _os9.environ.get("AFIT_CYC", "0") == "1"
        key = (self.fit, self.tag); cps = self.manifold.control_points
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
            elif self.fit == "cent":
                self._cache[key] = None
            else:
                v = torch.tensor([V0 + a for a in anc], dtype=torch.float64); Y = pca[anc].double().cpu()
                sk = ("sel", self.tag)
                if sk not in self._cache:
                    self._cache[sk] = _select11(v, Y, V0, V0 + n - 1, cyc)
                cv, S, per, trail = self._cache[sk]
                K = None if S is None else _knots11(V0, V0 + n - 1, S)
                if self.fit == "auto":
                    va = torch.tensor([V0 + i for i in range(n)], dtype=torch.float64); Ya = pca.double().cpu()
                    def r2(B):
                        W = torch.linalg.pinv(B) @ Ya; return 1 - float(((B @ W - Ya) ** 2).sum() / ((Ya - Ya.mean(0)) ** 2).sum())
                    r_s = r2(_b11(va, K, [])); r_p = r2(_b11(va, K, per))
                    msg = f"{self.label}: AUTO S={S} periods={per} | {' -> '.join(trail)} | all-class R2 smooth {r_s:.3f} smooth+periodic {r_p:.3f}"
                    _log11.info(msg)
                    with open("/workspace/L/auto4.log", "a") as fh:
                        fh.write(f"{_os9.environ.get('AFIT_RUN', '')} {msg}\n")
                else:
                    per = _WRONG11[:max(len(per), 1)]
                    _log11.info("%s: WRONG S=%s periods=%s", self.label, S, per)
                self._cache[key] = (K, per, _fit11(v, Y, K, per))
        if self.fit == "spline":
            a = torch.linspace(0, 1, n_steps, device=cps.device, dtype=cps.dtype)
            u = cps[ci][None] + a[:, None] * (cps[cj] - cps[ci])[None]
            out = self._decode(self._cache[key], u).to(start.device, start.dtype)
        elif self.fit == "cent":
            out = pca[ci:cj + 1].clone()
        else:
            K, per, W = self._cache[key]
            vv = torch.tensor([V0 + i for i in range(ci, cj + 1)], dtype=torch.float64)
            out = (_b11(vv, K, per) @ W).to(start.device, start.dtype)
        out[0] = start; out[-1] = end
        return out


_orig_resolve_afit4 = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    new = [str(m) for m in path_modes_cfg if str(m).startswith("afit4_")]
    rest = [m for m in path_modes_cfg if str(m) not in new]
    out = _orig_resolve_afit4(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in new:
        _, fit, tag = lab.split("_")
        out.append(AFit4Mode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                             manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                             std_std=st[-2].featurizer._std, fit=fit, tag=tag))
    return out
