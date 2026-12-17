# 12-10 r18 (internal notes, not included). Appended AFTER afit9. Any n_steps (dense paths); the path parameter is the value
# coordinate v(t) = V0 + ci + t (cj - ci), t = linspace(0, 1, n_steps). Anchors /workspace/L/a4_<tag>.json (class idx).
# afit10_<fit>_<tag>:
#   spline : authors' spline refit on the anchors, decoded along the straight u-line (u = value) between the two anchors
#   chord  : straight line between the two endpoint centroids
#   auto8  : afit6 auto8 chart (same sel12 file via AFIT_RUN)       wrong8 : same S, periods 7, 11, 13, ... (same count)
#   nodec  : CV selection (as auto8, cap 8) on the grid with +-10% windows around 10, 5, 10/3, 2.5, 2 removed
#   gp     : Gaussian-kernel ridge (GP posterior mean, constant mean) on the anchors, length scale and ridge by closed-form LOO
#   cent   : piecewise-linear through the TRUE centroids of classes ci..cj (oracle; uses held-out centroids)
#   lookup : hats (auto8's S) + one-hot units digit of round(v) (readout-only; only the nominal step is meaningful)
#   d10 / d5 / d3 / d25 / d2 / dall : auto8 refit without its selected periods in that family (leave-one-period-out)
#   fspline / fsmooth / fauto : FULL-DATA arm (tag 'full', anchors = all classes): authors' all-class spline (no refit),
#            decade-knot hats only (S = 10, no periods), auto8 selection on all classes. Pairs need not be consecutive anchors.
_log18 = _lg4.getLogger("afit10_patch")
_FAM18 = {"d10": lambda T: abs(T - 10) <= 0.5, "d5": lambda T: abs(T - 5) <= 0.25, "d3": lambda T: abs(T - 10 / 3) <= 0.17,
          "d25": lambda T: abs(T - 2.5) <= 0.125, "d2": lambda T: abs(T - 2) <= 0.1, "dall": lambda T: _DECW14(T)}


def _gp18_fit(v, Y):
    ym = Y.mean(0, keepdim=True); Yc = Y - ym; best = None
    for ell in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0):
        Kx = torch.exp(-0.5 * (v[:, None] - v[None]) ** 2 / ell ** 2)
        for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            H = Kx @ torch.linalg.inv(Kx + lam * torch.eye(len(v), dtype=v.dtype))
            e = (Yc - H @ Yc) / (1 - torch.diagonal(H)).clamp_min(1e-9)[:, None]
            cv = float((e[1:-1] ** 2).sum())
            if best is None or cv < best[0]:
                best = (cv, ell, lam)
    cv, ell, lam = best
    Kx = torch.exp(-0.5 * (v[:, None] - v[None]) ** 2 / ell ** 2)
    alpha = torch.linalg.solve(Kx + lam * torch.eye(len(v), dtype=v.dtype), Yc)
    return dict(v=v, ym=ym, alpha=alpha, ell=ell, lam=lam, cv=cv)


def _gp18_pred(g, vv):
    return torch.exp(-0.5 * (vv[:, None] - g["v"][None]) ** 2 / g["ell"] ** 2) @ g["alpha"] + g["ym"]


@dataclass
class AFit10Mode(AFit6Mode):
    def _sel(self, key, v, Y, grid, cap=8):
        f = f"/workspace/L/sel18_{_os9.environ.get('AFIT_RUN', '')}_{self.tag}_{key}.json"
        if key == "auto":   # share afit6's selection file when it exists (same AFIT_RUN)
            f6 = f"/workspace/L/sel12_{_os9.environ.get('AFIT_RUN', '')}_{self.tag}_0.json"
            if _os9.path.exists(f6):
                f = f6
        if _os9.path.exists(f):
            return tuple(_json8.load(open(f)))
        sel = _select12(v, Y, float(v.min()), float(v.max()), False, grid, cap=cap)
        _json8.dump(list(sel), open(f, "w"))
        with open("/workspace/L/auto18.log", "a") as fh:
            fh.write(f"{_os9.environ.get('AFIT_RUN', '')} {self.tag} SELECT[{key}] S={sel[1]} periods={sel[2]} | {' -> '.join(sel[3])}\n")
        return sel

    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        n = pca.shape[0]; V0 = float(_os9.environ.get("AFIT_V0", "10")); full = self.tag == "full"
        anc = list(range(n)) if full else _json8.load(open(f"/workspace/L/a4_{self.tag}.json"))
        assert ci in anc and cj in anc and cj > ci, f"{self.label}: endpoints must be anchors"
        if not full:
            assert not any(ci < a < cj for a in anc), f"{self.label}: pair ({ci},{cj}) must be consecutive anchors"
        t = torch.linspace(0, 1, n_steps, dtype=torch.float64)
        vv = V0 + ci + t * (cj - ci)
        v = torch.tensor([V0 + a for a in anc], dtype=torch.float64); Y = pca[anc].double().cpu()
        cps = self.manifold.control_points; fit = self.fit
        if fit in ("spline", "fspline"):
            if (fit, self.tag) not in self._cache:
                from causalab.methods.spline.manifold import SplineManifold
                m = self.manifold
                self._cache[(fit, self.tag)] = m if fit == "fspline" else SplineManifold(
                    control_points=m.control_points[anc].clone(), target_points=m.target_points[anc].clone(),
                    intrinsic_dim=m._intrinsic_dim, ambient_dim=m._ambient_dim, smoothness=m.smoothness,
                    periodic_dims=list(m._periodic_dims) or None, periods=list(m._periods) or None,
                    spline_method=m.spline_method, sphere_project=m._sphere_project).to(cps.device)
            a = torch.linspace(0, 1, n_steps, device=cps.device, dtype=cps.dtype)
            u = cps[ci][None] + a[:, None] * (cps[cj] - cps[ci])[None]
            out = self._decode(self._cache[(fit, self.tag)], u).to(start.device, start.dtype)
        elif fit == "chord":
            out = (start[None] + t.to(start.device, start.dtype)[:, None] * (end - start)[None]).clone()
        elif fit == "cent":
            x = t * (cj - ci); k = torch.clamp(x.floor().long(), 0, cj - ci - 1); w = (x - k).to(pca.dtype)
            P = pca[ci:cj + 1]; k = k.to(P.device)
            out = (P[k] * (1 - w[:, None].to(P.device)) + P[k + 1] * w[:, None].to(P.device)).to(start.device, start.dtype)
        elif fit == "gp":
            if (fit, self.tag) not in self._cache:
                g = _gp18_fit(v, Y); self._cache[(fit, self.tag)] = g
                with open("/workspace/L/auto18.log", "a") as fh:
                    fh.write(f"{_os9.environ.get('AFIT_RUN', '')} {self.tag} GP ell={g['ell']} lam={g['lam']} cv={g['cv']:.1f}\n")
            out = _gp18_pred(self._cache[(fit, self.tag)], vv).to(start.device, start.dtype)
        else:
            if (fit, self.tag) not in self._cache:
                grid_all = _GRID12 + [48.0, 60.0, 100.0]
                if fit == "fsmooth":
                    S, per = 10.0, []
                elif fit == "nodec":
                    _, S, per, _ = self._sel("nodec", v, Y, [T for T in grid_all if not _DECW14(T)])
                else:
                    _, S, per, _ = self._sel("auto", v, Y, grid_all)
                    if fit == "wrong8":
                        per = _WRONG12[:max(len(per), 1)]
                    elif fit in _FAM18:
                        per = [T for T in per if not _FAM18[fit](T)]
                K = _knots11(V0, V0 + n - 1, S)
                Wt = _fit17_lookup(v, Y, K) if fit == "lookup" else _fit11(v, Y, K, per)
                self._cache[(fit, self.tag)] = (K, per, Wt)
                with open("/workspace/L/auto18.log", "a") as fh:
                    fh.write(f"{_os9.environ.get('AFIT_RUN', '')} {self.tag} {fit}: S={S} periods={per}\n")
            K, per, Wt = self._cache[(fit, self.tag)]
            B = _b17_lookup(vv, K) if fit == "lookup" else _b11(vv, K, per)
            out = (B @ Wt).to(start.device, start.dtype)
        out[0] = start; out[-1] = end
        return out


_orig_resolve_afit10 = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    new = [str(m) for m in path_modes_cfg if str(m).startswith("afit10_")]
    rest = [m for m in path_modes_cfg if str(m) not in new]
    out = _orig_resolve_afit10(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in new:
        _, fit, tag = lab.split("_")
        out.append(AFit10Mode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                              manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                              std_std=st[-2].featurizer._std, fit=fit, tag=tag))
    return out
