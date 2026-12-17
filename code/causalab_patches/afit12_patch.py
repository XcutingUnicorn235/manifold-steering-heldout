# 12-11 fix1211 G9 (internal notes, not included), fx3). Appended AFTER afit11. Learned-frequency chart (Stefanik-style: periods are
# continuous parameters fitted by gradient descent, no grid): afit12_<lfreq8|lfreq4>_<tag>. Same CV knots S as auto8 (read from the
# sel12 file written by afit6_auto8 in the same call, else selected here); M = 8 or 4 periods, each initialised log-uniform in
# [2, 100] (20 restarts, torch.Generator seed 0), parameterised as log T, optimised with Adam (300 steps, lr .05) on the ridge
# variable-projection residual of the anchor centroids (coefficients solved in closed form at every step). The restart with the
# lowest closed-form LOO CV (_cvfast12) is kept. Path between consecutive anchors evaluates the fitted chart, as afit6.
_log20 = _lg4.getLogger("afit12_patch")


def _b20(v, K, logT):
    cols = [_hats11(v, K)] if K is not None else [torch.ones_like(v)[:, None]]
    T = torch.exp(logT)
    ang = 2 * math.pi * v[:, None] / T[None, :]
    return torch.cat(cols + [torch.cos(ang), torch.sin(ang)], 1)


def _learn20(v, Y, K, M):
    g = torch.Generator().manual_seed(0); best = None
    for r in range(20):
        logT = (math.log(2.0) + (math.log(100.0) - math.log(2.0)) * torch.rand(M, generator=g, dtype=torch.float64)).requires_grad_(True)
        opt = torch.optim.Adam([logT], lr=0.05)
        for it in range(300):
            B = _b20(v, K, logT); G = B.T @ B; lam = 1e-3 * torch.trace(G).detach() / G.shape[0]
            W = torch.linalg.solve(G + lam * torch.eye(G.shape[0], dtype=G.dtype), B.T @ Y)
            loss = ((Y - B @ W) ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                logT.clamp_(math.log(2.0), math.log(200.0))
        per = sorted(round(float(t), 3) for t in torch.exp(logT.detach()))
        cv = _cvfast12(v, Y, K, per, False)
        if best is None or cv < best[0]:
            best = (cv, per, float(loss))
    return best


class AFit12Mode(AFit6Mode):
    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        n = pca.shape[0]; anc = _json8.load(open(f"/workspace/L/a4_{self.tag}.json"))
        assert ci in anc and cj in anc and cj > ci and not any(ci < a < cj for a in anc) and n_steps == cj - ci + 1
        V0 = float(_os9.environ.get("AFIT_V0", "10")); key = (self.fit, self.tag)
        if key not in self._cache:
            v = torch.tensor([V0 + a for a in anc], dtype=torch.float64); Y = pca[anc].double().cpu()
            f = f"/workspace/L/sel12_{_os9.environ.get('AFIT_RUN', '')}_{self.tag}_0.json"
            if _os9.path.exists(f):
                sel = tuple(_json8.load(open(f)))
            else:
                sel = _select12(v, Y, V0, V0 + n - 1, False, _GRID12 + [48.0, 60.0, 100.0]); _json8.dump(list(sel), open(f, "w"))
            S = sel[1]; K = None if S is None else _knots11(V0, V0 + n - 1, S)
            M = int(self.fit.replace("lfreq", ""))
            cv, per, loss = _learn20(v, Y, K, M)
            msg = f"{_os9.environ.get('AFIT_RUN', '')} {self.label}: S={S} learned periods={per} cv={cv:.1f} (auto8 cv={sel[0]:.1f} periods={sel[2]})"
            _log20.info(msg)
            with open("/workspace/L/lfreq.log", "a") as fh:
                fh.write(msg + "\n")
            self._cache[key] = (K, per, _fit11(v, Y, K, per))
        K, per, W = self._cache[key]
        vv = torch.tensor([V0 + i for i in range(ci, cj + 1)], dtype=torch.float64)
        out = (_b11(vv, K, per) @ W).to(start.device, start.dtype)
        out[0] = start; out[-1] = end
        return out


_orig_resolve_afit12 = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    new = [str(m) for m in path_modes_cfg if str(m).startswith("afit12_")]
    rest = [m for m in path_modes_cfg if str(m) not in new]
    out = _orig_resolve_afit12(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in new:
        _, fit, tag = lab.split("_")
        out.append(AFit12Mode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                              manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                              std_std=st[-2].featurizer._std, fit=fit, tag=tag))
    return out
