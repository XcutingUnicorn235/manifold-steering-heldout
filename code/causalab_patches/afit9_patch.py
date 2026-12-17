# 12-10 r17 (internal notes, not included) Part B). Appended AFTER afit8. Uses afit6's auto8 selection (same AFIT_RUN -> same sel12 file).
# afit9_<fit>_<tag>:
#   helix  : 3-step gap-2 path, middle = chart at v1 with the CV knots S and FIXED periods 2, 5, 10, 100 (Kantamneni & Tegmark)
#   lookup : 3-step gap-2 path, middle = CV knots S hats + one-hot units digit (10 columns), ridge fit on anchors
#   unit   : chimera sweep, n_steps = 2 + len(_OFF17); step k = hats + long periods (T > 10.5) at v1, short periods (T <= 10.5) at v2_k
#   allp   : chimera sweep, step k = hats at v1, ALL selected periods at v2_k (the r8 amendment A1 construction, with auto8)
#   v2_k = v1 + d_k, mirrored to v1 - d_k when outside [V0, V0 + n - 1].
_OFF17 = [-27, -23, -19, -17, -16, -14, -13, -12, -11, -9, -8, -7, -6, -4, -3, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 19, 23, 27]


def _b17_lookup(v, K):
    oh = torch.zeros(len(v), 10, dtype=torch.float64)
    oh[torch.arange(len(v)), (torch.round(v).long() % 10)] = 1.0
    return torch.cat([_hats11(v, K), oh], 1)


def _fit17_lookup(v, Y, K):
    B = _b17_lookup(v, K); G = B.T @ B; lam = 1e-3 * torch.trace(G) / G.shape[0]
    return torch.linalg.solve(G + lam * 1e-3 * torch.eye(G.shape[0], dtype=G.dtype), B.T @ Y)


@dataclass
class AFit9Mode(AFit6Mode):
    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        n = pca.shape[0]; anc = _json8.load(open(f"/workspace/L/a4_{self.tag}.json"))
        assert ci in anc and cj in anc and cj - ci == 2 and not any(ci < a < cj for a in anc)
        V0 = float(_os9.environ.get("AFIT_V0", "10"))
        if ("sel17", self.tag) not in self._cache:
            v = torch.tensor([V0 + a for a in anc], dtype=torch.float64); Y = pca[anc].double().cpu()
            f = f"/workspace/L/sel12_{_os9.environ.get('AFIT_RUN', '')}_{self.tag}_0.json"
            if _os9.path.exists(f):
                sel = tuple(_json8.load(open(f)))
            else:
                sel = _select12(v, Y, V0, V0 + n - 1, False, _GRID12 + [48.0, 60.0, 100.0], cap=8)
                _json8.dump(list(sel), open(f, "w"))
            cv, S, per, trail = sel; K = _knots11(V0, V0 + n - 1, S)
            short = [T for T in per if T <= 10.5]; long_ = [T for T in per if T > 10.5]
            self._cache[("sel17", self.tag)] = dict(
                K=K, per=per, short=short, long=long_, W=_fit11(v, Y, K, per),
                Wh=_fit11(v, Y, K, [2.0, 5.0, 10.0, 100.0]), Wl=_fit17_lookup(v, Y, K))
            with open("/workspace/L/auto9.log", "a") as fh:
                fh.write(f"{_os9.environ.get('AFIT_RUN', '')} {self.tag}: S={S} periods={per} short={short} long={long_}\n")
        c = self._cache[("sel17", self.tag)]; K, per, W = c["K"], c["per"], c["W"]
        v1 = V0 + ci + 1; vmax = V0 + n - 1
        t = lambda x: torch.tensor([x], dtype=torch.float64)
        if self.fit in ("helix", "lookup"):
            assert n_steps == 3
            mid = (_b11(t(v1), K, [2.0, 5.0, 10.0, 100.0]) @ c["Wh"]) if self.fit == "helix" else (_b17_lookup(t(v1), K) @ c["Wl"])
            return torch.stack([start, mid[0].to(start.device, start.dtype), end])
        assert n_steps == len(_OFF17) + 2, f"{self.label}: n_steps must be {len(_OFF17) + 2}"
        nh = len(K); idx = {T: nh + 2 * i for i, T in enumerate(per)}
        steps = [start]
        for d in _OFF17:
            v2 = v1 + d if V0 <= v1 + d <= vmax else v1 - d
            b1 = _b11(t(v1), K, per); b2 = _b11(t(v2), K, per); b = b1.clone()
            swap = c["short"] if self.fit == "unit" else per
            for T in swap:
                b[:, idx[T]:idx[T] + 2] = b2[:, idx[T]:idx[T] + 2]
            steps.append((b @ W)[0].to(start.device, start.dtype))
        steps.append(end)
        return torch.stack(steps)


_orig_resolve_afit9 = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    new = [str(m) for m in path_modes_cfg if str(m).startswith("afit9_")]
    rest = [m for m in path_modes_cfg if str(m) not in new]
    out = _orig_resolve_afit9(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in new:
        _, fit, tag = lab.split("_")
        out.append(AFit9Mode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                             manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                             std_std=st[-2].featurizer._std, fit=fit, tag=tag))
    return out
