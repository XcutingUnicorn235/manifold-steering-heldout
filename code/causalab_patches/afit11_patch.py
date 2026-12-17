# 12-11 fx1 (internal notes, not included). Appended AFTER afit10. Capacity-matched decomposition of R3 + lookup-chart chimera.
# Uses afit6's auto8 selection (same AFIT_RUN -> same sel12 file). afit11_<fit>_<tag>:
#   smooth : 3-step gap-2 path, middle = CV knots S hats only (no periodic part)
#   f10    : hats + full period-10 Fourier series (10, 5, 10/3, 2.5, 2) fitted with _fit11 (= afit6 full10)
#   lk100  : hats + one-hot units digit + cos/sin period 100 (= K&T helix + all period-10 harmonics), ridge as afit9 lookup
#   dec    : hats + auto8's selected periods <= 10.5 only (auto8 without its long periods), _fit11
#   lklong : hats + one-hot units digit + auto8's selected periods > 10.5 (lookup + auto8's long periods), ridge as afit9 lookup
#   lkunit : chimera sweep (n_steps = 32), step k = hats at v1 + one-hot units digit of v2_k (lookup chart's composite point)
_OFF19 = [-27, -23, -19, -17, -16, -14, -13, -12, -11, -9, -8, -7, -6, -4, -3, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 19, 23, 27]


def _b19_lk(v, K, periods, u=None):
    uu = torch.round(v).long() % 10 if u is None else u
    oh = torch.zeros(len(v), 10, dtype=torch.float64); oh[torch.arange(len(v)), uu] = 1.0
    cols = [_hats11(v, K), oh]
    for T in periods:
        cols += [torch.cos(2 * math.pi * v / T)[:, None], torch.sin(2 * math.pi * v / T)[:, None]]
    return torch.cat(cols, 1)


def _fit19_lk(v, Y, K, periods):
    B = _b19_lk(v, K, periods); G = B.T @ B; lam = 1e-3 * torch.trace(G) / G.shape[0]
    return torch.linalg.solve(G + lam * 1e-3 * torch.eye(G.shape[0], dtype=G.dtype), B.T @ Y)


@dataclass
class AFit11Mode(AFit6Mode):
    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        n = pca.shape[0]; anc = _json8.load(open(f"/workspace/L/a4_{self.tag}.json"))
        assert ci in anc and cj in anc and cj - ci == 2 and not any(ci < a < cj for a in anc)
        V0 = float(_os9.environ.get("AFIT_V0", "10"))
        if ("sel19", self.tag) not in self._cache:
            v = torch.tensor([V0 + a for a in anc], dtype=torch.float64); Y = pca[anc].double().cpu()
            f = f"/workspace/L/sel12_{_os9.environ.get('AFIT_RUN', '')}_{self.tag}_0.json"
            if _os9.path.exists(f):
                sel = tuple(_json8.load(open(f)))
            else:
                sel = _select12(v, Y, V0, V0 + n - 1, False, _GRID12 + [48.0, 60.0, 100.0], cap=8)
                _json8.dump(list(sel), open(f, "w"))
            cv, S, per, trail = sel; K = _knots11(V0, V0 + n - 1, S)
            short = [T for T in per if T <= 10.5]; long_ = [T for T in per if T > 10.5]
            self._cache[("sel19", self.tag)] = dict(
                K=K, short=short, long=long_, Ws=_fit11(v, Y, K, []), Wf=_fit11(v, Y, K, [10.0, 5.0, 10.0 / 3, 2.5, 2.0]),
                Wd=_fit11(v, Y, K, short), W100=_fit19_lk(v, Y, K, [100.0]), Wll=_fit19_lk(v, Y, K, long_), Wl=_fit19_lk(v, Y, K, []))
            with open("/workspace/L/auto11.log", "a") as fh:
                fh.write(f"{_os9.environ.get('AFIT_RUN', '')} {self.tag}: S={S} periods={per} short={short} long={long_}\n")
        c = self._cache[("sel19", self.tag)]; K = c["K"]
        v1 = V0 + ci + 1; vmax = V0 + n - 1
        t = lambda x: torch.tensor([x], dtype=torch.float64)
        if self.fit != "lkunit":
            assert n_steps == 3
            if self.fit == "smooth": mid = _b11(t(v1), K, []) @ c["Ws"]
            elif self.fit == "f10": mid = _b11(t(v1), K, [10.0, 5.0, 10.0 / 3, 2.5, 2.0]) @ c["Wf"]
            elif self.fit == "dec": mid = _b11(t(v1), K, c["short"]) @ c["Wd"]
            elif self.fit == "lk100": mid = _b19_lk(t(v1), K, [100.0]) @ c["W100"]
            elif self.fit == "lklong": mid = _b19_lk(t(v1), K, c["long"]) @ c["Wll"]
            else: raise ValueError(self.fit)
            return torch.stack([start, mid[0].to(start.device, start.dtype), end])
        assert n_steps == len(_OFF19) + 2, f"{self.label}: n_steps must be {len(_OFF19) + 2}"
        steps = [start]
        for d in _OFF19:
            v2 = v1 + d if V0 <= v1 + d <= vmax else v1 - d
            b = _b19_lk(t(v1), K, [], u=torch.tensor([int(round(v2)) % 10]))
            steps.append((b @ c["Wl"])[0].to(start.device, start.dtype))
        steps.append(end)
        return torch.stack(steps)


_orig_resolve_afit11 = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    new = [str(m) for m in path_modes_cfg if str(m).startswith("afit11_")]
    rest = [m for m in path_modes_cfg if str(m) not in new]
    out = _orig_resolve_afit11(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in new:
        _, fit, tag = lab.split("_")
        out.append(AFit11Mode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                              manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                              std_std=st[-2].featurizer._std, fit=fit, tag=tag))
    return out
