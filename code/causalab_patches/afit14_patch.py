# 2026-12-11 obsolete rerun G7 (internal notes, not included). Appended AFTER afit11. Hours (24 classes, cyclic, hours2 preset).
# afit14_<hfull|hnodec|hwrong>_<tag>: cyclic piecewise-linear hats on the 24-circle, spacing S chosen by closed-form LOO CV from
# {3, 4, 6, 8, 12}, jointly with up to 4 periods (12 anchors) from {2.00, 2.05, ..., 12.00} U {24} (stop at < 2% CV gain).
# hnodec = same with the decimal periods (10, 5, 10/3, 2.5, 2; +-10%) removed from the grid; hwrong = hfull's S + as many wrong periods.
_GRID14 = [round(2.0 + 0.05 * i, 2) for i in range(201)] + [24.0]
_DEC14W = lambda T: any(abs(T - c) <= 0.1 * c for c in (10.0, 5.0, 10.0 / 3, 2.5, 2.0))
_WRONG14 = [7.0, 11.0, 13.0, 17.0]


def _select14(v, Y, N, grid, cap=4):
    best = None
    for S in (3.0, 4.0, 6.0, 8.0, 12.0):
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
class AFit14Mode(AFit4Mode):
    def build_path(self, start, end, n_steps, *, manifold_obj=None, oversteer_frac=0.0, oversteer_steps=0):
        pca = self._pca.to(start.device, start.dtype)
        ci = int((pca - start[None]).norm(dim=1).argmin()); cj = int((pca - end[None]).norm(dim=1).argmin())
        n = pca.shape[0]; anc = _json8.load(open(f"/workspace/L/a4_{self.tag}.json"))
        assert ci in anc and cj in anc and cj > ci and not any(ci < a < cj for a in anc) and n_steps == cj - ci + 1, \
            f"{self.label}: pair ({ci},{cj}) must be consecutive anchors and n_steps {n_steps} == gap+1"
        N = float(n); key = (self.fit, self.tag)
        if key not in self._cache:
            v = torch.tensor([float(a) for a in anc], dtype=torch.float64); Y = pca[anc].double().cpu()
            base = "hfull" if self.fit == "hwrong" else self.fit
            grid = [T for T in _GRID14 if not (base == "hnodec" and _DEC14W(T))]
            f = f"/workspace/L/sel14_{_os9.environ.get('AFIT_RUN', '')}_{self.tag}_{base}.json"
            if _os9.path.exists(f):
                sel = tuple(_json8.load(open(f)))
            else:
                sel = _select14(v, Y, N, grid); _json8.dump(list(sel), open(f, "w"))
                with open("/workspace/L/auto14.log", "a") as fh:
                    fh.write(f"{_os9.environ.get('AFIT_RUN', '')} {self.label}: SELECT[{base}] S={sel[1]} periods={sel[2]} | {' -> '.join(sel[3])}\n")
            cv, S, per, trail = sel
            if self.fit == "hwrong":
                per = _WRONG14[:max(len(per), 1)]
            self._cache[key] = (S, per, _fit13(v, Y, N, S, per))
        S, per, W = self._cache[key]
        vv = torch.tensor([float(i) for i in range(ci, cj + 1)], dtype=torch.float64)
        out = (_cb13(vv, N, S, per) @ W).to(start.device, start.dtype)
        out[0] = start; out[-1] = end
        return out


_orig_resolve_afit14 = resolve_path_modes


def resolve_path_modes(path_modes_cfg: list, composed_featurizer: ComposedFeaturizer | None = None) -> list[PathMode]:
    new = [str(m) for m in path_modes_cfg if str(m).startswith("afit14_")]
    rest = [m for m in path_modes_cfg if str(m) not in new]
    out = _orig_resolve_afit14(rest, composed_featurizer) if rest else []
    st = composed_featurizer.stages
    for lab in new:
        _, fit, tag = lab.split("_")
        out.append(AFit14Mode(label=lab, centroid_space="pca", path_kind="linear", featurizer_override=st[0],
                              manifold=st[-1].featurizer.manifold, std_mean=st[-2].featurizer._mean,
                              std_std=st[-2].featurizer._std, fit=fit, tag=tag))
    return out
