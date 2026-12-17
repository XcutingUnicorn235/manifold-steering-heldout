# 2026-12-11 obsolete rerun C5: when AFIT_DUMP is set, save every afit path (PCA space) and the PCA centroids, for offline geometry.
def _wrap_dump(cls):
    _orig = cls.build_path
    def build_path(self, start, end, n_steps, **kw):
        out = _orig(self, start, end, n_steps, **kw)
        d = _os9.environ.get("AFIT_DUMP")
        if d:
            _os9.makedirs(d, exist_ok=True)
            pca = self._pca
            ci = int((pca.to(start.device, start.dtype) - start[None]).norm(dim=1).argmin())
            cj = int((pca.to(start.device, start.dtype) - end[None]).norm(dim=1).argmin())
            f = f"{d}/pca_{_os9.environ.get('AFIT_RUN', '')}.pt"
            if not _os9.path.exists(f):
                torch.save(pca.detach().float().cpu(), f)
            torch.save(out.detach().float().cpu(), f"{d}/path_{_os9.environ.get('AFIT_RUN', '')}_{self.label}_{ci}_{cj}.pt")
        return out
    cls.build_path = build_path
for _c in [c for c in list(globals().values()) if isinstance(c, type) and c.__name__.startswith("AFit") and c.__name__.endswith("Mode")]:
    if "build_path" in _c.__dict__:
        _wrap_dump(_c)
