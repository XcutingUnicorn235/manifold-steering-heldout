# 12-09 round-11: anchors-only PCA switch (AFIT_PCA_ANCHORS = json list of class indices; class index = int(result) - AFIT_V0). Idempotent.
p = "causalab/analyses/subspace/pca.py"; s = open(p).read()
if "AFIT_PCA_ANCHORS" not in s:
    a = "    svd_results = compute_svd(\n        raw_features_dict,"
    assert s.count(a) == 1
    s = s.replace(a, '''    _sv_in = raw_features_dict
    if os.environ.get("AFIT_PCA_ANCHORS"):
        import json as _j
        _anc = set(_j.load(open(os.environ["AFIT_PCA_ANCHORS"])))
        _v0 = int(os.environ.get("AFIT_V0", "10"))
        _m = torch.tensor([int(ex["input"]["result"]) - _v0 in _anc for ex in train_dataset])
        _sv_in = {k: v[_m.to(v.device)] for k, v in raw_features_dict.items()}
        logger.info("AFIT anchors-only PCA: fitted on %d of %d samples", int(_m.sum()), len(_m))
    svd_results = compute_svd(
        _sv_in,''')
    if "\nimport os" not in s:
        s = "import os\n" + s
    open(p, "w").write(s); print("pca.py patched")
