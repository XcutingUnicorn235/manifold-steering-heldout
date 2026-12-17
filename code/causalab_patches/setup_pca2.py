# 12-11 fix1211 fx4: generalise the anchors-only PCA switch (setup_pca.py) to non-numeric classes. Run AFTER setup_pca.py. If
# AFIT_CLASSES (json list of class labels in pipeline order) is set, class index = position of the result label in that list;
# otherwise unchanged (int(result) - AFIT_V0). Idempotent.
p = "causalab/analyses/subspace/pca.py"; s = open(p).read()
old = 'int(ex["input"]["result"]) - _v0 in _anc'
if "_afit_idx" not in s:
    assert s.count(old) == 1
    s = s.replace(old, '_afit_idx(ex["input"]["result"], _v0) in _anc')
    s += '''


def _afit_idx(r, v0):
    import json as _j2, os as _o2
    if _o2.environ.get("AFIT_CLASSES"):
        return _j2.load(open(_o2.environ["AFIT_CLASSES"])).index(str(r).strip())
    return int(r) - v0
'''
    open(p, "w").write(s); print("pca.py patched (AFIT_CLASSES)")
