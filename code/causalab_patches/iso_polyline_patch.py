# Appended to causalab/methods/scores/isometry.py on the pod (12-08, control C3).
# The shipped _compute_and_save_isometry maps every non-"geometric" mode to "linear"
# (main.py: iso_path_mode = "geometric" if pm.label == "geometric" else "linear"), so the
# isometry it reported for polyline / polyline_shufN was just the linear chord's number.
# This adds the polyline metric: same vertex set, same D_Y, same same-geodesic exclusion as the
# original; only D_X changes to the distance ALONG the polyline through the centroids
# (walk order = concept order, or a seeded random order; shorter way round if cyclic).
# Vertices are projected onto the polyline (interior vertices lie on the spline, not on the
# polyline); the projection residual is logged so the approximation can be judged.
import os as _os2
import numpy as _np2

_orig_compute_iso = compute_isometry_from_manifolds


def _polyline_walk(W, label):
    if label == "polyline":
        return list(range(W))
    seed = int(label[len("polyline_shuf"):])
    perm = _np2.random.RandomState(seed).permutation(W)   # same rule as OrderedPolylineMode
    order = [0] * W
    for p, node in enumerate(perm):
        order[int(node)] = p
    walk = [None] * W
    for node, p in enumerate(order):
        walk[p] = node
    return walk


def compute_isometry_from_manifolds(activation_manifold, activation_mean, activation_std, belief_manifold,
                                    n_arc_steps=150, path_mode="geometric", n_interior_per_pair=0):
    if not str(path_mode).startswith("polyline"):
        return _orig_compute_iso(activation_manifold, activation_mean, activation_std, belief_manifold,
                                 n_arc_steps=n_arc_steps, path_mode=path_mode,
                                 n_interior_per_pair=n_interior_per_pair)
    # Run the original in linear mode to get the identical vertex set, D_Y and bookkeeping.
    metrics, D_X_lin, D_Y, vcoords, vcoords_bel = _orig_compute_iso(
        activation_manifold, activation_mean, activation_std, belief_manifold,
        n_arc_steps=n_arc_steps, path_mode="linear", n_interior_per_pair=n_interior_per_pair)
    dev = _get_manifold_device(activation_manifold)
    dec = _activation_decode_fn(activation_manifold, activation_mean.to(dev), activation_std.to(dev))
    W = activation_manifold.control_points.shape[0]
    K = int(n_interior_per_pair)
    with torch.no_grad():
        pts = dec(vcoords.to(dev)).double().cpu()                                   # (V, k)
        cent = dec(activation_manifold.control_points.to(dev)).double().cpu()      # (W, k)
    cyclic = _os2.environ.get("POLY_CYCLIC", "0") == "1"
    walk = _polyline_walk(W, str(path_mode))
    if cyclic:
        walk = walk + [walk[0]]
    nodes = cent[walk]
    d = nodes[1:] - nodes[:-1]
    seg = d.norm(dim=1)
    cum = torch.cat([torch.zeros(1, dtype=seg.dtype), seg.cumsum(0)])
    L = float(cum[-1])
    # project every vertex onto the polyline
    t = (((pts[:, None, :] - nodes[None, :-1, :]) * d[None]).sum(-1) / (seg ** 2).clamp(min=1e-24)[None]).clamp(0, 1)
    proj = nodes[None, :-1, :] + t[..., None] * d[None]
    err = ((proj - pts[:, None, :]) ** 2).sum(-1)                                    # (V, nseg)
    k = err.argmin(1)
    s = (cum[k] + t[torch.arange(len(k)), k] * seg[k]).numpy()
    resid = err[torch.arange(len(k)), k].sqrt().numpy()
    V = pts.shape[0]
    a, b = _np2.triu_indices(V, k=1)
    dx = _np2.abs(s[a] - s[b])
    if cyclic:
        dx = _np2.minimum(dx, L - dx)
    D_X = _np2.zeros((V, V))
    D_X[a, b] = dx
    D_X[b, a] = dx
    # same-geodesic exclusion, rebuilt exactly as the original builds `supports`
    supports = [frozenset({i}) for i in range(W)]
    if K > 0:
        for i in range(W):
            for j in range(i + 1, W):
                supports += [frozenset({i, j})] * K
    assert len(supports) == V, (len(supports), V)
    keep = _np2.array([not (supports[x] <= supports[y] or supports[y] <= supports[x]) for x, y in zip(a, b)])
    out = compute_isometry_metrics(D_X[a, b][keep], D_Y[a, b][keep])
    # centroid-only variant (no projection needed: centroids are polyline nodes)
    cmask = (a < W) & (b < W)
    out_c = compute_isometry_metrics(D_X[a, b][cmask], D_Y[a, b][cmask])
    out.update({"n_centroids": W, "n_interior_per_pair": K, "n_vertices": V,
                "n_excluded_same_geodesic": int((~keep).sum()), "cyclic": cyclic, "walk": [int(w) for w in walk],
                "pearson_r_centroids_only": out_c["pearson_r"], "n_pairs_centroids_only": out_c["n_pairs"],
                "proj_resid_mean": float(resid.mean()), "proj_resid_max": float(resid.max()),
                "polyline_length": L,
                "mean_node_to_node_chord": float(_np2.mean([float((cent[x] - cent[y]).norm()) for x in range(W) for y in range(x + 1, W)]))})
    logger.info("Isometry [%s]: r=%.4f (centroids only r=%.4f), V=%d, proj resid mean %.4g max %.4g",
                path_mode, out["pearson_r"], out_c["pearson_r"], V, resid.mean(), resid.max())
    return out, D_X, D_Y, vcoords, vcoords_bel
