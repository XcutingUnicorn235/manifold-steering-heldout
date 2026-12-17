# r18 offline metric library: imports the authors' causalab functions (local clone, pyvene/ot stubbed) and computes
# EBC (distance_from_behavior_manifold.compute_score), isometry (compute_isometry_metrics + _decoded_path_length_batched).
import os, sys, json, glob
CL = os.environ["CAUSALAB_DIR"]  # local clone of the authors' causalab (branch manifold_steering, commit 1b6f43a)
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "stubs"), CL]
import logging; logging.disable(logging.WARNING)
import numpy as np, torch
from safetensors.torch import load_file
from causalab.methods.spline.belief_fit import load_output_manifold
from causalab.methods.spline.manifold import SplineManifold
from causalab.methods.scores import distance_from_behavior_manifold as ebcmod
from causalab.methods.scores.isometry import compute_isometry_metrics, _decoded_path_length_batched


def load_belief(root):
    sub = [d for d in os.listdir(os.path.join(root, "output_manifold")) if os.path.isdir(os.path.join(root, "output_manifold", d))][0]
    m, _ = load_output_manifold(root, sub + "/result" if os.path.isdir(os.path.join(root, "output_manifold", sub, "result")) else sub)
    return m


def refit(m, rows):
    """Authors' spline refit on a subset of control points (same call as afit4 'spline')."""
    return SplineManifold(control_points=m.control_points[rows].clone(), target_points=m.target_points[rows].clone(),
                          intrinsic_dim=m._intrinsic_dim, ambient_dim=m._ambient_dim, smoothness=m.smoothness,
                          periodic_dims=list(m._periodic_dims) or None, periods=list(m._periods) or None,
                          spline_method=m.spline_method, sphere_project=m._sphere_project)


def ebc(pair_dist, bm):
    """Per-pair cumulative Bhattacharyya distance to the nearest point of belief manifold bm (authors' compute_score)."""
    p = ebcmod._pad_to_simplex(pair_dist.float(), bm.centroids.shape[-1])
    n, s, q, W = p.shape
    from causalab.methods.distances import hellinger_distance_to_manifold
    with torch.no_grad():
        dh = hellinger_distance_to_manifold(p.reshape(-1, W), bm).reshape(n, s, q).cpu()
    return ebcmod._hellinger_to_bhattacharyya(dh).sum(1).mean(1)   # (n_pairs,)


def belief_DY(bm, n_arc=150):
    """(W,W) belief geodesic arc length /sqrt2 between control points, as in compute_isometry_from_manifolds."""
    cps = bm.control_points; W = cps.shape[0]
    a, b = np.triu_indices(W, 1)
    d = _decoded_path_length_batched(cps[a], cps[b], lambda u: bm.decode(u), n_steps=n_arc).detach().cpu().numpy() / 2 ** .5
    D = np.zeros((W, W)); D[a, b] = d; D[b, a] = d
    return D
