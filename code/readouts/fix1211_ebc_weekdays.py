# 12-11 G11 (CPU part, (internal notes, not included): why weekdays linear EBC is 1.40 here vs 0.93 in the paper.
# Code reading: the weekdays runner is the only shipped runner with path_steering.n_extra_pairs > 0 (29); the EBC mean is over the 21
# centroid pairs + 29 "extra" pairs between interior vertices (K = 4 per centroid pair). For the linear mode those interior vertices are
# points on straight chords (pm.build_path of the linear mode), i.e. off the activation manifold. This script splits the saved
# per-pair EBC (criteria/distance_from_behavior_manifold/<mode>/per_pair_scores.safetensors) into the first 21 (centroid pairs) and the
# rest (extras). Usage: python fix1211_ebc_weekdays.py <result dir> [<result dir> ...]
import sys, glob, json, os, numpy as np
from safetensors.numpy import load_file
for root in sys.argv[1:]:
    print("##", root)
    for mode in ("geometric", "linear"):
        for kind in ("", "_geodesic"):
            f = os.path.join(root, "criteria", "distance_from_behavior_manifold", mode, f"per_pair_scores{kind}.safetensors")
            if not os.path.exists(f): continue
            d = load_file(f); k = list(d)[0]; x = d[k].astype(float)
            m = json.load(open(os.path.join(root, "criteria", "distance_from_behavior_manifold", mode, "metrics.json")))
            print(f"{mode:9s}{kind:10s} n={len(x)} all {x.mean():.3f} (metrics.json {m.get('mean' if not kind else 'geodesic_mean', m)}) | "
                  f"first 21 (centroid pairs) {x[:21].mean():.3f} | rest ({len(x) - 21}, extras) {x[21:].mean():.3f}")
