# 12-08 round 3 (one A40): finish control item 1.
#  - age / alphabet: one evaluation pass over ALL modes, every pair loaded from the merged cache
#    (age linear came from pod B, alphabet polyline from pod C; both were cached but never evaluated).
#  - isometry for polyline modes: the shipped code scores every non-geometric mode as "linear";
#    iso_polyline_patch.py adds the real polyline metric. weekdays/months use recompute_isometry (no model load).
# Job spec: "<runner>|<POLY_CYCLIC>|<extra hydra args>|<path_modes>"
set -x
cd /workspace; export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=0
git clone --depth 1 --branch manifold_steering https://github.com/goodfire-ai/causalab.git
cd causalab; git log -1 --format='%H %cd'; uv sync
uv run python -c "from huggingface_hub import snapshot_download; print(snapshot_download('unsloth/Meta-Llama-3.1-8B', ignore_patterns=['original/*','*.pth']))"
while [ ! -f /workspace/art.tgz.done ]; do sleep 10; done
tar xzf /workspace/art.tgz -C /workspace --no-same-owner
cat /workspace/polyline_patch.py >> causalab/analyses/path_steering/path_mode.py
cat /workspace/iso_polyline_patch.py >> causalab/methods/scores/isometry.py
sed -i 's/iso_path_mode = "geometric" if pm.label == "geometric" else "linear"/iso_path_mode = pm.label if pm.label.startswith("polyline") else ("geometric" if pm.label == "geometric" else "linear")/' causalab/analyses/path_steering/main.py
grep -n 'iso_path_mode = ' causalab/analyses/path_steering/main.py
export HF_HUB_OFFLINE=1; mkdir -p /workspace/logs
S='~baseline ~subspace ~activation_manifold ~output_manifold ~pullback'
for spec in "$@"; do
  IFS='|' read r c extra modes <<< "$spec"
  echo "$(date -u +%H:%M) START $r $extra $modes" >> /workspace/run3.log
  tag=$(echo $modes | tr ',' '-')$(echo "$extra" | grep -q recompute && echo _iso)
  POLY_CYCLIC=$c bash scripts/run_exp.sh $r model.name=unsloth/Meta-Llama-3.1-8B $S $extra "path_steering.path_modes=[$modes]" > /workspace/logs/${r}_$tag.log 2>&1
  echo "$(date -u +%H:%M) EXIT $r $? $modes" >> /workspace/run3.log
done
touch /workspace/ALL_DONE
