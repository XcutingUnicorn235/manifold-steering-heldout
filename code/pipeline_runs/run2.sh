# 12-08 second round after the 12-07 pods were terminated (balance ran out). Same commit/lock/model as round 1.
# Restores the round-1 artifacts from /workspace/art.tgz so cached geometric/linear results are reused, applies the
# polyline patch (adds modes only; geometric/linear go through the original resolver), then runs each job.
# Job spec: "<runner>|<POLY_CYCLIC>|<extra hydra args>|<path_modes>"
set -x
cd /workspace; export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=0
git clone --depth 1 --branch manifold_steering https://github.com/goodfire-ai/causalab.git
cd causalab; git log -1 --format='%H %cd'; uv sync
uv run python -c "from huggingface_hub import snapshot_download; print(snapshot_download('unsloth/Meta-Llama-3.1-8B', ignore_patterns=['original/*','*.pth']))"
uv run python -c "import torch, transformers, pyvene; print(torch.__version__, transformers.__version__)"
while [ ! -f /workspace/art.tgz.done ]; do sleep 10; done
tar xzf /workspace/art.tgz -C /workspace/causalab
cat /workspace/polyline_patch.py >> causalab/analyses/path_steering/path_mode.py
export HF_HUB_OFFLINE=1; mkdir -p /workspace/logs
S='~baseline ~subspace ~activation_manifold ~output_manifold'
for spec in "$@"; do
  IFS='|' read r c extra modes <<< "$spec"
  echo "$(date -u +%H:%M) START $r $modes" >> /workspace/run2.log
  if [ -n "$modes" ]; then M="path_steering.path_modes=[$modes]"; tag=$(echo $modes | tr ',' '-'); else M=""; tag=pullback; fi
  POLY_CYCLIC=$c bash scripts/run_exp.sh $r model.name=unsloth/Meta-Llama-3.1-8B $S $extra $M > /workspace/logs/${r}_$tag.log 2>&1
  echo "$(date -u +%H:%M) EXIT $r $modes $?" >> /workspace/run2.log
done
touch /workspace/ALL_DONE
