# 12-07 parallel version of repro.sh + ctrl.sh. Usage: bash pod_run.sh "<runner>,<cyclic>,<extra hydra deletions>" ...
# Phase 1: reproduction of each runner with the authors' code UNMODIFIED (skipped if already reproduced on this pod).
# Phase 2: back up artifacts, append our polyline modes, rerun path_steering only with the control modes.
# PULLBACK_CTRL=1: afterwards rerun weekdays pullback with straight-line init and no norm regularization.
set -x
cd /workspace
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=0
if [ ! -f /workspace/SETUP_DONE ]; then
  git clone --depth 1 --branch manifold_steering https://github.com/goodfire-ai/causalab.git
  cd causalab; git log -1 --format='%H %cd'; uv sync
  uv run python -c "from huggingface_hub import snapshot_download; print(snapshot_download('unsloth/Meta-Llama-3.1-8B', ignore_patterns=['original/*','*.pth']))"
  touch /workspace/SETUP_DONE; cd /workspace
fi
cd /workspace/causalab; export HF_HUB_OFFLINE=1; mkdir -p /workspace/logs
grep -q OrderedPolylineMode causalab/analyses/path_steering/path_mode.py && { echo "patch already applied before reproduction"; exit 1; }
for spec in "$@"; do
  IFS=, read r c extra <<< "$spec"
  while pgrep -f "config-name runners/.*/$r " > /dev/null; do sleep 30; done      # pod A: weekdays already running
  if ! grep -q "EXIT $r 0" /workspace/repro.log 2>/dev/null; then
    date; echo START $r >> /workspace/repro.log
    bash scripts/run_exp.sh $r model.name=unsloth/Meta-Llama-3.1-8B > /workspace/logs/$r.log 2>&1
    echo EXIT $r $? >> /workspace/repro.log
  fi
done
cp -r artifacts /workspace/artifacts_repro_backup
cat /workspace/polyline_patch.py >> causalab/analyses/path_steering/path_mode.py
M='path_steering.path_modes=[geometric,linear,polyline,polyline_shuf0,polyline_shuf1]'
S='~baseline ~subspace ~activation_manifold ~output_manifold'
for spec in "$@"; do
  IFS=, read r c extra <<< "$spec"
  echo START ctrl $r >> /workspace/repro.log
  POLY_CYCLIC=$c bash scripts/run_exp.sh $r model.name=unsloth/Meta-Llama-3.1-8B $S $extra "$M" > /workspace/logs/ctrl_$r.log 2>&1
  echo EXIT ctrl $r $? >> /workspace/repro.log
done
if [ "$PULLBACK_CTRL" = "1" ]; then
  P=artifacts/natural_domains_arithmetic/llama31_8b/weekdays/pullback
  mv $P ${P}_repro
  echo START pullback_linear_init >> /workspace/repro.log
  bash scripts/run_exp.sh weekdays_8b_pipeline model.name=unsloth/Meta-Llama-3.1-8B $S '~path_steering' pullback.embedding_optim.init=linear pullback.embedding_optim.norm_reg_weight=0 > /workspace/logs/ctrl_pullback_linear.log 2>&1
  echo EXIT pullback_linear_init $? >> /workspace/repro.log
  mv $P ${P}_init_linear; mv ${P}_repro $P
fi
date; touch /workspace/ALL_DONE
