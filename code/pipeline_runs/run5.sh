# 12-08 item 3: grid 5x5 held-out node test (internal notes, not included). Fresh pod.
set -x
cd /workspace; export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=0
git clone --depth 1 --branch manifold_steering https://github.com/goodfire-ai/causalab.git
cd causalab; git log -1 --format='%H %cd'; uv sync
uv run python -c "from huggingface_hub import snapshot_download; print(snapshot_download('unsloth/Meta-Llama-3.1-8B', ignore_patterns=['original/*','*.pth']))"
cat /workspace/polyline_patch.py /workspace/loo_patch.py >> causalab/analyses/path_steering/path_mode.py
export HF_HUB_OFFLINE=1; mkdir -p /workspace/logs
echo "$(date -u +%H:%M) START grid" >> /workspace/run5.log
bash scripts/run_exp.sh grid_5x5_8b_pipeline model.name=unsloth/Meta-Llama-3.1-8B +model.eager_attn=false 'path_steering.path_modes=[geometric,linear_subspace,loo]' path_steering.num_steps_along_path=21 'path_steering.selected_pairs=[["1,0","1,2"],["0,1","2,1"],["1,1","1,3"],["0,2","2,2"],["1,2","1,4"],["0,3","2,3"],["2,0","2,2"],["1,1","3,1"],["2,1","2,3"],["1,2","3,2"],["2,2","2,4"],["1,3","3,3"],["3,0","3,2"],["2,1","4,1"],["3,1","3,3"],["2,2","4,2"],["3,2","3,4"],["2,3","4,3"]]' > /workspace/logs/grid_loo.log 2>&1
echo "$(date -u +%H:%M) EXIT grid $?" >> /workspace/run5.log
touch /workspace/GRID_DONE
