# rerun part (12-08 10:40): first attempt OOM'd in eager attention (prompts ~4k tokens); SDPA via +model.eager_attn=false
cd /workspace/causalab; export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1
echo "$(date -u +%H:%M) START grid" >> /workspace/run5.log
bash scripts/run_exp.sh grid_5x5_8b_pipeline model.name=unsloth/Meta-Llama-3.1-8B +model.eager_attn=false 'path_steering.path_modes=[geometric,linear_subspace,loo]' path_steering.num_steps_along_path=21 'path_steering.selected_pairs=[["1,0","1,2"],["0,1","2,1"],["1,1","1,3"],["0,2","2,2"],["1,2","1,4"],["0,3","2,3"],["2,0","2,2"],["1,1","3,1"],["2,1","2,3"],["1,2","3,2"],["2,2","2,4"],["1,3","3,3"],["3,0","3,2"],["2,1","4,1"],["3,1","3,3"],["2,2","4,2"],["3,2","3,4"],["2,3","4,3"]]' > /workspace/logs/grid_loo.log 2>&1
echo "$(date -u +%H:%M) EXIT grid $?" >> /workspace/run5.log
touch /workspace/GRID_DONE
