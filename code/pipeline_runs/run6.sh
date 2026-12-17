# 12-08 12:20: loo path mode only, on r3 (already set up), using grid artifacts copied from r5 (baseline..output_manifold done there)
cd /workspace/causalab; export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1
grep -q LeaveOneOutMode causalab/analyses/path_steering/path_mode.py || cat /workspace/loo_patch.py >> causalab/analyses/path_steering/path_mode.py
echo "$(date -u +%H:%M) START grid loo" >> /workspace/run6.log
bash scripts/run_exp.sh grid_5x5_8b_pipeline model.name=unsloth/Meta-Llama-3.1-8B +model.eager_attn=false '~baseline' '~subspace' '~activation_manifold' '~output_manifold' 'path_steering.path_modes=[loo]' path_steering.num_steps_along_path=21 'path_steering.selected_pairs=[["1,0","1,2"],["0,1","2,1"],["1,1","1,3"],["0,2","2,2"],["1,2","1,4"],["0,3","2,3"],["2,0","2,2"],["1,1","3,1"],["2,1","2,3"],["1,2","3,2"],["2,2","2,4"],["1,3","3,3"],["3,0","3,2"],["2,1","4,1"],["3,1","3,3"],["2,2","4,2"],["3,2","3,4"],["2,3","4,3"]]' > /workspace/logs/grid_loo_only.log 2>&1
echo "$(date -u +%H:%M) EXIT grid loo $?" >> /workspace/run6.log
touch /workspace/LOO_DONE
