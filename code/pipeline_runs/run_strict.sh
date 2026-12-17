# P2b' strict leave-out rerun on Llama-3.1-8B grid, nodes 6=(1,1) and 18=(3,3). Usage: nohup bash run_strict.sh > run_strict.out 2>&1 &
W=/workspace/L; cd $W/causalab; export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 STRICT_DIR=$W
while [ ! -f $W/SETUP_DONE ]; do sleep 20; done
P=causalab/analyses/path_steering/path_mode.py
grep -q "class StrictScanMode" $P || { cat $P $W/strict_patch.py > /tmp/pmS.py && python3 -m py_compile /tmp/pmS.py && cp /tmp/pmS.py $P || exit 2; }
S='~baseline ~subspace ~activation_manifold ~output_manifold'; M=model.name=unsloth/Meta-Llama-3.1-8B
PS=artifacts/graph_walk/llama31_8b/grid_5x5/path_steering
run() {  # $1 tag, $2 strict mode, $3 pair
  echo "$(date -u +%H:%M) START $1" >> $W/run_strict.log
  bash scripts/run_exp.sh grid_5x5_8b_pipeline $M +model.eager_attn=false $S "path_steering.path_modes=[$2,full_scan]" \
    path_steering.num_steps_along_path=81 "path_steering.selected_pairs=[$3]" > $W/logs/$1.log 2>&1
  echo "$(date -u +%H:%M) EXIT $1 $?" >> $W/run_strict.log
  mkdir -p $W/out_$1 && cp -r $PS $W/out_$1/
}
run strict6 strict_scan_v6 '["1,0","1,2"]'
run strict18 strict_scan_v18 '["3,2","3,4"]'
touch $W/STRICT_DONE
