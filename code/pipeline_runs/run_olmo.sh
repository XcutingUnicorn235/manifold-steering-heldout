# 12-08 second model family (OLMo-2-1124-7B, L28 of 32). Predictions: (internal notes, not included)
# Usage: bash run_olmo.sh "<job>" ["<job>" ...]   job = tag|POLY_CYCLIC|runner|steps|pairs|modes|extra
#   pairs: default | tp:<task key in transplant_pairs.json> | gridloo ; extra: additional hydra args (may be empty)
#   env GRID_CONCEPTS="[w1,w2,...]" selects a grid word set (instance); empty = authors' default 25 words.
set -x
cd /workspace; export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=0
if [ ! -d causalab ]; then
  git clone --depth 1 --branch manifold_steering https://github.com/goodfire-ai/causalab.git
  cd causalab; git log -1 --format='%H %cd'; uv sync
  uv run python -c "from huggingface_hub import snapshot_download; print(snapshot_download('allenai/OLMo-2-1124-7B'))"
  cat /workspace/polyline_patch.py /workspace/loo_patch.py /workspace/transplant_patch.py /workspace/eqlen_patch.py >> causalab/analyses/path_steering/path_mode.py
  cat /workspace/iso_polyline_patch.py >> causalab/methods/scores/isometry.py
  sed -i 's/iso_path_mode = "geometric" if pm.label == "geometric" else "linear"/iso_path_mode = pm.label if pm.label.startswith("polyline") else ("geometric" if pm.label == "geometric" else "linear")/' causalab/analyses/path_steering/main.py
  cat /workspace/olmo_pyvene_patch.py >> causalab/neural/activations/intervenable_model.py
  sed -i 's/            no_backtrack=task_config\["no_backtrack"\],/            no_backtrack=task_config["no_backtrack"],\n            concepts=list(task_config.get("concepts") or []),/' causalab/runner/helpers.py
  grep -n "concepts=list" causalab/runner/helpers.py
  printf 'id: olmo2_7b\nname: allenai/OLMo-2-1124-7B\ndevice: auto\ndtype: bfloat16\nslurm:\n  gpus: 1\n' > causalab/configs/model/olmo2_7b.yaml
  cd /workspace
fi
cd /workspace/causalab; export HF_HUB_OFFLINE=1; mkdir -p /workspace/logs
GC=""; [ -n "$GRID_CONCEPTS" ] && GC="+task.concepts=$GRID_CONCEPTS"
for job in "$@"; do
  IFS='|' read tag cyc runner steps pairs modes extra <<< "$job"
  SP=""
  if [[ $pairs == tp:* ]]; then SP="path_steering.selected_pairs=$(python3 -c "import json,sys;print(json.dumps(json.load(open('/workspace/transplant_pairs.json'))[sys.argv[1]]).replace(' ',''))" ${pairs#tp:})"; fi
  if [[ $pairs == gridloo ]]; then SP='path_steering.selected_pairs=[["1,0","1,2"],["0,1","2,1"],["1,1","1,3"],["0,2","2,2"],["1,2","1,4"],["0,3","2,3"],["2,0","2,2"],["1,1","3,1"],["2,1","2,3"],["1,2","3,2"],["2,2","2,4"],["1,3","3,3"],["3,0","3,2"],["2,1","4,1"],["3,1","3,3"],["2,2","4,2"],["3,2","3,4"],["2,3","4,3"]]'; fi
  G=""; [[ $runner == grid* ]] && G="+model.eager_attn=false $GC"
  echo "$(date -u +%H:%M) START $tag" >> /workspace/run_olmo.log
  POLY_CYCLIC=$cyc bash scripts/run_exp.sh $runner model=olmo2_7b $G "path_steering.path_modes=[$modes]" ${steps:+path_steering.num_steps_along_path=$steps} ${SP:+"$SP"} $extra > /workspace/logs/$tag.log 2>&1
  echo "$(date -u +%H:%M) EXIT $tag $?" >> /workspace/run_olmo.log
done
touch /workspace/OLMO_DONE
