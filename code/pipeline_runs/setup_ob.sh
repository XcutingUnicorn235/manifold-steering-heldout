# 2026-12-11 obsolete rerun: pod setup. Usage: bash setup_ob.sh <llama|olmo>   (files already in /workspace/L)
set -x; W=/workspace/L; mkdir -p $W/logs; cd $W; export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=0
command -v uv || pip install -q uv
[ -d causalab ] || git clone --depth 1 --branch manifold_steering https://github.com/goodfire-ai/causalab.git
cd causalab; git log -1 --format='%H %cd'; uv sync
if [ "$1" = olmo ]; then
  uv run python -c "from huggingface_hub import snapshot_download; print(snapshot_download('allenai/OLMo-2-1124-7B'))"
  grep -q "OLMo" causalab/neural/activations/intervenable_model.py || cat $W/olmo_pyvene_patch.py >> causalab/neural/activations/intervenable_model.py
  printf 'id: olmo2_7b\nname: allenai/OLMo-2-1124-7B\ndevice: auto\ndtype: bfloat16\nslurm:\n  gpus: 1\n' > causalab/configs/model/olmo2_7b.yaml
else
  uv run python -c "from huggingface_hub import snapshot_download; print(snapshot_download('unsloth/Meta-Llama-3.1-8B', ignore_patterns=['original/*','*.pth']))"
fi
P=causalab/analyses/path_steering/path_mode.py
grep -q "class LeaveOneOutMode" $P || cat $W/polyline_patch.py $W/loo_patch.py >> $P
grep -q "class KFitMode" $P || cat $W/kfit_patch.py >> $P
grep -q "# 12-09 helix/dense lever" $P || cat $W/afit_patch.py >> $P
for k in 2 3 4 5 6 7 8 9 10 11 14; do grep -q "class AFit${k}Mode" $P || cat $W/afit${k}_patch.py >> $P; done
grep -q "_wrap_dump" $P || cat $W/dump_patch.py >> $P
python3 $W/setup_pca.py
# int99 preset (X1) and hours2 preset (G7), minutes2 (G5)
python3 - <<'PY'
p = "causalab/tasks/natural_domains_arithmetic/config.py"; s = open(p).read(); N = chr(10)
if '"int99"' not in s:
    s += N + "# 2026-12-11 obsolete rerun X1: second dense numeric concept, integers 0-99 (quantity after subtraction)" + N
    s += 'DOMAIN_PRESETS["int99"] = dict(entities=[str(i) for i in range(1, 110)], numbers=[str(i) for i in range(1, 11)], number_to_int={str(i): i for i in range(1, 11)}, cyclic=False, modulus=None, number_is_cyclic=False, template="Tom has {entity} apples. He gives away {number} of them. Q: How many apples does Tom have now?" + chr(10) + "A: Tom has ", output_prefix="", result_entities=[str(i) for i in range(0, 100)], compute_result=lambda entity, number, cfg: str(int(entity) - int(number)), entity_embedding=lambda v: [float(v)])' + N
if '"hours2"' not in s:
    s += N + "# 12-09 hours lever amendment H-A: 8-shot 'It is h:00' prompt, digit numbers" + N
    s += "_H2_SHOTS = [(5, 3), (22, 4), (9, 15), (14, 12), (1, 7), (19, 9), (12, 18), (23, 1)]" + N
    s += "_H2_PRE = ''.join(f'It is {h}:00. {n} hours later it will be {(h - 1 + n) % 24 + 1}:00.' + chr(10) for h, n in _H2_SHOTS)" + N
    s += "DOMAIN_PRESETS['hours2'] = dict(DOMAIN_PRESETS['hours'], template=_H2_PRE + 'It is {entity}:00. {number} hours later it will be ', numbers=[str(i) for i in range(1, 25)], number_to_int={str(i): i for i in range(1, 25)})" + N
open(p, "w").write(s); print("presets ok")
PY
python3 $W/setup_min.py
T=causalab/configs/task
sed 's/domain_type: age/domain_type: int99/; s/variant: age/variant: int99/' $T/natural_domains_arithmetic_age.yaml > $T/natural_domains_arithmetic_int99.yaml
sed 's/natural_domains_arithmetic_age/natural_domains_arithmetic_int99/' causalab/configs/runners/age/age_8b_pipeline.yaml > causalab/configs/runners/age/int99_8b_pipeline.yaml
sed 's/domain_type: weekdays/domain_type: hours2/; s/variant: weekdays/variant: hours2/; s/grid_range: \[0, 7\]/grid_range: [0, 24]/' $T/natural_domains_arithmetic_weekdays.yaml > $T/natural_domains_arithmetic_hours2.yaml
mkdir -p causalab/configs/runners/hours2 causalab/configs/runners/minutes2
sed 's/natural_domains_arithmetic_weekdays/natural_domains_arithmetic_hours2/; /analysis\/pullback/d' causalab/configs/runners/weekdays/weekdays_8b_pipeline.yaml > causalab/configs/runners/hours2/hours2_8b_pipeline.yaml
sed 's/domain_type: weekdays/domain_type: minutes2/; s/variant: weekdays/variant: minutes2/; s/grid_range: \[0, 7\]/grid_range: [0, 60]/' $T/natural_domains_arithmetic_weekdays.yaml > $T/natural_domains_arithmetic_minutes2.yaml
sed 's/natural_domains_arithmetic_weekdays/natural_domains_arithmetic_minutes2/; /analysis\/pullback/d' causalab/configs/runners/weekdays/weekdays_8b_pipeline.yaml > causalab/configs/runners/minutes2/minutes2_8b_pipeline.yaml
python3 -m py_compile $P causalab/analyses/subspace/pca.py causalab/tasks/natural_domains_arithmetic/config.py && touch $W/SETUP_DONE && echo SETUP_OK
