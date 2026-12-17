# 12-07 controls on top of the reproduction (internal notes, not included). Runs after /workspace/REPRO_DONE.
cd /workspace/causalab
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_OFFLINE=1
while [ ! -f /workspace/REPRO_DONE ]; do sleep 30; done
cp -r artifacts /workspace/artifacts_repro_backup            # reproduction kept untouched
grep -q OrderedPolylineMode causalab/analyses/path_steering/path_mode.py || cat /workspace/polyline_patch.py >> causalab/analyses/path_steering/path_mode.py
M='path_steering.path_modes=[geometric,linear,polyline,polyline_shuf0,polyline_shuf1]'
S='~baseline ~subspace ~activation_manifold ~output_manifold'
for spec in "weekdays_8b_pipeline 1 ~pullback" "months_8b_pipeline 1" "age_8b_pipeline 0" "alphabet_8b_pipeline 0 ~pullback"; do
  set -- $spec; r=$1; c=$2; extra=$3
  date; echo START ctrl $r
  POLY_CYCLIC=$c bash scripts/run_exp.sh $r model.name=unsloth/Meta-Llama-3.1-8B $S $extra "$M" > /workspace/logs/ctrl_$r.log 2>&1
  echo EXIT ctrl $r $?
done
# pullback control on weekdays: straight-line init, no norm regularization (shipped: knn_graph init)
P=artifacts/natural_domains_arithmetic/llama31_8b/weekdays/pullback
mv $P ${P}_repro
date; echo START pullback_linear_init
bash scripts/run_exp.sh weekdays_8b_pipeline model.name=unsloth/Meta-Llama-3.1-8B $S '~path_steering' pullback.embedding_optim.init=linear pullback.embedding_optim.norm_reg_weight=0 > /workspace/logs/ctrl_pullback_linear.log 2>&1
echo EXIT pullback_linear_init $?
mv $P ${P}_init_linear; mv ${P}_repro $P
date; touch /workspace/CTRL_DONE
