# 12-10 r18 (internal notes, not included). Usage: bash run_r18.sh <llama|olmo> <layer> "<seeds>" [full]
# Per seed (anchors-only PCA, random half as r11/r17): call D (17 steps): afit10 spline/chord/auto8/wrong8/nodec/gp/cent/lookup;
# call P (3 steps): afit10 auto8 + leave-one-period-family-out d10/d5/d3/d25/d2/dall. Same AFIT_RUN -> one auto8 selection.
# 'full': all-class PCA, pairs (a, a+2) for even a, 17 steps: afit10 fspline/fsmooth/fauto/chord/cent on tag full.
W=/workspace/L; while [ ! -f $W/SETUP_DONE ]; do sleep 20; done
cd $W/causalab; P=causalab/analyses/path_steering/path_mode.py
grep -q "class LeaveOneOutMode" $P || cat $W/polyline_patch.py $W/loo_patch.py >> $P
grep -q "class KFitMode" $P || cat $W/kfit_patch.py >> $P
grep -q "# 12-09 helix/dense lever" $P || cat $W/afit_patch.py >> $P
for k in 2 3 4 5 6 7 8 9 10; do grep -q "class AFit${k}Mode" $P || cat $W/afit${k}_patch.py >> $P; done
python3 $W/setup_pca.py; python3 -m py_compile $P causalab/analyses/subspace/pca.py || exit 4
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 POLY_CYCLIC=0 AFIT_TASK=age AFIT_V0=10
if [ "$1" = olmo ]; then M=model=olmo2_7b; R=olmo2_7b; else M=model.name=unsloth/Meta-Llama-3.1-8B; R=llama31_8b; fi
L=$2; LY="locate.layers=[$L] subspace.layers=[$L] activation_manifold.layers=[$L]"; A=artifacts/natural_domains_arithmetic/$R/age
SK='~baseline ~subspace ~activation_manifold ~output_manifold'; rm -rf $A; FR=1
save() {  # $1 = out dir
  mkdir -p $1/sub $1/am; cp -r $A/path_steering $1/
  cp -r $A/subspace/pca_k64/result/features $A/subspace/pca_k64/result/train_dataset.json $A/subspace/pca_k64/result/rotation.safetensors $A/subspace/pca_k64/result/metadata.json $1/sub/
  cp -r $A/activation_manifold/pca_k64/L${L}_last_token/spline_s0.0/result/manifold_spline $1/am/
  [ -d $W/o18_om ] || cp -r $A/output_manifold $W/o18_om
}
for sd in $3; do
  PR=$(python3 -c "
import random, json
r = random.Random($sd); i = list(range(1, 90)); r.shuffle(i); A = sorted([0, 90] + i[:44]); json.dump(A, open('$W/a4_s$sd.json', 'w'))
print(json.dumps([[str(10 + a), str(10 + b)] for a, b in zip(A, A[1:]) if b - a == 2]).replace(' ', ''))"); TG=s$sd
  if [ $FR = 1 ]; then S=""; else rm -rf $A/subspace $A/activation_manifold $A/path_steering; S='~baseline ~output_manifold'; fi
  export AFIT_PCA_ANCHORS=$W/a4_$TG.json AFIT_RUN=r18_${1}_L${L}_$TG
  echo "$(date -u +%H:%M) START D L$L $TG" >> $W/run_r18.log
  MD=$(echo spline chord auto8 wrong8 nodec gp cent lookup | tr ' ' '\n' | sed "s/.*/afit10_&_$TG/" | paste -sd,)
  bash scripts/run_exp.sh age_8b_pipeline $M $LY $S "path_steering.path_modes=[$MD]" \
    path_steering.num_steps_along_path=17 "path_steering.selected_pairs=$PR" > $W/logs/r18_D_$TG.log 2>&1
  echo "$(date -u +%H:%M) EXIT D L$L $TG $?" >> $W/run_r18.log
  grep -ho "anchors-only PCA: fitted on [0-9]* of [0-9]*" $W/logs/r18_D_$TG.log | tail -1 >> $W/run_r18.log
  save $W/o18_D_L${L}_$TG; rm -rf $A/path_steering
  MP=$(echo auto8 d10 d5 d3 d25 d2 dall | tr ' ' '\n' | sed "s/.*/afit10_&_$TG/" | paste -sd,)
  bash scripts/run_exp.sh age_8b_pipeline $M $LY $SK "path_steering.path_modes=[$MP]" \
    path_steering.num_steps_along_path=3 "path_steering.selected_pairs=$PR" > $W/logs/r18_P_$TG.log 2>&1
  echo "$(date -u +%H:%M) EXIT P L$L $TG $?" >> $W/run_r18.log
  mkdir -p $W/o18_P_L${L}_$TG && cp -r $A/path_steering $W/o18_P_L${L}_$TG/; FR=0
done
if [ "$4" = full ]; then
  unset AFIT_PCA_ANCHORS; export AFIT_RUN=r18_${1}_L${L}_full
  if [ $FR = 1 ]; then S=""; else rm -rf $A/subspace $A/activation_manifold $A/path_steering; S='~baseline ~output_manifold'; fi
  PR=$(python3 -c "import json; print(json.dumps([[str(10 + a), str(12 + a)] for a in range(0, 89, 2)]).replace(' ', ''))")
  echo "$(date -u +%H:%M) START full L$L" >> $W/run_r18.log
  bash scripts/run_exp.sh age_8b_pipeline $M $LY $S \
    "path_steering.path_modes=[afit10_fspline_full,afit10_fsmooth_full,afit10_fauto_full,afit10_chord_full,afit10_cent_full]" \
    path_steering.num_steps_along_path=17 "path_steering.selected_pairs=$PR" > $W/logs/r18_full.log 2>&1
  echo "$(date -u +%H:%M) EXIT full L$L $?" >> $W/run_r18.log
  save $W/o18_full_L$L
fi
cd $W/causalab && uv run python $W/dump_wu.py $1 >> $W/run_r18.log 2>&1
touch $W/R18_DONE
