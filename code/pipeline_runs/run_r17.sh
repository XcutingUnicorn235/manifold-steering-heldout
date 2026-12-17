# 12-10 r17 Part B (internal notes, not included). Usage: bash run_r17.sh <llama|olmo> <layer> "<seeds>"
# Per seed: anchors-only PCA (random half, as r11 agepca); call 1 (3 steps): afit6 auto8/wrong8/spline/cent + afit9 helix/lookup;
# call 2 (32 steps): afit9 unit/allp chimera sweep. Same AFIT_RUN so both calls use one auto8 selection.
W=/workspace/L; while [ ! -f $W/SETUP_DONE ]; do sleep 20; done
cd $W/causalab; P=causalab/analyses/path_steering/path_mode.py
grep -q "class LeaveOneOutMode" $P || cat $W/polyline_patch.py $W/loo_patch.py >> $P
grep -q "class KFitMode" $P || cat $W/kfit_patch.py >> $P
grep -q "# 12-09 helix/dense lever" $P || cat $W/afit_patch.py >> $P
for k in 2 3 4 5 6 7 8 9; do grep -q "class AFit${k}Mode" $P || cat $W/afit${k}_patch.py >> $P; done
python3 $W/setup_pca.py; python3 -m py_compile $P causalab/analyses/subspace/pca.py || exit 4
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 POLY_CYCLIC=0 AFIT_TASK=age AFIT_V0=10
if [ "$1" = olmo ]; then M=model=olmo2_7b; R=olmo2_7b; else M=model.name=unsloth/Meta-Llama-3.1-8B; R=llama31_8b; fi
L=$2; LY="locate.layers=[$L] subspace.layers=[$L] activation_manifold.layers=[$L]"; A=artifacts/natural_domains_arithmetic/$R/age
SK='~baseline ~subspace ~activation_manifold ~output_manifold'; rm -rf $A; FR=1
for sd in $3; do
  PR=$(python3 -c "
import random, json
r = random.Random($sd); i = list(range(1, 90)); r.shuffle(i); A = sorted([0, 90] + i[:44]); json.dump(A, open('$W/a4_s$sd.json', 'w'))
print(json.dumps([[str(10 + a), str(10 + b)] for a, b in zip(A, A[1:]) if b - a == 2]).replace(' ', ''))"); TG=s$sd
  if [ $FR = 1 ]; then S=""; else rm -rf $A/subspace $A/activation_manifold $A/path_steering; S='~baseline ~output_manifold'; fi
  export AFIT_PCA_ANCHORS=$W/a4_$TG.json AFIT_RUN=r17_${1}_L${L}_$TG
  echo "$(date -u +%H:%M) START main L$L $TG" >> $W/run_r17.log
  bash scripts/run_exp.sh age_8b_pipeline $M $LY $S \
    "path_steering.path_modes=[afit6_auto8_$TG,afit6_wrong8_$TG,afit6_spline_$TG,afit6_cent_$TG,afit9_helix_$TG,afit9_lookup_$TG]" \
    path_steering.num_steps_along_path=3 "path_steering.selected_pairs=$PR" > $W/logs/r17_main_$TG.log 2>&1
  echo "$(date -u +%H:%M) EXIT main L$L $TG $?" >> $W/run_r17.log
  mkdir -p $W/o17_main_L${L}_$TG && cp -r $A/path_steering $W/o17_main_L${L}_$TG/; rm -rf $A/path_steering
  bash scripts/run_exp.sh age_8b_pipeline $M $LY $SK "path_steering.path_modes=[afit9_unit_$TG,afit9_allp_$TG]" \
    path_steering.num_steps_along_path=32 "path_steering.selected_pairs=$PR" > $W/logs/r17_chim_$TG.log 2>&1
  echo "$(date -u +%H:%M) EXIT chim L$L $TG $?" >> $W/run_r17.log
  grep -ho "anchors-only PCA: fitted on [0-9]* of [0-9]*" $W/logs/r17_main_$TG.log | tail -1 >> $W/run_r17.log
  mkdir -p $W/o17_chim_L${L}_$TG && cp -r $A/path_steering $W/o17_chim_L${L}_$TG/; FR=0
done
touch $W/R17_DONE
