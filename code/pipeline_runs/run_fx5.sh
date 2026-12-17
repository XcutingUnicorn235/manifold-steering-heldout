# 12-11 fix1211 batch 2 (internal notes, not included), fx5). Llama-3.1-8B. Usage: bash run_fx5.sh <job> "<seeds>"
#   g4a: L31, knot spacing forced to 5, up to 16 periods       g4b: L31, S free, up to 16 periods, looser stop (.99)
#   g14: L28 shuffled-label control (afit13_shuf8) + auto8      g15: L28 gap-4 pairs (5 steps; three held-out values per pair)
#   g11: full default months and age pipelines (incl. pullback), no seeds
W=/workspace/L; while [ ! -f $W/SETUP_DONE ] || [ ! -f $W/GO ]; do sleep 20; done
cd $W/causalab; P=causalab/analyses/path_steering/path_mode.py
grep -q "class LeaveOneOutMode" $P || cat $W/polyline_patch.py $W/loo_patch.py >> $P
grep -q "class KFitMode" $P || cat $W/kfit_patch.py >> $P
grep -q "# 12-09 helix/dense lever" $P || cat $W/afit_patch.py >> $P
for k in 2 3 4 5 6 7 8 9 10 11 12 13; do grep -q "class AFit${k}Mode" $P || cat $W/afit${k}_patch.py >> $P; done
python3 $W/setup_pca.py; python3 -m py_compile $P causalab/analyses/subspace/pca.py || { echo COMPILE_FAIL >> $W/run_fx5.log; exit 4; }
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 POLY_CYCLIC=0 AFIT_TASK=age AFIT_V0=10
M=model.name=unsloth/Meta-Llama-3.1-8B; R=llama31_8b; J=$1
if [ $J = g11 ]; then
  for T in months age; do
    rm -rf artifacts/natural_domains_arithmetic/$R/$T; echo "$(date -u +%H:%M) START g11 $T" >> $W/run_fx5.log
    bash scripts/run_exp.sh ${T}_8b_pipeline $M > $W/logs/fx5_g11_$T.log 2>&1
    echo "$(date -u +%H:%M) EXIT g11 $T $?" >> $W/run_fx5.log
    mkdir -p $W/ofx5_g11_$T && cp -r artifacts/natural_domains_arithmetic/$R/$T/pullback artifacts/natural_domains_arithmetic/$R/$T/path_steering $W/ofx5_g11_$T/ 2>/dev/null
    find artifacts/natural_domains_arithmetic/$R/$T -name "*.json" -size -200k | tar cf $W/ofx5_g11_$T/all_json.tar -T - 2>/dev/null
  done; touch $W/FX5_g11_DONE; exit 0
fi
case $J in
  g4a) L=31; export AFIT_SFIX=5 AFIT_CAP=16; MAIN="afit6_auto8 afit6_cent"; GAP=2; NS=3;;
  g4b) L=31; export AFIT_STOP=0.99 AFIT_CAP=16; MAIN="afit6_auto8 afit6_cent"; GAP=2; NS=3;;
  g14) L=28; MAIN="afit6_auto8 afit13_shuf8"; GAP=2; NS=3;;
  g15) L=28; MAIN="afit6_auto8 afit6_wrong8 afit6_spline afit6_cent"; GAP=4; NS=5;;
esac
LY="locate.layers=[$L] subspace.layers=[$L] activation_manifold.layers=[$L]"; A=artifacts/natural_domains_arithmetic/$R/age
rm -rf $A; FR=1
for sd in $2; do
  PR=$(python3 -c "
import random, json
r = random.Random($sd); i = list(range(1, 90)); r.shuffle(i); A = sorted([0, 90] + i[:44]); json.dump(A, open('$W/a4_s$sd.json', 'w'))
print(json.dumps([[str(10 + a), str(10 + b)] for a, b in zip(A, A[1:]) if b - a == $GAP]).replace(' ', ''))"); TG=s$sd
  if [ $FR = 1 ]; then S=""; else rm -rf $A/subspace $A/activation_manifold $A/path_steering; S='~baseline ~output_manifold'; fi
  export AFIT_PCA_ANCHORS=$W/a4_$TG.json AFIT_RUN=fx5_${J}_L${L}_$TG
  echo "$(date -u +%H:%M) START $J L$L $TG" >> $W/run_fx5.log
  MD=$(echo $MAIN | tr ' ' '\n' | sed "s/.*/&_$TG/" | paste -sd,)
  bash scripts/run_exp.sh age_8b_pipeline $M $LY $S "path_steering.path_modes=[$MD]" \
    path_steering.num_steps_along_path=$NS "path_steering.selected_pairs=$PR" > $W/logs/fx5_${J}_$TG.log 2>&1
  echo "$(date -u +%H:%M) EXIT $J L$L $TG $?" >> $W/run_fx5.log
  mkdir -p $W/ofx5_${J}_L${L}_$TG && cp -r $A/path_steering $W/ofx5_${J}_L${L}_$TG/; rm -rf $A/path_steering; FR=0
done
touch $W/FX5_${J}_DONE
