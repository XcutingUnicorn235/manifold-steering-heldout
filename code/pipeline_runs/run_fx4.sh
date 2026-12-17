# 12-11 fix1211 fx4 (internal notes, not included), fx4 section): behavioural held-out test on non-numeric concepts with anchor-
# selected charts. Usage: bash run_fx4.sh <alphabet|months> <layer> "<seeds>"   (Llama-3.1-8B; waits for SETUP_DONE and GO)
# Anchors: endpoints + a random half of the interior classes (random.Random(seed)); gap-2 pairs; anchors-only PCA (AFIT_CLASSES);
# 3 steps; 16 base prompts. Modes: afit6 auto8 / wrong8 / spline / cent (+ cyc8 / cwrong8 for months).
W=/workspace/L; while [ ! -f $W/SETUP_DONE ] || [ ! -f $W/GO ]; do sleep 20; done
cd $W/causalab; P=causalab/analyses/path_steering/path_mode.py
grep -q "class LeaveOneOutMode" $P || cat $W/polyline_patch.py $W/loo_patch.py >> $P
grep -q "class KFitMode" $P || cat $W/kfit_patch.py >> $P
grep -q "# 12-09 helix/dense lever" $P || cat $W/afit_patch.py >> $P
for k in 2 3 4 5 6 7 8 9 10 11 12; do grep -q "class AFit${k}Mode" $P || cat $W/afit${k}_patch.py >> $P; done
python3 $W/setup_pca.py; python3 $W/setup_pca2.py; python3 -m py_compile $P causalab/analyses/subspace/pca.py || { echo COMPILE_FAIL >> $W/run_fx4.log; exit 4; }
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 POLY_CYCLIC=0 AFIT_TASK=$1 AFIT_V0=0
M=model.name=unsloth/Meta-Llama-3.1-8B; R=llama31_8b; T=$1
if [ $T = alphabet ]; then python3 -c "import json; json.dump([chr(c) for c in range(ord('C'), ord('Z') + 1)], open('$W/classes_$T.json', 'w'))"; MAIN="afit6_auto8 afit6_wrong8 afit6_spline afit6_cent"
else python3 -c "import json; json.dump(['January','February','March','April','May','June','July','August','September','October','November','December'], open('$W/classes_$T.json', 'w'))"; MAIN="afit6_auto8 afit6_cyc8 afit6_cwrong8 afit6_spline afit6_cent"; export POLY_CYCLIC=1; fi
export AFIT_CLASSES=$W/classes_$T.json
L=$2; LY="locate.layers=[$L] subspace.layers=[$L] activation_manifold.layers=[$L]"; A=artifacts/natural_domains_arithmetic/$R/$T
rm -rf $A; FR=1
for sd in $3; do
  PR=$(python3 -c "
import random, json
C = json.load(open('$W/classes_$T.json')); n = len(C)
r = random.Random($sd); i = list(range(1, n - 1)); r.shuffle(i); A = sorted([0, n - 1] + i[:(n - 2) // 2]); json.dump(A, open('$W/a4_s$sd.json', 'w'))
print(json.dumps([[C[a], C[b]] for a, b in zip(A, A[1:]) if b - a == 2]).replace(' ', ''))"); TG=s$sd
  if [ $FR = 1 ]; then S=""; else rm -rf $A/subspace $A/activation_manifold $A/path_steering; S='~baseline ~output_manifold'; fi
  export AFIT_PCA_ANCHORS=$W/a4_$TG.json AFIT_RUN=fx4_${T}_L${L}_$TG
  echo "$(date -u +%H:%M) START $T L$L $TG pairs $PR" >> $W/run_fx4.log
  MD=$(echo $MAIN | tr ' ' '\n' | sed "s/.*/&_$TG/" | paste -sd,)
  bash scripts/run_exp.sh ${T}_8b_pipeline $M $LY $S "path_steering.path_modes=[$MD]" \
    path_steering.num_steps_along_path=3 "path_steering.selected_pairs=$PR" > $W/logs/fx4_${T}_$TG.log 2>&1
  echo "$(date -u +%H:%M) EXIT $T L$L $TG $?" >> $W/run_fx4.log
  grep -ho "anchors-only PCA: fitted on [0-9]* of [0-9]*" $W/logs/fx4_${T}_$TG.log | tail -1 >> $W/run_fx4.log
  mkdir -p $W/ofx4_${T}_L${L}_$TG && cp -r $A/path_steering $W/ofx4_${T}_L${L}_$TG/; rm -rf $A/path_steering; FR=0
done
touch $W/FX4_${T}_DONE
