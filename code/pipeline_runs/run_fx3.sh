# 12-11 fix1211 fx3 (internal notes, not included), fx3 section). Usage:
#   TAGX=<run tag> MAIN="<modes>" CHIM="<modes or empty>" NP=<n prompts> MODEL=<llama|olmo|phi4> [PREP=<script>] bash run_fx3.sh <layer> "<seeds>"
# Same anchors/seeds/protocol as r17/fx1 (anchors-only PCA, gap-2 pairs). PREP (optional) runs once before the seeds (e.g. a template
# patch). Waits for SETUP_DONE (or SETUP_PHI4_DONE for phi4) and GO.
W=/workspace/L; SD=SETUP_DONE; [ "$MODEL" = phi4 ] && SD=SETUP_PHI4_DONE; while [ ! -f $W/$SD ] || [ ! -f $W/GO ]; do sleep 20; done
cd $W/causalab; P=causalab/analyses/path_steering/path_mode.py
grep -q "class LeaveOneOutMode" $P || cat $W/polyline_patch.py $W/loo_patch.py >> $P
grep -q "class KFitMode" $P || cat $W/kfit_patch.py >> $P
grep -q "# 12-09 helix/dense lever" $P || cat $W/afit_patch.py >> $P
for k in 2 3 4 5 6 7 8 9 10 11 12; do grep -q "class AFit${k}Mode" $P || cat $W/afit${k}_patch.py >> $P; done
python3 $W/setup_pca.py; python3 -m py_compile $P causalab/analyses/subspace/pca.py || { echo COMPILE_FAIL >> $W/run_fx3_$TAGX.log; exit 4; }
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 POLY_CYCLIC=0 AFIT_TASK=age AFIT_V0=10
if [ "$MODEL" = olmo ]; then M=model=olmo2_7b; R=olmo2_7b; elif [ "$MODEL" = phi4 ]; then M=model=phi4; R=phi4; else M=model.name=unsloth/Meta-Llama-3.1-8B; R=llama31_8b; fi
[ -n "$PREP" ] && bash $W/$PREP >> $W/run_fx3_$TAGX.log 2>&1
L=$1; LY="locate.layers=[$L] subspace.layers=[$L] activation_manifold.layers=[$L]"; A=artifacts/natural_domains_arithmetic/$R/age
SK='~baseline ~subspace ~activation_manifold ~output_manifold'; rm -rf $A; FR=1
for sd in $2; do
  PR=$(python3 -c "
import random, json
r = random.Random($sd); i = list(range(1, 90)); r.shuffle(i); A = sorted([0, 90] + i[:44]); json.dump(A, open('$W/a4_s$sd.json', 'w'))
print(json.dumps([[str(10 + a), str(10 + b)] for a, b in zip(A, A[1:]) if b - a == 2]).replace(' ', ''))"); TG=s$sd
  if [ $FR = 1 ]; then S=""; else rm -rf $A/subspace $A/activation_manifold $A/path_steering; S='~baseline ~output_manifold'; fi
  export AFIT_PCA_ANCHORS=$W/a4_$TG.json AFIT_RUN=fx3_${TAGX}_L${L}_$TG
  echo "$(date -u +%H:%M) START main L$L $TG" >> $W/run_fx3_$TAGX.log
  MD=$(echo $MAIN | tr ' ' '\n' | sed "s/.*/&_$TG/" | paste -sd,)
  bash scripts/run_exp.sh age_8b_pipeline $M $LY $S "path_steering.path_modes=[$MD]" \
    path_steering.num_steps_along_path=3 path_steering.n_prompts=$NP "path_steering.selected_pairs=$PR" > $W/logs/fx3_${TAGX}_main_$TG.log 2>&1
  echo "$(date -u +%H:%M) EXIT main L$L $TG $?" >> $W/run_fx3_$TAGX.log
  grep -ho "anchors-only PCA: fitted on [0-9]* of [0-9]*" $W/logs/fx3_${TAGX}_main_$TG.log | tail -1 >> $W/run_fx3_$TAGX.log
  mkdir -p $W/ofx3_${TAGX}_main_L${L}_$TG && cp -r $A/path_steering $W/ofx3_${TAGX}_main_L${L}_$TG/; rm -rf $A/path_steering
  CD=$(echo $CHIM | tr ' ' '\n' | sed "s/.*/&_$TG/" | paste -sd,)
  [ -n "$CHIM" ] && bash scripts/run_exp.sh age_8b_pipeline $M $LY $SK "path_steering.path_modes=[$CD]" \
    path_steering.num_steps_along_path=32 path_steering.n_prompts=$NP "path_steering.selected_pairs=$PR" > $W/logs/fx3_${TAGX}_chim_$TG.log 2>&1
  echo "$(date -u +%H:%M) EXIT chim L$L $TG $?" >> $W/run_fx3_$TAGX.log
  mkdir -p $W/ofx3_${TAGX}_chim_L${L}_$TG && cp -r $A/path_steering $W/ofx3_${TAGX}_chim_L${L}_$TG/; rm -rf $A/path_steering; FR=0
done
touch $W/FX3_${TAGX}_DONE

