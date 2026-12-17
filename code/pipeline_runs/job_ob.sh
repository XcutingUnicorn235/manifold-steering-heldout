# 2026-12-11 obsolete rerun jobs (internal notes, not included). Usage: bash job_ob.sh <job> <llama|olmo> <layer> "<seeds>"
#  x1      : int99, anchors-only PCA, random half of 1..98 + {0, 99}, gap-2 pairs: auto8/wrong8/spline/cent/helix/lookup + chord
#  agepca  : age, anchors-only PCA (r11 anchors), gap-2: auto8/wrong8/spline/cent + auto4 (afit4) + chord       [G5 layer sweep / auto4]
#  gap3    : age, anchors-only PCA, gap-3 pairs (4 steps): spline/chord/auto8/wrong8/auto4/cent                  [G5 gap-3]
#  minpca  : minutes2, anchors-only PCA: cfull/cnohour/cnohourw/cnodec/cwrong/spline/cent + chord              [G5 minutes ablation; C5 dump]
#  hours   : hours2, ALL-class PCA (as r7), 10 seeds: hfull/hnodec/hwrong + afit4 spline/cent + chord               [G7; C5 dump]
W=/workspace/L; while [ ! -f $W/SETUP_DONE ]; do sleep 20; done
cd $W/causalab; export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 POLY_CYCLIC=0
JOB=$1; if [ "$2" = olmo ]; then M=model=olmo2_7b; R=olmo2_7b; else M=model.name=unsloth/Meta-Llama-3.1-8B; R=llama31_8b; fi
L=$3; LY="locate.layers=[$L] subspace.layers=[$L] activation_manifold.layers=[$L]"; EX=""; G=2; ST=3
case $JOB in
  x1) export AFIT_TASK=int99 AFIT_V0=0; RUN=int99_8b_pipeline; A=artifacts/natural_domains_arithmetic/$R/int99 ;;
  minpca) export AFIT_TASK=minutes2 AFIT_V0=0; RUN=minutes2_8b_pipeline; A=artifacts/natural_domains_arithmetic/$R/minutes2; EX="path_steering.n_extra_pairs=0" ;;
  hours) export AFIT_TASK=hours2 AFIT_V0=0; RUN=hours2_8b_pipeline; A=artifacts/natural_domains_arithmetic/$R/hours2; EX="path_steering.n_extra_pairs=0" ;;
  *) export AFIT_TASK=age AFIT_V0=10; RUN=age_8b_pipeline; A=artifacts/natural_domains_arithmetic/$R/age ;;
esac
[ $JOB = gap3 ] && { G=3; ST=4; }
rm -rf $A; FR=1
for sd in $4; do
  case $JOB in
    x1) PR=$(python3 -c "
import random, json
r = random.Random($sd); i = list(range(1, 99)); r.shuffle(i); A = sorted([0, 99] + i[:49]); json.dump(A, open('$W/a4_i$sd.json', 'w'))
print(json.dumps([[str(a), str(b)] for a, b in zip(A, A[1:]) if b - a == 2]).replace(' ', ''))"); TG=i$sd ;;
    minpca) PR=$(python3 -c "
import random, json
r = random.Random($sd); i = list(range(60)); r.shuffle(i); A = sorted(i[:30]); json.dump(A, open('$W/a4_m$sd.json', 'w'))
E = json.load(open('$W/min_entities.json'))
print(json.dumps([[E[a], E[b]] for a, b in zip(A, A[1:]) if b - a == 2]).replace(' ', ''))"); TG=m$sd ;;
    hours) PR=$(python3 -c "
import random, json
r = random.Random($sd); i = list(range(24)); r.shuffle(i); A = sorted(i[:12]); json.dump(A, open('$W/a4_h$sd.json', 'w'))
print(json.dumps([[str(a + 1), str(b + 1)] for a, b in zip(A, A[1:]) if b - a == 2]).replace(' ', ''))"); TG=h$sd ;;
    *) PR=$(python3 -c "
import random, json
r = random.Random($sd); i = list(range(1, 90)); r.shuffle(i); A = sorted([0, 90] + i[:44]); json.dump(A, open('$W/a4_s$sd.json', 'w'))
print(json.dumps([[str(10 + a), str(10 + b)] for a, b in zip(A, A[1:]) if b - a == $G]).replace(' ', ''))"); TG=s$sd ;;
  esac
  case $JOB in
    x1) MODES="afit6_auto8_$TG,afit6_wrong8_$TG,afit6_spline_$TG,afit6_cent_$TG,afit9_helix_$TG,afit9_lookup_$TG,linear_subspace" ;;
    agepca|gap3) MODES="afit6_auto8_$TG,afit6_wrong8_$TG,afit6_spline_$TG,afit6_cent_$TG,afit4_auto_$TG,linear_subspace" ;;
    minpca) MODES="afit7_cfull_$TG,afit7_cnohour_$TG,afit8_cnohourw_$TG,afit7_cnodec_$TG,afit7_cwrong_$TG,afit7_spline_$TG,afit7_cent_$TG,linear_subspace" ;;
    hours) MODES="afit14_hfull_$TG,afit14_hnodec_$TG,afit14_hwrong_$TG,afit4_spline_$TG,afit4_cent_$TG,linear_subspace" ;;
  esac
  ENV="AFIT_PCA_ANCHORS=$W/a4_$TG.json"; [ $JOB = hours ] && ENV="AFIT_CYC=1"
  if [ $FR = 1 ]; then S=""; elif [ $JOB = hours ]; then rm -rf $A/path_steering; S='~baseline ~subspace ~activation_manifold ~output_manifold';
  else rm -rf $A/subspace $A/activation_manifold $A/path_steering; S='~baseline ~output_manifold'; fi
  echo "$(date -u +%H:%M) START $JOB $2 L$L $TG" >> $W/run_ob.log
  env $ENV AFIT_RUN=ob_${JOB}_${2}_L${L}_$TG AFIT_DUMP=$W/dump_${JOB}_${2}_L$L bash scripts/run_exp.sh $RUN $M $LY $S "path_steering.path_modes=[$MODES]" \
    path_steering.num_steps_along_path=$ST $EX "path_steering.selected_pairs=$PR" > $W/logs/ob_${JOB}_${2}_L${L}_$TG.log 2>&1
  echo "$(date -u +%H:%M) EXIT $JOB $2 L$L $TG $?" >> $W/run_ob.log
  grep -ho "anchors-only PCA: fitted on [0-9]* of [0-9]*\|Base accuracy: [0-9.]*%" $W/logs/ob_${JOB}_${2}_L${L}_$TG.log | tail -2 >> $W/run_ob.log
  mkdir -p $W/oob_${JOB}_${2}_L${L}_$TG && cp -r $A/path_steering $W/oob_${JOB}_${2}_L${L}_$TG/
  if [ $FR = 1 ]; then mkdir -p $W/art_${JOB}_${2}_L${L}_$TG; cp -r $A/subspace $A/activation_manifold $W/art_${JOB}_${2}_L${L}_$TG/ 2>/dev/null; fi
  FR=0
done
touch $W/OB_${JOB}_${2}_L${L}_DONE
