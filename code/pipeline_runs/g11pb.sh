# 12-11 G11 fix: the authors' months and age runners ship with "# - /analysis/pullback" commented out, so run_fx5.sh g11 computes no
# pullback. Months only: reuse the subspace / activation_manifold / output_manifold artifacts of the killed g11 months run and run
# the pullback analysis alone (runner copy with pullback enabled). Age not run (91 classes; pullback disabled by the authors).
W=/workspace/L; cd $W/causalab; export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1
R=causalab/configs/runners/months
sed 's|^# - /analysis/pullback|- /analysis/pullback|' $R/months_8b_pipeline.yaml > $R/monthspb_8b_pipeline.yaml
grep -n pullback $R/monthspb_8b_pipeline.yaml >> $W/run_fx5.log
echo "$(date -u +%H:%M) START g11pb months" >> $W/run_fx5.log
bash scripts/run_exp.sh monthspb_8b_pipeline model.name=unsloth/Meta-Llama-3.1-8B '~baseline' '~subspace' '~activation_manifold' '~output_manifold' '~path_steering' > $W/logs/fx5_g11pb_months.log 2>&1
echo "$(date -u +%H:%M) EXIT g11pb months $?" >> $W/run_fx5.log
A=artifacts/natural_domains_arithmetic/llama31_8b/months
mkdir -p $W/ofx5_g11_months && cp -r $A/pullback $W/ofx5_g11_months/ 2>/dev/null
find $A -name "*.json" -size -200k | tar cf $W/ofx5_g11_months/all_json.tar -T - 2>/dev/null
touch $W/ALL_B2_DONE
