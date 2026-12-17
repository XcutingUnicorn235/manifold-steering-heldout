export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
cd /workspace/t2g
python t2_run.py i04 > i04.log 2>&1 &
python t2_run.py m03 --tasks age_comp,int_comp_w,int_comp_d,age_copy1,age_copy0,int_copy_w > m03.log 2>&1; echo EXIT m03 $? >> status.txt
python t2_run.py i20 > i20.log 2>&1; echo EXIT i20 $? >> status.txt
wait; echo EXIT i04-wait >> status.txt
touch ALL_DONE
