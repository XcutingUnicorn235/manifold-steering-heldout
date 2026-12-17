# useful7 pod b (rp640-u7b): months fidelity anchor, S03 prompt choice + run, S04 weekdays en/zh/ja
cd /workspace/u7; while [ ! -f DL_DONE ]; do sleep 10; done
export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
python u7_run.py run months 28 fx4:5,6,7,8,9 out > run_months.log 2>&1; echo "EXIT months $?" >> status.txt
python u7_run.py probe notesB notesA notesC wd_en wd_zh wd_ja > probe.log 2>&1; echo "EXIT probe $?" >> status.txt
V=$(python -c "
import re
acc={m.group(1):float(m.group(2)) for m in re.finditer(r'^(notes[ABC])\s+N 12 prompts \d+ clean acc ([0-9.]+)', open('probe.log').read(), re.M)}
ok=[v for v in ['notesB','notesA','notesC'] if acc.get(v,0)>=0.80]
print(ok[0] if ok else max(acc,key=acc.get))")
echo "NOTES_CHOICE $V" >> status.txt
python u7_run.py run $V 20,28 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 out > run_notes.log 2>&1; echo "EXIT $V $?" >> status.txt
for t in wd_en wd_zh wd_ja; do python u7_run.py run $t 20,28 loo out > run_$t.log 2>&1; echo "EXIT $t $?" >> status.txt; done
touch ALL_DONE
