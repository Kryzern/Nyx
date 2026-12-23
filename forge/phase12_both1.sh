#!/bin/bash
# Train both looks together. A crash resumes from the last save, twice at most. Pro only if practice beats own3's 519 of 784.
cd /f/Slipstream/forge; export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PYTHONUTF8=1
P=F:/dexter/src/server/.venv/Scripts/python.exe; R=../results/nyx_phase11; S=D:/nyx_data/phase12/both1
: > $R/both1.log
for go in 1 2 3; do
  more=""; [ -f $S/last.pt ] && more="--resume"
  $P -B -u phase12_both.py both1 $more >> $R/both1.log 2>&1 && break
  echo "RESTART $go" >> $R/both1.log; sleep 15
done
W=$($P -c "import json;print(max(c['hits'] for c in json.load(open('$R/both1/log.json'))['checks']))" 2>/dev/null | tr -d '\r')
if [ "${W:-0}" -gt 519 ]; then $P -B -u phase11_train.py both1 --mode bench --init $S/best.pt 2>&1 | grep -E "^BENCH|Error" >> $R/both1.log; else echo "both1 ${W:-none}: no practice win over 519, not scored on Pro" >> $R/both1.log; fi
echo "BOTH OVER" >> $R/both1.log
