#!/bin/bash
# Learn mainly from missed clicks, on more screens. Pro is scored only if practice beats own3's 328 of 447.
cd /f/Slipstream/forge; export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PYTHONUTF8=1
P=F:/dexter/src/server/.venv/Scripts/python.exe; R=../results/nyx_phase11
$P -B -u phase11_train.py hard1 --init D:/nyx_data/phase12/keep/own3-219.pt --screens 2400 --check 800 --lr 2e-5 --eye-lr 5e-5 --icons .4 --fresh 9 --hard .75 --easy .15 --batch 4 --exam 200 --resume $R/hard1/at300.pt >> $R/hard1.log 2>&1
grep -aE "^CHECK|^DONE|Error" $R/hard1.log | cut -c1-430; sleep 10
TOP=$($P -c "import json;print(max(c['hits'] for c in json.load(open('$R/hard1/log.json'))['checks']))" | tr -d '\r')
if [ "${TOP:-0}" -gt 328 ]; then $P -B -u phase11_train.py hard1 --mode bench --init $R/hard1/best.pt 2>&1 | grep -E "^BENCH|Error"; else echo "NOT BETTER than 328 (${TOP:-none}), so not scored on Pro"; fi
