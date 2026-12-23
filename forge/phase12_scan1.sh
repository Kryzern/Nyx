#!/bin/bash
# Train the first look on large screens. Pro only if small and big practice together beat own3's 519 of 784.
cd /f/Slipstream/forge; export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PYTHONUTF8=1
P=F:/dexter/src/server/.venv/Scripts/python.exe; R=../results/nyx_phase11
$P -B -u phase12_first.py scan1 > $R/scan1.log 2>&1
grep -aE "^CHECK|^DONE|Error" $R/scan1.log | cut -c1-560; sleep 10
W=$($P -c "import json;print(json.load(open('$R/scan1/log.json'))['checks'][-1]['hits'])" 2>/dev/null | tr -d '\r')
if [ "${W:-0}" -gt 519 ]; then $P -B -u phase11_train.py scan1 --mode bench --init $R/scan1/last.pt 2>&1 | grep -E "^BENCH|Error"; else echo "scan1 ${W:-none}: no practice win over 519, not scored on Pro"; fi
echo "SCAN OVER"
