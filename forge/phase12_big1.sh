#!/bin/bash
# Large, crowded screens, starting from the best model. $1: own3's hits on the small and big practice checks together.
cd /f/Slipstream/forge; export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PYTHONUTF8=1
P=F:/dexter/src/server/.venv/Scripts/python.exe; R=../results/nyx_phase11
$P -B -u phase11_train.py big1 --init D:/nyx_data/phase12/keep/own3-219.pt --screens 1600 --check 800 --lr 2e-5 --eye-lr 5e-5 --icons .4 --fresh 12 --shares desks=.4,glyphs4k=.15,molmo4k=.15,apps=.15,click=.15 --exam 400 > $R/big1.log 2>&1
grep -aE "^CHECK|^DONE|Error" $R/big1.log | cut -c1-560; sleep 10
W=$($P -c "import json;print(max(c['hits'] for c in json.load(open('$R/big1/log.json'))['checks']))" 2>/dev/null | tr -d '\r')
if [ "${W:-0}" -gt "$1" ]; then $P -B -u phase11_train.py big1 --mode bench --init $R/big1/best.pt 2>&1 | grep -E "^BENCH|Error"; else echo "big1 ${W:-none}: no practice win over $1, not scored on Pro"; fi
echo "BIG OVER"
