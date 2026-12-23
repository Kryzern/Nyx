#!/bin/bash
# After hard1: mix it with the best model, then one more long run. Pro is scored only for a practice win over 328.
# $1: the output file of phase12_hard.sh, whose last line says it is finished.
cd /f/Slipstream/forge; export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PYTHONUTF8=1
P=F:/dexter/src/server/.venv/Scripts/python.exe; R=../results/nyx_phase11; M=D:/nyx_data/phase12/mix; BEST=D:/nyx_data/phase12/keep/own3-219.pt
mkdir -p $M
until grep -aqE "^NOT BETTER|^BENCH|Error" "$1"; do sleep 5; done; sleep 15
hits() { $P -c "import json,sys;print(sum(r['report']['hits'] for r in json.load(open(sys.argv[1])).values()))" $R/$1/checks.json 2>/dev/null | tr -d '\r'; }
TOP=328; INIT=$BEST
$P -B phase12_mix.py $M/mix-hard.pt $BEST $R/hard1/last.pt 2>&1 | grep -E "^MIX|Error"
$P -B phase12_mix.py $M/mix-own4.pt $BEST $R/own4/last.pt 2>&1 | grep -E "^MIX|Error"
$P -B phase12_mix.py $M/mix-all.pt $BEST $R/hard1/last.pt $R/own4/last.pt 2>&1 | grep -E "^MIX|Error"
for m in mix-hard mix-own4 mix-all; do
  $P -B -u phase11_train.py $m --mode trace --init $M/$m.pt > $R/$m.log 2>&1; H=$(hits $m); echo "PRACTICE $m ${H:-failed} of 447"; sleep 8
  if [ "${H:-0}" -gt $TOP ]; then TOP=$H; INIT=$M/$m.pt; WIN=$m; fi
done
if [ -n "$WIN" ]; then $P -B -u phase11_train.py $WIN --mode bench --init $INIT 2>&1 | grep -E "^BENCH|Error"; sleep 8; fi
HARD=$($P -c "import json;print(json.load(open('$R/hard1/log.json'))['checks'][-1]['hits'])" 2>/dev/null | tr -d '\r')
# hard1 itself may already be the best start
if [ "${HARD:-0}" -gt $TOP ]; then INIT=$R/hard1/best.pt; TOP=$HARD; fi
MORE=""; [ "${HARD:-0}" -ge 328 ] && MORE="--hard .75 --easy .3 --batch 4"
echo "START wide1 from $INIT (practice $TOP), extra: ${MORE:-learn from every click}"
$P -B -u phase11_train.py wide1 --init $INIT --screens 1800 --check 900 --lr 2e-5 --eye-lr 5e-5 --icons .4 --fresh 10 --shares apps=.35,gta=.15,click=.4,molmo=.1 --exam 300 $MORE > $R/wide1.log 2>&1
grep -aE "^CHECK|^DONE|Error" $R/wide1.log | cut -c1-430; sleep 10
W=$($P -c "import json;print(max(c['hits'] for c in json.load(open('$R/wide1/log.json'))['checks']))" 2>/dev/null | tr -d '\r')
if [ "${W:-0}" -gt $TOP ]; then $P -B -u phase11_train.py wide1 --mode bench --init $R/wide1/best.pt 2>&1 | grep -E "^BENCH|Error"; else echo "wide1 ${W:-none}: no practice win over $TOP, not scored on Pro"; fi
echo "NIGHT OVER"
