#!/bin/bash
# The recipe behind own3 on new data, with and without larger close-up branches; then one more round from the winner.
# Pro is scored only for a version that beats own3's 328 of 447 on practice.
cd /f/Slipstream/forge; export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PYTHONUTF8=1
P=F:/dexter/src/server/.venv/Scripts/python.exe; R=../results/nyx_phase11; START=D:/nyx_data/phase12/keep/own3-219.pt
top() { $P -c "import json,sys;print(max(c['hits'] for c in json.load(open(sys.argv[1]))['checks']))" $R/$1/log.json 2>/dev/null | tr -d '\r'; }
go() { NAME=$1; shift; $P -B -u phase11_train.py $NAME --screens 1200 --check 600 --lr 2e-5 --eye-lr 5e-5 --icons .3 "$@" > $R/$NAME.log 2>&1
       grep -aE "^CHECK|^DONE|Error" $R/$NAME.log | cut -c1-420; }
pro() { $P -B -u phase11_train.py $1 --mode bench --init $R/$1/best.pt 2>&1 | grep -E "^BENCH|Error"; }
$P -B -u phase11_train.py trial --init $START --fresh 8 --screens 25 --check 0 --icons .3 --deep 64 --hold 16 > $R/trial.log 2>&1
grep -aE "^25 /|^DONE|Error" $R/trial.log; rm -f $R/trial/last.pt; sleep 8
go own4 --init $START --fresh 6; sleep 10
go deep2 --init $START --fresh 6 --deep 64 --deep-lr 2e-5 --hold 16; sleep 10
A=$(top own4); B=$(top deep2); A=${A:-0}; B=${B:-0}; W=own4; T=$A; H=24; [ $B -gt $A ] && W=deep2 && T=$B && H=16
echo "WINNER $W own4=$A deep2=$B"; BEST=328; FROM=$START
if [ $T -gt $BEST ]; then BEST=$T; FROM=$R/$W/best.pt; pro $W; sleep 10; fi
cp "$R/places/719406dd6524cd21.json" "$R/places/$(sha256sum $FROM | cut -c1-16).json" 2>/dev/null
X=""; [ $W = deep2 ] && X="--deep 64 --deep-lr 2e-5"
go round2 --init $FROM --fresh 7 --hold $H $X; sleep 10
C=$(top round2); echo "ROUND2 ${C:-0} against $BEST"; [ ${C:-0} -gt $BEST ] && pro round2
echo "NIGHT OVER"
