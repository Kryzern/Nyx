#!/bin/bash
# Train through the night. If a run stops early, carry on from its last save; then score the best practice version on Pro.
cd /f/Slipstream/forge; export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PYTHONUTF8=1
P=F:/dexter/src/server/.venv/Scripts/python.exe; R=../results/nyx_phase12; W=D:/nyx_data/phase12; NAME=$1; LEFT=$2; INIT=$3; mkdir -p $R
for TRY in 1 2 3 4; do
  RUN=$NAME-$TRY; $P -B -u phase12_train.py $RUN --screens $LEFT --init $INIT --fresh $((4+TRY)) > $R/$RUN.log 2>&1
  grep -aE "^CHECK|^DONE|^SKIPPED|Error" $R/$RUN.log | cut -c1-330
  grep -aq "^DONE" $R/$RUN.log && break
  GOT=$(grep -aoE "^[0-9]+ /" $R/$RUN.log | tail -1 | cut -d' ' -f1); GOT=$(( ${GOT:-0}/100*100 ))
  [ -s $W/$RUN/last.pt ] && [ $GOT -gt 0 ] && INIT=$W/$RUN/last.pt && LEFT=$((LEFT-GOT))
  echo "RESTART after $GOT screens, $LEFT left"; [ $LEFT -lt 200 ] && break; sleep 20
done
BEST=$($P -c "
import json,glob
c=[(x['hits'],x['screen'],f.replace('\\\\\\\\','/').split('/')[-2]) for f in glob.glob('$R/$NAME-*/log.json') for x in json.load(open(f))['checks']]
print(max(c)[2] if c else '')" | tr -d '\r')
[ -n "$BEST" ] && sleep 10 && echo "SCORING $BEST" && $P -B -u phase12_train.py $BEST --mode bench --init $W/$BEST/best.pt 2>&1 | grep -E "^BENCH|Error"
