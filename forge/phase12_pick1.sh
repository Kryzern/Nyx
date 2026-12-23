#!/bin/bash
# Read each click once with own3, then fit the chooser. Practice only.
cd /f/Slipstream/forge; export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PYTHONUTF8=1
P=F:/dexter/src/server/.venv/Scripts/python.exe; R=../results/nyx_phase11
$P -B -u phase12_pick.py harvest own3 --screens ${1:-1400} > $R/pick-own3.txt 2>&1 && $P -B -u phase12_pick.py fit own3 > $R/pick-own3-fit.txt 2>&1
echo "PICK OVER" >> $R/pick-own3.txt
