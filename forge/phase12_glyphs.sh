#!/bin/bash
# Practice on icons from open-source programs, starting from the best model. Pro only if practice beats 328 of 447.
cd /f/Slipstream/forge; export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PYTHONUTF8=1
P=F:/dexter/src/server/.venv/Scripts/python.exe; R=../results/nyx_phase11
$P -B -u phase11_train.py glyph1 --init D:/nyx_data/phase12/keep/own3-219.pt --screens 1600 --check 800 --lr 2e-5 --eye-lr 5e-5 --icons .3 --fresh 11 --shares glyphs=.35,apps=.25,gta=.1,click=.25,molmo=.05 --exam 200 > $R/glyph1.log 2>&1
grep -aE "^CHECK|^DONE|Error" $R/glyph1.log | cut -c1-430; sleep 10
W=$($P -c "import json;print(max(c['hits'] for c in json.load(open('$R/glyph1/log.json'))['checks']))" 2>/dev/null | tr -d '\r')
if [ "${W:-0}" -gt 328 ]; then $P -B -u phase11_train.py glyph1 --mode bench --init $R/glyph1/best.pt 2>&1 | grep -E "^BENCH|Error"; else echo "glyph1 ${W:-none}: no practice win over 328, not scored on Pro"; fi
echo "GLYPHS OVER"
