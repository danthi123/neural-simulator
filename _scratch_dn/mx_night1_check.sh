#!/bin/bash
# Wait for the first MX life's night-1 record and check the mix engaged at 1.5B.
f=/home/dant123/Projects/sim/_scratch/wt-mixday/brain_data/_mx_L-dev-03_s42/trunk/dream_night1.json
while [ ! -s "$f" ]; do sleep 60; done
sleep 5
python3 - "$f" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); m=d.get('mix') or {}; t=d.get('train',{})
ok = m.get('steps_with_replay')==t.get('steps') and (m.get('n_episodes') or 0)>0 and d.get('mode')=='rebuild_mix'
print('MX NIGHT1', 'OK' if ok else 'FAIL', 'mode',d.get('mode'),'steps',t.get('steps'),'mix',{k:m.get(k) for k in ('n_episodes','steps_with_replay','replay_ce_first','replay_ce_last')})
PY
