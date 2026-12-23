#!/bin/bash
# growth search harness: GPU smoke of every new path at 300k tokens (+300k TinyStories shift), then the reference-plugin
# check vs the native arms at 1M (held-out within 0.01). One queue job; writes smoke/smoke.done at the end.
cd /home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
G="$PY -u -m brain.experiments.growth_yardstick"
O=_scratch_gs/smoke
DATA="--data _scratch_gy/data.npz --seed 42"
SM="--max-tokens 300000 --shift-tokens 300000 --fork 1"
st() { echo "$1 rc=$2" >> $O/status.txt; }
: > $O/status.txt
[ -f _scratch_gy/ts.npz ] || { $G prep_ts --data _scratch_gy/data.npz --out _scratch_gy/ts.npz > _scratch_gs/prep_ts.log 2>&1; st prep_ts $?; }
$G net --arm plugin --plugin _scratch_gs/plugins/eprop_ref.py --plugin-kw '{"n": 1024, "lr": 0.001, "wd": 0.05}' $DATA $SM --out $O/p_eprop.json > $O/p_eprop.log 2>&1; st p_eprop $?
$G net --arm plugin --plugin _scratch_gs/plugins/bptt_ref.py --plugin-kw '{"n": 1024, "lr": 0.0003, "wd": 0.01}' $DATA $SM --out $O/p_bptt.json > $O/p_bptt.log 2>&1; st p_bptt $?
$G net --arm plugin --plugin _scratch_gs/plugins/tfm.py --plugin-kw '{"size": "small", "lr": 0.001}' $DATA $SM --out $O/tfm_small.json > $O/tfm_small.log 2>&1; st tfm_small $?
$G net --arm plugin --plugin _scratch_gs/plugins/tfm.py --plugin-kw '{"size": "medium", "lr": 0.001}' $DATA $SM --out $O/tfm_medium.json > $O/tfm_medium.log 2>&1; st tfm_medium $?
$G net --arm eprop_kp_E --n 1024 --lr 0.001 --wd 0.05 $DATA $SM --out $O/n_eprop_shift.json > $O/n_eprop_shift.log 2>&1; st n_eprop_shift $?
$G kn $DATA --max-tokens 300000 --shift-tokens 300000 --out $O/kn3.json > $O/kn3.log 2>&1; st kn3 $?
# 1M check: reference plugin vs native arm, held-out only (fork off)
V="--max-tokens 1000000 --fork 0"
$G net --arm eprop_kp_E --n 1024 --lr 0.001 --wd 0.05 $DATA $V --out $O/v_n_eprop.json > $O/v_n_eprop.log 2>&1; st v_n_eprop $?
$G net --arm plugin --plugin _scratch_gs/plugins/eprop_ref.py --plugin-kw '{"n": 1024, "lr": 0.001, "wd": 0.05}' $DATA $V --out $O/v_p_eprop.json > $O/v_p_eprop.log 2>&1; st v_p_eprop $?
$G net --arm bptt --n 1024 --lr 0.0003 --wd 0.01 $DATA $V --out $O/v_n_bptt.json > $O/v_n_bptt.log 2>&1; st v_n_bptt $?
$G net --arm plugin --plugin _scratch_gs/plugins/bptt_ref.py --plugin-kw '{"n": 1024, "lr": 0.0003, "wd": 0.01}' $DATA $V --out $O/v_p_bptt.json > $O/v_p_bptt.log 2>&1; st v_p_bptt $?
$PY - > $O/verify1M.md 2>&1 <<'PYEOF'
import json
O = "_scratch_gs/smoke/"
print("# Reference plugins vs native arms, 1M tokens, seed 42 (GPU, tf32)\n")
print("| arm | native held-out | plugin held-out | abs diff | within 0.01 |\n|---|---|---|---|---|")
for a in ("eprop", "bptt"):
    n, p = (json.load(open(O + "v_%s_%s.json" % (k, a)))["checkpoints"][-1] for k in ("n", "p"))
    d = abs(n["heldout"] - p["heldout"])
    print("| %s | %.4f | %.4f | %.5f | %s |" % (a, n["heldout"], p["heldout"], d, d < 0.01))
PYEOF
$PY -m brain.experiments.growth_score $O/p_eprop.json $O/p_bptt.json $O/tfm_small.json $O/tfm_medium.json $O/n_eprop_shift.json $O/kn3.json --out $O/board.md > $O/board.log 2>&1; st score $?
echo done > $O/smoke.done
