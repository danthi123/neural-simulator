"""Generate a runner .sh in the g6/run_c1.sh pattern: GPU smoke stage 0 (100k tokens [+50k shift]), then the real run, then a .done file.
    python make_runner.py NAME PLUGIN_PATH 'PLUGIN_KW_JSON' [--cool-end N | --screen]
Outputs: anytime/run_NAME.sh ; results anytime/res/NAME.json (+ .log, .done); smoke in anytime/smoke/.
--screen: 16M stream + 2M TinyStories shift (the screen setting). --cool-end N: oracle run (max-tokens N, no shift; add cool_end/cool_frac to kw yourself)."""
import os, sys, stat
A = "/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/anytime"
name, plugin, kw = sys.argv[1:4]
mode = sys.argv[4] if len(sys.argv) > 4 else "--screen"
if mode == "--cool-end":
    n = int(float(sys.argv[5])); tail = "--max-tokens %d" % n; smoke = "--max-tokens 100000"
else:
    tail = "--max-tokens 16000000 --shift-tokens 2000000"; smoke = "--max-tokens 100000 --shift-tokens 50000"
if mode == "--cool-end":   # smoke must also use the cool kw, but with cool_end at the smoke length
    import json
    k = json.loads(kw); k["cool_end"] = 100000; smoke_kw = json.dumps(k)
else:
    smoke_kw = kw
common = "--arm plugin --plugin %s --seed 42 --fork 1 --data _scratch_gy/data.npz" % plugin
s = f"""#!/bin/bash
# anytime-cooldown design round: {name} ({'oracle, cool_end=%d' % n if mode == '--cool-end' else 'screen: 16M WikiText + 2M TinyStories shift'}), seed 42, forks on.
# Stage 0 = GPU smoke (100k tokens) so a CUDA-only crash costs ~1 min, not a slot.
# Queue: bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 10 -- bash {A}/run_{name}.sh"
cd /home/dant123/Projects/sim/_scratch/wt-mixday
A={A}
PY=/home/dant123/Projects/sim/.venv/bin/python
mkdir -p $A/smoke $A/res
$PY -u -m brain.experiments.growth_yardstick net {common} --plugin-kw '{smoke_kw}' {smoke} --out $A/smoke/gpu_{name}.json > $A/smoke/gpu_{name}.json.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "rc=gpu_smoke_fail_$rc" > $A/res/{name}.done; exit 1; fi
$PY -u -m brain.experiments.growth_yardstick net {common} --plugin-kw '{kw}' {tail} --out $A/res/{name}.json > $A/res/{name}.json.log 2>&1
echo "rc=$?" > $A/res/{name}.done
"""
p = f"{A}/run_{name}.sh"
assert not os.path.exists(p), "never overwrite a runner (may be running)"
open(p, "w").write(s); os.chmod(p, 0o755); print(p)
