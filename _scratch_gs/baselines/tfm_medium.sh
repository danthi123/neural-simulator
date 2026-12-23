#!/bin/bash
# growth search BASELINE tfm_medium: lr picked on the first 2M from {3e-4, 1e-3, 3e-3} by prequential last-1M NLL
# (forks off, no shift; as the yardstick picked the nets' lr), then the search setting (16M + 2M shift, seed 42, forks on).
cd /home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
P=/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/plugins/tfm.py
mkdir -p /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/lrpick
for lr in 0.0003 0.001 0.003; do
  [ -f /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/lrpick/tfm_medium_lr$lr.json ] || $PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin $P --plugin-kw "{\"size\": \"medium\", \"lr\": $lr}" --data _scratch_gy/data.npz --seed 42 --fork 0 --max-tokens 2000000 --out /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/lrpick/tfm_medium_lr$lr.json > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/lrpick/tfm_medium_lr$lr.log 2>&1
done
LR=$($PY - <<'PYEOF'
import json, math
B = "/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/lrpick/tfm_medium_lr%s.json"
res = {}
for lr in ("0.0003", "0.001", "0.003"):
    try:
        r = json.load(open(B % lr)); v = r["preq"][-1]["nll"]
        res[lr] = v if math.isfinite(v) and not r.get("nan") else float("inf")
    except Exception:
        res[lr] = float("inf")
best = min(res, key=res.get)
json.dump({"preq_last1M": res, "picked": best}, open("/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/lrpick/tfm_medium_pick.json", "w"), indent=1)
print(best)
PYEOF
)
$PY -u -m brain.experiments.growth_yardstick net --arm plugin --plugin $P --plugin-kw "{\"size\": \"medium\", \"lr\": $LR}" --data _scratch_gy/data.npz --seed 42 --fork 1 --max-tokens 16000000 --shift-tokens 2000000 --out /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/tfm_medium.json > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/tfm_medium.log 2>&1
echo "rc=$? lr=$LR" > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/baselines/tfm_medium.done
