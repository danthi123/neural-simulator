#!/usr/bin/env bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday || exit 1
P=/home/dant123/Projects/sim/.venv/bin/python
KW='{"sleep_steps": 480, "sleep_lr": 0.0005, "sleep_kl_weight": 3.0, "adapter_rank": 8}'
for s in 0 1 2; do env PYTHONPATH=. $P -u brain_data/_rp_script/replay_m.py --model 2.9b --brain-kw "$KW" --variant main --tag _g1 --seed $s || echo "FAIL main $s"; done
for s in 0 1 2 3 4; do env PYTHONPATH=. $P -u brain_data/_rp_script/replay_m.py --model 2.9b --brain-kw "$KW" --variant main --force --tag _g1 --seed $s || echo "FAIL tf $s"; done
echo G1_DONE
