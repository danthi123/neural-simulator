#!/usr/bin/env bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday || exit 1
P=/home/dant123/Projects/sim/.venv/bin/python
for s in 0 1; do env PYTHONPATH=. $P -u _scratch_sc/replay_diag.py --model 2.9b --brain-kw '{"sleep_steps": 480, "sleep_lr": 0.0005, "sleep_kl_weight": 3.0, "adapter_rank": 8}' --variant main --seed $s > _scratch_sc/diag/log_s$s.txt 2>&1 || echo FAIL $s; done
