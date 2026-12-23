#!/bin/bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
for cfg in "8192 1024 64 fp32" "65536 1024 64 bf16" "65536 256 64 bf16" "65536 1024 128 bf16"; do
PYTHONPATH=. $PY -u _scratch_gy/sp/prof.py $cfg >> _scratch_gy/sp/prof.jsonl 2> _scratch_gy/sp/prof.err
done
echo done > _scratch_gy/sp/prof.done
