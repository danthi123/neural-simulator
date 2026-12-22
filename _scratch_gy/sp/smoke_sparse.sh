#!/bin/bash
# sparse arm GPU smoke + timing. n=65536 bf16 with fork+probes at 2M; n=8192/32768 fp32 timing 1M tokens no fork.
cd /home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
D=_scratch_gy/sp
$PY -u -m brain.experiments.growth_yardstick net --arm eprop_kp_E_sparse --n 65536 --k 1024 --f 128 --block 64 --store bf16 --lr 0.001 --wd 0.05 --data _scratch_gy/data.npz --max-tokens 2000000 --out $D/smoke_sp_n65536_k1024.json > $D/smoke_sp_n65536_k1024.log 2>&1
for n in 8192 32768; do
$PY -u -m brain.experiments.growth_yardstick net --arm eprop_kp_E_sparse --n $n --k 1024 --f 128 --block 64 --lr 0.001 --wd 0.05 --fork 0 --data _scratch_gy/data.npz --max-tokens 1000000 --out $D/smoke_sp_n${n}_k1024.json > $D/smoke_sp_n${n}_k1024.log 2>&1
done
echo done > $D/smoke_sparse.done
