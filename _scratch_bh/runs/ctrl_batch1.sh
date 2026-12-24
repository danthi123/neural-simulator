#!/bin/bash
# positive-control ladder batch 1 (GPU). Each rung is independent; a failure does not stop the next.
cd /home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
C="$PY -u _scratch_bh/controls.py"; R=_scratch_bh/results/ctrl; L=_scratch_bh/logs
$C p0states --out $R/P0states.json > $L/ctrl_P0states.log 2>&1
$C rung --name P1 --tokens 4e6 --tag P1 --out $R/P1.json > $L/ctrl_P1.log 2>&1
$C rung --name P2 --tokens 8e6 --tag P2 --out $R/P2.json > $L/ctrl_P2.log 2>&1
$C rung --name P2a --tokens 4e6 --tag P2a --out $R/P2a.json > $L/ctrl_P2a.log 2>&1
$C rung --name P3 --tokens 8e6 --ans-w 10 --tag P3_w10 --out $R/P3_w10.json > $L/ctrl_P3_w10.log 2>&1
$C rung --name P12 --tokens 8e6 --tag P12 --out $R/P12.json > $L/ctrl_P12.log 2>&1
$C rung --name P2 --tokens 4e6 --kw '{"lr":0.0003}' --tag P2_lr3e-4 --out $R/P2_lr3e-4.json > $L/ctrl_P2_lr3e-4.log 2>&1
$C rung --name P2 --tokens 8e6 --dens 0.3 --tag P2_dens0.3 --out $R/P2_dens0.3.json > $L/ctrl_P2_dens0.3.log 2>&1
$C rung --name P4 --tokens 16e6 --tag P4 --out $R/P4.json > $L/ctrl_P4.log 2>&1
$C rung --name P4 --tokens 16e6 --ans-w 8 --tag P4_w8 --out $R/P4_w8.json > $L/ctrl_P4_w8.log 2>&1
echo done > $L/ctrl_batch1.done
