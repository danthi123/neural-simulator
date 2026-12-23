#!/bin/bash
# CPU end-to-end of bh_run.py with a tiny model (30 windows). Run: bash tools/cpusim.sh 6 -- bash _scratch_bh/cpu_runner_smoke.sh
cd /home/dant123/Projects/sim/_scratch/wt-mixday
KW='{"size":"tiny","L":6,"H":2,"d":32,"N_exp":128,"k":8,"qd":16,"m":4,"M":512,"l_w":2,"l_r":3}'
mkdir -p _scratch_bh/results/cpu _scratch_bh/states
P=/home/dant123/Projects/sim/.venv/bin/python
for arm in A1 A4; do
  K=$KW; [ $arm = A4 ] && K='{"size":"tiny","L":6,"H":2,"d":32,"M":512,"topk":8}'
  $P -u _scratch_bh/bh_run.py train --arm $arm --seed 42 --device cpu --max-tokens 122880 --kw "$K" --capacity 1 --drift 1 --drift-windows 6 --out _scratch_bh/results/cpu/${arm}_cpu.json || echo FAIL $arm
done
$P -u _scratch_bh/bh_run.py train --arm A0 --seed 42 --device cpu --max-tokens 122880 --kw '{"size":"tiny","L":6,"H":2,"d":32}' --save-end 1 --save-path-end _scratch_bh/states/cpu_A0.pt --out _scratch_bh/results/cpu/A0_cpu.json || echo FAIL A0
$P -u _scratch_bh/bh_run.py train --arm A1-sleep --seed 42 --device cpu --max-tokens 122880 --kw '{"size":"tiny","L":6,"H":2,"d":32,"N_exp":128,"k":8,"qd":16,"m":4,"M":512,"l_w":2,"l_r":3,"sleep_every":10,"sleep_steps":5,"sleep_slots":32}' --capacity 0 --drift 0 --out _scratch_bh/results/cpu/A1sleep_cpu.json || echo FAIL sleep
$P -u _scratch_bh/bh_run.py train --arm A2 --seed 42 --device cpu --max-tokens 122880 --start-window 20 --init _scratch_bh/states/cpu_A0.pt --kw '{"size":"tiny","L":6,"H":2,"d":32,"N_exp":128,"k":8,"qd":16,"m":4,"M":512,"l_w":2,"l_r":3}' --capacity 0 --drift 0 --out _scratch_bh/results/cpu/A2_cpu.json || echo FAIL A2
for arm in A5 A6 A7; do
  $P -u _scratch_bh/bh_run.py battery --arm $arm --seed 42 --device cpu --kw '{"size":"tiny","L":6,"H":2,"d":32}' --state _scratch_bh/states/cpu_A0.pt --out _scratch_bh/results/cpu/${arm}_cpu.json || echo FAIL $arm
done
