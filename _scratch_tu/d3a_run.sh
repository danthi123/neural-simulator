#!/usr/bin/env bash
# D3-A runs (bars: _scratch_tu/D3_BARS.md). One GPU job: train g1l reader seed 102, then every C1 arm. Resumable (skips finished outputs).
set -u
cd /home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python
export PYTHONPATH=.
R=_scratch_tu/res_d3a; mkdir -p $R
KW='{"sleep_steps":480,"sleep_lr":0.0005,"sleep_kl_weight":3.0,"adapter_rank":8}'
KWFT='{"sleep_steps":480,"sleep_lr":0.0005,"sleep_kl_weight":3.0,"adapter_rank":8,"fake_think":true}'
G1N=/home/dant123/models/rwkv7/dl_g1n/rwkv7-g1n-1.5b-20261212-ctx65536.pth
echo "[d3a] host $(hostname) start $(date -Is)"
if [ ! -f brain_data/_tu_reader_g1l15_s102/cortex_adapters.pt ]; then
  $PY -u _scratch_tu/train_reader.py --model 1.5b --device cuda --seed 102 --out brain_data/_tu_reader_g1l15_s102 > $R/train_reader_g1l15_s102.log 2>&1
fi
run() {  # life seed tag model kw suffix [reader]
  local life=$1 seed=$2 tag=$3 model=$4 kw=$5 suf=$6 rd=${7:-}
  local out=$R/${life}_c1_${tag}_s${seed}
  [ -f $out.json ] && return
  local rarg=(); [ -n "$rd" ] && rarg=(--reader $rd)
  $PY -u _scratch_uc/run_arms.py --mode c1 --life _scratch_data/lives/$life.json --model $model --device cuda --seed $seed --cps 7,14 --twins \
    --brain-kw "$kw" --arm-suffix "@$suf" "${rarg[@]}" --out $out > $out.log 2>&1
}
for life in L-dev-03 L-dev-04 L-dev-05; do
  for seed in 42 102; do
    run $life $seed g1l_base 1.5b "$KW" g1l_base
    run $life $seed g1l_r42 1.5b "$KW" g1l_r42 brain_data/_tu_reader_g1l15
    run $life $seed g1l_r102 1.5b "$KW" g1l_r102 brain_data/_tu_reader_g1l15_s102
  done
  run $life 42 g1n_base_nft $G1N "$KW" g1n_base_nft
  run $life 42 g1n_reader_nft $G1N "$KW" g1n_reader_nft brain_data/_tu_reader_g1n15
  run $life 42 g1n_base_ft $G1N "$KWFT" g1n_base_ft
  run $life 42 g1n_reader_ft $G1N "$KWFT" g1n_reader_ft brain_data/_tu_reader_g1n15
done
echo "[d3a] done $(date -Is)"
