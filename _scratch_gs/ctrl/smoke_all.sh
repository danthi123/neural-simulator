#!/bin/bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday
export MAXTOK=50000
S='{"tsize":"small"}'
for spec in "base|/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/plugins/tfm.py|{\"size\":\"small\",\"lr\":0.001}" "tfmrep|/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/ctrl/tfm_replay.py|{}" "c4rep1|/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/g4/c4.py|{\"rep\":1.0}" "c4rep0|/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/g4/c4.py|{\"rep\":0.0}" "g3c3|/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/g3/c3.py|{}"; do
  IFS='|' read -r t p kw <<<"$spec"
  tools/cpusim.sh 6 -- /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/ctrl/smoke.sh $t $p "$kw"
done
echo done > /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs/ctrl/smoke_all.done
