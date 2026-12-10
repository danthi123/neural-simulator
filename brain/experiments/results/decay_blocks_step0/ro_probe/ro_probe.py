# Capability: Lifelong learning
# Record: brain/research/2026-12-11-uge-cr-step0-prereg.md (exploratory addendum: retirement-only savings probe)
# Expected-fail: exploratory, no bar
"""EXPLORATORY (12-10, not registered): retirement-only savings probe. The ro_11 home (retirement on, block gains never
touched) stands in for the trunk; night 5 keeps gains untouched (no decay, no raise) on R / X / FR."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain.experiments import decay_blocks_step0 as D   # noqa: E402

for a in D.ARMS:
    D.LINE_FLAGS[a] = {"_decay_gains": False, "_decay_retire": False}
D.main(sys.argv[1:])
