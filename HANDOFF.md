# HANDOFF (overwrite each session; <= 40 lines). Older state: `git log -p HANDOFF.md` (last long version 1169924cf).

- **TASK (12-01):** the storage wall: a told fact stored in the weights costs language drift in proportion to what is stored
  (15 levers, 0.1B -> 0.4B, `brain/research/2026-11-29-recall-per-drift-candidates.md`), and telling replay answers in the
  user's voice. Studies run as EXPLORE (minutes, never claimed) before CONFIRM (six seeds, prereg, skeptic).
- **OWNER DIRECTIVES (11-28..12-01):** iterate fast (EXPLORE/CONFIRM; no long run predicted to fail with no decision on it);
  novel mechanisms only for walls (name the closest prior method from a literature check; use what this system has that ML
  lacks); NO Fable (Opus 5.5 top tier); no outside non-Claude review; AWS stays at $50/UTC day.
- **STATE:**
  - test2 CLOSED: `brain/experiments/results/2026-11-28-test2-read/VERDICT.md` (K-P FAILED, D2-PR2 FAILED; recompute skeptic APPROVE).
  - Rescope plan rejected twice (`brain/research/2026-12-01-rescope-plan.md`); only the leak-fixed H-key vs H-cost study ran.
  - explore_qkey_01b: UNDEFINED by its own guard (day kept 9/8/11 keyed rows < 12). Post-hoc split on facts the day answered
    right: sleep on the brain's own question+answer gives strict (right-voice) paraphrase recall 3-9 per seed, telling replay
    0 on every cell, at equal or lower drift; sham 0-1. Read: `brain/research/2026-12-01-qkey-read.md` (incl. literature
    check: the loss is context distillation with the hippocampus as context; selection by lived-day retrieval looks new).
- **RUNNING:** explore_qkey2_01b (fresh seeds 10/11/12, 36 of 48 asked, keyed read pre-stated in code), 21 jobs on
  pool40-42, ~1 h from 12-01 ~22:50 UTC. Pinned worktree `_scratch/wt-eng-explore_qkey2` (03dc53bc3), log
  `_scratch/engine_explore_qkey2.log`. Read: `python -m brain.experiments.qkey_sleep read <wt>/brain/experiments/results/explore_qkey2_01b/explore`.
- **NEXT STEP by keyed read:** LEAD -> design question-keyed consolidation with one biological selection ingredient
  (retrieval success/confidence, retrieval-time prediction error, or pre-sleep relevance tag; citations in the read note),
  then a blind whole-transcript read, CONFIRM on six seeds after that. NO-LEAD -> H-cost: target where facts land in the
  weights. INSTRUMENT -> stop. UNDEFINED -> raise asked count or use 0.4B day.
- **12-12 GATE:** unchanged; record the forward-only miss under its own fallback in ARCHITECTURE section 4 (not yet done).
  Any new milestone row needs owner approval.
- **LATER:** K-P in-conversation refusal lock (fresh-state probe `results/2026-11-28-fresh-refusal-probe/`): needs a causal
  control (forced prior refusal / shuffled order) and an answer-rate NEEDS line before any K-P default.
- **3090 / LGG:** gpu_queue PAUSED (resume `bash tools/gpu_queue.sh resume` only when sim needs the card). Lift-Gate-Glue
  gets a 20-22 h window once its step 2 is registered; it messages at start and end; its runs bypass gpu_queue.
  When the owner is gaming: no local compute (pool/AWS fine).
- **AFTER A W REBOOT:** relaunch each engine driver from its OWN pinned worktree (never wt-mixday), no --reset:
  `cd _scratch/wt-eng-<name> && PYTHONPATH=. setsid nohup nice ../../.venv/bin/python -u -m tools.engine <spec> --nodes pool40,pool41,pool42 >> ../engine_<name>.log 2>&1 &`;
  re-arm `tools/attention_watch.py --loop` (silences in `~/Projects/sim-rev/watch/attention_state.json`).
- **OPEN CHORES:** pool route_repo / flip_repo copies can go (routing arc closed, test2 read); RAG index stale;
  `tools/where_ran.py` ignores the life JSON host field; sim-rag-autoupdate.service fails.
- **OWNER WORDS (2026-11-02, verbatim):** "Do all, ensure Hermes and Pi also follow our new methodology. And one
  caveat, I may not noticeably correct you so I don't want that as a benchmark of improvement. All I really care
  about is us making meaningful progress on this project, which has stalled for way too long as I continue to spend
  money on AI to drive it."
- **OWNER (11-28, verbatim excerpt):** "We need to be effectively taking steps to achieve project goals and iterating
  quickly, not spending weeks with multi-hour tests we just sit around and wait on completions for."
