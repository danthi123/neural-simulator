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
  - qkey studies (`brain/research/2026-12-01-qkey-read.md`): 01b UNDEFINED (guard); qkey2 "LEAD" REFUTED on instrument
    (strict_scorer.score credits tautologies) -> rescored with correct_answer: all arms floored, VOID. The 0.1B day speaks
    a correct answer on 3-5 of 36 asked despite 17-29 right fetches: candidate missing prerequisite = speech from a
    reinstated episode. Designs (workflow) judged not novel; none built.
- **RUNNING:** explore_dayscale (day only, 0.1B/0.4B/1.5B x seeds 10-12, correct_answer), pinned
  `_scratch/wt-eng-explore_dayscale` (553bd7e08), log `_scratch/engine_explore_dayscale.log`.
- **NEXT STEP (pre-stated in the spec):** smallest scale with >= 12/36 correct on all seeds -> rerun the qkey comparison
  there scored with correct_answer; none -> the wall is reinstatement-to-speech (day side) before any sleep method;
  off_correct > 3 -> instrument problem. Any mechanism design needs a literature novelty check first.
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
