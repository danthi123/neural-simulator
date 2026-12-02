# HANDOFF (overwrite each session; <= 40 lines). Older state: `git log -p HANDOFF.md` (last long version 1169924cf).

- **TASK (12-01):** the storage wall: a told fact stored in the weights costs language drift in proportion to what is stored
  (15 levers, 0.1B -> 0.4B, `brain/research/2026-11-29-recall-per-drift-candidates.md`), and telling replay answers in the
  user's voice. Studies run as EXPLORE (minutes, never claimed) before CONFIRM (six seeds, prereg, skeptic).
- **OWNER DIRECTIVES (11-28..12-01):** iterate fast (EXPLORE/CONFIRM; no long run predicted to fail with no decision on it);
  novel mechanisms only for walls (name the closest prior method from a literature check; use what this system has that ML
  lacks); NO Fable (Opus 5.5 top tier); no outside non-Claude review; AWS stays at $50/UTC day.
- **STATE:**
  - test2 CLOSED: `brain/experiments/results/2026-11-28-test2-read/VERDICT.md` (K-P FAILED, D2-PR2 FAILED; recompute skeptic APPROVE).
  - qkey at 0.1B (`brain/research/2026-12-01-qkey-read.md`): 01b UNDEFINED, qkey2 VOID (lenient scorer); the 0.1B
    day floors. 1.5B day studies at gains 1-6 were the wrong setting (live gain is 0.5); withdrawn.
- **RESULT (12-02, explore_qkey15b, 1.5B live day, W 3090):** NO-LEAD by the pre-stated letter, but the criterion
  passed: sleep on the brain's own correct answers (q_own, lr 3e-5) answers reworded questions correctly 0.67/0.80/0.77
  vs telling replay 0.42/0.13/0.00 at matched drift, sham 0.07-0.08, voice clean (hand-read 13/15 real). Blocked by
  false recall 5-6 vs band max 4: told names leak onto never-told questions ("Your favourite movie is Dune.").
  Read: `brain/research/2026-12-01-qkey-read.md` (last section).
- **NEXT STEP:** the wall is answer-question binding (cross-talk), not storage cost or voice. (1) Measure the unslept
  1.5B day's false recall on the 12 never-told (tell_ref's band max 4 comes with 44-55% refusal). (2) Mechanism for
  binding with a literature novelty check first (q_own trains ~half wrong day answers too: kept 27-29, correct 12-15).
  3090 belongs to LGG now (all-clear sent 12-02 02:30Z); 1.5B jobs need ~7 GB -> AWS or wait for LGG's end message.
  Harness bug to fix: live_day right_fetch compares the user line only (wrong for --store-form exchange).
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
