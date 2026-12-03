# HANDOFF (overwrite each session; <= 40 lines). Older state: `git log -p HANDOFF.md` (last long version 1169924cf).

- **TASK (12-01):** the storage wall: a told fact stored in the weights costs language drift in proportion to what is stored
  (15 levers, 0.1B -> 0.4B, `brain/research/2026-11-29-recall-per-drift-candidates.md`), and telling replay answers in the
  user's voice. Studies run as EXPLORE (minutes, never claimed) before CONFIRM (six seeds, prereg, skeptic).
- **OWNER DIRECTIVES (11-28..12-01):** iterate fast (EXPLORE/CONFIRM; no long run predicted to fail with no decision on it);
  novel mechanisms only for walls (name the closest prior method from a literature check; use what this system has that ML
  lacks); NO Fable (Opus 5.5 top tier); no outside non-Claude review; AWS stays at $50/UTC day.
- **STATE:** test2 CLOSED (`brain/experiments/results/2026-11-28-test2-read/VERDICT.md`). qkey at 0.1B floors (`brain/research/2026-12-01-qkey-read.md`).
- **STORAGE LINE CLOSED (12-01..02, `brain/research/2026-12-01-qkey-read.md`):** q night bleeds siblings; `store_answers` OFF.
- **TASK (12-02, owner-delegated pick):** multi-night language drift (B: KL n1 0.14 -> n15 2.4, "My name is is Nova.").
  **explore_release READ (12-02, `brain/research/2026-12-02-explore-release.md`, results `brain/experiments/results/explore_release/`):**
  by the letter "anything else" (DOSE-LEAD 0/3, DEAD 0/3). Replaying only unlearned episodes makes a recency attractor
  (s11 "I water my tomatoes every evening.", s12 "Nova."; KL is blind to it: always read probe collapse beside KL).
  Dose explains part of drift only (cut arms 0.48-0.80x B). HALF (240 steps) best on 3 dev seeds (KL and H-off recall), plumbing.
  `replay_release` stays OFF. **night_trace READ (12-02, `brain/research/2026-12-02-night-trace.md`, results
  `brain/experiments/results/night_trace/`):** instrument valid (identical to the untraced lives); by the letter STEADY, skeptic
  NARROWED -> ANYTHING ELSE. Each night: a 1-3 step kick, then held-out KL FALLS to 0.48-0.75x its start by step 4-32, then
  the late night (after step 64) rebuilds it; keep-set KL stays 0.02-0.06x held-out (the keep term holds only its own texts).
  **UCD STOPPED (12-03, `brain/research/2026-12-03-uncoupled-reactivation.md` Result; lives `brain/experiments/results/uncoupled/`):** run 2 by the letter VOID (3-point grad-ratio trace only; hinge fired 9/9 nights). Descriptively it halved WRONG-CUE (56->27) AND RIGHT-CUE (49->28), amplified the self-reply attractor (leaks 4->41/540, "Sure, you're Dan, my friend.") and drift (n4 KL 1.3-1.5x B). Depressing told tails frees probability for the strongest permanent reply, not the right memory. `uncoupled` stays OFF; no rerun, no lesion (A3 trigger unmet). **NOW (12-03 ~07:30): MSH** (minimum-snapshot hold, `brain/research/2026-12-03-min-snapshot-hold.md`, switch `Brain(sleep_hold="msh")` OFF; design workflow pick, `_scratch/drift_design_wf.md`): learned episodes are held to their state at the night's own drift minimum. Stage 0 0.1B CPU smoke `_scratch/msh_smoke/run.sh`; then 3 g5 s10-12 vs banked night_trace B; read `brain/experiments/results/msh/read.py`.
- **12-12 GATE: MISSED, called early 12-02** (owner delegated 12-02: "Follow your best judgement on all those").
  Recorded in ARCHITECTURE section 4; gradient sleep stays the scaffold; early-2027-01 row dropped; board #287 -> 2027-03-31.
- **LATER:** K-P in-conversation refusal lock (fresh-state probe `results/2026-11-28-fresh-refusal-probe/`): needs a causal
  control (forced prior refusal / shuffled order) and an answer-rate NEEDS line before any K-P default.
- **3090 / LGG:** LGG done with the GPU for the night 12-03 ~06:00; gpu_queue RESUMED (idle). LGG asks before a GPU check. LGG runs bypass gpu_queue; pause the queue (`bash tools/gpu_queue.sh pause`) when LGG asks for
  the card. Owner gaming: no local compute (pool/AWS fine).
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
