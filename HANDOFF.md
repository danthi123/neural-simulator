# HANDOFF (overwrite each session; <= 40 lines). Older state: `git log -p HANDOFF.md` (last long version 1169924cf).

- **TASK (12-01):** the storage wall: a told fact stored in the weights costs language drift in proportion to what is stored
  (15 levers, 0.1B -> 0.4B, `brain/research/2026-11-29-recall-per-drift-candidates.md`), and telling replay answers in the
  user's voice. Studies run as EXPLORE (minutes, never claimed) before CONFIRM (six seeds, prereg, skeptic).
- **OWNER DIRECTIVES (11-28..12-01):** iterate fast (EXPLORE/CONFIRM; no long run predicted to fail with no decision on it);
  novel mechanisms only for walls (name the closest prior method from a literature check; use what this system has that ML
  lacks); NO Fable (Opus 5.5 top tier); no outside non-Claude review; AWS stays at $50/UTC day.
- **STATE:** test2 CLOSED (`brain/experiments/results/2026-11-28-test2-read/VERDICT.md`). qkey at 0.1B floors (`brain/research/2026-12-01-qkey-read.md`).
- **STORAGE LINE CLOSED (12-01..02, `brain/research/2026-12-01-qkey-read.md`):** the q night (sleep on its own correct
  answers, 3e-5) answers reworded questions 0.67-0.80 vs 0.00-0.42 at matched drift (harness) but makes a sibling bleed
  (4-6/12; unslept 0); live path needs S_all + an interleaved day; night-to-night spread swamps the voice effect;
  `Brain(store_answers=)` OFF. qlive15b VOID (wrong reference parameterisation).
- **TASK (12-02, owner-delegated pick):** multi-night language drift (B: KL n1 0.14 -> n15 2.4, "My name is is Nova.").
  **explore_release READ (12-02, `brain/research/2026-12-02-explore-release.md`, results `brain/experiments/results/explore_release/`):**
  by the letter "anything else" (DOSE-LEAD 0/3, DEAD 0/3). Replaying only unlearned episodes makes a recency attractor
  (s11 "I water my tomatoes every evening.", s12 "Nova."; KL is blind to it: always read probe collapse beside KL).
  Dose explains part of drift only (cut arms 0.48-0.80x B). HALF (240 steps) best on 3 dev seeds (KL and H-off recall), plumbing.
  `replay_release` stays OFF. **RUNNING night_trace** (`brain/research/2026-12-02-night-trace.md`, pre-stated KICK/STEADY):
  Brain(sleep_trace=) B x seeds 10-12, 4 nights, AWS 3x g5 via `_scratch/trace_aws.sh` (results `_scratch/brainv2/aws/<batch>/`,
  state `research/queue/.aws_brain_2026-12-02-trace-*`). 0.1B smoke: trace end = lang_guard KL exactly. 12-14 row undecided.
- **3090:** LGG released it 12-02; owner told LGG to re-plan itself (SN4 design, CPU); it messages before a 1-3 GPU-h check.
- **12-12 GATE: MISSED, called early 12-02** (owner delegated 12-02: "Follow your best judgement on all those").
  Recorded in ARCHITECTURE section 4; gradient sleep stays the scaffold; early-2027-01 row dropped; board #287 -> 2027-03-31.
- **LATER:** K-P in-conversation refusal lock (fresh-state probe `results/2026-11-28-fresh-refusal-probe/`): needs a causal
  control (forced prior refusal / shuffled order) and an answer-rate NEEDS line before any K-P default.
- **3090 / LGG:** LGG's runs bypass gpu_queue; pause the queue (`bash tools/gpu_queue.sh pause`) when LGG asks for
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
