# HANDOFF (overwrite each session; <= 40 lines). Older state: `git log -p HANDOFF.md` (last long version 1169924cf).

- **TASK (12-01):** the storage wall: a told fact stored in the weights costs language drift in proportion to what is stored
  (15 levers, 0.1B -> 0.4B, `brain/research/2026-11-29-recall-per-drift-candidates.md`), and telling replay answers in the
  user's voice. Studies run as EXPLORE (minutes, never claimed) before CONFIRM (six seeds, prereg, skeptic).
- **OWNER DIRECTIVES (11-28..12-01):** iterate fast (EXPLORE/CONFIRM; no long run predicted to fail with no decision on it);
  novel mechanisms only for walls (name the closest prior method from a literature check; use what this system has that ML
  lacks); NO Fable (Opus 5.5 top tier); no outside non-Claude review; AWS stays at $50/UTC day.
- **STATE:** test2 CLOSED (`brain/experiments/results/2026-11-28-test2-read/VERDICT.md`). qkey at 0.1B floors (`brain/research/2026-12-01-qkey-read.md`).
- **RESULT (12-02, explore_qkey15b, W 3090):** NO-LEAD by the letter; sleep on the brain's own correct answers (q_own,
  3e-5) answers reworded questions 0.67/0.80/0.77 vs the telling night 0.42/0.13/0.00 at matched drift; blocked by
  the sibling bleed (told names on never-told sibling questions, 5-6 of 12). `brain/research/2026-12-01-qkey-read.md`.
- **RESULT (12-02, explore_qlive15b, AWS, 15/15 rc 0; instance terminated):** product question VOID. Its `live` arm
  was the three-factor parameterisation (A from 0, B fixed) at lr 5e-4, which collapses even at 12 facts (3090 load
  test), so it never stood in for the live night. Kept: the q nights at 3e-5 repeat (keyed 0.62-0.80, drift ~0.1);
  the sibling bleed (4-6 of 12) does NOT fall with dose (1e-5: recall drops, bleed stays). Note's last 2 sections.
- **RUNNING (12-02, W 3090 via gpu_queue, resumed):** `brain/experiments/qkey_incontext.py` at 1.5B and 2.9B (all 48
  tellings in context, same probes): is the bleed the cortex's own binding at 1.5B (11-17: told name reused in
  context 1.5B 11/48 vs 2.9B 1/48)? Out: `_scratch/qkey_incontext/ic_*.json`. Then tell_plus_q 3e-5 at 12/24 facts.
  If 1.5B bleeds in context ~4-6/12 and 2.9B not: the bleed is a 1.5B prerequisite gap; next = q night at 2.9B
  (memory check first). Storage-wall timebox (2 days from 12-01) ends today: write KEEP/KILL with this read.
- **3090:** LGG released it 12-02 (its re-plan waits on the owner); it messages before it needs the card back.
- **12-12 GATE:** unchanged; record the forward-only miss under its own fallback in ARCHITECTURE section 4 (not yet done).
  Any new milestone row needs owner approval.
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
