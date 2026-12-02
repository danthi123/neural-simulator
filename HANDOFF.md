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
- **RESULT (12-02, explore_qlive15b, AWS):** VOID as a product test (its reference arm was the three-factor
  parameterisation at 5e-4, collapsed even at 12 facts); the q nights at 3e-5 repeat; the bleed is not a dose effect.
- **STORAGE TIMEBOX (12-01..12-02): KEEP the q night, new limit.** In-context ceiling (qkey_incontext, skeptic NARROWED):
  the night makes the bleed (unslept 0 -> 4-6, the rate 2.9B shows with every telling in plain view). Live path
  (`Brain(store_answers=)`, default OFF; `brain/experiments/qlive_brain.py`; interleaved day + key S_all, since the
  block day misroutes on S0 and echoes): NO-LEAD; s11-12 recall up, user voice 7/12 -> 0, bleed +1/+2, drift x2; s10
  stored question echoes (guard added). Note's last 3 sections.
- **RUNNING (12-02, W 3090 gpu_queue):** explore_qlivebrain2 (pre-stated VOICE-LEAD vs an off-vs-off night spread):
  `_scratch/qlive_brain/{on2,offns}_s1[012].json`; read by hand against the note's last bullet, then commit
  results under `brain/experiments/results/explore_qlivebrain/`. VOICE-LEAD -> six-seed CONFIRM prereg on the voice defect.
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
