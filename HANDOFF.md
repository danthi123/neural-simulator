# HANDOFF (overwrite each session; <= 40 lines). Older state: `git log -p HANDOFF.md` (last long version 1169924cf).

- **OWNER DIRECTIVES (11-28..12-04):** iterate fast (EXPLORE in minutes, CONFIRM six seeds + prereg + skeptic); novel
  mechanisms for walls (name the closest prior); NO Fable; no outside non-Claude review; AWS <= $50/UTC day.
  12-04: "Done gaming, continue autonomously".
- **CLOSED 12-01..12-03 (each note has a Result):** storage line (`2026-12-01-qkey-read.md`); drift arc (explore_release,
  night_trace, UCD, MSH, P2 slot keys; `2026-12-03-*`); echo per-turn gating (`2026-12-03-echo-lesion-split.md`: the
  told-fact echo needs the slept synapses, which also hold most told content in the user's voice); HFC
  (`2026-12-03-heard-frame-consolidation.md`: the loop moves to another told sentence); RSE (`2026-12-03-resonant-state-engrams.md`).
  **12-14 milestone PARTLY MET, called 12-03** (`2026-12-03-milestone-1214-call-prereg.md`; ARCHITECTURE section 4).
- **VOICE + SELECTION (12-03..04, B night-4 homes s10-12 at `_scratch/brainv2/aws/20261203-08*/work/homesB_s1*/trunk`):**
  forcing the RIGHT episode (native 1.5B gain 0.5) carries told content 6-8/8 (`2026-12-03-oracle-fetch-gain.md`); with the
  slept synapses OFF and asked FRESH, the pretrained speaker answers in the listener voice ("You drive a red Volvo.")
  (`2026-12-03-rvt-amendment-and-prereg.md` s4; `2026-12-04-raw-rank-pretrained-speaker.md` native-vs-forced); in sequence,
  carry-over spoils slept-off answers. Native selection is the limit: fetch diagnostic HIT 4 / WEIGHT 6 / KEY 7 / GATE 1 of 18.
  QCR (answer PMI vs null question) KILL. **rho = trace-dependence of each candidate's own answer (pretrained, fresh) is a
  LEAD** (`2026-12-04-qcr-selection-diag.md` amendment R): right episode 14/15 in-set, 6 of 9 distinct items; skeptics PARTLY x3.
  Exploratory reply preview on the dev homes: slept on, right fetches 6/3/3 vs 0/2/2, content kept, voice 0-2/7.
- **rho OUT-OF-SAMPLE DONE (12-04, `2026-12-04-rho-confirm-prereg.md`, results `brain/experiments/results/rho6/`, six fresh lives s42-102, homes at `_scratch/brainv2/aws/20261204-02*/work/rho6B_s*/trunk`):** ANYTHING ELSE (rho HIT 19 vs weighted 13; needs 26). Skeptic PARTLY: raw-S0 top-1 alone is a source on 25/36 told rows vs rho 29/36 vs weighted 13/36: most of the gain is dropping the strength weighting; 15 distinct items. **NOW: B* confirm** (`brain/research/2026-12-04-bstar-confirm-prereg.md`, frozen: rho-ranked raw top 8, fire iff rho >= 0.873; firing-rule workflow `_scratch/firing_rule_wf.md`): 12 fresh 4-day B lives s200-211 on 6 AWS g5 (`_scratch/bstar12_aws.sh`, ~$20, homes pulled) -> chain `_scratch/bstar12/after.sh` (qcr_diag on each night-4 trunk, W 3090) -> `results/qcr/read_bstar.py` (rotating items primary). If W went offline: pull each with `AWS_BRAIN_STATE=research/queue/.aws_brain_2026-12-04-bstar12-pN AWS_BRAIN_PULL_WORK=1 bash tools/aws_brain_batch.sh pull` (N=1..6). Carry-over with the slept synapses off is a separate open defect. Weekly: no default changed since 11-26; run one when a default flips.
- **12-12 GATE: MISSED, called early 12-02** (owner delegated 12-02: "Follow your best judgement on all those").
  Recorded in ARCHITECTURE section 4; gradient sleep stays the scaffold; early-2027-01 row dropped; board #287 -> 2027-03-31.
- **LATER:** K-P in-conversation refusal lock (fresh-state probe `results/2026-11-28-fresh-refusal-probe/`): needs a causal
  control (forced prior refusal / shuffled order) and an answer-rate NEEDS line before any K-P default.
- **3090 / LGG:** 12-04: LGG D1b block (cap 1.5 GPU-h) on the 3090; gpu_queue PAUSED; the B* chain queues after the AWS pull and waits: RESUME the queue when LGG reports D1b done (or if it is silent past ~2 h). The rho6 chain (`_scratch/rho6/after.sh`, ~1 GPU-h) queues after the AWS pull (~05:45) and starts only when the queue is resumed: resume when LGG reports D1 done.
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
