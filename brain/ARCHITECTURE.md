# brain/ — architecture (read this in full at the start of every session)

**Goal (owner, 2026-11-02):** a functional digital brain you can speak with openly, like a young person, that learns
and grows from what it lives through. Not LLM + RAG. Decision record:
`docs/plans/2026-11-02-pivot-functional-digital-brain-DECISION.md`. This package is the NEW core; everything outside
`brain/` is the frozen old codebase (a library of proven mechanisms and a baseline, never imported by default).

## 1. The parts and what each one does

| Part | File | Role in a conversation | Biology it stands for | Today |
|---|---|---|---|---|
| Cortex | `cortex.py` | Reads and speaks. Its recurrent state is the brain's moment-to-moment activity; its matrix memory (per head, k->v associations written by a delta rule) is fast synaptic memory. | Neocortex: slow-learned language and world knowledge | RWKV-7 G1 0.1B, pretrained (declared trade below) |
| Hippocampus | `hippocampus.py` | Stores each experience in one shot as the change it made to cortical memory; brings it back by pattern completion from the current cortical state, and reinstates it as cortical memory, never as pasted text. | Hippocampal indexing + reinstatement | state-delta episodes, cosine pattern completion |
| Memory strength | `hippocampus.py` | Strength grows with use (each recall), spacing, and salience; unused, weak memories fade. Important, often-used things become near-permanent. | Retrieval practice, spacing, emotional enhancement, decay | per-episode strength with power-law decay |
| Sleep | `sleep.py`, `brain.py` | Replays stored episodes (by strength) into the cortex's slow synapses, so later recall needs no hippocampus. Gist survives; detail may fade. | Systems consolidation / semanticization | interleaved text replay into low-rank cortical adapters under a KL guard; runs once per restart (below) |
| Neuromodulators | `modulators.py` | Surprise (the cortex's own prediction error) and affect set how strongly an experience is stored and colour how it speaks. | Dopamine, noradrenaline, acetylcholine, affect | surprise -> encoding gain (first); affect later |
| Self | `self_model.py` | Who it is and who you are: the strongest, most-used memories, so it never loses its own or a friend's name. | Autobiographical self-memory | identity episodes at maximal strength, consolidated first |
| Loop + persistence | `chat.py`, `store.py` | Turn loop; everything above is saved to disk and survives a restart. | Continuity of a life | CLI chat; one brain per `--brain` directory |

**Sleep in the live brain (2026-11-03).** The brain speaks through `LiveCortex` (`brain.py`): the pretrained cortex
plus the adapters sleep trained; with no consolidated synapse it is the pretrained cortex, byte-equal
(`tests/test_brain_sleep.py`, golden recorded with the pre-sleep brain). Restart = a night: `Brain.close()` (chat
`/quit`), or a start with episodes stored since `meta.last_sleep`, runs `Brain.sleep()` once (all episodes, weighted
by effective strength, `brain/sleep.py` unchanged, 240 steps / lr 5e-4 / KL 1 by default); adapters are saved as
`<home>/cortex_adapters.pt` beside the episodes and loaded at start. Birth is not a night. The birth base state is
always read by the pretrained cortex (episodes are deltas from it). Lesions for the weekly test:
`Brain.set_lesions(hippocampus_off=..., consolidated_off=...)` (chat `/forget-off`, `/consolidated-off`).

**Cortex size is configuration (2026-11-03, `research/adopt-15b-steps-1103`).** `--model 0.1b|0.4b|1.5b|PATH` on
`chat`, `eval.weekly`, `brain.night`; the default cortex stays 0.1B until the six-seed 1.5B bar
(`research/2026-11-03-adopt-1.5b-plan.md`). A home records `meta.cortex_model` and refuses another cortex. Sleep
settings come from `brain.SLEEP_DEFAULTS` by size (0.1B row = the values above). Episodes live on the CPU, one file
each (`<home>/episodes/`, scalars in `episodes.json`; older `memory.pt` homes load and migrate). `python -m
brain.night` sleeps a home as its own process (home lock; queue it with `tools/brain_gpu.sh night`); chat
`--night separate|queue` uses it, default still restart = night in-process.

**What is in `Brain` and what is default OFF (2026-11-03, landing-1103).** In and on by default: hippocampus
(default `Hippocampus`, layer-0 key), strength and decay, identity episodes, sleep on restart, lesions. In `Brain` but
OFF: `abstain=False` (feeling-of-knowing gate; pre-registered FAIL, `results/2026-11-03-abstain-in-brain/`), the
abstention-v2 switches `know_rule="fok"` and `reinstate_self_belief=False` (v2 FAIL), `live_self_belief` (confab M2,
PARTIAL), `key="S0"` (the `S_all` switch; FAIL in the live brain, `results/2026-11-03-sall-in-brain`). Cortex size
decided 1.5B (lr 5e-4 / 480 steps / KL 3, six seeds, `results/2026-11-03-cortex-size/`); the default is still 0.1B until
the adoption steps land (`brain/research/2026-11-03-adopt-1.5b-plan.md`). Options
outside `Brain`, not wired: `affect.py` mood modulation (default OFF; iteration 2 NOT PASS), `KeyedHippocampus` with
the `S_all` key (a lead, own bar 0.185 / 0.05; default key unchanged), `UseHippocampus` (strength = tellings; NO-GO;
`RETELL_SIM` is a declared scaffold). Scoring of recall everywhere (sleep smoke, weekly transcript) is the
correct-perspective scorer `experiments/strict_scorer.correct_answer`, not a substring.

## 2. Rules that keep this a brain and not a chatbot

1. **No text retrieval into the prompt.** Memory returns as cortical state (reinstated associations), selected by the
   cortex's current state, never by keyword search over stored text.
2. **Every part must change the conversation.** A part counts only if switching it off changes what the brain says
   on the weekly prompts (lesion test). `brain/eval/` runs these.
3. **Forgetting is allowed; the right forgetting.** Measure savings (relearning is faster than learning fresh), cued
   recall (the right context brings it back), transfer, and zero errors on high-use facts (names, identity). Never
   gate on perfect retention of rarely used detail.
4. **Declared trade.** The cortex's starting ability comes from gradient pretraining (stands in for evolution and
   childhood). Everything learned after birth is learned with local, brain-style rules (state deltas, Hebbian
   accumulation, decay). Self-reports are functional read-outs; never claims of experience.
5. **Not spiking yet, honestly.** The cortex is an artificial recurrent network; the hippocampus is a state-delta
   store. Spiking implementations from the old codebase (BTSP / CA3 hippocampus, neuromodulator circuits) are ported
   in only when they improve the conversation on the weekly test, never for their own sake.

## 3. How we work on it (anti-tunnel rules)

- Progress = the weekly 20-prompt transcripts (`brain/eval/weekly.py`) side by side with last week's, plus one
  fluency number, plus the owner talking to it. A week that changes neither was off track.
- Any single problem gets at most two days; then ship the simplest working thing and list it in
  `brain/SCAFFOLDS.md`, or ask the owner.
- Keep `brain/` small (target under 3,000 lines of code). Port from the old code only what a test says it needs.
- Six-seed preregistered tests only when a capability is claimed for the record; day-to-day work iterates freely.
- **The record and the biology come before every build, not after a correction** (owner 2026-11-02; gate
  `tools/gates/brain_prereq.py`, class BP). Each build step starts with a record brief in `brain/research/`
  (`tools/before_you_build.sh` + the old track's findings: what was tried, what worked, traps), and each new
  experiment or eval declares `# Capability:` (a section of `brain/PREREQUISITES.md`), `# Record:` (that brief or
  the finding it builds on) and, when the capability lacks prerequisites, `# Expected-fail:`. A failure on a system
  missing what the biology needs, or far below the scale where the capability appears, is an expected failure,
  never a mechanism verdict.
- At each milestone checkpoint, run `evolve-skills` on the new core's workflow before starting the next stage.

## 4. Milestones

- **Day 3:** CLI conversation in the cortex's own words with identity memory.
- **Day 7:** hippocampus stores what you tell it, recalls it by context, survives a restart; weekly test running.
- **Day 14:** sleep consolidation; high-use facts never wrong; one lesion visibly changes replies. If not met, stop
  and report.

**Timeline after day 14 (owner-approved 2026-11-02; board tasks carry the same dates):**

| By | Target |
|---|---|
| 2026-11-09 | First weekly conversation test (Hermes); upgraded test with intact / hippocampus-off / sleep arms (Pi). |
| 2026-11-16 | Sleep inside the live brain on every restart; high-use facts never wrong; a lesion visibly changes replies; cortex size chosen (0.4B or 1.5B). |
| 2026-11-30 | Recall from reworded questions (meaning-based selection); mood/arousal state shapes replies (lesion-proven); it asks about what is new to it. |
| 2026-12-14 | A simulated multi-week life with nightly sleep: savings on relearning, cued recall, transfer (the sysadmin example); honest self-reports. |
| 2026-12-12 | Decision gate (owner 11-28, after four local rules failed: `brain/research/2026-11-28-local-rule-research-round.md`): a forward-only, biology-style rule (three-factor / reward-gated allowed, global scalar declared in SCAFFOLDS.md) reaches half of gradient recall on six seeds at 0.1B and 0.4B. If met, the 1.5B step follows; if not, the local-rule milestone is recorded as missed and gradient sleep stays the declared scaffold. |
| ~~early 2027-01~~ | ~~(if the 12-12 gate is met) Sleep learning by that local rule at 1.5B, replacing the 2026-12-31 date.~~ Dropped 12-02: the gate was called MISSED (below). |
| 2027 Q1 | Start moving the core onto the shared spiking substrate; port old-track mechanisms only where they earn their place. |

**12-14 milestone: PARTLY MET, called 12-03** (`brain/research/2026-12-03-milestone-1214-call-prereg.md`; skeptic PARTLY, folded in). The measurement ran (six-seed 15-night life with nightly sleep, twice: TEST v1 11-21, v2 11-28) and P0 is decided (NOT VALID: no forgetting). 0 of 4 capabilities pass: savings UNDEFINED (nothing forgotten), cued recall measured negative, transfer measured negative by the pre-stated rule with an unresolved v1/v2 conflict (v2 passes TRF-T4 6/6), self-reports measured negative (v1 only). The instrument is only partly decoy-checked, the language guard failed in both reads, and section 10's literal reading (3/6 seeds collapsed before night 10) makes it a measured partial at 1.5B. Missing prerequisites behind the negatives: a content-specific store (near-duplicate separation, self/other tag) and forgetting.

**12-12 gate: MISSED, called early on 12-02 (Claude, owner-delegated 12-02: "Follow your best judgement on all
those"; gate wording unchanged).** The fallback applies now: the local-rule milestone is recorded as missed, gradient
sleep stays the declared scaffold (`brain/SCAFFOLDS.md`, "Sleep learning = gradient descent on low-rank cortical
adapters"), and the conditional early-2027-01 row is dropped. Why early rather than on 12-12: no forward-only candidate
is in flight; six rules recalled 0-2 of 12; the local updates barely align with the gradient (credit-map T0 cosine
0.012-0.036) and three-factor does not descend (T2); and the gate's 0.1B gradient reference itself sits at the floor
under the honest scorer, so "half of it" cannot be read there. Ten days hold no design + six-seed confirm at two sizes
on that record. A local rule returns with the spiking-substrate move (2027 Q1 row), not as a separate date.
Status as of 12-01, kept for the record: no forward-only candidate is in flight. Every rule tested so far
(local rule v1, SHY, v2, v3, three-factor T1/T2; reads `brain/experiments/results/2026-11-2[7-8]-*-read.md`) recalls
0-2 of 12 against a bar of half the gradient reference. Unless a new candidate passes by 12-12, the gate's own fallback
applies: the local-rule milestone is recorded as missed and gradient sleep stays the declared scaffold. Caveat for the
gate read: the gradient reference numbers (gradient 3/12, gradient_rank 10/12 at 0.1B) were scored with key-presence
scorers; on 12-01 the qkey studies showed `strict_scorer.score` credits tautologies and `correct_answer` puts 0.1B
recall at the floor (`brain/research/2026-12-01-qkey-read.md`), so the read rescores both sides with `correct_answer`.
