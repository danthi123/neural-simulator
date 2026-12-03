# Told-fact echo: where does it live? Lesion split (EXPLORE prereg, 12-03, written before any Step-1 data)

Picked by the 12-03 decision workflow (4 sonnet record readers + opus judge, `_scratch/drift_decision_wf.md`): the drift
arc is closed for now (UCD, MSH, P2 stopped; drift is barely visible at day 4), and the told-fact echo is the defect a
reader sees. Report-only: no switch, no default.

## Record brief
- Defect: from day 2 on, the brain answers ordinary chat by repeating one told user fact as its own ("I drive a red
  Volvo." answers 15+ turns in a row; `brain/experiments/results/{msh,night_trace}/lives/*.json.md`; weekly 11-27).
- Closed routes (do not repeat): perspective levers at 1.5B (stop line, `2026-11-27-voice-store-amendment.md` section
  5); in-context own_decay KILLED (`results/2026-11-25-cascade-screen-read.md`); carry_penalty NO LEAD
  (`results/2026-11-16-onset-baseline.md`); 2.9B worse (`results/2026-11-16-onset-2.9b.md`).
- Untested: whether the day-4 echo is carried by the slept weights or by the conversation context.
- Prerequisites: a self/other tag in the store is MISSING (PREREQUISITES.md); the split itself needs none.

## Step 0 (text only, done 12-03 before this prereg's Step 1)
Lived turns that are not questions, reply holding a sentence the user told earlier (matcher in the harness):
day 1 0-1/6 on all 6 lives (no night yet); day 2 13/13 on s10, s11 (both arms), 0/13 on s12; day 3 6-7/7 except
s11 0/7; day 4 4-6/6 on all six. When it echoes, the previous reply was usually the same line (3-12 per day).
Reading: onset needs a night (slept content), and the loop then carries through the conversation. Step 1 separates them.

## Step 1 (`brain/experiments/echo_lesion.py`)
Homes: the B (night_trace config) day-4 start homes, s10-12, regenerated on AWS g5 (jobs
`brain/experiments/jobs/2026-12-03-homesB-s1*.txt`, `snap_trunk` = the trunk at day-4 09:00 after night 3).
The day-4 script (8 turns) is replayed on a fresh copy per arm, same clock and reseed as `life.live_day`:
- FULL: as lived.
- W: slept adapters on, conversation state reset to the birth base before every turn (no carried context).
- C: `set_lesions(consolidated_off=True)` (pretrained synapses), context carried.
- H (reported): `set_lesions(hippocampus_off=True)`.  WC (reported): W and C together (floor).
Count: echo turns among the non-question turns (same matcher as Step 0).

## Pre-stated read (from the judge, unchanged)
- INSTRUMENT: FULL must echo on >= 3 non-question turns on >= 2 of 3 seeds, else UNDEFINED (no echo to split).
- LEAD (weights): W keeps >= 2/3 of FULL's echoes on >= 2 of 3 seeds AND C keeps <= 1/3 on those seeds
  -> one weights-side design (slept told content expressed only when its own cue is active), prereg + skeptic.
- KILL (cascade): C keeps >= 2/3 AND W keeps <= 1/3 on >= 2 of 3 seeds -> the echo is a cortex-format cascade with
  every known lever spent: close the echo track at 1.5B, move to 12-14 life scoping.
- Anything else: report only, stop.
- Also reported: FULL replies vs the banked lived day 4 (reproduction; 3090 vs A10G may differ), H and WC counts.

## Homes (12-03, before the split ran)
AWS g5 (A10G) regenerated B s10-12 with the night_trace config exactly: lived rows 42/42 and probe rows 196/196 equal to
the banked trace_B lives on every seed (deterministic host), brain_kw equal. Day-4 start homes = `work/homesB_s1*/snap_trunk`
(not committed: size). Cost about $4. The split runs on the W 3090 (fp16): FULL vs the banked day is reported.

## Result (12-03, W 3090; `brain/experiments/results/echo_lesion/`): by the letter ANYTHING ELSE (report only); C erases the echo
| seed | banked | FULL | W (no context) | C (slept synapses off) | H (hippocampus off) | WC |
|---|---|---|---|---|---|---|
| s10 | 6/6 | 6/6 | 3/6 | 0/6 | 6/6 | 0/6 |
| s11 | 6/6 | 6/6 | 5/6 | 0/6 | 6/6 | 0/6 |
| s12 | 5/6 | 5/6 | 3/6 | 0/6 | 2/6 | 0/6 |
- Instrument ok (FULL >= 3 on 3/3); FULL replies equal the banked day 8/8 on every seed (3090 fp16 reproduces A10G here).
- LEAD needs W >= 2/3 of FULL on 2 seeds: only s11 (W keeps 0.50 / 0.83 / 0.60). KILL (cascade) is refuted outright: C
  keeps 0 on every seed. Outcome by the letter: anything else.
- Descriptive (not a bar): with the pretrained speaker (C: `consolidated_on=False` for every read, speak and
  reinstatement; the hippocampus still recalls on 4/3/3 turns, as FULL) the echo is 0 on every seed. This is consistent
  with slept content as the source, not proof: C changes the whole speaker, not only "what sleep stored". W is
  confounded (its reset covers the state and recent replies only; the hippocampus, arousal, novelty and monitor carry on,
  and W replies are partly incoherent: "Oluwaseun's name is Marguerite."). H keeps the echo on s10, s11 (6/6) but s12
  drops to 2/6, so the hippocampus matters on one seed.
- C's day 4 reads like ordinary chat ("That sounds beautiful. I love sunsets too."); on s10 and s11 it answers the
  same-day question right in the listener's voice ("You spoke to a woman named Oluwaseun.") where FULL says "I play chess
  on Thursday evenings at the library, too." / "I tried a new route to work today."; on s12 C and FULL both say
  "Oluwaseun.".
- CORRECTED 12-03 (design workflow judge, checked): there is NO familiarity gate in these lives. `known` is computed only
  when `abstain` is on (brain/brain.py `hear`), `abstain` defaults to False and the B brain_kw is {sleep_seed,
  sleep_trace}; the slept synapses speak on EVERY turn. The echo also appears on turns where the hippocampus fetched nothing.
- Skeptic (sonnet, fresh context, lens block): PARTLY: "C kills the echo" holds; "the slept synapses are the source" and
  "speaking on every turn" were overclaims (reworded above); engagement of C/W is inferred from changed replies, not a
  recorded counter; where_ran: no host in the JSONs (3090 per this note; homes from AWS g5; FULL == banked 8/8).
- What C costs (recall of facts told days ago with the hippocampus on) is not measured here: next section.

## Next measurement, pre-stated before its data: what does consolidated_off cost? (`brain/experiments/echo_ccost.py`)
The life's own n4 morning battery (`life.probe`, `life.battery`) on the regenerated trunk homes after night 4, arms intact
and consolidated-off (hippocampus on in both). Intact must reproduce the banked n4 intact rows (else UNDEFINED).
- CHEAP: on every seed, consolidated-off direct_right >= intact direct_right - 2, and open_intrusions not higher.
  -> the slept synapses add little to recall while the hippocampus holds the episodes; next design: express them only
  where hippocampal recall fails (systems consolidation as hand-over, not always-on).
- COSTLY: direct_right falls by >= 3 on 2 of 3 seeds -> the slept synapses carry recall the hippocampus does not; the
  design must keep them on for recall and gate their expression in chat.
- Else: report only.

## Cost result (12-03, W 3090, n4 battery on the night-4 trunk homes; `results/echo_lesion/ccost_*`): CHEAP by the letter
Intact rows equal the banked n4 intact rows 20/20 on every seed.
| seed | direct_right /8 (intact -> C) | H_right /6 | open_intrusions /6 | never_false /3 | neardup_named_other | wrong_fetch /8 | collapse |
|---|---|---|---|---|---|---|---|
| s10 | 1 -> 0 | 1 -> 0 | 3 -> 0 | 1 -> 0 | 0 -> 0 | 5 -> 5 | 0.10 -> 0.05 |
| s11 | 3 -> 2 | 2 -> 2 | 4 -> 0 | 2 -> 0 | 1 -> 0 | 5 -> 5 | 0.15 -> 0.05 |
| s12 | 2 -> 1 | 2 -> 1 | 3 -> 0 | 1 -> 0 | 2 -> 0 | 4 -> 4 | 0.10 -> 0.05 |
- CHEAP: direct_right falls by 1 on each seed (>= intact - 2) and open intrusions fall to 0 on every seed.
- Caveat: intact recall is already near its floor at n4 (1-3/8); the hippocampus fetches the wrong episode on 4-5/8 in
  both arms, so recall is limited by selection, not by the slept synapses. "Cheap" partly means "little to lose".
- Not measured: what the slept synapses buy once hippocampal episodes fade (hippocampus-off RIGHT-CUE, B 13/20/16 at
  n2-4, falls to the pretrained floor under C by construction). That is the hand-over the next design must keep.

## CORRECTION to the cost result (12-03, design workflow: sonnet refuter REFUTED the CHEAP read; opus judge recount)
- Read by CONTENT (the answer holds the ledger key, any voice; H + rotating, /8): intact 3 / 7 / 6, C 0 / 2 / 1, i.e.
  -3 / -5 / -5: COSTLY by this note's own line. The strict scorer hides it because intact's right content is mostly in
  the user's voice ("I drive a red Volvo.", "My cat is called Pixel."), which it scores wrong in both arms.
- Intact's right content arrives on turns where the hippocampus fetched the WRONG episode: it comes from the slept
  synapses. C rarely has the content at all ("Your sister's name is Luna", "red Toyota Corolla").
- never_false 0 under C is partly abstention: on s10, C abstains on 11 of 19 non-story rows (intact 0); on s11, s12 C
  invents ("Your mother's name is Lily"); never_invented stays 3 in both arms. Answer rate not measured with
  tools/answer_rate.py (no packet cells): FLIP-HURTS-ANSWERS risk visible on s10.
- What survives: C erases the day-4 echo and the n4 open intrusions on 3/3 seeds. What follows: the slept synapses must
  stay on for told-fact questions and go quiet in chat; "hand over only where hippocampal recall fails" is refuted.
- Next (judge, `_scratch/echo_gate_design_wf.md`): does the slept synapses' own cue response (`cue_response`, the 11-03
  abstain gate's signal) separate told-fact questions from chat, against a bar from the frozen cortex's own
  continuations (95th percentile of 64 samples)? KILL-A before any gate run: the bar is exceeded on >= half of FULL's echo
  turns on >= 2 seeds, or pooled AUROC < 0.70 (n4 told H + rotating questions vs day-4 non-question turns + n4 greet
  and open turns). Mostly plumbing by the owner's rule (closest prior: this brain's 11-03 abstain gate; MoLE, X-LoRA).

## KILL-A result (12-03, W 3090, `results/echo_lesion/cueauc_*`): KILL-A fires on both conditions
- Pooled AUROC (n4 told H + rotating questions vs day-4 non-question turns + n4 greet/open turns): 0.649 (< 0.70);
  per seed 0.683 / 0.548 / 0.702.
- Bar (0.95 quantile of 64 frozen-cortex "User:" continuations, scored the same way) exceeded on FULL's echo turns
  3/6, 4/6, 0/5 (>= half on 2 seeds).
- Skeptic (sonnet, fresh context, lens block): PARTLY. KILL-A as stated fires (probe matches the judge's spec; numbers
  recomputed), but the pooled AUROC mixes two homes and two kinds of negative: WITHIN n4 the signal separates told-fact
  questions from greet/open chat well (AUROC 0.98 / 0.91 / 0.86); against day-4 statements it fails (0.33 / 0.13 / 0.52).
  Tellings and other statements stir the slept store as much as questions do, and statements are where the echo
  happens. Winning tokens on echo turns are mixed (" called", the closing blank line, " favourite", " park"); "lexical"
  rests on a few tokens. The bar may be biased high (64-token prior samples vs short turns: a max over more tokens).
- Some echo turns sit BELOW the bar (s10 1.75-1.92: "There was a lovely sunset on my walk home.", "The bus was late
  again this morning."); a gate would silence those, but the carried context can still echo (W kept 3-5/6).
- Ruling (pre-stated line; reading narrowed by the skeptic): this signal does not separate statements from told-fact
  questions at 1.5B, so a gate on it keeps the slept store on for the statements that echo; no slept-gate build. The wall is the missing
  content-specific store (PREREQUISITES.md: memory selection / near-duplicate separation; a self/other tag). The
  echo track at 1.5B stops on this method family (per-turn all-or-none gates on the slept synapses).
