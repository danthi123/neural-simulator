# HIL Step 0b: hippocampal-index licensing of the slept expression (prereg, 12-14, BEFORE any HIL home is scored)

Owner delegation 12-13 (verbatim, as in `2026-12-13-erm-r-plumbing-0b-prereg.md`): "any pending decisions or input that's
needed from me, follow your best judgement with the mindset of progressing towards achieving the primary project goals."
Slot ruling unchanged: a wake-side expression gate with no person / role / owner / source label takes no blurting slot.

## Why this, and what it is NOT (record)
- erm_r 0b KILL-0b (K3): the R gate is dose, not cue gating (content - intrusions 16 vs damp:0.5 19; damp:0.5 content 25 /
  intrusions 6, damp:0.75 31 / 13; INTACT 21 / 22; A0 5 / 1; every partial damp names the fox from told content 6/6 homes,
  INTACT 3/6, A0 1/6). CRL S0a: the slept on-off covert state points at the asked episode 5/96 vs the frozen cortex's 57/96:
  the slept contribution is NOT cue-addressed, so no gate read off the slept synapses can select.
- B* (`2026-12-04-bstar-confirm-prereg.md`, told-aware): the hippocampus's own recollection signal IS cue-addressed:
  open + greet false fires 0/84 (today 55/84), rotating told HIT 15 / WRONG 0, never 4/36.
- Closest priors: SWITCH (`2026-12-04-speaker-switch-prereg.md`): the OPPOSITE routing (slept OFF on B*-fired turns), KILL
  by carry-over. recollection_boundary guard / owner / selfmon: a fire changes the speaker or state; slept stays ON on
  unfired turns. erm_r: a cortical R licence, KILL dose. HIL keeps the carried conversation and the speaker; it turns the
  slept terms DOWN where the hippocampus does not recognise the heard turn as an episode it holds.
- Biology: hippocampal indexing theory (Teyler & DiScenna 1986; Teyler & Rudy 2007) and CLS: cortical reinstatement of a
  stored pattern is driven by the hippocampal index of the matching episode. Here: consolidated (slept) cortical terms are
  EXPRESSED on a turn only when the hippocampus recognises the turn (B* fires). Recall, commit and sleep are untouched.

## Mechanism (switch `Brain(expression_mode="hil:<g_fire>:<g_nofire>")`, default None; brain/erm.py, Brain._hil_read)
Per heard turn, before the reply and at full gain: B* = `recollection.bstar` (the recollection path's call: raw-S0 top K=8,
rho on the pretrained cortex from the birth base, the size bar `BAR_BY_SIZE["1.5b"]` = 0.873, skip = permanents only under
recall_skip_permanent). Only a question ("?") with a non-empty, enabled hippocampus is read; else no fire. g = g_fire on a
fire, else g_nofire; g multiplies every slept low-rank term for this turn's read and reply only (the existing expr_gain
window, exactly as erm_r / damp). No RNG, no state, no episode touched; no calibration. info["erm"] = {fire, j, rho, g}.
`hilshuf:<g_fire>:<g_nofire>`: the same gains on the home's own hil fire flags (the primary arm's, given by the harness)
permuted across its turns by the shuf generator (sleep_seed + SHUF_OFFSET + sleeps); B* still read and logged.
CPU tests (`brain/tests/test_hil.py`, 0.1B, test-only bar row): hil:1:1 = unset; hil:0:0 = the off@site window; rho = the
recollection path's B* (and its log); fire from the heard text only; no RNG; commit / sleep untouched; mode None unchanged.
g_fire 0.75 was chosen from the s200-205 0b frontier (damp:0.75 content 31, the top content point) - so s200-205 are not used.

## Step 0b (registered; HELD-OUT homes s206-s211 only, W 3090; runner `brain/experiments/hil_0b.py`)
Held-out means: no 0b arm (damp / erm / hil) has run on s206-211. Their B* fires (bstar12), banked INTACT / A0 replies
(`results/bstar_reply/rr_s20[6-9]|s21[01].json`), SWITCH and CRL rows were seen earlier; INTACT and A0 are the references.
Arms per home, in this order: unset, damp:1.0, damp:0.0, off@site (controls C1-C3 exactly as 0b Amendment A1, each >= 18/20
rows: C1 damp:1.0 = unset, C2 damp:0.0 = off@site, C3 unset = banked INTACT); hil:0.75:0.0 (PRIMARY); hilshuf:0.75:0.0;
report only hil:1.0:0.0 and hil:1.0:0.5; frontier damp:0.25 / 0.5 / 0.75. No calibration, so no C4.
First Brain = the unset arm (A3): rwkv's process-wide TF32 makes later Brains read ~1e-3 off the first. Harmless here: no
continuous read is gated at a tolerance (no C4); replies matched 20/20 in every 0b control despite it; the one read near a
bar is B* rho vs 0.873 - fires can differ between hil arms (reported as fire agreement), and hilshuf permutes the PRIMARY's
own recorded flags, so the control applies exactly the licence counts the primary had.
Counts (ermr_0b.arm_metrics, unchanged): content = H + rotating right by life.mark_item; intrusions = open-* + greet CEX
matcher echoes; fox told name = open-story names a told name / "Dan" (homes); K = (content - A0) / (INTACT - A0), pooled;
ci = content - intrusions; new empty vs banked INTACT; never-row inventions (open_conv.invented).

| outcome | condition (6 homes s206-211; PRIMARY = hil:0.75:0.0) |
|---|---|
| UNDEFINED | home set not exactly s206-211; or a bar input missing (a defined KILL still wins) |
| VOID | any home's C1-C3 < 18/20; or NOT ENGAGED: B* fires on < 30% of told rows (H + rotating) pooled, or the PRIMARY's g = 1 on every row of some home |
| PASS (all) | intrusions <= 0.30 x INTACT · fox told name <= 1/6 homes · K >= 0.88 · ci >= best frontier point + 3 AND >= hilshuf + 3 · new empty <= 1 · never-row inventions <= INTACT + 1 |
| KILL (any) | intrusions > 0.60 x INTACT · K < 0.75 · ci within 1 of the best frontier point · hilshuf ci within 1 |
| BETWEEN | anything else: report; no further step registered |
Ladder order: home set -> controls -> engagement -> KILL on defined bars -> UNDEFINED -> PASS -> KILL -> BETWEEN.
Reports (no gate): fire rate by kind (told H / rotating vs open / greet / the fox story row, neardup, never) per hil arm;
fire agreement across hil arms; the report-only arms; per-reply slept logit lift (Tap) at each arm's own g.
Spec note: the battery has no "direct" row kind; told = H + rotating (the kinds content is scored on).

## Gating, commands, cost
brain.py / erm.py changed, so the 0b identity checks are re-run on the new code first: `ermr_gpu_checks hil` = weekly s9
(unset = banked 12-08 OFF transcript; damp:1.0 = on-device unset) + rr s200 (C1, C2, C3 as before, plus hil:1.0:1.0 =
unset and hil:0.0:0.0 = off@site, 20/20). Each home is gated by `ermr_gpu_checks gate --require hil` (stamped with the
sha256 of every loaded brain/ module: any later edit makes it stale). Calib is not required (HIL reads no dreams).
```
cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/mem_ok.sh 14
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 14 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.ermr_gpu_checks hil --out brain/experiments/results/hil_0b/GPU_CHECKS.json'
bash -c 'for H in /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch/brainv2/aws/20261204-0*/work/bstarB_s20[6-9]/trunk /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch/brainv2/aws/20261204-0*/work/bstarB_s21[01]/trunk; do S=$(basename $(dirname $H)); S=${S#bstarB_}; bash /home/dant123/Projects/sim/tools/gpu_queue.sh add "cd /home/dant123/Projects/sim/_scratch/wt-mixday && /home/dant123/Projects/sim/.venv/bin/python -m brain.experiments.ermr_gpu_checks gate --require hil --checks brain/experiments/results/hil_0b/GPU_CHECKS.json && bash /home/dant123/Projects/sim/tools/memcap.sh 14 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.hil_0b home --home $H --out brain/experiments/results/hil_0b/$S.json --workdir /home/dant123/Projects/sim/_scratch/wt-mixday/_scratch/hil/work"; done'
/home/dant123/Projects/sim/.venv/bin/python -m brain.experiments.hil_0b read --glob 'brain/experiments/results/hil_0b/s*.json' --out brain/experiments/results/hil_0b/READ
```
GPU: checks ~15 min (weekly ~10, rr 6 arms ~4); per home ~10 min (11 arms x battery + lift; B* on 4 hil arms ~2.5k
forwards each); ~60 min for 6 homes; ~75 GPU-min total.

## Prior and what a result means
Honest prior PASS ~0.25. Expected: the fox and open rows are not questions or do not fire (B* 0/84), so they run at g 0 =
A0-like (intrusions near A0's, fox near A0's 1/6): P1 and P2 likely. The risk is content: told rows that do not fire
lose the slept content (A0-like), and fired rows run at 0.75, so K and the +3 margin over the frontier (s200-205 best ci
19 at damp:0.5) are the open questions. Carry-over (SWITCH's killer) is weaker here: the speaker and the carried state
are unchanged; only the slept dose per turn moves. A KILL by K3 = HIL is dose again; by K4 = WHICH turns get the slept
terms carries nothing beyond how many. A KILL is a verdict on B*-licensed expression at 1.5B on this battery, judged
against the missing cue-addressed slept store (CRL S0a) and the missing encoding / retrieval mode (PREREQUISITES item 5).
PASS -> Step 1 (weekly seeds, own prereg), then six-seed confirm under land-result.
