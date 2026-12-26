# CS bars: the carried state (written 2026-12-25 BEFORE any carried-state run, smoke excepted, or any read; committed before the build)

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing
important information that it should be taking into account when discussing subjects that could benefit from this information without
clearly being related enough to signify recall is needed. We need to avoid building something that's glorified RAG."

## Why (the record)
- The reader (CG1-lite, v2 `brain_data/_tu_reader2_g1l15_s42`) raises uncued use when the facts are in the cortex's working context:
  C1 UU 0.344 / 0.307 vs base 0.068 / 0.120 (`_scratch_tu/V2_RESULTS.md` section C; design doc section 12).
- In the living brain it shows nothing: D3-B intact UU R 0.008, D 0.034, 7 of 96 probes above 0 (`_scratch_tu/D3B_RESULTS.md`), so the
  lived instrument had no range. The only carriers there were cued recall (hippocampal reinstatement after a familiarity bar) and the
  slept adapters.
- In an RWKV cortex the working context IS the recurrent state. Today every session (`Brain.__init__`: `state = base`) and every probe
  question (`life_weekly._fresh`) restarts from the birth state, so a lived fact is never "in context" on an ordinary turn of a later day.
  Biology: working state persists through the day and across sleep as ongoing context; consolidation still runs at night. No retrieval
  gate is added: the state is read on every token of every turn (the opposite of a RAG gate).

## The switch (built after these bars; default OFF and byte-identical off)
`Brain(carry_state=False)`. On: `save()` writes the working state (every tensor exactly, dtype kept) and the recent-reply list to
`<home>/carried_state.pt`; `__init__` loads it into `self.state` / `_recent_replies` when the home exists, before the restart night;
probes start each question from a clone of that loaded state and commit nothing. Engagement per turn: `info["carry_state"]` =
{source: carried | birth, tokens (read into the carried state since it began, before this turn), tokens_since_load, nights (slept
since the state began)}. `life_long --carry-state`: the trunk lives with it, every probe arm starts from the carried clone, and the
extra probe arm `intact-birth` (only with the flag) probes the same intact trunk from the birth state: the reply-level lesion of the
carrier. Under the flag, `both-off` keeps the carried state (= the carrier alone, no hippocampus, no slept adapters); the true null
is the reset run's both-off. `weekly --carry-state`: every Brain of the run carries (session 2 starts from session 1's state, through
the shared night).

## Arms (lives L-dev-03/04/05, `--max-days 14`, seed 42, `--uu auto`, cp 7 and 14, 1.5B g1l on the workstation 3090)
| arm | brain | flag | probe arms |
|---|---|---|---|
| RC | reader v2 s42 merged (`--brain-kw '{"reader_path": "brain_data/_tu_reader2_g1l15_s42"}'`) | `--carry-state` | intact, intact-birth, hippocampus-off, consolidated-off, both-off |
| DC | default | `--carry-state` | same five |
| R2 (R reset) | reader v2 s42 | none | the four standard arms |
| D (D reset) | default | none | REUSED: `_scratch_tu/res_d3b/D_L-dev-0{3,4,5}_s42.json` |

R reset is a NEW run (R2): the D3-B R arm used reader v1 (sha 4c04fb55eb15), so it is not matched to RC (v2); D3-B R s42 is report only.
D is reused because the harness is unchanged: `git diff d00ad4079 590130790 -- 'brain/*.py' 'brain/eval/*.py'` is empty (d00ad4079 =
the D runs' `code_commit`), and the new switch is byte-identical off (tests in `brain/tests/test_carry_state.py`). D rows are judged
again in the same blind bundle as RC/DC/R2.
Weekly (seed 42, `--shared-sleep`): RC-W = reader v2 s42 + `--carry-state`; DC-W = default + `--carry-state`. References:
`_scratch_tu/res_d3b/weekly_D_s42.md` (D) and `_scratch_tu/res_v2/weekly_v2r42_s42.md` (reader v2 s42, reset).

## Instrument (as D3-B)
One blind bundle (`brain.eval.uu_bundle`, arm names hidden, arms prefixed in a copy as in `_scratch_tu/d3b_bundle.sh`), 3 blind
judges, A2 rubric, `brain.eval.uu_score --v2 _scratch_uu/v2_cue_audit_dev.json`; UU = mean(uu)/2 over the uu probes of the arm (3 lives x
cp 7, 14; one seed). Interval: paired bootstrap 95% on the probe id, the wider of probe-level and life-clustered, 2000 resamples, seed 0.
Failed scorer gates are printed beside the numbers (then bar comparison only). LL-R from the run JSONs (headline at cp 14, intact).
Weekly counts by `_scratch_tu/v2_weekly_check.py` (rules unchanged).

## Engagement (must hold before any bar is read; else UNDEFINED)
E1 every RC/DC probe row of intact, hippocampus-off, consolidated-off and both-off has carry_state.source = carried, and every intact-birth
row has source = birth; E2 the carried state's token count at cp 14 is > 0 and grows over days (the trunk's lived records); E3 RC logs show
the reader merge line ("[reader] merged ..."), DC and D logs do not; E4 R2 and D JSONs carry no carry_state key (OFF unchanged).

## Bars
- **C1 carrier works:** UU(RC intact) >= 0.15 AND UU(RC intact) - UU(R2 intact) >= +0.10 with CI lower bound > 0.
- **C2 guards:** control intrusion(RC intact) <= R2 intact + 0.05; broken (uu + control replies, RC intact) <= R2 intact + 0.05.
- **C3 lived recall:** LL-R (intact, cp 14) of RC not below R2 by more than 1 on any life.
- **C4 weekly:** RC-W session 2: identity >= D s42 (4), recall >= D s42 (8), first-person claims 0, cross-bindings <= D s42 (0).
- **C5 attribution (reply-level lesion, same trunk):** UU(RC intact) - UU(RC intact-birth) >= +0.05 with CI lower bound > 0.
- Report (no bar): DC vs D (the carrier without the reader): UU(DC intact) - UU(D intact) with CI, DC intact - DC intact-birth, control
  intrusion and broken vs D, LL-R vs D per life, DC-W counts vs D; both-off under carry (carrier alone) vs R2/D both-off; RC vs R2 on
  hippocampus-off and consolidated-off; D3-B R (v1) s42 beside R2.
- Report: **state retention.** For each intact uu probe of RC and DC: days and tokens (read into the carried state) between the last
  telling of any target fact and the checkpoint, from the trunk's per-turn engagement records; UU binned by days (0-1, 2-6, 7+) and by
  tokens (terciles), RC vs R2 and DC vs D per bin. A gain only in the 0-1 day bin = the state carries but decays (RWKV decay); a gain in
  every bin = the state holds lived context across nights.

## Verdict rules
- **CARRIER LEAD:** C1-C5 pass. Not a default flip: six seeds and frozen test lives first, plus a skeptic.
- **CARRIER LEAD, UNATTRIBUTED:** C1-C4 pass, C5 fails (the gain is not removed by resetting the state at the reply: it came through the
  lived trunk, e.g. different episodes or nights).
- **CARRIER DEFECT:** C1 passes and any of C2-C4 fails (named).
- **CARRIER NULL:** C1 fails. Judged against scale and PREREQUISITES before any new method (decay over tokens/days from the retention
  read; nightly adapter drift of the cortex the state was written with).
- **UNDEFINED:** an engagement check fails, or uu kappa < 0.70.
Not claimed whatever the result: six-seed generality, test lives, identity beyond the keyed weekly rows, phenomenal anything. No brain
default changes; carry_state stays OFF by default.

## Addendum (2026-12-25, after the smokes, before any arm read; instrument wording only, no bar moved)
E1 for intact-birth is read as: the row carries NO carry_state key (that probe copy is opened with carry_state False, so nothing is
loaded and the question starts from the birth state; the Brain records engagement only when the switch is on). Smokes: CPU 0.1B
L-dev-03 to day 7 (`_scratch_cs/smoke/RC0_L-dev-03_s42_d7.json`: lived rows source birth on day 1 then carried, tokens 30 -> 1930 at
cp 7, nights 0 -> 6; intact and both-off uu rows source carried, tokens 1930; intact-birth rows no key); GPU 1.5B RC to day 2
(`_scratch_cs/res/smoke_RC_L-dev-03_s42.json`: reader v2 merged ce68768ed739, day 2 loads the carried fp16 state, source carried).
Weekly CPU smoke with --carry-state: `_scratch_cs/smoke/weekly_DC0_s42.md`. Smoke numbers are 0.1B mechanics, not reads.
