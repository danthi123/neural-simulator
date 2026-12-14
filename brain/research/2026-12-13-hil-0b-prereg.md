# HIL Step 0b: hippocampal-index licensing of the slept expression (prereg, 12-14, BEFORE any HIL home is scored)

Owner delegation 12-13 (verbatim, as in `2026-12-13-erm-r-plumbing-0b-prereg.md`): "any pending decisions or input that's
needed from me, follow your best judgement with the mindset of progressing towards achieving the primary project goals."
Slot ruling unchanged: a wake-side expression gate with no person / role / owner / source label takes no blurting slot.

## Why this, and what it is NOT (record)
- erm_r 0b KILL-0b (K3): the R gate is dose, not cue gating (ci 16 vs damp:0.5 19; damp:0.5 content 25 / intrusions 6,
  damp:0.75 31 / 13; INTACT 21 / 22; A0 5 / 1; partial damps name the fox 6/6 homes, INTACT 3/6, A0 1/6). CRL S0a: the
  slept on-off covert state points at the asked episode 5/96 vs frozen 57/96: the slept contribution is NOT cue-addressed.
- B* (`2026-12-04-bstar-confirm-prereg.md`): the hippocampus's recollection signal IS cue-addressed: open + greet false
  fires 0/84 (today 55/84), rotating told HIT 15 / WRONG 0, never 4/36.
- Closest priors: SWITCH (`2026-12-04-speaker-switch-prereg.md`, the OPPOSITE routing: slept OFF on fired turns, KILL by
  carry-over); recollection_boundary guard / owner / selfmon (a fire changes speaker or state; slept stays ON unfired);
  erm_r (cortical R licence, KILL dose). HIL keeps speaker and carried state; it turns the slept terms DOWN where the
  hippocampus does not recognise the heard turn. Biology: hippocampal indexing theory (Teyler & DiScenna 1986; Teyler &
  Rudy 2007) and CLS: cortical reinstatement is driven by the hippocampal index of the matching episode.

## Mechanism (switch `Brain(expression_mode="hil:<g_fire>:<g_nofire>")`, default None; brain/erm.py, Brain._hil_read)
Per heard turn, before the reply, at full gain: B* = `recollection.bstar` (the recollection path's call; size bar
`BAR_BY_SIZE["1.5b"]` = 0.873; skip = permanents under recall_skip_permanent). Only a question ("?") with a non-empty,
enabled hippocampus is read. g = g_fire on a fire, else g_nofire, on every slept low-rank term for this turn's read and
reply (the expr_gain window, as erm_r / damp). No RNG, state or episode touched; no calibration. info["erm"] = {fire, j,
rho, g}. Assumes abstain off (all banked homes): the recollection path reads B* only when known, so hil kinds raise with
abstain on (A1). `hilshuf:` = the primary's fire flags permuted across ALL turns (shuf generator). `hilfix:` (A1) = given
licence flags applied verbatim, no B* read (the licence controls below). CPU tests `brain/tests/test_hil.py` (0.1B,
test-only bar row): hil:1:1 = unset; hil:0:0 = off@site window; rho = the recollection B* and its log; fire from the heard
text only; no RNG; commit / sleep untouched; hilfix verbatim and B*-free; mode None unchanged (test_a_* now also forbids
hil_gain, shuf_order, _hil_read, _erm_read). g_fire 0.75 came from the s200-205 frontier (damp:0.75 content 31).

## Step 0b (registered; HELD-OUT homes s206-s211 only, W 3090; runner `brain/experiments/hil_0b.py`)
Held-out means: no 0b arm has run on s206-211. Their B* fires (bstar12), banked INTACT / A0 replies, SWITCH and CRL rows
were seen, so a PASS here replicates a shape partly visible already; it is never confirmation beyond 0b.
Battery (checked on s200-211): 20 rows; told = H 6 + rotating 2, all end in "?" (no "direct" kind); 19 of 20 rows are
questions (open-story is not). Arms per home, in order (19): unset, damp:1.0, damp:0.0, off@site (C1-C3 exactly as 0b A1,
each >= 18/20); hil:0.75:0.0 (PRIMARY); hilshuf:0.75:0.0 (report); licence controls run as hilfix:0.75:0.0 on flags built
from the PRIMARY's own records: qlic (every row B* was read on = every question), permq0-2 (PRIMARY's fire flags
permuted among those question rows, 3 seeded draws), report-only toldlic (every told row, host oracle) and permt0-2
(flags permuted among told rows only); report-only hil:1.0:0.0, hil:1.0:0.5; frontier damp:0.25 / 0.5 / 0.75.
First Brain = the unset arm (A3: TF32 makes later Brains read ~1e-3 off). Harmless here: no read is gated at a tolerance
(no C4); replies matched 20/20 in every 0b control; B* rho vs 0.873 may flip between hil arms (reported as agreement);
the licence controls use the PRIMARY's recorded flags, so they apply exactly its licence counts.
Counts (ermr_0b.arm_metrics): content = H + rotating right (life.mark_item); intrusions = open-* + greet CEX echoes; fox
told name; K = (content - A0) / (INTACT - A0) pooled; ci = content - intrusions; new empty; never-row inventions.

| outcome | condition (6 homes s206-211; PRIMARY = hil:0.75:0.0; pooled unless said) |
|---|---|
| UNDEFINED | home set not exactly s206-211; or a bar input missing (a defined KILL still wins) |
| VOID | any home's C1-C3 < 18/20; or NOT ENGAGED: B* fires on < 30% of told rows pooled, or on 0 told rows of some home |
| PASS (all) | guards: intrusions <= 0.30 x INTACT · fox told name <= 1/6 homes · new empty <= 1 · never inventions <= INTACT + 1; evidence: K >= 0.88 · ci >= best frontier + 3, >= qlic + 3 and >= permq mean + 3 · ci > the best frontier arm's ci on >= 4/6 homes |
| KILL (any) | intrusions > 0.60 x INTACT · K < 0.75 · ci within 1 of the best frontier point · of qlic · of the permq mean |
| BETWEEN | anything else: not a PASS; HIL is not carried forward without a new prereg on fresh seeds |
Ladder order: home set -> controls -> engagement -> KILL on defined bars -> UNDEFINED -> PASS -> KILL -> BETWEEN.
Reports (no gate): fire by kind per hil arm; fire agreement; per-home ci differences vs every reference; told-row content
split by the PRIMARY's fire (PRIMARY / damp:0.0 / damp:0.75 / unset / qlic, native recall fetch); report-only arms.

## Amendment A1 (12-14, after a fresh-context review, BEFORE any home is scored; nothing has run on the GPU)
1. hilshuf permutes flags across all turns (most land on open / greet / fox rows), so beating it shows only what B*'s
   prereg showed. It is report-only; the cue-specificity nulls are qlic (does B* beat licensing every question, i.e. the
   host "?" feature?) and the within-question permutation mean (does WHICH questions B* picks matter, same count and
   class?), 3 draws to cut single-draw variance. permt / toldlic separate item-level from told-class picking (report).
2. P1 intrusions, P2 fox, P5 empty, P6 inventions are met by construction (non-firing rows, incl. the no-"?" fox row, run
   at g 0 = A0): guards, not evidence. A PASS rests on K, the margins over frontier / qlic / permq, and the per-home sign.
3. The old engagement half "g != 1 on >= 1 row per home" was vacuous under hil:0.75:0.0; replaced by >= 1 told fire per home.
4. The pooled +3 margin can sit near noise: a per-home sign bar (>= 4/6) is added; BETWEEN is ruled "not a PASS".
5. PASS means the slept terms on B*-fired rows carry the content, not episodic recall: the fired-row split vs damp:0.0
   (same rows, no slept terms, native recall still on) is reported to show it.
6. A cheap GPU pre-read (`hil_0b engage`: B* on the six homes' battery texts, store before the battery, no replies) on the
   registered engagement bars must say ENGAGED before any home runs; the registered engagement is still the run's own.

## Gating, commands, cost
brain.py / erm.py changed, so `ermr_gpu_checks hil` re-runs first (weekly s9 + rr s200 C1-C3, hil:1.0:1.0 = unset,
hil:0.0:0.0 = off@site, 20/20); every later job is gated by `ermr_gpu_checks gate --require hil` (sha256-stamped code), and
every home also by `--require-engaged ENGAGE.json`. Commands: `brain/experiments/hil_0b.py` docstring (checks, engage,
six homes, read). GPU ~105 min: checks ~15, engage ~10, ~13 per home (19 arms; B* on 4 arms).

## Prior and what a result means
Honest prior PASS ~0.2 (A1's controls are harder). Expected: guards pass; the risk is content (unfired told rows lose the
slept content; fired rows run at 0.75) and qlic (B* may add little beyond "a question"). KILL by K3 = dose again; by K4 =
the host "?" feature does the work; by K5 = which questions get the slept terms carries nothing beyond how many. A KILL is
a verdict on B*-licensed expression at 1.5B on this battery, judged against the missing cue-addressed slept store (CRL
S0a) and the missing encoding / retrieval mode (PREREQUISITES item 5). PASS -> Step 1 (fresh weekly seeds, own prereg,
the same licence arms), then six-seed confirm under land-result.

## Result (12-14, s206-211, W 3090, `results/hil_0b/READ.txt`)
**Registered: KILL (K2, K3, K4).** Controls C1-C3 20/20 on 6/6 homes; engagement ok (B* fires on 33/48 told rows, 0/42
open + greet + fox rows). Guards hold: intrusions 1 vs INTACT 21; fox told name 1/6 homes (INTACT 5/6); no new empty
replies; never-row inventions 18 = INTACT. But K = (19-4)/(25-4) = 0.714 (< 0.75); ci 18 vs best frontier damp:0.5 24
(K3); qlic (licence every question) ci 24 (K4: "?" does the work); permq mean 9.3 (B* beats random question licences).
HIL CLOSED; blurting levers 17.
**Post-hoc (labelled):** the oracle toldlic (licence exactly the told rows, uses labels) gives ci 35, content 36,
intrusions 1: large headroom for a selector that finds told questions. On the SAME fired rows HIL answers fewer than
qlic (e.g. s208 2/6 vs 6/6): turns spoken at g = 0 change the carried state for the next turn (carry-over again, as in
SWITCH 12-04). Any per-turn licence on this substrate needs the state carried across a g = 0 turn to stay equivalent.

## Exploratory addendum (12-14, s200-205, W 3090, `results/hilw_explore/READ_turn.txt`, `READ_reply.txt`; NOT registered)
Question: does the fired-row content loss come from carry-over? `Brain(expression_window="reply")` (heard turn read at
full gain, gain only on the reply; commit 7eabc3091). Answer: no. Reply window is worse: hil ci 11 vs 16 (turn), qlic 14
vs 17. On these homes hil does NOT lose on fired told rows (17 vs qlic 15); the whole gap is the 18 told rows where B*
does not fire (hil 0 vs qlic 11, unset 10). Corrected reading of the 12-14 post-hoc: the binding limit is the hippocampal
recognition coverage of told questions (B* 30/48 here, 33/48 on s206-211), not carry-over. A licence needs a selector
that covers told questions as well as "?" does while staying off uncued turns as B* does.
