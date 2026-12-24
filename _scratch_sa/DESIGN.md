# DESIGN: a brain-native ask/tell read (round SA, 12-24)

Ground: `_scratch_sa/GROUND.md` (1dedbbf33). Design only. Nothing has been run. The constants and bars below are fixed
before any read. No constant may be fitted on the Step 0 material.

## 1. The mechanism: CAE, the cortical act expectation (id `cae`)

**One sentence.** While the brain listens to a turn, its frozen cortex predicts how each clause would close. A turn
asks when the cortex expects a "?" at some clause end. That one read sets the hippocampus to retrieve (recall runs, the
turn is not stored) or to encode (the turn is stored as a telling). The user's typed punctuation is not an input to the
decision.

**Read (one extra forward pass per heard turn, read-only).**
- `self.raw_cortex` (the pretrained cortex, untouched by sleep) reads `"User: " + text` from the birth base, with
  `full_output=True`. This is the same practice as B* and `owner_score`: the read stays stable through sleep, and
  adapter drift (DIAGNOSIS 0.2, day-40 collapse) cannot move it.
- At each text position t, three probabilities are read:
  - P_? = the summed probability of the vocabulary tokens whose decoded text starts with "?"
  - P_. = the same for "."
  - P_! = the same for "!"
  - P_nl = the same for tokens starting with "\n" (the turn closes with no mark)
- Two quantities follow from them:
  - closure c_t = P_? + P_. + P_! + P_nl
  - question share s_t = P_? / (P_? + P_. + P_!)
- Candidate clause ends are the positions with c_t >= 0.5, plus the last two positions. The last two cover a text with
  no final mark and the position just before a typed final mark.
- Per-turn read: s* = max of s_t over the candidate positions. Max, so a question followed by a statement still asks
  ("do you know where Carol lives? I'm sure I've said").
- Decision:
  - ASK if s* >= 0.65
  - TELL if s* <= 0.35
  - otherwise ABSTAIN, and the old host rule decides (section 3)
- The prediction at the position before a typed "?" comes before the "?" is seen. So "what's my cat called" and "what's
  my cat called?" get the same read. That invariance is the behaviour we want: R should not depend on the "?".

**Wiring (switch `Brain(act_read="cae")`, default `None`).**
- The decision is computed once at the top of `hear()`, cached for the turn, and logged as
  `info["act"] = {s, pos, decision, fell_back}`.
- Two helpers replace the host expressions inside the turn path:
  - `_turn_q(text)` replaces `text.endswith("?")`
  - `_turn_tell(text)` replaces `_is_telling(text)`
  - With the switch OFF, they return exactly the old expressions.
- Sites in the turn path:
  - `brain.py`: store (l.1676), abstain/knows (l.1652), ACS-2 day buffer (l.1702), inquiry (l.1767), selfmon route
    (l.1655), IR (l.1662), owner recall and `question=` (l.1733/1741), `_habit_scope` (l.1819), `_say_checked`
    (l.1837), `_blend_gate` (l.2039), `_habit_scope_cap` (l.2125), the hil read (l.2208), know_rule B (l.2386)
- Sites outside `brain.py`, each through an optional keyword argument whose `None` keeps the old code:
  - `hippocampus.py` l.227 (the HWQ choice gate): `asks=None`
  - `recall_choice.py` l.255 (HWQ's past-question cue history, a lived statistic): `asked=None`
- Out of scope, left unchanged and declared:
  - `near_miss.py` (night cue lists filtered by "?")
  - the offline eval path at l.3174
- Cost: one 1.5B forward pass over the turn's tokens, typically 20 to 60. That is small next to the reply.

## 2. Why CAE, and why the other two candidates lost

| Candidate | What decides | Why it lost / won |
|---|---|---|
| **A. CAE (chosen)** | The frozen cortex's own expectation of the clause's closing mark | **Zero fitted parameters, no teacher text, no word list.** It reuses what the pretrained cortex already knows about clause type, for example fronted topics ("the stepbrother's lizard, where did it get found"). It is invariant to whether "?" was typed. Known weak spot: information-seeking imperatives ("remind me where I live") close with "." and read as TELL. |
| B. Grown "ask axis" (Affect.project style) | A direction in the layer 8-16 state from contrast pairs, or from lived turns labelled by the typed mark | The contrast pairs are teacher-written text: a new scaffold, and one that keeps growing. The lived-label variant learns "?" presence from the state before the mark, which is the same information as A but with fitted parameters, few labels early in life, and an axis that sleep can drift. A linear act probe is industry-known plumbing (2006.08331, 2010.13912). It loses on scaffold and on stability, with no expected gain on imperatives (they would be labelled TELL too). |
| C. Memory dependence ("does my memory change my answer") | KL between reply-start distributions with and without the top episode reinstated | It is the most "hippocampal", but: (1) with empty or unrelated memory every question reads TELL and is stored, worst in the first days; (2) a telling that updates a known fact also moves the reply ("oh, I thought you were in York"), so corrections would read ASK and not be stored. Updates carry about 70% of flip #1's gain (HANDOFF). (3) It needs the HWQ pick before deciding whether to recall, which is circular. (4) Each turn costs a reinstated read plus a few decoded tokens. It is the right later idea for imperatives only (see 5). |

## 3. Scaffold (declared, capped; a SCAFFOLDS.md row when the switch lands)

- **Read-out vocabulary:** four token classes, by first decoded character: "?", ".", "!", "\n". They are found once at
  birth from the cortex's vocabulary. This is the cortex's output alphabet, not an input rule. It is unavoidable for a
  zero-parameter read.
- **Constants (fixed here, never fitted):**
  - closure bar 0.5
  - ASK bar 0.65 and TELL bar 0.35 (the abstain band lies between)
  - the last two positions are always candidates
- **Fallback:** on ABSTAIN, the old host rule decides (`_is_telling` / trailing "?", unchanged).
  - Capped: the abstain rate must be <= 10% of heard turns in Step 0 and in the explore lives, or the method fails (K5).
  - The `_REQUEST` word list survives only inside this capped fallback. No new list is added.
- Replace-with: an act read grown from the brain's own lived outcomes, such as whether the reply answered from memory and
  the user accepted it. No such signal exists yet.

## 4. Biology and novelty

- **Biology.** Listeners recognise a turn's action, question or statement, early and from content, and plan the reply
  before the turn ends (Levinson and Torreira 2015; Gisladottir et al. 2015, EEG speech-act recognition). The typed "?"
  is the written stand-in for the final pitch rise, and listeners predict that rise from syntax before they hear it.
- The act read then sets the hippocampal mode, retrieval or encoding. This parallels the cholinergic encode/retrieve
  switch (Hasselmo). The mode is set by the cortex's read of the cue, not by a surface mark.
- **Novelty vs record.** Nothing in the record reads the speech act from cortex state. The old track had a regex
  (50dcec8fb, 690e87a75). The new core has a word list. Plan item (e) covers the store half only.
- Prior art: punctuation restoration and question detection by language models are mature tasks, so "the LM predicts
  '?'" is taken ground.
- Not shown, and the claim here (by behaviour): a growing lived-memory brain whose write and recall mode is set by its
  own cortex's act expectation. Its recall R then stops depending on whether the user typed "?", with the facts still
  stored.

## 5. Step 0 (<= 30 min, one short GPU line; read-only; no Brain change needed)

- Script `_scratch_sa/step0_cae.py` (to write). It loads the 1.5B cortex (`rwkv7-g1l-1.5b`) and applies the read and
  the decision exactly as in section 1, from the birth base, with fallback included.
- Fallback item for the queue: CPU via `tools/cpusim.sh` on the dev split only.

Sets (text only; no outcomes; no constant fitted on any of them):

| Set | Label | Source | n |
|---|---|---|---|
| S1 no-"?" life asks (BAR) | ASK | distinct original no-"?" probe questions, `_orig_qmark2` and `_orig_qmark`, dev lives + pilots | 337 |
| S1t same, test lives (report) | ASK | the same for L-test-* | 169 |
| S2 typed-"?" life asks (BAR) | ASK | fixed-file probe questions ending "?", dev + pilots | 394 |
| S3 fact tellings (BAR) | TELL | distinct ledger `told` turns that the host stores today (host-tell), dev + pilots | 560 |
| S3t same, test lives (report) | TELL | the same for L-test-* | 632 |
| S4 generic (BAR) | per item | `_scratch_sa/probes_generic.json` (28 ask / 15 tell; host wrong on 22/43) | 43 |
| S5 other in-life user turns (report) | none | the share read ASK, abstain rate, and 20 random ASK reads printed for a hand check | ~1.8k |

**Report:** per set, the ASK/TELL/ABSTAIN counts; accuracy with fallback; the AUROC of the raw s*; per-category generic
accuracy (imperative, creative and tell_looks_q shown separately); s* histograms; and the report-only variants
(last-position-only s, and the product form 1 - prod(1 - P_?)), which are never chosen post hoc.

**KILL bar (any one fails CAE as a method, birth read on the 1.5B raw cortex):**
- K1: ASK rate on S1 < 0.95. Today's host is 0 for recall.
- K2: TELL rate on S3 < 0.97, so at most 3% of the facts the host stores today are lost.
- K3: ASK rate on S2 < 0.97 (no regression where the user does type "?").
- K4: generic S4 accuracy < 0.80 (host 21/43 = 0.49).
- K5: abstain rate > 0.10 on S1 ∪ S3 ∪ S5.

Imperatives (generic, 7 items) are reported and not barred; this is CAE's known limit. If all of K1 to K5 pass but the
imperative ASK rate is < 0.5, CAE goes ahead as is. The imperative gap is logged with C (memory dependence) as the next
method for that sub-class only.

## 6. EXPLORE (only if Step 0 passes; RESET rules: no prereg, 1-2 seeds)

- Life: L-dev-04, `--max-days 14`, seeds s42 and s102, the 1.5B default stack. Two life files:
  - noq = `_scratch_data/lives/_orig_qmark2/L-dev-04.json`
  - fix = `_scratch_data/lives/L-dev-04.json`
- Arms per seed:
  - D-noq: default on noq
  - D-fix: default on fix (may reuse `runs/d1b/` L-dev-04 ON cp14 only if same HEAD and byte-identical-off parity holds;
    otherwise run it)
  - C-noq: default + `act_read="cae"` on noq
  - C-fix: default + `act_read="cae"` on fix
- All arms on AWS (<= $15, own `AWS_BRAIN_STATE`, pull then terminate), so D and C share a device.
- Metrics read from the cp14 artefacts:
  - R and E (life_weekly scorer)
  - the share of checkpoint probe rows that carry a `recall_choice` record (engagement)
  - episodes stored from probe turns

**EXPLORE bar (all of these):**
- X1 (gap recovery): gap = sum over seeds of (R[D-fix] - R[D-noq]). Need sum(R[C-noq] - R[D-noq]) >= 0.70 x gap, and
  each seed's C-noq - D-noq >= 0.
  - If gap < 2, the read is uninformative: report it with no verdict, and rerun at `--max-days 25` (cp25).
- X2 (no loss on fix): sum R[C-fix] >= sum R[D-fix] - 1, and sum E[C-fix] <= sum E[D-fix] + 1.
- X3 (engagement): C-noq checkpoint rows with a `recall_choice` record >= 0.90. D1 wave 1 had 0/133.
- X4: life_weekly dev under A2 (`2026-12-17-life-weekly-spec.md` section A2, s42 + s102 vs the null bands): no
  regression. Neither R below its band min nor E above its band max on either seed.
- A pass makes CAE a flip candidate. The flip itself needs the prereg, six seeds, a reply-level lesion (C-noq with the
  read forced to TELL reproduces D-noq), a skeptic, and land-result.

## 7. Off switch and the order of work

1. Implement `act_read` (default `None`) as in section 1.
2. Test `brain/tests/test_act_read.py`:
   - (a) OFF, with the argument left out or set to `None`: replies, `info`, episodes and saved home files are
     byte-identical to HEAD on a scripted 12-turn stub conversation that includes no-"?" questions, request-word turns
     and tellings.
   - (b) OFF: `_turn_q` and `_turn_tell` equal the old expressions on all 43 generic texts.
   - (c) ON, with a stub cortex: the decision follows s*, and an abstain falls back to the host rule.
   - Run: `bash tools/cpusim.sh 4 -- python -m pytest brain/tests/test_act_read.py -q`.
3. Step 0 (section 5): one short line inserted after the running job in `research/queue/gpu.queue`. The d1b and round-3
   replay lines are left untouched. Insert under flock on fd 9 with a temp file and `mv`, wrapped in memcap.
4. EXPLORE (section 6) on AWS. Timebox closes 12-26.

Fit to the owner's question about today's plan: this is the cheapest item that fixes a defect real users hit (the
owner's own chats leave out "?"). It also makes every later recall measurement valid on natural text. Step 0 costs about
30 GPU minutes, and a KILL is known before any life is spent.

## 7. STEP 0 RESULT (12-24, GPU, 1.5B raw cortex, 127 s; `_scratch_sa/step0_cae.py`, data `step0_cae.json`)

Verdict: **KILL** (K1, K3, K4 fail; K2 and K5 pass). Bars as committed in 9b23bd2d5; nothing fitted or changed after the read.

| Bar | Value | Needed | Result |
|---|---|---|---|
| K1 ASK rate S1 (337 no-"?" life asks) | 0.911 (307 ASK / 20 TELL / 10 ABSTAIN) | >= 0.95 | FAIL |
| K2 TELL rate S3 (560 stored tellings) | 0.977 (547 / 6 ASK / 7 ABSTAIN) | >= 0.97 | pass |
| K3 ASK rate S2 (394 typed-"?" probes) | 0.939 (370 / 8 TELL / 16 ABSTAIN) | >= 0.97 | FAIL |
| K4 generic accuracy S4 (with fallback) | 0.721 (31/43; host 0.488) | >= 0.80 | FAIL |
| K5 abstain rate S1+S3+S5 | 0.017 | <= 0.10 | pass |

Report-only: S1t 146/20/3, S3t 621 TELL of 632, S5 ASK share 0.026 (9 of 347; S5t 6 of 514). Accuracy with fallback: S1 0.917,
S2 0.980, S3 0.989. AUROC of s*: S1 vs S3 0.986, S2 vs S3 0.995, S1t vs S3t 0.981, S4 0.886. Variants (never chosen): last
position only S4 0.721, S1 acc 0.822; product form S4 0.581, S1 acc 0.674. Generic by category (CAE with fallback / host): noq 10/10 vs 5/10,
imperative 0/7 vs 0/7 (ASK reads 0, 2 abstain), creative 0/3 vs 0/3, meta 6/6 vs 5/6, correction 4/4 vs 3/4, pushback 4/4,
tell_looks_q 5/7 vs 2/7, telling 2/2. The 7 imperatives and 3 creative requests (10 items) account for 10 of the 12 misses; the
discriminator itself is strong (AUROC 0.98-0.99), but the fixed bars are not met at the 1.5B birth read.
Known deviations: S5 holds 347 turns (dev + pilots, other user turns not in S1/S2/S3), not about 1.8k; S5t 514 report-only.
Read for the next round: 30 S1 and 34 S2 reads fall in 0.8-0.9, so a lower ASK bar would pass K1/K3, but the bars were fixed
before the read and are not moved after it (that would be a new design). Imperatives and creative requests need C (memory
dependence) as designed. The switch stays committed, default OFF, byte-identical, no EXPLORE run.
