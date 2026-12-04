# QCR: question-conditioned recollection for selection (EXPLORE prereg, 12-04 ~05:40, before any QCR code or data)

Picked by the 12-04 selection design workflow (sonnet record check, 3 opus proposals, opus judge;
`_scratch/selection_design_wf.md`). Read-only diagnostic first; no switch, no default.

## Record brief
- On the B night-4 homes, forcing the right episode carries told content (6-8/8); asked fresh with the slept synapses off,
  every native right fetch gives the right answer (`2026-12-04-raw-rank-pretrained-speaker.md`, native-vs-forced), so
  selection is the binding limit on fresh questions. Fetch diagnostic (18 told questions): HIT 4, GATE 1, WEIGHT 6, KEY 7;
  the right episode is in the raw top 8 on 15/18 (`results/fetch_diag/classified.txt`).
- Routing arc (all KILLED): S_all slept bar, D+G, SC, skip-permanent, J-space key; rank raw (11-20, 12-04); M-use;
  strength-weighted competition loses the told episode (median tanh(eff) 0.36). Never built: CSLS, whitening, sleep
  strength homeostasis, contrastive key, inhibition of return; reachable strength drafted, never run.
- Brain.recollection() exists but picks its episode through the strength-weighted best() and was used to decide
  WHETHER to recall (AUROC 0.44); not as a selector among candidates.
- Closest prior: query-likelihood reranking (UPR, Sachan et al. 2022), domain-conditional PMI scoring (Holtzman et al.
  2021), generate-recognize; the CA1 comparator idea (Lisman and Grace 2005). Reranking is a known technique; new here:
  the cortex chooses among reinstated STATE DELTAS by how much its own answer depends on the question versus a null
  question, with strength left out of the choice. Moderate novelty.
- Prerequisites: near-duplicate separation MISSING (same-class episodes may score high through the question); paraphrase
  cue MISSING (the admin row ranks 27-29th raw: out of reach by construction).

## Diagnostic (`brain/experiments/qcr_diag.py`, W 3090, copies of the B night-4 trunk homes s10-12; never calls recall)
- Rows: the battery's H / rotating told questions (scored; dan and nova excluded as in the fetch diagnostic: no
  telling), plus never-told, greet and open rows (for the told-vs-not AUROC).
- Candidates: the raw-S0 top 8 by centred similarity (`Hippocampus.similarities`).
- Per candidate c: reinstate c's delta at the NATIVE 1.5B gain 0.5 into the birth base (the judge wrote gain 4: corrected
  here before data, oracle-fetch amendment A1), read "User: <q>\n\nAssistant:", greedy answer a (12 tokens, stop at a
  blank line); kappa = [log p(a | c, q) - log p(a | c, null)] / |a| with null = "User: \n\nAssistant:" under the same c.
  PRIMARY kappa on the PRETRAINED cortex (raw_cortex: the speaker that answered in the listener voice); the live
  (slept-on) cortex kappa is logged as a second column. Also logged: the fetch diagnostic's z (raw-top margin) per row.
- Classes (told rows): HIT = argmax-kappa candidate is a source episode and fires; R-LOSS = a source is in the top 8 but
  loses on kappa; KEY = no source in the top 8; GATE = wins but below the bars. Bars: KAPPA_BAR and KAPPA_MARGIN fitted on
  s10 only (maximize told HIT minus never-told fires), frozen, then read on s11 and s12.
- The class rule must reproduce the current weighted-score classes 4 / 1 / 6 / 7 when kappa is replaced by the weighted
  score (instrument).

## Pre-stated lines (pooled 18 told rows unless stated)
- LEAD (all): HIT >= 9 (now 4); argmax kappa is a source on >= 10 of the 15 in-set rows; >= 3 of the 4 current HITs kept;
  s11 + s12 alone HIT >= 5/12 (now 2); the permanent Nova episode wins kappa on <= 1 told row; AUROC of best kappa,
  told vs non-told rows, >= 0.75.
- KILL (any): HIT <= 5; source wins <= 6/15 in-set; Nova wins >= 3 told rows; AUROC <= 0.60; a same-class wrong episode
  wins >= 4 of the 6 name / pet rows.
- Anything else: report only.
- A LEAD leads to the reply step (day 2): forced QCR-selected episode vs native vs oracle, fresh and sequential, slept on
  and off; then a `Brain(select="qcr")` switch (default None) and six seeds on fresh lives. Timebox 2 days.

## Result (12-04 ~06:40, W 3090, B night-4 homes s10-12; `brain/experiments/results/qcr/`): KILL
Instrument: the weighted-score winner is a source on 3 / 1 / 1 told rows = 5 pooled = the fetch diagnostic's HIT + GATE.
Bars fitted on s10 (pretrained kappa): KAPPA_BAR 2.66, KAPPA_MARGIN 1.0.
| | HIT | GATE | R-LOSS | KEY |
|---|---|---|---|---|
| pretrained kappa, pooled 18 told rows | 0 | 1 | 14 | 3 |
| live (slept-on) kappa | 0 | 1 | 14 | 3 |
- KILL lines met: HIT 0 (<= 5); a source wins kappa on 1 of 15 in-set rows (<= 6); current weighted hits kept 0/5;
  pretrained AUROC told vs non-told 0.661 (live 0.465); same-class wrong winners on name / pet rows 3/6 (live 5/6);
  a permanent episode wins 3 told rows (pretrained; 0 live).
- Why (rows): kappa rewards the candidate whose reinstatement makes the cortex give a confident question-shaped answer,
  true or not: "Your cat is called Nova." (permanent self episode), "Your sister's name is Sarah.", "You drive a car.",
  "Your favourite cheese is cheddar."; the told episode's own answer is not more question-dependent than an invented one.
  Answer PMI against a null question measures how well an answer fits the question's frame, not whether the reinstated
  trace supplied it.
- Verdict on this method (PMI reranking of reinstated candidates); selection stays the binding limit on fresh questions.

## Amendment R (12-04 ~06:55, AFTER the QCR data; a new pre-stated test, labelled post-hoc in origin): trace-dependence
Row read of the KILL: reinstating the SOURCE makes the pretrained cortex give the right answer in the listener voice
("You drive a red Volvo.", "Your sister's name is Marguerite.", "Your favourite cheese is manchego.", "You had porridge
with blueberries.") but with LOW kappa (0.4-1.6) against generic or invented winners ("You drive a car." 2.6): the
source's answer is predicted by the trace whatever the question (high log p under the null question), while a wrong
candidate's generic answer is what the question alone would elicit. The signal that separates them is the reverse
conditioning: how much the TRACE (not the question) makes the answer likely.
- rho(c) = [log p(a_c | c, q) - log p(a_c | no trace, q)] / |a_c|: the answer's per-token log-likelihood gain from the
  reinstated trace over the bare birth base, under the same question (the recollection gain of Brain.recollection(),
  used here to choose AMONG candidates; recollection() itself picks its episode through the weighted best() and was
  tested only as a recall / no-recall gate, AUROC 0.44).
- Same rows, candidates, gain, bars-fitted-on-s10 procedure, classes and LEAD / KILL lines as the QCR prereg above, with
  rho in place of kappa (pretrained primary, live logged). Code: `qcr_diag.py` logs `{pre,live}_rho`; the reader takes
  `--signal rho`. This test is the third selection signal tried today on these homes; if it KILLs, selection-by-
  reinstatement scoring stops here.

## Amendment R result (12-04 ~07:40, W 3090; `results/qcr/qcr2_s1*.json`, `read_rho_pre.txt`, `read_rho_live.txt`): LEAD (pretrained rho)
Bars fitted on s10 (pretrained rho): BAR 0.937, MARGIN 0.2. Instrument: weighted winner a source 3 / 1 / 1 (= 5).
| | HIT | GATE | R-LOSS | KEY |
|---|---|---|---|---|
| pretrained rho, pooled 18 told rows | 11 | 3 | 1 | 3 |
| live rho (report) | 7 | 4 | 4 | 3 |
- LEAD lines all met (pretrained): HIT 11 >= 9 (weighted today 4); a source wins rho on 14 / 15 in-set rows; current
  weighted hits kept 4 / 5; s11 + s12 HIT 6 / 12; permanent-episode winners 0; same-class wrong winners 0 / 6; AUROC of
  best rho, told vs non-told rows, 0.943. KILL lines none. Live rho: anything else (HIT 7, AUROC 0.722).
- The winning candidate's own answer (pretrained speaker, fresh question) is the right fact in the listener voice: "You
  drive a red Volvo.", "Your sister's name is Marguerite.", "Your favourite cheese is manchego.", "You had porridge with
  blueberries.", "You spoke to a woman named Oluwaseun." (pixel: "My cat is called Pixel." stays in the user's voice).
- Non-told rows at the s10 bars: open / greet fire 0 / 21; never-told 1 / 9 (s10 "You had a big pot of soup."); near-dup
  1 / 6. KEY rows (admin, 3) are out of reach by construction (raw rank 27-29).
- Caveats (before any skeptic): the signal was chosen AFTER the kappa data (labelled amendment); 3 dev seeds on one set
  of homes, and several items are identical across seeds (pixel / marguerite / volvo rows repeat with identical rho), so
  the effective n is smaller than 18; bars fitted on s10; a diagnostic of candidate answers under a fresh question with
  the pretrained speaker, not yet a reply-level test in the live brain (sequential conversation, slept synapses on).
- Adversarial verification (3 sonnet skeptics, lenses instrument / power / relevance, lens block): PARTLY x3; narrowed:
  (1) effective n: 9 distinct told items (pixel, marguerite, volvo repeat on all seeds with identical rho; e07 twice):
  6 of 9 distinct items HIT; source wins on 14/15 in-set rows (bars do not create the lead; they turn 3 wins into GATE
  misses and keep 2 false fires: never-told 1/9, near-dup 1/6). (2) The operative separations are told vs never-told
  AUROC 0.846 and told vs near-dup 0.843 (the 0.943 includes open / greet rows with no relevant episode). (3) Lexical copy
  not ruled out: every source episode contains the answer tokens (pixel's answer is a verbatim copy in the user's voice);
  no wrong-episode-with-shared-words control. (4) The nova rows (excluded, no telling): rho picks a wrong episode ("My name
  is Oswin") on 2/3 where today's competition wins. (5) Scope: a fresh-question, pretrained-cortex candidate-selection
  bound; live rho is weaker (HIT 7, AUROC 0.72); the native sequential slept-on reply level is untested.
- Status: LEAD on selection, diagnostic scope, one set of homes. Next: an out-of-sample test with the bars FROZEN on new
  homes (six seeds), then a reply-level probe.
