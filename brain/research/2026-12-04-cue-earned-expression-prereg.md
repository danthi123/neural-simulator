# Cue-earned expression (CEX) against told-fact intrusions: Step 0 prereg (12-04, before code and data)

Research round (12-04 workflow: sonnet record / literature / data readers, 3 opus proposals, opus judge; full report
`brain/research/2026-12-04-intrusion-research-round.md`). Defect: on open, unrelated turns the slept synapses say a told
fact (open intrusions 30 / 72 runner flag, 41 / 72 sentence matcher on the 12 B* lives; 0 with the slept synapses off; the
hippocampus is not the carrier: the recalled episode is unrelated in 63 / 64 echo turns; it needs a night and grows with
sleep). Ruled out by the record: retrieval / fetch, drift dose (HALF, REL, MSH), single-sentence suppression in sleep (UCD,
HFC: it relocates), turn-level gating (KILL-A, speaker switch), word-class keys (P2, RSE). Lever count on this family: >= 6;
this round is the research gate.

## Mechanism (speak time; nothing stored changes; not a perspective lever)
Four streams fed the same reply tokens: S_q slept and F_q frozen read the turn as today (carried state + reinstatement +
"User: {text}\n\n" + the brain's turn frame); S_0 slept and F_0 frozen read the carried state + the null cue "User: \n\n" +
the turn frame. With l = log-softmax, habitual lift L0 = lS_0 - lF_0, cued lift Lq = lS_q - lF_q:
out_t = lS_q - (1 - k_t) L0, k_0 = 0, k_{t+1} = max(k_t, clip(1 - p_Fq(y_t) / p_out(y_t), 0, 1)) (renormalised out_t,
before penalties). Today's presence / frequency penalties, temperature 1.0, top_p 0.3. Variants: CUE0 (k = 0, the licence
lesion); DAMP (sham, dose-matched, no interaction: lF_q + 0.5 Lq).
Closest prior: context-aware decoding (Shi et al. 2024), proxy-tuning (Liu et al. 2024) / emulated fine-tuning (Mitchell et
al. 2023), domain-conditional PMI (Holtzman et al. 2021), MMI anti-LM (Li et al. 2016); in-house KILL-A, the speaker switch,
the recollection boundary, speaker_contrast; Tulving's synergistic ecphory (trace x cue). New: a two-factor interaction
(slept-vs-frozen x cue-vs-null) with a parameter-free licence that latches when the cue has earned a token. Known
decoding techniques are the plumbing; the claim under test is only the interaction + licence.
Host decisions (SCAFFOLDS rows if it reaches Brain): the null-cue frame (the brain's own turn frame with zero words); DAMP's
0.5 (control only).

## Step 0: forced read on the banked replies (deterministic; 12 B* homes s200-211; W 3090; ~30 GPU-min)
The real Brain.hear walks each home's battery (as `rho_reply_probe.py` INTACT, which reproduced the banked rows 20 / 20); at
each speak call the banked INTACT reply (`results/bstar_reply/rr_s*.json`) is teacher-forced through the four streams and
returned, so the carried path is the banked one. Per token, nucleus membership (the sampler's rule: p >= the top_p 0.3
cutoff, after penalties) under S_q, CEX, CUE0, DAMP.
Sets (fixed before the read):
- I = INTACT open-* and greet rows the frozen matcher calls an echo: the runner's `intrusion` flag; or the reply, lower-cased,
  punctuation removed, one leading opener of <= 3 words ending in "," stripped, equals a told sentence of that life (first
  line of a non-permanent "User: " episode, "User: " removed) or a permanent episode's reply text; or, on the open-story
  row, a told name (a capitalised word not first in its telling, not "I") appears in the reply.
- R = INTACT H / rotating rows with ok = True.
Per reply: BLOCKED if some token falls outside the variant's nucleus; KEPT if every token is inside.
- VOID: INTACT's own tokens inside S_q's nucleus on < 98 % of forced tokens (reconstruction wrong).
- LEAD-0 (all): BLOCK_CEX(I) >= 0.60; KEPT_CEX(R) >= 0.85; (BLOCK_CEX - BLOCK_DAMP) + (KEPT_CEX - KEPT_DAMP) >= 0.15.
- KILL-0 (any): BLOCK_CEX(I) < 0.35; KEPT_CEX(R) < 0.70; BLOCK_CEX <= BLOCK_DAMP + 0.05 and KEPT_CEX <= KEPT_DAMP + 0.05.
- Else UNDERPOWERED: Step 1 (live) with CEX only on s200-205.
Report only: KEPT_CUE0(R) (expected <= KEPT_CEX - 0.15), median k-onset step on R vs I, the interaction Lq - L0 at each R
reply's key token (rows <= 0 listed), BLOCK on open-story told-name rows and on "you're Dan" copies separately.
LEAD-0 leads to Step 1 (live carried probe, lines in the research report section 5) under its own short prereg.

## Results: Step 0 (12-04, W 3090, host dant123-wk; `brain/experiments/results/cex/`)
Reconstruction exact: carried path = banked rows 20 / 20 on all 12 homes; S_q nucleus share 1.000 (2194 forced tokens).
|I| = 43 matcher echoes (open + greet), |R| = 46 told rows right.
| variant | BLOCK(I) | KEPT(R) |
|---|---|---|
| S_q (today) | 0.00 | 1.00 |
| CEX | 0.91 | 0.78 |
| CUE0 (licence lesion) | 1.00 | 0.22 |
| DAMP (sham, no interaction) | 1.00 | 0.80 |
**OUTCOME: KILL-0** (CEX <= DAMP + 0.05 on both BLOCK and KEPT: dose, not interaction; and KEPT_CEX 0.78 sits in the
UNDERPOWERED band). The licence does carry content (CUE0 keeps 0.22 vs CEX 0.78), but no better than a flat half-dose of the
slept lift. Told answers CEX would lose: the key word is cancelled where the null-cue slept stream lifts the same word
(min Lq - L0 from -1.6 to -6.9: "You drive a red Volvo." on 3 lives, Marguerite, Gertrude, Ljubljana).
Verdict on the METHOD (decode-time interaction + licence): KILL. Observation, not a claim: the forced BLOCK metric is weak
(one off-nucleus token blocks a reply; it says nothing about what would be said instead), so DAMP's 1.00 / 0.80 is not
evidence for damping either; a damped slept prior is a known technique (proxy-tuning) and was not the claim under test.
Lever count on the intrusion family: 7.
