# Silent engram slots, Step 0: key check (EXPLORE prereg, 12-03, written before any data)

Design: `_scratch/drift_design_wf.md` P2 (the 12-03 design workflow's fallback after MSH). MSH stopped
(`2026-12-03-min-snapshot-hold.md` Result), which closes the "dose or schedule of learned episodes" line.

## Record brief
- Wall: multi-night language drift and wrong-cue leakage from always-on cortex adapters (HANDOFF; UCD and MSH stopped).
- P2 idea: store each told fact in a slot that adds to the residual only when the current token's hidden state is near
  one of the episode's keys; otherwise the cortex IS the frozen cortex (no drift by construction off-key).
- Its biggest risk is key mismatch: the hidden state at a told token in the telling context may not resemble any token
  of the question context. The record warns: told-vs-untold separation of S_all keys AUROC ~0.63 (11-03); the S_all bar
  cannot both pick and decide to recall (11-03 real path); routing arc: rank is not the limit, the gate is (11-26); the
  J-space key lost to the plain hidden state (11-26); kv_write closed on the form limit (questions are never stored).
- New here: a per-token radius gate on layer-l residual cosine at the episode's own most surprising heard tokens,
  judged by its held-out (generic text) fire rate. No training. This only asks whether such a gate can exist.
- Closest prior: GRACE (Hartvigsen et al. 2023, codebook keys with a deferral radius), sparse memory finetuning
  (Lin et al. 2025). Prerequisites missing (PREREQUISITES.md): a paraphrase-robust semantic cue (episodic recall),
  near-duplicate separation (memory selection). Expected: likely KILL at 0.1B by key mismatch; a pass is only a lead.
- Host decision: none in the brain (a measurement). The fire threshold is set from the held-out distribution.

## Measurement (`brain/experiments/engram_key_check.py`, frozen pretrained cortex, zero state, no RNG)
- Episodes: the 12 `facts.FACTS` tellings in the sleep format `User: <s>\n\nAssistant: Okay, I'll remember that.\n\n`.
  Surprise s_t = -log p(token t | tokens < t) under the frozen cortex. Keys = the residual after block l at the q most
  surprising tokens of the user sentence (not the frame, not the reply); all of them if the sentence is shorter.
- A slot fires on a token if the cosine between that token's residual and any of its keys exceeds radius r.
- Held-out: the 24 `life_heldout.HELDOUT` texts, every token. r(l, q) = the 95th percentile, over held-out tokens, of
  the max cosine to ANY of the 12 slots' keys, so that the union of slots fires on 5% of held-out tokens.
- Told question hit: `User: <question>\n\nAssistant:` (FACTS questions); a hit = its own slot fires on any token of it.
- Reported beside it (no bar): own-slot hits on the PARA paraphrases; wrong-slot fires on each told question (another
  fact's slot fires); fires on the 12 `DEV_NEVER_TOLD` questions; the own slot's firing token on each told question.
- Two cosine forms, both stated now: RAW (the residual as is) and CENTRED (the held-out mean residual of layer l
  subtracted from every vector first: removes the shared direction that makes any two residuals similar).

## Pre-stated rule (kill line from the design, made exact)
- KILL now if, for both cosine forms, at layers 6 and 9 and q in {2, 4, 8}, no cell reaches >= 8/12 told-question
  hits at its 5%-held-out radius. A KILL closes P2 at this key form; next is recorded in HANDOFF.
- PASS (a lead only) if some cell reaches >= 8/12. Then Step 1 is only run if that cell's DEV_NEVER fire is <= 6/12
  and its wrong-slot fire is <= 6/12 told questions (a gate that fires on every "my X" question cannot select).
- Other layers (0-11) are printed as a map and not used for the rule.
- 1.5B (layers 12 and 18, same rule) is printed as a scale map if it runs in minutes; the 0.1B rule decides.

## Result (12-03, W: 0.1B CPU, 1.5B 3090; `brain/experiments/results/engram_step0/`): by the rule PASS on hits, Step-1 ineligible -> no Step 1; P2 stopped at this key form
- 0.1B, rule cells (layers 6, 9 x raw/centred x q 2/4/8): told hits 9-12/12 in all 12 cells, but wrong-slot fire 8-12/12
  and never-told fire 12/12 in every cell. No cell is Step-1 eligible (both <= 6/12 needed).
- 1.5B (scale map, layers 12, 18): the same: told hits 8-12/12, wrong-slot 9-12/12, never-told 12/12, eligible none.
- Why (partly; from key_tokens / own_best_token in the JSON): the surprise-ranked keys hold " My" (the first word after
  "User:" is surprising), and the own slot's best match on a question is " my" on 5-7/12 questions at layer 9 and q 2
  at layer 6 (0.1B), 4-6/12 at layer 18 (1.5B). The design assumed surprise gating keeps the "my X" frame out of the
  keys; it does not. But at layer 6 q 4/8 and layer 12 the best match is never " my" and wrong-slot fire is still
  9-12/12, so the frame token is not the whole cause: at these layers a question's residuals sit near many facts' keys.
- Map only (not the rule): layer 0-1 with q 8 matches the cue word (cat, colour, born, dog, ...; wrong-slot 1-4/12),
  i.e. word overlap; paraphrase hits fall to 4-6/12 and never-told fire stays 7-9/12, because the never-told questions
  fire on kin and pet nouns that no told fact uses (cousin, niece, aunt, husband, lizard, ferret; skeptic diagnostic):
  the keys generalize to a word class, not one fact. Near-duplicate separation is a MISSING prerequisite.
- Verdict on the method: a radius gate on residual cosine at surprising heard tokens does not select a fact at 0.1B or
  1.5B. Not a verdict on sparse slot memory; a slot memory needs a key that separates near-duplicates first.
- Skeptic (sonnet, fresh context, reproduced every rule cell, lens block): SURVIVES; PARTLY on the mechanism wording
  (fixed above: class generalization, not shared cue words). Caveats: held-out is a generic chat null, not a question
  null (a 5% per-token fire is ~30-40% per question by chance, so the <= 6/12 bars are strict, but every cell misses
  them by far); firing tokens of wrong-slot/never-told fires are not logged by the script (skeptic diagnostic
  `_scratch/diag_skeptic.py`: " my" fires on 12/12 never-told at L6 raw q4); host and commit not in the JSON (W).
