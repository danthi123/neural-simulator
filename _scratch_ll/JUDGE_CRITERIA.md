# Standing judge criteria (from 2026-12-23; every designer brief, judge and skeptic applies all of them)

Source: `brain/research/2026-12-23-lived-learning-plan.md` (sections 1-2). Owner 12-23 (verbatim): "I don't want to waste
time and compute basically redoing a bunch of experiments that have already been attempted in the industry exhaustively."

How to use this file:
- A judge scores every criterion J1-J10 for every candidate as PASS, FAIL or N/A, with one line of evidence (a file, a
  commit or a row).
- A missing score voids the judgement. A FAIL on J3, J4 or J6 is a reject. Any other FAIL is a downgrade, which the judge
  must justify in writing.
- Designers get this file in their brief and must answer J1-J5 and J8 in the design itself.

| # | Test | The question the judge answers | PASS needs | Typical FAIL |
|---|---|---|---|---|
| J1 | **Shared interface** | Which crossing does it act on (1 dense->sparse addressing, 2 sparse->dense read into speech, 3 consolidation)? Does it create or use a code that BOTH sides use, is stable across turns and nights, and that the cortex reads without host translation? | The crossing is named. It either builds or uses a shared code, or it is explicitly a scaffold on one side with a named replacement path. | Another gain, bar, veto or threshold on one side only (the 23-lever blurting pattern; the 6-lever cortical-write class) |
| J2 | **Simple general primitive** | Is it ONE rule that applies to every write or read (what to store, where, when to overwrite, when to forget), or a patch for one probe type? | One rule. No word lists, no host parsing of the text, at most 2 new hand-set constants, each declared in `brain/SCAFFOLDS.md`. | Per-behaviour special cases; detectors keyed on surface words ("now", "sold"); a constant fitted on the test split |
| J3 | **Not known ground** (REJECT if FAIL) | Check `_scratch_arch/prior_art_lived_learning_2026-12-23.md` s4, `prior_art_born_with_hippocampus_2026-12-23.md` s2, `prior_art_replay_2026-12-23.md`. Does the mechanism reduce to a taken item? | If the parts are taken: the claim is stated as BEHAVIOURAL (lived map U1-U10 / born map 4.1-4.9), and the design includes the faithful published comparator at equal budget (e.g. Memorizing Transformer, LoRA replay, full transcript in context, RAG upper bound). | A claim of mechanism novelty for a taken design; no comparator arm; a comparator that is a stripped version of our own design (strawman, BH SPEC R2) |
| J4 | **Redo of record** (REJECT if FAIL) | Run `bash tools/before_you_build.sh "<question>"` and read `_scratch_ll/RECORD_AUDIT.md` and `brain/research/2026-12-22-blocker-record-audit.md`. Was this lever class already stopped or killed? | Either it is new to the record, or the design names the reason the earlier kill was a method, instrument or scale limit (e.g. "rows carried no entity", "lives had 0 co-references") and shows how this design changes exactly that. | A re-run with new constants; a lever from a CLOSED class (cortical write, update detectors, supersession gain, read-side gains) with no new reason |
| J5 | **Reply-level change** | Which named probe rows should change, and to what reply? | A predicted before/after on named rows. The verdict shows the changed replies verbatim, and a lesion (flag off, or IR-NONE-style) changes the REPLY, not only a key, an AUC or an NLL. | A win only in keys, hit rates, AUROC or NLL; changed replies not shown |
| J6 | **Multi-week instrument** (REJECT if FAIL for any pass or flip) | Was it judged on lives that can show the behaviour? | EXPLORE may screen on `life_weekly` (A2 bands, `_scratch_ll/HARNESS.md`), but a PASS needs `brain/eval/life_long.py` on at least 2 dev multi-week lives (L-dev-01..05), flag-on vs flag-off at the same HEAD, on the same device, beyond the D1 noise band. CONFIRM is on the 6 test lives (L-test-01..06), six seeds, test sha256 unchanged. | A pass or "lead" from 3-day lives only; flag-off taken from another HEAD or device without the B0 parity check; test lives used during development |
| J7 | **Transcript read** (owner rule: read whole transcripts) | Did someone read the whole intact transcript (every turn, not only the scored rows) of at least one life for flag-on AND flag-off? | The top 3 conversational defects are listed for each arm, with turn numbers. The judge states whether any defect class (stale echo, user voice, stock persona, refusal, invention, intrusion) got worse. Worse in any class = no pass. | Scores only; a sampled read; reading only the rows that changed |
| J8 | **Targets the measured failure class** | Is the target row class one the decomposition (E-DEC, plan s2) shows is limiting? | The design cites the E-DEC table: the share of its target rows that are address / read / ceiling / consolidation, and the share it can reach. Rows classed "ceiling" are expected-fail for a memory-side candidate. | A design aimed at a class E-DEC shows is small; a memory fix for rows the cortex fails with the facts in context |
| J9 | **Pre-stated bar, kill and cost** | Are the bar, the kill rule and the compute estimate written before data? | Bars and kill stated before data; a compute estimate per lane (GPU / AWS $ / Claude); fits the 2-day cap; a mid-run STOP rule when a run is longer than 2 h. | Bars set after seeing data; open-ended runs |
| J10 | **Language and forgetting guard** | Does it keep language and unrelated knowledge intact, and does it allow the right forgetting? | Reports T9 (KL to the raw cortex per night, open-prompt intrusions) and, on multi-week lives, T6/T7 (use buckets, savings). No rise beyond the D1 band. | Gains bought with language drift; "never forgets" claimed as a feature |

Decision summary a judge writes (one block per candidate):
```
candidate: <name>   crossing: <1|2|3>   verdict: ACCEPT-FOR-BUILD | ACCEPT-FOR-EXPLORE | REJECT
J1 .. J10: PASS/FAIL/N/A + one-line evidence each
taken parts: <list>   comparator arm(s): <list>   behavioural claim: <U# / 4.#>
predicted reply changes: <rows>   kill rule: <...>   cost: GPU h / AWS $ / Claude h
```

Notes:
- Six seeds (42/43/44/100/101/102) before any generalization claim; EXPLORE uses 1-2 seeds with no prereg (reset rules,
  HANDOFF).
- A negative is a verdict on a METHOD. Judge it against scale and `brain/PREREQUISITES.md` before calling a wall.
- Never claim phenomenal experience; self-reports are functional read-outs.
