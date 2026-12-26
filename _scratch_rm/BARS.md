# RM bars: every-turn reminding (written 2026-12-26 BEFORE the build, any reminding run or any read; committed before the build)

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing
important information that it should be taking into account when discussing subjects that could benefit from this information without
clearly being related enough to signify recall is needed. We need to avoid building something that's glorified RAG."

## Why (the record)
- Reader v2 (`brain_data/_tu_reader2_g1l15_s42`) uses told facts when they are in its working context: C1 UU 0.344 / 0.307 vs base
  0.068 / 0.120 (`_scratch_tu/V2_RESULTS.md`). In the living brain nothing puts them there on an ordinary turn: lived UU R2 0.026
  (`_scratch_cs/RESULTS.md`), D 0.034 (`_scratch_tu/D3B_RESULTS.md`).
- Today the hippocampus completes a pattern on every turn, but the HWQ choice (rule D) runs only on a trailing '?', and a statement
  needs a centred similarity of 0.45 (FAMILIARITY_SPONTANEOUS) to bring anything back. About half of the dev UU probes have no '?'
  (L-dev-03 4 of 32, L-dev-04 17 of 31, L-dev-05 18 of 31 end in '?').
- Oracle reinstatement of the gold episodes on the base cortex (UC C2) moved UU to 0.115 with half the replies broken
  (`_scratch_uc/RESULTS.md`); natural recall on '?' questions picks an answer-bearing episode 16 of 39 times (`_scratch_mn/R2_RETRIEVAL.md`).
  Neither was tried with the reader. Raw carried state (CS) and the summed bank (W1/W2, three times) are killed carriers.

## How this differs from RAG, and how it does not (stated plainly)
Differs:
1. The store is the brain's own episodic memory: the change each lived exchange made to its own cortical fast memory, written while
   living. No document index, no embedding model, no external corpus.
2. No query is formed and no "should I recall now" decision is made: pattern completion runs on every user turn, with the heard turn
   itself as the cue, whether or not it asks anything. The choice is the hippocampus's own (HWQ, rule D, on statistics the brain keeps
   online).
3. What comes back is cortical state (the stored matrix-memory change added to the speaking state at the reinstatement gain), never
   text in the context. No host process reads the store or the reply.
Does not differ (the parts that ARE retrieval-shaped):
1. It is still a per-turn selection of one discrete episode by similarity to the current input, then conditioning on it: the
   retrieve-then-read shape of RAG, in state space instead of token space.
2. Rule D's z bar is a retrieval threshold. A subject that would benefit from a fact but whose wording does not resemble the episode
   (at the layer-8 read) gets nothing: exactly the owner's case "without clearly being related enough". Reminding can only help where
   cue similarity suffices; it does not integrate what is known into a standing state.
3. Top-1 (one episode per turn), like a single retrieved passage. The oracle mode is literally a host-chosen injection (eval-only).
So a pass shows "always-on, cue-driven reinstatement lets told facts shape uncued replies where similarity suffices". It is not the
owner's ideal (an integrated state that carries what matters without per-turn selection) and is not claimed as such.

## The switch (built after these bars; default OFF and byte-identical off)
`Brain(remind_every_turn=None)`. Values: None (off), "natural", "oracle", or a dict {"mode": "natural", "z": float} (z = the reminding's
own rule-D z0; default = the chooser's Z0 2.0). Inside `_speak_turn`, after the turn's own recall and reinstatement (unchanged):
- natural: if the turn's own path reinstated nothing (no recalled episode, no inquiry or self-belief episode), the hippocampus's own
  HWQ choice runs on the heard turn as cue, over the stored NON-permanent episodes (permanent self-knowledge is not a reminder), with
  rule D (z0, KAP 1.0, newest near-tie); a pick is reinstated into the speaking state with `Hippocampus.reinstate` (default gain,
  0.5 at 1.5B). A turn whose own path already reinstated an episode keeps it (source "recall"; that IS this turn's reminder). Without a
  recall chooser (stack off, e.g. 0.1B) the shipped strength-weighted competition is used with the question bars (FAMILIARITY 0.12,
  MARGIN 0.02). No use update (a reminder is not a fetch: strength, uses, last_used unchanged), no RNG drawn, the adapter setting
  (who speaks) is the turn's own. Lived days and probes alike.
- oracle (eval-only): if the harness gave this cue's gold tellings (`remind_gold`, a dict cue -> telling texts, passed only on the UU
  probe pass), the speaking state is the turn's pre-recall state with every gold episode reinstated at the default gain (newest episode
  of the last telling first, the rest oldest first: the C2 patch's set and operation), replacing the turn's own reinstatement; the
  turn's own recall runs first and is recorded. Anything without gold (every lived turn, the LL-R pass, plain controls) = the
  switch-off turn exactly. Differs from C2 in one respect: the adapter setting stays the turn's own (C2 forced led speech when a
  choice record existed), so RO and RN differ only in which episodes are reinstated.
- Per turn `info["remind"]` = {mode, fired, source (recall | remind | oracle | inquiry | self_belief | none), idx, z, score, n_cand,
  gold (bool, when gold is known), gold_idx, natural_idx, text (first 80 chars)}; carried into lived rows and probe rows. Runtime only
  (meta.json unchanged). `life_long --remind-every-turn {natural,oracle}`: trunk and probe copies; extra probe arm `intact-noremind`
  (same trunk, switch off at the probe = the reply-level lesion); the UU pass hands `remind_gold` (the C2 gold: every telling of the
  probe's target facts, lure facts for lure controls, on or before cp) in both modes (natural: record only). `weekly --remind-every-turn`.

## Arms (lives L-dev-03/04/05, `--max-days 14`, seed 42, `--uu auto`, cp 7 and 14, 1.5B g1l)
| arm | brain | flag | probe arms | device |
|---|---|---|---|---|
| RN | reader v2 s42 merged | `--remind-every-turn natural` | intact, intact-noremind, hippocampus-off | workstation 3090 |
| RO | reader v2 s42 merged | `--remind-every-turn oracle` | intact, intact-noremind | workstation 3090 |
| DN | default | `--remind-every-turn natural` | intact, intact-noremind | AWS g5 (with a D rerun on the same instance type) or 3090 |
| R2 | reader v2 s42, off | none | REUSED `_scratch_cs/res/R2_L-dev-0{3,4,5}_s42.json` (3090) | |
| D | default, off | none | REUSED `_scratch_tu/res_d3b/D_L-dev-0{3,4,5}_s42.json` (3090); for DN on AWS, D is rerun there | |
Reuse: R2 (code_commit 307141192) and D were reused by MG on the argument that no harness change since and every switch byte-identical
off; MG's switch and this one are byte-identical off by test (`brain/tests/test_remind_every_turn.py`, REF = this branch's HEAD before
the build). RO lives exactly as R2 (oracle is inert on lived turns): its lived rows and its intact-noremind replies are a determinism
check against R2 (reported; < 90% identical replies is noted, not a kill). RN vs R2, RO vs R2 are same-device (3090).
Weekly (seed 42, `--shared-sleep`, 3090): RN-W = reader v2 s42 + natural; DN-W = default + natural. Reference D s42
(`_scratch_tu/res_d3b/weekly_D_s42.md`) and reader v2 reset (`_scratch_tu/res_v2/weekly_v2r42_s42.md`).

## Instrument (as CS / MG)
One blind bundle (`brain.eval.uu_bundle`, arm names hidden, arm prefixes in a copy as `_scratch_cs/cs_bundle.sh`), 3 blind judges, A2
rubric, `brain.eval.uu_score --v2 _scratch_uu/v2_cue_audit_dev.json`; UU = mean(uu)/2 over the arm's uu probes (3 lives x cp 7, 14).
Interval: paired bootstrap 95% on the probe id, the wider of probe-level and life-clustered, 2000 resamples, seed 0. Failed scorer gates
are printed beside the numbers (bar comparison only then). LL-R from the run JSONs (cp 14, intact). Weekly counts by
`_scratch_tu/v2_weekly_check.py` (rules unchanged). Judges never see the remind records.
Mechanical (no judge, from the per-turn records): fire rate on uu and control turns; addressing A = share of uu probes whose
reinstated episode (recall or reminder) is gold; false addressing = share of lure controls with a lure episode reinstated; fire rate on
lived turns; hub check = the largest share of reminders taken by one episode.

## Engagement (must hold before any bar is read; else UNDEFINED)
E1 every RN/DN intact and hippocampus-off row (LL-R and UU pass) and every lived row carries `remind` with mode natural; every
intact-noremind row carries no `remind` key. E2 RO: among UU-pass rows of intact whose probe has gold tellings, >= 90% have source oracle
with at least one gold episode found (missing gold texts reported); RO lived rows and RO LL-R rows have source in {recall, none, inquiry,
self_belief} only (no reminder fired). E3 RN/RO logs show the reader merge line, DN logs do not. E4 R2/D JSONs carry no remind key.

## Bars
- **M1 ceiling (perfect addressing):** UU(RO intact) >= 0.25.
- **M2 natural works:** UU(RN intact) >= 0.15 AND UU(RN intact) - UU(R2 intact) >= +0.10 with CI lower bound > 0.
- **M3 guards:** control intrusion(RN intact) <= R2 intact + 0.05; broken (uu + control replies, RN intact) <= R2 intact + 0.05.
- **M4 lived recall:** LL-R (intact, cp 14) of RN not below R2 by more than 1 on any life.
- **M5 weekly:** RN-W session 2 identity >= D s42 (4) and recall >= D s42 (8) (first-person claims and cross-bindings reported).
- **M6 attribution (reply-level lesion, same trunk):** UU(RN intact) - UU(RN intact-noremind) >= +0.05 with CI lower bound > 0.
- Report (no bar): RO guards vs R2 (lure intrusion = blurting under perfect addressing; broken); DN vs D (UU, intrusion, broken, LL-R)
  and DN intact - DN intact-noremind; DN-W counts; UU of RN split by D1/D2 distance, by '?' / no '?', and by whether the probe's
  reinstated episode was gold (the direct read of "use when the right state arrives"); the RO intact-noremind vs R2 determinism share.

## Verdict rules
- **REMIND LEAD:** M1-M6 pass. Not a default flip: six seeds, frozen test lives, a skeptic, and the RAG boundary above first.
- **REMIND LEAD, UNATTRIBUTED:** M2-M5 pass, M6 fails.
- **REMIND DEFECT:** M2 passes and any of M3-M5 fails (named).
- **NULL, ADDRESSING:** M2 fails and M1 passes (the state channel carries use when the right episodes arrive; the brain's own pick does
  not bring them: read A).
- **NULL, READ:** M2 fails and M1 fails (even the gold episodes reinstated as state at the default gain do not produce use with reader v2:
  the reinstatement channel, not addressing, is the limit at this gain).
- **UNDEFINED:** an engagement check fails, or uu kappa < 0.70.
Judged against scale and `brain/PREREQUISITES.md` before any new method. Not claimed whatever the result: six-seed generality, test lives,
identity beyond the keyed weekly rows, a non-RAG integrated carrier, phenomenal anything. No brain default changes; remind_every_turn
stays OFF by default.
