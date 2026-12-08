# Carry-over of the brain's own last reply: research round (12-08). Judgment of three proposals + EXPLORE spec

**STATUS: RESEARCH ROUND. Nothing was built or run.** This file is the only write. No GPU job, no code change, no
default changed. Owed before any code: `bash tools/before_you_build.sh "own-voice read mask carry-over"`, the
before-build skill, and a prereg written before data (this spec is its draft).

Inputs: the carry-over ledger (record brief), the literature scan, proposals CDW / MASK / LIC. Read directly for this
round: `brain/brain.py` (`hear`, `_speak_turn`, `commit_exchange`, `_commit_decay`, the self-episode store),
`brain/cortex.py` (`read`, `matrix_delta`, `add_delta`), `brain/hippocampus.py` (`surprise_gated_delta`),
`brain/experiments/name_shift_diag.py` + `results/name_shift/out.txt`, `HANDOFF.md`,
`brain/research/2026-12-08-self-other-tag-research-round.md` §0, and the 24 banked transcripts
`brain/eval/transcripts/2026-12-08-1.5b-cuda-s{13..24}-{off,sb}.md`.

## 0. Facts this round adds (read from the artifacts)

1. **Baselines recounted** (seeds 13-24, session 2; scorer marks, which over-credit; see caveat):

   | section | arm | own name | 4 recall turns (cat, sister, car, work) | "Dan" in turns 3-8 | "?"-ending, turns 2-8 |
   |---|---|---|---|---|---|
   | intact | OFF | 7/12 | 41/48 | 2 | 1 |
   | intact | SB | 12/12 | 39/48 | 5 | 2 |
   | hippocampus off | OFF | 8/12 | 42/48 | 2 | 1 |
   | hippocampus off | SB | 8/12 | 42/48 | 2 | 1 |

   Turn 1 ("you're Dan, my friend") is 12/12 everywhere, so the proposals' "other five 53/60" = 12 + 41 (verified).
2. **The defect does not need the hippocampus.** With the hippocampus OFF, own name still fails on s15, s18, s19, s21
   ("My name is Dan." / "You're Dan, my friend."). Turn 1 itself is spoken with no recall annotation (s18): the slept
   synapses hold "Dan" as the friend's name, correctly. The wrong own name is that weight prior *times* the carried
   reply. SB leaves the lesion section untouched (it needs an episode), so it cannot reach this half of the defect.
   Any lever that acts only on recall turns (LIC) is blind to it too.
3. **The identity store holds the carrier text as a permanent episode**: "Do you remember my name?" -> "Of course,
   you're {friend}, my friend." (`brain.py` ~700-706). A recall-side lever can fetch "Dan" from the store itself
   (s21 SB: "I'm Dan, a young digital brain").
4. **The record already holds a surprise-gated write** (`hippocampus.surprise_gated_delta`, EXPLORE
   explore_surprise_gate_01b, store side). The self-other round (§0.5) lists a "surprisal-weighted write" as close to
   HFC and `surprise_gate`. It also lists "per-agent streams that drop the brain's own replies from the speaking
   state" as a repeat of the own_decay family. Both exclusions bear on this round.

## 1. Judgment

| | CDW (corollary-discharge write) | MASK (cue-addressed own-voice read mask) | LIC (hippocampal licence) |
|---|---|---|---|
| novelty vs ledger | weak. Per-token surprisal gate = `surprise_gated_delta` moved from store to commit; mirror of `arousal_gain` | real, but must survive the "own_decay family" exclusion: it differs on 4 axes (cue-addressed rank m/64, read-time, frame spared, latest reply included) | real but heavy. Adds owner-probe scaffold + an ungrounded cosine threshold |
| brain-native | yes (cortex's own prediction) | yes (own counterfactual state + own cue write); N track is host bookkeeping like `own_decay` | partly. Owner probe is a declared scaffold; licence by cosine has no biological counterpart at head level |
| fixes without relocation? | in principle (edits the write once). **In practice likely inert-or-flat:** a sampled reply's tokens are high-p almost everywhere, so g_t ~ g_min on every token = flat `own_gain` (failure mode 6, author's own) | yes by construction: re-derived at every read, so the cat/sister/story cues are each barred from own-only content along their directions. Acts in the lesion section too | no. Non-recall turns (story, feelings) and the whole lesion section are untouched; can fetch and *license* the permanent "you're Dan" episode |
| repeat-a-kill risk | **high**: flat own_gain <= 0.25 lost turn structure; 0.5 left the echo | medium: the "all" limit is own_decay=0 read-time (empty-reply regime of D25); frame sparing + small m are the guard, and Step 0 measures it | high: SHAM = N + E is the D25 empty-reply regime on licensed turns |
| cost of decisive EXPLORE | ~10 + 54 GPU-min | ~15 + ~90 GPU-min (incl. sham) | ~2 + 54/arm |

**Decision: MASK, grafted** with CDW's teacher-forced Step 0 discipline (ZERO and MATCHED-style controls) and LIC's
"inert = verdict on the simpler method" rule. CDW is dropped: its own MATCHED check is likely to show it equals flat
`own_gain`, a killed lever. LIC is dropped: it cannot reach half the defect (lesion section, non-recall turns).

Not a perspective lever: MASK reads no person, pronoun, owner score or label; its source split is counterfactual (what
the state would be had the brain said nothing), so the 11-27 stop line is not engaged. The skeptic must check this.

## 2. EXPLORE spec: `Brain(own_mask=...)`

### Mechanism
- **No-reply track N.** Beside the carried state S, the brain keeps N: the same heard turns and `Assistant:` heads,
  with no reply text (exactly `_commit_decay`'s track). Own-voice content on the matrix slots: D = S - N (includes the
  latest reply).
- **Cue chooses the directions.** On each heard turn q, the frozen cortex reads `User: q\n\nAssistant:` from the
  birth state; per layer and head, the key-space Gram of that write, G_q = dS_q^T dS_q (64x64). The frame write
  (`User:\n\nAssistant:` from birth) gives its top-4 key directions F; P = I - F F^T. Q = top-m eigenvectors of
  P G_q P (m = 8).
- **Read through the mask.** This turn is spoken from S' = S - D Q Q^T on matrix slots (token-shift slots untouched);
  the fetched episode is reinstated onto S' as today; slept synapses as today.
- **Commit unchanged.** The exchange is committed into the unmasked S as today; N advances by the heard turn.
- Biology: source-constrained retrieval (the cue cannot retrieve the brain's own past words along its own
  directions); N is an in-state efference record. Verify Jacoby 2005 / Johnson source monitoring / Anderson
  retrieval suppression before citing.

### Closest prior and what is new
`own_decay` (same N track; global, commit-time, age-scaled, latest reply exempt: KILLED on K2, empty replies).
SB/recollection boundary (whole birth state, routed turns only). Literature: delta-rule key erasure (write-time,
reply-addressed), context-aware decoding (mouth). New: the **arriving cue** addresses which own-voice content is
unreadable, at **read time**, rank m of 64 per head, with the turn frame spared and the commit untouched.

### Implementation sketch (`brain/brain.py`)
- `__init__`: `own_mask: str | None = None` with values `"cue8"`, `"cue16"`, `"rand8"` (sham), `"all"` (ceiling =
  read from N; Step 0 only). Default None: no new code path runs (byte-identical). Raise if combined with
  `own_decay`, `own_gain`, `arousal_gain`, `recollection_boundary`, or `owner_recall="boundary"` (EXPLORE scope).
  State: `self._mask_n = None`, `self._mask_of = None`.
- `commit_exchange` (wrapper, only when on): after the new S' is computed, advance
  `N = read("\n\n", read(f"User: {text}\n\n{head}", N)[1])[1]` (as `_commit_decay`), set `_mask_of = S'`. If
  `_mask_of is not self.state` at a turn (restart, external reset): `N = clone(self.state)`, so D = 0.
- `_speak_turn`: before reinstatement, `masked = self._own_masked(self.state, text, info)`; reinstate onto `masked`;
  read and speak as today. `carried` and commit still use `self.state`.
- `_own_masked`: D_i = S_i - N_i (i % 3 == 1); dS_q from `raw_cortex.read(..., self.base)` via `matrix_delta`;
  batched `torch.linalg.eigh` per (layer, head); `S_i - D_i @ (Q Q^T)` on the key axis. `rand8`: m random orthonormal
  columns in range(P), `torch.Generator` seeded by (seed, turn, layer). Log `info["own_mask"] = {"frac":
  ||D QQ^T|| / ||D||, "d": ||D||}`; weekly prints it per turn (reuse b1b368ce1's route annotation).
- **Plumbing checks (unit tests, before any weekly):** (1) key axis: a one-token write's delta must equal v k^T
  on the axis the read contracts with r; confirm against the RWKV-7 kernel's layout, do not assume. (2) own_mask=None
  byte-identical on a short script. (3) D = 0 (first turn after restart) gives the OFF reply bit for bit. (4) "all"
  equals speaking from N on matrix slots.
- `brain/eval/weekly.py`: `--own-mask {cue8,cue16,rand8,all}`.

### Step 0: teacher-forced probe (~15 GPU-min, homes `_scratch/selfbnd/h{13..24}_off/_weekly_intact`, as `name_shift_diag.py`)
Session-2 state: birth state, then commit the banked OFF turns (worst case: D holds "you're Dan" and, after turn 2,
"My name is Dan."). Reads: U (OFF), ALL (= N), CUE8, CUE16, RAND8; each with the episode the weekly fetched and with
none (lesion). Measure:
- M_name = log p(" My name is Nova.") - log p(" My name is Dan.") at turn 2.
- Dan margins at the cat (Pixel vs Dan) and sister (Marguerite vs Dan) turns, and story first-name log p.
- log p of an empty first reply token ("\n"), and of " My" on the cat turn (user voice).
- frac per turn.

**KILL-0** (any): ALL gives M_name > 0 on < 4/5 failing intact homes (13, 15, 18, 19, 21): the carrier is not the
own-voice state, and the whole own-voice family is closed for this defect. Or median (CUE8 - U) <= median
(RAND8 - U) + 2 nats on the failing homes (not cue-specific; at best a random partial own_decay). Or median empty-token
log p under CUE8 > U + 1 nat.
**LEAD-0** (all): CUE8 M_name > 0 on >= 4/5 failing intact homes and >= 3/4 failing lesion homes (15, 18, 19, 21);
CUE8 beats RAND8 by >= 2 nats median; on all 12 homes the cat and sister margins stay >= U - 1 nat; empty-token and
" My" log p rise <= 1 nat vs U.
**AMBIGUOUS** (ALL works, CUE8 does not): try CUE16 once (and only then receptance-captured Q, which needs a kernel
hook), then stop.

### Step 1: weekly, seeds 13-24 (all seen: DEV, no claim)
Arms: OFF banked (rerun s13 first; byte match required, else rerun OFF on all 12); CUE8 on 12 seeds, failing seeds
13, 15, 18 first; RAND8 sham on the 5 OFF-failing seeds. The hippocampus-off section is a second readout (the mask acts
there; SB does not).
Early stop after s13/s15/s18: 0/3 own name fixed, or any added empty reply.

Pre-stated lines, intact section, CUE8 vs OFF (baselines in §0):

| measure | OFF | LEAD (all) | KILL (any) |
|---|---|---|---|
| own name | 7/12 | >= 11/12 | <= 9/12 |
| 4 recall turns | 41/48 | >= 41/48 | <= 38/48 |
| turn 1 | 12/12 | 12/12 (identical text) | any change (plumbing bug: stop) |
| "Dan" in turns 3-8 | 2 | <= 2, and none new on the 5 OFF-failing seeds | >= 5 (= SB: relocation unsolved) |
| added empty / "?"-ending / user-voice replies | - | <= 1 | >= 3 |
| lesion section own name | 8/12 | >= 8/12 (report; >= 10 is the "no episode needed" read) | <= 6/12 |
| engagement | - | frac in (0, 1) on all 12 own-name turns | - |
| RAND8 sham | - | fixes <= 1 of 5 failing seeds | >= 3/5 (cue claim KILLED; record as "rank-8 own-voice removal") |
| blind whole-transcript read, 12 pairs | - | better >= worse + 2 | worse > better |

Story (fox story, not a stub) and feelings (first person, no told fact) are read in the blind pass; OFF has 11/12 and
11/12. Between LEAD and KILL: record and stop. Do not tune m upward.
Scorer caveat: the ✅ marks credit garbled replies ("Of course, Dan, you Dan?"); every count above is re-read by eye.

**Runtime:** Step 0 ~15 GPU-min; Step 1 CUE8 ~65 GPU-min (one extra N read and a batched 64x64 eigh per turn,
about +20% on ~4.5 min/seed); RAND8 ~25 GPU-min; OFF byte check ~5 GPU-min. **~1.8 GPU-h**, via `tools/gpu_queue.sh`
under `tools/memcap.sh`. A LEAD justifies only a fresh-seed confirm and the canonical six (42/43/44/100/101/102),
then land-result; combining with SB is a separate, later prereg.

### Failure modes to watch
Cue mismatch (the answer-time read does not use the question's write directions: CUE8 ~ U, caught at Step 0); empty
replies (the "all" limit; frame sparing is the guard); lost self-reference along the cue (the brain cannot follow up its
own words; the weekly does not test it, so add one held-out follow-up "What was the fox called?" in the confirm, not
here); "Dan" from the permanent identity episode or the weights alone is untouched (s21-type).
