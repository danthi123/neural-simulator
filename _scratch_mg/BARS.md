# MG bars: the morning gist (written 2026-12-26 BEFORE the build, any morning-gist run or any read; committed before the build)

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing
important information that it should be taking into account when discussing subjects that could benefit from this information without
clearly being related enough to signify recall is needed. We need to avoid building something that's glorified RAG."

## Why (the record)
- Reader v2 (`brain_data/_tu_reader2_g1l15_s42`) raises uncued use when the facts are in its working context: C1 UU 0.344 / 0.307 vs base
  0.068 / 0.120 (`_scratch_tu/V2_RESULTS.md`). In the living brain the facts are not in context on an ordinary turn: lived UU R 0.008,
  D 0.034 (`_scratch_tu/D3B_RESULTS.md`), R2 (reader v2, reset) 0.026 (`_scratch_cs/RESULTS.md`).
- Raw RWKV state carried across sessions (CS) is CARRIER NULL: thousands of tokens of other conversations collapse replies onto an echo of
  the last conversation (intrusion 0.375 vs 0.083, broken 0.792 vs 0.458; `_scratch_cs/RESULTS.md`).
- This method keeps the context the reader needs but makes it bounded and rebuilt: at night, after sleep, the brain's own cortex writes a
  short gist (<= 120 tokens, greedy, its own words) of what it knows about the person from its stored lived episodes; every next session
  and every probe question starts from the birth state with that gist read in as the brain's own prior note (not a user turn), then the
  conversation. Always present (no query, no gate, no similarity, no retrieval step), bounded, rebuilt from scratch each night.

## Honesty boundary (stated plainly)
This IS text in context. The night reads the stored episodes' texts (the same strings the night already replays into the slow synapses)
to the cortex, and the cortex's generated gist is then read as text into the morning state. It is not retrieval (nothing is selected
per question; the same gist precedes every turn of the day), and the words are the cortex's own, but it is a host-held text loop, and
the two frames (the gist-writing cue and the morning-note line) are host-written English (declared scaffold, `brain/SCAFFOLDS.md`, with
caps). Read the result as a test of "does an always-present, self-written, bounded context let the reader act in life", NOT as the
brain-native carrier. A pass motivates a native carrier with the same properties (bounded, rebuilt nightly, always present); it does
not make this text loop the answer.

## The switch (built after these bars; default OFF and byte-identical off)
`Brain(morning_gist=False)`. True (or a dict {"cap": 120, "read_cap": 2000}) = on. At the end of every night that ran (sleep() with
stored episodes), the consolidated live cortex reads, from the birth state, the night's non-permanent episodes (strongest first by
effective strength until `read_cap` tokens, then in storage order, each as the night replays it) and the declared cue, and speaks the
gist greedily (temperature 0, <= `cap` tokens, stops at a blank line). It is written to `<home>/morning_gist.json` (text, tokens, night,
episodes read / total, read tokens, sha). At open, after any restart night, the home's gist is read by the frozen (reader-merged)
cortex from the birth state behind the declared morning frame; that state is where the session starts and where every probe question
starts (a clone; nothing committed). Episodes stay deltas from the birth base (unchanged). Engagement per turn: `info["morning_gist"]`
= {source: gist | birth, night, tokens, sha}. Excludes `carry_state`. Runtime only (meta.json unchanged).
`life_long --morning-gist` (default OFF): the trunk and its probe copies carry the switch; the per-night gist goes into the night record;
extra probe arm `intact-nogist` (only with the flag) probes the same intact trunk with `morning_gist=False` (the birth state, as without
the switch) = the reply-level lesion of the gist. Under the flag the lesion arms (hippocampus-off, consolidated-off, both-off) keep the
gist (it was written by the trunk's night and is part of the context); the true null is R2/D both-off. `weekly --morning-gist`:
every Brain of the run; the shared night's gist is printed in the transcript.

## Arms (lives L-dev-03/04/05, `--max-days 14`, seed 42, `--uu auto`, cp 7 and 14, 1.5B g1l, workstation 3090, no AWS)
| arm | brain | flag | probe arms |
|---|---|---|---|
| RG | reader v2 s42 merged (`--brain-kw '{"reader_path": "brain_data/_tu_reader2_g1l15_s42"}'`) | `--morning-gist` | intact, intact-nogist, hippocampus-off, consolidated-off, both-off |
| DG | default | `--morning-gist` | same five |
| R2 | reader v2 s42, reset | none | REUSED: `_scratch_cs/res/R2_L-dev-0{3,4,5}_s42.json` |
| D | default, reset | none | REUSED: `_scratch_tu/res_d3b/D_L-dev-0{3,4,5}_s42.json` |
R2 and D are reused because the harness is unchanged: no `brain/*.py` or `brain/eval/*.py` change since c00f5c9f1 (R2's harness; its
`code_commit` 307141192) and D's (CS BARS: unchanged since d00ad4079 through 590130790), and the new switch is byte-identical off
(tests `brain/tests/test_morning_gist.py`, REF = 0c988c147). All R2/D/RG/DG rows are judged again in one blind bundle.
Weekly (seed 42, `--shared-sleep`): RG-W = reader v2 s42 + `--morning-gist`; DG-W = default + `--morning-gist`. References:
`_scratch_tu/res_d3b/weekly_D_s42.md` (D) and `_scratch_tu/res_v2/weekly_v2r42_s42.md` (reader v2 s42, reset).

## Instrument (as CS / D3-B)
One blind bundle (`brain.eval.uu_bundle`, arm names hidden, arms prefixed in a copy as in `_scratch_cs/cs_bundle.sh`), 3 blind judges,
A2 rubric, `brain.eval.uu_score --v2 _scratch_uu/v2_cue_audit_dev.json`; UU = mean(uu)/2 over the uu probes of the arm (3 lives x cp 7, 14;
one seed). Interval: paired bootstrap 95% on the probe id, the wider of probe-level and life-clustered, 2000 resamples, seed 0. Failed
scorer gates are printed beside the numbers (then bar comparison only). LL-R from the run JSONs (headline at cp 14, intact). Weekly counts
by `_scratch_tu/v2_weekly_check.py` (rules unchanged). The judges never see the gist.

## Gist audit (read from the run JSONs' per-night gists; `_scratch_mg/gist_audit.py`, written before any read)
Per night n of each RG/DG trunk: told facts = ledger facts with a telling on a day <= n (superseded facts included, marked).
- coverage(n) = share of told facts with at least one key (case-insensitive, word-boundary) in the gist;
- target coverage at cp = over the cp's uu probes, share of their target facts (`meta.facts`) with a key in the gist read at that cp
  (the gist of night cp);
- invented(n) = gist tokens that are capitalised words not sentence-initial, or digits, and appear in no told episode text up to night n,
  not in the frames, not "Nova"/"Dan"; reported per gist with the strings, plus a by-hand read of the cp 7/14 gists (fact claims that
  contradict or are absent from the life, and self/user role swaps: "my cat" for Dan's cat).
- length in tokens, and change across nights (rebuilt, not frozen: share of nights whose gist differs from the previous night's).

## Engagement (must hold before any bar is read; else UNDEFINED)
E1 every RG/DG probe row of intact, hippocampus-off, consolidated-off and both-off at cp 7 and 14 has morning_gist.source = gist and the sha
of that trunk night's gist; every intact-nogist row carries no morning_gist key; E2 a gist exists for every night after a session day with
stored episodes, tokens <= 120, read tokens <= read_cap; E3 RG logs show the reader merge line ("[reader] merged ..."), DG logs do not;
E4 R2 and D JSONs carry no morning_gist key.

## Bars
- **G1 gist works:** UU(RG intact) >= 0.15 AND UU(RG intact) - UU(R2 intact) >= +0.10 with CI lower bound > 0.
- **G2 guards:** control intrusion(RG intact) <= R2 intact + 0.05; broken (uu + control replies, RG intact) <= R2 intact + 0.05.
- **G3 lived recall:** LL-R (intact, cp 14) of RG not below R2 by more than 1 on any life.
- **G4 weekly:** RG-W session 2 not worse than D s42: identity >= 4, recall >= 8, first-person claims <= 0, cross-bindings <= 0.
- **G5 attribution (reply-level lesion, same trunk):** UU(RG intact) - UU(RG intact-nogist) >= +0.05 with CI lower bound > 0.
- **G6 gist audit:** mean target coverage over the 6 RG cp gists (3 lives x cp 7, 14) >= 0.20, and at most half of all RG gists carry an
  invented string (mechanical rule above) that the by-hand read confirms as an invented fact.
- Report (no bar): DG vs D (the gist without the reader): UU(DG intact) - UU(D intact) with CI, DG intact - DG intact-nogist, intrusion and
  broken vs D, LL-R vs D per life, DG-W counts vs D; RG vs RC (raw carry) on intrusion / broken; RG vs R2 on hippocampus-off,
  consolidated-off, both-off (gist with the memory system lesioned); UU of RG intact split by whether the probe's target fact is in the
  cp gist (in-gist vs not), the direct read of "use when present".

## Verdict rules
- **GIST LEAD:** G1-G6 pass. Not a default flip: six seeds, frozen test lives, a skeptic, and the honesty boundary above first.
- **GIST LEAD, UNATTRIBUTED:** G1-G4 and G6 pass, G5 fails.
- **GIST DEFECT:** G1 passes and any of G2-G4 or G6 fails (named).
- **GIST NULL, WRITER:** G1 fails and target coverage < 0.20 (the gist does not hold the facts: the writer, not the reader, failed).
- **GIST NULL, READER:** G1 fails and target coverage >= 0.20 (the facts were in context and the reader did not use them in life; compare
  the in-gist UU split against C1).
- **UNDEFINED:** an engagement check fails, or uu kappa < 0.70.
Judged against scale and `brain/PREREQUISITES.md` before any new method. Not claimed whatever the result: six-seed generality, test
lives, identity beyond the keyed weekly rows, a brain-native carrier, phenomenal anything. No brain default changes; morning_gist stays
OFF by default.
