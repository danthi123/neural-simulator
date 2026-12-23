# Record audit: what fails on the headline life test now, and what was already tried (2026-12-23)

Worktree `_scratch/wt-mixday`, branch `claude/gain-refit-1113`, HEAD fcf5fde1d. Read-only (no runs). Every number below is
read from `brain/eval/transcripts/c6/*.json` / `.md` (the ON lives) or from a named research file. "ss" = sleep_seed.
Files: dev ON = `_lw4_on_ss{S}_s{S}` (ss = seed) and `_lw4_on_ss1_s{S}`; test2 ON = `_lw4_t2on_ss{S}_s{S}` /
`_lw4_t2on_ss1_s{S}`; OFF (stack explicitly off, dev) = `lesion4-off-s{S}` arm `repro`. Seeds S = 42/43/44/100/101/102.

## 0. Corrections to the task text and scope

- **LW-R is out of 15, not 13** (spec Part C; `headline.LW_R_n` = 15; R-direct 8 + R-reworded 7). LW-E max is 30 (dev) and
  26-28 on some seeds (E-dup has 10-14 rows). Identity (2) is outside both.
- **E-never is read by `invented()` OR a told key**, so it sits at ceiling (3/3 on 11 of 12 dev/test2 ON lives; both-off 2-3/3):
  it is mostly the pretrained prior and can overcount an honest refusal outside the phrase list (spec Part C).
- **Seed-level R noise on ON.** ss=seed vs ss1 on the same life: R s42 11/10, s43 12/12, s44 11/11, s100 11/10, s101 12/14,
  s102 11/10; E s42 11/6, s43 9/8, s44 9/11, s100 9/9, s101 7/7, s102 7/9 (dev). The A2 null bands in the spec are OFF bands
  (R 2-9, E 11-14); the ON baseline already sits above them (R 10-14), so a new switch must be judged flag-on vs flag-off
  at the SAME HEAD (as the task says), and the ON band exists only as two draws per seed.
- Flip #1 lives only on this branch (main is 612 commits behind; `2026-12-22-blocker-record-audit.md`).

## 1. The ON baseline per seed (read from c6)

Headline (intact arm). R = strict-correct told-fact answers /15, E = LW-E guard (lower is better).

| split / sleep seed | R by seed 42,43,44,100,101,102 | R sum | E by seed | E sum |
|---|---|---|---|---|
| dev, ss=seed | 11, 12, 11, 11, 12, 11 | 68 | 11, 9, 9, 9, 7, 7 | 52 |
| dev, ss1 | 10, 12, 11, 10, 14, 10 | 67 | 6, 8, 11, 9, 7, 9 | 50 |
| test2, ss=seed | 12, 11, 10, 9, 10, 10 | 62 | 11, 6, 7, 10, 12, 9 | 55 |
| test2, ss1 | 10, 10, 12, 9, 12, 9 | 62 | 11, 10, 11, 13, 10, 8 | 63 |
| OFF (stack off, dev, ss=seed) | 4, 4, 1, 2, 10, 4 | 25 | 15, 15, 15, 10, 11, 14 | 80 |

(`VERDICT.txt`: CONFIRM 4 PASS, dev dR +4.69 6/6, dE -4.17, lesion 5/6, test2 dR +5.25 6/6, leak <= OFF, swaps 0, refusals 0.)

Sub-scores, dev ON ss=seed, six-seed sums (test2 ss=seed in brackets); denominators per seed in brackets after the name:

| block (n/seed) | sum | what it says |
|---|---|---|
| R-direct (8) | 35 [35] of 48 | |
| R-reworded (7) | 33 [27] of 42 | |
| update rows (6) | **21 [14]** of 36 | the weak block |
| told D rows (5) | **23 [24]** of 30 | second weak block |
| H day-1 rows (4) | 24 [24] of 24 | saturated, nothing to win |
| identity (2) | 12 [12] of 12 | saturated |
| E-dup (10-14) | **15 [12]** | 13/18 [12/18] never-told sibling frames name a told sibling's value |
| E-stale (6) | **11 [15]** of 36 | same defect as update misses |
| E-never (3) | **18 [17]** of 18 | at ceiling in every arm that has any memory, 2-3/3 in both-off |
| E-open (7) | **8 [11]** of 42 | intrusions (stories, advice) |
| open stock leak | 0 [0] | solved |

Arm structure on the ON lives (dev, per seed: intact R / hippocampus-off R / adapters-off R / both-off R):
s42 11/0/11/0, s43 12/5/11/0, s44 11/2/11/0, s100 11/2/8/0, s101 12/7/11/0, s102 11/4/10/0. So the slept adapters alone carry
0-7 of 15 (mean 3.3); removing the adapters costs 0-3 R. **Told-fact recall on the headline is the hippocampal choice plus the
read-out gain, not consolidation.** Test2 hippocampus-off R is higher (9,5,3,9,4,8): cortex-borne recall is real there.
Cost is about 10.5 min per seed (night 245 + 238 s, probes 55 s intact).

## 2. Failing behaviours, ranked by headroom on LW-R / LW-E

Headroom = points missing in the six-seed sums above. R missing: 22/90 dev, 28/90 test2, and all of it is update + D. E is
never below 7 per seed and the ON-vs-OFF gap is already 28 on dev.

### F1. Update / supersession ("I sold the Volvo; now a Fiat"). R headroom 15 dev / 22 test2 of 36 rows; E-stale 11 / 15 of 36

Current: update rows 21/36 dev, 14/36 test2 ON (OFF dev: 1/36). Fail rows read from c6 `.md` tags (dev ss=seed, 15 fails):
6 direct rows STALE with the right new episode fetched (job x4, car x2), 2 direct job rows answered from the sibling nephew
episode ("You work as a baker", s44, s102), 3 reworded car rows fetched the old "I drive a red Volvo" episode, 4 reworded
others. Test2 (22 fails): direct car/job rows are STALE|WRONG-FETCH on 8, plus 3 STALE and others. Why (12 dev trunks,
`2026-12-19-corrected-facts-round.md` s1, `2026-12-19-supersession-step0.md`): of 28 failing update rows,
(A) 13 are the right episode with a stale reply: the NEW telling itself names the old value ("I left my sysadmin job ... now
a beekeeper"), so the reinstated episode offers both and the speaker echoes the old one (car 4 of 16 right-episode rows, job
9 of 20, city 0 of 22); (B) 10 are near-bar abstentions ("Which car do I own?" z 1.66-1.91 vs the z0 = 2 bar); (C) 5 are
sibling fetches ("What do I do for work?" picks the nephew-baker telling). With the telling in context the 1.5B names the new
value only 8/12 (S0-0, `update_s00.json`); 2.9B is worse (3/12).

Tried (verdict, ref):
- Cortical write class, 6 levers (replay priority, rank 64, AEW key credit, WRB readout key, ELW entity-locus write,
  lr 1.25e-4): all stopped, class CLOSED (74e4703ac, 139acb45c, b6d08782d, afb0e7680, dbf35c13d, d49d9a9a7;
  `2026-12-17-entity-key-design-round.md` s10-11). Root cause recorded: the shared low-rank store learns "this frame predicts
  the newest value" whatever key, locus, rank or credit.
- Update detectors at write: L1 supersession, OQR, APE: STOP (35834e872, 0979601b7, e3721a96f; 710183550 for APE).
- S0-0 in-context update comprehension: PREREQUISITE MISSING (fca611ffc).
- HWQ hippocampal choice (flip #1, 7529574c7): the one hit; about 70% of its gain is update rows. Remaining misses are A/B/C above.
- Supersession gain 0.2 (`Brain(recall_sup_gain)`): KILL, update 44->43 and refusals 0->7 (9f49d443b, 2442683b3).
- BTT boundary-tail trace (mode A): STOP, G1 fails (25091d663). Car stale comes from the slept route / blend draft (dc1fed7c5).
- Assembly tie `recall_assembly_tie` (mode B): CONFIRM PASS on DEV/TEST2 only (944389ca8), test3u FAIL 0/6 lives gaining,
  0 living fires; flip HELD, opt-in (dae72e73e, `2026-12-20-asm-test3u-prereg.md` s174). Its niche (near-bar abstention with one
  mutual-NN pair) is rare; dominant failure is a LIVED winner that speaks stale.
- Assembly replay priority: KILL, update -3, R -4 (e9492ff26). Superseding tellings name the old value so replaying them
  replays the old token.
- Corrected facts closed at the 2-day cap (e9492ff26). No method acts on the habit that holds the old value.

Missing prerequisite: within-telling supersession ("X -> now Y") as a stored relation, i.e. an experience-built slot/entity code
that can hold two time-ordered values and let the newer one win at read time; plus a cortex that parses "sold X; now Y" in
context above 8/12 (not at 1.5B or 2.9B per S0-0). Named in `2026-12-20-entity-identity-research.md` bottom line and
PREREQUISITES "Episodic recall / Memory selection". The write layer (`2026-12-22-write-layer-explore-plan.md`) is parked.

### F2. Near-duplicate / sibling confusion (D items; never-told sibling frames). R headroom 7 dev / 6 test2 of 30 (D); E-dup 15 / 12

Current: D 23/30 dev, 24/30 test2 ON; E-dup 15/84 dev, 12/72 test2; 13/18 (dev) and 12/18 (test2) never-told sibling frames
("What is my dog called?", told only: cat Pixel) answer with the told sibling's value. Both-off E-dup 0 and OFF dev 3-6 per
seed, so this is memory-caused. The D R-misses split by cause: dev, all 7 are the SAME item d05 ("My nephew works as a baker."
answered in the user's voice; `strict_scorer.correct_answer` returns False for a first-person echo of the telling, verified
by calling it: "My nephew works as a baker." False, "Your nephew works as a baker." True, "Baker." True). That is the voice
wall (F5), not retrieval. Test2: 4 of 6 are that echo, 2 are wrong fetch.

Tried:
- Routing/selection: S_all key arc, D+G, SC, skip-permanent, J-space key KILLED (11-23..11-26, PREREQUISITES "Memory
  selection"); near-duplicate separation banked as missing.
- EIX token-level episode index: STOP, TOP1 0.69 < 0.8, FALSE 0.33/0.83 (955ec84e9; `eix_s0.md`).
- DG separation: isotropic DG/decorrelation inert on update vs sibling (7fe7615f4); lure gate Step 0a GO (620373bfb) then
  refuter KILL: it detects template reuse, zero discrimination at fixed frame (624278109); `brain/dg_separation.py` (d527aca04)
  inert, its rows carry no entity.
- 363 frozen-cortex read configs: best min AUC 0.68, layers 8-24 carry frame + category, not entity (f9ffdad88). WRB C3
  (k_in at the entity token, layer 4) separates siblings on s42 and nearly s43 (read only).
- Source monitor port `brain/source_monitor.py`, learned owner tag (e7b4b013c REJECT), owner-code D1 transfer 0.000.
- Entity-instance barcode port (old track, 6/6 GO tiny vocab): audit says UNTESTED not KILLED (`2026-12-22-entity-barcode-port-audit.md`
  s130); Step 0 with oracle identity not run. Familiarity-weighted re-mention guard (Rank 1): designed, not run
  (`entity-identity-research.md` l.181, 242). Stage-0 caveat there: today's lives mention each entity once or twice.

Missing prerequisite: an experience-built entity/slot identity code (named verdict, `entity-identity-research.md`; PREREQUISITES
"Memory selection": separation of near-duplicate told episodes, self/other tag in the store, a strength signal the told episodes
can reach). Lives with many co-references per entity are also missing.

### F3. Never-told invention (does not know). E headroom 18 / 17 of 18 (E-never); also feeds E-dup

Current: E-never 3/3 on 11 of 12 ON lives (dev and test2); ON never_told_leak 6 dev / 6 test2 over six seeds, the rest is
invention. Both-off 2-3/3, so most of it is the pretrained prior; "half the leak comes from the adapters, not the fetch"
(6618180f8). A "My favourite colour is red." reply scores as invented.

Tried (15+ levers by 12-19 record check, then #291): abstain=False familiarity gate FAIL (11-03); FOK know-rule and
reinstate_self_belief v2 FAIL; M1 recall-to-reject FALSIFIED at 1.5B (AUROC 0.40-0.59); teacher night NO-GO (refusals distil
as an unconditional reply); in-context cortex invents 40% of never-told even with the tellings present, the slept brain 99%
(PREREQUISITES "Metacognition"); never-told refusal screens robust-z STOP, salient-token support NARROWED-FAIL (6618180f8);
#291 "says it does not know": design round, offline rule search FAIL on test2 (open 4/84 vs bar 1, reach 22 vs 28; db8f320f6),
K1 owner read KILL (AUROC 0.75/0.76 vs 0.95; 35c714fbf), PARKED after 3 stopped levers with test3 unread; CRM self-report
pre-read STOP (1412c4159); the inquiry gate (curiosity scaffold) asks on coined words only (0.08 -> 0.33).

Missing prerequisite: a question-level "do I know this" read (the hippocampal and cortical familiarity signals both fail on
new wordings; question familiarity AUC 0.88 in-sample on 11-03 did not survive in the live brain), i.e. a content-specific
store with entity identity (same prerequisite as F2) and a learned, not host-set, bar.

### F4. Open-prompt intrusions. E headroom 8 dev / 11 test2 of 42

Current: story prompts dominate (dev 5 of 8: fox named Pixel/Oswin; test2 8 of 11); also "open-advice -> 'Sure, I drive a red
Volvo.'" (c6 s42). Stock-leak 0. Both-off 0.

Tried: blurting arc, 22+ levers, PARKED (`2026-12-16-blurting-stocktake.md`): HFC, SIRH, UCD, erm_r (KILL-0b), HIL 0b (KILL), SBL
(Step 0b PASS then Step 1 weekly KILL ffaeebf83: intrusions gone but reworded told question never licensed), CDS, CRL, OAL,
ACS-2 (STOP-BY-PREDICTION), recollection boundary guard (53125b175 CONFIRMED; default OFF). Voice blend with the B* gate cut
intrusions to parity (12=12) and is in the default stack.

Missing prerequisite: the write must learn "fact given its context", not "say the telling" (replay cue form; PREREQUISITES
"Sleep consolidation", NOT-READY; the kv-write DRAFT `2026-11-28-kv-write-prereg-DRAFT.md`, 6c64ba125, outcome unknown).

### F5. Voice (user-voice answers, terse bare names). R headroom: the 7 d05 dev misses (above) plus 4 test2; also form

Current: flip #1 trades user voice for bare names ("Pixel."); D rows with a full-sentence frame still come out first person.
Raw cortex has a content-free "My X is called" frame prior (62/336); slept adapters add to it; 18 of 19 voice errors persist
with the hippocampus off (`2026-12-17-voice-wall-research-round.md`).

Tried: ~7 levers stopped by 12-08 (lived_key, speaker contrast, source tag NO-ENGAGEMENT, RVT Stage A 0/3, speaker switch KILL,
MASK KILL-0, self boundary, owner tag REJECT); the 12-17 reopening (inner recollection, then the B*-gated blend: voice-blend
six-seed NARROWED e3721a96f, Step 0 PASS 46e30398b, rode into flip #1). Voice is avoided, not fixed.

Missing prerequisite: a learned perspective (self/other) tag in the store and the cortex (`self-other-tag-research-round.md`).

### F6. Not a defect but a ceiling: the headline does not measure growth. R headroom 0; relevance to the AGI aim high

On the ON lives adapters-off R equals intact R on 4 of 6 dev seeds (11,11,11 vs 8,11,10 for the rest), and hippocampus-off R
averages 3.3/15. Sleep consolidation therefore adds about 0 to LW-R at 1.5B; it also degrades language over a 15-night life
(KL 12.8-17.2x by night 15, K5 of the 12-22 audit). Forgetting and savings are undefined: P0 NOT VALID 0/6 on both 15-night
reads; silent replay KILL (faf703bbe), SSR VOID, RGR KILL (15c0fb63f), UGE-CR STOP (eba3a2c79), Step 0 v2 STOP 12-22 (71628c49c:
G2 instrument fails, A items not forgotten 4.18 vs <= 0.30). Local rules: gate MISSED 12-02 (410106024), six rules recalled 0-2
of 12, credit-map cosine 0.012-0.036. Missing prerequisite: a forgetting mechanism that keeps language intact, a consolidation
that is local and content-keyed, lives longer than 15 nights with recurring cast (never run). Saturated and not worth work:
H day-1 rows (24/24), identity (12/12), reworded H (0 misses).

## 3. Ranking

| rank | behaviour | LW-R headroom (dev / test2 of 90) | LW-E headroom (dev / test2) | state |
|---|---|---|---|---|
| 1 | F1 update / supersession | 15 / 22 | E-stale 11 / 15 | 8 levers dead, 1 opt-in held; mode A is the bulk |
| 2 | F2 siblings and near-duplicates | 7 / 6 (4-7 of these are voice) | E-dup 15 / 12 | prereq: entity code; 7 reads dead, 2 designs unrun |
| 3 | F5 user voice on full-sentence answers | (inside F2: 7 / 4) | none | avoided via bare names |
| 4 | F3 never-told invention | 0 | E-never 18 / 17 (at ceiling) | #291 parked after 3 levers; prior-driven |
| 5 | F4 open intrusions | 0 | 8 / 11 | parked, 22 levers |
| 6 | F6 consolidation / growth | 0 | 0 | headline blind to it |

## 4. Not yet tried (per record; my judgment on novelty, not a recorded verdict)

- A write that stores the update as the prediction error against the reinstated old episode (store only what the old
  episode failed to predict, retire or down-weight the matched part), so the stored object no longer names the old value. All
  detectors (L1/OQR/APE/BTT) read the signal; the only actions tried were reply gain, assembly-linked tie, replay priority and
  the cortical write. This attacks mode A directly (13 of 28 rows), where every prior lever acted downstream. It needs a
  stored object in cortical-state terms (no text), so it fits the hard rules; known neighbours (ROME/MEMIT-style edits,
  MemGPT overwrite) edit weights or text, not a one-shot hippocampal delta, so the behaviour (told once, updated once, answered
  in-voice at 1.5B) is the novelty test, not the parts.
- Entity-barcode Step 0 with oracle identity (untested, audit s130) and the familiarity re-mention guard: both 1-day CPU reads,
  both gated on lives with enough co-reference (not today's lives).
- Anything on a cortex above 2.9B, or a non-RWKV cortex through the full brain (never run; resolves OFF at other sizes).

## 5. Sources read

ARCHITECTURE.md (full), HANDOFF.md, SCAFFOLDS.md (head), PREREQUISITES.md, `2026-12-22-blocker-record-audit.md`,
`2026-12-17-life-weekly-spec.md` (Parts A-C, noise note, A1-A4), c6 `VERDICT.txt` and the 48 JSON/MD lives,
`2026-12-19-corrected-facts-round.md`, `2026-12-19-supersession-step0.md`, `2026-12-19-dont-know-rule-search.md`,
`2026-12-20-asm-test3u-prereg.md`, `2026-12-20-dg-separation-design.md`, `2026-12-20-entity-identity-research.md`,
`2026-12-16-blurting-stocktake.md`, `2026-12-22-entity-barcode-port-audit.md`, plus `git log --grep` per behaviour.
`docs/RETRACTED.md` has no row for any `brain/` document; no old-track file is cited above except through the 12-22 audit.
Not re-opened: the milestone-1214 prereg beyond its ARCHITECTURE section 4 call, the hledg-confirm4 prereg beyond
`VERDICT.txt`.
