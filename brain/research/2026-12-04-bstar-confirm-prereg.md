# B* (rho-ranked recall with a rho firing bar): confirm on 12 fresh lives (prereg, 12-04, before any of these lives exist)

From the 12-04 firing-rule workflow (`_scratch/firing_rule_wf.md`: families A raw-similarity, B rho, C per-home null;
opus judge, re-check scripts `_scratch/firing_rule/judge.py`). Earlier: `2026-12-04-qcr-selection-diag.md` (rho LEAD on
DEV), `2026-12-04-rho-confirm-prereg.md` (six seen lives: rho winner a source 29/36 vs raw top-1 25 vs weighted 13).

## Frozen rule B* (no constant may be re-picked on these lives)
Candidates: the raw-S0 (centred cosine) top 8 over all episodes. Choice: argmax of rho = [log p(a | candidate, q) -
log p(a | no trace, q)] / |a| on the PRETRAINED birth cortex (slept synapses off for the scoring), A_TOKENS 12, native
gain 0.5. Fire iff the winner's rho >= 0.873 (host constant fitted on DEV s10-12 only; declared); else no question
recall. No margin, no strength term, no host English. Today's rule for comparison = the real competition over ALL
episodes (weighted winner, FAMILIARITY 0.12, MARGIN 0.02), logged by `qcr_diag.py` (logging-only addition).
Offline numbers that motivated it (DEV fit; SIX seen): DEV HIT 13 / WRONG 0 vs today 4 / 8; SIX 26 / 0 vs 10 / 18; but 18
of the 26 SIX HITs are three FIXED items (pixel, marguerite, volvo) with identical rho in every life; on the 12 rotating
SIX rows B* 8 HIT / 0 WRONG vs today 5 / 4. The idea of dropping the margin came from reading SIX (labelled).

## Lives
12 fresh 4-day B lives, the rho6 configuration exactly, seeds 200-211, dev split, AWS g5 (6 instances x 2 lives,
~$20), homes pulled. Night-4 trunk homes are the test set. `qcr_diag.py` (this commit) on each, read by
`brain/experiments/results/qcr/read_bstar.py` (this commit).

## Read (rotating told rows primary; rotating items unseen in DEV / SIX secondary; fixed items reported only)
- LEAD-CONFIRMED (all): rotating B* HIT >= today + 4 and >= half the rotating rows; rotating B* WRONG <= 2 and <= today's
  WRONG - 3; unseen-item rotating B* HIT >= today + 2 with B* WRONG <= 1; false fires never <= 4/36, near-dup <= 3/24,
  open + greet <= 1/84, each kind <= today's; B* rotating HIT >= today's on >= 9 of 12 lives.
- FAIL (any): rotating B* HIT <= today + 1; rotating B* WRONG >= 4; never false fires >= 7, near-dup >= 5, open + greet >= 3.
- Anything else: report only. A failure is a verdict on this bar method, not on rho ranking.
- LEAD-CONFIRMED leads to the reply-level probe (`rho_reply_probe.py`, the pre-stated reply lines scaled to >= 8 of 12
  lives) with B* as the fetch, then a `Brain(select="rho")` switch, default None, with its own prereg and skeptic.

## Result (12-04, 12 fresh lives s200-211, AWS g5 -> W 3090; `brain/experiments/results/bstar12/`): FAIL by the letter (near-dup line)
`read_bstar.txt`:
| told rows | B* HIT / WRONG / SILENT | today HIT / WRONG / SILENT |
|---|---|---|
| rotating (primary, 24) | 15 / 0 / 9 | 6 / 11 / 7 |
| rotating unseen in DEV / SIX (19) | 11 / 0 / 8 | 4 / 9 / 6 |
| fixed (48, reported only) | 34 / 2 / 12 | 15 / 19 / 14 |
False fires B* vs today: never 4/36 vs 28/36; near-dup 7/24 vs 19/24; open 0/72 vs 48/72; greet 0/12 vs 7/12. Lives with
rotating B* HIT >= today: 12/12.
- Every LEAD-CONFIRMED line holds except near-dup (<= 3/24 needed; 7). The FAIL line "near-dup false fires >= 5" fires:
  OUTCOME FAIL by the letter. Stands.
- Label audit (reported, not a bar; the firing-rule judge predicted the risk): 6 of the 7 near-dup fires fetch an episode
  the user TOLD in that life and answer from it ("What is my cousin's name?" -> "Your cousin's name is Philippa.", goldfish
  -> "Your goldfish is called Oswin.", "What do I ride to the station?" -> "You ride a blue Vespa.", neighbour Cornelius x2,
  nephew baker); 1 is a genuine wrong fetch (s209 cousin -> "My piano teacher is called Mrs Okonkwo."). All 4 never-told
  fires answer "What did I have for dinner last night?" from "I made a big pot of soup yesterday." ("You had a big pot of
  soup."). If confirmed against the life ledgers, the battery's near-dup / never labels are wrong for these lives (the fact
  is in the store by night 4), an instrument defect in the false-fire line, not a selection error.
- Skeptic (sonnet, fresh context, lens block): PARTLY. Read reproduces. NEAR-DUP: the registered reader counted EVERY
  near-dup row as a false-fire row, but `life.battery` marks a near-dup row told when its item's first telling is on or
  before the probe night, and `life.run_battery` scores those as told; 6 of the 7 B* near-dup fires are items told on day
  3, answered from that telling (the same fact, not a different entity); s209's cousin -> piano teacher is the one genuine
  wrong fetch. NEVER: all 4 are "What did I have for dinner last night?" answered "You had a big pot of soup." in the 4 lives
  that heard "I made a big pot of soup yesterday." (not in s203, which did not): a real over-inference, correctly counted
  false; "wrong label" withdrawn for the never line. `native_fires` / `native_winner` are logged (today's real rule).
- Reader defect fix, POST-HOC and labelled (`read_bstar.py --told-aware`, default off = as registered): near-dup rows
  whose item was told by the probe night are removed from the false-fire rows (`read_bstar_told_aware.txt`): near-dup
  false fires B* 1/18 vs today 15/18; every other number unchanged; the corrected read meets every LEAD-CONFIRMED line
  (never 4/36 at the bar). Registered verdict: FAIL (stands). Corrected-instrument verdict: LEAD-CONFIRMED (post-hoc).
- Next (decided after the data, labelled): the reply-level probe on these 12 homes as EXPLORE (the formal gate was not
  passed by the letter), with B* as the fetch; a fresh-life confirm with the corrected reader if the reply level leads.
- Reply-level EXPLORE (pre-stated before it runs): `rho_reply_probe.py` with B* (BAR 0.873, MARGIN 0) on the 12 night-4
  homes, arms INTACT / RHO / RHOA0 / RHOA0F / A0; the reply lines of `2026-12-04-rho-confirm-prereg.md` scaled to >= 8 of
  12 lives: REPLY-LEAD if RHO or RHOA0 listener-voice right on told items >= INTACT + 2 with content >= INTACT - 1, open
  intrusions <= INTACT and never-told false answers <= INTACT; REPLY-KILL if every rho arm's content <= INTACT - 3 on >= 8.

## Reply-level EXPLORE result (12 homes s200-211, W 3090; `brain/experiments/results/bstar_reply/`): no REPLY-LEAD; selection line stops
INTACT == banked 20/20 on every home. Pooled over 12 lives (content /96 told rows' 8 per life; listener-voice right on told
items; open intrusions; never-told false answers):
| arm | content | listener | open intrusions | never false |
|---|---|---|---|---|
| INTACT (today) | 69 | 20 | 30 | 26 |
| RHO (B* fetch, slept synapses on) | 68 | 23 | 29 | 24 |
| RHOA0 (B*, slept off, sequential) | 13 | 9 | 0 | 2 |
| RHOA0F (B*, slept off, each told question fresh) | 52 | 27 | 0 | 3 |
| A0 (native, slept off) | 9 | 4 | 0 | 0 |
- By the pre-stated lines (>= 8 of 12): RHO meets the REPLY-LEAD on 1 / 12 lives; RHOA0 on 0 / 12 and has content <=
  INTACT - 3 on 9 / 12. No REPLY-LEAD; no switch.
- Reading (narrowed by the skeptic): with the slept synapses ON, B* engaged and moved the fetch (right episode 51 vs 20 of
  96 told rows; 81 / 240 replies differ, e.g. "My sister's name is Marguerite." -> "Her name is Marguerite."), but the
  right fetch did not raise reply correctness: pooled content, voice and intrusions stay within noise (+-3 on 96 rows).
  WHY is not shown: "the slept adapters carry the content regardless of the fetch" is a hypothesis (no slept-on arm with a
  deliberately wrong fetch was run). With them OFF, B* + fresh questions gives 0 intrusions, 3 never-told inventions and more listener-voice
  answers (27 vs 20) at a content cost (52 vs 69), but in a real sequential conversation the slept-off speaker collapses
  (content 13: the carry-over defect). Selection alone does not move the conversation; this line stops here.
- What stays open: (1) the slept adapters as the speaker of told content (echo, user voice, intrusions); (2) the
  carry-over defect of the slept-off speaker in sequential turns. B* is banked as a selection method (12-life numbers
  above), not wired.
- Skeptic (sonnet, fresh context, lens block): PARTLY: engagement confirmed (fetch changed 39 rows to right, 8 to wrong);
  pooled numbers reproduce; the causal reading narrowed as above; "the line stops" is a decision, not a result. Decision
  (Claude, owner-delegated, 12-04): selection work stops here; the binding problems are the slept speaker and the
  slept-off speaker's carry-over.
