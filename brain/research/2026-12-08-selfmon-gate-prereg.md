# Self-monitoring gate for the recollection boundary (prereg, 12-08, before code; bars set after a labelled post-hoc splice)

From: owner-matched recall (`2026-12-08-owner-matched-recall-prereg.md`): battery PASS, weekly FAIL (the boundary reply costs on
one-night lives where the slept speaker already answers right). Post-hoc splice on those same six seeds
(`brain/experiments/results/owner_recall/selfmon_posthoc.py` / `.txt`, labelled; ignores downstream effects): keep today's reply
unless the question is user-owned and the slept draft claims the fact as the brain's own; then take the owner-routed reply.
Weekly recall 32 / 36 (OFF 31, OWNER 28), own name 4 / 6 (4, 4); battery content 39 (32, 41), listener 13 (0, 23), own name 4 (4, 4).
Because the gate was designed on these seeds, the confirm runs on lives it has not seen.

## Mechanism (switch value `recollection_boundary="selfmon"`, default None unchanged; selection only, nothing stored changes)
On a heard question the brain first speaks its draft exactly as today (native recall, slept synapses on). Self-monitoring
(closest prior: corollary discharge / speech self-monitoring, Levelt's perceptual loop; in-house the reply monitor): with the
owner probe o(.) of `brain/recollection_owner.pt` (fitted on s200-211), if o("User: q") < 0 (a question about the user) and
o("User: q\n\nAssistant: draft") > 0 (the draft claims the fact as the brain's own), the draft is withheld and the turn is spoken
by the "owner" path (B* over non-permanent episodes; a fire opens the boundary; no fire: no recall, slept on). Otherwise the
draft is the reply. Only the final reply is committed to the conversation state.
New: the route is chosen after the fact, from the brain's own read of its own draft, not from the question alone.

## Gates
- G1: switch None byte-identical (existing pinned test); unit tests: no gate -> the draft is the reply and the state equals
  today's; gate -> the owner path's reply, the draft never committed.
## Confirm (lives the gate and the probe never saw)
A. Weekly pairs on six NEW seeds 7 / 8 / 9 / 10 / 11 / 12 (OFF and SELFMON, `brain/eval/weekly.py --shared-sleep --seed s`).
- PASS (all): SELFMON recall right >= OFF recall (pooled /36); own name >= OFF; no seed with 2 or more fewer right than its OFF.
- FAIL (any): recall <= OFF - 2; own name <= OFF - 2.
B. Battery on the B night-4 dev homes s10 / 11 / 12 (`boundary_confirm.py`, arms OFF, SELFMON; the probe was fitted on s200-211).
- PASS (all): content >= OFF; listener >= OFF + 2; own name >= OFF; abstentions <= OFF + 1.
Both PASS -> a fresh skeptic (land-result lenses), the whole weekly transcripts read, then a default-flip proposal at 1.5B.
Else recorded; opt-in.

## Results (12-08, W 3090; `brain/experiments/results/selfmon/`, transcripts `brain/eval/transcripts/2026-12-08-1.5b-cuda-s{7..12}-{off,selfmon}.md`)
A. Weekly, unseen seeds 7-12: recall OFF 31 / 36 vs SELFMON 31 / 36; own name 1 / 6 vs 2 / 6; no seed 2 or more fewer: **A PASS**.
B. Battery, B dev homes s10-12: content 16 vs 18, listener 0 vs 10, own name 2 vs 2, abstentions 0 vs 0 (open intrusions 10 vs
7; gated turns 21): **B PASS**. Pre-stated outcome: both PASS -> skeptic + whole-transcript read before any flip.
Fresh skeptic (sonnet, land-result lenses): PARTLY_REFUTED. Numbers recompute exactly; switch None unchanged (pinned test).
But: weekly gate engagement is NOT recorded (no per-turn trace persisted in the weekly path: UNDEFINED per seed; s12 byte-identical
to OFF); session 1 already differs between arms on s7 / s9 / s11 (the gate acts in session 1 too); recall 31 = 31 is +1 (s9 own
name) offset by -1 (s8 work); the gate fires on unrelated questions (advice, rainy weekends, leaves, favourite cheese / animal)
and replies on ungated turns change downstream; battery gain is mostly perspective (content +2) on the B* bar's fitting lives.
Blind whole-transcript read (one sonnet reader, A / B by seed parity, key `blind_key.json`): SELFMON better on s7, s9; OFF better
on s8, s10; same on s11, s12: a wash.
**DECISION: no default flip; `recollection_boundary="selfmon"` stays a confirmed opt-in** (passes its lines, does not make the
weekly conversation better). Needed before any flip: weekly per-turn gate logging, a gate that does not fire on open questions,
and a weekly read that is better, not equal.
