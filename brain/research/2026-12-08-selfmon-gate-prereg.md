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
