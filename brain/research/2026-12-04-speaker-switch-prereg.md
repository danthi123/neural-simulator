# Speaker switch: which speaker answers a turn, routed by B* (EXPLORE prereg, 12-04, before code or data)

Not a perspective lever (nothing stored changes; no voice target is trained): a per-turn ROUTING of the existing speakers.
Evidence: B* (rho-ranked recall, fire iff rho >= 0.873) separates told questions from other turns on 12 fresh lives
(rotating HIT 15 / WRONG 0; open + greet fires 0 / 84; never 4 / 36; `2026-12-04-bstar-confirm-prereg.md`); the pretrained
speaker given the B*-fetched episode answers told questions in the listener voice with no intrusions (reply-level RHOA0F:
listener 27 vs 20, intrusions 0 vs 30, inventions 3 vs 26, content 52 vs 69) but collapses when it speaks EVERY turn of a
sequential conversation (RHOA0 content 13); the slept speaker carries content but in the user's voice with intrusions.
Closest prior: the 12-03 per-turn gate on cue_response (KILL-A: statements stir the slept store like questions); mixture-of-
experts routing. New: the route is decided by the hippocampus's own recollection signal (B* fire), not by the slept store's
response. Closest in-house kill to watch: KILL-A.

## Probe (`brain/experiments/rho_reply_probe.py`, new arm SWITCH; the 12 B* homes s200-211, W 3090)
SWITCH: B* recall on every question; when B* fires, that turn is spoken with the slept synapses OFF (read + reply), the
fetched episode reinstated; when it does not fire, the turn is spoken as today (slept synapses ON, native recall).
The conversation (state) is carried as usual. Arms: INTACT, SWITCH (RHO, RHOA0, RHOA0F banked from the 12-04 run).
Scores (n4 battery, pooled over 12 lives): content, listener voice on told items, open intrusions, never-told false answers,
abstentions; per-turn route log (fires).
- ENGAGEMENT: SWITCH routes >= 1 turn per life to the pretrained speaker on >= 10 / 12 lives, else UNDEFINED.
- LEAD (all): listener >= INTACT + 6 pooled; content >= INTACT - 6 pooled; open intrusions <= INTACT - 10; never-told false
  <= INTACT; abstentions <= INTACT + 3; >= 8 / 12 lives with listener >= INTACT.
- KILL (any): content <= INTACT - 15 pooled; abstentions >= INTACT + 10.
- Anything else: report only. A LEAD leads to a `Brain(speaker_switch=...)` switch (default None) with its own prereg,
  six fresh seeds (lived conversation + whole-transcript read), a lesion, a skeptic, then a weekly transcript.
