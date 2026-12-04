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

## Results (12-04, W 3090, host dant123-wk recorded in each file; `brain/experiments/results/switch/`)
Pre-stated read (`read.py`, no refit): ENGAGEMENT 12 / 12 lives (74 routed turns). Pooled INTACT vs SWITCH: content 69 vs
41; listener on told 20 vs 18; open intrusions 30 vs 29; never-told false 26 vs 20; abstentions 0 vs 19 (s210 10, s208 5,
s206 4); lives with listener >= INTACT 9 / 12. **OUTCOME: KILL** (content <= INTACT - 15; abstentions >= INTACT + 10).
INTACT reproduces the banked B* reply run (`results/bstar_reply`, same rows).
Post-hoc breakdown (`routed_breakdown.py`, labelled post-hoc): on the 74 routed turns (same fetched episode), right answers
are 15 with the conversation carried (SWITCH) vs 37 asked fresh (banked RHOA0F) vs 25 today (INTACT). In sequence the
pretrained speaker invents ("His name is Mr. Whiskers.", "You drive a 2018 Toyota Camry.") or abstains, and after its first
abstention it abstains on 12 of the next 17 routed turns (0 right). Open intrusions do not move: open turns are not routed
(B* fires 0 there) and the intrusions come from the slept synapses.
Verdict on the METHOD (routing by B* to the frozen speaker in a carried conversation): KILL. Root cause: with the conversation
held in the state, the episode reinstated at native gain no longer steers the frozen speaker (fresh state: 37 / 74; carried:
15 / 74); its own earlier replies (abstentions, inventions) condition the next ones. This is the carry-over defect from the
wrong-fetch and B* reply reads, now the binding prerequisite for any frozen-speaker route: the trace must outweigh the
conversation context, which nothing in the brain does today. The capability (told facts answered in the listener's voice)
stays open. Not consumed: the perspective lever count (nothing stored changed).
Fresh skeptics (sonnet x2, 12-04): plumbing lens SURVIVES (consolidated_on is set inside recall before `hear` reads it at
brain.py:711, so the routed turn's read, reply and commit run slept-off; restored after; INTACT = banked rows 20/20 on all
12 lives; the s210 abstentions are the frozen speaker's own output on fired turns). Interpretation lens PARTLY, folded in:
the abstention cascade sits on 3 lives (s206 / s208 / s210 hold 18 of 19 abstentions; 9 lives never abstain); before a
life's first abstention, routed turns are right 15 / 57 carried vs 28 / 57 fresh vs 17 / 57 INTACT (same fetched episode as
fresh on 73 / 74), so carrying the conversation costs about half the right answers even with no abstention; after it, 0 / 17.
INTACT is not "the episode at native gain": it is native recall (a recall on 58 / 74 of these turns) with the slept synapses
on. Inventions as a cause of the cascade: not testable from the rows (no per-turn invention flag). `tools/where_ran.py`
does not read the files' top-level `host` field (dant123-wk); host rests on that field.
