# Recollection boundary: a B* fire starts a new event for that reply (EXPLORE prereg, 12-04, before code or data)

Defect: told questions are answered in the user's voice ("My cat is called Pixel"), from the slept synapses. The frozen
(pretrained) speaker with the B*-fetched episode answers in the listener voice, but only from a fresh state
(`2026-12-04-speaker-switch-prereg.md` KILL: routed turns right 15 / 74 with the conversation carried vs 37 / 74 fresh; the
carried conversation outweighs the reinstated episode, and its own abstentions cascade on 3 lives).
Record check (12-04): no recollection-triggered state boundary in brain/; nearest is the fresh-state refusal probe
(8788c7cf0, diagnostic, K-P refusal lock in a running conversation). Lever count on the carry-over defect: 1 (this).
Prerequisites: a self/other tag is MISSING (PREREQUISITES.md); this does not supply one. It routes the told-question reply to a
speaker that already answers in the listener voice when the episode dominates its state. Expected: content and voice
both move on told questions; open-question intrusions (from the slept synapses, open turns never fire B*) do not.

## Mechanism (probe arm BOUNDARY in `brain/experiments/rho_reply_probe.py`; no Brain switch until a LEAD)
When B* fires on a question (rho >= 0.873, the 12-04 bar, no refit), the hippocampus's recollection opens a new event for
THAT reply: the reply is spoken from the birth state with the fetched episode reinstated (native gain) and the slept
synapses off, with no recent-reply history; the exchange (question + that reply) is then read into the CARRIED conversation
state by the live (slept-on) cortex, as any turn is. Turns where B* does not fire: as today (slept on, native recall,
carried state). Nothing stored changes (not a perspective lever).
Closest prior: event segmentation theory (Zacks et al. 2007; Baldassano et al. 2017: hippocampal reinstatement at event
boundaries); the temporal context model's retrieved-context reinstatement (Howard & Kahana 2002), here with full
replacement (beta = 1) for the reply only; complementary learning systems (recent, hippocampus-dependent recall routes
through the hippocampal trace, not the slow store). New: the boundary is triggered by the brain's own trace-dependence
signal (B*), and only the recollected reply is spoken in the new event; the conversation continues in the old one.

## EXPLORE (the 12 B* homes s200-211, W 3090, arms INTACT + BOUNDARY; ~1 GPU-h)
Bars set AFTER a labelled post-hoc splice on banked data (INTACT rows with the routed turns replaced by the banked fresh
RHOA0F replies: content 78 vs 69, listener 35 vs 20, abstentions 0; `brain/experiments/results/switch/virtual_boundary.py`, ignores
downstream effects). Scores pooled over 12 lives, the same reader fields as the switch read.
- ENGAGEMENT: >= 1 boundary turn on >= 10 / 12 lives, else UNDEFINED.
- LEAD (all): listener >= INTACT + 8; content >= INTACT; abstentions <= INTACT + 3; never-told false <= INTACT; open
  intrusions <= INTACT + 2; >= 8 / 12 lives with listener >= INTACT.
- KILL (any): content <= INTACT - 6; listener <= INTACT + 2; abstentions >= INTACT + 6.
- Anything else: report only.
A LEAD leads to: a `Brain(recollection_boundary=None)` switch (default None = byte-identical) with its own prereg; six
fresh seeds (42/43/44/100/101/102) of lived conversation with a whole-transcript read (not only the battery); a lesion
(boundary off must change the reply); a skeptic; then the weekly transcript and a default flip only if both agree.

## Amendment S (12-04, after the BOUNDARY read, before any sham data): a sham boundary control
Arm BSHAM: identical to BOUNDARY (same B* fire, same fresh state, slept off, same re-commit) but NO episode is reinstated
for the boundary reply. If the episode carries the gain, BSHAM loses the told content on boundary turns: pre-stated
reading: EPISODE-CARRIES if BSHAM content <= BOUNDARY - 8 pooled and routed-turn right answers (turns.py `ok`) BSHAM <=
BOUNDARY / 2; SHAM-EXPLAINS if BSHAM content >= BOUNDARY - 3 (the gain would then be the fresh state + B* gating, not the
recalled episode). Anything between: report.

## Results: BOUNDARY (12-04, W 3090, host dant123-wk in each file; `brain/experiments/results/boundary/`)
Pre-stated read (`read.py`): ENGAGEMENT 12 / 12 (74 boundary turns, = the RHO arm's fires). Pooled INTACT vs BOUNDARY: content
69 vs 75; listener on told 20 vs 39; open intrusions 30 vs 29; never-told false 26 vs 22; abstentions 0 vs 0; lives with
listener >= INTACT 11 / 12. **OUTCOME: LEAD by the pre-stated lines** (bars set after the post-hoc splice 78 / 35, so the
pass partly re-confirms the splice; one run per life; deterministic: INTACT = banked rows 20 / 20).
Turn level (`turns.py`, post-hoc): routed turns right (content in the listener's frame, `ok`) INTACT 25, RHO 28, BOUNDARY 40,
fresh RHOA0F 37; 27 gains, 12 losses.
Fresh skeptics (sonnet x3, 12-04): plumbing SURVIVES (state swap inside hear before `active = self.state`, slept off through
read, reply and inner commit, re-commit slept on into the saved state; no label use; no recall outside hear). Attribution
PARTLY and whole-transcript PARTLY, folded in:
- Matched control is RHO (B* recall, no boundary: 68 / 23): BOUNDARY adds content +7, listener +16; listener >= RHO 10 / 12.
- Narrow: 14 of the +16 listener are two items (sister 1 -> 9, volvo 6 -> 12); 13 of 21 listener gains are the same content
  with the pronoun flipped. The cat stays "My cat is called Pixel" (listener 2 / 12 in every arm).
- REGRESSION, own name: "What's your name?" right (Nova) INTACT 7 / 12, RHO 3 / 12, BOUNDARY 2 / 12 ("My name is Alex /
  Pixel / David"): the birth state does not hold the slept identity; B* fires on the permanent self episode on 12 / 12.
- Whole conversations by eye: better 3 (s202, s207, s208), worse 2 (s201, s210), same 7. Non-routed turns changed 66 / 166
  (37 before any fire: the B* recall itself, as in RHO); judged a wash (about 6 better, 8 worse); told-fact intrusions into
  unrelated answers unchanged.
- Controls a confirm needs: the sham (Amendment S, running), a wrong-episode arm, per-item reporting with an own-name
  no-worse bar, held-out items on the six seeds, whole-transcript read.

## Results: Amendment S sham (12-04, W 3090; `brain/experiments/results/boundary/sham/`)
BSHAM (same fires 74, same fresh state and re-commit, NO episode): pooled content 24 vs BOUNDARY 75, listener 7 vs 39,
open intrusions 29 vs 29, never-told false 23 vs 22, abstentions 1 vs 0; routed turns right 0 vs 40.
**Pre-stated reading: EPISODE-CARRIES** (content <= BOUNDARY - 8 and routed right <= BOUNDARY / 2): the recalled episode, not
the fresh state or the gating, carries the answers.
Routed-turn failures of BOUNDARY (74): 40 right; 12 wrong episode fetched (all H: own name on 10 lives, cat on 2: B* picks
"User: My cat is called Pixel." for "What's your name?" -> "My name is Pixel."); 17 right episode but wrong answer (mostly
the cat in the user's voice, "My cat is called Pixel."); 5 false fires on never-told / near-dup rows ("You had soup.").
POST-HOC guard (labelled; chosen after seeing the data; `guard_est.py`, a splice that ignores downstream effects): no
boundary when the strength-weighted winner (today's competition, all episodes) is a permanent identity episode (CLS reading:
a question the consolidated self-knowledge already owns is answered by the slow path). 18 guarded turns (own name on 11
lives, sister 4, cat 3). Splice estimate: content 79, listener 37, own name right 6 / 12 (INTACT 69 / 20 / 7; BOUNDARY
75 / 39 / 2). It is a hypothesis for the confirm, not a result.
STATUS: EXPLORE LEAD, narrow (two items carry most of the voice gain; the frozen speaker still echoes the cat in the user's
voice). NEXT: a Brain switch (B* recall + boundary + the guard) with its own prereg, six seeds 42/43/44/100/101/102 (the rho6
homes), per-item and own-name bars, a lesion, a whole-transcript read, a skeptic; the weekly transcript if it holds.
