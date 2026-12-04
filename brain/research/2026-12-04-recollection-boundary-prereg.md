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
