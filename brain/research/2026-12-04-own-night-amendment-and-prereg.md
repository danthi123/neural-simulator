# OWN-NIGHT: sleep rehearsal of the brain's own listener-voice answers. Perspective amendment + prereg (12-04, before code or data)

Design: 12-04 listener-rehearsal workflow (sonnet record check, 3 opus proposals, opus judge; `_scratch/listener_rehearsal_wf.md`).
Why: the slept adapters carry the told content and the user voice (`2026-12-04-wrong-fetch-test.md`: no recall at all keeps
content 68 vs 69; adapters off 9 / 96); the pretrained speaker with the right episode reinstated answers in the listener voice
("You drive a red Volvo."), with 0 intrusions and 3 never-told inventions vs 30 and 26 (`2026-12-04-bstar-confirm-prereg.md`
reply-level RHOA0F). Sleep today replays the raw telling, so the adapters learn to say the told sentence in the user's voice.

## 1. Perspective amendment (stop line `2026-11-27-voice-store-amendment.md` section 5; needs a FRESH skeptic APPROVE)
- OWN-NIGHT is perspective lever 6 (replay own listener-voice exchanges, reply-masked; `2026-11-27-voice-what-sleep-stores-
  DESIGN.md`). Lever 6 never ran (UNDEFINED-by-floor: listener-correct lived exchanges 6 / 1 / 4 vs the floor of 8), so it
  is unconsumed and the no-lever-7 line has not bound.
- New here: the SOURCE and the FILTER. Source: exchanges the frozen speaker produces AT NIGHT with the right episode
  reinstated (not lived replies, which failed the floor). Filter: the frozen cortex's own likelihood contrasts replace the
  blind hand-read (no "You/Your" rule, no test scorer).
- Counting: a Stage 1 that RUNS consumes lever 6 whatever it returns; the no-lever-7 line then binds at 1.5B.
- Closest prior: context distillation (Snell et al. 2022), STaR / ReST (self-generated targets kept if correct),
  self-distillation for knowledge injection; in-house qkey / store_answers (stored own answers from the slept-on day; bled
  siblings) and the RVT Stage A target test. New: night-time generation by the pretrained speaker under oracle-free
  reinstatement of the episode being consolidated (the night replays episode i, so episode i is the reinstated one: no
  selection problem at night), filtered by the cortex's own contrasts.

## 2. Mechanism (switch `Brain(sleep_own_night=None|"beside"|"instead")`, default None = byte-identical)
For each told (non-permanent, "User: " heard) episode of the night, with the adapters off, from the birth state, own RNG fork:
1. Cue: the cortex reads the episode text + "\n\nUser:" (its role frame; declared scaffold) and samples M = 8 questions to the
   end of the turn; fallback, only if fewer than the floor survive: the declared SELFQ_PROMPT.
2. Answer: greedy, with the episode reinstated (`Hippocampus.reinstate`, native gain).
3. Keep a cue only if all hold (likelihoods per token, frozen cortex): S1 = lp(a | episode) - max(lp(a | sibling episode),
   lp(a | no episode)) > 0; S2 = lp(telling tail | a) - lp(telling tail) > 0 (the answer points back to the telling);
   S3 = lp(a in the Assistant role) - lp(a in the User role) > 0; and the read-only `scores()` ranks the episode first for
   the cue. At most 2 kept per episode, replayed at half the episode's strength; siblings (episodes ranking each other in
   their top 2) contribute one episode per night.
4. Replay: kept exchanges as reply-masked items (the existing masked-CE path of `brain/sleep.py`, onset = reply start).
   "beside": tellings kept; "instead": tellings replaced by their kept exchanges (episodes with none kept keep the telling).
   The K-P keep bank and the KL guard are unchanged.

## 3. EXPLORE (timebox 2 days)
- Stage 0a (0.1B CPU): switch off byte-identical (losses, adapter bytes, meta) over two nights; mask starts at the reply.
- Stage 0b (1.5B generation only, W 3090, the B day-4 homes s10-12): FLOOR: >= 8 kept exchanges per seed (else the SELFQ
  fallback; if that also fails: UNDEFINED-by-floor, nothing consumed). A blind hand-read of 30 kept exchanges is reported;
  our scorer's agreement is a diagnostic only.
- Stage 1 (AWS g5, 4-day lives from birth, night_trace config + `--sleep-own-night`): "beside" s10-12, "instead" s10-12,
  OFF s10 (must reproduce the banked B life). Read against the banked B lives (n4 battery, lived days, language guard):
  - LEAD ("beside", all): listener-voice right on told items >= B + 4 pooled and up on >= 2 of 3 seeds; open intrusions
    <= B - 3; n4 content >= B - 1; never-told inventions <= B + 1; lived day-4 echo (sentence matcher) within B +- 2;
    language-guard KL n4 <= 1.1 x B; hippocampus-off RIGHT-CUE >= B - 1 per seed.
  - KILL ("beside", any): n4 content <= B - 3 pooled; never-told inventions >= B + 3 (the qkey bleed); KL > 1.5 x B.
  - "instead": reported only.
- A LEAD leads to six seeds (42/43/44/100/101/102) with a lesion (adapters off must change the reply), a skeptic, a weekly
  transcript; a default flip only if the six seeds and the transcript agree.

## 4. Fresh skeptic (sonnet, 12-04): APPROVE-WITH-CHANGES (REJECT if changes 1-3 refused) — and a decision NOT to run now
Required changes (recorded for whoever reopens this): (1) state that OWN-NIGHT supersedes the 11-27 section 3 filter and
arms and abandons the lived-store test; add the overlap with CFR / lived_key (reply generated at night, KILLED) and qkey
(own answers; sibling bleed): the new part is only the filter; give the lever-count rationale for the 12-03 runs;
(2) add a SHAM arm (answers mismatched across episodes) and a no-filter arm (S1-S3 off), LEAD must beat both; (3) the bleed
KILL was unreachable (3 never-told rows per life): add >= 24 never-told probes and a wrong-item-key rate, run on the B lives
too; (4) engagement criterion, answer-rate clause, prerequisites paragraph (self/other tag MISSING: a fail is expected);
(5) specify sampling temperature, the "telling tail", the replay format, the floor's unit; declare the "\n\n" turn rule and
the SELFQ fallback; S3 selects listener voice that the LEAD then measures (circularity noted) and S1 is near-vacuous for a
greedy answer; (6) Stage 0b on the same host / precision / night states as Stage 1.
PROCEDURAL LAPSE (recorded): HFC (12-03, `2026-12-03-heard-frame-consolidation.md`) changed what sleep writes in order to
make "whose fact" part of the slow trace and ran at 1.5B (Step 1, Step 1') without a perspective amendment; RVT Stage A ran
under an amendment as report-only. By the spirit of the 11-27 stop line ("No perspective lever 7 at 1.5B"; reopen only after
the self/other tag prerequisite is met by a new method class or at a different scale), HFC was a perspective lever.
DECISION (Claude, owner-delegated 12-04): OWN-NIGHT is NOT built or run now; lever 6's slot is not spent on a third
perspective attempt in two days. Reopen only with the changes above and an owner-visible note. The next step is a
speaker-routing gate that stores nothing new (`2026-12-04-speaker-switch-prereg.md`).
