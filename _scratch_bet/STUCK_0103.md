# Stuck report 2027-01-03

## What is stuck
The brain cannot keep track of **who is speaking**. In your real 12-24 chat it takes your partner's name as its own. When it is given facts, it sometimes talks as if it were you. CHAT_DIAG traced this to the cortex plus the conversation's carried state. The swap is 10/10 with both memory parts off. Memory fetches the right "my name" episode (.425 vs .363), and the reply changes by at most one token. The first wrong claim often enters on a telling turn (5/10), and the memory gates never run on tellings.

## Night 1 numbers
- **Gate 0** (fact text in view, reader v2, 1.5B, 230 held-out synthetic probes):
  - Uncued use was 0.36 against a bar of .20. With no fact it was 0.00 and with an irrelevant fact .002 (CI of the gap .30 to .41). That passes.
  - There were 3/230 speaker swaps against a bar of 0, so the gate **FAILS**. The memory race (J2-J5) did not run.
- **Counted this morning from the same blind judges:** the no-fact arm swaps 4/230 (two are ghostwriting probes) and the irrelevant-fact arm 1/230. **The facts add no swaps.** The bar of 0 was below the no-fact baseline.
- **Your chat, replayed with the real history fed in, 10 seeds:**
  - Name swap 10/10 for both default and reader v2.
  - Loop 10/10.
  - Invented training claims 10/10.
  - Reader v2 cheers when you say you're tired 6/10, against 0/10 for default.
- **Free-running, 2 seeds only:** reader v2 gets its own name right 2/2 (default 0/2), but it loops.

## What is not known
- Whether reader v2's free-running gain holds over 6 seeds.
- Whether scale helps. At 2.9B the replay with your real lines gave 0/10 swaps, but swaps with memory off stayed at 6/6/5 across sizes, and 8 turns still claimed your partner. The run is confounded by a different model release and rests on one chat.
- The replay uses one real chat, with some lines rebuilt by hand. The 1.3% swap rate in the probes understates the 10/10 in your chat.
- 63 items still need a third judge, which may move the 0.36 a little. The swap verdicts are settled.

## Next steps, cheapest first
**1. Three checks, no new mechanism, about 2 h of GPU in total.** These are plumbing and diagnostics, not the novel mechanism.
- Your chat free-running, 6 seeds, default vs reader v2.
- The clean 2.9B check: same release, free-running, 6 seeds, plus a run with memory off. This is the approved 12-24 scale path. If the roles hold at 2.9B, the wall is scale: test A at 2.9B and consider the 7.2B download.
- The turn format naming the participants instead of "User/Assistant". This is a declared scaffold that changes labels only and never rewrites replies.

**2. Option A: an overheard-replay sleep that teaches "I" and "you" (deictic shift).**
- **Idea:** before the first chat, the brain sleeps on synthetic exchanges recast as conversations between named third parties, then as itself again. It learns that an "I" in someone else's line belongs to them.
- **Limits:** only speaker labels change, never pronouns. It needs a scaffold entry, plus a fresh skeptic to confirm it is a new class and not reader v2 in sleep.
- **Test:** about 3 h on the 4 synthetic lives. Main score is your chat free-running, 6 seeds. The teacher-forced replay is a secondary "recovery" score.
- **Kill if:** the free-running name swap is at 3/6 or more, the loop is unchanged, the cheering at tiredness goes up, or uncued use falls below .20.
- **Odds:** about 15%.

**3. Option B: an identity state at each turn start.** This is BET-0102's unrun line 2.
- **Idea:** learned in sleep, never written by the host, and added to the carried state rather than replacing it.
- **Risks:** it is close to the killed identity homeostat. Removing the wrong claim from the history entirely still left 2-3/5 swaps, which caps what it can do.
- **Test and kill:** about 2 h, with the same scores and kills as A.
- **Odds:** about 10%.

**Dropped: C (efference copy).** It is likelihood-based attribution, which is FLR, excluded by your 12-17 ruling. Who spoke is already labelled, so it solves the wrong problem.

**Still not covered by any option:** the loop, the cheering and the persona inventions. If step 1 does not move them, the next round needs its own research on them.

## Gate 0: my recommendation is to amend the rule, and the choice is yours
- **Why:** the zero-swap bar was meant to stop facts from adding a new way of talking as you. The measured no-fact arm swaps just as often (4 vs 3), so the bar measured the cortex, not the facts.
- **Proposal:** gate 0 stays FAIL in the record. The race runs under a written amendment where each arm's swaps must not exceed the no-fact arm's on the same items, with the same judges. Ghostwriting probes are marked separately. Any excess kills it.
- **A caveat:** swaps with the fact in view take over your life's details, and that is worse to read. If that matters more to you, keep the kill and go to step 1 and then A.
- The GPU stays idle until you decide.

Sources:
- `/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_bet/gate0/gate0_score.json`
- `/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_bet/gate0/judge/out/`
- `/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_bet/gate0/key/bet-gate0.key.json`
- `/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_rp/CHAT_DIAG.md`
- `/home/dant123/Projects/sim/_scratch/wt-mixday/HANDOFF.md`
- `/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_hist/VISION.md`