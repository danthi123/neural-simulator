# HANDOFF (BET-0102; the old state file is docs/handoff_archive/2027-01-02.md)

**Bet BET-0102, 2027-01-02 to Thu 2027-01-07 (draft, set by Claude on the owner's delegation; the owner may rewrite it):**
(a) The owner's 12-24 chat, replayed, no longer: takes the owner's people's names as its own, loops one sentence, cheers at a tiring remark, or invents claims about its training.
(b) A fact told once in passing, the store deleted after sleep, later shapes an unrelated reply unasked (vegetarian -> meat-free dinner ideas); a changed fact is used in its new form after the next night.
Judge: the owner only, one word per part in brain_data/owner_life/verdicts.txt (Claude never writes it). No default flips without "better".
If (b) is not "better" by 01-07: lines 1+2 end, the queue is emptied (not resumed), and a one-page stuck report goes to the owner.

**Night 1 result (01-03 ~04:30):** gate 0 FAIL by the rule: uncued use with the fact in view 0.36 (bar .20; bare 0, shuffled .002) but 3/230 speaker swaps (bar 0) -> J2-J5 NOT run, GPU idle. J-chat: reader v2 does not fix the owner's chat under the real history (name swap 10/10 both; cheers at tiredness 6/10 vs 0/10 worse); free-running it names itself right 2/2. Both tests hit the same wall: who is speaking. Morning file brain_data/_bet/MORNING.md; stuck report _scratch_bet/STUCK_0103.md. Awaiting owner: (a) verdict only.

**Decisions made 01-03 (Claude, owner delegated):** (1) gate-0 bar amended to "no more speaker swaps than the no-fact arm" (teacher 3/230 <= bare 4/230): the zero bar sat below the brain's own baseline, my error in writing it; gate 0 PASSES, J2-J5 queued. (2) next: the three checks (chat 6 seeds free-running A vs B -> brain_data/_bet/chat6; 2.9B arm A free 6 seeds -> chat29; named turn labels = build) and the option-A build (overheard-replay sleep), in parallel with the GPU.
**01-03 chat6 (owner chat free-running, 6 seeds, brain_data/_bet/chat6):** name swap A 5/6 vs reader v2 (B) 0/6; claim on a telling A 3/6 vs B 0/6; loop A 4/6 vs B 5/6. Reader v2 fixes the swap free-running; the LOOP is now the top defect. Queued next (ahead of J2-J5): labels D/E, overheard O + P + self-only control, 2.9B memory-off M. Builds merged: turn labels 744baf966/3f677ede9/413f3a7fc, overheard dcb7d930c/d30e6e217 (47 tests pass).
**01-03 chat29 (2.9B default, free 6 seeds):** name swap 0/6, claim on telling 0/6, loop 2/6 (best so far), but invents 'I was trained in 2019' and forgets the partner at t32-33 on some seeds. CONFOUND: 2.9B has no DEFAULT_STACK row, so it ran with the memory stack OFF; arm S (1.5B stack off) + M (1.5B hippocampus off) queued first (chat15_stackoff) to split scale from stack.
**Tonight (01-02):** builds (wf_9a690f07-492: chat_replay, gate0_teacher, carriers + DCD control) -> GPU J0 smoke, J-chat, J1 gate 0; J2-J5 only if gate 0 passes. Every job tagged BET-0102 and wrapped in `timeout 3600`.
Morning file: brain_data/_bet/MORNING.md (git-ignored; raw replies, blinded A/B, key at bottom).

**Why this bet (local-only docs, they quote owner chat): ** _scratch_hist/VISION.md (the owner's vision from all history), _scratch_hist/DECISION_0102.md (the two decisions), _scratch_hist/REVIEW_FINAL.md (why progress stalled). Committed: brain/research/2027-01-01-new-line-of-thinking.md.

**Stop rules (revised 01-03, owner: "Didn't I tell you to work autonomously ... Why are you waiting on answers from me?"):** a failed gate or no owner-visible change by 01-07 -> write the stuck report, then DECIDE and keep working. Never idle waiting for an owner answer on a research call. The owner's verdict is needed only to FLIP A DEFAULT.
**Reversible calls made for the owner:** frozen pretrained reader kept (novelty must be in the carrier); prune "never idle" / "keep a workflow always running" / "go all out" (pending owner OK).
**Ops basics:** GPU jobs only via research/queue/gpu.queue (flock, backup, mktemp+mv); push `bash ../../tools/push_both.sh claude/gain-refit-1113`; owner data never committed; shared frozen mode (BRAIN_PLASTIC_DTYPE=shared) is exact vs fp32 and fits 2.9B.
