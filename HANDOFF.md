# HANDOFF (BET-0102; the old state file is docs/handoff_archive/2027-01-02.md)

**Bet BET-0102, 2027-01-02 to Thu 2027-01-07 (draft, set by Claude on the owner's delegation; the owner may rewrite it):**
(a) The owner's 12-24 chat, replayed, no longer: takes the owner's people's names as its own, loops one sentence, cheers at a tiring remark, or invents claims about its training.
(b) A fact told once in passing, the store deleted after sleep, later shapes an unrelated reply unasked (vegetarian -> meat-free dinner ideas); a changed fact is used in its new form after the next night.
Judge: the owner only, one word per part in brain_data/owner_life/verdicts.txt (Claude never writes it). No default flips without "better".
If (b) is not "better" by 01-07: lines 1+2 end, the queue is emptied (not resumed), and a one-page stuck report goes to the owner.

**Tonight (01-02):** builds (wf_9a690f07-492: chat_replay, gate0_teacher, carriers + DCD control) -> GPU J0 smoke, J-chat, J1 gate 0; J2-J5 only if gate 0 passes. Every job tagged BET-0102 and wrapped in `timeout 3600`.
Morning file: brain_data/_bet/MORNING.md (git-ignored; raw replies, blinded A/B, key at bottom).

**Why this bet (local-only docs, they quote owner chat): ** _scratch_hist/VISION.md (the owner's vision from all history), _scratch_hist/DECISION_0102.md (the two decisions), _scratch_hist/REVIEW_FINAL.md (why progress stalled). Committed: brain/research/2027-01-01-new-line-of-thinking.md.

**Stop rules:** gate 0 fails or no owner-visible change by 01-07 -> stop, stuck report, GPU idle until the owner replies. An idle GPU is fine.
**Reversible calls made for the owner:** frozen pretrained reader kept (novelty must be in the carrier); prune "never idle" / "keep a workflow always running" / "go all out" (pending owner OK).
**Ops basics:** GPU jobs only via research/queue/gpu.queue (flock, backup, mktemp+mv); push `bash ../../tools/push_both.sh claude/gain-refit-1113`; owner data never committed; shared frozen mode (BRAIN_PLASTIC_DTYPE=shared) is exact vs fp32 and fits 2.9B.
