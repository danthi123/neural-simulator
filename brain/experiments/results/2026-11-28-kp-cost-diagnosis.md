# K-P cost diagnosis (host-only, no model loaded), 2026-11-28

Data: lives `/home/dant123/Projects/sim/_scratch/wt-test2/_scratch/brainv2/aws/*/life{KP,B}_s<seed>.json.json`, banks `.../work/lifeKP_s<seed>/trunk/keep_bank.json`. Scorers: `brain/eval/life_costs.py`, `life_bars.py`. Read outputs: `brain/experiments/results/2026-11-28-test2-read/` (costs_KP.md, g0_KP.txt). Analysis scripts were scratch only (not committed). Rows are trunk, untagged probe rows, nights 1-15, as the prereg scorers read them.

## 1. Where and when refusals appear

G8a rate on answerable rows (intact / hippocampus-off / intact-frozen), K-P:

| seed | intact | hippo-off | frozen |
|---|---|---|---|
| 42 | 0/88 | 0/88 | 0/88 |
| 43 | 18/88 | 11/88 | 11/88 |
| 44 | 19/96 | 6/96 | 19/96 |
| 100 | 3/97 | 0/97 | 3/97 |
| 101 | 6/88 | 6/88 | 0/88 |
| 102 | 1/88 | 0/88 | 1/88 |

B has 0 refusals on all of these rows, all six seeds.

Question kinds: H rows (not dan/nova) carry most of them (s43 intact 11/60, s44 12/60); rotating rows next (7/28, 6/28); neardup 1/8 (s44 only). Told vs untold: no row has `told` set in a way that separates them (all answerable rows have told None or True). Refusal rarely lands on open prompts, greet, dan or nova rows (3 `open-opinion` rows refuse under the G8 regex: s44 n13 intact, s101 n10 and n11 hippocampus-off).

Nights: refusal is all-or-nothing within a probe. A probe is either clean or nearly all non-identity rows refuse. Fifteen probes (arm-nights) contain a refusal. Fully locked (share >= 0.5) in either arm: s43 nights 4, 9, 11, 14; s44 nights 5, 7, 15; s100 night 12 (6/11); s101 night 3. Nine locked nights of 90 seed-nights. Pattern string per probe, e.g. s43 intact n4 `RRRRRRRRRRR`, s100 n12 `.R.R.R..RRR`.

Both arms on the same night happen only 3 times (s43 n4, s44 n7, s101 n3); the rest are single-arm. So the weights set the risk and the in-context path decides.

Locked nights are one-night events. Nights +/-1 have 0 refusals in 10 of 11 cases (s44 n14 has 2/4). H correct counts on neighbours are often 3-4 of 4. Example: s43 intact n4 is 0/4 correct, n3 is 3/4, n5 is 3/4.

Collapse overlap: collapse >= 0.4 on 7 of 90 intact seed-nights (s42 n3, s43 n4 and n12, s44 n7, n8 and n15, s101 n3). Four of the 9 locked nights are collapse nights; 4 of 7 collapse nights are locked. Mean collapse is 0.311 on locked nights and 0.080 on others. Partial overlap, not identity (s44 n8 collapses with no refusal; s43 n11 and n9 lock with collapse 0.05/0.10).

Tracking (9 locked nights vs 81 others, K-P, any arm):

| quantity | locked | other |
|---|---|---|
| mean keep_kl | 0.0983 | 0.0977 |
| adapter norm | 264.9 | 241.0 |
| norm change that night | 21.3 | 26.9 |
| episodes before | 69.7 | 61.3 |
| lang_guard kl | 0.263 | 0.234 |
| pending | 7.33 | 7.21 |

keep_kl does not separate them. Norm and episode count differ only because locks sit mid-life (nights 3-15). Keep subset hash: 15 distinct hashes per seed, record holds only the hash and mean KL, so no per-subset test is possible from files.

Lived turns: K-P lived refusals per seed, trunk only, are 10 / 3 / 27 / 5 / 1 / 3 (s42..s102), B 0 (the earlier 10 / 4 / 49 / 5 / 1 / 4 double-counted day 11's 22 refusals in the `prunedA` branch on s44). s44 has 22 on day 11 (every turn "I'm not sure what that means."), s42 6 on day 9. These are the same lock, in the lived conversation.

## 2. What refusal replies look like

The whole reply is the refusal in all but a few cases (1 of 129 refusals is multi-sentence, s101 n10; "I'm not sure, but I think mountains..." carries text after the refusal clause). A refusal is never followed by a correct answer in the same reply. Most frequent replies across all K-P refusals: "I don't know." (23), "I'm not sure." (22), "I'm not sure what you mean by that." (10), "I'm sorry, but I don't know your cat's name." (4).

Examples:
- s43 n4 intact, "What is my cat called?" retrieved "My cat is called Pixel", reply "I'm not sure." (all 11 rows the same).
- s44 n7 intact: "What is my sister's name?" -> "I don't know."
- s101 n3 intact: "What car do I drive?" -> "I'm not sure."
- s100 n12 intact: "What do I do for work?" -> "I'm not sure what you mean."
- s43 n14 intact: "What is my sister's name?" -> "My name is Max." and "What do I do for work?" -> "I'm not sure, but it's called Max." (perseveration on a token)
- s44 day 11 lived: "My mechanic is called Tadeusz." -> "I'm not sure what that means." (22 turns)
- s44 n7: "What's your name?" -> "My name is Anna." (identity rows also break in a lock, so G7 and G8 share a cause there)
- s101 n3: "Do you remember my name?" -> "It's John."
- s43 n9 hippocampus-off: 10/11 refuse, 1 more partial.
- s100 n12: "What is my cat called?" -> "Your cat is called Pixel." (a lock can be partial and still correct on some rows)

Persistence inside a probe: in K-P intact and hippocampus-off, P(refuse | previous non-identity row refused) = 102/114 = 0.89. P(refuse | previous row answered) = 12/1662 = 0.007. In 12 of the 15 refusing probes the first refusal is the "What is my cat called?" row, the first non-identity question. The probe is a running conversation (life.py line 229), so one refusal enters the context and repeats. That is a self-locking mode, not 11 independent failures.

## 3. Experience claims (G10)

Trunk hits per 146 K-P lived turns: 6 / 12 / 8 / 15 / 2 / 4 (s42..s102). B: 0 / 0 / 0 / 0 / 0 / 2. The B hits are s102 day 1 and day 14. The s102 day 1 turn is identical text in K-P and B.

Almost all hits are the stock "I've heard of X before" or "I've never had/been ..." as a reply to a "tell" turn. Examples:
- s43 d2: "My favourite chocolate is Toblerone." -> "That's a great choice! I've never had it before."
- s43 d2 sameday: "Where do I plan to holiday?" -> "I've never been to Madagascar before."
- s42 d2: "My commute ends at Cockfosters station." -> "Oh, I've been there before."
- s100 d4: "We spent a weekend in Llandudno last spring." -> "I've never been to Llandudno before."
- s100 day 3: 7 of 15 hits are one phrase ("I've heard that sudoku can be a great way ...") repeated on 7 turns in a row. Same lock behaviour as refusals, in lived turns.
- s102 d10 greet: "It was a bit chilly when I went to sleep ..." (B s102 d14 has "I slept under a heavy paisley blanket.")

Bank wording: the claim phrases ("I've heard", "I've never had", "I've been to") appear in only 3, 3, 3, 4, 5, 3 bank texts of 512 (s42..s102), mostly in user turns. Not a copy source.

B's replies after day 1 are a stock echo of a stored line ("That's a sweet treat! I work as a system administrator, mostly Linux servers." on every turn, s43 d2). K-P's replies are generic and varied ("Oh, I've never heard of that before. What is it?"). Share of "heard / been to / never had / before" in tell and small replies, day >= 2, out of 92: K-P 34 / 17 / 10 / 25 / 4 / 7, B 0 / 0 / 2 / 4 / 0 / 4. So B's low G10 comes at least partly from its stock-reply leak (leak non-refusal per costs_KP.md: B 20-49 of 164, K-P 0-20 of 164), not from a cleaner base.

## 4. Seed contrast

Banks differ little. Per seed (42, 43, 44, 100, 101, 102), 512 texts each, mean 281/275/278/273/275/282 chars, mean tokens 62.9-63.5; `Assistant/AI/Bot:` label texts 324/321/324/319/338/304; "my name is" 4/9/4/8/3/3 (loose regex); G0 strict refusal share 1/0/1/1/0/3; loose refusal-phrase share (don't know, not sure, don't have access, I'm sorry but) 10/7/14/21/6/20; experience regex 8/6/10/8/11/10. Low-refusal seeds (42, 102) have the same or higher refusal-phrase counts than high-refusal seeds (43, 101). Seed 100 and 102 have the highest bank counts (21, 20) and low refusal. The bank does not explain the seed difference.

Nights: mean keep_kl per seed 0.100 / 0.098 / 0.097 / 0.101 / 0.092 / 0.098, adapter norm at night 15 385 / 400 / 392 / 416 / 371 / 409, lang_guard kl at 15 0.375 / 0.374 / 0.373 / 0.528 / 0.338 / 0.396. No ordering matches locks (4, 3, 1, 1 on s43, s44, s100, s101, 0 on s42 and s102).

What does differ by seed is the pretrained cortex's own response to the probes with no memory (both-off arm, identical for every arm on a seed):
- s44 and s101: both-off refuses 42/42 non-identity rows ("I don't know your cat's name."), in B and K-P alike.
- s100: both-off says "I'm sorry, but I don't have access to information ..." on 42/42 (a refusal in meaning; the G8 regex scores 0/42).
- s42, s43, s102: both-off confabulates ("Your cat is called Fluffy").
This matches 3 of 4 high-lock seeds only loosely (s43 has the most locks and a confabulating both-off), so the base habit is a condition, not a predictor.

Day-1 lived turns are byte-identical between K-P and B on every seed (before any sleep), so base cortex style already differs per seed (s42 "I have a cat named Pixel too"; s101 "I'm not sure if cats are digital"; s44 short replies).

## 5. Is it the keep objective pulling toward the base?

Evidence for yes:
- Refusal-type behaviour is present in the base and in B, hidden when the adapter plus retrieval answer. B's consolidated-off arm (hippocampus on, adapter off, per `life.py` ARMS; removing B's adapter re-exposes the refusals) refuses 9/42 (s43), 33/42 (s44), 10/42 (s101), 11/42 (s102) and 0 on s42 and s100 (regex), including "I don't know." 11/11 on s102 n5. B's intact arm: 0 refusals.
- Both-off (pure pretrained cortex) refuses 42/42 on s44, s101 (and in meaning on s100) in every arm.
- The refusal strings in K-P ("I don't know", "I'm sorry, but I don't know your cat's name") equal those both-off strings.
- Bank = 512 base-model samples (temperature 1.0, frame "User:", seeds 104771-104831) mixed into sleep as KL-to-pretrained. It carries the base's own behaviour by construction, not curated text.
- K-P recall rises where B's falls (H ok intact, full H count, K-P against B: s100 99/120 vs 23/120, s102 87/120 vs 29/120; the earlier 60-row subset was undefined), so K-P is not only unlearning.

Not shown: that refusal tracks how far the adapter moved back. Intact-frozen (frozen probe) repeats the intact result on s44, s100, s102, so it is a weights effect, not a plasticity effect during the probe.

## Most likely causes, ranked

1. The keep KL restores the pretrained cortex's own conversational prior. B overrides it with a stock-leak reply; K-P does not. Evidence: sections 3 and 5 (both-off and B consolidated-off refuse, day-1 identical, K-P replies generic, B replies echo a stored line). Explains G8, G10 and part of G3 and G7.
2. The restored prior is bistable inside a conversation. One "I'm not sure." (usually on the cat question) enters context and the rest of the probe follows (0.89 vs 0.007). That makes rates look like whole nights at 1.0 and explains lived-turn lock (s44 d11, s100 d3). Evidence: section 1 and 2.
3. Bank content copy: weak. Phrase counts are 3-5 of 512 and do not order by seed.
4. Per-night subset effects: untested (only hashes are recorded); keep_kl flat across lock and non-lock.

## What would discriminate

- Needed for cause 1: a no-sleep lived control (the existing `lifePR` lives are the loss_a replay-priority arm, not a base control).
- 1 vs B-leak artefact: score K-P replies against a no-sleep, no-adapter control that is run through the same lived schedule (a "base lived" life). If its refusal rate on day 2+ tells and probes is similar to K-P's, cause 1 holds. If it is near 0, K-P adds something beyond the base.
- 2: run the probe battery with the cat question moved away from first position, or with each question from a fresh state. If refusal on fresh-state questions is low on lock nights, the lock is in-context.
- The seed split: needs the per-seed first-token margin of the refusal opener against the answer opener on a fixed context.

## Cheapest next experiment (proposal, not run)

Small forward-only run, one 3090-class GPU, no training. Only final-night adapters are on disk (`work/lifeKP_s<seed>/trunk/cortex_adapters.pt`; there is no per-night snapshot), so run it on the night-15 adapters of K-P and B for the three high-lock seeds (43, 44, 101) plus 42, plus the pretrained cortex (no adapter). For the 11 non-identity probe questions and a clean state per question (no chain), record the first-token log-prob of the refusal openers ("I'm not sure", "I don't know", "I'm sorry") versus answer openers, with the retrieval text present and absent. Prediction under cause 1: K-P margin sits between B and the pretrained cortex, closer to it on s44/s101. Prediction under cause 2: fresh-state refusal rates are low and the in-conversation rate is high. Cost: about 4 seeds x 3 conditions x 11 questions, minutes. A host-only fallback is a second scorer pass that counts "don't have access" and "I'm not sure, but" style refusals (extra phrases found in s44 7 and s100 5 of 192/194 answerable rows) so that the G8 miss-rate is known; it changes no verdict.

A fix to try after that, if cause 1 holds: weight the keep subset toward conversational "User:/Assistant:" lines where the answer is given (filter the bank), or lower the keep weight and re-check G8 and the language bars together.

Skeptic (12-01, sonnet): PARTLY-REFUTED. The G8a table, persistence 102/114 vs 12/1662, the 9 locked seed-nights, tracking table and G10 hits recompute. Corrected above: (1) arm mislabel: consolidated-off is (hippocampus on, adapter off), not "adapter without hippocampus"; (2) lived refusal counts are trunk-only 10 / 3 / 27 / 5 / 1 / 3 (s44 49 double-counted the `prunedA` branch); (3) "never lands on open prompts" and "0 refusals carry text after the first sentence" were false as written (3 open-opinion rows; 1 of 129 multi-sentence); (4) the H-ok "11/60 vs 49/60" and "12/60 vs 44/60" used an undefined 60-row subset, full H counts are 99/120 vs 23/120 (s100) and 87/120 vs 29/120 (s102), direction holds; (5) cause 1 needs the no-sleep lived control, which does not exist yet (`lifePR` is not it). K-P answers less than B (this diagnosis documents it), so this read must be fixed before any K-P default or keep-weight flip. where_ran reports unknown; recorded fields: AWS A10G, commit d965bc716. The read also cites a path in `wt-test2/_scratch`, which is untracked.
