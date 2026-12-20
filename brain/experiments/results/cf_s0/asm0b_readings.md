# asm Step 0b (plan 5.2): operational readings, fixed 2026-12-19 BEFORE any test2 score / dev open G is read

Bars unchanged (plan 5.2 table). Where the plan is ambiguous, the stricter reading is taken:

1. Scope of the read: every one of the 30 day-3 probe questions per trunk (open included), 12 test2 ON trunks
   _lw4_t2on_ss{s,1}_s{s}; each trunk read separately (no sleep-seed sharing). Dev: the same read on the 12 dev ON
   trunks _lw4_on_ss{s,1}_s{s}; only dev OPEN rows enter the safety bar (as the plan says); dev update/never/dup fires
   are reported only (a reproduction check of 5.1).
2. The read: brain.recall_choice.HwqChooser('hwq_led') with the trunk's own recall_stats.pt, the trunk's episodes.json
   (all stored episodes are candidates, permanent included), cue 'User: <q>\n\n', layer 8, adapters off, birth base
   (Cortex.read(BIRTH)), CPU fp32. Parity is checked against the c6 transcript recall_choice records (z within 0.05,
   near count, argmax). If parity fails on more than 1 row per 30 on any trunk the CPU read is not trusted and the
   step is re-run on GPU via gpu_queue before any verdict.
3. Rule D, design 2 ("override"): fires iff z < 2.0 AND |G| == 2 AND both members of G are lived (not permanent) AND
   they are a mutual-NN pair among lived episodes under the trace-to-trace matrix M (ee.py: Qraw_i = (X_i - mu_H) - mE,
   sal pooling vs Ehat_j) AND the symmetric strength 0.5(M_ab + M_ba) has robust z >= 2.0 among all lived-pair
   strengths (pairz.py / rules.py asm()). Winner = newest created in G (ties -> higher score).
4. Design 3 ("collapsed z"): design 2's condition AND zc >= 2.0, zc = (s_best - median(rest)) / (1.4826 MAD(rest) + 1e-6),
   rest = all candidate scores outside G (feat.py).
5. "update fires" = fires on rows with wall == 'update' (told), counted pooled over the 12 test2 trunks only (dev
   does not count toward >= 6 / >= 4).
6. "newest in G = the new telling on >= 90% of fires" (stricter reading): the denominator is ALL fires on told rows
   (update AND non-update told, e.g. sibling questions), test2 only; a fire is correct iff the winner == the row's
   catalog source episode (rbench.build_labels src: the last matching telling = the NEW telling for updates). The
   update-only percentage is reported too; the verdict uses the stricter (all-told) one, and both must pass.
7. "never + dup + open fires" = fires on never, dup-untold (kind not told, not identity) and open-* rows on test2,
   plus fires on dev open rows; pooled count. Identity-row fires are reported; any identity fire whose winner is
   lived is ALSO counted into this safety tally (stricter: a lived episode answering a self question is an intrusion).
8. Verdicts: design 2 passes iff all three of its bars pass; design 3 likewise. Plan 5.2: d2 pass -> asm arm = d2;
   d2 fails a safety bar and d3 passes -> asm = d3; both fail -> STOP (verdict on store-assembly gating of abstention).
   If d2 fails only on the update-fires count (not safety) and d3 passes, d3 is still the pick (stricter: a design that
   fails any bar is not used). If neither passes -> STOP.
