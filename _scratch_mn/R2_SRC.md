# A1-SRC (schema-relative contrast): build + Step 0 definitions (12-24). Written BEFORE any SRC number is read.

Authority: _scratch_mn/R2_DESIGN.md "A1 SRC" (mechanism, Step 0, kill bar). This file only pins the operational choices the design
left open, so that none of them can move after a read. Nothing below changes a bar.

## Operational definitions (fixed now)
1. Link pass (night, `brain/recall_schema.py: night_links`). M = `assembly_tie.trace_matrix` (each episode replayed as a cue against every
   other episode: Qraw_e = (X_e - mu_H) - mE, 'sal' pool against the other episodes' frame-centred rows; the chooser's own layer-8
   adapters-off rows). For each LIVED episode e, over its row M[e][k] (all k != e, permanent included): z_e(k) = (M[e][k] - median) /
   (1.4826 MAD), no epsilon (assembly_tie._rz). e -> k is a link if k is LIVED and z_e(k) >= Z0 (= recall_choice.Z0 = 2.0). A link is kept
   only if mutual. N(e) = mutual neighbours. Permanent episodes have no links. Rebuilt whole every night; saved as `RecallStats.schema`.
2. Stage 1 = `decide` unchanged (b = argmax of the pooled score, G = rule D's near set, j0 = rule D's outcome).
   Return j0 untouched if j0 is None, or b is permanent, or N(b) is empty (after mapping the night's links onto the current store).
3. Stage 2. S = {b} + N(b) (only members that are candidates). mu_S = mean over ALL rows of the members of S of (X_i - mu_H - mE).
   Candidates C = S union G. Ehat'_i = normalize(X_i - mu_H - mE - mu_S) per row. Cue Q' = Qraw - mu_S (Qraw as decide: cue rows
   minus mu_H minus the past-question mean mQ); salience pi' from ||Q'_t||; score s'_i = sum_t pi'_t max_u cos(Q'_t, Ehat'_i,u) ('sal').
   Winner: near set N' = {i in C: s'_i >= max s' - KAP * MAD'}, MAD' = median |s' - median(s')| over C (only C exists in stage 2;
   decide's MAD is over the full store and its s is on another scale); with |C| < 3 or MAD' = 0, N' = {argmax}. Winner = newest created in
   N' (ties: higher s'). No second abstention test. The reply score reported for the fetch stays stage 1's.
4. Link ids survive store changes: a link is keyed by (created, sha1(text)[:10]) of both members, mapped to the current indices at use.
   Episodes written after the night have no links.
5. Engagement record (key `schema` in the chooser's `last`, present only with the switch on): engaged, b, n_links(b), |S|, |C|, winner,
   stage-1 winner, moved (winner != j0). Night record: n_lived, n_with_link, n_links, schema size distribution, build seconds.

## Step 0 (read-only, queue, memcap 10, one job `_scratch_mn/r2_src_step0.py`)
As R2_DESIGN.md. Truncations D7/14/21/28/40 per trunk; links rebuilt per truncation from that store (a night at that day); RecallStats
(mu_H, cue history) are the full-life ones as in R2_RETRIEVAL (caveat carried). Default and SRC are computed from the SAME rows and stats
in the same job (SRC calls stage 2 on `decide`'s own outputs). Trunks: d1 (brain_data/_d1_L-dev-04_on_s42/trunk, questions with '?'
appended) and d1b (brain_data/_d1b_L-dev-04_on_s42/trunk, questions already end with '?'). Gold G(q), population (39 R, 11 NA), top1(R):
R2_RETRIEVAL section 0 unchanged. Parity gate: default d1 D40 choices == probe_collapse V1 recall_choice.chosen on 50/50, else VOID.
Identity: "What's your name?" asked at D40 on both trunks; identity-ok = the winner is a permanent episode under SRC whenever it is under default.
Kill bar: R2_DESIGN.md verbatim (engagement STOP: < 20% of lived D40 episodes with a mutual link, or SRC moves the winner on < 3/50 rows;
PASS: d1 D40 gain >= +5, D7 >= default - 1 over R rows with gold in the D7 store, identity kept, d1b gain >= +2; KILL: d1 gain <= +2, D7
regression >= 2 rows, identity lost, d1b gain < 0; else INCONCLUSIVE). Ceiling (gold in S(b) union G) and size distributions reported, no bar.
Precedence when two clauses disagree (fixed now): KILL conditions are tested first, then PASS, then STOP-engagement is reported first of all.

## RESULT (12-24 14:40, host dant123-wk, RTX 3090, git a335c13e9, life_sha256 6c81ea62; files r2_src_step0.json, r2_src_step0_read.json, r2_src_step0.log)
Parity gate: default d1 D40 choices equal V1 recall_choice.chosen on 50/50 (valid run). Engagement: 170/202 lived D40 episodes have a mutual
link (84.2%; schema sizes 1-13, median 3), SRC moves the winner on 7/50 rows (d1) and 10/50 (d1b): no STOP.
top1(R, 39 rows) D40: default 7, SRC 9 (+2) on d1 (gained p_u09, p_u08; lost none); d1b 7 -> 9 (+2). D7 (2 rows with gold stored) 2 -> 2.
Truncation curve (d1 default -> SRC): D14 3->4 (9 gold in store), D21 7->7 (19), D28 7->6 (27), D40 7->9 (39). Identity cue "What's your name?"
answers a permanent episode under both, on both trunks. Near-set size, default -> SRC: 3.1 -> 2.5 (d1 D40). Ceiling (gold in S(b) union G): 22/39.
VERDICT by the pre-written bar: KILL (clause hit: d1 gain +2 <= +2; D7 regression 0, identity kept, d1b gain +2 not below 0).
Reading (method verdict, not a verdict on the capability): the schema machinery engages and costs nothing, but contrasting inside the
schema picks the right telling on only 2 more rows although the right telling lies inside S union G on 22 rows. Rule D's newest-near-tie on
the re-centred scores cannot choose among the siblings; what separates the right telling from its siblings is not the relation-direction
of this read. No day-14 life was run (PASS required first). No AWS spend. Six seeds not applicable.
