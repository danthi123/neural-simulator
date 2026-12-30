# Generation 1 (1 seed each; 16M held-out in nats/word; parent tfm_small 4.998 / E1 5.169; uptake = rec1x_2 -> rec1x_16, lower is better)
g1c1 | tfm_small + relative per-weight metaplasticity (kappa4,p.5) | 4.949 | -0.232 | -0.025 | 9.49->9.38 | 3.146 | ret +2.034 | 11.7 | Small h16 gain (-0.05) from the lr/settling effect, but retention got WORSE than parent (1.94) and memory/uptake unchanged: slowing heavily-used weights does not protect early text; the weights are not where early text lives.
g1c2 | tfm_small + metaplastic tied embedding (rows fast when new, settle with use; smax6 smin.7 c0 200) | 4.948 | -0.234 | -0.023 | 8.79->8.19 | 3.134 | ret +1.708 | 10.5 | Same -0.05 h16 as c1, uptake improved (rec1x_16 10.3 -> 8.2, ret 1.94 -> 1.71, gain16 .30 -> .32) but rec still near 8 nats, so once-shown names are barely bound. Best pure-net result; plausible seed-noise-sized, needs seeds.
g1c3 | eprop_kp_E n1024 + exact trigram count memory, gated mix, net trained on residual | 4.916 | -0.235 | +1.196 | 3.50->4.50 | 3.338 | ret +0.266 | 8.9 | Best h16 (beats every baseline incl. E2, KN3, tfm_small) and keeps early memory/uptake (gain16 +3.9) at 1024 units, 5.4 GB. But it is memory-beside-network; TinyStories transfer after shift is poor (3.34 vs 2.71 tfm) and uptake still decays 3.5->4.5 (trigram table dilutes?). Residual coupling works for growth, not yet novel.
g1c4 | growing-width eprop (512->4096, block lower-triangular) | 5.256 | -0.316 | +0.005 | 8.70->7.83 | 3.395 | ret +0.591 | 6.3 | Steepest slope (-0.316) but starts behind and ends at 5.256 (worse than fixed n1024 5.169): the loss-improvement trigger likely fires too late or W_out zero-init slows use of new units. Cheap (6.3 s/Mtok); try earlier/faster growth schedule, higher lr for new units.
g1c5 | eprop n1024 + surprise-tagged replay | 5.051 | -0.222 | +0.233 | 7.70->7.88 | 3.423 | ret +0.115 | 18.4 | Replay helps vs same-size E1 (5.169 -> 5.051, mem16 +.05 -> +.23, ret .54 -> .12, gain16 -.007 -> +.21) = best forgetting fix among nets, ~2x cost; still far from KN3 memory (+1.56). Uptake of once-shown facts still weak.
g1c6 | tfm_small + count memory, joint gate, memory writes only mixture failures (>3 nats) | 5.261 | -0.132 | +1.420 | 3.47->4.44 | 3.927 | ret +0.406 | 10.8 | Worse than tfm_small alone (4.998) on h16 and slope: writing only failures starves the memory of frequent trigrams and the joint training hurts the net; keeps memory/uptake (gain16 +3.8). Compare c3 (all trigrams written, net on residual) which wins: write everything, shape the net by residual.
g2c1 | tfm_small + exact trigram memory writing every trigram, gated mix, transformer+gate trained jointly on mixture NLL | 5.138 | -0.149 | +1.431 | 3.46->4.29 | 3.648 | ret +0.316 | 11.5 | Memory/uptake as in g1c3 (gain16 +4.1) but h16 is 0.14 WORSE than tfm_small alone (4.998) and slope flattens: with the transformer trained jointly on the mixture, the memory soaks up the easy tokens and the net stops improving (same failure as g1c6). The eprop net on the residual (g1c3) wins, the transformer does not. No breakthrough.
g2c2 | g1c3 + decaying recent-text trigram expert (half-life 1M), 3-way softmax gate, net on posterior residual | 4.924 | -0.225 | +1.112 | 3.54->4.07 | 3.279 | ret +0.479 | 7.3 | Vs parent g1c3: h16 tied (4.924 vs 4.916, single seed vs 2), uptake decay reduced (rec1x_16 4.49->4.07, rec3x_16 3.67->3.35), TS2 better (3.338->3.279) and faster (7.3 s/Mtok), but retention loss rose (+0.27->+0.48) and mem16 fell (1.20->1.11). Scorer flags breakthrough (YES) but that is the same bar g1c3 clears; it is a modest, within-noise exploit gain, not a new regime. Next: seed 43, and try a tokens-since-seen decay instead of a fixed half-life.
g2c3 | tfm_small + one-shot logit ledger (hashed ctx orders 2/3/5, written on NLL>3.5, shrinks as net learns) | 6.038 | -0.153 | +3.534 | 3.07->2.83 | 5.028 | ret +1.757 | 11.7 | One-shot binding WORKS (rec1x 3.07->2.83, rec3x 2.0, gain16 +7.2: the best uptake of any candidate, and it does not decay) but general NLL is ruined (h16 6.04, TS2 5.03): ledger values added to logits with no gate corrupt common contexts, and the net trained on the combined logits leans on them. Keep the write/decay idea, but put it behind a confidence gate or scale (like the g1c3 residual) and write only rare high-surprise contexts at order>=3.
g2c4 | tfm_small with slow+fast weights (gamma .8, c .6, eta .02) | 4.968 | -0.219 | -0.026 | 9.28->8.05 | 2.713 | ret +1.990 | 11.2 | Small gain over tfm_small (4.998 -> 4.968, gain16 .30 -> .52, rec1x_16 10.3 -> 8.05) with the same slope; ret slightly worse (1.99 vs 1.94) and still no early memory. Plausibly seed-sized; the fast trace gives mild uptake but no persistence. Needs seeds before any claim; cheaper to test eta/c variants first.
g2c5 | depth-growing transformer d512, 4->12 blocks, zero-init output proj | 5.034 | -0.185 | -0.026 | 9.21->10.54 | 2.848 | ret +2.002 | 11.6 | Worse than fixed tfm_small on h16 (+0.04), slope shallower, uptake no better. Early h1 was good (5.959 vs 5.998) so growth helped early but the late blocks arrive too late/with too little lr to catch up. Growth schedule needs to be earlier and longer; the lr-2x for new blocks is not enough.
g2c6 | tfm_small with count memory's best continuation as an input embedding (zero-init gate), g2c1 mixture output | 5.151 | -0.148 | +1.449 | 3.44->4.27 | 3.699 | ret +0.261 | 11.9 | Essentially g2c1 (5.138): the input route adds nothing over the output mixture (h16 +0.01, ts2 3.70 vs 3.65). The joint-trained transformer still under-learns when the memory covers it. Input coupling not worth pursuing without the residual training objective.

## NOTE FROM THE MAIN SESSION (12-23 06:30): 16M wins can be early-speed, not growth
Full 81.8M stream, seed 42, held-out NLL: g1c3 (counts + eprop) 4.916@16M -> 4.524@81.8M; tfm_small 4.998@16M -> 4.477@81.8M.
The transformer overtakes g1c3 near 32M (4.740 vs 4.736) and leads by 0.047 at the end. Count mixing buys early speed and
fact uptake, but its slope flattens. Weight the slope over 4/8/16M (growth) above the 16M level when proposing; a candidate
whose 16M lead comes only from counts should be expected to lose on the full stream. Files: _scratch_gs/fill/*_full_s42.json.

## GENERATION 3 (scored 12-23; parent g2c2: 16M 4.924, slope -0.225, mem +1.11, rec1x 3.54->4.07, TS2 3.279, ret +0.479, 7.3 s/Mtok)
id | idea | 16M held-out | slope | early memory | uptake rec1x 2M->16M | TS 2M | retention loss | s/Mtok | lesson
g3c1 | g2c2 on 4x wider eprop (n4096, lr .001) | 4.826 | -0.207 | +1.088 | 3.59->4.23 | 3.103 | +0.474 | 22.2 | width gives -0.10 at 16M and -0.18 TS2 but the slope flattens (-0.207 vs -0.225) and cost triples; mostly an early-speed gain, residual coupling and width do add up at 16M only
g3c2 | g2c2 + one-shot experts (DirTri backoff, surprise-gated order-3/5 ledgers, 32-unit gate) | 4.853 | -0.234 | +3.322 | 1.69->1.25 | 3.185 | +0.409 | 10.6 | uptake solved: mem +3.3, rec1x 1.25 (tfm_small 10.3, g2c2 4.07), gain16 +6.46, with -0.07 at 16M and a steeper slope than g2c2; breakthrough check passed. Best retention among count mixes. Next: stack on the g3c3 generalist, test on full stream
g3c3 | tfm_small own CE + eprop n1024 on mixture posterior, exact+decaying trigram, one gate | 4.778 | -0.192 | +0.890 | 4.01->4.43 | 2.709 | +1.285 | 19.3 | best 16M of all (-0.22 vs tfm_small) and best TS2 (2.709, = tfm_small) because the generalist keeps transfer, but slope is flattest (-0.192) and retention loss is tfm-like (+1.285): a 16M lead from counts, expect the transformer-like curve to overtake; not flagged. Next: add g3c2 one-shot experts, full stream
g3c4 | anchor-relation memories (last/2nd-last content word, current word) added to g2c2 | 4.893 | -0.225 | +2.057 | 2.65->2.25 | 3.252 | +0.428 | 11.9 | anchors help uptake (mem +2.06, rec1x 2.25) and give -0.03 at 16M, slope unchanged; weaker than g3c2's ledgers for recall but cheap and complementary. Passes breakthrough check
g3c5 | g2c2 with growing eprop 1024->4096 (+512 units on stalls) | 4.878 | -0.237 | +1.101 | 3.54->4.15 | 3.117 | +0.465 | 20.9 | capacity on demand beats up-front width on slope (-0.237 vs -0.207) and gets 4.878 vs 4.826 at 16M only 0.05 worse; steepest slope in the board; passes breakthrough check. Pair test says growth ~ fixed width at lower cost per growth. Next: full-stream run
g3c6 | LSH state-addressed episodic counts | FAILED, no result | - | - | - | - | - | - | CUDA crash at c6.py:52: `(H @ self.Pj > 0).long() @ self.pow` is not implemented for Long on CUDA (smoke ran on CPU so it passed). Fix: cast to float (or int via sum of bits<<k) and rerun
LESSONS gen3: (1) one-shot ledgers (g3c2) and anchors (g3c4) move uptake/early memory without hurting the slope; they are the only things that moved rec1x. (2) A jointly trained generalist (g3c3) wins 16M and TS but has the flattest slope and tfm-like forgetting: per the main-session note, weight slope over 16M level. (3) Growth (g3c5) is the steepest-slope candidate; wide fixed net (g3c1) is steeper than nothing but slower. (4) Next: combine g3c2 ledgers + g3c5 growth on g2c2, then full-stream 81.8M for g3c2/g3c5/g3c3 vs tfm_small (4.477) and g1c3 (4.524); fix and rerun g3c6 with float matmul; add CUDA smoke before queueing.

## NOTE FROM THE MAIN SESSION (12-23 08:20): owner prior-art map for LATE improvement
Read ${WT}/_scratch_arch/prior_art_late_2026-12-23.md. Leads 1-3 (residual-on-counts with a count-keyed gate, EMA-scored
weights, unit recycling) are being tested by a separate main-session workflow on the full stream (results in
_scratch_gs/late/); do not duplicate them. Leads 4 (grow mid-stream with per-size lr) and 5 (shared-readout local learning)
are open for proposers.
g4c4 | g3c3 + 1 extra AdamW replay step/step on 64 random stored past windows (rep=1) | 4.517 | -0.213 | +0.804 | 4.28->4.37 | 2.605 | +0.170 | 29.7 | BEST 16M of all (-0.48 vs tfm_small, -0.26 vs g3c3) and ret collapsed 1.285->0.170 (replay fixes forgetting), TS2 best (2.605); slope still tfm-like (-0.213, not steeper), uptake still weak (rec1x 4.28->4.37, gain16 +2.46 lower than g3c3's 3.98). Replay buys steps/token, not one-shot recall. Not flagged (slope). Next: full stream; rep=2/4; combine with c1 one-shot ledgers (replay + fast memory)
g4c5 | g3c3 with soft target q (full mixture distribution) distilled into generalist, 0.5 CE + 0.5 CE_soft | 4.697 | -0.209 | +0.780 | 4.12->4.27 | 2.625 | +1.295 | 29.1 | -0.08 vs g3c3 at 16M and better TS2 (2.625), gain16 up to +3.01; slope unchanged (-0.209), retention unchanged (+1.295): the memory teaches the net a little (counts-knowledge moves into weights), but forgetting is untouched. Not flagged. Next: full stream; stack with replay (c4) since they fix different columns
g4c2 | tfm_small + exact/decaying trigram + streaming hashed Witten-Bell chain orders 4/6/8/12, no eprop | 4.721 | -0.209 | +4.576 | 3.14->3.15 | 2.677 | +1.018 | 17.0 | -0.06 vs g3c3 with NO eprop and cheaper (17 s/Mtok); memory share does not widen enough to steepen slope (-0.209); uptake flat and strong (rec1x 3.14->3.15, mem16 +4.58, gain16 +5.28). Long chain is the cheap way to get one-shot recall. Not flagged. Next: full stream (does the share widen past 16M?); add replay
g4c1 | g3c3 + g3c2 one-shot experts (DirTri, surprise-gated hashed order-3/5 ledgers, 32-unit gate) in same mixture | 4.725 | -0.202 | +3.203 | 1.79->1.28 | 2.678 | +1.023 | 20.7 | -0.05 vs g3c3; uptake best of all (rec1x 1.79->1.28 improving with scale, rec3x 0.25, gain16 +7.05) and ret down 1.285->1.023, but slope flattest (-0.202) because gates give memory most weight early. Not flagged. Next: pair ledgers with replay (c4) to cover slope and forgetting
g4c3 | tfm_small FFN -> top-1 experts that split (function-preserving) at 1/2/4/8M up to 16/layer, + counts | 4.878 | -0.147 | +0.983 | 4.12->4.48 | 2.965 | +1.056 | 38.6 | WORSE than g3c3 (4.778) and slowest/biggest (38.6 s/Mtok, 14.7 GB), slope flattest (-0.147): splits are exact but new experts see only a fraction of tokens and start from copies, so no capacity is realised within 16M; TS2 worse (2.965). Capacity growth at this scale does not help. Not flagged. Next: drop (or grow only with much longer streams)
g4c6 | echo-context generalist: leaky traces (8..8192 tokens) of its own embeddings fed as emb+pos+W_e LN(traces), + g3c3 mixture | 4.890 | -0.193 | +0.947 | 4.01->4.43 | 3.007 | +1.761 | 20.9 | WORSE than g3c3 (4.778): long echo context hurts (more forgetting, ret +1.76, TS2 3.007; echo_w_norm grew to 40, drifting representations) with no slope gain. Not flagged. Next: drop, or gate the echo and normalise traces

## 10:30 12-23 note (main session): g4c4 replay caveat
g4c4 (replay 1.0) leads at 16M (4.517 vs tfm_small 4.998), but replay adds ~1 extra gradient step per window: it is
NOT compute-matched. Before it counts, run the fair control: tfm_small alone with the same replay (rep 1.0, same cap),
and compare s/Mtok. Full-stream g4c4 is queued (fill/run_g4c4_full_s42.sh). Residual-on-counts (late lead 1) lost:
81.8M 4.570 vs g1c3 4.524; unit usage shows no dead or saturated units, so recycling (lead 3) has nothing to fix.

## 11:20 12-23 note (main session): OWNER REPLAY MAP — read `_scratch_arch/prior_art_replay_2026-12-23.md`
Owner: "Treat it as ground to steer away from, not designs to borrow: novelty is the goal." A candidate whose mechanism
reduces to raw/logit/generative replay, SRC-style Hebbian sleep, LR rewarm+replay, Mix-Review, forgetting-curve
schedules, targeted rationed replay or high-replay-ratio+resets is NOT novel. Aim at the six open gaps instead (replay
that drives growth; no stored text; partial ordered surprise-weighted fragments; local-rule offline consolidation that
beats rehearsal; a gain at EQUAL COMPUTE; many updates per token without plasticity loss and without resets).
Every candidate must report updates per stream token; any replay arm is judged against tfm_replay (same ratio) and at
matched FLOPs, on the full stream.

## Generation 5 (16M WikiText + 2M TinyStories shift, seed 42; parents g4c5 4.697 / g3c3 4.778; tfm_small 4.998; tfm_replay same ratio 4.611)
g5c1 | EXPLOIT g4c5: memory-taught replay (1 extra KD step on 64 past (window,row) pairs, target q recomputed by CURRENT generalist+exact/decaying trigram+gate; eprop dropped) | 4.481 | -0.221 | +0.752 | rec1x 4.48->4.22 | TS2M 2.576 | ret +0.155 | 41.3 | BREAKTHROUGH-flagged, new best (-0.216 vs g4c5, -0.130 vs plain tfm_replay at same replay ratio). Replay with a memory-recomputed target cuts retention loss from +1.295 to +0.155 and lifts every early column; slope barely moves. Next: full stream, cheaper replay ratio (0.5), replay-weighted by surprise.
g5c2 | EXPLORE lead 4: taught successor, tfm_medium joins at 3M with gate bias -4, learns from system q, small net frozen after takeover | 4.652 | -0.233 | +0.680 | rec1x 4.15->4.58 | TS2M 2.582 | ret +1.298 | 42.2 | Flagged. Only -0.045 vs g4c5 and slope steeper than parent (-0.233 vs -0.209) but the medium never overtakes by much; costs 42 s/Mtok and 12.6 GB. Ret unchanged, uptake worse (4.58). Teaching works as growth transfer but is too expensive for its gain; try spawn earlier or smaller newcomer.
g5c3 | EXPLORE lead 4: depth-doubling stack L4->8->16 at 2M/6M with AdamW moments copied | 4.648 | -0.229 | +0.739 | rec1x 4.09->4.33 | TS2M 2.573 | ret +1.234 | 25.8 | Flagged. -0.049 vs g4c5 (no eprop), cheaper than c2, steeper slope; trained-block stacking avoided g2c5's zero-init failure. Ret not helped. Next: stack + c1 replay.
g5c4 | EXPLOIT g4c5: drop eprop, add g4c2 long-context WB chain (4/6/8/12) as 4th expert and in KD teacher | 4.638 | -0.225 | +4.496 | rec1x 3.28->3.28 | TS2M 2.611 | ret +1.065 | 26.2 | Flagged. -0.059 vs g4c5, uptake and mem16 huge (chain is exact lookup, not network learning); ret still +1.07. Full-stream queued. Gain mostly from the lookup expert, not growth.
g5c5 | EXPLORE lead 4: G_stack growth d512 L2->8 (1M) ->16 (6M), lr*(8/L)^0.5, rewarm, counts mixture | 4.786 | -0.260 | +0.893 | rec1x 3.87->4.27 | TS2M 2.729 | ret +1.261 | 17.3 | Flagged on slope (steepest of all, -0.260) but level equals g3c3 (4.778) at 17 vs 19 s/Mtok: grows well from a late start yet never catches fixed small net. Next: start from L4, grow earlier/more often.
g5c6 | WILD: surprise-written episodic slots (512k ring, learned metric, tied-embedding read) in tfm_small | 4.792 | -0.193 | +0.904 | rec1x 4.07->4.67 | TS2M 2.725 | ret +1.307 | 45.7 | Not flagged (slope shallower). No gain vs g3c3 (4.778), slowest arm; read mass ~1.0 with null ~1e-4 means it reads always and gains nothing over counts. Verdict on this method only: slots written by mixture surprise do not add what the exact counts already hold.

## 15:00 12-23 LR COOLDOWN IS BIG (owner's Hoffmann/Kaddour point confirmed)
- Cooldown ending at the read point: tfm_small 4.477 -> 4.177 at 81.8M; tfm_replay 4.228 -> 3.869. At 16M: g4c4 cool 4.327 vs tfm_replay cool 4.374 (gap 0.047, was 0.094 constant-lr).
- Cooldown helps ~0.3-0.36 nats: bigger than any architecture effect so far. Every comparison must use matched schedules. A
  continually-growing learner has no known end, so "cooldown at the read point" is an oracle; designs that get the cooldown
  benefit WITHOUT knowing the end (anytime) are a real gap.
- tfm_medium lr1e-3 DIVERGES on the full stream (5.22 at 16M -> 5.98 at 81.8M); use lr 3e-4 for medium.
- g5c4 full OOMed on the A10G (22 GB, count tables); re-queued on the 3090. g5c6 rerun hit its dead-man near the end.

## 15:15 12-23 FULLSTREAM.md NOW COVERS EVERY CANDIDATE (automatic AWS mirror)
- tools/growth_fullstream_mirror.sh (off-Claude loop, ~10 min) launches a full-stream seed-42 job on AWS for every new g<N>/c<k>
  (N>=6) as soon as its plugin smoke ran clean (or its 16M result exists), batching up to 6 within 15 min, and rewrites
  _scratch_gs/FULLSTREAM.md (fill/<cand>_full_s42.json). Expect each candidate's full-stream row ~1.5-3 h after it is written.
- Proposers: do not ask for / queue full-stream runs of your own candidates; READ FULLSTREAM.md. What counts is the LATE slope
  (16 -> 81.8M, slope16-64) and the 81.8M NLL against tfm_small (4.477) and, for any replay arm, against tfm_replay_s42
  (4.228, the "vs tfm_replay_s42" column). A 16M-only gain that flattens late is not a gain.
- Caveats: A10G s/Mtok is ~1.4x the 3090; cooldown (~0.3 nats) is not applied, compare constant-lr rows only; daily cap 24 jobs.

## 16:20 12-23 REPLAY FAIRNESS VERDICT (skeptic NARROWED)
- Matched replay + matched cooldown: g4c4 vs tfm_replay ~0.01 at equal FLOPs; ~0.06 WORSE at equal wall-clock. The hybrid's novel parts
  (counts + e-prop specialist + gate) earn ~nothing once replay and cooldown are matched. Do not propose more count/e-prop mixtures as
  "wins" on held-out NLL; the remaining open targets are the owner's growth behaviours and the anytime-cooldown gap.

## 18:30 12-23 ABLATION (partial, s42) + ANYTIME SCREENS
- g4c4 minus e-prop 4.114 vs g4c4 4.105 at 81.8M: our network adds ~0.01. g4c4 medium (tlr1e-3) 4.083 vs tfm_medium(3e-4) 4.242 (const lr).
- Anytime 16M screens: r1_math1 (CF 1.14/1.17/1.15) and r1_bio2 (CF 1.09/1.11/1.11) PASS the gate (CF>=0.6 at 4/8/16M, plasticity kept, beat EMA);
  EMA and schedule-free capture CF but wreck topic-shift plasticity (ts0.5 +1.5). Seed 42 screen only; judge/confirm/skeptic pending.

## 12-23 ANYTIME COOLDOWN ROUND
- 6 candidates screened (16M + 2M shift, seed 42). PASS: r1_math2 (CF 1.14/1.17/1.15, h16 4.761) and r1_bio2 (1.09/1.11/1.11, 4.768). NEAR: r1_dyn2, r1_bio1. FAIL: r1_dyn1, r1_math1. (Correction: the 18:30 line naming r1_math1 as a pass meant r1_math2.)
- Mechanism: fixed-share mixture over raw + EMA twins; fixes EMA's shift lag (ts0.5 3.19 vs 4.75) and keeps ret (0.40 vs 1.94).
- Confirm 81.8M s42: CF 0.94 vs EMA 0.91; margin over EMA only 0.010 (0.001-0.003 at 32/64M).
- Skeptic: held-out gain is the slow EMA members (mixture 0.006 below best EMA 1M); a context-gated EMA ensemble, not a new cooldown; 4 forwards per read.
- Caveats: seed 42 only; oracle on AWS A10G vs 3090 (CF error ~3-5%); ret is twin lag, fades on long shifts.
- Next: one-forward version, members beyond EMA, long-shift test, six seeds. Note: brain/research/2026-12-23-anytime-cooldown.md

## 12-24 BORN-WITH-HIPPOCAMPUS ROUND 2 (C1 curriculum)
- FAIL: C1 makes A0 bind in context (0.94-0.99 at 4-8M; (a),(e) pass at 16M) but B0(c) fails (A6 0.477/0.445 s42, 0.180/0.219 s102) and no arm recalls at g>=2 (<=0.03), so B1/B3/B4/B5 are not evaluable (floor, 95% abstention). Next: fix post-infancy sag, save 8M state, attach hippocampus to a binding A0. Note: brain/research/2026-12-23-born-with-hippocampus.md

## 12-24 MULTI-NIGHT COLLAPSE (D1 L-dev-04 s42, 29 nights)
- Cause: adapter norm 979 (KL 2.71); half-scale keeps recall, cuts first person 28 to 16/50. HSW and DCR both KILLED at Step 0 (hip-off R 0 vs 6; DCR R 1 vs 5 at norm 593), no life run. Next: per-night KL/norm log, ablation-scored selective cut. Note: brain/research/2026-12-24-multinight-collapse.md

## 12-24 BORN-WITH-HIPPOCAMPUS ROUND 3 (addressing, key=conj, read=reinst): KILL
- Both fixes failed Step 0 (hit@8 <=0.086 vs 0.50 bar; familiarity AUROC 0.47-0.51); best arm CF1 recall_acc_16 0.148 (g2 0.273, g128 0.031, lesion 0.008) vs 0.30 bar, lexical s42 lead only. Next: reinstatement read in the live brain. Note: brain/research/2026-12-23-born-with-hippocampus.md

## 12-24 MULTI-NIGHT COLLAPSE ROUND 2
- A: wrong fetches 32 R rows = GOLD_UNRELATED 13, SCORE_OTHER 9, SIBLING 8, TIE 2; SRC KILL at boundary (7 to 9). B: rank-1 ablation selection fails (0.49 vs 0.80; uniform 0.72), XCR fresh-night KILL (rho~ 0.053, phi 0.021). No lives run. Note: brain/research/2026-12-24-multinight-collapse.md section 9

## 12-24 QUESTION DETECTION (CAE, cortical act expectation, act_read switch): KILL at Step 0
- K1 0.911, K3 0.939, K4 0.721 fail (K2 0.977, K5 0.017 pass); AUROC 0.98-0.99 but thresholds miss; EXPLORE not run, switch OFF. Next: C memory dependence for imperatives. Note: brain/research/2026-12-24-question-detection.md

## 12-24 EVENING: cae2 (question detection v2) KILL; addressing read all NULL
- cae2 (typed '?' = ASK else s* >= 0.2315): T1 0.929 and T4 0.744 each one item short, T2/T3 pass; EXPLORE not run, OFF. Addressing read (L-dev-04 s42): item-in-context, soft-min, generate-recognise, excitability all NULL (AB@1 12-17 vs 19, bar 24). Notes: brain/research/2026-12-24-question-detection.md, 2026-12-24-addressing-research-gate.md

## 12-24 LATE: cae3 (reply-expectation second read) KILL at Step 0
- cae3 (cae2 + r3 = 1 - ack-token mass, THETA3 DEV-calibrated): T1 0.935, T3 1.000 pass; T2 0.968 (612/632) and T4 0.744 fail; +1 true ask, +3 false asks; EXPLORE not run, OFF. Notes: brain/research/2026-12-24-question-detection.md (v3), 2026-12-24-cae3.md

## 12-24 UU (uncued-use) instrument
- Built `life_long --uu` (off), uu_bundle/uu_score/validate_uu, 11 probe files; L-dev-04 s42 pilot NEEDS FIX (intact UU 0.06, both-off 0.00, signal at floor, blinding broken, skeptic REFUTED; fixes pending). Notes: brain/research/2026-12-24-uncued-use-instrument.md
- 12-25 UU fix round: 7 fixes + A2 + leak (zorbit = unlesioned inquiry lesson, harness-fixed, past results untouched) done; pilot v2 headline UNDEFINED (V2 cue audit, V7 not run), baseline BLOCKED, skeptic REFUTED.
- 12-25 UU first baseline: BLOCKED (1.5B off-identity pair still running; v2 base runs not launched), headline UNDEFINED; V2 cue audit PASS 1.4%, V7 pass w/ caveats, refs merged; skeptic REFUTED. Notes: brain/research/2026-12-24-uncued-use-instrument.md

## 12-24 recall + perspective round
- A top-10 rerank signals all NULL (best 8/39 vs ceiling 24/39); B1-IDH (self_homeostat, default OFF) Step 0 KILLED at tau ln2 (0 fires, replies equal C0); chat defects sit in cortex + carried state. Notes: brain/research/2026-12-24-recall-and-perspective.md
- 12-25 UU first baseline RESULT (s42, 3 dev lives, 1.5B): headline DEFINED but at the floor (UU intact 0.000 at d40, pooled d14 +0.031 [0,0.083], not a difference); skeptic REFUTED "all gates pass" (brain-only kappa 0.40, V7 not run), intact broken 50%. Notes: brain/research/2026-12-24-uncued-use-instrument.md
- 12-25 UU decomposition (s42, 3 dev lives): cortex-limited (a): C1 in-context UU 0.042 (1.5B), 0.068 (2.9B) vs bar 0.40, irrelevant ctx 0; b/c undecidable (C2 0.115, ~50% broken); skeptic REFUTED full decomposition. Notes: brain/research/2026-12-25-uncued-use-decomposition.md
- 12-25 UU scale curve (s42, 3 dev lives): C1 UU 0.057/0.089 (g1l 1.5B/2.9B), 0.151 (g1n 7.2B, inconclusive: unclosed think), 0.135 (g1n 1.5B control) vs bar 0.40: release not size; cortex-limited to 7.2B, next = training. Notes: brain/research/2026-12-25-uncued-use-decomposition.md
- 12-25 teaching uncued use DESIGN round: 3 designs (TUB tonic user bank / CG1 common-ground LoRA / PDN dream nights), judge ranks TUB > CG1 > PDN; no GPU, no result; S0 bank-signal gate (15 min) then reader, hard call 12-27. Notes: brain/research/2026-12-25-teaching-uncued-use-design.md
- 12-25 TU Day 1: B1 tonic bank built (default OFF, torch.equal, 7 tests); S0 g1n 1.5B s42 KILL W1 (dNLL +0.71 even at g 0.1, ID at chance), skeptic NOT REFUTED; next W2 once. Pilot 523/600 items kept, 90% usable. Notes: brain/research/2026-12-25-teaching-uncued-use-design.md
- 12-25 CORTEX SCALE (g1n 1.5B/g1l 2.9B/g1n 7.2B): 7.2B chat fits (13.7 GiB, 25 ms/tok) but nights do not (fp32 weight copy); 2.9B empties were unfitted gain 4.0 -> GAIN_BY_SIZE 2.9b=1.0 (21->0); no size effect inside g1n, skeptic PARTLY REFUTED; rec: stay 1.5B. Notes: brain/research/2026-12-25-cortex-scale.md
- 12-25 TU Day 2: W2 delta-replay bank KILL (method only, oracle bank moves reply +25..37 nats = reader missing); rank-8 CG1-lite reader lifts C1 UU on held-out dev lives g1n 0.094->0.359, g1l 0.068->0.255 (guards pass, identity not instrumented), skeptic: READER LEAD not SUCCESS (g1n gain mostly base refusals). Notes: brain/research/2026-12-25-teaching-uncued-use-design.md
- 12-25 TU Day 3: reader D3-A NARROWED (g1l UU 0.07/0.13 -> 0.26-0.46 over 2 readers x 2 eval seeds, spread 0.20, g1n gain not firm, V3 fails); merge switch built (default OFF, B0 pass); bank on reader KILL W1 again; lived D3-B unscored (runs pending). Notes: brain/research/2026-12-25-teaching-uncued-use-design.md
- 12-25 TU verdict: KILL bank carrier (3 negatives), KEEP reader as narrowed LEAD; hard call 12-27 after lived read, six-seed prereg only if lived LEAD.
- 12-25 TU C6: six-seed in-context reader confirm on AWS (~$4): NARROWED, 5/6 P1 (gain +0.08..+0.28), seed 44 fails P1 size + control intrusion; skeptic: not CONFIRM; owner blind 10 reader/3 base/7 tie. Notes: brain/research/2026-12-25-teaching-uncued-use-design.md
- 12-25/26 TU Day 3b: reader in the living brain DEFECT (lived UU R 0.008 vs D 0.034, BW2 recall 7 vs 16 from post-night role swaps; lived instrument has no range); reader v2 (role items + KL anchor) FAIL-WEEKLY (C1 +0.19..+0.28, swaps 0 on keyed rows, s102 recall fails, weekly partly trained on); six-seed lived confirm NOT launched. Notes: brain/research/2026-12-25-teaching-uncued-use-design.md
- 12-26 CS carried RWKV state as carrier: CARRIER NULL (C1-C5 fail; UU 0.036 vs reset 0.026, intrusion +0.29, collapse to echo replies); raw-state carry killed, switch OFF; next: bounded morning-rebuilt state. Notes: brain/research/2026-12-25-teaching-uncued-use-design.md
- 12-26 MG morning gist (self-written bounded text in context) as carrier: GIST NULL, WRITER (G1/G2/G5/G6 fail, target coverage 0.014; G3/G4 pass; skeptic: null stands); switch OFF; TUB hard call 12-27: KEEP with one gated attempt (coverage pre-check, else KILL). Notes: brain/research/2026-12-25-teaching-uncued-use-design.md
- 12-29 RM every-turn reminding (reader v2, seed 42): NULL, READ, cause not isolated (oracle UU .057 bar .25; natural .026 bar .15; broken +.056); switch OFF; skeptic: stronger "carrier is the limit" not established. TUB call record conflicts (12-25 KILL vs MG KEEP). Note: brain/research/2026-12-26-every-turn-reminding.md
- 12-29 BR broken replies (CPU, seeds 42/102, D): intact .55, hip-off .84, adapters-off non-empty .10-.14, present by day 7; base "floor" = unclosed <think> at token cap; skeptic NARROWED. Note: brain/research/2026-12-29-broken-replies-diagnosis.md
- 12-30 DN dream nights v2 (rebuilt nightly adapters, reader v2, seed 42, 3 dev lives): NULL (DISTILL) on S0 (Q -.050/.014); uncued 0/48 hip-off, weekly 3/4 + 5/8; switch OFF; skeptic: teacher vs distill stage not isolated. Note: brain/research/2026-12-26-dream-nights-v2-design.md
