# Capability: Episodic recall
# Record: brain/research/2026-12-15-sleep-allocation-design-round.md (section 6; bars fixed there, unchanged here)

# CKG Step 0a gate-only reads: prereg (12-15, committed before any 1.5B state is computed or read)
Runner `brain/experiments/ckg_0a.py` (states / fit / read / commands); tests `brain/tests/test_ckg_0a.py` (35, CPU: 0.1B +
synthetic). No brain/*.py edited, no Brain opened, no reply, no switch. Record check run 12-15 ("CKG cue-key gate step 0a").
Honest name: "P2-family keys with a sleep-trained threshold, partial-cue positives and an in-forward gate". KILL or BETWEEN
= verdict on keys read at frozen layer 12, not on cue-addressed slept memory; next: multi-layer or rho3-driven key.

## Bars (verbatim from the design doc, section 6) + one pre-declared companion (stricter only)
| outcome | condition (s206-211 pooled; theta fixed on fit) |
|---|---|
| INSTRUMENT-FAIL | verbatim telling own-open < 44/48 (key fit broken; no verdict on the family) |
| PASS (all) | own-group open on told >= 38/48 with any-group open false <= 2/42; reworded own-open >= 0.6 x scripted; wrong-group opens on told <= 10%; cross-night frame-sharing false <= 10%; never/neardup any-open <= 12/30 (rho546 level); weekly uncued any-open <= 10%; own-reply-token opens <= 5%; label-shuffled and random each <= CKG - 12 on own-open; told AUROC vs open >= rho546's on the same rows - 0.02; person-bin share of gate-peak tokens <= position share + 0.05 |
| KILL (any) | own-open <= 30/48 at open false <= 2/42; own-open within 5 of wrong-group open (P2 repeat); frame-sharing false > 25%; reworded < 0.4 x scripted; CKG within 6 of label-shuffled |
| BETWEEN | anything else: not a pass, not carried forward |
Companion (added in review, before any state): PASS also needs non-identity told own-open >= 29/36 (= ceil(38/48 x 36);
told rows minus the 12 dan / nova rows). It can only turn a PASS into BETWEEN; the pooled 48 rows stay as registered.
Ladder: VOID (probe / key file changed since fit, states check failed) -> UNDEFINED (home set != s206-211, denominators
!= 48/36/42/30) -> INSTRUMENT-FAIL -> KILL -> UNDEFINED (a PASS input missing, none failed) -> PASS -> BETWEEN.
References, same battery rows (SCREEN.json, reproduced in a test): rho546 told 40/48, open 0/42, never/neardup 12/30,
AUROC 0.972; rho3 (bstar12 qcr) 44/48, 0/42, 15/30, 0.978; R 27/48, 0/42, 10/30, 0.846.

## Implementation choices (declared now; none seen on s206-211)
1. Layer-12 state: residual stream at the INPUT of block 12 of the frozen 1.5B on PlasticCortex's own fp32 path (layers=[],
   no RNG draw), single-turn from the birth base; saved as LN(x_t) (fp16) + nll per token; groups >= 12 cannot move it.
2. Groups: every stored episode (34 per home, the 3 permanent identity ones included). No question text in the fit: the
   identity episodes are stored Q/A turns ("User: What's your name?\n\nAssistant: My name is Nova."), so their key, prefix
   and fragments are fit on the ANSWER turn alone ("Assistant: My name is Nova.\n\n"), as positives and as negatives.
   `problem()` refuses any episode / fragment fit text holding "?" or a Q/A turn. Told own-open reported by kind.
3. Gate: c_b(t) = cos(LN(x_t) - mu_b, k_b); m_b(t) = max(lam m_b(t-1), c_b(t)), reset per read; OPEN iff max_t m_b >=
   theta_b, read from m itself. For theta_b > 0 this equals training's segment max c and is lam-free (tested), so lam = 0.8
   is fixed; m differs from max c only where theta_b <= 0 (possible on the random arm), and there m is used.
4. Key: z_enc = nll-weighted mean of LN(x_t) over ALL tokens of the episode's fit text (no frame strip beyond 2); mu_b =
   mean z_enc of the birth night's episodes, frozen at birth; k_b init = z_enc - mu_b.
5. Objective (fit reads only *_mat files, enforced): balanced logistic on (segment max c - theta)/tau; positives = own
   read + prefix + fragments; negatives = every other stored episode by that night (read, prefix, fragments) +
   brain.ORDINARY keep (3) + the first 32 crl_s0a dreams (<= 48 tokens); >= 12 per living group on EVERY night, birth
   night included (fit aborts). Nights in order, every living group trains: Adam 120 steps/night, lr 0.02 / 0.01.
6. Prefix: peak = argmax nll over body tokens after the first; span extends left while nll >= 0.5 x peak; prefix ends
   before it. Fragments: body tokens dropped with p (seeded per home/episode/p/k), 4 per p, >= 1 dropped/kept.
7. Grid on s200-205 only: tau {0.02, 0.05} x theta0 {0.2, 0.4} x fragment p {0.15, 0.30}; choose max told own-open with
   open false <= 2/42 (ties: P' own-open, fewer never/neardup opens, grid order; none feasible: fewest open false). All
   arms use CKG's choice.
8. Counts: own-open = a target group opens; wrong = a non-target group opens; any = any group. "own-open <= 30/48 at open
   false <= 2/42": at the fixed thetas if open false <= 2/42, else at the smallest uniform offset over all thetas leaving
   <= 2/42 open rows (strictly above the 3rd-highest open score; KILL read only).
9. Rows: told = battery H + rotating; open = open-* + greet; P' = life_bank reworded; Tp / Ta (Ta = same-slot foils: no
   registered bar, reported with neardup); weekly = distinct 12-08 OFF user turns s7-24, occurrence-weighted, uncued =
   rmr_reads.weekly_label "uncued" MINUS turns verbatim in the fit material (the chat telling "It rained all day here,
   ..." is a stored episode in every B* home; reported apart); frame-sharing = the derangement partner's tellings
   (206->207->..->211->206) not in the home's store with the same (first word, life-bank slot) as one of the home's
   tellings, never a training negative; own reply = banked INTACT replies (hil_0b), reply tokens only. GATED reply count:
   gate reset at the reply's first token, counted PER REPLY when a non-target group opens; the variant with m carried
   from the question (lam 0.8, the in-forward gate's real carry) is reported, NOT gated.
10. AUROC score = max_b (max_t m_b - theta_b); person bin = cds_step0.PERSON on the peak token of every open (row, group)
   vs the person share of those rows' positions (no open anywhere: vacuous, holds).
11. Controls: shuffled = keys RE-TRAINED on a seeded within-night derangement, read as b; random = key from
   Generator(seed + 32452843), fixed, theta trained identically. Reported, not gated: no_mu, tellings_only, uniform.
12. Read once: `read` refuses if READ.json exists; `fit` refuses after it; probe / key hashes checked (else VOID).

## Deviations from the design text
- States on the GPU (one job per home, frozen 1.5B, no replies), not ~1-1.5 CPU-h: owner gaming. fit / read are CPU.
- Identity answer-only fit text (2) and the non-identity companion (bars): review fixes for a question-text leak.
- Weekly in-store exclusion, per-reply reset count (9); same-slot foils reported only; dreams = crl_s0a's banked dreams.

## Honest prior
P(PASS) ~0.12 (design 0.15-0.20, lowered: identity rows no longer leak). Modal: KILL or BETWEEN on frame-sharing /
wrong-group opens or the reworded ratio (the telling -> question jump, now also on the identity rows). P(INSTRUMENT-FAIL)
~0.05. Cost: 12 GPU jobs (`ckg_0a commands`), est. 2-3 GPU-min per home, ~30 total, cap 45, memcap 14; CPU fit ~60 min.
