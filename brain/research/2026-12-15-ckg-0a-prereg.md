# Capability: Episodic recall
# Record: brain/research/2026-12-15-sleep-allocation-design-round.md (section 6; bars fixed there, unchanged here)

# CKG Step 0a gate-only reads: prereg (12-15, committed before any 1.5B state is computed or read)
Runner `brain/experiments/ckg_0a.py` (states / fit / read / commands); tests `brain/tests/test_ckg_0a.py` (33, CPU: 0.1B +
synthetic). No brain/*.py edited, no Brain opened, no reply, no switch. Record check run 12-15 ("CKG cue-key gate step 0a").
Honest name: "P2-family keys with a sleep-trained threshold, partial-cue positives and an in-forward gate". KILL or BETWEEN
= verdict on keys read at frozen layer 12, not on cue-addressed slept memory; next: multi-layer or rho3-driven key.

## Bars (verbatim from the design doc, section 6)
| outcome | condition (s206-211 pooled; theta fixed on fit) |
|---|---|
| INSTRUMENT-FAIL | verbatim telling own-open < 44/48 (key fit broken; no verdict on the family) |
| PASS (all) | own-group open on told >= 38/48 with any-group open false <= 2/42; reworded own-open >= 0.6 x scripted; wrong-group opens on told <= 10%; cross-night frame-sharing false <= 10%; never/neardup any-open <= 12/30 (rho546 level); weekly uncued any-open <= 10%; own-reply-token opens <= 5%; label-shuffled and random each <= CKG - 12 on own-open; told AUROC vs open >= rho546's on the same rows - 0.02; person-bin share of gate-peak tokens <= position share + 0.05 |
| KILL (any) | own-open <= 30/48 at open false <= 2/42; own-open within 5 of wrong-group open (P2 repeat); frame-sharing false > 25%; reworded < 0.4 x scripted; CKG within 6 of label-shuffled |
| BETWEEN | anything else: not a pass, not carried forward |
Ladder: VOID (probe / key file changed since fit, states check failed) -> UNDEFINED (home set != s206-211, denominators
!= 48/42/30) -> INSTRUMENT-FAIL -> KILL -> UNDEFINED (a PASS input missing, none failed) -> PASS -> BETWEEN.
References, same battery rows (SCREEN.json, reproduced in a test): rho546 told 40/48, open 0/42, never/neardup 12/30,
AUROC 0.972; rho3 (bstar12 qcr) 44/48, 0/42, 15/30, 0.978; R 27/48, 0/42, 10/30, 0.846.

## Implementation choices (declared now; none seen on s206-211)
1. Layer-12 state: the residual stream at the INPUT of block 12 (after blocks 0..11) of the frozen pretrained 1.5B, on
   PlasticCortex's own fp32 _tmix / _cmix (layers=[]: no adapter, no RNG draw), single-turn from the birth base (BIRTH
   read on the same path). Saved as LN(x_t) (no affine, fp16) + frozen nll per token. Groups at layers >= 12 cannot move it.
2. Groups: every stored episode (34 per home, 3 permanent identity ones included: the hippocampus's record is the tag).
   The identity episodes hold H dan/nova question text in their own stored text: told own-open is also reported by kind.
3. Gate: c_b(t) = cos(LN(x_t) - mu_b, k_b); m_b(t) = max(lam m_b(t-1), c_b(t)), reset per read; OPEN iff m_b >= theta_b.
   With a reset and theta > 0 the row open is lam-free (tested), so lam = 0.8 is fixed and enters the reply-carry report only.
4. Key: z_enc = nll-weighted mean of LN(x_t) over ALL tokens of the episode's own read (no host frame strip); mu_b = mean
   z_enc of the birth night's episodes, frozen at birth; k_b init = z_enc - mu_b.
5. Objective (no question text; fit reads only *_mat files, enforced): balanced logistic on (segment max c - theta)/tau;
   positives = own read + prefix + fragments; negatives = every other stored episode by that night (read, prefix,
   fragments) + brain.ORDINARY keep (3) + the first 32 crl_s0a dreams (frozen cortex's own "User:" turns, <= 48 tokens);
   >= 12 per group enforced (fit aborts). Nights in order, every living group trains: Adam 120 steps/night, lr 0.02 / 0.01.
6. Prefix: peak = argmax nll over body tokens after the first (onset excluded); span extends left while nll >= 0.5 x peak;
   prefix ends before it. Fragments: body tokens dropped with p (seeded per home/episode/p/k), 4 per p, >= 1 dropped/kept.
7. Grid on s200-205 only: tau {0.02, 0.05} x theta0 {0.2, 0.4} x fragment p {0.15, 0.30}; choose max told own-open with
   open false <= 2/42 (ties: P' own-open, fewer never/neardup opens, grid order; none feasible: fewest open false). All
   arms use CKG's choice.
8. Counts: own-open = a target group opens; wrong = a non-target group opens; any = any group. "own-open <= 30/48 at open
   false <= 2/42": at the fixed thetas if open false <= 2/42, else at the smallest uniform offset over all thetas leaving
   <= 2/42 open rows (strictly above the 3rd-highest open score; KILL read only).
9. Rows: told = battery H + rotating; open = open-* + greet; P' = life_bank reworded; Tp / Ta (CRL; Ta = the same-slot
   foils, no registered bar: reported with neardup); weekly = distinct 12-08 OFF user turns s7-24, single-turn from base,
   occurrence-weighted, uncued = rmr_reads.weekly_label "uncued" MINUS turns verbatim in the home's store (the chat telling
   "It rained all day here, ..." is a stored episode in every B* home; reported apart); frame-sharing = the derangement
   partner's tellings (206->207->..->211->206) not in the home's store with the same (first word, life-bank slot) as one
   of the home's tellings, any-group open, never a training negative; own reply = banked INTACT replies (bstar_reply rr =
   hil_0b banked), reply tokens only, gate reset at the reply, counted PER REPLY when a non-target group opens (stricter
   than per token; with-carry variant reported).
10. AUROC score = max_b (max_t c_b - theta_b); person bin = cds_step0.PERSON on the decoded peak token of every open
   (row, group) over all probe rows vs the person share of those rows' positions (no open anywhere: vacuous, holds).
11. Controls: shuffled = keys RE-TRAINED (init, positives, negatives) on a seeded within-night derangement pi, read as b;
   random = key from Generator(seed + 32452843), fixed, theta trained identically. Reported, not gated: no_mu,
   tellings_only (graft b), uniform pooling; frame vs content of peaks (frame = ids in every episode read).
12. Read once: `read` refuses if READ.json exists; `fit` refuses after it; probe / key hashes checked (else VOID).

## Deviations from the design text
- States run on the GPU (one job per home, frozen 1.5B, no replies), not ~1-1.5 CPU-h: owner gaming, 1.5B never on CPU
  now. fit / read are CPU.
- Weekly in-store exclusion and per-reply counting (9); same-slot foils reported, not barred (none registered).
- "banked dream replies where recorded" = crl_s0a's banked dreams (the only dreams banked for these homes).

## Honest prior
P(PASS) ~0.15 (design 0.15-0.20). Modal: KILL or BETWEEN on frame-sharing / wrong-group opens (P2 keys fired on wrong-slot
questions 8-12/12 on " My"; frozen-layer content shared by "My X is called Y" tellings) or on the reworded ratio (the
telling -> question jump). P(INSTRUMENT-FAIL) ~0.05 (verbatim is in-sample). 0.1B smoke (layer 6, s200, plumbing only,
not evidence): CKG told 4/8, open 0/7, frame 9/11, replies 13/20. Cost: 12 GPU jobs (`ckg_0a commands`), est. 2-3
GPU-min per home, ~30 GPU-min total, cap 45, memcap 14; CPU fit ~60 min (120 fits), read ~2 min.
