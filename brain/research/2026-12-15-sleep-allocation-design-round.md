# Capability: Episodic recall
# Record: brain/research/2026-12-13-crl-s0a-prereg.md

# Sleep-side allocation round (12-15): per-fact cue-wired groups grown at sleep; three designs, skeptics, pick
Read-only round; no GPU (owner gaming); only this file written. Sources: [CRL] 2026-12-13-crl-s0a-prereg.md, [HIL]
2026-12-13-hil-0b-prereg.md (+ addendum), [TQS] 2026-12-15-told-question-selector-round.md, a record ledger, a literature
pass, three designs each with a fresh-context skeptic. Held: no host English rule, no voice / speaker / pronoun / frame
lever (11-27 stop line), six seeds before any claim.

## 1. Owner grant and why
Owner 12-15, verbatim: "Approved, take the second sleep slot for that". The 2nd sleep-side blurting slot goes to
ACTIVITY-DEPENDENT ALLOCATION AT SLEEP: each told fact gets its own small, cue-wired synapse group, grown at sleep, so slept
knowledge is expressed only when its cue is present.
Why. [CRL] post-hoc: the slept on-off covert state points at the asked episode 5/96; the FROZEN cortex's own deep change
57/96. The global slept adapters carry the facts but are not cue-addressed, so every wake-side gate on slept signals
(ERM, erm_r, COIN, CRL) cannot select. [HIL]: licensing slept terms per turn kills the leaks (intrusions 21 -> 1, fox told
5/6 -> 1/6; oracle told-row licence ci 35 vs INTACT 4), but B* covers 33/48 told rows and g=0 turns change the carried
state. [TQS]: rho-family reads are the only offline selectors; RMR (wake-side, no slot) is queued behind a reads gate.
The binding has to be WRITTEN at sleep and READ from the frozen cortex. That is this round.

## 2. Ledger lessons (what any per-fact group must not repeat)
- 11-29 engram allocation (masked write, dense read): worse (recall 5,3 vs 10,9 at higher KL). Sparse is not enough; the
  READ must be cue-gated.
- P2 silent slots (12-03): keys fired on wrong-slot / never-told questions 8-12/12 at both scales, on " My". RSE 1-2/12.
- SSR: forced gain 1 restores the trace (+1.34/+1.14 nats); gradient refill (~0.28) too weak. Verbatim telling +3.1
  nats/token vs question cue +0.67: the telling-to-question jump is THE risk. VOID for missing same-slot foils.
- RGR KILL (confab floor grows with nights); UGE-CR STOP (frame-sharing telling 2.07 vs own-min 2.06); RFG 0/1236
  false raises but later blocks unrecognisable; fetch alone is frame-fooled.
- CDS STOP: deposit lands on " I" / " My" / "User:" (person share 0.19/0.21 vs position 0.093): a pronoun lever. 0.1B
  uncued probe vacuous: no 0.1B evidential gate without a positive control.
- HIL: g=0 turns alter carried state. BSH: night-seed attractor (14/58 rows), dream PERSON skew 0.41 vs 0.22.
Reusable: FrozenBlock gains + exact skip (`plastic_cortex.py:29-75`, `_cmix` 207-243), freeze_block's own generator,
UGE-CR retirement (32/32), deposit_map, BSH meter, HIL fixtures s200-211, toldlic, rho546 / rho3. Gap: BLOCK_CAP=5.

## 3. Literature (from memory except NDP; re-check before any citation leaves this file)
- Engram allocation by CREB / excitability with lateral inhibition, 10-20% winners; co-allocation within ~6 h (Han 2007,
  Zhou 2009, Yiu 2014, Rashid 2016, Josselyn & Tonegawa 2020). Predicts: competition -> cue-specific; dense -> global
  (exactly CRL 5/96). Same-session facts may share units: measure it.
- Dentate gyrus pattern separation, 2-5% active (Leutgeb 2007; Sahay 2011): a block can be the sparse code of its cue.
- Tagging and capture (Frey & Morris 1997), selective sleep replay (Diekelmann & Born 2010): tag at encode (hippocampal
  episode), capture at sleep only into the tag's group. Our global adapters are the gist-transformed state.
- Dendritic / context gating: Poirazi & Mel 2001; XdG (Masse 2018), PackNet, HAT: PLUMBING (HIL oracle = XdG here).
- NDP (Najarro et al. 2023, arXiv:2307.08197, checked): local growth, activity-INDEPENDENT (its own stated limit).
  Progressive nets (Rusu 2016), DEN (Yoon 2018): per task, not per fact; our night blocks already are such columns.
- Per-fact side memories, all PLUMBING: GRACE (Hartvigsen 2023; keyed codebook + deferral radius, closest ML analogue),
  WISE (2024), MELO (2024), MoLE / LoRAHub routing, kNN-LM (2020), ROME/MEMIT (rank-1 per-fact write). Prediction for all:
  cue-specific iff the router is accurate; leaks = router false positives (our B* coverage problem in another form).
Novel element to defend: the group, its key and its threshold are grown and trained by the brain's own sleep replay
(tagged episodes, partial-cue completion, night competition), read in-forward from the frozen cortex below every slept
term; no host key store, no edit-time write, no wake-side router.

## 4. Three designs, skeptic verdicts, fixes
**CREG, cue-recruited engram groups.** Free pool of P=256 candidate receptors (seeded generator); at sleep each told
episode recruits the top-4 by excitability E_u = mean_t ReLU(a_u'x_t) - rho*recent_u (refractory = explicit separation);
x_t = frame-removed (mean-subtracted, normalised) state at layer 12; per-token persistence s_e, soft WTA g_e = s^4/(sig^4 +
sum s^4); rank-2 key-path terms above layer 12; contrastive gate loss (positives: telling + partial-cue fragments;
negatives: other tellings, keep, dreams). Prior 0a ~0.20. Skeptic PARTLY: (1) 0a bar 36/48 is below rho546 (40/48 at
0/42), so a pass adds nothing; held-out s206-211 used for tuning; 25-35 gap. (2) circular start (random receptors -> g<eps
-> no gradient; needs a declared warm start); mu updated at sleep drifts old receptors; persistence can re-fire on the
brain's own reply. (3) bars pass by construction (eval-only shuffle ~chance; open false met by raising theta; intrusions
met by a gate that never fires). Fixes: AUROC + told-hit at fixed open-false, head-to-head with B*; paraphrase and
cross-night frame-sharing foils; person bin on firing tokens and on the write; mu frozen at birth; scaffolds declared;
oracle-gate-on and gate-off arms; equal-parameter global adapter.

**CAG, cue-answer co-activity growth.** NDP-like local rule run in replay (forward and reverse): eligibility E_i = sum
lambda^|s-t| h_i(t) u(s) over the top-q surprise tokens; night z-score across facts (frame units cancel); grow top-k (~2%
of 8192) cue synapses, prune below eps; BCE gate against other tellings and dreamed foils; leaky-max gate carries the cue
into the reply; rank-1 writes at 8 layers above l_c. Prior P1 ~0.35, full ~0.15. Skeptic PARTLY: (1) gate trained on
tellings, tested on questions that lack the answer token; P1 60/96 barely above the frozen read's 57/96; (2) false-open
not controlled for ~40 groups x leaky max x nights, no recycling; (3) eval-only shuffle and zero-step sham pass by
construction; random allocation must share the learned gate; P4 measured at gate peaks, not at the write. Fixes: train
the gate's positive side on brain-generated asks / paraphrases; any-group false-open with decay-bounded lambda; two nights;
retrained-label shuffle; person bin of the write delta at reply tokens; declare the told tag and surprise selection.

**CKG, cue-keyed engram groups (minimal).** Reuse synapse_blocks: one growing "fact stack" FrozenBlock above L_key=12;
each tagged episode gets r=2 rank units (A from the top-2 principal directions of its encoding k_in / h: excitability);
key k_b = z_enc - night mean (surprisal-weighted, LN'd L_key state); gate g_b = sigma((cos(z - mu, k_b) - theta_b)/tau)
drives those units' gains; k_b, theta_b trained by the sleep CE + keep-KL objective itself (a group lowers CE only on its
own episode and pays KL elsewhere). Hippocampus = tagger and teacher at sleep only; at wake the cortex addresses its own
groups, so B* coverage does not cap it. Prior ~0.25. Skeptic PARTLY ("P2 keys plus a trained threshold", not a new
family): (1) telling-only gate signal, ~8 same-night negatives, scripted questions only; (2) heard turn read groups-off,
reply groups-on = the HIL carry-state defect; zeroing the global adapter below 12 breaks INTACT as comparator; rank 2 may
not hold the fact; (3) surprisal weighting is an implicit frame lever on the key side; all-gates-on KILL arm trivial.
Fixes: question-side signal; paraphrase + frame-sharing + same-slot foils, >= 12 negatives per group; same gate schedule
in sleep and wake with a carry check; uniform-weight ablation; INTACT restricted to layers >= 12 at equal rank; r=2 and
r=8 arms; scaffolds declared; fresh seeds for confirm.

**Common verdict.** All PARTLY, one binding unknown: does a key learned from tellings at a frozen mid layer select the
asked fact on QUESTIONS and rewordings, shut on frame-sharing tellings, chat and own reply? A gate-only read decides it.

## 5. Ranking and PICK
Score = (weekly-transcript progress if PASS) x (honest P(PASS) after fixes) / cost. Progress if PASS is the same for all
three and high: uncued fox / feelings / story turns run the frozen cortex (the HIL oracle shape) with no wake-side router.

| design | progress if PASS | P(0a gate pass) after fixes | build cost to 0b | note |
|---|---|---|---|---|
| CKG + grafts | high | ~0.15-0.20 | lowest: FrozenBlock gains reused, one gate module | key learned by the sleep loss itself |
| CREG | high | ~0.15 | medium: receptor pool, WTA, refractory, new path | most hand-set scaffolds (eps, s^4, rho, mu) |
| CAG | high | ~0.10 | highest: bidirectional eligibility, grow/prune, BCE | P1 bar barely above frozen 57/96 |

**PICK: CKG, with grafts from CREG and CAG** (call it CKG): (a) per-token causal, decay-bounded gate computed in-forward
from the frozen L_key state, m_b(t) = max(lam*m_b(t-1), cos(LN(x_t) - mu_b, k_b)), g_b = sigma((m_b - theta_b)/tau), the
same in sleep and wake (no groups-off heard turn, so no carry-state switch; CAG/CREG); (b) partial-cue positives:
prefixes of the telling cut before its frozen-surprise peak span, plus token-drop fragments (hippocampal pattern
completion; no host template, no question text; CREG); (c) mu_b frozen at birth per group (CREG skeptic); (d) negatives:
the night's other tellings, keep set, banked dream replies where recorded, >= 12 per group. Honest name: "P2-family keys
with a sleep-trained threshold, partial-cue positives and an in-forward gate". Step 0a below is a verdict on that key
family for all three designs.

## 6. Registered Step 0 (plan; its own prereg file is written before any build, bars unchanged)
**Step 0a, gate-only reads, CPU now (no GPU, no brain writes, scratch `_scratch/alloc/`).** Frozen 1.5B run to layer 12
on CPU (nice, `tools/memcap.sh` once `tools/mem_ok.sh` allows; ~1-1.5 CPU-h for ~12 homes x ~250 texts x ~40 tokens).
Homes: fit s200-205 (all hyperparameters: lam, tau, theta init, fragment rule), read s206-211 ONCE, untouched. Keys and
thresholds fit by the declared gate objective on positives (b) and negatives (d) only; no question text in the fit.
Read rows (s206-211): own told questions (48), CRL P' reworded told, open (42), never/neardup (30), same-slot foils,
cross-night frame-sharing tellings (another home's telling with the same frame, fixed derangement 206->207->..->206,
never a training negative), 12-08 weekly OFF user turns (seeds 7-24), and the brain's own banked reply tokens (hil_0b).
Arms: CKG; label-shuffled CKG (keys RE-TRAINED on shuffled episode labels); size-matched random (random key, theta
learned identically); no-mu; tellings-only positives (tests graft b); uniform-weight pooling. References on the same
rows: rho >= 0.546, rho3 >= 0.285, cortex R >= 2.788. Positive control: verbatim telling opens its own group.

| outcome | condition (s206-211 pooled; theta fixed on fit) |
|---|---|
| INSTRUMENT-FAIL | verbatim telling own-open < 44/48 (key fit broken; no verdict on the family) |
| PASS (all) | own-group open on told >= 38/48 with any-group open false <= 2/42; reworded own-open >= 0.6 x scripted; wrong-group opens on told <= 10%; cross-night frame-sharing false <= 10%; never/neardup any-open <= 12/30 (rho546 level); weekly uncued any-open <= 10%; own-reply-token opens <= 5%; label-shuffled and random each <= CKG - 12 on own-open; told AUROC vs open >= rho546's on the same rows - 0.02; person-bin share of gate-peak tokens <= position share + 0.05 |
| KILL (any) | own-open <= 30/48 at open false <= 2/42; own-open within 5 of wrong-group open (P2 repeat); frame-sharing false > 25%; reworded < 0.4 x scripted; CKG within 6 of label-shuffled |
| BETWEEN | anything else: not a pass, not carried forward |

Report: graft (b) / no-mu deltas; frame vs content attribution of m_b peaks; rows CKG opens that rho546 misses. KILL or
BETWEEN = verdict on keys read at frozen layer 12, not on cue-addressed slept memory; next: multi-layer or rho3-driven key.

**Step 0b, GPU (only after 0a PASS; W 3090 when free; every job via `tools/gpu_queue.sh` under `tools/memcap.sh`).**
Decision homes fresh s212-217 if built for RMR, else s206-211 with contamination declared (PASS = "lead" only). Two CKG
nights per home, night-1 groups live in night 2. Arms: INTACT; INTACT restricted to layers >= 12 at equal parameters
(capacity control); CKG r=2 and r=8; label-shuffled CKG (retrained); size-matched random with the identical learned gate;
gate forced off (A0 floor); oracle gate on told rows (toldlic analogue); toldlic on INTACT (ceiling, report); live rho546;
damp:0.5 frontier. Guards: same-slot foils, confabulation floor per night, never-told foil set, BSH meter, person bin of
the write delta at reply tokens per group (deposit_map). Lesion: zeroing the asked group changes the reply on its told
question on >= 4/6 homes AND zeroing a non-asked group does not (loudness control).
PASS (all): intrusions <= 0.30 x INTACT with content >= 0.7 x INTACT content (a shut gate cannot pass); fox told <= 1/6;
ci >= max(damp:0.5, rho546 live, equal-parameter INTACT) + 3; ci >= shuffled + 5 and >= random + 5; ci > INTACT on >= 5/6
homes; night-2 intrusions <= 0.30 x INTACT night 2; person bin <= position share + 0.05; no attractor on BSH; lesion as
above. KILL (any): intrusions > 0.60 x INTACT; content < 0.5 x INTACT; shuffled within 3; random within 2. BETWEEN else.
Estimate ~2.5 GPU-h (2 nights x 6 homes x ~6 min + ~11 arms x 6 homes x ~0.7 min + checks), cap 3. PASS -> six canonical
seeds (42/43/44/100/101/102) under land-result before any claim.

**Build list (default OFF, byte-identical when off; CPU tests before any GPU job).**
1. Step 0a needs only: `brain/experiments/ckg_0a.py` (subcommands states / fit / read; frozen forward to layer 12,
   cached states in `_scratch/alloc/`, no Brain writes) + `brain/tests/test_ckg_0a.py` (fit uses no question rows;
   s206-211 read once, hashed).
2. For 0b: `Brain(synapse_blocks="facts")` (default None): one growing fact-stack FrozenBlock above L_key, per-group
   rank units; raises with sleep_downscale / sleep_route / block_recog / expression_mode; BLOCK_CAP not binding; UGE-CR
   retirement frees units (port from `claude/uge-cr-1210`).
3. `brain/fact_gate.py`: k_b, mu_b (frozen at birth), theta_b; per-token causal gate inside `_cmix` for layers >= 12;
   exact skip at g <= eps; allocation and gate loss at sleep from the block's own generator (no global RNG draw).
4. `brain/SCAFFOLDS.md` entry: L_key, cos/sigma/tau form, eps skip, lam bound, fragment rule, warm start (gate forced 1
   on own replay for the first N steps), told tag = the hippocampus's own episode record.
5. `brain/tests/test_fact_groups.py`: unset == "facts" with no groups (output + full-state hash); all g=0 == frozen
   cortex bitwise; all g=1 == sum of groups; layer-12 read unchanged by groups; k, theta get gradients; RNG untouched.
6. Runner `brain/experiments/ckg_0b.py` (checks / home / read) and `ermr_gpu_checks ckg` in the code-sha gate.
