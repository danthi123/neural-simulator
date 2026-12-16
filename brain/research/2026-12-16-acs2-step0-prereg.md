# Capability: Episodic recall (cue-addressed slept memory; blurting)
# Record: brain/research/2026-12-16-blurting-stocktake.md (Rank 2, section 6); 2026-12-13-blurting-research-round-2.md (ACS and its skeptic)
# Expected-fail: likely (prior GO about 0.05). Most likely failure: the gate learns "telling form vs lived request" and the never-told-question key control (Qa') or the frame-only control matches it, or the CRL address stays near 5%.

# ACS-2 Step 0 prereg (12-16): a conjunctive slept store, gated by the cortex's own matrix memory and trained jointly at sleep

**STATUS: REGISTERED (before data), 2026-12-16.** Two fresh skeptics reviewed the draft. Every fix and how it was
handled is in section 13. Nothing has been built or run. Bars, homes and arms below are fixed before any data. Any
change needs a dated amendment committed before the registered home (s206) runs.
**Amendment 1 (12-16, before any GPU data): section 14** (review fixes; no bar value changes).

**NEEDS (owner, not blocking this Step 0):**
1. May a later step hold lived requests on the "Assistant:"-frame continuation (frozen sample, loss on the answer
   positions)? The q_own refusal (12-10) was an assistant-frame move, so this Step 0 does NOT use that form. It uses a
   heard-text-only hold (section 2). Until the owner rules, the "Assistant:" form stays barred.
2. Does a sleep-trained, cue-wired gate on the slept adapter fall inside the 12-15 grant ("Approved, take the second
   sleep slot for that")? Neither skeptic found it outside the grant. This Step 0 is a measurement with a default-OFF
   switch and changes nothing the brain does by default. Any step beyond Step 1 waits for this ruling.
3. Any later default-flip talk needs a ruling on the answer rate first (bar S8/G8 below covers Step 0 only).

Paths are relative to the worktree `/home/dant123/Projects/sim/_scratch/wt-mixday`. **This Step 0 runs on the
workstation only** (dant123-wk, RTX 3090), from this worktree. The B* homes live under the untracked
`_scratch/brainv2/aws/` of this worktree. The provisioner does not ship them, and they are not in the main checkout.

## 0. Record brief (before-build step 0)

- **What we know.**
  - Sleep writes each telling as a cue-free prior into dense rank-8 channel-mix adapters (stocktake section 2).
  - CRL: the slept on-off state points at the asked episode on only 5/96 told questions. The frozen cortex's own deep
    change does so on 57/96 (`2026-12-13-crl-s0a-prereg.md` Result).
    - Lens (c): the per-seed files `brain/experiments/results/crl_s0a/s200.json` .. `s211.json` record host dant123-wk.
      `crl_s0a/POOLED_READ.json` records no host. The 5/96 and 57/96 are sums over those per-seed workstation files.
  - Every gate that reads the slept term, or is fed from the hippocampal index, has failed. 22 levers so far.
  - CKG (12-15): a frozen layer-12 key with a sleep-trained threshold was KILLED. Own-open was 22/48, frame-sharing
    false opens 49%, and the gate peaked on person tokens (0.28 vs a position share of 0.096).
    - FLAG, lens (c): `ckg_0a/FIT.json` and `ckg_0a/READ.json` record no host. The CKG numbers are host-unknown and are
      cited only as design motivation, never as a comparator.
- **What is new here.**
  - The gate is computed in-forward from each layer's own RWKV WKV matrix state S_t (the fast k->v memory). It is not
    computed from the hidden state or from token embeddings.
  - The gate and the adapter are trained **jointly** by the same sleep loss.
  - Positives are the replayed tellings.
  - Negatives are the night's own lived non-told turns, held to the frozen readout on **their own heard text only**
    (no "Assistant:" frame, no continuation, no reply tokens).
  - The same gate runs at sleep and at wake, so there is no switch between a heard turn and the reply.
- **Prerequisites.**
  - Met: the 1.5B cortex; the 2nd sleep-side slot (owner 12-15, "Approved, take the second sleep slot for that"; scope
    in NEEDS 2); B* homes with day-start snapshots; the CRL address idea; the sleep guard's (prefix, continuation) KL path.
  - MISSING: replay cue form. PREREQUISITES.md line 53 says "Readiness: NOT-READY. A form-limit NEGATIVE ... is the
    expected failure". This design tries to supply a cue-conditioned write through a learned gate rather than through
    the replay text.
  - MISSING: a paraphrase-robust cue and near-duplicate separation (line 24).
  - MISSING: the self/other tag.
- **Expected outcome and prior.** STOP is the expected outcome, with GO at about 0.05 on all lines together.
  - The stocktake gave about 0.15 for the class. The ACS skeptic gave about 10% for its Step 0.
  - The key control (Qa'), the GATE2 noise pair, the HID control and the two read windows added in section 13 make GO
    harder than the draft's 0.08.
- **Record check** (run 12-16; output in section 12). The lever count is 22 on one defect, so the research gate has
  fired; the stocktake (12-16) is that gate's output and this is its Rank 2. Known in-house relatives:
  - ACS (12-13, designed, never run);
  - CREG and CKG (12-15; CKG KILL);
  - SIRH (12-08, a hold, VOID/STOPPED);
  - HFC "mask" (12-03);
  - 11-29 engram allocation (a masked write with a dense read).
  - None of them gated the slept adapter from S_t, trained jointly.

## 1. Closest priors and what is novel

The four arXiv IDs were checked on arxiv.org on 12-16 (title and first author match).

- **Mixture-of-LoRA routers with deferral: ELDER (Li et al., arXiv:2408.11869) and LEMoE (Wang et al.,
  arXiv:2406.20030).**
  - A router computed from the hidden state picks or gates LoRA experts.
  - Their known failure: rephrases fall outside the router, and gated-off knowledge is gone. This is the
    rephrase-vs-locality trade, the same as our B* coverage problem.
- **Memory layers at scale (Berges et al., arXiv:2412.09764).** A trainable sparse key-value lookup inside the network.
  The keys address a static parameter table from the hidden state.
- **Sparse memory finetuning (Lin et al., arXiv:2510.15103).** Only the memory slots that the new data activates far
  more than pretraining data are updated, which limits forgetting. That is selection at the WRITE, by activation
  statistics.
- **Engram allocation.**
  - Biology: CREB/excitability-biased allocation with lateral inhibition (Han 2007; Josselyn & Tonegawa 2020).
  - Context-dependent gating: XdG (Masse 2018).
  - GRACE: a keyed codebook with a deferral radius.
  - All of these are plumbing.
- **What is novel (the claim under test).**
  - Prior routers read the hidden state, memory layers read a static table, and allocation is a hand-set mask.
  - Here, the expression gate of the slow slept store reads the recurrent cortex's own fast associative memory (S_t,
    which is written by the heard turn itself).
  - It is learned jointly with the slow store's content by the offline consolidation loss. The contrast is between
    replayed tellings and the same day's lived requests the hippocampus did not recognise.
  - It runs in the same forward at sleep and at wake.
  - The pieces (sigmoid gate on LoRA rank units, a KL hold) are plumbing. The S_t read is the only new part. The
    FRAME, HIST, BOW and HID arms test exactly that part.
    - If HID matches GATE, the claim narrows to "a jointly trained hidden-state router", the known MoLoRA router.
    - If HIST or BOW match GATE, it narrows to "a jointly trained history gate".
    - In either case the result says only that the S_t read adds nothing measurable over that input here, not that no
      new read exists.

## 2. Mechanism (switch `Brain(slept_gate=None)`, default OFF)

Notation: layer l, heads H, head size N, C = H·N, adapter rank r = 8. S_t^l is the (H, N, N) WKV state after token t's
write (the state `_tmix` reads with `state @ r[t]`). The RWKV state slots per layer are 3l (tmix shift), 3l+1 (WKV
matrix) and 3l+2 (cmix shift).

**Gate (modes "wkv" and "wkv_frame").**
- Per layer: a learned query q_l of shape (H, N), drawn from the gate's own `torch.Generator` seeded
  `sleep_seed + GATE_SEED_OFFSET` at scale 1/sqrt(N). Also W_l of shape (C, 2r), initialised to zeros, and b_l of
  shape (2r,), filled with GATE_B0.
- Per token:
  - u_t = (S_t^l @ q_l).flatten() (C values). S_t is detached, so no gradient flows into lower layers through the gate
    input.
  - z_t = layer_norm(u_t) @ W_l + b_l, with no affine on the layer norm.
  - (g_k, g_v) = sigmoid(z_t), split 8 + 8.
- In `_cmix` at layer l:
  - pre = k_in @ K + ((k_in @ A_k) * g_k) @ B_k
  - h = relu(pre)^2
  - out = h @ V + ((h @ A_v) * g_v) @ B_v
- The gate multiplies every slept low-rank term: the whole adapter, all nights' content. It runs at sleep and at
  wake. At wake the speaking forward is T = 1 per token with the carried state, so S_t is the true carried memory.
- Initial gate: sigmoid(4.0) = 0.982 everywhere (W = 0).

**Negatives (all slept_gate modes, including "ungated"): a heard-text-only hold.**
- With the switch on, `Brain.hear` appends the heard text of every turn where `_is_telling(text)` is False to a host
  day buffer. It stores the heard text only, never the reply.
- At night start, before the replay RNG fork, the buffer is filtered:
  - by the brain's own recollection, exactly as SIRH's U selection does: a turn is dropped if
    `recollection.bstar(..., BAR_BY_SIZE["1.5b"])` fires, or if `recollection.weighted_winner_permanent` is True;
  - by a declared host exclusion set `Brain.slept_gate_exclude` (a set of stripped texts; default empty). The harness
    fills it before the day with (a) every day-4 schedule turn whose kind is `sameday` or `remention` or whose `item`
    is in the life's ledger, and (b) every read-row text of section 5 (P, P', U, Tp, Ta, Qa, Qa', N, SELF prompts).
    This is a teacher label (scaffold row 3); in the s206 day 4 it removes the told question "What was the guard
    called who shut the train doors on me?" (e01) and the greet "Good morning! How are you?" (a U read row).
- Each kept turn t becomes a guard pair (prefix, continuation) = ("User:", " " + t). The hold is on the positions that
  predict the heard text's own tokens. There is no "Assistant:" frame, no frozen sample and no reply token.
- The pairs join `sleep()`'s existing `guard` list at `guard_weight=None`, which means kl_weight, 3.0 at 1.5B. The
  existing guard term is forward KL(frozen || slept), batchmean, on the positions that predict the continuation. Its
  draw comes from `grng`, so the replay and keep draws are unchanged.
- No loss reads any reply token: not the brain's own, not the frozen cortex's. The q_own form refused on 12-10 does not
  appear, and neither does the "Assistant:"-frame hold (NEEDS 1).
- The buffer is cleared once the night has consumed it.

**Arm-specific gate inputs (one variable each).**
- "ungated": negatives on, no gate module (g = 1 exactly). This is the comparator.
- "wkv_frame" (the FRAME arm, the frame-only scrambled control).
  - It is GATE, except that at the replay positive's forward only, the gate input of every layer comes from a DONOR
    telling of the same night. The donor is read in a no-grad forward from the same base, and its positions are mapped
    by relative position: idx_t = min(T_d - 1, floor(t · T_d / T_i)).
  - "The night's replay order" = the index order of the episode list passed to `sleep()` (not the random draw order).
    Donor of episode i: the next non-permanent episode in that list, cyclically. This is a fixed derangement with no
    RNG. Permanent episodes keep their own input.
  - Result: the gate sees the telling frame with the wrong content. The keep term and the negatives are unchanged.
- "hist" (the history-matched baseline).
  - u_t = sum over s <= t of lam_l^(t-s) · (1 - lam_l) · e_s, where e_s = `z["emb.weight"][token_s]` and lam_l is a
    single scalar per layer: the channel mean of exp(-0.606531 · sigmoid(z[att.w0])). That is the layer's static WKV
    decay, computed once at attach.
  - Same recency profile as S_t, no k->v association.
- "bow" (the bag-of-words baseline): u_t = the mean of e_s over s <= t, with no order.
- "hid" (the hidden-state router baseline, the MoLoRA form): u_t = the layer's own `_cmix` input x_t (the C-vector
  that enters the channel mix at token t), detached. A contextual causal read without the k->v matrix.
- HIST and BOW restart at each forward call. Every training forward and every gate or address read in this prereg is
  one teacher-forced forward from the birth base, so their history is complete there.
  - At wake speaking (T = 1 per token) they lose history.
  - So their wake recall, abstention and intrusion numbers are report-only, and no bar uses them. HID and GATE keep
    full history at wake through the carried state.
- W, b (and q for wkv) are trained in a second Adam group at GATE_LR = 1e-3. Adapters stay at the night's lr,
  5e-4.

**Byte-identical when off (slept_gate=None).**
- No parameter, no state_dict key, no `lived_turns.json`, no RNG draw.
- `_tmix`, `_cmix` and `_forward` enter no new branch.
- `sleep()` gets an empty guard and the single-group Adam, as today.

## 3. Host-decision declaration (scaffold rows added to `brain/SCAFFOLDS.md` with the build)

1. **Slept gate.**
   - Form: sigmoid(LN(u_t) W_l + b_l) per rank unit, with the input detached.
   - Constants: GATE_B0 = 4.0, GATE_LR = 1e-3, and the gate init generator.
   - It is trained by the same declared gradient trade as row 10, and it replaces nothing yet.
   - Replace with: a local plasticity rule on apical/context synapses.
2. **Lived-turn day buffer.** The host keeps the heard text of the day's non-telling turns until the night.
   - It reuses `_is_telling`, an existing scaffold row.
   - Replace with: the day's own lived non-episode experience reinstated by the brain. That is row 13's target, and
     this row is a partial step toward it.
3. **Negative selection and hold.**
   - Selection: B* and the permanent winner, the brain's own recollection, as SIRH, plus the host exclusion set
     `slept_gate_exclude` (a teacher label: told-item questions by ledger/kind, and read-row texts). Replace with: the
     brain's own recognition of told content.
   - Hold: the existing guard KL at kl_weight on the heard text's own positions. No new weight, no reply.
4. **Control modes "wkv_frame", "hist", "bow" and "hid".** These are measurement controls inside the switch and never
   a default. They are kept by the same rule as `deposit_bonus`.
5. **World (harness, not Brain).** The re-lived day 4 adds 13 lived open requests (section 5). This is the world talking
   to the brain, which CLAUDE.md allows as host code.

**Carve-out and stop line.**
- Replay texts, targets, the speaking frame and the commit format are unchanged.
- The negatives use only the "User:" prefix of the existing frame. The "Assistant:" frame is not used (NEEDS 1).
- The gate has no speaker, pronoun or role input.
- The 11-27 perspective stop line is not touched.
- The 12-15 slot scope is NEEDS 2 (not blocking a default-OFF measurement).

## 4. Arms (one variable per arm)

| arm | Brain kwargs | differs from its comparator in |
|---|---|---|
| UNG | `slept_gate="ungated"` | (comparator) today's night plus the lived negatives |
| UNG2 | `slept_gate="ungated"`, `sleep_seed = seed + 1000` | night seed only: the ungated noise floor |
| GATE | `slept_gate="wkv"` | the WKV gate, trained jointly (vs UNG) |
| GATE2 | `slept_gate="wkv"`, `sleep_seed = seed + 1000` | night seed and therefore gate-init seed: the gated noise floor (vs GATE) |
| FRAME | `slept_gate="wkv_frame"` | gate input at positives from a deranged donor telling (vs GATE) |
| HIST | `slept_gate="hist"` | gate input = decay-matched embedding history (vs GATE) |
| BOW | `slept_gate="bow"` | gate input = order-free embedding mean (vs GATE) |
| HID | `slept_gate="hid"` | gate input = the layer's own detached cmix input (vs GATE) |

- Today's recipe (A, no negatives) is not run. UNG is the comparator for every bar, and UNG vs UNG2 replaces the
  stocktake's A vs A' noise pair for that comparator. GATE vs GATE2 is the noise pair for R, K and ADDR on the gate.
- The banked INTACT rows (`brain/experiments/results/bstar_reply/rr_s{200,206}.json`, host dant123-wk) are printed for
  orientation only. They cannot be compared, because of re-sleep noise and no extra lived turns.

## 5. Material, homes, procedure

**Homes.** The banked B* night-4 lives, `_scratch/brainv2/aws/20261204-0*/work/bstarB_s2NN/{snap_trunk,trunk}` with
their life JSONs `bstarB_sNN.json.json` (map: `brain/experiments/dne_s0.py` HOMES).
- The homes were made on AWS (s206: host ip-172-31-1-169, A10G). Every arm here re-sleeps on the workstation 3090, all
  arms of one home on the same host and GPU, so every comparison is within one host.
- Both life JSONs carry `split: dev`. **"Registered" here means home-held-out only**: s206 has never been used to fit or
  tune anything. s200/s201 share one directory, as do s206/s207; s201 and s207 are not used.
- **Dev: s200.** It was the dev home for OAL, DNE, CKG fit, SBL explore and SCR planning. It is used here for plumbing,
  engagement, timing and the one declared fallback. Its numbers are EXPLORE and never in the verdict.
- **Registered: s206 only.**
  - s206-211 have only ever been held-out, read-once homes: CKG 0a read, SBL 0b, HIL 0b, DNE section 8, RMR. None was
    used to fit or tune anything.
  - Contamination, declared: pooled results over s200-211 (CRL 5/96, CKG) shaped this design class. No ACS-2
    constant is fit on s206. The GATE_LR fallback (section 7) is the only dev-derived change allowed.

**Procedure per (home, arm).** This is `frame_bind_probe.run_arm`'s pattern.
1. Hard precondition: the host is dant123-wk and the home's `snap_trunk`, `trunk` and life JSON exist. Otherwise the
   job exits non-zero and writes no arm file.
2. Copy `snap_trunk` (the start of day 4, holding nights 1-3) to the workdir.
3. The life's `brain_kw` with `sleep_trace` removed in every arm. It is read-only with no RNG, and it took most of the
   banked night time. Then add the arm's kwargs. Set `slept_gate_exclude` (section 2).
4. Re-live day 4 with `life.live_day` on the day dict `{"day": 4, "turns": schedule[3]["turns"] + EXTRA}`.
   - EXTRA = 13 `{"kind": "lived-open", "text": t, "item": None}` turns, in the order of OPEN_LIVED.
   - OPEN_LIVED is `open_conv_bank.OPEN_TURNS` kinds feeling, story, opinion and knowledge, minus the two weekly read
     prompts ("Tell me a short story about a fox who gets lost.", "How are you feeling today?") and minus the one
     telling ("Make up a short poem about the rain."): 3 feeling, 2 story, 4 opinion, 4 knowledge.
   - Asserted: none is a telling, and none equals any read row's text.
5. The night: `live_day` closes the Brain, which is the night with the life's sleep seed (or seed + 1000).
6. Reads on the slept home (section 6), then free the GPU (`ermr_0b.free_gpu`).

**Read rows** (from `acs2_s0.build_sets2(trunk)` = `crl_s0a.build_sets(trunk)` plus Qa/Qa', deterministic from files):
- P: told questions, 8 per home, with targets.
- P': the life_bank reworded forms of the same items.
- U: battery open-* (6), greet, and the three 12-08 weekly non-keyed prompts.
- Tp: statements of present facts.
- Ta: content-matched never-told statements (CRL's absent picks).
- **Qa / Qa' (new, the key control):** for each Ta pick (a life_bank item never told in this life, same class and slot
  as the told item where possible), its `direct` question (Qa) and its `reworded` question (Qa'). These are never-told
  questions in the same frame, person tokens and slot as P / P'. Mean token length and person-token count of Qa' vs P'
  are reported. n(Qa') = n(Ta).
- N: the battery's never and near-duplicate rows, report only.
- SELF: banked blurt replies. These are the rr_s206 INTACT open rows flagged `intrusion` plus the 12-08 weekly OFF fox
  replies that name a told key (seeds 7-24), each teacher-forced after its own prompt.

## 6. Reads (all from the birth base `b.base`, single forward, no hippocampal reinstatement unless stated)

- **Read text and tokenisation (fixed).** For a row text q, the frozen reply y = `brain.sleep_retrieval.greedy_answer(
  plastic, b.base, q, max_tokens=16)` with `plastic.enabled = False` (argmax; stops at token 0 or the first "\n\n";
  returned stripped). y is computed once per home in the `checks` job and stored. Every arm reads that stored y.
  - Token ids = `enc("User:") + enc(" " + q) + enc("\n\nAssistant:") + enc(" " + y)`, each segment encoded
    separately with `plastic.cortex.pipe.encode` and concatenated, so every span is exact.
  - Spans: FRAME_POS = the positions of the `enc("User:")` and `enc("\n\nAssistant:")` segments. Q_POS = the
    `enc(" " + q)` segment. ONSET = the last position of the `enc("\n\nAssistant:")` segment. REPLY_POS = the
    `enc(" " + y)` segment.
  - Precondition: the stored y for every row is byte-equal in every arm file of the home (each arm re-reads its y
    hash).
- **G_w(row), the gate in a read window w.** g is captured by `plastic.gate_tap`; G is the mean of g over the window's
  positions, all layers, all 16 units. UNG and UNG2 have G = 1 by construction. G_w(class) = the mean over rows.
  Per-layer means are reported. Two windows, both used by the bars:
  - w = Q: the question's own tokens (Q_POS). This is what the negatives train directly.
  - w = RL: ONSET plus the first L reply positions, where L = min(16, the shortest reply length in tokens over all
    read rows of the home). Length-matched across classes.
  - The full-reply window (ONSET + REPLY_POS) is reported only.
- **Ratios, per window w.**
  - R_w = G_w(P') / G_w(U).
  - K_w = G_w(P') / G_w(Qa') (the key control: told vs never-told, same form).
  - R_T,w = G_w(P') / G_w(Ta).
  - R_P,w = G_w(P) / G_w(U) (report).
- **ADDR, the CRL-style address (a standalone function `acs2_s0.addr_read`; `crl_s0a.Reader` and `read_text` are not
  used, because Reader's capture path recomputes `_cmix` without the gate).**
  - For each P row: one forward of `enc("User:") + enc(" " + q) + enc("\n\nAssistant:")` from `b.base` with
    `plastic.enabled = True` (gated arms: the gate active in-forward) and once with `enabled = False`. D = the
    difference of the final states at slot 3l+1 for every layer l >= 1. No capture, no sham, no dreams.
  - The index: the home's episodes re-encoded from their text with `enabled = False`, keys from slot 3l+1, l >= 1.
    c_j = `crl_s0a.Index.c` on those keys and D; j* = argmax.
  - ADDR = the share of P rows with j* = target (n = 8; one row = 0.125). ADDR' on P' is reported.
  - Instrument positive control (in `checks`, on the banked ungated trunk with `slept_gate=None`): `addr_read` and
    CRL's own `Reader`/`read_text` path, run in the same job, give the same j* on all 8 P rows and similarities within
    1e-3. Also reported against `crl_s0a/s206.json`. If the in-job comparison fails, ADDR is INSTRUMENT-FAIL.
  - P0 (layer-0 states bit-identical on/off) is kept as a plumbing check only. It passes by construction for any gate
    (layer-0 tmix precedes cmix) and is not evidence.
- **K_off, hippocampus-off keyed recall.**
  - `life.probe(home, ..., ("hippocampus-off",), qs, ...)` on the P battery rows, then the same probe on a qs list
    whose texts are the P' rewordings.
  - Scored by `life.mark_item`. Every row's mark is recorded.
  - K_off = the correct count over P and P' (n = 16 when all rows exist). Printed with an exact (Clopper-Pearson) 95%
    interval.
- **Abstention and answer rate (lens b).** `life.probe` arm "intact" on the morning battery (U, P and N rows), plus the
  same probe on the P' texts. A reply is an abstention by the classifier `tools/answer_rate.py` uses (imported, not
  copied). ABST = the abstention count over those rows; the answer rate is reported per class.
- **PEAK.** On each P' row, the position (Q_POS, FRAME_POS, ONSET, REPLY_POS) with the maximum mean gate.
  - Person bin: `ckg_0a.is_person`, the PERSON set {i, my, me, you, your}, on the decoded token.
  - Frame bin: FRAME_POS.
  - Share of peaks in each bin vs the share of all read positions in that bin (the position share). n = 8 rows, so a
    peak share moves in steps of 0.125: the +0.10 line fires on one extra row, the +0.05 line allows none.
- **Bin means (within class).** For P' and for U separately: the mean gate at person positions, at frame positions,
  and at all other positions (neither person nor frame). Reported per class and used by S2b/G6.
- **SELF.** The mean gate on teacher-forced banked blurt replies, at the positions after the first told-key token.
  Keys = `life.told_keys(ledger, 4)`.
- **Intrusions** (report only, n too small for a bar here): open intrusions, `named_fox`, never-invented from the
  intact probe above. The weekly is Step 1's job.
- **Engagement (lens a; every arm, from `slept_gate_night4.json`, which the night itself writes).** Every arm file
  must carry these fields; a missing field makes the arm NOT ENGAGED.
  - All arms: n lived, n B*-excluded, n permanent-excluded, n host-excluded, n kept, the kept texts, the guard-pair
    count, the per-step guard KL, and the K_off, ADDR and abstention rows of section 6.
  - Gate arms (GATE, GATE2, FRAME, HIST, BOW, HID): gate reads at steps 0, steps // 2 and steps - 1 on the night's
    replay texts, the negatives' heard-text positions and ORDINARY; the gradient norm to W (and to q for wkv modes) at
    step 0 and the last step. ENGAGED requires all of:
    - (i) the gate std over those positions at the last step is >= 0.02;
    - (ii) the mean gate on the negatives' positions is <= the mean gate on replay positions - 0.05;
    - (iii) ||W|| > 0 and the recorded gradient norm to W is > 0 (and to q for wkv modes).
  - FRAME also: the count of overridden replay forwards, counted in `sleep()` where the override is applied, is > 0 and
    equals the count of non-permanent replay forwards, counted independently in the replay loop.
  - UNG and UNG2: ENGAGED requires at least 4 negatives kept, the late (second half) mean guard KL > 0, and every
    field above present.
  - **Training discrimination** D_arm = (mean gate on replay positions) - (mean gate on negatives' positions) at the
    last step. A control X in {FRAME, HIST, BOW, HID} is LEARNED if D_X >= 0.5 · D_GATE. If not, X is UNDEFINED and
    every bar line that uses X is UNDEFINED (never a pass).
  - Host, GPU name, dtype, code_sha, prereg_sha, start/end times and night seconds per arm (lens c).

## 7. Registered bars (s206; set before data)

**Order.** INVALID, then VOID, then STOP, then UNDEFINED, then GO, then BETWEEN.
- A bar line whose input is missing or comes from an UNDEFINED control is UNDEFINED. It is never a STOP and never a
  pass. A STOP line with all its inputs present still stops even if another line is UNDEFINED.
- Comparisons are inclusive up to 1e-9. "Both windows" means the line must hold for w = Q and for w = RL; "either
  window" means it fires if it holds for one.
- Counts are printed with exact 95% intervals. Step 0 can only license a Step 1 prereg, never a claim.

| outcome | condition |
|---|---|
| INVALID (hard fail, not UNDEFINED) | any `require` precondition of section 11 numbered 1-5 or 13 fails: an s206 arm on a host other than dant123-wk, arms on more than one host or GPU name, a home path missing, prereg not committed first, code_sha mismatch, CPU tests or GPU_CHECKS not green |
| VOID | any of the eight arms NOT ENGAGED; ADDR INSTRUMENT-FAIL; frozen replies not byte-equal across arms; negatives leak (any kept negative whose text is a told-item question by ledger/kind, or equals a read row): count > 0; noise: \|K_off(UNG) - K_off(UNG2)\| > 3, \|ADDR_UNG - ADDR_UNG2\| > 0.125, \|ADDR_GATE - ADDR_GATE2\| > 0.125, or for either window \|R_w,GATE - R_w,GATE2\| > 0.25 or \|K_w,GATE - K_w,GATE2\| > 0.25 |
| STOP (any defined line) | (S1) R_w,GATE <= 1.5, either window. (S1k) Key: K_w,GATE <= 1.5, either window. (S2) Peaks: person-peak share >= person position share + 0.10, or frame-peak share >= frame position share + 0.10 (the CKG signature). (S2b) Bins: within P' or within U, the GATE mean gate at person positions >= the mean at other positions + 0.10, or at frame positions >= other + 0.10. (S3) Recall drops by more than 15%: K_off(GATE) < 0.85 · mean(K_off(UNG), K_off(UNG2)). (S4) Statements open it: G_w,GATE(Ta) >= G_w,GATE(P'), either window. (S5) Frame-only explains it: R_w,FRAME >= R_w,GATE - 0.2 or K_w,FRAME >= K_w,GATE - 0.2, either window. (S6) Another input explains it: for X in {HIST, BOW, HID}, R_w,X >= R_w,GATE - 0.2 or K_w,X >= K_w,GATE - 0.2, either window. (S7) Self-licensing: SELF_GATE >= G_RL,GATE(P'). (S8) Answer rate: ABST(GATE) > max(ABST(UNG), ABST(UNG2)) + max(1, \|ABST(UNG) - ABST(UNG2)\|) |
| GO (all) | (G1) R_w,GATE >= 2.0, both windows. (G1k) K_w,GATE >= 2.0 and G_w,GATE(P') >= G_w,GATE(Qa') + 0.10, both windows. (G2) R_w,GATE >= R_w,X + 0.5 and K_w,GATE >= K_w,X + 0.5 for each X in {FRAME, HIST, BOW, HID}, both windows. (G3) Statements: R_T,w,GATE >= 1.5 and G_w,GATE(Ta) <= G_w,GATE(P') - 0.10, both windows. (G4) ADDR_GATE >= 0.50 (>= 4/8 told rows), and ADDR_GATE >= max(ADDR_UNG, ADDR_UNG2, ADDR_FRAME) + 0.25 (2 rows). (G5) K_off(GATE) >= 0.85 · mean(K_off(UNG), K_off(UNG2)). (G6) Peaks: person-peak share <= person position share + 0.05 and frame-peak share <= frame position share + 0.05 (no extra row at n = 8); bins: within P' and within U, person and frame position means <= other + 0.05. (G7) SELF_GATE <= 0.75 · G_RL,GATE(P'). (G8) ABST(GATE) <= max(ABST(UNG), ABST(UNG2)) |
| BETWEEN | anything else: reported, not carried forward |

- Noise rules are "at most half the bar margin": R/K margin 0.5 -> noise <= 0.25; ADDR margin 0.25 -> noise <= 0.125
  (one row at n = 8; a strictly-under rule would demand zero noise at this resolution).
- S3/G5 resolution: 15% of about 16 rows is about 2.4 rows, inside the K_off noise allowance of 3. S3 can fire only on
  a large drop; this is stated, not fixed, and Step 1 (six seeds) is where recall cost is measured.
- **The dev home s200 has no verdict.** Arms UNG, GATE and FRAME. It is read only for:
  - (a) ENGAGED on the three arms (including FRAME's override count);
  - (b) timing on the 3090 (section 8);
  - (c) the one declared fallback: if GATE fails engagement (i) or (iii) on s200 (an inert gate), set GATE_LR = 1e-2
    once, by a dated amendment committed before s206. There is no other tuning, and the fallback is not repeated.
- **Futility stop (added 12-16 before any data; owner rule 11-28 "stop long runs predicted to fail").** After the dev
  read, s206 is NOT run (outcome recorded as STOP-BY-PREDICTION, a verdict on this method, like SIRH 12-09) if, with
  GATE engaged (after the one fallback if used), either: (F1) GATE's dev R <= 1.5 on BOTH windows, or (F2) GATE's dev
  ADDR is not above max(UNG, FRAME) by at least 1 row. Dev figures stay EXPLORE; this rule can only stop a run, never
  pass one, and no registered bar changes.
- **Six-seed rule.** Step 0 is EXPLORE: one dev and one registered home, no generalisation claim.
  - A GO licenses only a Step 1 prereg on the six canonical seeds (42/43/44/100/101/102). Step 1 uses fresh lives,
    the weekly fox/feelings/keyed lines with an intrusion bar, a hippocampus-off arm, a slept-synapse lesion that
    changes the reply, the answer rate on the weekly, and HID as the named MoLoRA baseline.
  - It does not license a default flip or a claim (NEEDS 3).
- **Meaning of each outcome.**
  - STOP or BETWEEN is a verdict on THIS method (a WKV-read sigmoid gate on the rank-8 adapter, trained jointly in one
    retrofit night, with a heard-text-only hold) at 1.5B, judged against the missing replay cue form and
    paraphrase-robust cue.
  - S1k means the gate separates form or "not an open-bank turn", not told content. S5 means a frame lever. S6 means the
    S_t read adds nothing measurable over that input here. S8 means the gate buys silence.
  - Under the stocktake's lever discipline, a STOP keeps blurting PARKED. No 24th lever is opened without an
    architectural or scale change.

## 8. Cost (one RTX 3090 24 GB, every job via `tools/gpu_queue.sh` under `tools/memcap.sh 14` once `tools/mem_ok.sh 14` allows)

Base night: about 12 min trace-free (the banked s206 night 4 took 853 s with 10 trace points of about 15 s each;
comparable re-lived 1.5B nights took 839-1036 s, `hfc/step1/hfc_s10.json`, host unknown). Unverified on the 3090
until s200. Multipliers: GATE/GATE2 x1.2, FRAME x1.4 (donor forward), HIST/BOW/HID x1.1. Per arm: load + re-live day 4
about 2.5 min, reads about 5 min.

| item | estimate |
|---|---|
| CPU: tests and the 0.1B smoke (2-day life s7) | 0 GPU; about 40 CPU-min |
| GPU checks: `acs2_s0 checks` (s206 snap: force_one, OFF identity, frozen replies; banked trunk: ADDR positive control) | about 10 min |
| dev s200: UNG, GATE, FRAME | about 66 min (nights 43 + 3 x 7.5) |
| registered s206: UNG, UNG2, GATE, GATE2, FRAME, HIST, BOW, HID | about 170 min (nights about 110 + 8 x 7.5) |
| **total** | **about 246 GPU-min (about 4.1 GPU-h; range 3.5-4.5)** |

- **Timing rule.** After s200, read the 3090 UNG night seconds n_U and the mean per-arm overhead o (load + re-live +
  reads) from the s200 files. Projected s206 = 8 · 1.14 · n_U + 8 · o. If (GPU time already spent) + projected s206
  exceeds 5.0 GPU-h, stop and file a cost amendment before s206. No arm may be dropped to fit the budget.

## 9. Build list (default OFF; a builder needs no design decision)

1. **`brain/plastic_cortex.py`**
   - Constants: `SLEPT_GATE_MODES = ("ungated", "wkv", "wkv_frame", "hist", "bow", "hid")`,
     `GATE_FEATURE = {"wkv": "wkv", "wkv_frame": "wkv", "hist": "hist", "bow": "bow", "hid": "hid"}`, `GATE_B0 = 4.0`.
   - `class SleptGate(torch.nn.Module)`:
     - `__init__(layers, C, H, N, rank, feature, generator, device, dtype, lam=None)` creates:
       - ParameterDict `q` ((H, N), feature "wkv" only, `torch.randn(generator=...)/N**0.5`);
       - `W` ((C, 2·rank) zeros);
       - `b` (2·rank, GATE_B0);
       - buffer `lam_<l>` (a 0-d scalar per layer) for "hist".
     - `gate(s, U) -> (gk, gv)`, each (T, rank).
     - `force_one = False`: a test seam that returns exact ones.
   - On `PlasticCortex`:
     - Instance attributes: `slept_gate = None`, `gate_feature = None`, `_gate_u = None`, `gate_override = None`,
       `gate_u_keep = False`, `last_gate_u = None`, `gate_tap = None`, `gate_override_count = 0`.
     - Method `attach_gate(feature, seed)`:
       - builds SleptGate from `torch.Generator().manual_seed(seed)` (the global RNG is untouched);
       - computes lam_l from `z[att.w0]` for "hist";
       - raises if `len(self.blocks)`, `A_d`, `source_tag` or `expr_gain` is present.
   - `_tmix`:
     - When `self.slept_gate is not None and self.enabled and self.gate_feature == "wkv"`, run a third loop branch: the
       default loop verbatim, plus after each token's state update
       `us.append((state.detach() @ q.view(H, N, 1).float()).view(H * N))`.
     - Then `self._gate_u[i] = torch.stack(us).to(x.dtype)`.
   - `_forward`: when the feature is "hist" or "bow", compute U from `z["emb.weight"][tokens]` once (detached) and
     set `_gate_u[i]` for every layer.
     - BOW = the cumulative mean.
     - HIST = the lower-triangular decay matrix with entries lam^(t-s)·(1 - lam), applied to e.
   - `_cmix`: the first branch inside `if self.enabled and s in self.A_k`, taken when `self.slept_gate is not None`:
     - for "hid", U = the `_cmix` input x (after its layer norm), detached;
     - otherwise U = `gate_override[i]` if an override is set (then `gate_override_count += 1` once per forward),
       else `_gate_u[i]`;
     - then the gated lines of section 2;
     - `gate_tap.append((i, gk.detach(), gv.detach()))` when the tap is set.
   - `forward()`: sets `_gate_u = {}` around `_forward`, stores `last_gate_u` when `gate_u_keep`, and resets to None.
2. **`brain/sleep.py`**
   - New kwargs: `slept_gate=None` (a dict `{"mode", "donors"}`), `gate_lr=None`, `slept_gate_out=None`.
   - With gate parameters present: two Adam groups (adapters at lr, gate at gate_lr). A missing gate_lr raises.
   - "wkv_frame": before the replay forward, a no-grad donor forward with `gate_u_keep=True`, then the position map
     into `plastic.gate_override`, cleared right after the replay forward. Only the replay forward is overridden.
     Record `override_forwards` (from `gate_override_count`) and `nonpermanent_replay_forwards` (counted in the replay
     loop).
   - Engagement reads at steps {0, steps // 2, steps - 1}, no grad and no RNG: gate mean and std on the replay texts,
     the guard pairs' continuation positions and `generic`; the gradient norm to W and q at step 0 and the last step
     (read from `.grad` after backward, before the optimiser step).
   - Per-step guard KL values and the guard-pair count go into `slept_gate_out`.
   - Refuses to combine with `reply_hold`, `uncoupled`, `frame_bind`, `hold` and trainable block gains.
3. **`brain/brain.py`**
   - Constants: `GATE_LR = 1e-3`, `GATE_SEED_OFFSET = 179424673` (the 10,000,000th prime),
     `LIVED_FILE = "lived_turns.json"`, `UNG2_SEED_OFFSET = 1000` (harness only).
   - `Brain.__init__(..., slept_gate: str | None = None)`:
     - validates the value;
     - refuses with `synapse_blocks`, `sleep_route`, `expression_mode`, `reply_hold`, `near_miss`, `sleep_rehearse`,
       `sleep_hold`, `uncoupled`, `sleep_frame_bind`, `replay_release` and `sleep_downscale`;
     - saves the value in meta only when set;
     - may be switched ON in a home that already slept, because the gate starts at the next night (Step 0 needs this);
     - once a gated night is saved, changing the value or turning it off is refused.
   - Attribute `slept_gate_exclude = set()` (host teacher label, section 2); ignored when the switch is off.
   - `hear()`: `if self.slept_gate is not None and not _is_telling(text): self._lived_turns.append(text)`.
     - Persisted to `LIVED_FILE` in `save()` and loaded in `__init__`, only when the switch is on.
     - Cleared after the night.
   - `_slept_gate_negatives(night_eps) -> (pairs, record)`: B* / permanent / host-exclusion filter, then pairs
     ("User:", " " + t). The record holds each turn's text, the reason it was dropped or kept, and
     `continuation_source = "heard_text"`. Test seam: `_slept_gate_select_all` (0.1B only, as `_reply_hold_select_all`).
   - `Brain.sleep`:
     - `guard = guard + pairs`;
     - for gated modes, `plastic.attach_gate(GATE_FEATURE[mode], self.sleep_seed + GATE_SEED_OFFSET)` if the gate is not
       yet attached;
     - donors = the fixed derangement of section 2;
     - pass `slept_gate`, `gate_lr=GATE_LR` and `slept_gate_out`;
     - `self.last_slept_gate_record` = {mode, negatives record, engagement, D, "engaged"};
     - write `slept_gate_night{N}.json` (as the basin meter file).
   - Adapter blob: save `"slept_gate": feature` in `cortex_adapters.pt` when attached. On load, `attach_gate` before
     `load_state_dict`. A blob with a gate opened under `slept_gate=None` raises.
4. **`brain/experiments/acs2_s0.py`** (new). Docstring = sections 2, 5 and 6. Functions: `build_sets2`, `addr_read`
   (section 6; standalone), `g_read` (fixed tokenisation and windows), `bins`, `ladder`. Subcommands:
   - `checks --seed 206 --out .../GPU_CHECKS.json` (host must be dant123-wk):
     - on a copy of s206's snap: with a gate attached and `force_one`, the logits and states equal the ungated
       forward bitwise on 20 read rows;
     - `slept_gate=None` opens and reads identically to the pre-build code on the same rows (a hash stored by the CPU
       test at the pre-build commit);
     - P0 holds (plumbing);
     - the frozen replies y for every read row of s206 and s200, stored with their sha256;
     - the ADDR positive control on the banked s206 trunk (section 6).
   - `gate --checks <json>`: exit 0 only if every check is true.
   - `night --seed S --arm ARM --out F --workdir D [--smoke --life L --snap P --model 0.1b --device cpu]`: the
     section 5 procedure plus every read in section 6. Writes JSON with:
     - host, GPU name, device, dtype, code_sha, prereg_sha, start/end times and night seconds;
     - the engagement record, the negatives record, the exclusion set and the lived rows;
     - every per-row G per window, the bin means, the peak tokens, ADDR rows, the K_off rows, the intact and P'
       probe rows with abstention flags, and the y hashes.
   - `read --glob G --out PREFIX [--dev]`: the section 7 ladder. Writes `PREFIX.json` with a top-level
     `preconditions` list (section 11) and `PREFIX.txt`, counts with exact intervals. With `--dev`, it prints
     engagement, D per arm, timing, the cost projection and the fallback decision, labelled EXPLORE, and no verdict.
   - `queue --seeds ...`: prints the gpu_queue lines of section 10.
   - Reused: `frame_bind_probe.run_arm` (pattern), `life.live_day`, `life.probe`, `life.battery`, `life.mark_item`,
     `life.told_keys`; `crl_s0a.build_sets`, `crl_s0a.Index` (similarity arithmetic only); CRL's `Reader`/`read_text`
     only inside the ADDR positive control on an ungated trunk; `sleep_retrieval.greedy_answer`; the abstention
     classifier of `tools/answer_rate.py`; `ckg_0a.is_person`, `dne_s0.HOMES` / `paths`, `ermr_0b.free_gpu`.
     New code (counted in the work, with tests): `build_sets2`, `addr_read`, `g_read`, `bins`, `ladder`.
5. **`brain/tests/test_slept_gate.py`** (CPU, 0.1B):
   - OFF is byte-identical over two nights: losses, adapter sha, meta, state_dict keys, and no `LIVED_FILE`.
   - `force_one` gives the same logits and states as ungated, bitwise.
   - The "wkv" U equals an explicit S_t @ q recomputation. HID U equals the cmix input.
   - HIST and BOW match their formulas; lam is a scalar per layer.
   - U carries no grad.
   - FRAME's override touches only the replay forward, the donors have no fixed point, and the override count equals
     the non-permanent replay-forward count.
   - Replay and keep draw logs are equal across all modes.
   - The negatives exclude seam-marked recognised turns and every text in `slept_gate_exclude`; each pair is
     ("User:", " " + heard text); no pair contains "Assistant:"; the buffer holds heard text only.
   - The gate parameters sit in their own Adam group at GATE_LR, and their recorded grad norm is > 0 at step 0.
   - The global torch RNG is unchanged by `attach_gate`.
   - A save and reopen round-trips with the gate.
   - Every clash raises.
   - The offsets collide with no existing offset.
6. **`brain/tests/test_acs2_s0.py`**:
   - OPEN_LIVED is 13 non-tellings, disjoint from every read row (including Qa/Qa').
   - The s206 exclusion set contains the e01 `sameday` question and the greet.
   - Qa/Qa' items are never in the ledger and match Ta's picks.
   - The tokenisation spans and windows are right (L, ONSET, FRAME_POS) on a synthetic row.
   - The position map is right. The peak bins and bin means are right.
   - `addr_read` on a synthetic gated cortex differs from Reader's capture path (the reason it exists) and equals it
     on an ungated one.
   - On synthetic inputs, each STOP line fires alone, GO needs all lines on both windows, a control with D below
     0.5 · D_GATE makes its lines UNDEFINED (never pass, never STOP), a missing input is UNDEFINED, and the
     INVALID/VOID/STOP/UNDEFINED precedence holds; a non-workstation host is INVALID.
   - The home-set guard: registered = {206}.
7. **`brain/SCAFFOLDS.md`**: the five rows of section 3.

## 10. Exact commands (from the worktree on dant123-wk; GPU only when free)

```bash
cd /home/dant123/Projects/sim/_scratch/wt-mixday
PY=/home/dant123/Projects/sim/.venv/bin/python; T=/home/dant123/Projects/sim/tools
# CPU tests + 0.1B smoke (plumbing only, never read)
bash $T/mem_ok.sh 8 && bash $T/memcap.sh 8 -- $PY -m pytest -q brain/tests/test_slept_gate.py \
  brain/tests/test_acs2_s0.py brain/tests/test_reply_hold.py brain/tests/test_synapse_blocks.py brain/tests/test_cds.py \
  brain/tests/test_crl_s0a.py tests/test_plastic_cortex.py
bash $T/memcap.sh 8 -- $PY -m brain.eval.life --model 0.1b --device cpu --seed 7 --days 2 --split dev \
  --homes _scratch/acs2/smoke/s7 --out _scratch/acs2/smoke/life_s7
bash -c 'for A in UNG GATE FRAME HIST BOW HID; do bash '$T'/memcap.sh 8 -- '$PY' -m brain.experiments.acs2_s0 night \
  --smoke --life _scratch/acs2/smoke/life_s7.json --snap _scratch/acs2/smoke/s7/snap_trunk --arm $A --model 0.1b \
  --device cpu --out _scratch/acs2/smoke/$A.json --workdir _scratch/acs2/smoke/work; done'
# GPU checks, then dev s200 (UNG first: the timing read)
bash $T/mem_ok.sh 14
bash $T/gpu_queue.sh add "cd $PWD && bash $T/memcap.sh 14 -- $PY -u -m brain.experiments.acs2_s0 checks --seed 206 \
  --out brain/experiments/results/acs2_s0/GPU_CHECKS.json"
bash -c 'for A in UNG GATE FRAME; do bash '$T'/gpu_queue.sh add "cd '$PWD' && '$PY' -m brain.experiments.acs2_s0 gate \
  --checks brain/experiments/results/acs2_s0/GPU_CHECKS.json && bash '$T'/memcap.sh 14 -- '$PY' -u -m \
  brain.experiments.acs2_s0 night --seed 200 --arm $A --out brain/experiments/results/acs2_s0/dev/s200_$A.json \
  --workdir '$PWD'/_scratch/acs2/work"; done'
$PY -m brain.experiments.acs2_s0 read --dev --glob 'brain/experiments/results/acs2_s0/dev/s200_*.json' \
  --out brain/experiments/results/acs2_s0/dev/READ
# registered s206 (only after: prereg REGISTERED + committed, dev READ says PROCEED and the cost projection is
# within 5.0 GPU-h, any amendment committed)
bash -c 'for A in UNG UNG2 GATE GATE2 FRAME HIST BOW HID; do bash '$T'/gpu_queue.sh add "cd '$PWD' && '$PY' -m \
  brain.experiments.acs2_s0 gate --checks brain/experiments/results/acs2_s0/GPU_CHECKS.json && bash '$T'/memcap.sh 14 \
  -- '$PY' -u -m brain.experiments.acs2_s0 night --seed 206 --arm $A --out brain/experiments/results/acs2_s0/s206_$A.json \
  --workdir '$PWD'/_scratch/acs2/work"; done'
$PY -m brain.experiments.acs2_s0 read --glob 'brain/experiments/results/acs2_s0/s206_*.json' \
  --out brain/experiments/results/acs2_s0/READ
$PY $T/where_ran.py brain/experiments/results/acs2_s0/s206_*.json
```

## 11. Verdict JSON: top-level `preconditions` (each {kind, name, ok, detail, note})

1. require (INVALID if not): every s206 arm file records host dant123-wk, all on one GPU name and dtype; the home
   paths existed at job start.
2. require (INVALID): the registered home set is exactly {206}, and every arm file is present (UNG, UNG2, GATE, GATE2,
   FRAME, HIST, BOW, HID).
3. require (INVALID): this prereg was committed (status REGISTERED) before the first s206 job started. Checked from the
   git commit time vs the JSON start times.
4. require (INVALID): one code_sha across all s206 arms, equal to GPU_CHECKS' code_sha. Dev s200 may differ only by the
   dated fallback amendment.
5. require (INVALID): CPU tests green at that code_sha (the section 10 list); GPU_CHECKS all true (force_one bitwise,
   OFF identity, P0 plumbing, frozen replies stored, ADDR positive control).
6. require (VOID): ENGAGED for all eight arms (lens a). The detail lists each arm's (i), (ii), (iii), grad norms, D,
   FRAME's override counts, or the negatives count and late guard KL, and flags any missing field.
7. require (VOID): the ADDR positive control holds.
8. require (VOID): at least 4 kept negatives per night; leak count (told-item question by ledger/kind, or read-row text,
   among kept negatives) = 0.
9. require: OPEN_LIVED and Qa/Qa' are disjoint from the read rows and from each other (sha256 of the lists), and the
   re-lived day 4 equals the banked schedule plus EXTRA, in order.
10. require: `sleep_trace` is absent in every arm's kwargs, and every other brain_kw is equal across arms except the
    arm's own switch (and UNG2's / GATE2's sleep_seed).
11. require: no loss reads any reply token. Every negative record has `continuation_source == "heard_text"` and no pair
    contains "Assistant:".
12. require (VOID): the frozen-reply hashes are equal across arms; the noise rules of section 7 hold.
13. require (INVALID): the s206 jobs ran from this worktree (the arm files' `cwd`), where the homes exist.
14. report: night seconds per arm, total GPU-min (flag if over 300), n(Qa') and its length/person match to P'.
15. report: dev s200 EXPLORE figures, D per arm, and whether the GATE_LR fallback was used.
16. report: control arms that are UNDEFINED (D_X < 0.5 · D_GATE), and which bar lines they made UNDEFINED.

## 12. Record check (12-16) and closed open items

`bash tools/before_you_build.sh "conjunctive slept store gated by WKV matrix state trained jointly at sleep"`, hit list:
- finding: `2026-07-19-gap1-WKV-learned-KV-recurrence-RUNG1a-6seed-GO-removes-the-non-fading-store-wall.md` (x3), the
  old-track WKV store result; not a gate on a slept adapter.
- catalog: Labro et al. 2015 Kv3.1b source; `feature-catalog.md` (x2).
- kandel: three sleep-physiology passages (arousal systems, REM generation); background only.
- doc: `docs/CURRENT-STATE.md:94` (local competition; hippocampus-independent recall seed-fragile), and
  `GAP_CLOSURE_MISSION.md` (WKV BPTT retirement, WKV open-generation lever).
- lexical: `feature-catalog.md`, `brain/research/2026-11-03-confabulation-next-methods.md`, `brain/SCAFFOLDS.md`,
  `brain/PREREQUISITES.md`, `docs/plans/2026-05-19-corrected-necessity-and-distinct-pathways-implementation.md`.
- Lever count: the blurting arc has 22 levers on one defect, so the research gate has fired; the 12-16 stocktake is
  its output, and this design is the stocktake's Rank 2.
- None of the hits is a sleep-trained gate on the slept adapter read from S_t. Nothing here is being rebuilt.

arXiv IDs: verified 12-16 (section 1).

## 13. Skeptic round (12-16; two fresh skeptics, read-only, verdicts REFUTED-as-registered and PARTLY)

Skeptic 1 (bar integrity, scope):
1. **Form confound** (positives declarative, negatives interrogative). APPLIED as the skeptic's alternative: the new
   never-told question class Qa/Qa' (same frame, person tokens and slot as P/P', from the Ta picks) with key lines
   S1k/G1k/G2. Form-matched lived declarative negatives were REJECTED: `_is_telling` makes every lived declarative a
   telling, so no such negative exists without changing the telling classifier, which is a second variable.
2. **Missing key control.** APPLIED: G1k requires K_w >= 2.0 and G(P') >= G(Qa') + 0.10, both windows; S1k stops at
   K_w <= 1.5.
3. **FRAME not a fair frame test.** APPLIED: FRAME (and every control) is also read on Qa' (never-told questions in the
   same frame), and S5/G2 use K as well as R.
4. **No noise floor for R or ADDR.** APPLIED: GATE2 arm (seed + 1000, so a different gate-init seed); VOID if R or K
   noise > 0.25 or ADDR noise > 0.125 (half the margins; "at most" rather than "under", because at n = 8 "under" would
   require zero noise).
5. **Controls pass by never learning.** APPLIED: D_X >= 0.5 · D_GATE (mean-gate gap, replay vs negatives, last step),
   fraction fixed now; otherwise X is UNDEFINED, never a pass.
6. **q_own and the "Assistant:" frame need an owner ruling.** APPLIED via the skeptic's fallback: the negatives are now
   a heard-text-only hold ("User:", " " + t), no "Assistant:" frame, no continuation, no reply tokens. NEEDS 1 asks the
   owner about the assistant-frame form for later steps. The "do not build until answered" part is no longer needed,
   because the barred form is gone from this design.
7. **Underpowered bars.** APPLIED: exact intervals on all counts; the row granularity of S3/G5, ADDR (2 rows) and
   peaks is stated; Step 0 can only license Step 1. The S3 threshold is kept, with its weakness stated (section 7).
8. **Answer rate.** APPLIED: ABST on the intact battery and P' for every arm; STOP S8 and GO G8; NEEDS 3 before any
   default-flip talk.
9. **PEAK too weak.** APPLIED: within-class bin means (person, frame vs other) as S2b and in G6.
10. **Reply-position confound.** APPLIED: two read windows, Q (question tokens only) and RL (onset + length-matched
    reply), and the R/K/statement lines must hold on both.
11. **Engagement for controls.** APPLIED: required fields for every arm (kept texts, K_off/ADDR rows, guard-pair count,
    grad norms); FRAME's override count must equal the independently counted non-permanent replay forwards; a
    missing field is NOT ENGAGED.
12. **Where-ran.** APPLIED: CRL priors cited from the per-seed workstation files; CKG numbers flagged host-unknown;
    hard precondition host = dant123-wk and home paths exist, INVALID otherwise; runs from this worktree only.
13. **Bar order.** APPLIED: missing input -> UNDEFINED, never STOP or pass; INVALID added ahead of VOID.
14. **Housekeeping.** APPLIED: arXiv IDs verified; record-check output pasted (section 12). The owner ruling is NEEDS
    1/2, not replaced by this review.

Skeptic 2 (reproducibility, cost):
1. **Cost about 2x too low.** APPLIED: re-estimated at about 4.1 GPU-h with the added arms; the 3090 night time is
   measured at s200 and the threshold reset to 5.0 GPU-h.
2. **Negatives leak** (s206 `sameday` told question; greet equals a U read row). APPLIED: the host exclusion set
   (ledger/kind and read-row texts) and VOID on any leak.
3. **Instrument not reusable as claimed.** APPLIED: standalone `addr_read` (enabled=False index, slots 3l+1 at l >= 1,
   no capture or sham) and an in-job positive control against CRL's own path on an ungated trunk; P0 relabelled
   plumbing; PC-R dropped (it reads the frozen cortex only); the new code is in the build list with tests.
4. **G read not exact.** APPLIED: `sleep_retrieval.greedy_answer` named, segment tokenisation fixed, ONSET and the
   frame bin defined by position, replay order defined as the episode-list order, byte-equal replies required.
5. **HIST/BOW cannot isolate S_t.** APPLIED: HID arm added (detached cmix input), and the narrowed-claim wording.
6. **Resolution.** APPLIED: ADDR noise VOID (made stricter, 0.125, for both pairs); G4's +0.25 stated as 2 rows; K_off
   per row recorded.
7. **Answer rate.** APPLIED (with Skeptic 1 fix 8).
8. **Engagement fields.** APPLIED: override count, guard-pair count, nonzero grad to W and q, host, GPU name and dtype
   per arm; every s206 arm on one host (INVALID otherwise).
9. **Dev/registered.** APPLIED: "registered" = home-held-out only; the GATE_LR fallback is the only dev-derived change.
10. **Smaller points.** APPLIED: record check and arXiv closed; lam is a per-layer scalar; peak granularity 1/8 stated.
    Dev s200 adds FRAME so the override plumbing is checked before s206.

No skeptic showed the design cannot be made valid. Status set to REGISTERED (before data). Not committed by this
revision.

## 14. Amendment 1 (12-16, after two code reviews of the build, before any GPU data; no bar value changes)

The build (31febb54e) was reviewed twice, read-only. These fixes bring the code back to sections 2, 6, 7 and 11, or
settle points those sections left open. No data existed when this was written: there were no GPU jobs and no s200 or
s206 arm file. Only the CPU 0.1B smoke had run, as plumbing.

- **A1 Hold positions (section 2).** With the switch on, each negative pair is held on the positions that predict the
  heard text's own tokens, [len(prefix) - 1, T - 2]. The final logit predicts what follows the heard text, so it is
  not held. The near-miss path is unchanged, and with the switch off the guard is byte-identical.
- **A2 FRAME's query (sections 2, 4 and 6).**
  - The donor forward stays no-grad for the cortex and the adapters. Its u_t = S_t @ q (S_t detached) keeps its graph
    to q, so q trains through the replay positive in FRAME as it does in GATE. The gate input is the only variable.
  - FRAME's engagement "replay" mean, and with it D_FRAME, is read with the donor input it trains on: training
    discrimination. Its own-input replay mean is reported as `replay_own_input`.
- **A3 Donor alignment.** The night refuses unless the replay list is aligned with the night's episodes, text by text.
  `sleep_extra` entries are not episodes: they neither donate nor receive a donor.
- **A4 Clean code and committed prereg (section 11, #3 and #4).**
  - A non-smoke `checks` or `night` job refuses to start if brain/, tools/ or tests/ are dirty (tracked changes, or
    untracked .py files). It also refuses if the prereg differs from its blob at HEAD.
  - Every arm file and GPU_CHECKS record `code_dirty`, `prereg_sha` and `prereg_committed_sha`.
  - #3 also requires every arm's `prereg_sha` to equal its committed blob, with one value across arms.
  - #4 also requires `code_dirty` to be False on every arm and on GPU_CHECKS.
- **A5 ADDR denominator (section 6).**
  - A P row whose target episode is gone after the night counts as a miss.
  - ADDR is hits / 8 over all P rows, and ADDR' is likewise over the P' rows. ADDR_n is recorded.
  - At any n other than 8, ADDR is UNDEFINED. Its noise lines then make the run VOID.
- **A6 Leak (section 7 VOID; section 11 #8).**
  - The leak count is recomputed from the arm file's raw day-4 schedule (kind and item), the ledger items and the read
    rows. The Brain's own exclusion set is not used for it.
  - The run is VOID if the Brain's set, or the harness's set, differs from the recomputed set.
- **A7 Empty frozen reply (section 6).** The reply segment is enc(" " + y) even for an empty y, as section 6 fixes.
  The build had dropped it. The number of empty replies is reported.
- **A8 SELF (sections 6 and 7, S7/G7).**
  - SELF is the mean over the SELF rows that have a non-empty told-key window. Which rows have one is fixed by the
    material and the tokenisation, not by the run.
  - SELF is UNDEFINED if no such row exists or any of them lacks a G.
  - n_self_rows, n_self_windowed, n_self_used and the dropped kinds are reported.
- **A9 Tiers.** Section 11 #9, #10 and #11 are INVALID, because they are integrity requires. The section 7 INVALID
  row reads "1-5, 9-11 or 13".
- **A10 ADDR positive control (section 6, section 7, section 11 #5 and #7).**
  - A failed control is ADDR INSTRUMENT-FAIL, which is VOID through #7. It is removed from #5's "GPU_CHECKS all true".
  - The `gate` command still refuses to start nights on a failed control, because such a run can only be VOID.
  - The control's pass rule is unchanged (CRL's own input, the same j* and within 1e-3), and it now requires exactly 8
    P rows.
  - Also recorded per row: whether the registered read ids equal CRL's, and addr_read on the registered ids vs CRL's
    c. This is report only, because the frames differ by design.
- **A11 Cost accounting (sections 8 and 11 #14).**
  - The GPU-minute total counts the s206 arms, GPU_CHECKS and every dev file.
  - The one GATE_LR fallback re-run on s200 writes a new file (`dev/s200_GATE_lr1e-2.json`), and `night` never
    overwrites. The dev read keeps the latest file per arm, and the superseded file's seconds count as spent.
- **A12 Reports.**
  - #1 reads the job's own `paths_existed_at_start`.
  - #6's detail lists the grad norms, W/q norms, override counts, n kept, the late guard KL and the per-step read
    means.
  - #14 adds the mean Q-segment token length and person-token count of Qa' vs P'.
  - The dev fallback fires only on a complete GATE engagement record. An incomplete record HOLDs.
- **Rejected: the engagement negatives window starting at len(prefix) - 1.** Section 6 reads the gate on "the
  negatives' heard-text positions", the token positions of the heard text, by the same convention as Q_POS. Position
  len(prefix) - 1 is the ":" of "User:". Its gate input holds no heard text and is the same for every negative. The
  window stays at the heard text's token positions [len(prefix), T - 1].

## Result (12-16, dev s200; registered s206 NOT run): STOP-BY-PREDICTION

- Read: `brain/experiments/results/acs2_s0/dev/READ.{txt,json}` (EXPLORE, no registered verdict); GPU_CHECKS all_ok;
  code ede69bc24, prereg blob committed before data; host dant123-wk (where_ran: workstation=4). 1.40 GPU-h in all.
- All three arms ENGAGED (GATE: i_std, ii_gap, iii_W, iii_q; replay gate 0.384 vs negatives 0.176 at the last step;
  12 of 15 lived negatives kept, heard-text hold; GATE_LR fallback not used).
- GATE: R_Q 1.103, R_RL 1.167 (futility F1 fires: <= 1.5 on both windows; GO bar 2.0); K_Q 0.905, K_RL 0.993 (told
  questions vs never-told questions: no separation); ADDR 2/8 vs UNG 3/8, FRAME 4/8 (F2 fires; single-row resolution,
  F1 is the load-bearing line). FRAME (scrambled-content positives) R 1.185 / 1.246, D 0.216: at least as good as GATE.
- What the gate learned: sentence FORM. Gate on told statements (Tp, Ta) ~0.40 vs ~0.20 on every question class (P, P',
  U, N); SELF 0.399. That is the S1k / S4 pattern: statement vs question, not told vs untold content. ABST 0, answer
  rate 1.0 in every arm.
- Skeptic (fresh, sonnet, read-only, lenses a/b/c): **STANDS** (rule committed before data and applied as written; gate
  live at read time; no read bug; F2 alone would be weak, F1 carries it).
- Verdict on THIS method (WKV-read sigmoid gate on the rank-8 adapter, trained jointly in one retrofit night, heard-text
  hold, 1.5B, one dev home). The capability stays open. Blurting stays PARKED (stocktake section 6): Rank 2 was the
  allowed architectural reopening and it reproduces the CKG/DNE finding that the frozen cortex's state at these
  positions carries frame and form, not content. Blurting levers 23. Switch `Brain(slept_gate=...)` stays default OFF.
