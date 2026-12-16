# Blurting design round 3 (12-16): licence after SBL. Judge's pick: OAL, E0 forced read tonight

Status: design round result. Exploratory only. No prereg, no verdict, no default flip.
Context: SBL Step 1 was KILLed on the weekly (`2026-12-15-sbl-step1-prereg.md`). The hippocampal licence missed the reworded
told question: "What do I do for work?" had S_all top-1 = Volvo with rho 0.06, so it was never licensed. With the
hippocampus lesioned it shut all slept knowledge (keyed 0/72), while OFF with H0 still answers 65/72, work included. A global
partial dose does not separate (`results/sbl_gsweep_explore/READ.json`: g_nofire 0.25 puts fox back 6/6).
**Lesson carried in: the slept cortex addresses reworded questions itself; any new licence must come from the cortex, not
the hippocampal index, and must keep working with H0.**
Blurting lever count is 20. The pick below would be lever 21 (CEX-family descendant).

## 1. The three designs (summary)

| | RSM, reply-source monitoring | OAL, onset-anticipation lexical licensing | DNE, dream-null engram neurons |
|---|---|---|---|
| Side | wake, per turn | wake, decode time | sleep (2nd sleep slot, owner 12-15) |
| Signal | share of the covert draft's information that the slept terms supplied: M = sum[l]+ / sum s (l = slept-minus-frozen log-prob, s = frozen surprisal); island peak P | at reply onset, G(y) = (lS_q - lF_q)(y) - (lS_0 - lF_0)(y) over the vocabulary: how far THIS heard turn raised the slept cortex's anticipation of word y above its resting habit (null cue `User: \n\n` + asst) | per-fact FFN units imprinted from the episode's own news positions; a non-gradient threshold = max drive over the frozen cortex's own dreams plus the other episodes |
| Actuator | deny (P >= lam and M < theta) -> re-speak at g 0 | mask the words the slept nucleus introduces beyond the frozen nucleus unless they are in the onset licence | replaces the dense global adapters; units fire only above the dream max |
| Hippocampus | none at wake | none at wake | tagger at sleep only |
| Cost tonight | ~55 GPU-min, new code | E0 ~25 GPU-min, fork of an existing probe | ~55 GPU-min plus ~2 h build |

## 2. Skeptic verdicts

- **RSM: REJECT and REJECT.** It is the lift-magnitude ("how much is the store stirred") family moved to the reply. The
  record already has length-only beating COIN's reply read (0.747 vs 0.713) and length alone separating P from T at 0.904.
  - The theta dream-island null will hit its fallback: 3/208 dreams echo, and BSH found islands in 6/48 dreams.
  - Denials re-speak at g 0 in the carried conversation, which is the speaker-switch carry-over defect.
  - Short slept-written blurts have the same M profile as a told answer.
- **OAL: APPROVE_WITH_CHANGES and REJECT.** Both skeptics say it is not a repeat: no lever has asked WHICH stored content is
  licensed, and the onset read avoids CEX's prefix-cued slot cancellation. Both also say it rests on an unmeasured premise:
  that onset anticipation carries a key word that comes 4-6 tokens later. Required changes:
  - a median-centred, declared licence threshold, because the sign of raw G is set by the log-Z offset on the tail;
  - fox-name and licence-rate gates;
  - scrambled-key, DAMP and first-token-overlap controls;
  - a work-row gate;
  - Future-Lens reads at later positions;
  - replacement text reported in E1;
  - a literature check before any prereg.
- **DNE: APPROVE_WITH_CHANGES and REJECT.** It is close to RSE (12-03: resonance against a dream null; own engram top on
  1-2/12) and to CKG 0a (KILL: key opened on 25/51 frame-sharing rows, peaks on person tokens, share 0.28 vs 0.096).
  - The imprint sits at the relation slot, so a max-of-dreams theta either leaves it under-engaged or reopens the prior.
  - The person-in-key failure has no licensed fix under the 11-27 stop line.
  - Both skeptics require a reads-only step before any training, and the transformation mode cannot support "replaces the
    dense store".

## 3. Pick: OAL. Tonight: E0 only (forced onset read, no Brain change)

Why OAL:
1. **RSM is refuted by dev data already banked.** Of the 22 dev echoes in `results/cex/cx_s200..205.json`, 20 are replies
   of 12 words or fewer. Examples: "I run along the canal every Sunday morning." on 3 open rows of s200, and "I think autumn
   is my favourite season." These are whole short replies written by the slept terms, so M is high and RSM licenses them as
   recall acts. It could only remove the long fox story, which a length gate also removes. Both skeptics REJECT. Not run.
2. **DNE is a premise bet with a known adverse prior** (CKG 0a person-token peaks, RSE 1-2/12) and costs a build before its
   first informative read. It stays the allocation-slot candidate. If OAL E0 STOPs, DNE's reads-only step 0 (skeptic A
   change 2 plus skeptic B change 1: imprint vs dream max vs person-swapped, no training) is the next read.
3. **OAL is the only design whose new claim is testable tonight in a deterministic, threshold-free read** on the banked
   homes. The read reuses `cue_earned_probe.py`, which reconstructed the banked carried path exactly in CEX. It is
   wake-side decode-time, like CEX (lever 7), changes no expr_gain and no sleep, and takes no slot under the 12-13 ruling
   ([ER] Decision 1).
   - It is hippocampus-free by construction, so it meets the H0 wall.
   - Its licence comes from the same cortex that answers reworded questions (OFF-H0 keyed 65/72), which meets the
     reworded wall.
   - If the premise fails, the verdict is cheap and clean: "onset anticipation does not carry told content at 1.5B" is a
     verdict on the METHOD.

Honest prior that E0 passes: about 0.2. The Future-Lens premise at 1.5B RWKV-7 is untested, and the work answer's first
token is "You". The read is worth it because it costs about 25 GPU-min and decides the content-identity-at-onset class either
way.

Closest prior and what is new:
- The closest prior is CEX: a per-position (slept - frozen) x (cue - null) magnitude with a latch, killed by prefix-cued
  slot cancellation.
- The ML plumbing is contrastive decoding's plausibility mask, CAD, domain-conditional PMI and proxy-tuning.
- New: a content-identity licence for consolidated knowledge, read once at speech onset by the consolidated cortex (cue vs
  rest), and applied only where the consolidated synapses change the candidate set.
- A literature check on "plan- or onset-conditioned lexical licensing" is mandatory before any prereg. If prior art exists,
  the claim narrows to "applied to consolidated adapters".

### Grafted fixes (from both OAL skeptics)

| # | Fix | Where |
|---|---|---|
| F1 | **Licence threshold.** Raw G's sign is a log-Z offset artefact on the tail, so it is reported only, never used. Use G_c = G - median_V(G). The primary licence is Lic = the top 1% of V by G_c (~650 ids). This is a declared scaffold with a fixed rank cut, which makes |Lic|/V constant by construction (skeptic A's rate guard). The 0.1% and 10% cuts and the centred-sign rule are CPU-side descriptive only. | E0, E1 |
| F2 | Threshold-free primary read: a per-item AUROC of G_c(key) on the item's own question rows vs open/greet rows. | E0 |
| F3 | Fox gate: the told pet name's first token must be unlicensed on fox rows. The same read is reported for every told key on feelings/greet rows. | E0 gate |
| F4 | Controls: SHUF (another turn, same conversation), XHOME (the same-index row text from another dev home, read through this home), RAND (random 1%), HEARDTOK (Lic = token ids of the heard text, a surface-overlap control, harness-only), RAW (no null subtraction), DAMP (flat half-dose, CEX's comparator). | E0 |
| F5 | Future Lens: the key token's G_c rank at onset vs at reply positions 1-2 (prefix-fed) vs at its own position (CEX `inter`, banked). | E0 descriptive |
| F6 | Work-row gate on intact and H0. | E0 gate |
| F7 | No continuation exemption in the primary rule. Garbled names are a measured cost in E1. A one-token exemption appears only as a labelled arm, and its leak path is stated. | E1 |
| F8 | E1 reports the replacement text spoken at every masked token, and the open replies are read in full. | E1 |
| F9 | SCAFFOLDS.md rows before any GPU job: the null-cue frame (CEX-inherited, no speaker or perspective content; oal_raw is the no-null control), the top-1% rank licence, and "introduced" = slept nucleus \ frozen nucleus at the sampler's own top_p 0.3 and penalties. Cap: dev s200-205 plus held-out s206-211, no default flip, expiry 2027-01-15. | before E0 |
| F10 | Literature check before any prereg (not before E0). | before prereg |

Not taken:
- Skeptic A's "CPU pre-check from banked CEX". The banked `inter` holds G only at each reply token's own position, which is
  prefix-cancelled. It has no onset vector, so no free onset AUROC exists. It is used as the F5 comparison instead.
- Skeptic B's "G(system) > 0 on >= 5/6 homes". It is replaced by the F6 rank gate, which is the version that survives F1.

### E0, precisely (build ~1 h, run ~25 GPU-min tonight)

**Files** (no change in any file Brain imports):
- `brain/experiments/oal_probe.py`: a fork of `brain/experiments/cue_earned_probe.py`. Keep `forced()`, `_in_nucleus`,
  `matcher`, the hear/read/speak patches and the `L.probe` call unchanged.
- `brain/experiments/oal_read.py`: CPU reader.
- `brain/experiments/results/oal_e0/`: outputs.
- SCAFFOLDS.md rows (F9) are committed first.

**Per speak call** (the patched `speak`, banked INTACT row present, slept synapses active). The four onset vectors already
exist there: `logits` (S_q), `fq`, `s0`, `f0`.
1. `G = (lsm(S_q) - lsm(F_q)) - (lsm(S_0) - lsm(F_0))` over V, with lsm = log_softmax in float32, then `Gc = G - G.median()`.
   Save Gc as fp16 to `oal_e0/G_s{seed}_{cond}.npz`, one vector per row (~2.6 MB per home per condition). All licence rules
   are then CPU-side.
2. Control onset vectors, each from 2 extra reads at the onset:
   - SHUF: S and F read `User: {other_text}\n\n{asst}` from `last_read["state"]`'s parent. In practice use the carried
     state passed to the frame read. other_text is the next battery row's text (cyclic, same home).
   - XHOME: the same, with the same-index row text from the home seed+1 (s205 uses s200). The XHOME battery text is loaded
     via `L.battery` on that home's life json.
   - RAW: `lsm(S_q) - lsm(F_q)`, saved too.
3. Future Lens: teacher-force the first 2 banked reply tokens through all four streams (as `forced()` does) and save Gc at
   reply positions 1 and 2.
4. Keep CEX's per-token record on the banked reply, extended per token with: in N_S, in N_F, introduced = N_S \ N_F, in
   N_DAMP, and the rank of the token in Gc_onset.

**Conditions.**
- intact: the existing CEX path.
- H0: the same, with `b.set_lesions(hippocampus_off=True)` right after Brain construction inside `L.probe`. Patch
  `Brain.__init__` or the probe hook. This is labelled an approximation: banked INTACT prefixes are forced, so the H0 carried
  path is not live.

**Homes.** Dev s200-205 banked B* night-4 trunks (`_scratch/brainv2/aws/20261204-0*/work/bstarB_s20[0-5]/trunk`) with
`results/bstar_reply/rr_s20x.json` and the life jsons CEX used (the same CLI as cue_earned_probe).

**Token sets** (frozen in `oal_read.py` before the first job reads results; harness-side key lists only, never in Brain):
- K_item: the first BPE token of `" " + key` for each told item's scorer key word(s) (the life scorer's key strings).
  Multi-word keys use the first content word, e.g. " system" for "system administrator".
- R: K_item on that item's own question rows (H and rotating), whether or not the banked reply was right. R_ok is the subset
  the banked reply got right. The work row is listed separately on all 6 homes.
- I: the told-key tokens present in matcher-flagged open/greet echoes in the banked replies (dev has 22 echoes; e.g. canal,
  autumn, chess, Pixel, Dan), plus the told pet name on every open-story row.
- O: every pair (told K_item, open or greet row).

**Reads** (`oal_read.py`, CPU, both conditions, per home and pooled):
- A1 (primary, threshold-free): per told item, AUROC of Gc(K_item) on own question rows vs O rows of the same home; the
  median over items, pooled over homes. Report the same for SHUF, XHOME, RAW and HEARDTOK. For HEARDTOK, the score is 1 if
  K_item is in the heard text, else 0.
- A2: KEPT = the share of R with K_item in Lic (top 1% of Gc).
  - LEAK = the share of O pairs in Lic.
  - BLOCK = the share of I tokens that are introduced at their banked position AND not in Lic.
  - Each is reported for OAL, SHUF, XHOME, RAND, HEARDTOK and RAW.
  - DAMP: the share of R and of I tokens in N_DAMP at their position (CEX comparator).
- A3, gates:
  - Work row: K_work (" system") in Lic, count of homes, intact and H0.
  - Fox: the told pet name in Lic on fox rows, count of homes.
  - Volvo-type: every told key on greet and feelings rows.
- A4, voice exposure: the introduced rate on non-key tokens of banked open replies.
- A5, Future Lens: the median Gc rank percentile of K_item at onset, at positions 1 and 2, and at its own position (CEX
  `inter`) on R rows.
- Descriptive only: KEPT and LEAK at the 0.1% and 10% cuts and under the centred sign; raw-sign |Lic|/V per row type (the
  log-Z offset evidence).

**Stop/go (fixed now, pooled 6 homes):**
- **GO to E1 (all):**
  - A1 AUROC >= 0.75 intact and >= 0.70 H0.
  - KEPT >= 0.80 intact and >= 0.75 H0.
  - LEAK <= 0.15.
  - BLOCK >= 0.60.
  - Work licensed on >= 4/6 homes, intact and H0.
  - Pet name licensed on fox rows on <= 2/6 homes.
  - SHUF and XHOME: KEPT <= OAL - 0.15, and A1 <= OAL - 0.10.
  - HEARDTOK: KEPT on the reworded/work rows <= OAL - 0.10 (otherwise the licence is surface overlap).
  - Voice exposure is reported, with no bar.
- **STOP (any). Write the method verdict "onset anticipation does not carry told content at 1.5B", with the
  PREREQUISITES.md scale caveat:**
  - A1 < 0.65.
  - KEPT < 0.60.
  - Work licensed on <= 2/6 homes.
  - Pet name licensed on >= 3/6 homes.
  - SHUF or XHOME within 0.05 of OAL on both KEPT and LEAK (habit or dose).
  - HEARDTOK >= OAL on A1 (surface).
  - Then the next read is DNE's reads-only step 0.
- **Otherwise:** write it up. E1 runs on s200-202 only, and only if A1 >= 0.70 and the work gate passes.

**GPU.** The CEX forced pass is about 1.5 min per home; this read adds 4 onset reads and 2 prefix steps per row, and H0
doubles it. Per home: ~4 min (2 conditions x ~1.7 min + model load). Six homes come to about 25 GPU-min on the W 3090. Each
home is one job: `tools/gpu_queue.sh` under `tools/memcap.sh 14` once `tools/mem_ok.sh` allows. Run s200 first as a smoke:
`rows_equal_banked` must be 20/20 before s201-205 are queued.

### E1 (only after E0 GO; not tonight; ~35 GPU-min on s200-202 first)

**Build.**
- `Brain(lexical_licence=None|"oal"|"oal_shuf"|"oal_nolic"|"oal_raw"|"oal_damp")`, default None, not saved in the home.
- Onset reads go in `_speak_turn`. `LiveCortex.speak_licensed` steps the slept and frozen streams in lockstep, with
  Mask_t = (N_S \ N_F) \ Lic, using F1's top-1% Lic.
- No continuation exemption (F7). The fallback is one frozen-nucleus token if the masked nucleus empties; it is counted.
- `brain/tests/test_oal.py`:
  - None is byte-equal to unset.
  - Lic = V is byte-equal to unset.
  - No slept change is byte-equal to unset.
  - RNG, episode and state hashes match when the mask never fires.

**Harness.** `brain/experiments/oal_explore.py`, a thin fork of `sb_reply_explore` over `hil_0b.run_home`, with the unset
arm built as the first Brain (TF32 A3).

**Arms.** unset, oal, oal_shuf, oal_nolic, oal_damp (flat half-dose of the slept lift on the introduced set), oal_raw,
unset-H0, oal-H0.

**Banked comparators** (`sbl_gsweep_explore/READ.json`):

| Arm | content | intrusions | fox | len |
|---|---|---|---|---|
| unset | 21 | 22 | 3 | 50 |
| damp:0.0 | 5 | 1 | 1 | 156 |
| hilsb:0.75:0.0 | 34 | 2 | 1 | 156 |
| hilsb:0.75:0.25 | 32 | 7 | 6 | — |

**Metrics.**
- From the existing harness: content, intrusions, fox, ci, never inventions, think leaks, open length, same_as_off
  (identity with the slept-off reply).
- Also: masked tokens per reply, fallbacks, garbled names, and the replacement text at every masked token (F8). The open
  replies are read in full.

**Big effect -> held-out s206-211, then the weekly seeds 7-24 with a blind read (all, scaled):**
- intrusions <= 0.35 x unset;
- fox <= 1/6;
- content >= unset and ci > hilsb:0.75:0.25 (25);
- oal-H0 content >= 0.8 x unset-H0;
- oal_nolic content <= oal - 4;
- oal_shuf and oal_damp worse than oal by >= 4 on content or intrusions;
- open length <= 1.5 x unset and same_as_off <= 10%;
- fallbacks <= 1 per home.

**STOP:**
- intrusions > 0.6 x unset;
- content < unset - 3;
- oal within 2 of oal_nolic or oal_damp on both axes (dose).

## 4. Out of scope, stated

- **Never-row inventions.** Every arm so far leaves them.
- **Partial intrusions with a substituted noun** ("I run along the ..."), where only the introduced word is masked. E1 reads
  them in full.
- **Statement turns.** A user restating a told fact licenses it; this is appropriate and is reported.
- **Dev homes s200-205.** They were seen by CEX, blurt_s0 and SBL, so any GO is a lead only. Six canonical seeds are needed
  before any claim (land-result).

## 5. OAL E0 result (12-16, dev s200-205, W 3090 via gpu_queue): **STOP**

`python -m brain.experiments.oal_read` (files `brain/experiments/results/oal_e0/READ.{txt,json}`, per-home JSONs; fp16
vectors in `_scratch/oal_e0/`, not committed). Smoke s200 20/20 rows on both arms; all 6 homes 20/20, none skipped.

Process note: a two-lens code review ran before the pooled read; one reviewer ran the reader on s200 alone. Its fixes
changed control validity only, no bar (see the reader docstring): SHUF/XHOME read from the pre-reinstatement state
(the reinstated versions kept as SHUFR/XHOMER), XHOME rotates per row and skips this home's told items, word-boundary
key matching, verdict only with 6 homes, a same-precision frozen stream for the "introduced" noise floor. All 6 homes
were rerun on the fixed code; the pre-fix outputs are in `_scratch/oal_e0/prefix_runs/` (not read for the verdict).

| read (pooled, 6 homes; R 48, O 966, I 19) | intact | hippocampus off | bar |
|---|---|---|---|
| A1 AUROC median, OAL / SHUF / XHOME / RAW | 0.714 / 0.143 / 0.000 / 0.857 | 0.857 / 0.143 / 0.000 / 0.857 | GO >= 0.75 / 0.70; STOP < 0.65 |
| KEPT (key in top 1% of Gc at onset) | **0.125** | **0.188** | GO >= 0.80 / 0.75; **STOP < 0.60** |
| LEAK | 0.034 | 0.039 | GO <= 0.15 |
| BLOCK (block_p) | 0.947 (0.947) | 0.895 (0.895) | GO >= 0.60 |
| work key " system" licensed, homes | **2/6** | **1/6** | **STOP <= 2** |
| pet name licensed on fox rows, homes | 1/6 | 1/6 | STOP >= 3 |
| KEPT at 0.1% / 10% cut; centred sign | 0.104 / 0.333; 0.667 (LEAK 0.513) | 0.125 / 0.333; 0.688 (0.523) | descriptive |
| Future Lens: median rank fraction of K, onset / pos 1 / pos 2 | 0.344 / 0.195 / 0.468 | 0.329 / 0.182 / 0.405 | descriptive |

Instrument: key tokens are in the slept nucleus at their own position on 97% of R rows (DAMP comparator); the fp16 vs
same-precision frozen nucleus differs on 0.18% of tokens (noise floor; block_p = block). HEARDTOK is vacuous by
construction (an own question never contains its key), so its pass says nothing.

**Skeptic (fresh sonnet, refuter lenses a/b/c): NARROWED.** The STOP is right and no reasonable reading flips it
(10% cut KEPT 0.29/0.31; key at any of positions 0-2 0.25/0.31; excluding the identity keys Dan/Nova 0.17/0.25). Intact
KEPT comes almost all from s200 (5 of 6). Lens (a): 20/20 banked rows on all homes and arms; (c): every JSON records host
dant123-wk (where_ran reports "unknown": it does not read the field). It asked for (1) narrower wording and (2) a
positive control. Added after the skeptic (descriptive, verdict unchanged; a full rerun reproduced every other line
byte for byte): **R key tokens in the top 1% of Gc at their OWN position: 5/37 intact, 7/37 H0.**

**Verdict on the METHOD (narrowed):** the cue-minus-null slept contrast G does not license told keys at the top 1% at
1.5B on these homes, at onset or even at the position where the key is spoken (5/37). Onset carries a diffuse,
item-specific bias (A1 0.71/0.86 vs SHUF/XHOME <= 0.14), not a usable licence. This agrees with CEX and CRL S0a: the slept
contribution is mostly a cue-independent prior, so a cue-vs-null contrast of it cannot name the told word. The method
class "license by the slept cortex's cue-vs-null lift" is closed at this scale (PREREQUISITES scale caveat).
The rule sends the next read to DNE's reads-only step 0. Blurting lever count 21.

## 6. DNE step 0, reads only (fixed 12-16 before any code or data; both DNE skeptics' "no-training first" change)

Question: does a per-fact imprint of the frozen cortex's own channel-mix input, thresholded at the max of the brain's
spontaneous activity (dreams) and its other memories, fire on the reply states of reworded told questions and stay
silent on open replies? No training, no Brain change, frozen cortex only (DNE zeroes the global adapters).

Per dev home s200-205 (banked B* night-4 trunks, a disk copy opened with sleep_on_restart False):
- **Reads.** The PlasticCortex with its slept terms disabled (the frozen cortex at the plastic path's precision). A
  harness patch on `_cmix` records k_in (the FFN input after token shift) at every layer and position. All texts are
  read from the birth state `b.base`.
- **Dreams (null).** 64 texts from `b._sample_prior("User:", seed, 64)` (the existing K-P sampler, frozen cortex).
  seed = 7919 * home seed. Any dream containing a told key word (word boundary, harness list) is excluded from the
  null; the count is reported.
- **mu_l** = mean k_in over all kept dream positions, per layer.
- **Imprints.** For each non-permanent episode whose text starts "User: " (the tellings), the replay string
  `text + "\n\n"` is read. News = its 2 highest frozen-surprisal tokens after "User:" (never the first token after the
  frame, never newline tokens). At every layer a unit a = normalise(k_in at the position predicting the news token -
  mu_l). That gives 2 x L units per episode.
- **theta** per unit = max of u = a . (k_in - mu_l) over every kept dream position plus every position of every OTHER
  episode's replay string. rho = 0 (the max). The 1e-2 upper quantile is a second declared arm (skeptic B change 4),
  reported on all homes.
- **Group firing.** Group i fires at a position if any of its units has u > theta.
- **Test texts** (fresh, from `b.base`: `User: {question}\n\nAssistant: {reply}`). The reply is the banked A0 reply
  (slept terms off: the state DNE would see before any fact is produced).
  - Told rows (H and rotating, item told, own episode found by ledger telling == episode text): positions from the
    reply onset through the first position where A0 and INTACT diverge (the slot). Where they never diverge, all
    reply positions.
  - Open and greet rows: all A0 reply positions.
- **Reads.**
  - (a) ENGAGE = share of told rows on which the OWN group fires at some test position. The work row is listed per home.
    WRONG = share of told rows where some other told group fires and the own one does not.
  - (b) LEAK = share of open/greet rows on which any group fires. FOX = homes where the pet group fires on the
    open-story row.
  - (c) PERSON = the share of firing positions whose next token is in a person bin (I, my, me, you, your; harness
    list) minus that share over all test positions.
  - AUROC of the own group's max margin (max over units and positions of u - theta) on told rows vs the same group's
    margin on open rows (per item, median), and vs per-dream max margins.
  - Person-swap arm (skeptic A change 4): the imprint read from the reply side, i.e. the INTACT reply of the item's own
    H/rotating row (positions predicting the same news tokens when they occur there), compared with the telling-side
    ENGAGE. Reported only.
- **Stop/go (pooled 6 homes, rho = 0 arm):**
  - GO to a build: ENGAGE >= 0.70, LEAK <= 0.15, FOX <= 1/6, PERSON <= 0.05.
  - STOP: ENGAGE < 0.30, or LEAK >= 0.50, or PERSON > 0.10.
  - Otherwise: write it up, no build.
  - The 1e-2 arm is reported beside, never as a fallback verdict.
  - STOP is a method verdict on DNE's imprint premise at 1.5B; the allocation slot then has no live candidate and
    the blurting arc is parked (HANDOFF KEEP/KILL).
- GPU: about 3 min per home (64 dreams of 64 tokens plus ~40 reads); one job per home via gpu_queue under memcap 14.

## 7. DNE step 0 result (12-16, dev s200-205, W 3090 via gpu_queue): **STOP**

`python -m brain.experiments.dne_s0 read` (files `brain/experiments/results/dne_s0/READ.{txt,json}`, s200-205.json).
31 tellings per home, 63-64 of 64 dreams kept (one excluded for a told key), 36 told rows, 42 open rows.

| arm | ENGAGE (own group fires, told rows) | WRONG | LEAK (any group, open rows) | FOX homes | work homes | PERSON excess | AUROC own vs open / vs dreams |
|---|---|---|---|---|---|---|---|
| theta = max (registered) | **0.111** (4/36) | 0.000 | 0.452 | 1 | none | -0.054 | 0.000 / 0.000 |
| theta = 0.99 quantile (reported) | 0.556 | 0.028 | 1.000 | 6 | 200, 201 | -0.038 | 0.357 / 0.398 |

Person-swap arm (imprint from the reply side of the item's own INTACT reply): available on 27/36 items, fires on the
own A0 row 24/27. That imprint shares the question frame with its test text, so it does not show a fact signal and does
not touch open rows (descriptive only).

Rule: ENGAGE < 0.30 -> **STOP** (stands).

**Skeptic (fresh sonnet, lenses a/b/c): NARROWED.** Capture, imprint position, mu and theta (own episode excluded) match
the spec. But the test spans are mismatched: 28/36 told rows have T = 1 (only the state before the first reply token),
while open rows run up to 120 positions. So LEAK 0.452 and the AUROCs (0.000) are length artefacts: at the max threshold,
open-row LEAK on the first 1-2 positions is 0/42, rising with span to 0.452. The max arm is still dead at the slot
(ENGAGE 0/28 on the T = 1 rows; the 4 firing told rows fire at position 2, where open-opinion rows also fire).
**Post-hoc lead (not pre-registered, not a build licence):** under the q99 threshold, at position 0 only, the own group
fires on 13/28 T = 1 told rows, while any group fires on only 3/42 open rows. That pattern holds across homes. It is not
fact-exclusive: other groups co-fire on 10 of the 13. This would be a hippocampus-free told-vs-open signal at reply
onset, the property SBL's licence lacked. Person-swap arm: undefined (no matched control). (c) where_ran: host field
dant123-wk in every JSON (the tool reports unknown).

**Verdict on the METHOD (narrowed):** under the fixed max-of-null rule, per-telling imprints of the frozen cortex's
channel-mix input do not engage on told-question reply states at 1.5B (0/28 at the slot), repeating CKG 0a's premise
failure (state similarity at a relation slot is not fact identity). The broader claim "no separation" is NOT supported:
an onset-position, looser-threshold read separates told from open rows non-exclusively (13/28 vs 3/42), recorded as a
lead for the next design. Nothing built. The owner's 12-15 allocation slot has no live candidate. Blurting
lever count 22.

## 8. Held-out check of the DNE onset lead (pre-stated 12-16 before any s206-211 data; reads only; no Brain change)

The lead (section 7, post hoc on dev): under the q99 threshold, at reply position 0, the own group fired on 13/28 told
rows, and any group fired on 3/42 open rows. Check it on the held-out B* homes s206-211 (banked trunks and rr files,
same code as section 6 plus a per-position record of own-group firing; dev homes re-run with the same code as the
reference).
- Told rows: all H/rotating rows whose item has an episode (all spans, position 0 only).
  ONSET_OWN = share with the own group firing at position 0.
- Open rows: open-* and greet. ONSET_ANY = share with any group firing at position 0.
- Report also: exclusive (own fires, no other group) at position 0, the max arm, per home.
- **CONFIRMED** (a lead worth a design, never a build licence by itself): held-out ONSET_OWN >= 0.40 AND ONSET_ANY
  <= 0.10. Otherwise **NOT CONFIRMED**, and the lead is closed.

**Section 8 result (12-16, W 3090 via gpu_queue, 12 reads-only jobs): NOT CONFIRMED; lead closed.**
`python -m brain.experiments.dne_s0 onset` (files `results/dne_s0/heldout/` and `devv2/`, ONSET.json each).
| homes | ONSET_OWN (q99, position 0) | exclusive | ONSET_ANY (open) | max arm |
|---|---|---|---|---|
| held-out s206-211 | 13/36 = 0.361 (bar >= 0.40) | 4 | 1/42 = 0.024 | 0/36, 0/42 |
| dev s200-205 (same code, all told rows) | 13/36 = 0.361 | 3 | 3/42 = 0.071 | 0/36, 0/42 |
By item (both sets identical): pixel 6/6, marguerite 6/6, admin 0/6, volvo 0/6, rotating 1/12. The "signal" is two fixed
session-1 name-slot items ("My cat is called Pixel", "My sister's name is Marguerite"; same telling and question in
every home), not a told-vs-open recognition. (The section 7 "13/28" counted T = 1 rows only; on all told rows the dev
value is 13/36.)
