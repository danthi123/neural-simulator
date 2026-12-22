# The biology-first track: what it achieved functionally (audit, 2026-12-22)

**Status.** Desk audit. No code, no runs. Two read passes (an audit and an independent verifier) opened the sources cited below. This doc uses the verifier's corrections where the passes disagreed. "UNKNOWN" means the record does not settle it.

**Why this exists.** The owner asked (2026-12-22) whether to go back to the pre-pivot work and go all in on faithful biological mimicry, instead of designing mechanisms and hoping they work. This doc gathers the evidence on that question. **It makes no recommendation in the owner's place.**

---

## 1. What the old track was

**The mission was biological faithfulness.**
- It was written as "completeness + faithfulness of the biological emulation, not a benchmark score", with success defined as "TRUE CONSCIOUSNESS" on the emergentist bet (`docs/CLAUDE_RATIONALE_ARCHIVE.md` l.336-341).
- Its non-negotiables included "never trade faithfulness for speed", one spiking substrate, and "no defer" (l.373-386).
- Activity ran mainly 2026-04 to 2026-11-02, after a 125-day gap; the first commits are from 2025-11-29 (`docs/plans/2026-09-29-acceleration-report.md` §1-2.1).

**The old track itself relaxed faithfulness before the pivot.** Owner rulings:
- 09-18: per-mechanism realism trades are allowed (archive l.384).
- 09-19: Qwen becomes the permanent mouth (archive l.342; `docs/plans/2026-09-19-roadmap-with-a-permanent-llm-mouth.md`).
- 09-25: "biological fidelity never counts as evidence" by itself; an ablation is required (archive l.386).
- 09-29: integration first, with a faculty on by default as the unit of progress (archive l.352).

**What kind of biology it was.**
- Faculty-level emulation: Izhikevich/LIF bridges per faculty, plus VSA/FHRR phasor algebra with host cleanup.
- It was not a neuron-for-neuron human brain. A grep of `docs` found no whole-brain or connectome scoping. A "faithful human brain" project would be a different, larger project that no record file scopes.

## 2. What it achieved and did not

| capability | result | source |
|---|---|---|
| **Own words** | Never. Every word came from off-bridge Qwen2.5-0.5B or a template stub wording a brain-chosen triple. Sample replies: "The dog chases cat.", "The brain learns words." Stage-2 C1 (conversation) 0/6, all sub-clauses 0/6. | `research/findings/raw/_brain_chat_tui_smoke.json`; `research/findings/2026-10-26-stage2-exit-gate-RESULT.md` l.21, 38 |
| **Brain-native language** | The own-voice arc (08-08 to 09-19, 68 findings) was falsified three times and retired. The best deployable LM beat a trigram by +0.05 nats at deep context and lost at depth 2 (-0.49) and on WT103. The 267M WKV port (val ppl 45.66) was trained with BPTT gradients, quarantined, and never wired in. No language result trained by a biological learning rule exists in the record. | acceleration report §2.4; `docs/plans/2026-11-02-pivot-functional-digital-brain-DECISION.md` l.30 |
| **Learning in conversation** | A taught fact could be recalled within a session. But chat-time weight change was max\|dw\| = 0.0 on every turn, with 278,364 synapses frozen at gain 0. A host `.kb` list decided chained answers: scrambling it moves the conclusion, while the spiking-read lesion changes nothing (7/7). Persistence and one-brain were default OFF, so nothing survived a restart. | `research/findings/2026-09-24-chat-time-plasticity-audit-*.md` l.181-184; `research/findings/2026-10-26-c2-kb-scramble-host-ownership.md` l.134-147; DECISION l.47 |
| **Bulk knowledge** | 78,857 Wikidata facts were imported, not learned, one 129-neuron bridge each (~5.4 GiB). FHRR composition with host unbind and host argmax. Recall 1.0 at a median 1.1 s and p95 2.2 s per query. | `research/FAILURE_LOG.md` l.398, 411; `research/findings/2026-08-29-knowledge-scale-79k-facts-recall-solved-latency-is-the-wall.md` |
| **Who decided** | On the measured seams, host code made 0.958 of decisions (neural 0.042). On the call-graph seams the host share was 0.844 (neural 0.000). Curiosity was host arithmetic, replayed 693/693 with 0 mismatches. These figures cover named seams only. | `research/findings/2026-10-02-host-share-baselines-RESULT.md` l.31-33; `research/findings/2026-10-26-stage2-fail-diagnoses.md` l.109-125 |
| **Integration** | The "one bridge" capstone shows interleaved max\|err\| = 0.000, i.e. byte isolation. Calling that co-residence rather than integration is the pivot memo's reading. Reply-level load-bearing fraction was 22/41 = 0.537. d5-consolidate, sleep-replay, gnw-bus and da-gated-encoding were 0/6. The "done" count was 5 of 71, flat from 09-16. | `research/findings/2026-07-20-single-shared-substrate-CAPSTONE-*.md`; `research/findings/2026-11-02-lbf-at-head-gate-seeds-RESULT.md` l.31, 57; `_scratch/era_comparison_2026-12-16.md` l.19 |
| **Stage exits** | Stage-1 attempt 1 failed; its C4 failure was later corrected to instrument-undefined. Attempt 2 passed 6/6, with caveats: the lesions changed framing not content, replies were byte-identical across seeds, and valence r ≈ 0.82 hid sign agreement of only 0.46-0.67. Stage-2 failed 4 of 5: C1 0/6; C2 correct 6/6 but failing its permuted control 0/6; C3 0/6; C4 correct 5/6, failing on capability absent on s101 with sign_correct_all 0/6. C5 (inner workspace) passed 6/6. The retake was stopped 11-02 and never scored (27056bf53). | `research/findings/2026-10-04-stage1-exit-gate-RESULT.md` l.14-22; `research/findings/2026-10-16-stage1-exit-attempt2-RESULT.md` caveats 1-3; Stage-2 exit RESULT table |
| **Physiology** | A 1 ms explicit-Euler step drove neurons in 12 organ labels out of range, down to -89,600 mV in loop-WM. Those non-biological spikes changed decisions, including the Stage-2 s101 joy miss and a BG breach. | `research/findings/2026-10-26-membrane-census-dev7.md`; stage2-fail-diagnoses l.24-60 |
| **Biological learning rules** | STDP, R-STDP, three-factor, spiking deep credit and e-prop failed or stayed partial. gap#4 ran 69+ days (110 findings, 469 commits) and was still UNDEFINED. 97% of gap#5's "learning" was a w_max clamp, identical at lr = 0. The new core's retry at 0.1B/0.4B got 0-2 of 12 facts, with credit cosine 0.012-0.036. It was never tried at 1.5B, and at 0.1B the gradient reference itself sits at the floor. | `brain/research/2026-12-22-blocker-record-audit.md` §1 B1, K6; acceleration report §2.4 l.129-130 |

**Real wins, all toy-scale or host-assisted**
- **Abstention** on untaught questions: "I don't know about that", via a host-owned gate. The new core has B*-gated z abstention, but "says it doesn't know" (#291) is PARKED.
- **Prospective memory** in live chat: an oven reminder fired four turns later. It worked on 5/6 seeds, with s44 a borderline miss (plasticity audit l.139-141; `docs/PRODUCTION_INTEGRATION_LEDGER.yaml` l.174).
- **Inner workspace**: Stage-2 C5 passed 6/6.
- **Entity-instance layer**: 6/6 on a tiny vocab, with a host parse. See `brain/research/2026-12-22-entity-barcode-port-audit.md`.
- **DG replay separator**: halves false recall between two similar memories (6/6, toy LIF; `research/findings/2026-08-19-replay-pattern-separation-DG-separator-*-6seed-GO.md`).
- **Hebbian bind on spiking synapses**: held-out 1.000 with 0 collisions (`research/findings/2026-08-11-spiking-hebbian-STP-bind-*.md`).
- **Delta-rule binder**: works on correlated codes (`2026-07-17-keystone-2-*`, 3 seeds).
- **Valence**: follows a word-norm map (r ≈ 0.82, sign agreement 0.46-0.67).

None of these was shown to change the wording of a reply in a native-speech setting. "Which of N sources" monitoring was NEGATIVE.

**Retractions and artifacts**
- `docs/RETRACTED.md` has 24 rows, among them source-monitor calibration GOs that were instrument artifacts, and the C2 `_hard_reset` bug that flipped about 9 GOs (self-schema 6/6 → 2/6, curiosity→D6 6/6 → 3/6).
- Outside the registry:
  - the CA3 07-18 GO, retracted in its own file;
  - slot-binder RETRACTION #8 (123f74144);
  - the 07-21 multi-referent GO, marked `status: retracted` with no stated reason;
  - LBF #1 overstated (0.843 decision-field vs 0.535 reply-level; acceleration report l.41).

## 3. Scale, hardware and time

**Scale**
- About 31 organ types ran on 26-47 bridge instances per conversation (DECISION l.26).
- Components: a 7,002-neuron pool; a 54,320-neuron composer, of which 45,856 are RF phasors and not membranes; 9,360 loop-WM neurons (membrane census).
- 78,857 × 129 ≈ 10.2M neurons, almost all of it fact storage.
- Peak RSS was 6.5-8.2 GB.
- Total synapse count: UNKNOWN. A 20k-neuron bridge at 2% recurrence is about 8M synapses (`research/findings/2026-06-17-scaling-profile-3090-latency-is-the-wall-not-vram.md` l.25).

**Against human cortex** (~16B neurons; an external figure, not in the record)
- About 1,600× (≈ 3.2 orders of magnitude) against the 10.2M total.
- About 5 orders against the ~70-100k functional (non-storage) neurons.

**Hardware**
- numpy CPU on the home server, with gate waves on the 3090, the mini-PC pool and AWS r7i.4xlarge (Stage-1 attempt 2 cost ~$9.26).
- The hardware roadmap calls a custom ASIC "multi-million-dollar, multi-year" (`docs/plans/2026-06-18-hardware-acceleration-neuromorphic-roadmap.md` l.47, 303).
- The same doc lists SpiNNaker at ~1B neurons (l.231) and Loihi Hala Point at ~1.15B neurons (l.269).
- So there is no evidence of a path on one 3090. That is not the same as "no path".

**Latency** (06-17 profile at D = 512, before later speedups)
- About 160 ms per composer bind, 97.7% of it kernel-launch overhead.
- About 0.8 s per query over 50 facts.
- 08-30: codebook caching cut the median 31.7%, byte-identical (knowledge-scale finding).
- The D5 BTSP write took ~510 s per topic on numpy, "seconds" on cupy (`webapp/server.py` l.3622-3625).
- A probe arm loading the 79k store never finished in 7 days (FAILURE_LOG 10-17).
- Whole-turn latency: UNKNOWN.

**Time** (acceleration report l.34-46, 125-134)
- 11,521 commits; only 2.7% touched `sim/`.
- Arc lengths:
  - A1 consolidation: ~4 months, never wired;
  - gap#4: 69+ days;
  - gap#5: 62 days;
  - own-voice: ~6 weeks;
  - vision satdiv: 29 days ("capability_go was 0/6 all along", 41d4604b4).
- Rework keywords appeared in 41-64% of monthly commits (16-29% counting subject lines only).
- Direction changed about once every 7 days late on.

**Why the 11-02 pivot happened** (DECISION l.3-38)
- The owner's goal by then was fluent, open-ended conversation that learns and grows, "even if it's a very young person". It was no longer "true consciousness".
- The memo found:
  - no single substrate;
  - no growth or learning;
  - conversation "met by the system, not by the brain".
- Causes of slowness it named:
  - work aimed away from the goal (research/runners +110,841 lines vs `sim/` +1,612);
  - coordination overhead;
  - 111 VOID/UNDEFINED/CONFOUND results;
  - one shared GPU.
- Ruling 2 declares the realism trade: pretrained cortex = evolution and childhood, with local rules after birth, "reversible if a local-rule method reaches the same quality" (DECISION l.8).

## 4. What it still offers the new core

| asset | state in `brain/` | note |
|---|---|---|
| Biology catalog and prerequisite reasoning | in use (`brain/PREREQUISITES.md`) | The 12-16 era comparison credits the old track's biology knowledge, not its machinery (`_scratch/era_comparison_2026-12-16.md` §5-6). |
| DG separator | ported as `brain/dg_separation.py`, inert (rows carry no entity); the lure gate passed Step 0a, then a refuter KILLED it (620373bfb, 624278109) | |
| source monitor | ported as `brain/source_monitor.py` (d527aca04) | screen outcome UNKNOWN |
| recognize-or-mint binder (RUNG6c, spiking 08-11) | not ported | the best port shape for 12-20 Rank 2; see the barcode audit |
| role-filler delta-rule binder | not ported | the cortex already has an RWKV-7 delta-rule state (`brain/ARCHITECTURE.md` l.12) |
| prospective memory, inner workspace, abstention gate | none in `brain/*.py` for prospective memory | host-assisted in the old track |
| FHRR composer, 79k LTM bridges | not ported | "knowledge is learned, never RAG" rules these out as-is |

## 5. Evidence bearing on going back to biological mimicry

The owner's framing is that designed mechanisms keep failing and faithful mimicry might get the behaviour instead. The evidence is listed both ways. No recommendation is made.

**Evidence that favours, or leaves open, a biology-faithful approach**
1. **Never tested at a scale where language could emerge.** The old track ran about 10.2M mostly-storage neurons, 3-5 orders of magnitude below human cortex. Under the project's own rule ("judge against scale and biological prerequisites first", CLAUDE.md), its language and learning negatives are verdicts on methods at that scale, not on the approach.
2. **Biological learning rules were never tried at a meaningful scale in the new core.** They were tried only at 0.1B/0.4B, mostly on one dev seed, never at 1.5B (audit K6).
3. **The new core's own failures are also designed-mechanism failures.**
   - The weekly test saturated at 14/14, with memory off also 14/14.
   - 15-night lives degrade the LM (KL ×12.8-17.2).
   - There is no entity code, and the prior is managed by gain settings (blocker audit K5, K7; era doc §3).
4. **Where `brain/` works, the parts are biology-shaped.** Hippocampal one-shot store, sleep replay, indexing and strength by use (`brain/ARCHITECTURE.md` l.10-14). Recall drops to 0/6 when sleep is off (era doc §3). So the "biology vs designed mechanism" split is partly false.
5. **The record's latest walls name missing biology.**
   - The entity code: concept units widened by co-reference.
   - Slot cardinality: a learned schema.
   - The 12-20 doc says this code "is built, not read" (§4).
   - That is a biological prerequisite argument, not a mechanism-design one.
6. **Several old-track toy-scale biology mechanisms did reach 6/6 GOs:** the DG separator, the spiking Hebbian bind, and the delta-rule binder on correlated codes.
7. **Larger neuromorphic systems exist** (~1B neurons, roadmap l.231, 269). "No path on one 3090" is not "no path".

**Evidence against going back**
1. **The old track was already the faithful bet, for about 7 months, and did not get the behaviour.**
   - Qwen or a template produced 100% of the words.
   - Host code made about 0.96 of decisions on the measured seams.
   - Stage-2 failed 4 of 5.
   - Nothing survived a restart.
   - Chat-time weight change was 0.0.
2. **Faithfulness did not hold even inside it.**
   - Membranes ran to -89,600 mV and changed decisions.
   - Much of the "biology" was VSA/phasor idealization with host argmax.
   - The best entity mechanism got its identity decision from a host parse.
3. **Biological learning rules produced no general learning at any scale tried.**
   - gap#4: 69+ days, still UNDEFINED.
   - gap#5: 97% clamp.
   - The best language result was gradient-trained (WKV, BPTT).
4. **Several "faithful" GOs were artifacts.** See the 24 registry rows plus the unregistered retractions. The owner's 09-25 rule exists because fidelity alone was being counted as evidence.
5. **Cost and speed.**
   - Seconds per query at about 10M neurons; a probe that never finished in 7 days.
   - 11,521 commits with high rework.
   - Scaling by 3-5 orders on the reference hardware (one 3090-class GPU) has no evidence of a path in the record.
6. **The owner's 11-02 goal is conversation that learns, "even if it's a very young person".**
   - The new core delivered own words, persistence and sleep within 3 days (era doc §3).
   - The old track never delivered those in 7 months.
   - Most of that new-core gain came from a larger pretrained LM.
7. **The 12-16 era comparison already weighed going back and recommended against it** (`_scratch/era_comparison_2026-12-16.md` §6). One reviewer there judged the new core closer to "a fine-tuned language model" than "a brain". That disagreement is recorded.

**Questions the record cannot answer**
- Does biological faithfulness matter to the owner for its own sake? The 12-16 question Q2 has no recorded answer (UNKNOWN).
- What would a faithful approach mean in practice: neuron-level (no scoping exists) or faculty-level as before?
- What would biological learning rules do at 1.5B or larger? Never run.
- Whether any old-track mechanism ever changed the wording of a reply through a native mouth. UNKNOWN; the era doc says none was shown.
- What would the Stage-2 retake have scored? Never scored.
- A middle path already exists in the record: the 11-02 realism trade is "reversible if a local-rule method reaches the same quality" (DECISION l.8). This means keeping the pretrained cortex as evolution and childhood while making everything after birth biology-faithful, and the 12-20 Rank 2/3 work is of that kind. Whether that counts as "going all in" is the owner's call.
