# WR half 2b: ML prior art on picking among many similar long-term memories (2026-12-31)

Evidence tags: [A] abstract page fetched; [S] search-result summary only; [M] background knowledge, not re-checked today.
Most 2026 items are preprints; vendor scores are self-reported and not comparable. "Unshown" means "not found in this
pass" (about 25 searches and fetches), not "proven absent". (i) = many-similar disambiguation; (ii) = updates/supersession.

## Taken ground

| work | what it does | (i) many-similar | (ii) updates | gap left |
|---|---|---|---|---|
| Rerankers, cross-encoders, BM25+dense, MMR [M] | second scorer / lexical+dense fusion / diversity | partly; MMR diversifies, does not pick the true one | no | plumbing; owner ruled out |
| Recency / temporal decay [M] | score x age | no (newer chatter beats the telling) | only when newest = current | this is our class (b) |
| Generative Agents (2304.03442) [M] | recency + importance + relevance, reflections | weights only | recency; no invalidation | no supersession test |
| MemoryBank (2305.10250) [M] | Ebbinghaus forgetting, strengthen on recall | prunes | decay, not replacement | rarely-used current fact can fade |
| MemGPT / Letta (2310.08560) [M] | LLM agent pages memory, edits core blocks, sleep-time rewrite | the LLM searches and decides | LLM overwrites | quality = the agent LLM; bounded self-kept memory loses updates (Supersede) |
| A-MEM (2502.12110) [M] | LLM-made notes, links, note evolution | links neighbours | LLM rewrite | no update-vs-mention guarantee |
| Zep / Graphiti (2501.13956) [S] | LLM extracts a graph; bi-temporal edges, contradiction ends validity | entity resolution | YES, the standard answer | needs LLM extraction/judge and schema; versioned edges reported below inline history at answer time (2607.21962) [S] |
| MemStrata (2606.26511), TEM (2610.21900) [S] | deterministic (subject, relation, object) supersede ledger; versioned records | by key | YES (.33 -> .99 with vs without) | facts must be turned into triples |
| Mem0 and vendor systems [S] | extract / resolve / retrieve | partly | 92-100% claimed on LongMemEval knowledge-update | that yardstick is near saturated; multi-session stays hardest (~72-88%) |
| REALM (2609.16053), "Remember by Asking" (2609.34438), All-Mem (2603.19595) [A/S] | reconsolidation / graph edits driven by retrieval | regroups related units | unclear from abstract | reconsolidation-inspired memory is TAKEN as an idea |
| RaMem (2606.22844) [A] | anchor memory to time/session/people, match query-implied conditions | YES, targets "context collapse"; +10% F1 claimed | time anchoring only | needs the query to imply a condition |
| EM-LLM (2407.09450, ICLR 2025) [S] | surprise-based event segmentation; similarity + temporal-contiguity recall | contiguity helps neighbours | no | the CMR-style route in LLMs is already taken |
| REMem (2602.13530), Chronos, RoMem [S] | time-aware event graphs / event tuples / phase-rotated temporal KG | partly | yes, structured | text pipeline + extraction |
| kNN-LM, Memorizing Transformers, RETRO (1911.00172, 2203.08913, 2112.04426) [M] | retrieve by the LM's hidden states or chunks and blend/attend | nearest neighbour only | no (stale neighbours stay) | activation-keyed recall as such is NOT novel |
| Larimar (2403.11901, ICML 2024) [S] | external latent matrix memory; write/forget conditions a decoder | tiny scale | explicit one-shot edit and forget | not shown on long lives with many similar episodes |
| Titans (2501.00663) [S] | neural memory updated at test time by surprise | superposes, no episode identity | learned decay only | no conversational update/interference test found |
| Hopfield layers, sparse / DG-style variants [S/M] | soft associative lookup, pattern separation | capacity theory on patterns | no | no LLM-lived-memory result found |
| SSM / RWKV / Mamba state [S] | fixed-size state | weak exact recall | overwrite, not controlled | no state-as-episode-index work found (search shallow) |
| TransMem (2607.29032), CLAM (2611.20759) [S/A] | frozen-LLM hidden states / one-pass LoRA consolidation plus episodic buffer | interference among near-duplicates not reported | not stated | closest "no-lookup" rivals; updates unshown in abstracts |
| Question contrast (ours) vs CSLS / inverted softmax / QB-Norm [M] | hubness correction against a query bank | removes hubs | no | our contrast is a known move; do not claim it |

## Failure results worth using

| finding | source | why it matters here |
|---|---|---|
| Decisive memory in context: 84.0% on indirect queries; retrieved by six vector/graph/agentic systems: at most 14.4% (on-demand recall of the same facts up to 100%); an 8x bigger embedding does not close the gap; keeping memory visible before the query recovers most | InMind 2607.24368 [A] | our class (d) and the uncued goal: the query-conditioned interface itself is the failure |
| Cue-to-trigger semantic disconnect stays hard (third party: best baseline ~32%, one new system ~63%) | LoCoMo-Plus 2602.10715, JustMem [S] | same |
| Knowing a memory is stale does not mean the model acts on the new value; best model 55.2% overall | STALE 2605.06527 [A] | our second wall (good winner, reply passes 52%) has an analogue |
| Bounded self-kept memory: 92% -> 77%; 68% -> 28% as history grows 24x; more budget does not help | Supersede 2606.27472 [A] | updates degrade with length even for frontier models |
| Draft audit from stored state: .686 -> .736 | StateAuditor 2608.01619 [A] | post-draft repair is taken, and LLM-based |
| Related memories with different validity suppress update plasticity | 2608.07622 [A] | interference is relationship-specific, not only store size |
| Similarity ranking fails on updated facts (0.37-0.92); overwriting stores 0.80-1.00 | MERIT 2609.05441 [S] | plain similarity + recency is below the bar |

## Gaps: behaviour not found shown

| # | unshown behaviour | nearest prior | what would make it count | honest risk |
|---|---|---|---|---|
| G1 | Right memory shapes a reply to an indirect cue (no shared content word, user did not ask for recall) with no query-time search | InMind (diagnoses, proposes no full fix); CLAM; prompt-stuffing | InMind-style paired control: in-context ceiling vs brain, on a long life; lesion of the standing state changes the reply | highest value, matches our class (d) 28%; a small weights/state channel may carry gist, not values |
| G2 | A later mention of the same person/thing is told apart from an UPDATE with no LLM judge, no triples, no templates, from the substrate's own dynamics | Zep, MemStrata, TEM (all extract + judge); decay | rbench U-NEW kept (45/48) AND long-life class (b) falls, on unique rows | our class (b) 43%; two methods (RGR, ERG) already NULL; needs a new signal (e.g. did the new telling violate what the brain predicted from the old one, measured at encoding) - surprise gating itself is taken (Titans, EM-LLM), its use as a per-pair supersede signal was not found |
| G3 | Accuracy holds as similar episodes grow (~20 -> 200+) in one lived store, on one small consumer-GPU model, updates honoured | Supersede and MERIT show the opposite for agents | published-style curve: good rate vs store size, with zero LLM calls at write | a curve alone is not a mechanism; extraction stores can do it with a big LLM |
| G4 | Ambiguity handled as behaviour: when several similar episodes remain, the brain asks or names both, not a silent wrong pick | abstention/clarification work [M, not searched] | reply-level: wrong-confident rate down, answer rate held | weak novelty; needs its own prior-art check |
| G5 | Use changes the memory: a correction in talk ("no, the other one") re-wires which episode wins next time, without text rewriting | REALM, Remember-by-Asking (LLM/graph, retrieval feedback) | same cue wrong before, right after one correction, neighbours unharmed, weeks later | idea is taken; only the substrate-level, user-correction behaviour is open |

## Do not build (exhausted)
Rerankers, cross-encoders, decay curves or tie-width sweeps, BM25 hybrid, MMR, importance weights, event segmentation +
contiguity, bi-temporal/triple ledgers, LLM-judged ADD/UPDATE/DELETE, draft-audit repair, kNN blending, query-bank
contrast. LongMemEval knowledge-update is not a useful novelty yardstick.

## Sources fetched or searched
arxiv.org/abs/ 2606.22844, 2608.01619, 2609.16053, 2607.24368, 2606.27472, 2608.07622, 2611.20759, 2605.06527;
2501.13956, 2407.09450, 2403.11901, 2501.00663, 2510.09551, 2602.10715, 2606.26511, 2607.21962, 2609.05441,
2609.34438, 2603.19595, 2603.02473, 2602.13530, 2610.21900, 2607.29032, 2607.21503, 2609.38021.
IDs tagged [M] are from memory and unverified. Not searched: query expansion / doc2query / HyDE for zero-overlap cues
(known plumbing [M]), clarification-question work (G4).
