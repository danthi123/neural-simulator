# Prior-art map: a DEPLOYED LM learning from lived conversation (2026-12-23)

Question: what has the industry already shown for continual knowledge acquisition by a deployed model, from conversational
exposure, and where does every method fail? Purpose: steer away from taken ground (owner 12-23: "I don't want to waste time
and compute basically redoing a bunch of experiments that have already been attempted in the industry exhaustively").

VERIFICATION LEVEL. Built from one round of web search (abstract/snippet-level, 2026-12-23) plus background knowledge. Numbers
marked (S) were seen in a search result; unmarked numbers are from memory and must be re-checked in the paper before any
citation in a prereg. Not verified at all: Pan and Sompolinsky bioRxiv 2026 (cited only in `prior_art_hybrid_2026-12-22.md`,
owner-supplied; search did not find it), MELO and RLEdit own numbers, Memorizing Transformers numbers. Vendor agent-memory
scores are self-reported and disputed.

## 1. Per-family map (behaviour shown / scale / evaluation / KNOWN FAILURE)

| Family | Behaviour shown | Scale, eval | Known failure |
|---|---|---|---|
| ROME / MEMIT (Meng 2022/23) | Rank-one / batched MLP edit writes a (subject, relation, object) triple | GPT-J 6B, GPT-NeoX; zsRE and CounterFact; 10,000 batched edits, efficacy 96.7 on zsRE (S) | Needs the subject/relation triple handed in (host parses the told fact). Sequential edits degrade then collapse (Gupta 2024; AlphaEdit and others exist because of it). Ripple, multi-hop and paraphrase generalisation weak (Cohen 2023 RippleEdits (S); MQuAKE). Evals are teacher-forced and artificial ("Mirage of Model Editing", ACL 2025 (S): much worse in the wild) |
| AlphaEdit (ICLR 2025) | Null-space projection of the edit; +36.7% over best baseline when added to MEMIT (S) | LLaMA3-8B, GPT-J, GPT2-XL; thousands of sequential edits | Null space is estimated from a finite key sample, so only approximate; leakage and decay at long horizons (reproduction (S), BetaEdit). Same triple-input and artificial-eval limits |
| GRACE (2023) | Key-value codebook of hidden states, no weight change; high reliability and locality | T5, GPT-J; thousands of sequential edits | Generalises only within the key radius: paraphrases and rewordings miss (limited generalisation (S)); it is retrieval over a store in all but name |
| WISE (NeurIPS 2024) | Side-memory copy of one FFN layer, routed, sharded + merged | LLaMA-2 7B, Mistral, GPT-J; 70%+ success and 100% locality after 1,000 edits (S, slides) | Router and merge cost grow; success falls beyond a few thousand; the "impossible triangle" reliability/generalisation/locality is only partly relieved |
| MELO, SERAC, MEND, T-Patcher, RLEdit | Dynamic LoRA blocks indexed in a vector DB (MELO); external scope classifier + counterfactual model (SERAC); hypernetwork edits (MEND, RLEdit) | T5 / LLaMA, hundreds to thousands of edits | MELO and SERAC are retrieval-gated; MEND and RLEdit degrade over long edit streams; none is conversational |
| Fine-tuning on new facts (Gekhman 2024, EMNLP) (S) | Controlled closed-book QA on PaLM-2-class | Unknown-fact examples are learned much more slowly than known ones, and once fit they RAISE hallucination on prior knowledge (S) | The headline result against "just fine-tune on what you were told": slow, and harmful |
| Fine-tuning vs retrieval (Ovadia 2023, EMNLP 2024) (S) | Unsupervised FT of Mistral/LLaMA2/Orca2 on new facts | RAG beats FT, even for brand-new knowledge; FT needs MANY paraphrases of each fact (S) | One or two exposures do not install a fact |
| Physics of LMs 3.1 (Allen-Zhu 2024, ICML) (S) | Synthetic 100k biographies | Without paraphrase/shuffle augmentation knowledge is memorised but NOT extractable (0% QA) regardless of later instruction tuning (S) | Single-form exposure gives rote memory, not usable knowledge. Many augmented exposures needed |
| Reversal curse (Berglund 2023, ICLR 2024) (S) | Fictitious facts, GPT-3/Llama-1 | A-is-B does not give B-is-A; likelihood of the right name no better than random (S); not fixed by augmentation (S) | Direction-locked storage |
| Acquisition dynamics (Chang 2024, NeurIPS) (S) | Per-fact log-prob across pretraining | Each exposure raises probability by a small step that decays; forgetting is a power law; duplication speeds forgetting; bigger batch resists forgetting (S) | Single exposure leaves almost nothing; the retention curve is the problem, not the write |
| Memory layers / product-key (Lample 2019; Berges 2024, ICML 2025) (S) | Trainable sparse key-value layer, same FLOPs | Up to 1.3B base + 128B memory params, 1T tokens (the 128B figure is third-party (S)); factual QA gains of more than 100% over dense (S) | Pretrained by batch backprop; as a deployed learner it only adds capacity |
| Sparse memory finetuning (Lin 2025, Meta, arXiv 2510.15103) (S) | Update only top-accessed memory slots (TF-IDF-like access vs background) | 1.3B memory-layer model, TriviaQA fact stream; NQ F1 drops 89% full-FT, 71% LoRA, 11% sparse (S) | Closest published "learn a fact stream without forgetting". Needs a memory-layer model pretrained for it; learns less than LoRA in one replication on Qwen 0.5B (S); facts presented many times; no conversation, no correction, no abstention |
| MemoryLLM / M+ (2024/25) (S) | Fixed memory-token pool inside the LLM, self-updating | 7B; recall beyond 20k tokens fails in MemoryLLM, M+ stretches to 160k (S) with a CPU-side long-term store and co-trained retriever | Knowledge washes out with age (random-overwrite), so M+ added a retrieval store; a store again |
| Titans / TTT / ATLAS (Google 2024-25) (S) | Neural memory updated by gradient at test time, surprise-gated | up to ~760M-1.3B; BABILong 10M ctx, ATLAS +80% (S) | Evaluated inside one long context (needle recall), not across sessions, restarts or sleep; no distinction of near-duplicate entities, no correction or abstention tests |
| Larimar (IBM, ICML 2024) (S) | Distributed episodic memory conditioning a decoder; one-shot write, selective forget | GPT-J-scale decoder; single and sequential fact editing, 8-10x faster than baselines (S) | The write is the host passing the fact; memory is an external matrix read by the decoder; sequential editing at hundreds not 10^4; no lived-conversation test |
| kNN-LM / RETRO / Memorizing Transformers (2019-22) (S) | Retrieve neighbours from a datastore | kNN-LM 15.79 ppl on WikiText-103 (S); RETRO ~ GPT-3 with 25x fewer params (S) | RETRIEVAL = RAG, forbidden here as the answer. Also: perplexity gains do not prove reasoning (S) |
| Agent memory (MemGPT/Letta, Mem0, Zep, LangMem) | LLM writes notes/summaries to an external store, retrieved into the prompt | LoCoMo, LongMemEval; Mem0 self-reports 92.5 LoCoMo / 94.4 LongMemEval (S, vendor); a long-context GPT-5-mini beat a Mem0 system in an independent paper (S); a plain file beat MemGPT per Letta (S) | RAG with an LLM as the librarian. Weights never change. Benchmarks under audit. Forbidden here as the answer |
| Continual fine-tune: LoRA, O-LoRA, InfLoRA, replay | Orthogonal low-rank subspaces per task; replay mix | Llama-2/LLaMA-7B, task sequences (SuperNI, TRACE, standard CL benchmark) | Tasks, not facts. O-LoRA >12% forgetting on TRACE (S); InfLoRA drops with many tasks (S); LoRA "learns less and forgets less" (Biderman 2024) (S). Per-task subspace capacity runs out |
| SEAL (MIT 2025, NeurIPS) (S) | Model writes its own self-edit data and trains on it, RL-tuned | Qwen2.5-7B, SQuAD passages; one-passage knowledge incorporation | Sequential self-edits show catastrophic forgetting, retention not optimised (S); 30-45 s per edit (S); knowledge comes from a passage given as text, many synthetic rewrites |
| CLS / sleep-like consolidation in deep nets | Hippocampal-like buffer + slow learner; SRC sleep-like replay; Go-CLS | Vision and small NN mostly; LM-scale rare (Lampinen 2025 argue episodic memory complements parametric) (S) | Replay stored text or generative replay on MNIST-class; at LM scale it is rehearsal; no one reports a dense LM whose slept knowledge survives with the store removed across many cycles |
| Entity binding / tracking (Feng and Steinhardt 2024; Dai 2024; Oh and Demberg 2026) (S) | Binding-ID vectors, order-index subspace, rebind circuit | Llama / Gemma, IN-CONTEXT entities | Mechanistic findings about context; binding is NOT known to persist in weights, and entity tracking in weights is not shown |
| Temporal / outdated facts (TemporalWiki 2022, EvolvingQA 2024, EvoWiki, evolveQA 2025) (S) | Wikipedia-diff and real-source update benchmarks | Continual-pretrained LMs; evolveQA: 53-76% multiple choice but 12-51% open ended (S) | Models fail to forget the old fact and fail to take the new one (small gradients) (S); supersession by a single correction is not solved; RAG also degrades on outdated data (HoH (S)) |
| Abstention (R-Tuning, NAACL 2024) (S) | Refusal-aware instruction tuning: mark unknown from the model's own errors on training set | 7-13B LLaMA, QA | Abstains on what the model got wrong on a held-out proxy; does not know what it was never told. Does not combine with continual learning: facts learned later have no calibrated "known" signal. Fine-tuning on unknowns increases hallucination (Gekhman) |
| Near-duplicate interference | Knowledge capacity and interference studied in synthetic setups (Allen-Zhu 3.3); editing locality benchmarks (CounterFact neighbourhood) | small-vocabulary synthetic; neighbour prompts | Editing bleeds into related entities (locality failures; "superimposed noise accumulation" (S)); no benchmark where two similar entities are TOLD in conversation and probed after consolidation |

## 2. What the map says about our setting

- Every system that shows one-shot write either (a) has the host hand over a structured fact (ROME family, Larimar, GRACE), (b) stores
  and retrieves (kNN, RETRO, agent memory, M+, MELO, SERAC, GRACE), or (c) needs many exposures (fine-tuning: Ovadia, Allen-Zhu, Gekhman).
- Every system that survives many updates restricts WHICH weights move (AlphaEdit null space, sparse memory finetuning, O-LoRA subspaces,
  WISE shards) and is graded on benchmarks of tasks, triples or TriviaQA streams, not on a conversation.
- Nobody grades the full bundle at once. Each paper picks one axis: success after N edits, or locality, or forgetting of a general benchmark.
- Our setting is stricter on three points: told in dialogue (not triples), no store at answer time after consolidation, and the guard
  that fluent unrelated speech is unharmed.

## 3. UNSOLVED BEHAVIOURS (no published system shows these together; any one alone is partly shown)

1. U1 One-or-two-exposure fact acquisition from free conversational text (no triple parser, no paraphrase augmentation), answered later by a
   differently worded question. Closest: Larimar/ROME (host-supplied triple), SEAL (many synthetic rewrites). Gekhman/Ovadia/Allen-Zhu all say slow or fail.
2. U2 Retention of that fact through MANY consolidation (sleep) cycles with NO retrieval store at answer time (store ablated) and with the
   fact still usable after the store is deleted. Closest: sparse memory finetuning (few cycles, many exposures).
3. U3 Entity separation: two entities with near-identical names/attributes told in conversation do not swap after consolidation. (Binding work is in-context only.)
4. U4 Correction by supersession: one correction replaces the old fact, the old one is not blended or restated, and the update survives consolidation. EvolvingQA says the standard methods fail here.
5. U5 Abstention on NEVER-told facts for a model that keeps learning: the "known" signal tracks what was told in life, not what a frozen proxy got wrong. R-Tuning does not do this; Gekhman shows learning unknowns raises hallucination.
6. U6 All of the above while fluent speech and unrelated knowledge are unharmed (LM perplexity and general QA flat), reported as ONE joint profile, not one axis.
7. U7 Direction-free recall of a told fact (reversal) from conversational exposure, without augmentation.
8. U8 Told facts support a two-hop inference or ripple (told "A is B's sister", asked about B's sibling) without being given the hop. RippleEdits/MQuAKE show editors fail.
9. U9 Capacity growth by consolidation: the amount of memory per fact falls as the dense part absorbs it (online, no offline replay of stored text). Only noted as an open gap in `prior_art_hybrid_2026-12-22.md`.
10. U10 Selection by importance: facts used or emotional survive, trivia fades by a measured, graded curve (not uniform decay, not capacity overflow). Titans' surprise gate is the only published cousin.

## 4. TAKEN GROUND (a design that reduces to one of these is not novel)

- Store-and-retrieve of any kind: kNN-LM, RETRO, Memorizing Transformers, MemGPT/Letta/Mem0, GRACE, MELO, SERAC, M+ long-term store.
- Rank-one / batch weight edit with a told triple: ROME, MEMIT, AlphaEdit and variants; hypernetwork editors MEND, RLEdit.
- Side memory with router: WISE, GRACE codebook, Larimar episodic matrix.
- Memory layers / product-key sparse slots, plus top-accessed-slot-only finetuning (Berges 2024, Lin 2025).
- Test-time gradient memory with surprise: Titans, ATLAS, TTT.
- Orthogonal-subspace / low-rank continual finetuning: O-LoRA, InfLoRA, per-task adapters, replay mixes.
- Self-generated finetune data (SEAL), paraphrase augmentation (Allen-Zhu, Ovadia).
- Refusal-aware tuning on a proxy of what the model knows (R-Tuning).
- Teacher-forced "efficacy" metrics on CounterFact/zsRE, MQuAKE and RippleEdits as the score.
- Generic replay / consolidation with stored text or generated samples (see `prior_art_replay_2026-12-23.md`).

## 5. How our brain relates (honest read)

- Our default (episode store + hwq_led choice + sleep into low-rank adapters + gated recall) is, by mechanism class, WISE/Larimar/
  agent-memory-with-adapters: a hippocampal store plus replay into LoRA-type slow weights. Mechanism-wise this is TAKEN GROUND (CLS + LoRA replay).
  Our only claims of novelty are on BEHAVIOUR: LW-R (told-fact answers /13) and LW-E (errors) across a lived multi-day conversation with
  restarts. Within the table, the nearest cousins on behaviour are sparse memory finetuning (stream of facts, forgetting) and Larimar/WISE (edit streams).
- The map says the cheapest honest differentiators are U2 (store-ablated retention across cycles), U3/U4 (entities and corrections in lived
  talk) and U5 (never-told abstention), reported jointly with U6 (fluency unharmed). Our HANDOFF already flags that U4 (corrected facts
  KILL at cap) and U5 (E_never ~3, "does not know" missing) are weak spots, so that is where the unsolved list overlaps our measured failures.
- Fairness note for any claim: baselines must include the published cousins at equal budget (a store-free LoRA-replay arm, an
  AlphaEdit-style null-space arm, a sparse-slot arm) or the behaviour claim is not against the prior art, only against our own OFF arm.
- Cautions: Titans/M+/Larimar evaluate inside long contexts or edit streams of hundreds, so a statement "nobody shows X" is limited to
  what this one search round surfaced. Before landing anything as novel, run a second search focused on U2 and U4 specifically.

## Sources (search results, 2026-12-23)
AlphaEdit https://arxiv.org/html/2410.02355v4 ; WISE https://arxiv.org/abs/2405.14768 ; MEMIT https://arxiv.org/abs/2210.07229 ;
Gekhman https://arxiv.org/abs/2405.05904 ; Memory Layers at Scale https://arxiv.org/abs/2412.09764 ; Titans https://arxiv.org/abs/2501.00663 ;
ATLAS https://arxiv.org/abs/2505.23735 ; M+ https://arxiv.org/abs/2502.00592 ; Larimar https://arxiv.org/abs/2403.11901 ;
Physics of LMs 3.1 https://arxiv.org/abs/2309.14316 ; RippleEdits https://arxiv.org/abs/2307.12976 ; SEAL https://arxiv.org/abs/2506.10943 ;
Sparse memory finetuning https://arxiv.org/abs/2510.15103 ; Ovadia https://arxiv.org/abs/2312.05934 ; O-LoRA https://arxiv.org/abs/2310.14152 ;
InfLoRA https://arxiv.org/abs/2404.00228 ; Binding https://arxiv.org/abs/2310.17191 ; EvolvingQA/TemporalWiki/evolveQA https://arxiv.org/abs/2510.19172 ;
R-Tuning https://arxiv.org/abs/2311.09677 ; Mem0 https://arxiv.org/abs/2504.19413 ; kNN-LM https://arxiv.org/abs/1911.00172 ;
Reversal curse https://arxiv.org/abs/2309.12288 ; Chang 2024 https://arxiv.org/abs/2406.11813 ; Mirage of Model Editing https://arxiv.org/abs/2502.11177 ;
Superimposed noise in sequential editing https://arxiv.org/abs/2505.07899 .
