# Prior-art map: uncued use of known user facts (2026-12-25)

Method: web search + a few page fetches, no downloads. Tags: [F] fetched page read, [S] search snippet only (authors' own claims, unverified numbers). Our anchor: pretrained RWKV-7 cortex, facts told just before the turn, uncued use (UU) 0.057-0.151, bar 0.40 (brain/research/2026-12-25-uncued-use-decomposition.md). Thin coverage: one to three searches per area; check any number before citing.

## 1. LMs using user facts/persona in replies without being asked
| Work | What is shown | Scale / training |
|---|---|---|
| PersonaChat / MSC (older) [S] | Persona given in context each turn; consistency improves; indiscriminate injection gives generic/rigid/awkward replies (Post Persona Alignment 2506.11857); persona fidelity fades over long dialogues (2512.12775). Retrieval-per-turn systems use last utterance as query = narrow, cued recall | small seq2seq to 7B; persona always in prompt, no "told in lived conversation" |
| Eval4Sim (2603.02876) [S] | Measures how implicitly persona shows in utterances (dense retrieval) and penalises BOTH under- and over-use vs human PersonaChat reference | metric only |
| PersonaMem (2504.14225) [S] | Frontier models ~50% on tracking dynamic user profile and answering in a personalised way | eval, no training |
| PersonaMem-v2 (2512.06688) [F] | Implicit personalisation: preferences revealed only indirectly in 32k-128k multi-session history, query must be answered per hidden preference, validated to be unanswerable without history. Frontier 37-55%. Qwen3-4B-Instruct: 300 SFT steps + ~500 GRPO steps on 18k samples (80% MCQ, 20% open) reaches 53.8% MCQ / 56.0% open, above GPT-5-Chat 45.6/46.2. RL > SFT. Mixed MCQ/open training matters (MCQ-only loses 13.1 on open). With a 2k-token agentic memory instead of 32k history: 55.2 / 60.7. No size scaling reported | 4B, trained, but facts are in context or a memory text, retrieval/summary in the loop |
| AlpsBench (2603.26680), EverMemBench [S] | Real-dialogue benchmarks scoring preference following and persona awareness | eval |
| LongMemEval [S] | 500 questions over timestamped histories; explicit QA (extraction, multi-session, temporal, update, abstention). Not an uncued-use test: the question asks | eval |
| LaMP [S] | Personalised generation by retrieving from user history; retrieval is the mechanism. Gain sizes not verified here | retrieval |

Read: the only trained small-model result on UNPROMPTED use is PersonaMem-v2 (4B, GRPO, ~54-56% on a 4-way/judged task). It is in-context, task-labelled, reward-trained, and the gain is measured against a distractor-multiple-choice protocol, not free chat. Nothing found measures uncued use from facts told in lived conversation days earlier.

## 2. Knowledge in weights (continual / per-user LoRA) and uncued shaping
- User as Engram (2606.19172, Bojie Li) [S; PDF unreadable here]: per-user LoRA/parametric edit learns direct recall near perfectly but struggles to reason over the facts (composability); on instruct bases the base's reasoning carries indirect questions and masks the adapter's failure. Cites Su 2025, Tan 2024, Zhuang 2024 as the same finding.
- LoRA as knowledge memory (2603.01097) [S]: can fail catastrophically; complement to RAG/ICL, not standalone. PALoRA (2605.24549) [S]: fact injection costs reasoning; constrain subspace. Self-distillation injection (2412.14964) [S]: deeper assimilation, better closed-book multi-hop than plain FT. LoRA capacity (2502.14502) [S]. Knowledge editing (MEMIT/WISE/ENCORE): triples, queried directly (see prior_art_multinight_2026-12-24.md).
- Cartridges (Hazy, 2506.06266) [S]: a trained KV prefix standing for a corpus, via self-study (synthetic conversations about the corpus, context distillation); matches ICL on QA with 38.6x less memory; composition claim contested (2606.04557: naive mixing collapses). Trained for QA over the corpus, not uncued use.
- Our own closed lines: co-training at 33M (born-with-hippocampus), nightly adapters drifting into user voice (multinight-collapse).
Read: weights/prefix storage of facts is shown for ASKED recall. Whether stored facts then shape UNASKED, topically-adjacent replies is, per the literature's own caveat, the weak spot (flat trigger-answer mappings). No paper measures it as an outcome.

## 3. RWKV / SSM with persistent or tuned state
- State tuning RWKV-7 (2504.05097) [F]: optimises initial state S0 (zeros init, Adam lr 1e-3, 5 epochs, 7B); reported lifts MMLU 69.1->76.0, GSM8K 78.0->85.8 etc.; training data unspecified, footnote says benchmarks "ongoing", only baselines valid; no persona/user data. Treat as unreliable.
- RWKV-PEFT state tuning wiki [S]: "roughly thorough prompt tuning"; state file merges into base; used for style/role adaptation. MIDI-RWKV (2506.13001) [S]: per-layer initial states from few samples beat LoRA in low-sample style adaptation (music, personalisable). So: a learned initial state carrying a SMALL style/domain target is shown.
- DREAMSTATE (2601.19221) [S]: RWKV state as editable knowledge representation, states of facts/diffusion; EmbeddingRWKV (2601.07861) [S] reusable states for retrieval. Hierarchical Memory Mamba [S]: fixed state + separate non-parametric store (RAG-like). Privacy leakage from persisted per-user recurrent state (2611.16048) [S]: persisted state carries earlier profile into later calls (evidence the state does shape later replies, as a risk).
- MemoryLLM / M+ (2502.00592) [S]: latent memory tokens per layer, injection overwrites, recall weakens past ~20k tokens; M+ adds CPU LTM + co-trained retriever to 160k (retrieval again).
- Search found NO work storing a learned persistent per-user state in RWKV/Mamba for personalisation, and none that trains such a state from lived conversation night by night.

## 4. TAKEN vs UNSHOWN
TAKEN (do not redo as the claim): persona in prompt improves consistency; implicit-preference benchmarks exist and frontier models score ~40-55%; a 4B can be RL-trained to ~54% on them with history in context; per-user LoRA/KV-prefix/knowledge editing recall facts when asked; initial-state tuning for a style/task target on RWKV; fixed-size memory tokens/state plus retrieval store.
UNSHOWN:
 U1 Uncued use measured as a behaviour (facts shape a reply that never asks for them; irrelevant context ~0) as a function of how the facts entered (told in chat vs trained into weights/state). No found paper reports a UU-like number for 1-7B pretrained recurrent models.
 U2 Learned initial state (or state delta) as the always-present user model, written by the system's own nightly consolidation of conversation, no retrieval gate, evaluated with the store ablated.
 U3 Training signal for UNCUED use that is not a labelled multiple-choice task: closest is PersonaMem-v2 GRPO; a conversational, judge-scored, contrast-based reward (relevant vs irrelevant facts) is unshown.
 U4 Persistence across 30+ nights of such state/adapters with voice kept (see multinight map U1-U4).
 U5 Per-user parametric storage that is applied (composable), not just recalled: the literature names the gap, no fix shown.

## 5. Implications (not verdicts)
- Cortex-side training is needed (our scale curve agrees): the known trained result is RL/SFT on implicit-use tasks, 4B, ~18k samples. Data source candidates (public, no paid generation): PersonaMem-v2 train split if public, MSC/Conversation Chronicles valid split (owned), LongMemEval oracle (owned, instrument-like only), Chronicles personas. Possible downloads for owner approval (not downloaded): PersonaMem-v2 dataset (size unchecked; HF), MSC (ParlAI, ~tens of MB), PersonaChat/ConvAI2 (~tens of MB). Sizes unverified.
- Candidate design aimed at the unshown: learned initial state (per-layer S0, RWKV-PEFT style) as a per-user slot, trained from the day's conversation by consolidation, trained on a contrast objective (reply with user facts in state vs neutral state; reward only when the on-topic reply uses them and the off-topic reply does not). Known technique = plumbing; the behaviour (lived facts -> state -> uncued use across nights, no gate) is the claim. Feasibility smoke (<=10 min, 3090): can a 1.5B g1n state fit one told fact set and flip UU on dev-life probes? Risks: fixed-size state capacity, state tuning evidence is shaky (2504.05097), nightly drift into user voice.
- Do not retest: plain per-user LoRA recall, prompt-in-context persona, retrieval+persona, "sleep" framing.

## Sources
2512.06688 PersonaMem-v2; 2504.14225 PersonaMem; 2603.26680 AlpsBench; 2603.02876 Eval4Sim; 2506.11857 PPA; 2512.12775 persistent personas; 2606.19172 User as Engram; 2603.01097 LoRA memory; 2605.24549 PALoRA; 2412.14964 self-distillation injection; 2502.14502 LoRA capacity; 2506.06266 Cartridges; 2606.04557 cartridge composition; 2504.05097 State Tuning RWKV-7; 2506.13001 MIDI-RWKV; wiki.rwkv.com RWKV-Fine-Tuning/State-Tuning; 2601.19221 DREAMSTATE; 2601.07861 EmbeddingRWKV; 2611.16048 state leakage; 2502.00592 M+.
