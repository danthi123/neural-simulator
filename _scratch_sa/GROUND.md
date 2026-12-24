# A-ground: question vs telling (brain-native read), 12-24

## 1. Defect, as the code stands
- `brain.py` l.303 `_is_telling` = not ending in "?" and not starting with one of 12 request words (l.34).
- Trailing-"?" is also required at: `hippocampus.py` l.227 (HWQ choice), `brain.py` l.1655/1662 (selfmon route, inner recollection `_ir_turn`),
  l.1733/1741 (owner recall, recall), l.1819, 1837, 2039, 2125, 2208, 2386 (other read/capture paths), 3174, `near_miss.py`, `recall_choice.py` l.255.
  `_is_telling` itself gates: store (l.1676), abstain/knows (l.1652), lived-turn buffer (l.1702), inquiry (l.1767).
- Two failure classes without "?": (A) starts with a request word: not stored, but no recall (silent fail); (B) no request word
  ("remind me ...", "which of my sisters ...", "is it going to ..."): stored as an episode AND no recall.
- Request-word list also misfires the other way: "what a week it has been" is read as a question (not stored).

## 2. Record check (what exists)
- NEW core: only the host rule (SCAFFOLDS.md l.6 row; PREREQUISITES l.23 "word list"). Plan l.346 (e) proposes surprise-gated encoding to replace
  `_is_telling` (the store half only; does not address the recall half). Plan addenda 12-23 21:15, 12-24 06:55 log the defect. Routing prereg
  (11-24) and ACS-2 prereg reuse `cue.endswith("?")` / `_is_telling` as declared scaffold. Learned-owner-tag DRAFT (12-08) notes question/statement flips a code, no detector.
- OLD track: 50dcec8fb + 690e87a75 (Oct 13) regex speech-act classifier `is_interrogative_turn` ('?', WH anywhere, leading do/be/modal, tag, "or not"),
  kept a bare question out of the store (SCAFFOLD-LEDGER row; escape BRAIN_ACQUIRE_QUESTIONS=1); ledger's declared replacement = a learned
  comprehension organ reading clause type on the shared substrate. Never built/verified for new core. Residual known there: "can dogs bark" reads declarative.
- Nothing in the record learns or reads the speech act from cortex state. Not taken ground in-repo.

## 3. What the brain already computes per turn that could carry "this turn asks"
- Cortex state after reading `User: <text>` (RWKV matrix memory): `Affect._trace/project` already reads a direction in layers 8-16 grown from contrast
  pairs (innate primaries), centred, tanh-scaled. Direct precedent for an "ask axis" grown from contrast pairs, no word lists in the read.
  Caveat: pair texts are a teacher/scaffold choice; must be declared and capped.
- `novelty.word_surprisal` (per-word surprisal from the live state): carries novelty, not act; weak for ask vs tell on its own.
- `feeling_of_knowing`/`familiarity`/`knows`/bstar: gate on hippocampal match, but are only called after the host decided "question".
- Cortex next-token read after the turn (e.g. mass on a terminal "?" vs "." at turn end, or on answer-start vs acknowledgement after
  `Assistant:`): the pretrained LM's own act expectation; candidate for a zero-parameter read. Untested here.
- source_monitor/source_tag (user vs own voice) and Affect.appraise are not act detectors.

## 4. Prior art (brief; web snippets only, not read in full)
- Dialogue-act classification is a mature task (SwDA 43 classes, MRDA 50); supervised models ~83-91% (SwDA/MRDA); ACL 2025 (Huang et al.) finds zero/few-shot
  LLMs still well below humans; BERT-era work: fine-tuning needed (IWCS 2021). Backchannel/ack acts are the hard ones.
- Probing: dialog-model representations support question classification and intent probes (arXiv 2006.08331; 2010.13912 DA probe); linear probes on
  residual stream are standard and improve with scale and layer ensembling (2604.13386); question intent incl. rhetorical questions probed in LLMs (2604.14128).
- Taken ground: "question vs not is linearly readable in pretrained LM states". NOT shown (our gap): a plastic/growing brain whose
  act read is grown from its own lived turns and gates memory write and recall, with no punctuation/word-list rule, and shown to move recall R.
  Honest status: reading the act from hidden state is industry-known plumbing; the behaviour-level novelty must be the downstream effect (R at no-"?" probes).

## 5. Test material
a) Original no-"?" probe questions (diff of `_scratch_data/lives/_orig_qmark2/` vs fixed; test-01/06 vs `_orig_qmark`):
   life: probes total / no-"?" originally / of those host-read as telling (stored as episode) / in-life turns lacking "?" and host-telling (138 total, `_orig_qmark`)
   L-dev-03 77/54/11/23; L-dev-04 80/59/8/21; L-dev-05 77/56/11/20; L-test-01 83/2/2/2; L-test-02 80/63/16/16; L-test-03 75/57/13/18;
   L-test-04 82/4/0/5; L-test-05 77/2/0/4; L-test-06 83/4/4/4; pilot1 101/85/14/15; pilot2 82/7/0/10.  Sum 393 no-"?" probes (79 host-telling); plan says 452
   (likely counts differently; unresolved, minor). Original checkpoint probes ("as written") are the natural no-"?" test set; ground truth = all are asks.
   Fixed-file artefacts: for 5 multi-sentence probes (L-test-04 x4, L-test-05 x1) the "?" was appended after a trailing statement ("...I'm sure I've said?").
   Still lacking "?" in fixed files: L-dev-05 p_o04 "give me the rundown...", L-test-01 p_u02 "Remind me what address I'm at." (host-telling: stored!), L-test-05 p_o04 (request word).
b) `_scratch_sa/probes_generic.json`: 43 generic turns (28 ask, 15 tell), categories noq, imperative, correction, meta, creative, pushback, tell_looks_q,
   telling; fields label, has_qmark, host_says_telling, host_wrong. Host rule is wrong on 22/43 (ask side 17 missed as asks incl. 7 "remind/list/say"
   imperatives and 3 creative requests; 5 tellings mis-read or "?"-ended). "ask" for creative requests = needs a reply, not recall: score recall only on noq/imperative/meta.
   Generator `_scratch_sa/mk_probes.py`. No owner content.
## 6. Implication for the design step
Bars to commit before any read: (i) ask/tell accuracy on probes_generic, (ii) no-"?" original probes: fraction routed to HWQ recall and stored-as-telling count,
(iii) R on day-40 no-"?" probe vs same with "?" (gap 8 vs 5 in 12-24 probe), (iv) the "?" -> no "?" off-switch byte-identical test.
