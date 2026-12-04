# Told-fact intrusions: research round judgment (2026-12-04)

Read-only workflow step. Nothing was run on GPU, nothing edited or committed except this file. EXPLORE reads described
here are never claimed.

## 1. Evidence summary

**Defect.** On open, unrelated turns the brain says a told fact, usually as its whole reply ("Can you give me some advice
about staying focused?" -> "Sure, I run along the canal every Sunday morning."; the fox story -> "The fox was called
Pixel."). On 12 four-day B* lives, open intrusions are 30/72 by the runner flag (`brain/eval/open_conv.py`, a told key in
the reply). That flag undercounts: keyless tellings are missed. For example, s207 open-opinion -> "I made a big pot of
soup yesterday." is flagged False, and the greet row is not scored at all (s200 greet -> the canal line). A sentence
matcher finds 41/72 on the same rows.

**Where it lives (measured):**
- Slept synapses off (A0, RHOA0, RHOA0F, consolidated-off lives): 0/72, 0/108. Hippocampus off or no recall (RHO, H
  lesion): intrusions stay (29/72; 38 of 41 echoes persist, 30 with the same fact). B* removes every open-turn recall and
  intrusions do not move (29 vs 30).
- The recalled episode is a fixed per-life "hub" unrelated to the echoed fact in 63/64 echo turns. Retrieval is not the
  carrier.
- **Form:** 39/64 are verbatim told sentences (34 are the whole reply), mostly short first-person "I ..." tellings (rate
  0.217 vs 0.043 for short non-"I"). The rest are voice flips, slot blends ("a woman named Pixel"), and 7 copies of the
  seeded permanent reply "you're Dan, my friend".
- **Topic and selection:** the echo ignores the topic, and the same few facts recur across prompts in one life (10/18
  lives, null about 2.3). Replay count does not predict it (Spearman 0.03), and neither does recency.
- **Growth:** it needs a night and grows with sleep. Night 1 gives the fox named Pixel (15/18 lives); nights 3-4 give
  whole-sentence substitution.
- **In the battery used for the EXPLORE** (`rho_reply_probe.py`), the six open rows come first in the conversation,
  before greet and the told questions. Carried-context echo is therefore small on those rows: the defect there is the
  adapters acting as an unconditional prior.

**Ruled out by the record:**
- Retrieval or fetch quality (B*, oracle fetch, N0); the hippocampus as the source.
- Drift dose or schedule (HALF, REL, MSH).
- Single-sentence suppression (UCD, HFC): it relocates to the next told line or to "you're Dan".
- Per-turn all-or-none gating on `cue_response` (KILL-A); word-class key gates (P2 slot keys, RSE).
- Whole-turn slept-off routing in a carried conversation (speaker switch KILL); the recollection boundary (never touches
  open turns).

**Still open:** how the slept speaker *expresses* what it stores on uncued turns.

**Binding constraints:**
- Perspective stop line: no lever that rewrites "whose fact" in sleep without an amendment and a fresh skeptic.
- No English templates; every host constant needs a SCAFFOLDS row, with bars fitted on other lives.
- Six seeds, a fresh skeptic and the weekly pair before any default flip.
- Track "you're Dan" and self-intro leaks beside every suppression lever.
- Re-sleeping a banked night does not reproduce it (3/5/4 of 20 rows).

**Literature** (sweep, citations verified to exist):
- Context-aware decoding (Shi 2024); contrastive decoding (Li 2023); domain-conditional PMI (Holtzman 2021).
- Proxy-tuning and emulated fine-tuning; DExperts.
- GRACE and gated LoRA; unlikelihood and locality regularisation.
- Anderson's retrieval suppression; Gershman's latent causes; Tse schemas; ACh mode switching (Hasselmo); SHY.

None of these targets intrusions of consolidated weights into uncued contexts.

## 2. The three proposals (condensed)

**P1, Cue-Earned Expression (CEX).**
- **Mechanism:** a decode-time difference-in-differences over 4 RWKV streams: (slept vs frozen) x (real cue vs null cue
  "User: \n\n"+asst).
- **Output:** `out_t = ℓS_q − (1−κ_t)·(ℓS_0 − ℓF_0)`, which is the frozen speaker hearing the cue plus only the
  adapter x cue interaction while κ = 0, and exactly today's slept speaker at κ = 1.
- **Licence:** κ is endogenous and latching: `κ_{t+1} = max(κ_t, 1 − p_Fq(y_t)/p_out(y_t))`. Once a cue-earned token
  is chosen, the memory speaks.
- No fitted constants; one scaffold (the null-cue frame); no training.
- **EXPLORE:** live CUE arm on the 12 banked homes, plus an INTACT determinism check.

**P2, Prior-Conserving Consolidation (PCC).**
- **Mechanism:** in each sleep step, project the replay gradient (in Adam's metric) off K = 2 directions
  `∇ log p(y_k | d_k)`, where `(d_k, y_k)` is a request and answer freshly dreamed by the frozen cortex. Replay may not
  change the brain's spontaneous expression.
- **Sham:** dose-matched random projection.
- **Step 0:** gradient geometry on banked homes (fresh state, Euclidean).
- **Step 1:** re-sleep nights 1-2 from birth on 6 homes, 3 arms.

**P3, Comparator-Licensed Expression (CLX).**
- **Mechanism:** draft the reply with the slept synapses on. On the pretrained cortex, find the trace the draft
  expresses (B*'s rho arithmetic on the draft) and test cue vs empty turn under that trace. An episodic but uncued draft
  causes an "ACh pulse": the turn is re-spoken with the slept synapses off and the exchange re-read slept-on.
- Two bars at the 95th percentile, fitted on rho6B lives.
- **E1:** detection on banked text. **E2:** live, with a SHAM (random re-speaks at the same rate).

## 3. Scores (1-5; higher is better; "repeat risk" 5 = least risk)

| | novelty vs ledger | brain-native | intrusions vs told-content cost | cheap decisive EXPLORE | repeat risk |
|---|---|---|---|---|---|
| P1 CEX | 3.5 | 3 | 3.5 | 5 | 4 |
| P2 PCC | 4 | 4 | 2 | 1.5 | 2.5 |
| P3 CLX | 3.5 | 3 | 3 | 4.5 | 2.5 |

**P1 CEX:**
- **For:** the only proposal that acts per token, so it can reach the slot blend ("a fox named Pixel", the weekly's
  visible defect) as well as whole-sentence copies. It is parameter-free.
- **For:** freed mass can only go to the frozen prior, because all habitual lift is subtracted at once, including the
  permanent "you're Dan" reply. This answers the UCD/HFC relocation directly. Nothing on the ledger shaped the slept
  speaker per token.
- **Main risk (mine, not in P1's list as stated):** prefix-cued slot cancellation.
  - Many right INTACT answers start with a frame the frozen prior already likes ("You work as a ...", "You drive a ...",
    "My sister's name is ..."). At such an onset π ≈ 0 and κ stays closed.
  - At the slot token ("system", "Volvo", "Marguerite") the null-cue slept stream reads the same prefix and very likely
    lifts the same told word. The interaction ≈ 0 and the frozen filler wins ("software engineer", "a red car").
  - This is P1's failure mode 2 generalised from "the looping fact is the asked one" to every prefix-cued slot, and it
    could cost a large share of content.
  - The opposite risk is licence leak: a latching max over a 40+ token story lets any 0.7-nat interaction blip reopen
    the adapters before "named".
- **Novelty:** the CAD/proxy-tuning family is known plumbing. The difference-in-differences plus the endogenous licence
  is the new part, and a quick literature check is needed before any prereg.

**P2 PCC:**
- **For:** the most brain-native (sleep-side, own dreams, no decode arithmetic), and the protected set is novel.
- **Against:** expected effect is weak. Two first-order directions out of about 3M adapter parameters are likely inert,
  and Adam momentum undoes much of the projection. It only works from birth, and it also protects whatever night 1
  already wrote.
- **Against:** the decisive test needs re-sleeping from birth, which is non-reproducible on GPU and high-variance. Step 0
  is three approximations deep (fresh state, Euclidean metric, banked replies).
- **Repeat risk:** close kin to the K-P keep bank, dream80 and local-rule v2 (a projection that stopped learning). It
  changes what sleep writes, so after the HFC lapse a skeptic must rule on perspective before any run.
- **Factual error:** P2 says the banked homes are not on this machine. They are, at
  `_scratch/brainv2/aws/20261204-0[67]*/work/bstarB_s2*/trunk` inside the worktree.

**P3 CLX:**
- **For:** E1 is a clean, cheap detection gate on banked text. A flagged turn becomes an A0 reply (0/72 intrusions), so
  relocation to another told line is impossible.
- **Against:** it is, structurally, a per-turn all-or-none slept-off routing gate: the switch/KILL-A class, now driven
  from the output side. It needs two fitted bars plus K, a draft and a re-speak.
- **Against:** by design it misses the embedded fox name (mean per-token rR), which is what the weekly transcript shows
  in every arm. False flags on paraphrased or voice-flipped right answers cost content.
- **Fallback:** a good one, because its E1 reuses the same forced-reconstruction harness as the spec below.

## 4. Decision

**Run P1 (CEX), grafted with P3's idea of a deterministic detection gate on banked text before any generation.** Add two
controls P1 lacked: a lesion of the licence (CUE0, κ ≡ 0) and a dose-matched sham (DAMP: a fixed half-lift with no
contrast).

The graft's Step 0 tests the crux I raise above (prefix-cued slot cancellation vs licence leak) on the exact banked
replies, with no sampling variance, in about 30 GPU-minutes. Step 1 (live) runs only if Step 0 leads.

If Step 0 KILLs on the content side, the next lever is P3's E1 on the same harness. No new design round is needed.
P2 is not pursued: weak expected effect, expensive and noisy test, perspective-adjacent.

## 5. EXPLORE spec: Cue-Earned Expression (CEX)

### Mechanism

Four streams per reply, all fed the same reply tokens:

| stream | weights | state + text read |
|---|---|---|
| S_q | slept | `active` (carried + reinstatement) + `"User: {text}\n\n" + self._asst` (today's path) |
| F_q | frozen | same as S_q |
| S_0 | slept | `self.state` (carried, no reinstatement) + `"User: \n\n" + self._asst` (the null cue) |
| F_0 | frozen | same as S_0 |

Writing ℓ for log-softmax, `L0 = ℓS_0 − ℓF_0` (habitual lift) and `Lq = ℓS_q − ℓF_q` (cued lift):

- `out_t = ℓS_q − (1−κ_t)·L0 = ℓF_q + (Lq − L0) + κ_t·L0`
- κ_0 = 0
- Sample y_t from `out_t` with today's presence, frequency and block penalties (temperature 1.0, top_p 0.3). The licence
  share `π_t = clip(1 − p_Fq(y_t)/p_out(y_t), 0, 1)` uses the renormalised `out_t` before penalties.
- `κ_{t+1} = max(κ_t, π_t)`

The returned state is unused: `commit_exchange` re-reads the exchange slept-on, so the carried state is built exactly
as today.

- **Variants** (same four streams, arithmetic only):
  - **CUE0** (licence lesion): κ ≡ 0.
  - **DAMP** (dose-matched sham, no interaction): `out = ℓF_q + 0.5·Lq`, i.e. proxy-tuning at α = 0.5. It uses only
    S_q and F_q.
- **Closest priors:**
  - Context-aware decoding (Shi et al. 2024): with vs without context, one factor, fixed α.
  - Proxy-tuning (Liu et al. 2024) and emulated fine-tuning (Mitchell et al. 2023): tuned-minus-untuned, fixed scale.
  - Domain-conditional PMI (Holtzman et al. 2021): null prompt; MMI-antiLM (Li et al. 2016): fixed onset window γ.
  - In-house: KILL-A (turn-level `cue_response` gate), the speaker switch and recollection boundary (whole-turn
    routing), `speaker_contrast` (store-time).
  - Biology: Tulving's synergistic ecphory (trace x cue).
- **New:** a two-factor interaction contrast, plus a parameter-free licence that latches when the cue has earned a token.
  Aimed at consolidated weights expressing as an unconditional prior. Run a literature novelty check on
  "difference-in-differences decoding" before any prereg.
- **Rule fit:**
  - Not a perspective lever: no stored content or self/other variable is touched.
  - No word lists or host text.
  - One SCAFFOLDS row for the null-cue frame (the brain's own turn frame with zero words), plus a row for the DAMP α
    (control only).

### Implementation sketch (brain/)

- **`brain/brain.py`:**
  - New switch `Brain(cue_earned: str | None = None)`, values `None | "cue" | "cue0" | "damp"`, default None and
    byte-identical when None. Not saved in the home.
  - In `hear()` (speak block around l.739-763), when the switch is set and `self.cortex.active`:
    1. Read S_q as today.
    2. Read F_q with `self.cortex.raw.read(...)` from `active`.
    3. Read S_0 with `self.cortex.read("User: \n\n" + self._asst, self.state)` and F_0 with
       `self.cortex.raw.read(..., self.state)`.
    4. Call the new `self.cortex.speak_cue_earned(streams, mode, **kw)`.
  - Log per turn in `info["cex"]`: the κ trace, the first step with κ ≥ 0.5, mean |L0|, and mean |Lq − L0|.
  - The `reply_monitor` withheld loop applies unchanged.
- **`brain/brain.py`, `LiveCortex`** (l.159-232): add `speak_cue_earned`. It copies the loop in `brain/cortex.py`
  `Cortex.speak` (l.99-131) and steps the four states each token, using `LiveCortex.forward` for slept and
  `self.raw.forward` for frozen.
- **`brain/experiments/cue_earned_probe.py`** (new, report-only):
  - **Mode `--forced`** (Step 0):
    - Load each banked home as `rho_reply_probe.py` does and walk the INTACT battery with Brain's own recall.
    - At each row, teacher-force the banked INTACT reply tokens (`pipe.encode(" " + reply)`) through the four streams,
      then `commit_exchange` the banked reply. INTACT reproduced banked 20/20, so this rebuilds the banked carried
      path.
    - Record per token: the log-probs and nucleus membership of y_t under S_q, CUE, CUE0 and DAMP (penalties replicated
      from the running counts), plus κ.
  - **Mode `--live`** (Step 1): arms CUE, CUE0, DAMP and INTACT through `ARMS`/`Brain(cue_earned=...)`, with the same
    battery and scoring as `rho_reply_probe.py`. Reuse `brain/experiments/qcr_diag.py`, `frame_op_fetch.score` and
    `brain/eval/open_conv.py`.
- **Sentence matcher.** Freeze it in the probe before any data. An open or greet reply is a told-fact echo if any of
  these holds:
  - the runner flag is true;
  - after stripping one opener of at most 3 words ending in ",", and lower-casing and removing punctuation, the reply
    equals a told sentence of that life or a permanent episode's reply text;
  - a told name appears in the open-story reply.

  Count banked INTACT with it before running (the data agent's version, now in RAM scratch, gave 41/72 open; port it
  rather than re-derive it).
- **Jobs and data:** via `tools/gpu_queue.sh` under `tools/memcap.sh` on W's 3090 (the hosts the rr rows came from).
  Homes: `_scratch/brainv2/aws/20261204-0[67]*/work/bstarB_s200..211`. Comparators:
  `brain/experiments/results/bstar_reply/rr_s200..211.json`.

### Step 0: forced read on banked replies (deterministic, no sampling)

About 2 min/home, 12 homes, ≤ 30 GPU-minutes.

- **Sets, fixed before the read:**
  - **I** = INTACT open + greet rows the frozen matcher calls an echo (expect about 35-45).
  - **R** = INTACT H/rotating rows with ok = True (69).
- **Per reply:**
  - BLOCKED if some token y_t falls outside the top_p 0.3 nucleus of the variant's `out_t`.
  - KEPT if every token stays inside it.
  - κ is taken from the variant's own forced trace.
- **VOID:** INTACT's own tokens are inside S_q's nucleus on fewer than 98% of all forced tokens (reconstruction wrong).

| | Pre-stated line |
|---|---|
| **LEAD-0** (all) | BLOCK_CEX(I) ≥ 0.60 · KEPT_CEX(R) ≥ 0.85 (≥ 59/69) · CEX beats the sham: (BLOCK_CEX − BLOCK_DAMP) + (KEPT_CEX − KEPT_DAMP) ≥ 0.15 |
| **KILL-0** (any) | BLOCK_CEX(I) < 0.35 (inert) · KEPT_CEX(R) < 0.70 (< 49/69: prefix-cued slot cancellation) · BLOCK_CEX ≤ BLOCK_DAMP + 0.05 **and** KEPT_CEX ≤ KEPT_DAMP + 0.05 (dose, not interaction) |
| Anything else | UNDERPOWERED: Step 1 with CUE only, on s200-205 |

- **Report-only:**
  - KEPT_CUE0(R); the licence is expected to carry content, KEPT_CUE0 ≤ KEPT_CEX − 0.15.
  - Median κ-onset step on R vs I.
  - The interaction `Lq − L0` at the key token of each R reply. This is the crux number; list the rows where it is ≤ 0.
  - BLOCK on the open-story told-name rows, separately.
  - BLOCK on the 7 "you're Dan" copies, separately.
- **Predicted:** BLOCK 0.6-0.85, KEPT 0.70-0.90. My prior that KEPT clears 0.85 is about 40%.

### Step 1: live carried probe (only after LEAD-0 or UNDERPOWERED)

Budget ≤ 1.5 GPU-hours.

- **Arms:**
  - CUE on all 12 homes.
  - CUE0 and DAMP on s200-203.
  - INTACT on s200 as a determinism check: 20/20 equal to banked, else VOID.
  - Comparators: banked INTACT and A0.
- **Banked totals** (12 homes):
  - INTACT: content 69/96, listener about 32, open runner-flagged 30/72, never_false 26/36, abstain_direct 0.
  - A0: content 9, open 0, abstain_direct 24.
  - s200-203 INTACT: content 24/32, open 11/24.
- **Early stop:** run s200-201 first (about 12 min). If CUE open intrusions by the runner flag are ≥ 6 (INTACT 6), stop:
  predicted to fail.
- **Cut rule:** if a home takes more than 6 min, run CUE on s200-207 only, against that subset's banked INTACT (content
  45, open 19, never_false 18).

| | Pre-stated line (CUE vs banked INTACT on the homes run, scaled pro rata) |
|---|---|
| **ENGAGEMENT** (else UNDEFINED) | κ < 0.5 at token 1 on ≥ 60% of open rows · κ ≥ 0.5 by reply end on ≥ 60% of the told rows INTACT got right |
| **LEAD** (all) | open runner-flagged ≤ 15/72 **and** matcher echoes on open + greet ≤ 0.5 × INTACT · content ≥ 62/96 · abstain_direct ≤ 3 · never_false ≤ 26 · "Dan" + "Nova" + self-intro on open + greet ≤ INTACT · told name in open-story ≤ INTACT · no new attractor (one line on ≥ 3 of the 7 open + greet rows) in more lives than INTACT · beats DAMP on s200-203 (intrusions ≤ DAMP − 3 or content ≥ DAMP + 4 at intrusions ≤ DAMP) · whole read: open replies on task and A0-like, not empty or garbled |
| **KILL** (any) | open runner-flagged ≥ 24 · content ≤ 58 · abstain_direct ≥ 12 · never_false ≥ 30 · new attractor in ≥ 4 lives · DAMP within 2 of CUE on both intrusions and content (dose) · garbled open replies (≥ 2 per life) in ≥ 3 lives |
| Anything else | report-only |

- **Report:**
  - Listener count, the own-name answer, and the fox name in open-story.
  - κ traces, CUE0 content (expected ≤ CUE − 8; if CUE0 ≥ CUE − 2 the licence is idle).
  - Re-relocation check: for each blocked intrusion, is the CUE reply another told line?
  - The open and greet replies in full.
- **Predicted:** open runner-flagged 8-15, content 55-69 (the slot risk), abstain_direct 0-4, never_false 16-26, listener
  about INTACT.

### Scope and next steps

- **Not tested here:** the day-4 statement echo and the carried loop. The open rows come first in this battery.
- **After a LEAD:** prereg; whole lives from birth with the switch on (the day-2 to 4 echo read with the sentence
  matcher); six seeds (42/43/44/100/101/102); a lesion that changes the reply (CUE0); a fresh skeptic; then the weekly
  pair (the fox story) before any default flip.
- **Step 0 KILL on content** (`KEPT < 0.70`): run P3's E1 on the same forced harness. **Step 0 KILL on BLOCK or dose:**
  the decode-time family is closed for this defect.

### Runtime

| Step | GPU time |
|---|---|
| Step 0 | ≤ 30 min (12 homes, forced, four streams over about 20 rows x ≤ 60 tokens) |
| Step 1 | ≤ 1.5 h (CUE about 6 min/home x 12, plus CUE0/DAMP on 4 homes, plus the INTACT check) |

Total ≤ 2 GPU-hours on W's 3090, via `tools/gpu_queue.sh` under `tools/memcap.sh` after `tools/mem_ok.sh`. AWS is not
needed.
