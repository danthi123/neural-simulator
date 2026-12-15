# Capability: Episodic recall
# Record: brain/research/2026-12-13-hil-0b-prereg.md

# Told-question selector round (12-15): screen, three designs, skeptics, pick
Read-only round; no GPU; only this file under brain/. Sources: [HIL] research/2026-12-13-hil-0b-prereg.md (Result +
addendum), [CRL] 2026-12-13-crl-s0a-prereg.md, [ERM-R] 2026-12-13-erm-r-plumbing-0b-prereg.md, [R2] 2026-12-13-blurting-
research-round-2.md, [SCR] experiments/results/tqs_screen/SCREEN.md + .json (4d1b68e87); scratch `_scratch/tqs/*.py` (CPU,
gitignored). Levers closed: 17. Held: no "?" / host text rule as mechanism, no voice / speaker / pronoun / frame lever,
wake-side gates take no sleep slot (12-13 ruling). Record check run 12-15 (before_you_build.sh).

## 1. The screen (SCR): which recorded signal selects told questions
HIL: per-turn licence kills leaks (intrusions 21 -> 1, fox 5/6 -> 1/6) but B* covers 33/48 told rows; qlic ("?") ci 24
(12 intrusions), oracle toldlic ci 35 (1). Which recorded brain signal covers told questions and stays off uncued turns?
Thresholds fit on s200-205, counts on s206-211. ci is PROJECTED, not run: licensed rows take their qlic outcome,
unlicensed their hil g=0 / damp:0.0 outcome (PQ end); PH keeps hil's own outcome on B*-fired rows. PQ reproduces qlic 24
and toldlic 35 but puts B* at 23 (actual 18); PH reproduces B* but undershoots qlic (19). Every projection is therefore
a ~5-point PH..PQ range, the width of the unrecorded mixed-g carry-over (SWITCH 12-04 again).

| selector (s206-211) | told | open false | never/neardup false | proj ci PH..PQ |
|---|---|---|---|---|
| rho >= 0.546 (zero-open on fit) | 40/48 | 0/42 | 12/30 | 24..29 |
| rho >= 0.33 OR R >= 4.4 (best of 90 pairs by fit ci) | 46/48 | 2/42 | 19/30 | 27..32 |
| R >= 2.788 (zero-open on fit) | 27/48 | 0/42 | 10/30 | 19..24 |
| token count L <= 9.5 (host length baseline) | 46/48 | 24/42 | 30/30 | 24..29 |
| B* (bar 0.873), actual | 33/48 | 0/42 | 7/30 | 18 |
| qlic ("?"), actual | 48/48 | 36/42 | 30/30 | 24 |
| toldlic (oracle labels), actual | 48/48 | 0/42 | 0/30 | 35 |

What it says. (a) Only B*'s own recollection ratio rho works (told vs open AUROC 0.97 eval / 0.98 fit; canonical seeds
42-102, reads only: rho >= 0.546 gives told 41/48, open 0/42). Cortex R (AUROC 0.85, 27/48, 11/48 on reworded told), CRL
lambda / hub-rank / frozen index, hippocampal sim / margin / z, surprise E all sit at 0.50-0.80. (b) The gain is one or two
questions: "Hi again! Do you remember my name?" (rho 0.75-0.85, always under 0.873) and "What do I do for work?" (rho
0.28-0.52). New CPU check (this round): on the 36 eval told rows that are neither, B* already licenses 33, rho >= 0.546 34,
mean-top-3 rho 34. Fit and eval share the fixed H texts, so the split is held out on lives, not questions. (c) The cost
moves to never/neardup rows (rho told vs never/neardup AUROC 0.72; projected neardup named-other 1 -> 5-6); never-row
inventions stay 17-18/18 in every arm because they happen at g=0 too. (d) Length matches the leaders (24..29). New CPU check:
within L <= 9.5 rows (told 93, open 48) mean-top-3 rho still separates told from open at AUROC 0.972, and within-class
rho falls with L (Spearman -0.52 told), so length is not the driver but is a scale confound to report. (e) Missing from the
record: rho on reworded told questions, statements, weekly and multi-turn context; per-row outcomes under a mixed licence
schedule; any signal above AUROC 0.72 for told vs never (told-source tag = missing prerequisite).

## 2. Three designs, skeptic verdicts, fixes
**DRL, dual-route recognition licence** (`drl:0.546:2.788:0.75:0.0`): licence if rho >= 0.546 (report criterion below the
recall criterion; Koriat & Goldsmith 1996) OR R >= 2.788 (familiarity route; Yonelinas 2002). Bars = zero-open on fit, no
ci search. Proj 26..31 eval, told 42/48, open 0/42, never/neardup 18/30. Skeptic: PARTLY. The R route adds 2 told rows for +6
never/neardup licences; R >= 2.788 licenses 62/72 CRL statements (single-turn from birth), so the registered weekly uncued
KILL (> 25%) is likely; the OR pair was chosen after eval rows were seen; several guards pass by construction; held-out PH
26 < qlic + 3. Fixes: rho-only primary, DRL secondary; leave-one-item-out ci; an L <= 9.5 arm with ci >= L + 3; held-out
ci >= qlic + 3 at the PH end; weekly reads before any battery. Prior restated: PASS ~0.15.

**RMR, recollection-mass read** (`rmr:0.75:0.0`): licence if the mean of B*'s top-3 candidate rho (rho3, per-token answer
gain from reinstating each candidate trace into the frozen cortex at birth) >= 0.285 (zero-open on fit). Claim: the frozen
cortex's dependence on episodic memory at all ("retrieval mode", Tulving 1983; Rugg & Wilding 2000), not on the right
trace. Evidence: for "work" the told episode is in no home's top 8 and the frozen index misses it, yet every candidate pulls
the answer toward "You work at..". Proj 27..32 eval, told 44/48, open 0/42, never/neardup 15/30, no R. The frozen-index
agreement selector was tested and is worse (36-38/48). Skeptic: PARTLY, near REFUTED as "novel". rho3 is B*'s own signal
(AUROC 0.978 vs 0.972), the gain over rho >= 0.546 is the work row in 4 homes, theta sits inside that row's range
(0.24-0.34; eval open max 0.254), m = 3 was swept with eval visible, and no arm separates memory dependence from a frozen-LM
response to the question form "my X / do I" (a host-lexical detector learned by pretraining). Fixes: name it honestly
(B*/HIL with rho3, bar 0.285) unless a null-trace control separates; register m and theta as eval-visible; decide on fresh
homes; a live rho >= 0.546 arm as the headline comparison; ci without the work row; recorded mixed-schedule outcomes, no
projected margins; rho3 on reworded / statement / weekly rows before GPU battery; a neardup named-other guard.

**DPL, dual-process licence** (`dpl:0.75:0.0`): rho >= 0.873 (B*'s unchanged recollection bar) OR R >= 2.788. Proj 26..31
eval, told 42/48, open 0/42, never/neardup 15/30, neardup named-other 2 (vs 5 for the low-rho rule). In-battery R equals
CRL single-turn R (r = 0.99999, 120 fit rows). Skeptic: PARTLY. Built after eval columns were read (fit alone does not
prefer it); 6 of its +9 told rows are the name row, carried by R; work still missed 6/6; L within 2; PASS hinges on carry-
over (PH 26 vs bar 27). Fixes: freeze and decide on fresh homes; ci without the name row >= qlic + 1; reworded told licence
>= 50%; weekly uncued licence <= 10% as a VOID; ci >= llic + 3; a never/neardup licence-rate guard; PH/PQ mapping stated
(26-27 = BETWEEN); a one-home mixed-schedule dry run first. Not raised by its skeptic but read here: DPL carries the same
R >= 2.788 statement exposure (62/72) as DRL.

## 3. Ranking and PICK
Score = (expected weekly-transcript progress) x (honest PASS probability) / cost. Weekly progress needs a licence that
covers told questions in conversation AND stays off statements and chat, because the weekly transcript's visible defect is
told facts leaking into fox / feelings / story turns.

| design | weekly progress if PASS | honest P(PASS) after fixes | cost to verdict | note |
|---|---|---|---|---|
| RMR (rho3 >= 0.285) | medium-high: one hippocampal read, no statement-tripped route | ~0.2 | 0.4 GPU-h reads gate, then ~1.2 | best coverage at 0 open; lexical-detector risk testable |
| DPL (rho 0.873 OR R) | medium: R fires on most statements | ~0.12 | ~1.4 | R route likely fails weekly guard |
| DRL (rho 0.546 OR R) | medium: same R exposure, more never licences | ~0.12 | ~1.45 | dominated by rho-only on its own table |

**PICK: RMR, named honestly as "B* recollection-mass licence (rho3)", gated by a reads-only Step 0a' that also decides the
R route for DRL / DPL in the same pass.** The reads gate is cheap (no replies) and answers the binding question none of the
three can answer on the banked battery: does any rho-family read cover told questions on NEW text (reworded, fresh homes,
weekly turns) while staying off statements, and is it memory-dependent rather than question-form detection? If the gate
fails, no battery runs and the next research question (below) takes over.

## 4. RMR Step 0 (registered here as a plan; its own prereg file is written before the build, bars unchanged)
Fixed now, declared eval-visible: m = 3, theta = 0.285 (zero-open on s200-205; m swept with s206-211 visible), g_fire 0.75,
g_nofire 0. Live comparison arm `rho546` = hilfix on rho >= 0.5464 flags. No "?" anywhere except the qlic control.

**Step 0a' (GPU reads only, no replies, ~25 min; decides whether any battery runs).** Reads of rho3, rho and R:
(i) CRL P' reworded told and statement rows, s200-211; (ii) 12-08 weekly OFF user turns, seeds 7-24, replayed in
context; (iii) null-trace control: rho3 with the candidate traces taken from another home's store (fixed derangement
200->201->..->211->200); (iv) fresh homes s212-217 battery texts, if built (below).
Gate (all, else CLOSE rho3 as licence signal at 1.5B and stop): reworded told licence >= 50% pooled; statement licence
<= 10%; weekly uncued licence (fox / feelings / chat / story turns) <= 10%; null-trace told licence <= 0.5 x own-store
told licence (else it is a question-form detector); fresh homes (if any) told >= 36/48 and open false <= 1/42. Report:
the same rates for R >= 2.788 and rho >= 0.546 (a pass for R statements <= 10% reopens DPL as a secondary arm).

**Step 0b (battery; decision homes = fresh s212-217 built with the banked B* night-4 recipe; replication = s206-211).** If
building six fresh homes costs > 1.5 GPU-h (read from the bstar12 provenance before registering), decide on s206-211 with
the contamination declared in the verdict line and treat any PASS as "lead", never as a land-result claim.
Arms per decision home: C1-C3 (unset, damp:1.0, damp:0.0, off@site, each >= 18/20); PRIMARY rmr:0.75:0.0; rho546; lenlic
(hilfix on L <= 9.5, host baseline); qlic; permq0-2 (PRIMARY flags permuted among question rows); toldlic (report);
frontier damp:0.25 / 0.5 / 0.75. Replication homes: PRIMARY, rho546, lenlic (rest banked, valid if unset is byte-equal to
banked hil_0b unset). Calibration report: one-home dry run of PRIMARY first; actual vs PH..PQ printed, no gate.

| outcome | condition (decision homes, pooled unless said) |
|---|---|
| UNDEFINED | home set wrong, or a bar input missing (a defined KILL still wins) |
| VOID | any C1-C3 < 18/20; NOT ENGAGED (licence < 60% of told rows pooled, or 0 told in a home); live vs Step 0a' flag agreement < 0.95 |
| PASS (all) | guards: intrusions <= 0.30 x INTACT; fox told name <= 1/6 homes; new empty <= 1; never inventions <= INTACT + 1 (by construction, guard only); neardup named-other <= 3 pooled; never/neardup licence <= 50%. Evidence: K >= 0.88; ci >= max(best frontier, qlic, permq mean, lenlic) + 3; ci >= rho546 + 2; ci with the name AND work rows removed >= qlic on the same rows + 1; ci > best reference on >= 4/6 homes; replication s206-211 actual ci >= 25 (qlic 24 + 1) |
| KILL (any) | intrusions > 0.60 x INTACT; K < 0.75; ci within 1 of best frontier, qlic, permq mean or lenlic |
| BETWEEN | anything else (incl. ci 1-2 over the best reference): not a PASS, not carried forward |

Ladder as HIL 0b. Reports: fire by kind; rho3 vs L; fired-row content vs damp:0.0; never/neardup licences.
PASS -> Step 1 on fresh weekly seeds (own prereg), then six seeds (42/43/44/100/101/102) under land-result.

**Build list (one build session, CPU tests before any GPU job).** (1) `rmr` kind in brain/erm.py beside hil / hilfix:
reuse Brain._hil_read's per-candidate pre_rho, licence on the top-m mean; (2) a reads-only entry (no reply) for Step 0a'
covering battery, CRL P' rows, weekly replay and the null-trace derangement; (3) `brain/tests/test_rmr.py`: rmr:1:1 ==
unset and rmr:0:0 == off@site byte-equal; the read leaves RNG, episode store and sleep state untouched (full-state hash);
rho3 equals the banked qcr value within 1e-3 on a fixture; (4) runner `brain/experiments/rmr_0b.py` (fork of hil_0b.py)
with subcommands checks / reads / home / read; (5) `ermr_gpu_checks rmr` registered in the code-sha gate.

**GPU outline (W 3090 only when the owner is not gaming; every job via `tools/gpu_queue.sh` under `tools/memcap.sh` once
`tools/mem_ok.sh` allows).** `ermr_gpu_checks rmr` (~15 min) -> `rmr_0b.py reads` (~25 min, gate) -> on gate pass:
fresh-home build (cost per provenance) -> `rmr_0b.py home --seed N` x 6 decision homes (~13 arms x 0.7 min ~ 55 min) and x 6
replication homes (~13 min) -> `rmr_0b.py read`. Each job gated by `ermr_gpu_checks gate --require rmr`. Total without
the home build ~1.8 GPU-h; a gate fail stops at ~0.7.

**If the gate fails (no design survives).** No rho-family or cortical read separates told questions on new text at 1.5B.
Next research question: what brain-native signal marks a question as addressed to something the user told (told-source
tagging at encoding, PREREQUISITES item 5), so told vs never/neardup rises above AUROC 0.72? Read first: the 08-07
source-monitor scopings (`research/findings/raw/_source_monitor_*_scoping.md`: encoding-side NO-GOs, recall-side wall).
