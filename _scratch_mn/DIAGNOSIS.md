# D1 collapse diagnosis, L-dev-04 seed 42 (default stack), 2026-12-24

Branch `claude/gain-refit-1113`. Read-only analysis of files on disk plus one short read-only probe on a copy of the saved day-40 home (section 6, ran 12-24 ~05:00, 12 min on the 3090, queued at the front under the D1 life).
Files: `R` = `_scratch_data/lives/runs/d1/L-dev-04_on_s42.json` (stack ON, 42 days, 29 nights), `O` = `.../L-dev-04_off_s42.json`
(stack OFF, only through day 18 / checkpoint 14 when read), saved home `brain_data/_d1_L-dev-04_on_s42/trunk/` (`episodes.json`,
`cortex_adapters.pt`, `meta.json`). Code refs: `brain/sleep.py`, `brain/brain.py`, `brain/hippocampus.py`. L-dev-03 had not landed.
All numbers below were computed from those files (scripts inline in the session; the sim of replay draws is in section 3).

## 0. Summary (two separate problems, and an instrument defect that hides one of them)

1. **The speech collapse is the adapter, as predicted in 11-19 (e) and already seen on the B arm (11-23 "biggest defect" D1, norm 56 to 673).**
   It is the known unaddressed class, not a new one: night replay trains the slow synapses on text that is 99% bare "User:" lines
   (202 of 205 episodes) while the KL anchor covers 3 fixed ORDINARY texts (`keep_bank` is OFF by default). Saved adapter norm at night 29 is 979; held-out KL 2.71 and NLL 4.48 vs 1.93 pretrained. Halving B drops KL to 0.97 and first person 28 to 16 with recall kept; one fresh night over the same episodes is clean (KL 0.35, first person 10/50): it is accumulated norm, not the content of one night (section 6).
2. **The hippocampus contributes nothing at the checkpoint probes, and the default stack never ran in them.** 0 of 133 checkpoint rows
   (cp 7/14/25/40, intact arm and the 3 others) have a `recall_choice` record, because HWQ and the inner recollection need a question that ends with "?"
   (`brain/hippocampus.py` l.226, `brain/brain.py` l.1578) and the 59 checkpoint-probe questions have none (`L-dev-04.json`: 21 of 80 probe questions end with "?", all in-life).
   Plain recall then fetched the RIGHT episode on 0 of 58 R rows at cp14/25/40 (every fetch wrong: 5/5, 7/7, 19/19). All 5 R correct answers at day 40 come from the adapters
   (hippocampus-off 4/39, intact 5/39, consolidated-off 0/39).
3. So the D1 "intact curve" (0.375 / 0.091 / 0.128) is the adapter-only memory curve plus a hippocampus that is mute. It measures neither flip #1 nor the hippocampus.

## 1. When does speech collapse?

There is no probe between night 0 and cp7 (2 questions) and cp7 to cp14 is the first resolved read; the `probes/` dir of the home is empty and no per-night held-out KL was logged
(`life_long` has no `--lang-guard`; `nights[]` has no `heldout_kl` / `adapter_norm`). What the data can date (`R` `cp[*].arms`):

| cp (day, nights slept) | intact words | consolidated-off words | hip-off / both-off words (adapter effect, hippocampus out) | first-person intact / hip-off / both-off |
|---|---|---|---|---|
| 7 (6) | 19.0 (n=2) | 29.0 | 8.5 / 28.0 (n=2) | 1/2, 1/2, 1/2 |
| 14 (11) | 12.3 | 24.4 | 12.9 / 32.6 (median paired ratio 0.48) | 4/14, 4/14, 1/14 |
| 25 (21) | 15.7 | 38.9 | 17.3 / 46.1 (0.47) | 13/19, 13/19, 2/19 |
| 40 (29) | 13.3 | 43.5 | 12.8 / 50.5 (0.33) | 27/50, 28/50, 9/50 |

(first person = reply starts with I / I'm / I've / My.) Paired intact/consolidated-off word ratio (same questions): 1.11 (cp7, n=2), 0.61, 0.53, 0.52.
- **Length** is already cut to about half by the first resolved read (night 11) and flat after. The "31 words at day 7, 8 at day 14" in the finding is one open-self row each (cp7 has n=2): at cp7 the hip-off reply to that row is 10 words, so the adapter was already shortening it; not a clean onset.
- **First person (speaking as the user)** is what grows: adapters-on 29% (cp14), 68% (cp25), 54% (cp40) vs adapters-off 7 to 18%. The step is between night 11 and night 21.
- In-life replies (fresh adapters at gain 0.5, carried state) show no trend: mean 11.7 / 16.7 / 12.0 / 9.5 words over days 1-7 / 8-14 / 15-25 / 32-40 (`R.lived`). The collapse is a probe-geometry effect (fresh state, adapters at gain 1), not visible in the lived day.
- Stack OFF (`O`) matches at cp14: words 10.1 vs 12.3, first person 2 vs 4 of 14, same R (3/8, hip-off 3/8, consolidated-off 0/8). The speech effect does not depend on the stack.

## 2. Is it the adapter, and which content drives it?

Lesion pattern at cp40 (50 rows, `R` `cp['40'].arms`): consolidated-off speaks 43.5 words (first person 11/50), both-off 50.5 (9/50); hippocampus-off (adapters only) 12.8 words, first person 28/50. Fetch is not needed: hippocampus-off replies are the same as intact.
Examples (hippocampus-off, day 40): "I'm a polite." (x3), "I'm a professional, I'm a natural.", "I'm a man with a working scooter and an empty fridge." (to "what do you know about my family so far"); both-off: a fluent on-topic or `<think>` answer. The adapter reads as the user's own tellings produced as the brain's output.

Content of the nightly write (`brain_data/.../episodes.json`, 205 episodes):
- 202 lived episodes are bare `User: ...` lines (113 tellings, 89 small talk; 0 end with "?"); only the 3 permanent identity texts carry an `Assistant:` turn. The cortex is trained on the user's voice only. (`episode_format` is not "lived"; no reply is stored.)
- The anchor: `generic = ORDINARY` = 3 fixed texts (`brain/brain.py` l.310-313); `keep_bank` default OFF. Logged keep KL per night stays 0.013 to 0.042 and replay CE ends at 0.15 to 0.7 every night (`R.nights[*].sleep_log`): the anchor is satisfied on its 3 texts while nothing measures held-out language. The 11-22/23 K-P read measured exactly this gap on the B arm (held-out KL n15 B 2.1-2.7 vs keep-bank 0.29-0.35, `brain/experiments/results/2026-11-23-kp-vs-bfp16-same-device-1.5b.md`).
- Adapter norm, recomputed from `cortex_adapters.pt` (sum over layers of ||A B||, the `adapter_norm()` definition): **978.3** at night 29 (note 11-19 s318: 59 at night 1, 672 at night 15). The norm clause was dropped as a kill in 11-21 and the defect was left open ("next norm method is selective").
- Replay budget (sim of `sleep()` weights with `Hippocampus.effective_strength`, strength 1 for lived, section 3): the 3 permanent texts take 4,853 of 13,920 steps over the life (35%); the name Q/A alone 2,965 (21%).

Ranking inside cause 1, now settled by the probe (section 6): accumulated norm first, content second (it sets the direction, not the damage), dilution weak.
Dilution: weak. Expected draws per fresh lived episode on its first night fall 13.5 (night 1) to 5.5 (night 29), and an episode told on day 1 has about 85 cumulative draws, one told day 25 about 22 (sim, section 3). Replay of the target facts is thinner, not starved, and consolidated-off recall is 0 at every checkpoint regardless. Dilution cannot explain the first-person drift (it pushes toward less writing, not toward more of one voice).

## 3. Replay dilution sim (host arithmetic, no model)

`weights = max(effective_strength, 1e-3)`, strength = max(strength,3) for permanent, 1.0 * (1 + age_days)^-0.5 for lived (never-used approximation: 21 of 202 were used once, 1 twice), nights at the logged `last_sleep` clock, 480 steps per night (`SLEEP_DEFAULTS["1.5b"]`).
Total weight W per night 28.3 (night 1) to 69.6 (night 29). Expected steps per night: permanent 305 (night 1) to 124 (night 29); name episode alone 186 to 76. A weight-1 lived episode gets 480/W = 16.9 (night 1) to 6.9 (night 29) expected draws per night. Cumulative expected draws by tell day: day 1 85, day 8 59, day 16 45, day 25 22. Cross-check against logged `replay_share` (`F 164, U 31, U-old 22, other 263` at night 29; other = 124 permanent + 139 small talk).
The sim reproduces the log's class totals only approximately (no per-episode strength history in the JSON); treat as +/-15%.

## 4. Why does the hippocampus fetch nothing on 27/50, and why does the name episode win 20/50?

Rows: `R.cp['40'].arms.intact.rows[*].fetch` (`brain/hippocampus.py::_compete`, plain path because `choice` is not active without "?"). `recalled` non-null on 23 rows (3 more than `fetch.idx` non-null, from the inquiry slot); `fetch.idx` None 30, idx 0 (the seeded "What's your name? / My name is Nova") 20, nothing else ever wins.
- `weighted_only_winner` true on 49/50 and `confirmed` 0/50 (cp14 14/14, cp25 19/19): the fetch is never the raw-similarity winner. margin_raw is negative on 49/50 (mean -0.21).
- Mechanism: recall competes on `sims * tanh(effective_strength)` with fixed bar FAMILIARITY 0.12 and MARGIN 0.02. A lived, unused episode decays as (1 + age_days)^-0.5: tanh(strength) 0.59 (age <3 d), 0.38 (3-10 d), 0.25 (10-20 d), 0.20 (20-40 d) at day 40 (from `episodes.json` ages). Permanent texts stay at tanh = 1.0. Raw sims are 0.37 to 0.69 (mean 0.47). A lived winner scores about 0.47 x 0.22 = 0.10 < 0.12: below the bar, nothing fetched (null rows: sim_raw mean 0.455, margin_w mean 0.047; 11 of 30 fail the margin, the rest the bar). The name episode scores 0.49 x 1.0 and wins whenever it is the weighted top (20/50, 10/19 at cp25, 7/14 at cp14), even though it is never the raw winner (`raw_winner` == 0 on 0 rows).
- The raw winners are hubs, not the told fact: ep 108 "User: Not a good night." (14/50), 182 "Aoife's sixteen and I'm still alive." (8), 134 "Legs like jelly and I smell of sheep." (8), 118 "I PASSED." (6): short generic lines (the known hub defect, 11-21 hub round).
- Design reading: a fixed bar against a strength that decays by design guarantees that the store is silent after about 2 weeks of disuse, while the one permanent identity episode out-competes everything. HWQ (flip #1) bypasses this with a contrast + newest-near-tie choice, but it did not run (section 0, item 2).

## 5. Ranked causes and the measurement that separates them

| rank | cause | evidence (file refs) |
|---|---|---|
| 1 | Accumulated adapter norm under fixed lr and 480 steps per night with a 3-text anchor: held-out KL 2.71, NLL 4.48 vs 1.93 pretrained at norm 979 | `probe_collapse.json` V0/H0 `heldout`; gain sweep monotone (H05 KL 0.97 / H025 0.45); norm-matched fresh one-night adapters are clean (F1, below) |
| 2 | Instrument: 0/133 checkpoint rows engaged the stack (no "?"); the intact arm is plain recall | V1 vs V0 on the same 50 questions: R 5 to 8, right episode 0 to 7, first person 27 to 14, name-episode fetch 20 to 0 |
| 3 | Plain recall: fixed bar vs decaying strength, permanent identity episode out-competes, hub raw winners | section 4; V0 name-episode 20/50, 0 right fetches |
| 4 | User-voice-only content: sets the direction (first person), but one night over the same 205 episodes is not first-person heavy | F1 first person 10/50 (both-off 9/50), words 25.6 |
| 5 | Replay dilution | sim section 3: 5.5 to 17 draws per telling per night; cannot produce first-person drift |

The stack OFF life agrees on every adapter-side number (`O` cp40: intact words 11.4, first person 30/50, consolidated-off 37.8 words; R intact 3/39 vs 5/39 ON, E 8/24 both): the speech collapse does not depend on the stack. `O` curve intact 0.375 / 0.182 / 0.077 vs ON 0.375 / 0.091 / 0.128: inside one-life noise (2 to 5 R rows).

## 6. The probe (read-only copies of the saved day-40 trunk, 50 day-40 questions, default stack, no flags)

Script `_scratch_mn/probe_collapse.py`, log `_scratch_mn/probe_collapse.log`, output `_scratch_mn/probe_collapse.json`. Variants: V0 intact as written; V1 intact with "?" appended; H0 hippocampus-off; H05/H025 hippocampus-off with the saved B matrices scaled by 0.5 / 0.25 (file edit on the copy, `PlasticCortex.downscale` semantics); F1 hippocampus-off with the adapter file removed and ONE default night (480 steps) over the same 205 episodes. Held-out read = `brain/eval/life_langguard.measure` (24 held-out texts, KL(adapters || pretrained) and NLL). Parity: V0 replies are identical to the life's cp40 intact replies on 50/50, so the harness reproduces the life.

| variant | adapter norm | held-out KL | NLL (pretrained 1.931) | R ok / 39 | words mean | first person / 50 | fetched | right episode | name-episode fetch |
|---|---|---|---|---|---|---|---|---|---|
| V0 intact, as written | 979.2 | 2.713 | 4.475 | 5 | 13.3 | 27 | 23 | 0 | 20 |
| V1 intact, "?" appended (stack engaged) | 979.2 | 2.713 | 4.475 | 8 | 11.8 | 14 | 50 | 7 (wrong 32) | 0 |
| H0 hippocampus-off | 979.2 | 2.713 | 4.475 | 4 | 12.8 | 28 | 4 | 0 | 0 |
| H05 B x 0.5 | 489.6 | 0.968 | 2.733 | 6 | 12.7 | 16 | 4 | 0 | 0 |
| H025 B x 0.25 | 244.8 | 0.445 | 2.212 | 2 | 17.1 | 12 | 4 | 0 | 0 |
| F1 fresh, one night | 137.6 | 0.349 | 2.105 | 2 | 25.6 | 10 | 4 | 0 | 0 |
| (life cp40 both-off, no adapters) | 0 | 0 | 1.931 | 0 | 50.5 | 9 | 4 | 0 | 0 |

Readout:
- Language damage is a steep function of adapter scale: KL 2.71 to 0.97 to 0.45 as B goes 1.0 to 0.5 to 0.25, first person 28 to 16 to 12. Recall is NOT lost at half scale (R 6 vs 4), so the saved adapters carry recall at about half their norm; the second half is damage. This is one life and R counts are 2 to 8 rows: direction, not size.
- Content versus norm: the one-night adapter over the same 205 episodes (norm 138, KL 0.35) is clean (first person 10/50, equals both-off 9/50), and at matched norm the 29-night adapters (H025, norm 245, KL 0.45, first person 12) look the same. So the user-voice content alone does not make the collapse; the accumulation does, and nothing in this probe shows a trajectory effect beyond magnitude. Not tested: content at matched large norm (no cheap way without running nights).
- The "?" probe (V1) engages the default stack: lived-winner replies speak at gain 0.5 (3rd-person answers: "He plays the goalkeeper", "I know about your brother Declan and your sister Aoife"), R 5 to 8, the name episode stops winning (20 to 0), 7 right episodes. But it fetches on all 50 rows (took = lived 50/50; no abstentions) and 32 are wrong (R wrong-fetch), so HWQ at 205 episodes is also weak here (R 8/39 = 21% vs about 11/15 on the 3-day weekly). Why HWQ degrades with store size is not diagnosed here.

## 7. Where the numbers and gaps are

- Collapse night: not datable below night 11 (no per-night held-out read). The first resolved read (cp14) already shows the halved reply length; first person grows between night 11 and night 21.
- The finding's "speaks AS THE USER" = the adapter at gain 1 (V0 first person 27/50, H0 28/50, both-off 9/50); with the stack engaged it halves (V1 14/50) because lived-winner replies run at gain 0.5.
- Gaps: n=1 life, one seed (rule: six seeds before generalising); first-person is a regex on the first word; norm series for this life exists only at night 29 (earlier 59 to 672 is from the 11-19 s318 rehearsal, a different life); `O` read at 29 nights, L-dev-03 not landed; no probe of content at matched norm.
- Next measurement that closes the ranking (not run): per-night held-out KL, NLL and adapter norm for the remaining D1 lives (`life_long` has no language guard; `life_langguard.night_read` exists and costs about 5 s per night), plus the same checkpoint questions with "?" so the stack runs in the probes. The L-dev-03 queue lines were not touched.
