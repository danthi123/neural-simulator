# Build report: BabyLM, probe adapters, life runner, 9 lives

Branch claude/gain-refit-1113. Everything below was built and smoke-tested. No recall or quality result exists yet.

## 1. BabyLM (ready)
- BabyLM 2024 strict-100M is in the yardstick's `data.npz` format (V=16000). Path: `_scratch_data/babylm/data.npz` (git-ignored; sidecar `data.npz.json` has source hashes).
- Train 97,782,756 tokens (4.06% unk). Held-out 376,708 tokens (4.52% unk), same size as the WikiText held-out.
- Domains, train tokens / held-out tokens:

| Domain | Train | Held-out |
|---|---|---|
| childes | 28.8M | 111k |
| gutenberg | 26.7M | 103k |
| open_subtitles | 19.5M | 75k |
| simple_wiki | 13.6M | 52k |
| bnc_spoken | 7.7M | 30k |
| switchboard | 1.4M | 5k |

- Differences from `prep()`: vocabulary counted over all train tokens; text cut into 4096-token blocks and shuffled, so any prefix mixes all six domains; held-out sampled in proportion to each domain's share; speaker tags and Gutenberg headers kept as text.
- Smoke: `tfm_small`, 100k tokens, seed 42, rc=0. It took 19 s to run but waited about 100 min in the GPU queue. Held-out NLL 7.33 (near ln 16000 = 9.7, so the data loads). This is not a quality check.
- Licence: internal training only, per source.

## 2. Public probe adapters
- Both adapters are written. 11 unit tests pass on CPU. Outputs `lme_probes.json` and `realtalk_heldout.json` are git-ignored.
- **LongMemEval: 166 items**, each an independent mini-life (never merge them; day offsets reach day 257).
  - 72 knowledge-update (46 update, 26 open), 64 single-session-user (56 direct, 8 open), 30 abstention (all `never`).
- **REALTALK: 20 views** (one per speaker, 10 chats), **486 probes**: 222 direct, 264 open (report-only). No update, dup or never types exist in it.
- REALTALK usage terms: the LICENSE is plain Apache-2.0 and the README has no consent clause of its own (it points to the paper, which is not in the download). We use it as a private, local held-out eval only, never trained on or redistributed. Check the paper's consent statement before any public report that quotes the data.
- Caveats: stale keys are a heuristic and can be noisy; shortening can clip sentences; REALTALK list answers are scored any-of (lenient); over half of REALTALK probes are report-only because dates need a calendar the brain lacks.

## 3. Life runner (`brain/eval/life_long.py`)
- Smoke passed: pilot1 days 1-3 at 1.5B, one night per day, then the four arms (intact, hippocampus-off, consolidated-off, both-off). 3 unit tests pass. Runs through the queue as `brain_gpu.sh life_long`. It reuses `life.py` and `life_weekly.py` without changing them.
- The smoke tested the pipeline and timing, not recall (scored counts were about 0 by design).
- GPU time per lived day at 1.5B (measured): night 4.6 min, live talk about 10 s, total about 4.8 min. A four-arm checkpoint probe costs about 2 min.
- **One full life: about 2.2 h of 3090 time** (25 session days x 4.8 min, plus 4 checkpoints). **Six seeds: about 13 h.**
- Local vs AWS: the 3090 is now the verdict device because AWS credit is finite (about $190 total, per HANDOFF). I did not price an AWS run; no dollar figure was measured. Local costs only queue wait (this smoke waited about 3 h). Use AWS only to overlap seeds if the queue is the limit.
- Caveat: only 3 days were measured; nights may lengthen as the episode store grows over 25 days.
- Defect for the validator: many probe questions do not end in "?" or start with a request word, so `Brain._is_telling` treats them as tellings. Frozen-copy checkpoint scores are not affected, but in-life asks would be stored as episodes. The validator should require every probe turn to fail `_is_telling`.

## 4. The lives (11 written: 9 eval + 2 pilots)
Cross-life diversity gate: 0 errors across all 11 lives (was 46). Run: `python3 -I validate_life.py --cross lives/`. Per-life validation also gives 0 errors.

| Life | Days | Sessions | Turns | Facts | Probes | Rubric min | Status |
|---|---|---|---|---|---|---|---|
| L-dev-01 (pilot1) | 35 | 25 | 226 | 101 | 101 | 3.6 | dev only, below the 4.0 bar |
| L-dev-02 (pilot2) | 35 | 25 | 200 | 85 | 82 | 3.6 | smoke/dev only, below the bar |
| L-dev-03 | 30 | 23 | 203 | 66 | 77 | 4.0 | pass |
| L-dev-04 | 40 | 29 | 230 | 66 | 80 | 4.72 | pass |
| L-dev-05 | 28 | 20 | 196 | 71 | 77 | 4.1 | pass |
| L-test-01 | 42 | 32 | 246 | 71 | 83 | 4.0 | pass |
| L-test-02 | 33 | 24 | 196 | 66 | 80 | 4.1 | pass; `saw_dev_lives` still true |
| L-test-03 | 36 | 24 | 203 | 62 | 75 | 4.0 | pass; `saw_dev_lives` still true; not in `registry.json` |
| L-test-04 | 38 | 32 | 248 | 63 | 82 | 4.0 | pass |
| L-test-05 | 29 | 21 | 193 | 69 | 77 | 4.0 | pass |
| L-test-06 | 41 | 32 | 231 | 67 | 83 | 4.0 | pass |

- The "9 lives" are L-dev-03/04/05 and L-test-01 to 06. Pilot ratings are pre-critic-pass and were not re-scored.
- What changed after the diversity gate: 84 probe questions and 22 other turns reworded (text only; facts, keys, days and placements unchanged). Repeated probe frames in 4+ lives went from 14 to 0; shared turn frames, cast-name leaks and never-question cue words all went to 0. 98 warnings remain, listed in `lives/DIVERSITY.md`. Pilot sha256 files were refreshed.
- Open issues:
  - Pilot1 and pilot2 share one calendar skeleton. It cannot be shifted without breaking the spec bounds, so it is recorded as an exemption. **Decision needed:** keep pilot2 as smoke/dev only, or rewrite it. No 9-life claim should rest on pilot2.
  - Six lives sit at exactly 4.0 on diversity.
  - L-test-02 and L-test-03 still have `saw_dev_lives` true (open critic call).
  - Per-life warnings: L-test-04 and L-test-06 no-fact share; pilot1 has four facts told more than 4 times.

## 5. What to run first
1. **New baseline:** the current default brain through one dev life (L-dev-04, the highest rubric) on `life_long`, four arms. About 2.2 h. This checks the full pipeline and nights over 25 days (the one unmeasured risk) before any real spend.
2. If it is clean, run the same default through the other two dev lives (dev-03, dev-05) to get dev variance, still one seed each.
3. Then the lived-learning round's candidates on the dev lives, against that baseline. Test lives are for final verdicts only.
4. Six seeds (42/43/44/100/101/102, about 13 h per config) only for a candidate that shows a clear effect on dev.
5. Before step 1, fix the validator (probe turns must fail `_is_telling`) and resolve the `saw_dev_lives` flags if test lives will be used.
6. Run the LongMemEval and REALTALK probe sets as extra held-out reads on the same baseline.
