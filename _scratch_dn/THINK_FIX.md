# Think rescue (fix #3 of `_scratch_br/RANK.md`): bars written 2026-12-30, BEFORE any GPU data of the switch

EXPLORE, seed 42 homes, one 3090. A mechanism read, not judged, no generalization claim.

## What
`Brain(think_rescue=N)`, default None = byte-identical (declared host-decoding scaffold, `brain/SCAFFOLDS.md`;
`brain/think_rescue.py`). Only when a reply is empty after removing think blocks: decoding goes on with the same state and
sampler, at most N tokens with the block open, then `</think>` is fed; at most N + max_tokens sampled tokens in all. A
non-empty reply is never touched; a silent draft (blend or gain-mode inner recollection) is never rescued.

## Tests
`brain/tests/test_think_rescue.py`: off pinned; non-empty replies untouched; think-only -> visible text (Cortex, blend and
pair loops); cap held; `--brain-kw` reaches `Brain`. Plumbing dry run of the re-ask (fake model, real homes and lives):
`_scratch_dn/smoke/think_reask_dry.py`. A CPU smoke on the 1.5B was too slow, so the queue line runs a one-turn GPU smoke first.

## Read
`_scratch_dn/think_reask.py`: the cp14 probe + UU turns, D and DV homes of L-dev-03/04/05 s42 (probe copies, homes
untouched), arms consolidated-off and both-off, think_rescue off vs 200, same seed and sampler. Output
`_scratch_dn/res/think_reask.json` (per pass: replies; `measures`: empty share, think-only share, words, stock share,
user-voice share).

## Queue line (inserted right after the job running at insert time)
```
cd /home/dant123/Projects/sim/_scratch/wt-mixday && mkdir -p _scratch_dn/res _scratch_dn/smoke && bash tools/mem_ok.sh 16 && bash tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u _scratch_dn/think_reask.py --device cuda --limit 1 --lives 03 --json _scratch_dn/smoke/think_reask_gpu.json > _scratch_dn/smoke/think_reask_gpu.log 2>&1 && bash tools/memcap.sh 16 -- timeout 1500 /home/dant123/Projects/sim/.venv/bin/python -u _scratch_dn/think_reask.py --device cuda --json _scratch_dn/res/think_reask.json > _scratch_dn/res/think_reask.log 2>&1
```

## Bars (per source x arm group, pooled over the three lives and both turn sets)
- R1: on-mode think-only empties <= 0.2 x off-mode think-only empties (a cut of at least 80%). A group with under 5
  off-mode think-only empties is reported, not scored.
- R2: stock share over visible replies, on <= off + 0.02.
- R3: user-voice share (opens I / I'm / I've / My) over visible replies, on <= off + 0.02.
- PASS = R1, R2 and R3 in every scored group. R1 passing with R2 or R3 missing = the rescued text is itself a defect: stays off.
- Reported: words, forced closes, non-empty replies that differ between off and on (expected near 0), off replies equal to the
  original run's.
- A PASS does not flip the default. That needs judged broken replies, the weekly transcript and six seeds.

## Result (2026-12-31 ~02:25, `res/think_reask.json`, complete: 340 turns, seed 42, not judged)
| group (85 turns each) | think-only empties off -> on | stock share off / on | user-voice share off / on | words off / on |
|---|---|---|---|---|
| D / consolidated-off | 9 -> 0 | 0 / 0 | .184 / .165 | 25.5 / 31.2 |
| D / both-off | 13 -> 0 | 0 / 0 | .139 / .131 | 32.2 / 37.4 |
| DV / consolidated-off | 9 -> 0 | 0 / 0 | .092 / .106 | 28.0 / 34.9 |
| DV / both-off | 12 -> 0 | 0 / 0 | .069 / .094 | 32.4 / 39.2 |

- R1 pass (43 -> 0 think-only), R2 pass. R3 MISSES in DV / both-off (+.026 against a bar of +.02, two replies). **Verdict by
  the bars: not a PASS; the switch stays off (default None).** The bar is not re-cut after seeing the data.
- One empty remains on (D both-off p_o05: closed block, nothing visible at the cap, no longer think-only).
- 17 rescues forced `</think>`. 339 of 340 off replies equal the original run's; the one non-empty reply that differed
  between off and on (D L-dev-03 p_p05) is that row: the on reply equals the original, the off re-run drifted.
- Reading the 43 rescued turns' text (post hoc, not a bar): mean 79 words over the visible ones, 34 carry markdown / tags /
  keycap lists (8 with `<answer>` or `<tool_call>`). The rescue turns silence into long generic assistant text, not the
  brain's short voice. It removes the empty; it does not make the reply good.

