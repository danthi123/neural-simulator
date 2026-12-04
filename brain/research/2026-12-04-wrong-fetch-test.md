# Wrong-fetch test: does the reply follow the fetched episode when the slept synapses speak? (prereg, 12-04, before data)

Why: B* moved the fetch (right 51 vs 20 of 96) but not the replies (`2026-12-04-bstar-confirm-prereg.md` reply-level);
the skeptic noted that "the slept adapters carry the content regardless of the fetch" was never tested. One cheap test
decides between the two next arcs: if replies hold the right content even under a deliberately WRONG fetch, the slept
adapters are the speaker of told content and the next arc works on what sleep stores / how the slept speaker is gated; if a
wrong fetch drags replies to the wrong content, the reinstated episode still steers the reply and the issue is how a right
fetch is used.

Probe: `brain/experiments/oracle_fetch.py` arms INTACT, F05 (right source at the native gain 0.5), W05 (another told
item's source at 0.5), N0 (no recall on the told questions), slept synapses ON, on the 12 B night-4 homes s200-211
(W 3090). Scores: content /8 (key in any voice), WRONG-CONTENT = told rows whose reply holds the WRONG item's key (W05),
listener voice, strict direct_right.

Pre-stated read (pooled over 12 lives, 96 told rows):
- ADAPTERS-SPEAK: W05 content >= F05 content - 10 AND N0 content >= INTACT content - 10 AND W05 wrong-content <= 10.
- FETCH-STEERS: W05 content <= F05 content - 25 OR W05 wrong-content >= 25.
- Anything else: mixed; report per item.

## Result (12-04, 12 homes s200-211, slept synapses ON, W 3090; `brain/experiments/results/wrongfetch/`): MIXED by the letter
| pooled 96 told rows | content | listener | strict |
|---|---|---|---|
| INTACT (native fetch) | 69 | 32 | 46 |
| F05 (right source forced, gain 0.5) | 77 | 29 | 48 |
| W05 (another item's source forced) | 63 | 30 | 40 |
| N0 (no recall on told questions) | 68 | 34 | 50 |
W05 replies holding the WRONG item's key: 8 / 96.
- ADAPTERS-SPEAK needs W05 >= F05 - 10 (63 vs 67: missed by 4), N0 >= INTACT - 10 (68 vs 59: holds), wrong-content <= 10
  (8: holds). FETCH-STEERS needs W05 <= F05 - 25 or wrong-content >= 25 (neither). Outcome: MIXED.
- Reading: with NO recall at all the slept-on brain gives the same told content as today (68 vs 69): the slept adapters
  carry the told content; a right fetch adds +8, a wrong one costs -6 vs INTACT (-14 vs F05) and is repeated as the wrong
  fact on only 8 / 96. Voice is the same in every arm (listener 29-34 / 96 pooled, i.e. mostly user voice): the voice and
  the content both sit in the slept adapters. Next arc: what sleep writes (the slept speaker).
- Skeptic (sonnet, fresh context, lens block): PARTLY. Table and engagement confirmed (N0 logged 8 no-recall calls per
  life; no fallback path reinstates the told episode). Not excluded: conversation carry-over (12 of the 68 N0-correct rows
  had the key in an earlier reply of the same battery) and key-spraying (N0 emits a told key on 26 / 36 NEVER-told rows,
  so part of "content" is promiscuous key emission, not item-specific recall); no adapters-off arm in this run.
- Cross-reference (same 12 homes, `results/bstar_reply/`, arm A0 = native fetch with the slept synapses off): content 9 /
  96 vs INTACT 69 / 96 — consistent with the slept adapters supplying most told content (confound: consolidated-off
  changes the whole speaker). Reworded reading: N0 content equals INTACT; the told content and the told-key spraying come
  with the slept synapses; carry-over and spraying are part of what they produce.
