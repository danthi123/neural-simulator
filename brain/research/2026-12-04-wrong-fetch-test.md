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
