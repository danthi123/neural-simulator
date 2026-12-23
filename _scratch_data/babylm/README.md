# BabyLM 2024 strict-100M, prepared for the growth yardstick

Files (blobs git-ignored): `data.npz` (train, heldout, i2w; int32 ids, V=16000) + `data.npz.json` (sidecar).
Script: `prep_babylm.py` (run `python -I`, reads text only). Source: osf.io/ad7qg, sha256 of the zips in `data.npz.json`.

| | tokens |
|---|---|
| train (all) | 97,782,756 |
| held-out (dev, domain-proportional sample) | 376,708 (= the WikiText npz size) |
| unk rate train / held-out | 4.06% / 4.52% |

Train tokens by domain: bnc_spoken 7,722,286; childes 28,833,857; gutenberg 26,723,792; open_subtitles 19,547,610;
simple_wiki 13,598,947; switchboard 1,356,264. Held-out by domain: 29,750 / 111,082 / 102,953 / 75,307 / 52,390 / 5,226.

Same as growth_yardstick.prep: WORD_RE `[a-z']+` on lower-cased text, 15,849 words + `<unk>` + 150 reserved `<name_i>`.
Differences, on purpose: (1) vocab counted over ALL train tokens (the WikiText rule, first 10M tokens in file order, would
see only bnc_spoken + part of childes); (2) train is cut into ~4096-token blocks at line boundaries and shuffled (seed 0)
so any prefix, and each of the 64 contiguous stream shards, mixes all six domains; (3) held-out blocks are drawn from
dev/*.dev proportional to the train domain shares. Speaker tags (`*CHI:`) and Gutenberg headers are kept as text
(they tokenise to `chi`, `mot`, `pg` ...), so they are part of the data.

Licence: per source (BNC fair dealing, CHILDES TalkBank rules, Gutenberg, OpenSubtitles, Simple Wikipedia, Switchboard);
internal training and evaluation only, no redistribution of the text or the npz.
