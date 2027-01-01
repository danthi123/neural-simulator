# Skeptic: MW pre-arm commits (2027-01-01, fresh context, CPU only; reviews HEAD d1d2a746d; nothing fixed here)

## Verdicts
| item | verdict |
|---|---|
| 1. open_conv_kw: no `--brain-kw` = unchanged | UPHELD |
| 2. make_shuffled_reader.py | UPHELD |
| 3. six_read.py "implements v2+v2.1 exactly" | REFUTED on "exactly": outcome rules match, sections 4 and 5.6 do not fully. Fix F1, F2 before arming |

## 1. open_conv
`brain/eval/open_conv.py` is not edited; the change is a new wrapper. Without the flag (or with `{}`) it calls
`open_conv.main` with the same remaining argv. `test_open_conv_kw.py` + `test_shuffled_reader.py`: 5 passed. The identity
test uses a stub Brain (same kwargs on 4 builds, same transcript and rows bytes); no real-cortex run exists.

## 2. Shuffled reader (torch CPU against ce68768e; no cortex loaded)
Regenerated into scratch: sha f73809c67034bb7c2c2ae059e145b0b189b4fb638b4da3dd8eeb389c2748fb25, equal to the existing
`brain_data/_tu_reader2_g1l15_s42_shuf`. Same top keys (rank 8, 24 layers, adapters), 96 tensors in the same order with
the same shapes, float32. Permutation has no fixed point; all four tensors of a layer move together bit-exact. Blob norm
23.074180 = 23.074180; delta norm k 8.031388, v 4.302724, both kept. Per-layer norm changes (expected from a permutation).

## 3. six_read.py
Match the text: rule 1, rule 2 (v2.1 N2 no-harm, literal reported), rule 3 constants 68/63/50/62, rule 4 and N1,
rule 5, MX attribution (dev and test2; LL-R stated as not read), 6a, 6b incl. N6, 6c regex and ON-over-OFF rise.
By hand from the null JSONs (own code), all equal to the draft and the script:
| seed | dev R band / E band | dev broken bar intact / lived | test2 R / E band | test2 broken bar |
|---|---|---|---|---|
| 43 | 11..12 / 8..9 | 17 / 12 | 10..11 / 6..10 | 17 / 11 |
| 101 | 12..14 / 7..7 | 18 / 10 | 10..12 / 10..12 | 20 / 2 |

`--selfcheck`: exit 0, SELFCHECK OK.

### Required fixes (before arming)
- F1 (fail-open, section 5.6): without `--shuf-sha` any non-shipped reader passes as the shuffled control. Shown:
  `mxr_s102.json` (the s102 reader, cce0faad) judged as SHUF_MX returns no fault. Make the sha required when `--dev-shuf`
  is given, or pin f73809c6.
- F2 (section 4 stale path not implementable): null paths, noise floor 0.83/1.33 and test2 bars are constants. After a
  stale OFF run and the prescribed re-run of nulls, the script cannot take the new files or recompute floor and bars,
  and keeps comparing OFF with the old ss=seed file (stays VOID). Add a null-path override and compute floor/bars, or
  write in the prereg that stale = VOID and needs a new dated script.
- F3 (boundary, draft and script): the floors are exactly 5/6 and 4/3, values a six-seed mean can take. With the literal
  0.83 / 1.33, a shuffled mean dR of 5/6 FAILS "<= +0.83", and real minus shuffled of exactly 5/6 counts as above the
  floor. Write 5/6 and 4/3 in both (with a tolerance in code), or state that the literal decimals are meant. Decide before
  rdr data is read.
- F4 (section 3 "same commit, same host"): the script checks neither. Each result has `host`; require one host equal to
  the nulls' (dant123-wk). Result JSONs carry no commit key, so record it by hand.
Minor: `n_nh == 3` is labelled EXPLORE-KEEP even when a guard failed (the failed list still prints it); the verdict does
not check probe counts (30 / 19) or that all four arms ran, so a truncated ON run would lower broken and loop counts.

## Lenses
- (a) Engagement. Trunk meta: mxr s42 reader and dream_nights.reader ce68768e; mxr s102 cce0faad; mxn no reader. No
  six-seed ON, shuffled or real open_conv_kw run exists: those arms are UNDEFINED. open_conv_kw kwargs engagement is
  shown on a stub only.
- (b) Answer rate (6c regex, intact, against ss=seed null): mxr s42 0 -> 0, mxr s102 0 -> 0, mxn s42 0 -> 1 abstain;
  empty 0 -> 0. No default-on candidate is armed, so no NEEDS line. `tools/answer_rate.py` not run (old-track format).
- (c) Where run. `tools/where_ran.py` on mxr s42/s102, mxn s42 and the c6/_lw4_* and c8/_lw6_def_ss2_* nulls:
  "33 file(s): workstation=33" (dant123-wk). Validity depends on it: bands are 3090 and the readers are in gitignored
  `brain_data/` on that machine.

No rdr, rdrx, plain or mxn_s102 file in res/ was opened.
