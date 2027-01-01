# MW bars: does MX (dream_nights=rebuild_mix) move the headline test life_weekly? (written 2026-12-31, before any MW run)

Label of this round: EXPLORE. No default changes. It is not a reopening of the killed dream-nights recall-recovery line
(_scratch_st/RESULTS.md, _scratch_dn/RESULTS.md): the question is the 3-day headline test, not 14-day cued recall.

## Arms (one life_weekly run each, --split dev, 1.5b, 3090, fp16; sleep_seed = seed, set by life_weekly itself)
| arm | --brain-kw |
|---|---|
| mxr (MX + reader2), s42 | {"dream_nights":"rebuild_mix","reader_path":"brain_data/_tu_reader2_g1l15_s42"} |
| mxr, s102 | {"dream_nights":"rebuild_mix","reader_path":"brain_data/_tu_reader2_g1l15_s102"} |
| mxn (MX, no reader), s42 and s102 | {"dream_nights":"rebuild_mix"} |

The reader is seed-matched (both exist, same training arguments). Dream nights run without a reader (the teacher is the
frozen cortex, reader merged only when given), so mxn is the reader-free arm. No plain-night reader2 control is queued.
Default stack ON in every arm; the standing both-off arm runs (its kwargs keep dream_nights and reader_path).

## Null bands: current default (flip #1 ON), plain nights, no reader, sleep_seed {seed, 1, 2}
| seed | R (ss seed / 1 / 2) | E (ss seed / 1 / 2) | R band | E band |
|---|---|---|---|---|
| 42 | 11 / 10 / 10 | 11 / 6 / 9 | 10..11 | 6..11 |
| 102 | 11 / 10 / 12 | 7 / 9 / 8 | 10..12 | 7..9 |

Files: brain/eval/transcripts/c6/_lw4_on_ss{seed,1}_s{seed}.json (commit a543b5063, the 12-19 ON baseline) and
_scratch_mw/null/_lw6_def_ss2_s{42,102}.json (copies of _scratch/c8/, commits 747b4627d / 6ac8281f4, clean tree, 3090;
the s102 ss2 run skipped both-off). No null-band runs are missing, none are queued. The bands come from older commits
than the MW runs. The ss=seed runs were reproduced exactly (same R and E) at 6642066f0 (s42, s102), a8ee4fb32 (s42)
and 685cccc61 (s102). No plain run at the MW commit is queued.

## Pass rule (spec Amendment A2)
Spec text: "An EXPLORE lever passes only if, on both seeds, R > that seed's null max or E < its null min, and the other
metric stays inside its null band."
As applied here, per arm (the same route on both seeds, as the task states it):
- E route: E below the null min on both seeds with R inside the band (s42: E <= 5 and R 10..11; s102: E <= 6 and R 10..12), or
- R route: R above the null max on both seeds with E inside the band (s42: R >= 12 and E 6..11; s102: R >= 13 and E 7..9).
- Declared before any run: a seed that is better than the band on BOTH metrics satisfies either route on that seed
  (the other metric is not worse). "Inside its band" therefore only forbids harm. mw_read.py implements this.
mxr and mxn are judged separately (two shots; say so when reporting).

## Labels
- EXPLORE-PASS (per arm): the rule holds. Next step is a six-seed prereg for a default flip, not a flip.
  If only mxr passes, the reader is still a confound: the prereg must add a plain-night reader2 control before any
  claim that the night type did it (the bands have no reader).
- EXPLORE-FAIL: otherwise. No longer version is run (spec section 8).
- VOID: a null band missing, the arm did not engage, or the A4 gate (intact R >= both-off R + 3 and >= 3 x max(both-off, 1))
  fails on a seed. Engagement = both nights' records have dream_nights.mode rebuild_mix, mix.steps_with_replay > 0 and
  added.g1 > 0; every arm's probe rows have bank_reads_awake 0; the trunk meta.json dream_nights.reader is set for mxr and
  null for mxn.

## Reported (not part of the rule), by `python3 _scratch_mw/mw_read.py _scratch_mw/res/{mxr,mxn}_s{42,102}.json`
R, E, E_dup, E_stale, E_never, E_open, identity, both-off R; and the judge-free proxy on the intact probe replies and the
lived replies: empty, 1-2 words, user-voice (the definitions of _scratch_dn/six/an/proxy.py, which cannot read
life_weekly JSON), broken = any of those three, cut-off (no final punctuation; added here), repeat share.
The 1-2 word count includes correct short answers ("Pixel."), so `broken` is high on probe rows in the null runs too
(0.50..0.70 intact, 0.16..0.21 lived): compare with the null runs only, and read the transcripts.

## What this test can and cannot see
- E-dup is NOT a stock-repeat count: it counts confusion between a told fact and its near-duplicate. Stock self-replies
  enter E only through E-open; exact repeats show only in the proxy's repeat share (not in the rule).
- E-never is 3 of 3 in all six null runs. The s42 E route needs E_dup + E_stale + E_open <= 2 if E-never stays at 3.
- The s42 E band is wide (6..11). With two seeds a FAIL does not exclude a smaller effect.
- A 3-day life stores ~17 episodes; a PASS says nothing about the 14-day recall cost (LL-R 7 vs 11 of 24).

## Amendment A1 (2026-12-31, before any MW result; skeptic on 2a62a146d)
- The pass rule is the LITERAL A2 rule, as `_scratch_ll/a2_score.py` scores it, per seed:
  strict = (R > null max and E inside the E band) or (E < null min and R inside the R band).
  EXPLORE-PASS needs strict on both seeds (routes may differ across seeds). A seed better than the band on BOTH metrics is
  NOT strict; if every seed passes only that way the label is "EXPLORE-FAIL (passes only under the no-harm reading)".
  This replaces the "better on BOTH metrics satisfies either route" bullet above and the same-route requirement.
- Plain default controls at HEAD (no --brain-kw, s42 and s102) are added to the queue right after the MW lines. They
  must land inside their bands (expected R11/E11 and R11/E7); if not, the bands are stale and the MW read is VOID.
- Reported beside any result: abstention counts ("don't know" / "not sure") per arm and null run; the A10G default runs
  (`_scratch_ll/aws*/_ll_base_*`: s42 R 11-12 E 8-12, s102 R 11-12 E 9-10, different device, not in the band).
- Known handicap: reader2 s102 failed recall on its weekly read (`_scratch_tu/V2_RESULTS.md`, FAIL-WEEKLY), so mxr s102
  starts behind. No plain-night reader2 control is run; if only mxr passes, the reader stays a confound (as stated above).

## A2 (2027-01-01, before any rdr data; written AFTER mxr s42/s102 and mxn s42 were seen)
Interim (unscored, not skeptic-read): mxr s42 R13 E6, mxr s102 R14 E8 (strict on both seeds); mxn s42 R9 E6 (below band).
Because mxn falls below band while mxr passes, the reader2 adapter is the likeliest cause. Added control arm
rdr = plain nights + reader2 (`{"reader_path":"brain_data/_tu_reader2_g1l15_sS"}`), seeds 42/102, queued after plain
(_scratch_mw/rdr_lines.txt). The A2 rule and bands are unchanged; rdr is read with the same mw_read.py.
Attribution (fixed now): MX CONTRIBUTES only if mxr R >= rdr R + 2 on BOTH seeds with mxr E <= rdr E + 1;
READER-CARRIED if rdr is itself EXPLORE-PASS and |mxr R - rdr R| <= 1 on both seeds; else MIXED (report, no claim).
A reader-carried pass re-opens reader2 (12-26 FAIL-WEEKLY was on brain/eval/weekly.py, a different test) as the
flip candidate, not MX. The killed mxn s102 partial run is kept as res/mxn_s102.killed.* (owner reboot), rerun in full.

## A3 (2027-01-01, before any rdr/rdrx data)
Skeptic SKEPTIC_PREP.md s2 fault 7: a flip ships ONE reader file, but the A2 label uses seed-matched readers. Added
rdrx_s102 = plain nights + the s42 reader2 file on life seed 102 (_scratch_mw/rdrx_line.txt), queued after rdr.
It is report-only for the A2 label (label unchanged) and is the shipped-artifact check for the six-seed prereg.
The prereg draft stays REFUTED until its 11 faults are fixed; it is rewritten after the A2 label is read.
telling_prefix_fix stays OFF (skeptic: ON stores ordinary 8-word questions as tellings); not a flip candidate.

## A4 (2027-01-01, POST-DATA amendment, written after rdr and rdrx were read)
The A2 label is MIXED (pre-written outcome: report, no claim). Branch R is nevertheless armed on rdr's per-arm
EXPLORE-PASS: a reading CHOSEN AFTER DATA. The attribution rule did not choose R. The mw_read VOID for rdr
(`brain_kw has no dream_nights`) is overridden because engagement is the reader sha (log line and trunk meta.json).
The claim rests only on the confirm in FLIP_PREREG_R.md (unseen seeds, frozen bars, shuffled control). MX is not armed.
