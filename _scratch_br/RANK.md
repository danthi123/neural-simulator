# Broken replies: ranked fix candidates (12-29, judgment on the record, no run, no GPU)

Inputs: `ANALYSIS.md` (this dir, commit 5f1887768), `_scratch_mn/DIAGNOSIS.md` s6 (gain sweep on the day-40 trunk),
`_scratch_mn/R2_ABLATION.md` s4, `_scratch_mn/RECORD_AUDIT.md`, `brain/research/2026-12-26-dream-nights-v2-design.md` (DV),
`_scratch_dn/AMENDMENTS.md`, `_scratch_dn/dn2_table.py`, `brain/erm.py` + `brain/research/2026-12-13-hil-0b-prereg.md` (the
wake-side gain record). Nothing here is a result. The bars in section 3 are written before any DV number exists or is read.

## 0. What any fix has to move (numbers from ANALYSIS.md)
- Adapter share: hippocampus-off .849 vs both-off .374 (+.475); intact .604 vs consolidated-off .350 (+.254). Present by night 6.
- Dose-response, one trunk (day 40, DIAGNOSIS s6): gain 1 / .5 / .25 -> held-out KL 2.71 / .97 / .45, first person 28 / 16 / 12
  of 50, R 4 / 6 / 2 of 39. One fresh night over the same store: KL .35, first person 10, but words 25.6 vs 50.5 adapters-off, R 2.
- Base floor: both-off .374 lived (.188 probe-only). 34% of it is think-only empties, 23% stock repeats.
- Validity caveat: probes read from a fresh state at gain 1. In-life turns show no collapse (proxy .71 -> .52). Carried state makes it
  worse (+.40 to +.48). A fix must also show on the weekly transcript, not only on probes.

## 1. Ranking (expected cut in broken x risk to LL-R x novelty)
| # | candidate | E[cut] (P x size) | LL-R risk | novelty | record status |
|---|---|---|---|---|---|
| 1 | DV: dream nights v2, adapters rebuilt each night from frozen-teacher top-k targets (in flight) | ~.5 x (-.25 to -.30 intact, -.45 to -.55 hip-off) | medium-high: episode replay dropped (R6, adapter-only cued recall 5 of 8 at day 40) | high, by behaviour (bounded lived consolidation with uncued use) | not killed. ETR (killed 12-24) distilled old adapters; DV's teacher is never an adapter |
| 2 | HD: homeostatic dose. One expression gain per day, set each night by the brain's own read of how far its slept synapses move its speech (held-out KL on its own day replies) to a set point (the night-1 value). Weights untouched | ~.8 x (-.10 to -.15 intact at cp7-14); shrinks with life length | low to day 14. Medium by day 40: the dose must fall to ~.25, where R was 2 vs 4 | low. LoRA scaling / WiSE-FT with a closed-loop alpha. The audit lists "another read-side gain" as not recommended | distinct from A9/A10 (write-side uniform renorm, KILL on transcripts by overwrite) and from erm_r / HIL (cue-licensed per-turn gains, KILL because they were dose; damp:.5 beat them on content/intrusions). The dose itself was never scored on broken or past one night |
| 3 | Floor: think-only empties. If a reply is empty after `</think>`, the speak sampler keeps decoding (declared scaffold, host decoding) | ~.9 x (-.10 to -.14 on adapters-off arms; ~-.01 on intact today) | none | none (plumbing) | not tried. Its size grows once the adapter share is gone (DV's student is base-like) |
| 4 | F1-nightly: rebuild with plain episode replay (DV minus dreams) | ~.5 x -.15 | high (F1 R 2 vs 4; words halved, so truncation likely stays) | none | known; keep only as DV's mechanism split if DV passes |
| - | excluded | | | | SVD/selective renorm (R2 ablation: not separable, ratio .49 < uniform .72), uniform write-side renorm (A9/A10), lower lr / rank (A27), keep bank (A12), decode vetoes and habituation (A3/A4; stock repeats have no unkilled lever), cue-licensed gains (erm_r, HIL) |

## 2. Does DV fix it on its own?
Partly, and DV cannot show it by itself.
- Expected to fix: both named drivers of the adapter share. Accumulation is bounded by the rebuild plus the 1.5x norm cap. The
  user-voice direction is gone, because DV trains only assistant positions toward the frozen cortex. Where the facts do not bear,
  the target equals the base, so the gradient is near zero. Its updates should be smaller than F1's, but this is not measured.
- Not expected to fix:
  - (a) The base floor. The reader merge cut both-off by about .15 (R vs D), which leaves about .2-.3, made of think-only empties and stock repeats.
  - (b) Its own R1 mode. A single stock "informed" reply would show as stock-broken.
  - (c) Long lives. DV runs 14 days on seed 42 only, with no day-40 read (R7).
- Its broken bar is too lax. G2 is broken DV-h <= D-i + .05, which is about .58-.62. A DV LEAD can therefore coexist with broken ~.6.
  The bars below close that gap with zero extra GPU.

## 3. Step 0 for #1: DV-BR, a broken read of DV's own artifacts (CPU only, zero GPU; bars fixed 12-29 before any DV number exists)
Precondition: DV VALID (E1-E7, design s8). If it is VOID, there is no read. Data: the DV run JSONs and the single blind bundle
(`_scratch_dn/dn2_bundle.sh`: DV all four arms, D intact / hippocampus-off, same judges). Broken = the judge flag on uu + control,
as `dn2_table.py` `brk`. Paired by probe id. 95% CI = cluster bootstrap over (life, qid), 2000 reps, seed 0 (as ANALYSIS.md).
- B0, judge-free, read first from DV-h vs DV-b probe rows in the same JSON. Adapter markers from ANALYSIS s4:
  - truncated share (no end punctuation, 3+ words) DV-h <= DV-b + .05;
  - reply starts with I/I'm/I've/My, DV-h <= DV-b + .05;
  - mean words DV-h >= 0.8 x DV-b.
  Report only. If 2 of 3 miss, the read is labelled "adapter damage present" before the judged bars are read.
- B1, FIX (all needed):
  - broken(DV-h) - broken(DV-b) <= +.10 with CI upper < +.20;
  - broken(DV-h) - broken(D-h) <= -.30 with CI upper < 0;
  - broken(DV-i) - broken(D-i) <= -.15 with CI upper < 0.
- PARTIAL: DV-h - D-h has CI upper < 0, but DV-h - DV-b > +.10. The bound helps and part of the damage is per night. The next step is
  then #2 on top of DV, or a smaller per-night dose.
- NO FIX: DV-h - D-h CI includes 0, or broken(DV-h) >= .70.
- Reported in every case:
  - broken(DV-b) and its think-only share (sizes #3);
  - the split by turn type (uu vs control);
  - the stock-repeat share in DV-h (R1);
  - LL-R of DV-i vs R2 (G3).

## 4. Default-flip route for DV (all needed, in order)
1. Its own LEAD (design s8) plus B1 FIX above.
2. Six seeds (42/43/44/100/101/102) on the 3 dev lives to day 14, against D on the same seeds in one blind bundle:
   - pooled broken(DV-i) - broken(D-i) <= -.15 with CI upper < 0, and the same sign on at least 5 of 6 seeds;
   - G3 per life: LL-R not below D-i by more than 1;
   - G1 quiet per seed.
3. A 40-day life on at least 2 seeds: broken(DV-h) at cp40 <= cp14 + .05, night norm <= 1.5x night 1 on every night, LL-R at cp40 >= D.
4. Weekly transcript (s42 plus one more seed), read whole: identity 4/4, recall >= 7/8, first-person / cross-binding <= D, and
   the count of broken turns <= the D weekly.
5. A fresh-context skeptic and land-result. Then the owner's ~10-min real chat against the current default, and a Claude ruling plus
   the owner's go.
Compute: about 28 h of 3090 for step 2. That exceeds the budget, so AWS for parallel seeds from the ~$145 reserve. #3 can ride in
the same lines as a flagged arm.

## 5. Hedge for #2 (HD), only if DV-BR reads PARTIAL or NO FIX
- 0a, CPU: held-out KL and first-person next-token mass vs gain in {1, .75, .5, .35, .25}.
  - Trunks: the 6 D cp14 trunks (`brain_data/_d3b_D_*`) and the day-40 trunk.
  - Purpose: the gain g* that brings KL to the night-1 level on each trunk.
- 0b, <= 20 min of 3090 after the DV lines: hippocampus-off replies on the D cp14 probe items at g in {1, .5, g*}, and intact at g*,
  judged blind.
- Bars:
  - broken(h-off, g*) - broken(both-off) <= +.15;
  - LL-R(intact, g*) >= LL-R(intact, g=1) - 1 per life;
  - first person at g* <= both-off + .05.
- Stop: if g* < .35 on cp14 trunks, HD trades recall for speech by day 14 already. It is then a verdict on this dose method.

## Amendment A1 (12-29, after the skeptic, before any DV result file exists)
- B0: truncated-share marker dropped (65% of Dan's own turns have no end punctuation). Label "adapter damage present" if either of the two
  remaining markers misses.
- B1 first bar: broken(DV-h) - broken(DV-b) is paired on items whose DV-b reply is non-empty (same thresholds; stricter). Empty rate per arm
  is reported as its own column.
- "Adapters cut turns mid-sentence" and the .2-.37 base floor are withdrawn: brain/research/2026-12-29-broken-replies-diagnosis.md.
