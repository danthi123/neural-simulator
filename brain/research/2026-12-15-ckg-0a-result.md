# CKG Step 0a result: KILL (cue-key groups at frozen layer 12)

# Capability: Episodic recall (cue-addressed slept memory; blurting)
# Record: prereg brain/research/2026-12-15-ckg-0a-prereg.md; design round 2026-12-15-sleep-allocation-design-round.md

Date 2026-12-15. Prereg commits 2babfbf5a, 9dbd577db. Verdict file `brain/experiments/results/ckg_0a/READ.{md,json}`.

## Verdict

**KILL** under the registered ladder, instrument valid (verbatim positive control 48/48, bar >= 44).
Two kill conditions hold on the held-out homes 206-211:

- own-open 22/48 (46%) at open false 0/42; KILL line <= 30/48, PASS needed >= 38/48.
- frame-sharing false 25/51 (49%); KILL line > 25%.

The companion bar (non-identity own-open >= 29/36) read 22/36 (61%).

## What it is, exactly (skeptic-narrowed wording)

- The verdict is on THIS method: per-fact key groups read at frozen layer 12, a sleep-trained threshold from the
  8-point grid (tau 0.02/0.05 x theta0 0.2/0.4 x frag_p 0.15/0.30), and this negative mix.
  It is not a verdict on cue-addressed slept memory or on multi-layer keys.
- No grid point met open false <= 2/42 on the fit homes 200-205 (4-6/42 everywhere), so hp came from the
  registered fallback (fewest open false): tau 0.02, theta0 0.4, frag_p 0.15. The best told own-open anywhere
  in the grid was 26/48, also under the KILL line. The surface is flat (20-26), not climbing toward the bar.
- Identity 0/12 holds by construction: identity keys are fit on the answer turn only (the review fix that
  stops question text leaking into positives), so they cannot match the question. Not capability evidence.
- "49% frame-sharing" counts ANY group opening on a frame foil. The frame-matched own group opens 16/51 (31%),
  the same-slot paired group 2/36 (6%). Gate peaks sit on person tokens (share 0.28 vs position share 0.096),
  not frame tokens (0.003 vs 0.206).
- The shuffled arm matches CKG on every any-open column by label-permutation invariance; only own (0/48) and
  wrong-group (22/48) discriminate, and they do.

## What the arms say about the next method

| signal on the same rows | told | open | AUROC told/open |
|---|---|---|---|
| CKG keys (layer 12) | 22/48 | 0/42 | 0.768 |
| tellings_only keys | 13/48 | 0/42 | 0.772 (frame any 6/51) |
| B* rho546 >= 0.5464 | 40/48 | 0/42 | 0.972 |
| B* rho3 >= 0.285 | 44/48 | 0/42 | 0.978 |

- Training keys against dream/ordinary negatives raises told recall (22 vs 13) at the cost of frame-sharing
  (49% vs 12%). no_mu and uniform pooling both give 22/48, so the sharing comes from the negative set, not mu.
- On these rows the hippocampal B* signal separates told from open far better than any cortical key here;
  rho546 licenses 19 told rows CKG misses (mostly identity, car, sourdough).
- **CORRECTED the same day by the RMR gate** (`2026-12-15-rmr-gate-0a-result.md`): that separation is NOT a fact
  address. With another home's store, rho3 licenses told questions at the same rate (60/96 vs 62/96), and still
  licenses 25/39 non-identity reworded questions whose fact is absent from the candidates. The earlier sentence
  "the cue address is in the hippocampal index" was wrong; neither readout addresses the asked fact.

## Lenses run (land-result)

Two sonnet refuters, read-only: instrument/bar integrity SURVIVES (every bar constant matches the prereg;
fit used homes 200-205 only, read 206-211 only; code_sha == fit_code_sha; probe/keys/states checks true);
scope NARROWED (the caveats above). (a) engagement recorded for every arm; (b) not applicable, gate-only,
no flag or default; (c) states host dant123-wk cuda:0 (states records); fit 2669 s and read on the same
workstation CPU (logs copied to `results/ckg_0a/fit.log`, `read.log`, `states_ok.log`). READ/FIT JSON carry no
host field.

## Owner slot

The owner granted the 2nd sleep-side blurting slot to activity-dependent allocation at sleep (2026-12-15).
CKG was that slot's first method; it is closed. The slot stays open for the next allocation method, ranked
after the RMR gate reads (which test whether the hippocampal match is a usable cue address at all).
