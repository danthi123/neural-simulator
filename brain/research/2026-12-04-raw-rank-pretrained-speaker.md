# Raw-rank fetch + pretrained speaker, native (EXPLORE prereg, 12-04 ~04:20, written before any data)

Two findings tonight point at one combination nobody has run: (1) with the RIGHT episode forced and the slept synapses
off, the pretrained speaker answers told facts in the listener voice on 4-5/7 (RVT Stage A, OYA0/F05A0); (2) on the same
homes the right episode ranks first by raw similarity on 11/18 told questions but wins after strength weighting on only
5/18 (`brain/experiments/results/fetch_diag/`). Raw ranking alone was KILLED on 11-20 with the slept synapses ON
(right fetches 8 -> 14 of 30, H right unchanged; `results/2026-11-20-rank-raw-screen-1.5b.md`). Untested: raw ranking
with the slept synapses OFF, natively (no forcing). Existing switches only (Brain(rank="raw"), the life's
consolidated-off probe arm); no code in the brain changes. Report-only. Combination of two known levers: plumbing by the
owner's rule; its value is a bound on what selection + speaker could give.

Probe: `brain/experiments/rawrank_probe.py` on the B night-4 trunk homes s10-12 (W 3090), the life's own n4 battery
(`life.probe`), arms INTACT (as banked), RAW (rank raw), A0 (consolidated-off), RAWA0 (both). Scores as in RVT Stage A
(content /8, listener-voice on told items excluding dan, strict listener, strict direct_right, open intrusions,
never_false / never_invented, collapse, abstentions).
- INSTRUMENT: INTACT == banked 20/20; A0 == the banked C arm rows (`results/echo_lesion/ccost_s1*.json`
  consolidated-off) >= 18/20.
- LEAD (>= 2/3 seeds): RAWA0 listener >= INTACT + 2 AND RAWA0 content >= INTACT - 1 AND RAWA0 open intrusions <= INTACT.
- Reported beside it (no bar): never-told inventions in each arm (the pretrained speaker invented in the second person
  under forced fetch); right-episode fetch counts.
- KILL: RAWA0 content <= INTACT - 3 on >= 2/3 seeds (selection too weak for the pretrained speaker to recall).
- Anything else: report only.
