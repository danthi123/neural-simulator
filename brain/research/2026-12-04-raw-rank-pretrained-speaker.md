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

## Result (12-04 ~04:45, W 3090; `brain/experiments/results/rawrank/`): KILL
INSTRUMENT ok: INTACT == banked 20/20 and A0 == the banked consolidated-off rows 20/20 on every seed.
| seed | INTACT content / listener / right ep | RAW | A0 | RAWA0 |
|---|---|---|---|---|
| s10 | 3 / 0 / 0 | 2 / 0 / 4 | 0 / 0 / 0 (abstains 4/7) | 0 / 0 / 4 |
| s11 | 7 / 0 / 2 | 6 / 0 / 2 | 2 / 1 / 2 | 0 / 0 / 2 |
| s12 | 6 / 0 / 2 | 6 / 0 / 2 | 1 / 0 / 2 | 0 / 0 / 2 |
- KILL: RAWA0 content 0 / 0 / 0 <= INTACT - 3 on 3/3. No LEAD (listener 0 everywhere).
- Why: raw ranking fetches the right episode natively on only 4 / 2 / 2 of 8 (the fetch diagnostic's raw-rank-1 count
  is an upper bound; firing still needs the strength-weighted score over the bar and a raw margin), and without the
  right episode the pretrained speaker has no told content (A0 content 0-2). The listener voice of RVT Stage A appeared
  only with the right episode FORCED.
- Skeptic (sonnet, fresh context, lens block): PARTLY. KILL numbers and engagement stand (RAW rows differ from INTACT;
  instrument 20/20). The causal reading is REFUTED as written: on s10 RAWA0 fetched the right episode natively on 4
  items (cat, car, cheese, breakfast) and still answered "I don't know" / "[insert name]" (content 0), while the forced
  fetch at the same gain with the slept synapses off (RVT Stage A F05A0) answered 4/0/5 of 8. So native right fetches are
  NOT sufficient here; how a natively fetched episode is used in the reply differs from the forced case (candidates, not
  tested: conversation state carried across the battery's sequential questions, the fetch's own similarity value or
  strength bump, which episodes the earlier questions fetched). Raw ranking still needs the weighted score over the bar
  (told episodes at strength 0.45-0.5 fall under it: the diagnostic's GATE class); the right_ep counts include dan/nova.
- Reading (narrowed): selection is necessary (forced fetch carries the fact), not shown sufficient; the native-vs-forced
  difference is the next cheap diagnostic, before any selection build.

## Native vs forced diagnostic (12-04 ~05:30, W 3090; `brain/experiments/native_forced_diag.py`, results `results/native_forced/`)
Slept synapses off (consolidated-off) on the B night-4 trunk homes; the told-fact questions asked in the battery's
sequence (as the life asks them) or each from a fresh conversation state.
| seed | NAT (raw rank, sequential) content / listener / right ep | NATF (raw, fresh) | FOR (forced, sequential) | FORF (forced, fresh) |
|---|---|---|---|---|
| s10 | 0 / 0 / 4 (abstains 4/7) | 4 / 4 / 4 | 4 / 1 / 8 | 6 / 3 / 8 |
| s11 | 0 / 0 / 2 | 2 / 1 / 2 | 0 / 0 / 8 | 7 / 3 / 8 |
| s12 | 0 / 0 / 2 | 2 / 2 / 2 | 5 / 4 / 8 | 7 / 3 / 8 |
- Resolves the skeptic's point: with the slept synapses off, the conversation carried across the battery's questions
  spoils later answers (s10 falls into an abstention run; s11 forced-sequential content 0). Asked fresh, every native
  right fetch gives the right answer (NATF content == right fetches: 4 / 2 / 2), and forced fresh reaches 6-7 / 8 with the
  listener voice on 3 / 3 / 3 of 7.
- So two separate problems behind the slept-off speaker: (1) conversation carry-over (a reply-history defect, absent with
  the slept synapses on: INTACT sequential content 3 / 7 / 6); (2) native selection, which on fresh questions is the
  binding limit (right fetch 4 / 2 / 2 of 8 under raw rank).
