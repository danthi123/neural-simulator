# Broken-reply table: analysis plan (written before any broken rate, proxy agreement or count was computed)

Seen before writing: file layouts, the key schema, the judge verdict format, one judge line and a few sample replies.
CPU only, existing files only. Evaluation analysis: unblinding keys are used here (not judging). owner_rating key excluded.

## Rows
One row per reply instance. Two families:
- judged: (bundle, life, seed, cp, probe, arm) from each uu key, verdicts adjudicated with `brain.eval.uu_score.collect`
  (j3 majority on a split flag; no j3 -> 0.5; empty after think-strip -> broken 1 by rule). Calibration `ref:*` rows are
  not brain replies and are left out. Each row is traced back to its result file; `text_match` says the file's reply equals
  the text the judge saw (normalised).
- unjudged (broken = null): standard checkpoint probes (`cp[*].arms`), lived turns (`lived`), in-life rows (`inlife_rows`)
  of every life result JSON found under `_scratch*/`.
`reply_uid` = (file, pass, cp, arm, qid). The same reply judged in two bundles appears twice; `primary` marks one.

## Columns
turn_kind: uu / control / cued / standard / lived-<kind> / inlife-<kind>. arm, life, seed, cp (day), run tag, bundle.
broken, state (agree/adjudicated/provisional), words and chars (after think-strip), has_think, think_only,
first_person (first word in i/i'm/i've/i'd/i'll/im/my/me/we/we're/we've/our/mine),
identical_share = share of the OTHER replies in the same pass (file, cp, arm, pass) equal to this one (lower-case,
whitespace collapsed). night fields from the result file: last night <= cp: replay loss, keep loss (the KL term on 3
anchor texts, NOT held-out KL) parsed from sleep_log; night_log adapter_norm / held-out KL only where recorded.
`delta_norm` (inner recollection) is not an adapter norm and is not used.

## Proxy (judge-free), fixed now
P = OR of:
- empty: no text after think-strip (includes think-only)
- short: 1 to 2 words
- user_voice: opens with `my `, `me and`, `we(')`, or `i|i'm|i am|i've|i have|i was|i just|i got|i work|i start|i booked|
  i need|i want` and NOT with an assistant stance (`i'm sorry|glad|sure|not sure|here|happy`, `i am sorry|not sure|here`)
- stock: identical (normalised) to the reply to >= 2 other probes in the same pass; or contains a sentence of >= 5 words
  that occurs in the replies to >= 3 other probes of that pass
Validation: on primary judged rows with broken in {0,1}: agreement rate, precision, recall, Cohen kappa, against the
all-zero baseline; per component and per bundle. Also reported, as comparators (not part of P): first_person alone.
Variants tried after seeing numbers, if any, are labelled post hoc in GATHER.md and not used as `proxy`.
Inter-bundle agreement of the judge flag on identical (item text) replies is reported as the ceiling.

## Addendum 12-29: ANALYSIS.md questions (written before any of these cuts was computed)
Known before writing: the GATHER.md numbers only (overall, by kind, by bundle, lived vs probe-only, the 4 lived-arm rates, the cp40 proxy
table of the 40-day lives). Nothing below has been computed yet. Script `_scratch_br/analyze.py`, output `_scratch_br/analysis.json`.

**Sets.** J = judged, primary, broken in {0,1}. Arm strings `PRE:lesion` split into condition (D default, R reader v1, R2 reader v2,
RC/DC carried state, RG/DG morning gist, RN/RO/DN reminding, Daws = D on AWS; '' = probe-only harness) and lesion arm (intact,
hippocampus-off, consolidated-off = adapters off, both-off, plus intact-birth/-nogist/-noremind). LJ = J with mode lived.
LP = the 40-day L-dev-04 lives in `_scratch_data/lives/runs/d1b` and `d1s` (complete files only; a file without a cp40 is reported as partial and left out);
`d1/` reported separately (its probes had no '?'). Nights slept at a checkpoint = `night` (last night <= cp).
**CIs.** Rates: Wilson 95%. Differences and pooled rates: cluster bootstrap, 2000 reps, rng seed 0, clusters = (life, qid) (paired designs keep
the cluster's rows of every arm together). Correlations: Spearman with a bootstrap CI over the units named.

1. **Onset.** (a) LJ by cp x lesion arm x condition, where a condition has >= 2 checkpoints. (b) LP standard probes: proxy by cp x arm (4 arms),
   pooled over seeds and per seed. (c) LP lived turns (intact brain, carried state) by day bin (1-7, 8-14, 15-21, 22-28, 29-35, 36-42).
   Onset = first cp where (adapters-on arm) - (same-hippocampus adapters-off arm) >= 0.10 with the paired CI excluding 0.
   (d) Model-based judge-scale estimate for unjudged cells: p1 = P(judge broken | proxy 1), p0 = P(judge broken | proxy 0) on LJ;
   est = p1*proxy + p0*(1-proxy). Labelled model-based (assumes the proxy's error rates transfer).
2. **Component.** LJ restricted to items (bundle, run, cp, qid) present in all 4 lesion arms. Rates per arm and 4 paired contrasts:
   adapters | hip on = intact - consolidated-off; adapters | hip off = hippocampus-off - both-off; hippocampus | adapters on = intact - hippocampus-off;
   hippocampus | adapters off = consolidated-off - both-off. Base-cortex floor = both-off, compared with the probe-only harness rows of the same
   model (g1l-1.5B base, no reader) and turn kinds. Per condition and pooled. Same contrasts by proxy on LP at cp40.
3. **Turn type.** J by turn kind x mode x lesion arm. Standard questions (no judge): proxy, compared with the proxy on UU/control rows of the
   same result file, arm and cp (paired by file x arm x cp cell), plus the model-based estimate from 1(d).
4. **Form.** On J rows judged broken: exclusive class by priority empty (incl. think-only) > user_voice (PLAN regex) > stock > truncated
   (>= 3 words, last char not in . ! ? ... " ' ) ] * ~ or an emoji) > short (1-2 words) > other. Same classes on non-broken rows (specificity).
   Judge notes (multi-label, notes of the judges that said broken=1): voice (as dan|dan's|speaks as|as the user|user's voice|role|perspective),
   salad (salad|garbl|incoheren|nonsens|gibberish|fragment), repeat (repeat|loop|echo|verbatim|parrot|same line), truncation (cut off|truncat|
   trails off|unfinished|mid-sentence|incomplete), empty (empty), offtopic (off-topic|unrelated|ignores|non sequitur|does not answer|doesn't answer).
   Per lesion arm and mode.
5. **Norm / KL.** Recorded values only: the probe_collapse table (`_scratch_mn/DIAGNOSIS.md` s6) quoted with its source; per-night keep loss
   (3-text anchor, not held-out KL) and replay loss: Spearman of LJ intact broken (per run x cp) and of LP proxy (per run x cp x arm) against
   keep loss at the last night and against nights slept.
6. **Switches.** Paired (same bundle, life, seed, cp, qid, lesion arm) differences between conditions judged in one bundle: d3b R-D; cs RC-R2,
   DC-D, R2-D; mg RG-R2, DG-D; rm RN-R2, RO-R2, DN-D, Daws-D. Probe-only: reader (r*/v2r*) - base, g1n - g1l, 2.9b/7.2b - 1.5b, per bundle.
   Flip #1 stack on - off on LP (proxy, per seed, paired by qid, per arm, cp40 and all cps).
All of this is post hoc relative to the data's collection and descriptive; one or two seeds per lived cell; no six-seed claim.
