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
