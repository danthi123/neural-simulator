# Note from the main session (12-24 06:55)

Following DIAGNOSIS.md §0.2: every probe question in all 11 lives now ends with "?" (452 checkpoint questions plus
the matching in-life turns; imperatives like "Tell me what you know about my family." left as they are). Originals:
`_scratch_data/lives/_orig_qmark2/`. Validators: per-life 0 errors, CROSS 11 lives 0 errors.
Consequence for this round: the D1 lives in `_scratch_data/lives/runs/d1/` used the OLD files (life_sha256 differs), so
they are NOT a valid default arm for any EXPLORE run on the fixed files. Run the default arm on the same file
(check `life_sha256` matches between arms). A fixed-file baseline is queued: `_scratch_data/lives/runs/d1b/`
(L-dev-04 on first, then off, L-dev-03 on/off; seed 42, full lives).
