# EXPLORE harness for a new Brain switch on life_weekly (12-23)

Everything below was read from files or smoked; nothing here ran a full life. Worktree `/home/dant123/Projects/sim/_scratch/wt-mixday`
(branch claude/gain-refit-1113). Scratch: `_scratch_ll/` (`a2_score.py`, `mk_jobs.py`, `lives/`).

## 0. Facts
- Test: `brain/eval/life_weekly.py`, spec `brain/research/2026-12-17-life-weekly-spec.md` (A2 near the tail, A4 gate). Dev split = the EXPLORE split
  (test2/test3u refuse a dirty `brain/` tree and need a committed switch; use them only for CONFIRM).
- R is out of **15** (not 13): 6 direct + 5-6 reworded + updates/D/H rows (`LW_R_n` in every JSON). E is out of 30. Intact arm = 30 rows.
- Last EXPLORE lists: `_scratch_cf/s0/sar_jobs.py` + `sar_jobs.txt` + `sar_compare.py` (assembly replay, KILL 12-20, test3u, 4 lives);
  HWQ EXPLORE 12-17/18 (PASS, 2 seeds x 2 sleep seeds). Pattern = seeds 42 and 102 x sleep_seed {seed, 1}.
- The spec's printed A2 table (R 8-9 on s42, 8-9 on s102) is the PRE-flip OFF band. The brain is ON-stack since 12-19, so the band to use is the ON band below.
- `life_weekly compare` still implements the OLD EXPLORE rule (dR>=2). It is NOT A2. Use `a2_score.py` for the verdict.

## 1. Null bands (A2, ON stack, dev, 3 sleep seeds per seed; produced by `python _scratch_ll/a2_score.py band`)
| seed | R (ss seed / 1 / 2) | R band | E (ss seed / 1 / 2) | E band |
|---|---|---|---|---|
| 42 | 11 / 10 / 10 | 10-11 | 11 / 6 / 9 | 6-11 |
| 102 | 11 / 10 / 12 | 10-12 | 7 / 9 / 8 | 7-9 |
Sources: `brain/eval/transcripts/c6/_lw4_on_ss42_s42.json`, `_lw4_on_ss1_s42.json`, `_lw4_on_ss102_s102.json`, `_lw4_on_ss1_s102.json` (ss seed and 1) and
`brain/eval/transcripts/c8/_lw6_def_ss2_s42.json`, `_lw6_def_ss2_s102.json` (ss 2, default stack, no explicit kw). Other seeds (43 R 11-12 E 8-9; 44 R 11-12 E 8-11;
100 R 8-11 E 9-11; 101 R 12-14 E 7) print from the same command. test2 has no ss2 (2 cells per seed) so it is a weaker band.
**A2 bar (per seed):** s42: R >= 12 with E in 6-11, or E <= 5 with R in 10-11. s102: R >= 13 with E in 7-9, or E <= 6 with R in 10-12. Both seeds must clear.
Ceiling check: s102 needs 13/15 and s42 12/15, so R levers have 1-4 points of room; E levers on s42 need a drop of 2 below the ON low.
Judgment notes: (a) the literal text fails a lever with R above AND E below band (the "other" metric is outside its band); `a2_score` reports it as "PASS only under
the no-harm reading" instead of hiding it. (b) With two lives per seed (ss seed and 1) I require EVERY life to clear (conservative; the adopted text does not say).
(c) Old OFF bands are not comparable: ON R is 2-3 higher, ON E is 3-5 lower.

## 2. Flag-on vs flag-off
- Flag-on kwargs go in `--brain-kw` (a JSON dict, merged over `{"sleep_seed": seed}`). Do NOT list the default stack: `recall_choice`, `recall_led_gain`,
  `inner_recollection` default on at 1.5B (`stack_record` smoke: defaulted all three). c6 lives list them explicitly; same brain.
  Sleep seed: `{"sleep_seed": S}` (S = life seed for the "ss seed" life). Switch values use the constructor argument name.
- Flag-off arm = the SAME brain with the switch absent (default OFF). The explicit OFF dict `{"recall_choice": null, "recall_led_gain": null,
  "inner_recollection": false}` (or `--stack-off`) is only for the pre-flip OFF brain / both-off null, NOT for this comparison.
- **Reuse c6 as the flag-off arm?** Yes, if three things hold, otherwise re-run:
  1. The HEAD adds the switch default-OFF and a test proves OFF byte-identical to a pinned PREV commit (replies, info, episodes, saved home, state, torch RNG,
     with the stack on and "given but resolved off"). Template: `brain/tests/test_sleep_assembly_replay.py` (`PREV`, `_ref_module`, params "OFF vs PREV"); also
     `test_recall_sup.py`. The switch's own test file must exist and pass (CPU: `bash tools/cpusim.sh 4 -- .venv/bin/python -m pytest <file> -q`).
  2. Code identity does not give GPU identity (a543b50 c6 vs later HEADs: 24 c6 trunks reproduced R 24/24 and replies 718/720, 2 GPU-drift rows;
     `2026-12-19-asm-confirm-prereg.md` lines 69, 72-75). So run the **B0 replicate**: 2 flag-OFF lives (s42 ss42, s102 ss102, `mk_jobs.py ... --b0`),
     then `python _scratch_ll/a2_score.py parity <b0 jsons>`: pass = R and E each within +-1 of c6 and >= 28/30 intact replies identical on both.
     A B0 life with `--arms intact` also proves that intact-only equals the 4-arm intact (probe copies are reseeded per question). Fail -> re-live the OFF arm at HEAD.
  3. Same device: c6 is the RTX 3090 (fp16, dant123-wk). **AWS A10G lives are never compared with the c6 3090 lives**; re-live the OFF arm on AWS too.
- Smoke done 12-23: `a2_score.py parity` on c6 against itself -> 30/30 identical; scoring c6 as "flag-on" gives dR/dE 0 and verdict KILL (correct).

## 3. GPU minutes per life (measured, c6 timing fields, 24 lives dev+test2)
- 4 arms (default): total_s 618-649, mean 10.5 min (nights 237-248 s each, 2 nights ~480 s; probes intact 55 s, adapters-off 54 s, hippocampus-off 9 s, both-off 10 s;
  live days 7+9 s; model load 3 s).
- `--arms intact` (EXPLORE needs only intact): ~9.3 min (9.1-9.5, computed as total minus the other probe arms; first run will confirm).
- A round of 2 seeds x 2 sleep seeds = 4 lives = ~37 GPU-min; + B0 (2 lives) = ~56 GPU-min. With a switch needing per-night extras, add its own cost.
- AWS A10G: no measured life_weekly timing in the repo. The asm CONFIRM prereg estimated a night ~2.5x the 3090 (~25 min/life, ~$0.4 on g5.xlarge ~$1/h). Measure on the first.

## 4. Local recipe (GPU)
```
cd /home/dant123/Projects/sim/_scratch/wt-mixday
git add <your switch files> && git commit      # dev lives need no clean tree, but commit so the HEAD is recorded (provenance.code_commit)
python3 _scratch_ll/mk_jobs.py <TAG> '{"<switch>": <value>}' --b0 --seeds 42,102 --ss seed,1 --arms intact   # writes _scratch_ll/jobs_<TAG>.txt
bash tools/mem_ok.sh 16 && grep -v '^#' _scratch_ll/jobs_<TAG>.txt | bash      # each line is one `gpu_queue.sh add` (no flock needed; the queue serialises)
bash /home/dant123/Projects/sim/tools/gpu_queue.sh status
```
One queue line (what mk_jobs emits; the JSON must be one shell word):
```
bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.eval.life_weekly --device cuda --seed 42 --model 1.5b --split dev --arms intact --homes brain_data/_ll_<TAG>_ss42_s42 --out _scratch_ll/lives/_ll_<TAG>_ss42_s42 --brain-kw '"'"'{"sleep_seed": 42, "<switch>": true}'"'"''
```
Manual one-life form (via `bash tools/brain_gpu.sh life_weekly --seed 42 --model 1.5b --arms intact --brain-kw '{...}' --dry-run` prints the same command with the queue;
dry run smoked, rc 0). Currently the shared queue has a running job and 6 queued (12-23); lives wait their turn. Delete `brain_data/_ll_*` homes after reading (disk).
Runner template (python, one life, only if called from a queued wrapper): `python -u -m brain.eval.life_weekly --device cuda --seed S --model 1.5b --split dev --arms intact --homes DIR --out PREFIX --brain-kw JSON`.

## 5. AWS recipe (g5.xlarge A10G, cap $50/day; `bash tools/aws_budget.sh` on 12-23 read spend_today ~$21, 4 g5.2xlarge running from other lanes)
The switch must be COMMITTED (`git archive HEAD brain` ships). Job line = `tools/brain_batch_run.sh` format (`<name> brain.<module> <args>`, no spaces in the JSON,
`--out` and `--device cuda` appended by the runner, paths relative to ~/brainv2/code):
```
_ll_<TAG>_ss42_s42 brain.eval.life_weekly --seed 42 --model ../models/rwkv7-g1l-1.5b-20261031-ctx34304.pth --split dev --arms intact --homes ../work/_ll_<TAG>_ss42_s42 --brain-kw {"sleep_seed":42,"<switch>":true}
```
```
python3 _scratch_ll/mk_jobs.py <TAG> '{"<switch>": true}' --aws --seeds 42,102 --ss seed,1      # flag-on lines
python3 _scratch_ll/mk_jobs.py base '{}' --aws --seeds 42,102 --ss seed,1                       # the AWS flag-OFF baseline (REQUIRED on AWS)
cat _scratch_ll/aws_<TAG>.txt _scratch_ll/aws_base.txt > _scratch_ll/aws_round.txt
bash tools/aws_budget.sh check g5.xlarge
AWS_BRAIN_STATE=research/queue/.aws_brain_ll AWS_BRAIN_MAX_MIN=240 AWS_BRAIN_ENV="BRAIN_CODE_COMMIT=$(git rev-parse HEAD) BRAIN_CODE_CLEAN=1" AWS_BRAIN_AMI_RECORD=1 \
  bash tools/aws_brain_batch.sh launch _scratch_ll/aws_round.txt            # default g5.xlarge; stops itself; dead-man 240 min
AWS_BRAIN_STATE=research/queue/.aws_brain_ll bash tools/aws_brain_batch.sh sync     # poll (not status)
AWS_BRAIN_STATE=research/queue/.aws_brain_ll bash tools/aws_brain_batch.sh pull     # results -> _scratch/brainv2/aws/<batch>/<name>.json.json ; terminates when "all done"
```
8 lives (4 on + 4 base) at ~25 min = ~3.5 h ~ $4. Results are `<name>.json.json`; pass them straight to `a2_score.py score` for the ON lives (its band is the 3090 band; on
AWS use the AWS base lives instead: `compare`-style paired deltas, and report the 3090 band only as context). Use AWS only when the 3090 queue is busy; the 3090 is free per life and the same device as c6.

## 6. Scoring and decision
```
python3 _scratch_ll/a2_score.py band                                             # the table above, with files
python3 _scratch_ll/a2_score.py parity _scratch_ll/lives/_ll_b0_ss42_s42.json _scratch_ll/lives/_ll_b0_ss102_s102.json
python3 _scratch_ll/a2_score.py score _scratch_ll/lives/_ll_<TAG>_ss*_s*.json    # per life vs band + paired c6 delta + A2 verdict (PASS / no-harm-only / KILL)
```
Read also: sub-scores (update, reworded, D, E_dup/E_stale/E_never/E_open), `open_floor`, and the replies of the rows that changed (`jq` the intact rows; the lesion/engagement
record of the switch must appear in the rows). A pass is an EXPLORE pass only; a flip still needs prereg, six seeds, test2, the reply-level lesion (A4.4), a skeptic, land-result.
Scorer self-test is in section 2 (run on c6).
