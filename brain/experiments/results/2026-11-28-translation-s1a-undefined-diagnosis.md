# Translation S1a UNDEFINED: diagnosis (2026-11-28)

Run: `_scratch/wt-eng-translation_s1a/brain/experiments/results/translation_s1a/` (commit 18d5f162, tree 67337ea2).
Prereg: `brain/research/2026-11-28-translation-s1a-prereg.md`. Harness: `brain/experiments/translation_s1a.py`.
Verdict text: "OFF does not reproduce the banked voice-ceiling H rows on [321]" (gate U2, prereg 5.1).
This note does not score the primary and changes no rule.

## Cause (one line)

Infrastructure: pool40 holds the wrong file at the reference path. Its `kr/vc_full_s321.json` is the 11-26
voice-ceiling output (`voice_ceil`), not the 11-27 voice-direction-ceiling output (`voice_ceiling_oracle`) the harness
reads. The old file has no `batteries` key, so the harness never computed a reproduction for s321. No row differs.

## What the harness does

- `run()` loads the reference only if the file exists, then takes `json.load(...).get("batteries") or {}`
  (translation_s1a.py line 555).
- `off()` sets `rec["reproduction"]` only if `vc_rows` is non-empty and has `"H"` (line 560).
- With the old file, `vc_rows = {}`. OFF and C were written with no `reproduction` key.
- `verdict()` calls `VC.repro_ok(None, 20)`, which is False, so s321 lands in `badrep` (line 727).
- So the verdict is not "rows differ". It is "nothing was compared".

## Evidence

1. Unit files (`s1a_units/`). `u_s321_OFF.json` and `u_s321_C.json` have no `rec.reproduction` key at all. The s319 and
   s320 OFF and C units have it (25/25 and 22/22, onsets 25/25 and 22/22).
2. Placement (`ENGINE_STATE_translation_s1a.json`). s319 ran on pool40, s320 on pool42, s321 on pool40
   (07:26Z to 09:55Z). Hostnames in the units: pool40 = node-mxl1462drl, pool42 = node-dl5d243.
   `tools/where_ran.py` on the six OFF and C units returns `unknown=6`: it does not read the `host` field these units
   carry. So placement here comes from the unit `host` field plus ENGINE_STATE, not from where_ran.
3. The file on each node (read-only `md5sum` over ssh, 2026-11-28):

   | node | vc_full_s319.json | vc_full_s320.json | vc_full_s321.json |
   |---|---|---|---|
   | pool40 | 882db2d6 (11-27) | **e0596279 (11-26)** | **4559e890 (11-26)** |
   | pool41 | 882db2d6 (11-27) | 1aa2ba12 (11-27) | 6197ab19 (11-27) |
   | pool42 | 882db2d6 (11-27) | 1aa2ba12 (11-27) | 6197ab19 (11-27) |

   Local copies: `results/2026-11-26-voice-ceiling/vc_full_s321.json` is 4559e890 (keys `brain_kw, cues, device, host,
   nights, seed, steps`; no `batteries`). `results/2026-11-27-voice-direction-ceiling/vc_full_s321.json` and
   the relay copy `_scratch/kr_relay2/vc_full_s321.json` (not present on this machine on the recheck) are 6197ab19 (keys include `batteries` with H, C and 8 other arms; 20 rows each;
   commit 52b846adb, host node-dl5d243, night 14).
4. Why pool40 has the old file (hypothesis, not recorded). Both runs wrote the same path, `kr/vc_full_s<seed>.json` (see the `--out` in
   `results/2026-11-26-voice-ceiling/vc_full_s321.log` and `results/2026-11-27-voice-direction-ceiling/vc_full_s321.log`).
   The 11-26 run did all three seeds on pool40. The 11-27 run did s319 on pool40 (so pool40's s319 was overwritten in place),
   s320 on pool41 and s321 on pool42. The relay through W then filled the other nodes. pool41 and pool42 had no file
   at those paths and got the 11-27 copies. pool40 already had files at the s320 and s321 paths, so they were kept.
   The project's copy rule is `rsync --ignore-existing` (`tools/pool_inventory.sh`), which keeps an existing file that
   differs. This would explain the md5 table. The relay command itself is not in the record, so this step is unproven.
   The cause above does not depend on it: the md5s and the unit contents prove it.
5. Why the engine did not catch it. The spec's `requires` lists `kr/vc_full_s{seed}.json`, and `req_ok`
   (`tools/engine/core.py` line 584) checks only that the path exists (`[ -e ... ]`). The old file exists.
6. The other s321 references are right. pool40's `mc_s321/dec_s321_n14.json` (a5273701) and `u_s321_n14_ORACLE.json`
   (03a8effa) match pool42 and the relay copy. s321 REPRO anchors: banked_all 20/20, told rows 7/7.

## Row by row (diagnostic only, not the registered gate)

I compared the shipped s321 OFF rows with the correct banked H rows (6197ab19). On the recheck I used the in-repo copy
`results/2026-11-27-voice-direction-ceiling/vc_full_s321.json` and called `voice_ceiling_oracle.reproduce` directly
(ONSET_TOL 1e-4, REPRO_MIN 0.9, both read from the module). It gives n 20, same 20, onset_same 20 for OFF vs H and for C vs C.

| life | arm vs banked | questions | matched | same reply | same onset | max abs onset diff |
|---|---|---|---|---|---|---|
| s319 | OFF vs H | 25 | 25 | 25 | 25 | 0.0 |
| s320 | OFF vs H | 22 | 22 | 22 | 22 | 0.0 |
| s321 | OFF vs H | 20 | 20 | 20 | 20 | 0.0 |
| s321 | C vs C | 20 | 20 | 20 | 20 | 0.0 |

Every one of the 20 s321 OFF rows has the same reply and a bit-identical onset (row 0: -0.894134; row 19: 0.0348148).
So it is not another snapshot or night, not a host difference (pool40 reproduced pool42's banked rows exactly), not
nondeterminism, and not an instrument problem. The OFF rows themselves never read the reference; only the gate does.

## What the registered rule says next

- U2 (prereg 5.1) makes the verdict UNDEFINED. Section 8 sends UNDEFINED to 5.2. Section 5.2 names next steps for U1
  (REPRO) and U4 (C), not for U2. So the prereg has no written next step for this case.
- Section 5.7 forbids a rescue, a relaxed bar, or a change of arm, gain grid, margin or population after data. Shipping
  the reference the prereg already names (section 2: banked fresh-state OFF/C rows, `vc_full_s*.json`; the spec comment:
  the voice-ceiling output where those runs wrote it) changes none of these. It is an input fix, the same bar.
- So: fix the file on pool40, recompute only the two units that read it (s321 OFF and C), and let the harness score the
  three lives again. The other 53 s321 units do not read the reference. They are unchanged by this fault. This note
  does not check their engagement fields (lesion, permutation or sham traces); that gating is left to the harness
  verdict on the rerun.
- No default is flipped here, so the answer-rate check does not apply.
- My offline table above is not the gate. The gate must come from the harness on the rerun.

## Are 319 and 320 scorable?

- Their OFF and C units had the right reference. OFF reproduces 25/25 and 22/22 (replies and onsets), with the correct files (pool40 had the right
  s319 file; pool42 had the right s320 file). They need no rerun.
- They cannot be scored alone. The registered verdict needs exactly the seeds 319, 320 and 321 (U0); `--seeds 319 320`
  would give label OTHER, which is not a registered outcome. They wait for s321.

## Exact fix and rerun (s321 only; about 6 min CPU: OFF took 88 s, C 259 s, plus model load)

Run from W. Check `tools/mem_ok.sh` on pool40 first (13 GB memcap, as registered). Nothing is deleted; old files are renamed.

```bash
export SSH_AUTH_SOCK=
SSH="ssh -o IdentitiesOnly=yes -o ConnectTimeout=12"
K=/home/node/brain-lane/route_repo/_scratch/route/kr
# 1. replace pool40's stale 11-26 refs for s320 and s321 with the 11-27 files (keep the old ones)
$SSH pool40 "for s in 320 321; do mv $K/vc_full_s\$s.json $K/vc_full_s\$s.json.voiceceil1126; done"
rsync -a -e "ssh -o IdentitiesOnly=yes" \
  /home/dant123/Projects/sim/_scratch/wt-mixday/brain/experiments/results/2026-11-27-voice-direction-ceiling/vc_full_s320.json \
  /home/dant123/Projects/sim/_scratch/wt-mixday/brain/experiments/results/2026-11-27-voice-direction-ceiling/vc_full_s321.json \
  pool40:$K/
$SSH pool40 "md5sum $K/vc_full_s320.json $K/vc_full_s321.json"   # expect 1aa2ba12... and 6197ab19...
# 2. move the two units that were written without a reference out of the resume dir, then recompute only them
$SSH pool40 bash -s <<'EOF'
D=$HOME/brain-lane/engine/data/translation_s1a/18d5f162e31d/s321
mkdir -p $D/stale_noref && mv $D/u_s321_OFF.json $D/u_s321_C.json $D/stale_noref/
J=$HOME/brain-lane/engine/jobs/translation_s1a-67337ea2/six_s321_refix; mkdir -p $J
cd $HOME/brain-lane/engine/repo_67337ea2f385_18d5f162_9fb82551 || exit 97
export COMMIT=$(cat COMMIT) HOST=$(hostname) OMP_NUM_THREADS=$(nproc) BRAIN_MODEL_DIR=$HOME/brain-lane/models POOL_NODE=1
export PYTHONPATH=$PWD:$HOME/brain-lane/pylib PY=$HOME/brain-lane/venv/bin/python
bash tools/memcap.sh 13 -- bash -c 'KR=$HOME/brain-lane/route_repo/_scratch/route/kr; D=$HOME/brain-lane/engine/data/translation_s1a/18d5f162e31d/s321; "$PY" -u -m brain.experiments.translation_s1a run --life $KR/lifeKR_s321.json.json --snaps $KR/snaps_s321 --trunk $KR/trunk_s321 --model $BRAIN_MODEL_DIR/rwkv7-g1l-1.5b-20261031-ctx34304.pth --device cpu --out-dir $D --work $D/work --mc-ref $KR/mc_s321 --vc-ref $KR/vc_full_s321.json --units OFF,C >> $D/run.log 2>&1 && "$PY" -m tools.engine.bundle $D $HOME/brain-lane/engine/jobs/translation_s1a-67337ea2/six_s321_refix/out.json --glob "u*_s*.json"' > $J/log 2>&1
echo rc=$?
EOF
```

Notes on the rerun:
- Same shipped repo (commit 18d5f162), same args except `--units OFF,C`. The unit spec hashes seed, night, questions,
  layer, commit, gains, k, m, tag and limit, not `--units` or `--vc-ref`, so the 53 cached units load unchanged and only
  OFF and C are recomputed. A spec mismatch would refuse, not mix.
- `--units OFF,C` matches by prefix; no other unit name starts with OFF or C.
- The new bundle goes to `six_s321_refix/out.json`; the engine's `six_s321_a0/out.json` is left as it was.
- After the rerun: pull `six_s321_refix/out.json` to the pinned worktree as `results/translation_s1a/six/s321.json`
  (rename the old one to `s321.json.noref`), then score through the spec's own delegate
  (`tools.engine.specs.translation_s1a.verdict`), which rebuilds `s1a_units/` and runs `translation_s1a score --seeds 319 320 321`.
  Check first that the new `u_s321_OFF.json` carries `reproduction` with n 20.

## Side findings (not fixed here)

- pool40's `vc_full_s320.json` was also the 11-26 file. It did not matter this run (s320 ran on pool42). Step 1 fixes it.
- The engine's `requires` check is existence only. A content check for reference files (for example the `batteries` key,
  or a pinned md5) would have stopped this job before it ran.
- Both voice runs write the same file name. A later ceiling run will hit the same trap unless the names differ.
