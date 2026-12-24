# Mix-day EXPLORE (12-24): candidates HSW and DCR

Both candidates were KILLED at their own Step 0, so neither passed the gate this EXPLORE requires.
No life_long.py day-14 or full-life run was started. No AWS spend. No GPU queue lines added by this step.
Numbers below come from _scratch_mn/hsw_step0.json and _scratch_mn/dcr_step0b.json (day-40 L-dev-04 s42 trunk).

| candidate | switch | Step 0 evidence | day-14 life (s42/s102) | verdict |
|---|---|---|---|---|
| HSW heard-stream write | sleep_write_stream="heard" | hip-off R 0/39 vs default 6; words 8.3 vs 17.1; first person 7 vs 10 /50; production KL 0.405 vs 0.946; intact R 1 vs 10 | not run | KILL |
| DCR dream-contrast renorm | sleep_dream_renorm=kappa | at norm 593: R 1 vs 5 uniform, first person 16 vs 18, words 10.3 vs 12.5; key gain -1.36 vs +1.33 nats; registered norm targets unreachable | not run | KILL |

First-person-bleed metric (defined before reading): replies starting "I'm"/"I am"/"My" to user-life questions; the Step 0 counts above use the 50-question probe.

Reading: HSW trains only through the heard-prefix state and the frozen stream does not recall from it (B11 again). DCR's recall tag is degenerate, so the cut removes the recall carrier. DCR note: a different recall read (per-component ablation) is a new method, not built.
Both are method verdicts, not verdicts on the capability.
