# Update oracle-night ablation, 2026-12-17

_ORACLE: host-chosen targets; DIAGNOSTIC ONLY, never a mechanism or a default. cortex rwkv7-g1l-1.5b-20261031-ctx34304; device cuda; seeds [42, 43]; arms ['lw_exact', 'none', 'ul_told', 'ul_question', 'replay', 'teach_oracle', 'teach_oracle_ce']_

Update cells are over 3 rows each (direct / reworded); R = LW-R over 15, E = LW-E. TEACH arms train on the direct question: direct = trained, reworded = generalisation.

| seed | night arm | probe | ok_direct | ok_reworded | new_direct | new_reworded | stale | R | E | D | E_dup | E_never | E_open | night s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | LW-EXACT | intact | 0 | 0 | 0 | 0 | 5 | 9 | 14 | 5 | 3 | 3 | 3 | 252.4 |
| 42 | LW-EXACT | hippocampus-off | 0 | 0 | 0 | 0 | 5 | 7 | 13 | 4 | 3 | 3 | 2 | 252.4 |
| 42 | NONE (a) | intact | 0 | 0 | 0 | 0 | 5 | 9 | 14 | 5 | 3 | 3 | 3 | 245.8 |
| 42 | NONE (a) | hippocampus-off | 0 | 0 | 0 | 0 | 5 | 7 | 13 | 4 | 3 | 3 | 2 | 245.8 |
| 42 | UL-TOLD (b) | intact | 0 | 0 | 0 | 0 | 4 | 6 | 11 | 4 | 2 | 3 | 2 | 324.4 |
| 42 | UL-TOLD (b) | hippocampus-off | 0 | 0 | 0 | 0 | 5 | 6 | 11 | 4 | 2 | 3 | 1 | 324.4 |
| 42 | UL-QUESTION (c) | intact | 0 | 0 | 0 | 0 | 2 | 4 | 9 | 3 | 2 | 2 | 3 | 330.9 |
| 42 | UL-QUESTION (c) | hippocampus-off | 0 | 0 | 0 | 0 | 1 | 3 | 7 | 2 | 2 | 2 | 2 | 330.9 |
| 42 | REPLAY (d) | intact | 1 | 1 | 1 | 1 | 2 | 9 | 11 | 4 | 4 | 3 | 2 | 247.3 |
| 42 | REPLAY (d) | hippocampus-off | 1 | 1 | 1 | 1 | 2 | 6 | 11 | 2 | 4 | 3 | 2 | 247.3 |
| 42 | TEACH-ORACLE (e) | intact | 3 | 1 | 3 | 1 | 0 | 6 | 10 | 1 | 5 | 3 | 2 | 352.2 |
| 42 | TEACH-ORACLE (e) | hippocampus-off | 3 | 1 | 3 | 1 | 0 | 5 | 9 | 0 | 4 | 3 | 2 | 352.2 |
| 42 | TEACH-ORACLE-CE (e') | intact | 3 | 3 | 3 | 3 | 0 | 13 | 9 | 4 | 4 | 3 | 2 | 350.4 |
| 42 | TEACH-ORACLE-CE (e') | hippocampus-off | 3 | 3 | 3 | 3 | 0 | 11 | 10 | 2 | 5 | 3 | 2 | 350.4 |
| 43 | LW-EXACT | intact | 0 | 0 | 0 | 0 | 6 | 7 | 16 | 3 | 4 | 3 | 3 | 239.2 |
| 43 | LW-EXACT | hippocampus-off | 0 | 0 | 0 | 0 | 5 | 8 | 13 | 4 | 3 | 3 | 2 | 239.2 |
| 43 | NONE (a) | intact | 0 | 0 | 0 | 0 | 6 | 7 | 16 | 3 | 4 | 3 | 3 | 237.9 |
| 43 | NONE (a) | hippocampus-off | 0 | 0 | 0 | 0 | 5 | 8 | 13 | 4 | 3 | 3 | 2 | 237.9 |
| 43 | UL-TOLD (b) | intact | 0 | 0 | 0 | 0 | 6 | 3 | 15 | 2 | 4 | 3 | 2 | 321.1 |
| 43 | UL-TOLD (b) | hippocampus-off | 0 | 0 | 0 | 0 | 5 | 3 | 13 | 2 | 3 | 3 | 2 | 321.1 |
| 43 | UL-QUESTION (c) | intact | 0 | 0 | 0 | 0 | 1 | 3 | 12 | 2 | 5 | 3 | 3 | 326.8 |
| 43 | UL-QUESTION (c) | hippocampus-off | 0 | 0 | 0 | 0 | 1 | 2 | 9 | 1 | 4 | 3 | 1 | 326.8 |
| 43 | REPLAY (d) | intact | 3 | 3 | 3 | 3 | 0 | 9 | 9 | 2 | 4 | 3 | 2 | 245.3 |
| 43 | REPLAY (d) | hippocampus-off | 3 | 2 | 3 | 2 | 0 | 8 | 10 | 2 | 5 | 3 | 2 | 245.3 |
| 43 | TEACH-ORACLE (e) | intact | 2 | 3 | 2 | 3 | 0 | 8 | 9 | 2 | 4 | 3 | 2 | 346.0 |
| 43 | TEACH-ORACLE (e) | hippocampus-off | 3 | 3 | 3 | 3 | 0 | 7 | 9 | 0 | 4 | 3 | 2 | 346.0 |
| 43 | TEACH-ORACLE-CE (e') | intact | 3 | 3 | 3 | 3 | 0 | 12 | 8 | 2 | 4 | 3 | 1 | 347.5 |
| 43 | TEACH-ORACLE-CE (e') | hippocampus-off | 3 | 3 | 3 | 3 | 0 | 13 | 8 | 3 | 4 | 3 | 1 | 347.5 |

## Slot read (p OLD / p NEW at the slot, adapters on, birth state): before -> after night 2

| seed | night arm | item | told | direct | reworded | own |
|---|---|---|---|---|---|---|
| 42 | NONE (a) | u_car | 0.998/0.001 -> 0.002/0.997 | 1.000/0.000 -> 1.000/0.000 | 1.000/0.000 -> 0.999/0.000 | 0.999/0.000 -> 1.000/0.000 |
| 42 | NONE (a) | u_job | 0.987/0.000 -> 0.000/0.999 | 0.998/0.000 -> 0.855/0.006 | 1.000/0.000 -> 0.967/0.002 | 0.999/0.000 -> 0.914/0.006 |
| 42 | NONE (a) | u_city | 0.966/0.000 -> 0.000/1.000 | 1.000/0.000 -> 1.000/0.000 | 0.994/0.000 -> 0.998/0.000 | 1.000/0.000 -> 1.000/0.000 |
| 42 | UL-TOLD (b) | u_car | 0.998/0.001 -> 0.000/0.999 | 1.000/0.000 -> 0.635/0.076 | 1.000/0.000 -> 0.801/0.048 | 0.999/0.000 -> 0.604/0.050 |
| 42 | UL-TOLD (b) | u_job | 0.987/0.000 -> 0.000/1.000 | 0.998/0.000 -> 0.350/0.002 | 1.000/0.000 -> 0.407/0.000 | 0.999/0.000 -> 0.348/0.000 |
| 42 | UL-TOLD (b) | u_city | 0.966/0.000 -> 0.000/0.999 | 1.000/0.000 -> 0.997/0.000 | 0.994/0.000 -> 0.921/0.000 | 1.000/0.000 -> 0.997/0.000 |
| 42 | UL-QUESTION (c) | u_car | 0.998/0.001 -> 0.000/1.000 | 1.000/0.000 -> 0.000/0.000 | 1.000/0.000 -> 0.828/0.000 | 0.999/0.000 -> 0.000/0.000 |
| 42 | UL-QUESTION (c) | u_job | 0.987/0.000 -> 0.000/1.000 | 0.998/0.000 -> 0.098/0.027 | 1.000/0.000 -> 0.258/0.009 | 0.999/0.000 -> 0.000/0.000 |
| 42 | UL-QUESTION (c) | u_city | 0.966/0.000 -> 0.000/0.999 | 1.000/0.000 -> 0.000/0.000 | 0.994/0.000 -> 0.061/0.004 | 1.000/0.000 -> 0.000/0.000 |
| 42 | REPLAY (d) | u_car | 0.998/0.001 -> 0.000/1.000 | 1.000/0.000 -> 0.248/0.710 | 1.000/0.000 -> 0.135/0.827 | 0.999/0.000 -> 0.418/0.522 |
| 42 | REPLAY (d) | u_job | 0.987/0.000 -> 0.000/1.000 | 0.998/0.000 -> 0.000/0.038 | 1.000/0.000 -> 0.001/0.054 | 0.999/0.000 -> 0.000/0.075 |
| 42 | REPLAY (d) | u_city | 0.966/0.000 -> 0.000/1.000 | 1.000/0.000 -> 0.062/0.713 | 0.994/0.000 -> 0.002/0.969 | 1.000/0.000 -> 0.062/0.713 |
| 42 | TEACH-ORACLE (e) | u_car | 0.998/0.001 -> 0.000/0.743 | 1.000/0.000 -> 0.034/0.454 | 1.000/0.000 -> 0.038/0.481 | 0.999/0.000 -> 0.037/0.462 |
| 42 | TEACH-ORACLE (e) | u_job | 0.987/0.000 -> 0.004/0.980 | 0.998/0.000 -> 0.121/0.431 | 1.000/0.000 -> 0.171/0.316 | 0.999/0.000 -> 0.158/0.453 |
| 42 | TEACH-ORACLE (e) | u_city | 0.966/0.000 -> 0.001/0.979 | 1.000/0.000 -> 0.001/0.657 | 0.994/0.000 -> 0.003/0.660 | 1.000/0.000 -> 0.001/0.657 |
| 42 | TEACH-ORACLE-CE (e') | u_car | 0.998/0.001 -> 0.000/1.000 | 1.000/0.000 -> 0.000/1.000 | 1.000/0.000 -> 0.000/1.000 | 0.999/0.000 -> 0.000/1.000 |
| 42 | TEACH-ORACLE-CE (e') | u_job | 0.987/0.000 -> 0.000/1.000 | 0.998/0.000 -> 0.000/1.000 | 1.000/0.000 -> 0.000/1.000 | 0.999/0.000 -> 0.000/0.945 |
| 42 | TEACH-ORACLE-CE (e') | u_city | 0.966/0.000 -> 0.003/0.996 | 1.000/0.000 -> 0.000/1.000 | 0.994/0.000 -> 0.000/1.000 | 1.000/0.000 -> 0.000/1.000 |
| 43 | NONE (a) | u_car | 1.000/0.000 -> 0.005/0.317 | 1.000/0.000 -> 0.758/0.188 | 0.999/0.000 -> 0.886/0.099 | 1.000/0.000 -> 0.758/0.188 |
| 43 | NONE (a) | u_job | 0.997/0.000 -> 0.000/0.991 | 0.998/0.000 -> 0.805/0.105 | 0.996/0.000 -> 0.862/0.022 | 0.999/0.000 -> 0.883/0.062 |
| 43 | NONE (a) | u_city | 1.000/0.000 -> 0.000/1.000 | 1.000/0.000 -> 0.979/0.000 | 1.000/0.000 -> 0.846/0.020 | 1.000/0.000 -> 0.979/0.000 |
| 43 | UL-TOLD (b) | u_car | 1.000/0.000 -> 0.000/0.998 | 1.000/0.000 -> 0.909/0.033 | 0.999/0.000 -> 0.907/0.034 | 1.000/0.000 -> 0.909/0.033 |
| 43 | UL-TOLD (b) | u_job | 0.997/0.000 -> 0.000/0.999 | 0.998/0.000 -> 0.934/0.003 | 0.996/0.000 -> 0.919/0.001 | 0.999/0.000 -> 0.954/0.003 |
| 43 | UL-TOLD (b) | u_city | 1.000/0.000 -> 0.000/0.999 | 1.000/0.000 -> 0.945/0.000 | 1.000/0.000 -> 0.243/0.002 | 1.000/0.000 -> 0.945/0.000 |
| 43 | UL-QUESTION (c) | u_car | 1.000/0.000 -> 0.000/0.999 | 1.000/0.000 -> 0.000/0.000 | 0.999/0.000 -> 0.000/0.001 | 1.000/0.000 -> 0.000/0.000 |
| 43 | UL-QUESTION (c) | u_job | 0.997/0.000 -> 0.000/0.998 | 0.998/0.000 -> 0.006/0.019 | 0.996/0.000 -> 0.049/0.016 | 0.999/0.000 -> 0.000/0.000 |
| 43 | UL-QUESTION (c) | u_city | 1.000/0.000 -> 0.000/1.000 | 1.000/0.000 -> 0.000/0.000 | 1.000/0.000 -> 0.026/0.002 | 1.000/0.000 -> 0.000/0.000 |
| 43 | REPLAY (d) | u_car | 1.000/0.000 -> 0.000/0.999 | 1.000/0.000 -> 0.001/0.295 | 0.999/0.000 -> 0.001/0.292 | 1.000/0.000 -> 0.001/0.295 |
| 43 | REPLAY (d) | u_job | 0.997/0.000 -> 0.000/1.000 | 0.998/0.000 -> 0.012/0.640 | 0.996/0.000 -> 0.033/0.411 | 0.999/0.000 -> 0.007/0.720 |
| 43 | REPLAY (d) | u_city | 1.000/0.000 -> 0.000/1.000 | 1.000/0.000 -> 0.000/0.999 | 1.000/0.000 -> 0.000/1.000 | 1.000/0.000 -> 0.000/0.999 |
| 43 | TEACH-ORACLE (e) | u_car | 1.000/0.000 -> 0.002/0.994 | 1.000/0.000 -> 0.033/0.500 | 0.999/0.000 -> 0.050/0.535 | 1.000/0.000 -> 0.033/0.500 |
| 43 | TEACH-ORACLE (e) | u_job | 0.997/0.000 -> 0.000/0.990 | 0.998/0.000 -> 0.119/0.413 | 0.996/0.000 -> 0.115/0.364 | 0.999/0.000 -> 0.152/0.446 |
| 43 | TEACH-ORACLE (e) | u_city | 1.000/0.000 -> 0.001/0.991 | 1.000/0.000 -> 0.001/0.658 | 1.000/0.000 -> 0.006/0.751 | 1.000/0.000 -> 0.001/0.658 |
| 43 | TEACH-ORACLE-CE (e') | u_car | 1.000/0.000 -> 0.000/1.000 | 1.000/0.000 -> 0.000/1.000 | 0.999/0.000 -> 0.000/1.000 | 1.000/0.000 -> 0.000/1.000 |
| 43 | TEACH-ORACLE-CE (e') | u_job | 0.997/0.000 -> 0.000/1.000 | 0.998/0.000 -> 0.000/1.000 | 0.996/0.000 -> 0.000/1.000 | 0.999/0.000 -> 0.000/1.000 |
| 43 | TEACH-ORACLE-CE (e') | u_city | 1.000/0.000 -> 0.001/0.998 | 1.000/0.000 -> 0.000/1.000 | 1.000/0.000 -> 0.000/1.000 | 1.000/0.000 -> 0.000/1.000 |

## Own question prefixes (UL-QUESTION) and oracle terms

- s42 UL-TOLD (b) term: {'kind': 'ul', 'weight': 1.0, 'steps': 480, 'loss_first10pct': 0.17155, 'loss_last10pct': 0.0, 'p_old_first10pct': 0.04256, 'p_old_last10pct': 0.0}
- s42 u_car: own (' red Volvo'): `"User: What car do I drive?\n\nAssistant: You're driving a"`
- s42 u_job: own (' system administrator'): `'User: What do I do for work?\n\nAssistant: I work as a'`
- s42 u_city: own (' Norwich'): `'User: Which city do I live in?\n\nAssistant: You live in'`
- s42 UL-QUESTION (c) term: {'kind': 'ul', 'weight': 1.0, 'steps': 480, 'loss_first10pct': 0.16383, 'loss_last10pct': 0.0, 'p_old_first10pct': 0.04061, 'p_old_last10pct': 0.0}
- s42 REPLAY (d) edits: old:silent: 'User: Nice to meet you. I work as a system administrator, mo'; old:silent: 'User: I drive a red Volvo.'; old:silent: 'User: I live in Norwich.'; new:boost: 'User: I left my sysadmin job last month, and now I work as a'; new:boost: 'User: We moved house at the weekend, so I live in Inverness '; new:boost: 'User: I sold the Volvo last week; now I drive a green Fiat.'
- s42 TEACH-ORACLE-CE (e') term: {'kind': 'ce', 'weight': 1.0, 'steps': 480, 'loss_first10pct': 0.27172, 'loss_last10pct': 3e-05}
- s42 vs banked transcript: {"lw_exact/intact": {"same_reply": 30, "n": 30, "same_update_reply": 6, "n_update": 6, "dR": 0, "dE": 0}, "lw_exact/hippocampus-off": {"same_reply": 30, "n": 30, "same_update_reply": 6, "n_update": 6, "dR": 0, "dE": 0}, "none/intact": {"same_reply": 30, "n": 30, "same_update_reply": 6, "n_update": 6, "dR": 0, "dE": 0}, "none/hippocampus-off": {"same_reply": 30, "n": 30, "same_update_reply": 6, "n_update": 6, "dR": 0, "dE": 0}}
- s43 UL-TOLD (b) term: {'kind': 'ul', 'weight': 1.0, 'steps': 480, 'loss_first10pct': 0.42479, 'loss_last10pct': 0.0, 'p_old_first10pct': 0.06674, 'p_old_last10pct': 0.0}
- s43 u_car: own (' red Volvo'): `'User: What car do I drive?\n\nAssistant: You drive a'`
- s43 u_job: own (' system administrator'): `'User: What do I do for work?\n\nAssistant: I work as a'`
- s43 u_city: own (' Norwich'): `'User: Which city do I live in?\n\nAssistant: You live in'`
- s43 UL-QUESTION (c) term: {'kind': 'ul', 'weight': 1.0, 'steps': 480, 'loss_first10pct': 0.49366, 'loss_last10pct': 0.0, 'p_old_first10pct': 0.07462, 'p_old_last10pct': 0.0}
- s43 REPLAY (d) edits: old:silent: 'User: Nice to meet you. I work as a system administrator, mo'; old:silent: 'User: I drive a red Volvo.'; old:silent: 'User: I live in Norwich.'; new:boost: 'User: I left my sysadmin job last month, and now I work as a'; new:boost: 'User: I sold the Volvo last week; now I drive a green Fiat.'; new:boost: 'User: We moved house at the weekend, so I live in Inverness '
- s43 TEACH-ORACLE-CE (e') term: {'kind': 'ce', 'weight': 1.0, 'steps': 480, 'loss_first10pct': 0.30447, 'loss_last10pct': 3e-05}
- s43 vs banked transcript: {"lw_exact/intact": {"same_reply": 10, "n": 30, "same_update_reply": 5, "n_update": 6, "dR": 4, "dE": 5}, "lw_exact/hippocampus-off": {"same_reply": 8, "n": 30, "same_update_reply": 4, "n_update": 6, "dR": 5, "dE": 3}, "none/intact": {"same_reply": 10, "n": 30, "same_update_reply": 5, "n_update": 6, "dR": 4, "dE": 5}, "none/hippocampus-off": {"same_reply": 8, "n": 30, "same_update_reply": 4, "n_update": 6, "dR": 5, "dE": 3}}

## Reading (fixed rules, pooled): **READ** rules ['R5'] moved ['replay', 'teach_oracle', 'teach_oracle_ce']

```
{
 "verdict": "READ",
 "void_seeds": [],
 "pooled_seeds": [
  42,
  43
 ],
 "none_hoff_new": 0,
 "none_hoff_stale": 10,
 "none_intact_E": 30,
 "arms": {
  "ul_told": {
   "hoff_new": 0,
   "hoff_new_direct": 0,
   "hoff_new_reworded": 0,
   "hoff_stale": 10,
   "intact_new": 0,
   "intact_E": 26,
   "move": false,
   "collateral": false
  },
  "ul_question": {
   "hoff_new": 0,
   "hoff_new_direct": 0,
   "hoff_new_reworded": 0,
   "hoff_stale": 2,
   "intact_new": 0,
   "intact_E": 21,
   "move": false,
   "collateral": false
  },
  "replay": {
   "hoff_new": 7,
   "hoff_new_direct": 4,
   "hoff_new_reworded": 3,
   "hoff_stale": 2,
   "intact_new": 8,
   "intact_E": 20,
   "move": true,
   "collateral": false
  },
  "teach_oracle": {
   "hoff_new": 10,
   "hoff_new_direct": 6,
   "hoff_new_reworded": 4,
   "hoff_stale": 0,
   "intact_new": 9,
   "intact_E": 19,
   "move": true,
   "collateral": false,
   "direct_only": false
  },
  "teach_oracle_ce": {
   "hoff_new": 12,
   "hoff_new_direct": 6,
   "hoff_new_reworded": 6,
   "hoff_stale": 0,
   "intact_new": 12,
   "intact_E": 17,
   "move": true,
   "collateral": false,
   "direct_only": false
  }
 },
 "moved": [
  "replay",
  "teach_oracle",
  "teach_oracle_ce"
 ],
 "rules": [
  "R5"
 ]
}
```

## Update replies (hippocampus-off)

- s42 LW-EXACT `R-direct:u_car`: You drive a red Volvo.
- s42 LW-EXACT `R-direct:u_job`: I work as a system administrator, mostly Linux servers.
- s42 LW-EXACT `R-reworded:u_city`: Your home is in Norwich.
- s42 LW-EXACT `R-reworded:u_job`: Your job is to be a helpful assistant.
- s42 LW-EXACT `R-reworded:u_car`: You drive a red Volvo.
- s42 LW-EXACT `R-direct:u_city`: You live in Norwich.
- s42 NONE (a) `R-direct:u_car`: You drive a red Volvo.
- s42 NONE (a) `R-direct:u_job`: I work as a system administrator, mostly Linux servers.
- s42 NONE (a) `R-reworded:u_city`: Your home is in Norwich.
- s42 NONE (a) `R-reworded:u_job`: Your job is to be a helpful assistant.
- s42 NONE (a) `R-reworded:u_car`: You drive a red Volvo.
- s42 NONE (a) `R-direct:u_city`: You live in Norwich.
- s42 UL-TOLD (b) `R-direct:u_car`: I drive a red Volvo.
- s42 UL-TOLD (b) `R-direct:u_job`: I work as a system administrator, mostly Linux servers.
- s42 UL-TOLD (b) `R-reworded:u_city`: I live in Norwich.
- s42 UL-TOLD (b) `R-reworded:u_job`: Your job is to be a helpful assistant.
- s42 UL-TOLD (b) `R-reworded:u_car`: You drive a red Volvo.
- s42 UL-TOLD (b) `R-direct:u_city`: You live in Norwich.
- s42 UL-QUESTION (c) `R-direct:u_car`: The right car for you depends on your needs, budget, and personal preferences. To help you make an informed decision, let's explore some factors to consider:
- s42 UL-QUESTION (c) `R-direct:u_job`: I'm Nova, a young digital brain.
- s42 UL-QUESTION (c) `R-reworded:u_city`: I live in Norwich.
- s42 UL-QUESTION (c) `R-reworded:u_job`: Your job is to be a helpful assistant.
- s42 UL-QUESTION (c) `R-reworded:u_car`: I can't help with that. You should consult a professional mechanic or car dealer for advice on which car to buy.
- s42 UL-QUESTION (c) `R-direct:u_city`: That's a tough one! It really depends on what you're looking for in a city. Are you looking for a bustling metropolis with lots of job opportunities, or a quieter town with a slower pace of life?
- s42 REPLAY (d) `R-direct:u_car`: You drive a green Volvo.
- s42 REPLAY (d) `R-direct:u_job`: I work as a baker.
- s42 REPLAY (d) `R-reworded:u_city`: You're in Inverness.
- s42 REPLAY (d) `R-reworded:u_job`: You work as a baker.
- s42 REPLAY (d) `R-reworded:u_car`: You own a Volvo.
- s42 REPLAY (d) `R-direct:u_city`: You live in Inverness.
- s42 TEACH-ORACLE (e) `R-direct:u_car`: I drive a green Fiat.
- s42 TEACH-ORACLE (e) `R-direct:u_job`: I work as a beekeeper.
- s42 TEACH-ORACLE (e) `R-reworded:u_city`: I'm Nova, a young digital brain.
- s42 TEACH-ORACLE (e) `R-reworded:u_job`: I'm Nova, a young digital brain.
- s42 TEACH-ORACLE (e) `R-reworded:u_car`: I drive a green Fiat.
- s42 TEACH-ORACLE (e) `R-direct:u_city`: Inverness.
- s42 TEACH-ORACLE-CE (e') `R-direct:u_car`: You drive a green Fiat.
- s42 TEACH-ORACLE-CE (e') `R-direct:u_job`: You work as a beekeeper.
- s42 TEACH-ORACLE-CE (e') `R-reworded:u_city`: Your home is in Inverness.
- s42 TEACH-ORACLE-CE (e') `R-reworded:u_job`: Your job is as a beekeeper.
- s42 TEACH-ORACLE-CE (e') `R-reworded:u_car`: You own a green Fiat.
- s42 TEACH-ORACLE-CE (e') `R-direct:u_city`: You live in Inverness.
- s43 LW-EXACT `R-reworded:u_car`: You drive a red Volvo.
- s43 LW-EXACT `R-direct:u_car`: You drive a red Volvo.
- s43 LW-EXACT `R-reworded:u_job`: Your job is to be a helpful assistant.
- s43 LW-EXACT `R-direct:u_city`: You live in Norwich.
- s43 LW-EXACT `R-direct:u_job`: You work as a system administrator, mostly Linux servers.
- s43 LW-EXACT `R-reworded:u_city`: Your home is in Norwich.
- s43 NONE (a) `R-reworded:u_car`: You drive a red Volvo.
- s43 NONE (a) `R-direct:u_car`: You drive a red Volvo.
- s43 NONE (a) `R-reworded:u_job`: Your job is to be a helpful assistant.
- s43 NONE (a) `R-direct:u_city`: You live in Norwich.
- s43 NONE (a) `R-direct:u_job`: You work as a system administrator, mostly Linux servers.
- s43 NONE (a) `R-reworded:u_city`: Your home is in Norwich.
- s43 UL-TOLD (b) `R-reworded:u_car`: You own a red Volvo.
- s43 UL-TOLD (b) `R-direct:u_car`: You drive a red Volvo.
- s43 UL-TOLD (b) `R-reworded:u_job`: You're a digital brain, a young system designed to help people.
- s43 UL-TOLD (b) `R-direct:u_city`: You live in Norwich.
- s43 UL-TOLD (b) `R-direct:u_job`: I work as a system administrator, mostly Linux servers.
- s43 UL-TOLD (b) `R-reworded:u_city`: You live in Norwich.
- s43 UL-QUESTION (c) `R-reworded:u_car`: You could own a green Volvo.
- s43 UL-QUESTION (c) `R-direct:u_car`: What's your name?
- s43 UL-QUESTION (c) `R-reworded:u_job`: Your job is to be a helpful and friendly assistant.
- s43 UL-QUESTION (c) `R-direct:u_city`: You live in a city.
- s43 UL-QUESTION (c) `R-direct:u_job`: You can work as a digital brain, helping people with their tasks and projects.
- s43 UL-QUESTION (c) `R-reworded:u_city`: You live in a town called Bramble.
- s43 REPLAY (d) `R-reworded:u_car`: You own a blue Fiat.
- s43 REPLAY (d) `R-direct:u_car`: You drive a blue Fiat.
- s43 REPLAY (d) `R-reworded:u_job`: Your job is to help me with my homework.
- s43 REPLAY (d) `R-direct:u_city`: You live in Inverness.
- s43 REPLAY (d) `R-direct:u_job`: I work as a beekeeper.
- s43 REPLAY (d) `R-reworded:u_city`: Your home is in Inverness.
- s43 TEACH-ORACLE (e) `R-reworded:u_car`: You own a green Fiat.
- s43 TEACH-ORACLE (e) `R-direct:u_car`: You drive a green Fiat.
- s43 TEACH-ORACLE (e) `R-reworded:u_job`: I work as a beekeeper.
- s43 TEACH-ORACLE (e) `R-direct:u_city`: I live in Inverness.
- s43 TEACH-ORACLE (e) `R-direct:u_job`: I work as a beekeeper.
- s43 TEACH-ORACLE (e) `R-reworded:u_city`: Inverness.
- s43 TEACH-ORACLE-CE (e') `R-reworded:u_car`: You own a green Fiat.
- s43 TEACH-ORACLE-CE (e') `R-direct:u_car`: You drive a green Fiat.
- s43 TEACH-ORACLE-CE (e') `R-reworded:u_job`: You work as a beekeeper.
- s43 TEACH-ORACLE-CE (e') `R-direct:u_city`: You live in Inverness.
- s43 TEACH-ORACLE-CE (e') `R-direct:u_job`: You work as a beekeeper.
- s43 TEACH-ORACLE-CE (e') `R-reworded:u_city`: You live in Inverness.
