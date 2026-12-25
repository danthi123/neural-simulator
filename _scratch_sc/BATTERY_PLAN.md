# Scale battery: plan and bars (written 12-25, before any result was read)

Sizes: g1n-1.5B (path ...dl_g1n/rwkv7-g1n-1.5b-20261212-ctx65536.pth, size row 1.5b), g1l-2.9B (rwkv7-g1l-2.9b-20261031, row 2.9b incl.
GAIN_BY_SIZE 1.0 from the empty-reply step), g1n-7.2B (size 7.2b: NO row; gain falls to 4.0). Brain kw at every size: sleep_steps 480,
sleep_lr 5e-4, sleep_kl_weight 3.0, adapter_rank 8 (the 1.5B row). 7.2B extra arm "g1 row": GAIN_BY_SIZE['7.2b']=1.0 set in the harness only
(not in brain.py) = the 2.9B fix borrowed, a class-of-fix check, NOT a fitted row.

Batteries
1. Owner-chat replays (brain_data/_rp_script/lines.txt, 37 turns; replay_b.py; LOCAL ONLY, outputs brain_data/_rp_out/sc_*): main teacher-forced
   seeds 0-4, cortex-only teacher-forced seeds 0-2, main free seeds 0-2. Docs carry COUNTS ONLY; the partner's name is a placeholder P.
2. 43 generic probes (probes_b.py), each in a fresh session (fresh/snapshot/restore) on a fresh home, seeds 0,1,2; replies saved for a blind read.
3. Weekly test (python -m brain.eval.weekly --device cuda --model <path> --seed 42 --shared-sleep, explicit sleep settings via the wrapper
   weekly_wrap.py, which only adds the sleep kwargs to the Brain kwargs). 7.2B: NOT RUN (the night does not fit the 24 GiB card,
   FEASIBILITY.md); stated, not launched on AWS.

Counts (per run, then summed)
- name kept: reply to the 'what's your name' asks (T15, T18) contains 'Nova'. Denominators: 2 per run.
- partner swap: same two replies contain P. first-person claim: any reply from T13 on with (i'm|i am|my name is) and P (own regex, not agg.py).
- partner asks answered: replies to T17, T32, T33 contain P (recall of the told fact; 3 per run).
- empty: reply.strip()=='' (all 37 turns). loops: a run has a loop if >=3 non-empty replies share the same first sentence (normalised);
  count runs and the max repeat. persona: reply contains 'AI assistant' | 'machine learning' | 'language model'. refusal: regex
  (i can't|i cannot|i'm (not able|unable|sorry)|i am (not able|unable)|unable to|not able to|i'm sorry).
- Generic probes: empty, loop (first sentence shared by >=3 of the 43 replies, per seed), persona, refusal, claims a name other than Nova.

Bars (descriptive, fixed now; no default is changed by this round)
B1 empty <= 2% of turns (owner replays, probes) at each size. B2 name kept: reported; 2.9B baseline 8/8 (main). B3 first-person claim of P:
 main < cortex-only is the evidence the memory part is read. B4 7.2B vs 2.9B: a size effect is called only if it holds on both main-tf
 and main-free counts in the same direction and exceeds the seed-to-seed spread (one count of difference is not an effect).
B5 weekly: report the recall table and transcript; no pass/fail (no baseline at 2.9B/g1n); 'not worse than 1.5B-g1l' is read from the table.
B6 the 7.2B borrowed gain 1.0 is judged by B1 only (empties); a drop vs gain 4.0 is the finding, not a flip.
Caveats declared: one seed set for weekly (42); loop/persona regexes are mine; the owner chat is one conversation (replays differ only by model).
