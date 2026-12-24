# GPU profile of a brain life slice (STATUS: queued, NOT yet run)

Script: `_scratch_speed/profile_life.py` (committed, pushed). Queued at the end of `research/queue/gpu.queue` (memcap 16):
output goes to `_scratch_speed/profile_life.out` and `_scratch_speed/profile_life.json`. Slice: pilot1 day 1 (8 turns) + its night
(480 steps, 1.5B) + 10 intact-arm probe questions. No brain code modified (Adam.step and Brain.hear are wrapped in-process).

What it records: torch.profiler (CPU+CUDA, record_shapes off) in a scheduled window (night: steps 44-46 after 40 wait + 3 warmup;
probes: questions 4-6; day: turns 4-6), because a full night is about 10^8 kernel events. Per-step wall times for all 480 steps,
nvidia-smi every 1 s (util, mem, power) labelled by phase (day/night/probes), host RSS every 0.5 s plus VmHWM, torch peak VRAM per phase,
seconds per component. Read the JSON keys: night_top_kernels, night_step_s, smi_util_pct, smi_mem_mib, rss_gb_by_phase,
rss_peak_gb_VmHWM, night_peak_vram_gb, phases.

Why it has not run: other sessions keep inserting jobs ahead of it in the queue (it was 4th, then 9th, then 3rd, now about 5th).
To fill this file: when `profile_life.json` exists, read the keys above and replace this status block with the numbers.
