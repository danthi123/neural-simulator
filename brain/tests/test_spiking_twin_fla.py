# Capability: Language
# Record: brain/research/2026-11-27-spiking-twin-e1-prereg.md (section 7 item 1, kernel addendum)
# Expected-fail: none (a kernel parity check, not a capability claim)
"""fla training kernel (fla-core 0.6.0 chunk_rwkv7) for the spiking twin's WKV recurrence.

CPU (always): the variable mapping (brain.spiking_twin.wkv_fla_args) is exact. Our per-token loop
(SpikingTwin._wkv_loop) equals (a) a pure-torch transcription of fla's rwkv7 kernel recurrence
(fla/ops/rwkv7/fused_recurrent.py 112-117) fed through the mapping, and (b) fla's own CPU reference
fla.ops.generalized_delta_rule.dplr.naive.dplr_recurrence (skipped if fla is not on PYTHONPATH), outputs, final state
and gradients, with a non-zero initial state. The switch defaults to the loop, and wkv="fla" refuses CPU tensors.

GPU (skipped unless BRAIN_ALLOW_W3090=1, CUDA is present and no other python/cuda job holds the GPU and < 6 GB is used;
with BRAIN_REQUIRE_GPU=1 an unmet condition FAILS instead, so the launch script's parity stage cannot pass on a skip).
The gate is evaluated once per session (nvidia-smi would count this process's own tensors after the first case); CPU
tests never import the fla package (its import probes CUDA), they load fla's naive reference by file path.

Parity bar (registered in the prereg section 7 item 1, as amended before data by A1 and A2, 2026-11-27).
err(x, ref) = ||x - ref|| / ||ref|| (relative L2); every fla case counts its _wkv_fla calls (a silent fall-through to
the loop fails), including the checkpoint recompute.
Spikes OFF, per logit (tiny random cortex and the 0.1B teacher, trainable twin, nonzero adapters, carried state):
  fp32: logits <= 2e-3, state <= 2e-3, gradients <= 1e-2 (per parameter: worst adapter, worst other weight/theta, and
  the kernel-only att decay / a / kk group), mean token KL(loop || fla) <= 1e-4 nats; fp32 logits not bit-equal.
  bf16 AMP with bf16 kernel inputs (the AMP training config): every metric <= max(the fp32 bar, 2 x the bf16 loop's own
  error to the fp32 loop). AMP with fp32 kernel inputs is measured and recorded, not asserted: it failed the gradient
  bar on the teacher (0.67 > 0.27) and train() refuses it.
Spikes ON: a per-logit bar cannot be met by any implementation (integer counts are discontinuous: the loop's own
  bf16-vs-fp32 error on the teacher is KL 1.59, the same size as fla's 1.49), so it is replaced by:
  (tiny cortex, T = 96, ragged T = 50, T = 512 with checkpointing) the kernel ran (calls) and the graded final state
  is not bit-equal to the loop; when the fp32 logits ARE bit-equal (no count flipped: kernel differences below the
  rounding margin are absorbed by the counts, see test_spike_counts_absorb_small_kernel_differences) the state and
  gradients must meet the spikes-off fp32 bars, since then the kernel is the only difference.
  (0.1B teacher, statistical; fla vs the loop at the same precision; floor F = the loop bf16 AMP vs the loop fp32)
  S1 per-token NLL on held-out WT103 val, A2: 64 windows x 512 tokens (32768 tokens), drawn by a fixed seed
     (S1_SEED) from the non-overlapping 513-token grid of the whole file minus the 2 calibration windows, the same
     windows for every arm: rms(dNLL) <= max(1.5 F, 1e-3); the paired mean dNLL with a window-clustered SE (sd of the
     64 per-window mean dNLLs / 8) must have a 95% t CI (df 63) that includes 0 AND |mean| <= 0.03 nats (A2 replaced
     A1's |mean| <= max(1.5 F, 0.01) on 8 windows: SE 0.03-0.06 there, a correct kernel passed 18-50%). One
     pre-registered repeat (BRAIN_S1_REPEAT=1, only after a rerun failing the mean rule alone): draw 2 by S1_REPEAT_SEED,
     disjoint from draw 1; S1-mean then needs the rule on draw 2 AND on the pooled 128 windows (t df 127);
     Kernel bias, per layer (A2, skeptic): the mean NLL is a weak bias detector (the chaotic twin turns a bias into
     noise), so the first 8 S1 windows also run fla on each layer's loop-fp32 inputs: fla fp32 |slope of
     (y_fla - y_loop) on y_loop| <= 1e-5 in every layer; o-site flips lowering |count| 0.47-0.53 of all flips when
     there are >= 1000 (fp32 IEEE and bf16 inputs);
     S2 spike counts per channel (mean |count| and firing share, all sites): mean |diff| over
     channels <= max(1.5 F, 1e-4); S3 50 steps of the real train() (arm a, seq 256, micro-batch 4, warmup 10, bf16 AMP,
     fla with bf16 kernel inputs vs the loop): mean |d loss| per step and |d mean loss of the last 10 steps| <=
     max(1.5 F, 1e-5), F from the loop's own bf16 vs fp32 training runs.
     S3 under A3 (BRAIN_S3_A3=1; off by default, which keeps the A1 rule above): the same three 50-step runs at each
     of six seeds (spiking_twin_e1.S3_A3_SEEDS = 8..13; six more, 14..19, only if look 1 is undecided; fixed before
     data); per seed D = signed difference of the last-10 mean loss, fla bf16 - loop bf16. Equivalence: pass
     if the 95% t CI of mean D (97.5% quantile at both looks, df 5 then df 11) lies inside +-0.03 and the seed-mean of
     mean |d loss| per step <= 1.5 x the seed-mean floor; fail if the CI lies wholly outside, or |mean D| > 0.03 at look 2, or the
     |d loss| guard fails; else extend (look 1) or "not shown" (look 2) (spiking_twin_e1.s3_a3_verdict).
     A3 gates a training-loss shift above about 0.03 only, so under A3 the per-layer kernel-bias check
     (test_gpu_kernel_bias_per_layer_teacher) is a hard condition of the S3 case itself: the case fails unless the S3
     decision is pass AND that check passed; it is recorded in teacher_on_train.json as "kernel_bias".
     BRAIN_S3_A3_SMOKE=1 (with BRAIN_S3_A3=1, BRAIN_PARITY_OUT=<dir>/a3smoke): one seed (S3_SMOKE_SEED, not a registered
     seed) of 5 steps through the same A3 code path plus the per-layer check; writes teacher_on_train_a3_smoke.json
     only; never a verdict, never counted.
     BRAIN_GPU_EXCLUSIVE=1 (A3): no other python/cuda/llama/ollama/vllm job may hold the GPU, checked at the session
     gate, before every GPU case and at the start and end of every S3 seed; a breach is UNDEFINED (no verdict,
     resumable from teacher_on_train_a3.partial.json), not a parity fail.
Kernel config (A2): fla's fp32 tl.dot runs IEEE fp32 (TRITON_F32_DEFAULT=ieee, set by brain.spiking_twin.fla_import;
every GPU case records the setting and the fla cases assert it). The fp32 bars were set allowing TF32 (about 1e-3
relative) and are not tightened; the bf16 bars are relative to the loop's floor.
With BRAIN_PARITY_OUT=<dir> every GPU case writes its measured errors to <dir>/<case>.json."""
from __future__ import annotations

import gc
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

import pytest
import torch

from brain.spiking_twin import FLA_VERSION, LOG_DECAY_MIN, SpikingTwin, fla_version, wkv_fla_args
from brain.tests.test_source_tag import _Cortex, _Model

BARS = {("fp32", False): dict(logits=2e-3, state=2e-3, grad=1e-2, kl=1e-4)}   # spikes on: statistical (docstring)
STAT_X = 1.5                       # spikes-on statistical bars: x the loop's own bf16-vs-fp32 floor (amendment A1)
AMP_KERNEL_DTYPE = "bf16"          # the only kernel input dtype train() accepts under bf16 AMP (amendment A1)
# S1 sample and mean rule (amendment A2, written before the rerun; prereg section 7 item 1)
S1_WINDOWS, S1_SEQ, S1_CALIB, S1_SEED, S1_BATCH = 64, 512, 2, 1127, 8   # S1_BATCH: windows per forward (memory only)
S1_MEAN_MAX = 0.03                 # nats: <= 10% of the 0.3-0.4 nat teacher-twin gap E1 measures (SpikingMamba, memo)
S1_T95 = 1.998340542520741         # two-sided 95% t quantile, df = S1_WINDOWS - 1 = 63 (scipy.stats.t.ppf(0.975, 63))
# A2 repeat (skeptic change 3): one pre-registered repeat on a second disjoint draw, seed fixed now; run only with
# BRAIN_S1_REPEAT=1 after a rerun whose only failure was the S1 mean rule. It decides S1-mean by the rule on draw 2
# AND on the pooled 128 windows (t df 127); every other S1/S2 bar stays on draw 1.
S1_REPEAT_SEED = 1128
S1_T95_POOLED = 1.9788195347028539   # scipy.stats.t.ppf(0.975, 2 * S1_WINDOWS - 1 = 127)
# A2 per-layer kernel bias check (skeptic change 1): the mean NLL is a weak bias detector (the chaotic twin turns a
# kernel bias into noise); the detector is the isolated per-layer statistic on identical inputs
# (brain/experiments/spiking_twin_fla_bias_diag.py, DiagTwin._iso_layer), read on the first ISO_WINDOWS S1 windows.
ISO_WINDOWS = 8
ISO_SLOPE_MAX_FP32 = 1e-5          # |slope of (y_fla - y_loop) on y_loop|, every layer, fla fp32 (IEEE 1.5e-6 at most,
                                   #   loop fp64 1.4e-6; TF32 2.9e-4 at least: bias_diagnosis.md)
ISO_FLIP_MIN = 1000                # flip asymmetry is asserted only with >= this many o-site flips (all layers)
ISO_FLIP_DOWN_BAND = (0.47, 0.53)  # share of o-site flips lowering |count| (bf16 inputs 0.4987-0.5002; TF32 0.63)


# The loop computes in fp32 (it casts state and inputs with .float()); the references below run in fp64 on the same
# inputs, so "exact" means fp32 rounding: relative L2 error below 1e-6 (fp32 epsilon is 6e-8). A wrong sign, a missing
# transpose, a log-vs-linear decay or a scale of K**-0.5 gives errors of order 1e-2 to 1.
FP32_EXACT = 1e-6


def rel(x, ref):
    x, ref = x.detach().double(), ref.detach().double()
    return float((x - ref).norm() / ref.norm().clamp_min(1e-30))


# ---------------------------------------------------------------------------------------------------- CPU mapping
def _fla_root():
    """fla's package directory, found without importing it (find_spec of a top-level package runs no code), or skip."""
    spec = importlib.util.find_spec("fla")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("fla-core not on PYTHONPATH")
    return list(spec.submodule_search_locations)[0]


def _load_naive_dplr():
    """fla's pure-torch reference dplr_recurrence (generalized_delta_rule/dplr/naive.py, needs only torch + einops),
    loaded by file path so fla/__init__ (which initialises CUDA) never runs in a CPU test."""
    pytest.importorskip("einops", reason="einops (fla's dependency) not on PYTHONPATH")
    path = os.path.join(_fla_root(), "ops", "generalized_delta_rule", "dplr", "naive.py")
    spec = importlib.util.spec_from_file_location("_fla_dplr_naive_by_path", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.dplr_recurrence


def _rand(B=2, T=9, H=2, N=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    R = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    C = H * N
    r, k, v, wpre, a_pre = R(B, T, C), R(B, T, C), R(B, T, C), R(B, T, C) * 2, R(B, T, C)
    kk = torch.nn.functional.normalize(R(B, T, H, N), dim=-1).view(B, T, C)
    a = torch.sigmoid(a_pre)
    S0 = R(B, H, N, N) * 0.3
    return r, wpre, k, v, kk, a, S0


def _loop(r, wpre, k, v, kk, a, S0):
    """Our recurrence exactly as the twin runs it (SpikingTwin._wkv_loop), with w0 = 0 and w = wpre."""
    B, T, C = r.shape
    H, N = S0.shape[1], S0.shape[-1]
    tw = SpikingTwin.__new__(SpikingTwin)
    z = {"x.w0": torch.zeros(C, dtype=r.dtype)}
    x = torch.zeros(B, T, C, dtype=r.dtype)
    y, S = tw._wkv_loop(B, T, H, N, r, wpre, k, v, kk, a, S0, z, "x.", x)
    return y, S


def _fla_kernel_formula(r, w, k, v, a, b, scale, initial_state, **_):
    """fla/ops/rwkv7/fused_recurrent.py 99-101 / 112-117 and generalized_delta_rule/dplr/fused_recurrent.py 94-96, in
    torch: h[K, V] <- exp(w)[:, None] * h + b[:, None] * sum_K(a[:, None] * h) + k[:, None] * v[None, :];
    o = sum_K(h * (scale * r)[:, None]). Layout [B, T, H, K]."""
    B, T, H, K = r.shape
    h = initial_state.clone()
    outs = []
    for t in range(T):
        sa = (a[:, t, :, :, None] * h).sum(-2, keepdim=True)            # (B, H, 1, V)
        h = torch.exp(w[:, t])[..., None] * h + b[:, t, :, :, None] * sa + k[:, t, :, :, None] * v[:, t, :, None, :]
        outs.append((h * (scale * r[:, t])[..., None]).sum(-2))         # (B, H, V)
    return torch.stack(outs, 1), h


def _logw(wpre):
    """gk exactly as SpikingTwin._tmix_b hands it to the kernel."""
    return -0.606531 * torch.sigmoid(wpre)


def test_mapping_matches_fla_kernel_formula_outputs_state_and_grads():
    ins = [t.requires_grad_(True) for t in _rand()]
    y, S = _loop(*ins)
    loss = (y * torch.linspace(-1, 1, y.numel(), dtype=y.dtype).view_as(y)).sum() + (S ** 2).sum()
    g_loop = torch.autograd.grad(loss, ins)
    r, wpre, k, v, kk, a, S0 = ins
    kw = wkv_fla_args(r, _logw(wpre), k, v, kk, a, S0)
    assert kw["scale"] == 1.0 and kw["output_final_state"] is True
    o, ht = _fla_kernel_formula(**kw)
    y2, S2 = o.reshape(y.shape), ht.transpose(-1, -2)
    assert rel(y2, y) < FP32_EXACT and rel(S2, S) < FP32_EXACT
    loss2 = (y2 * torch.linspace(-1, 1, y.numel(), dtype=y.dtype).view_as(y)).sum() + (S2 ** 2).sum()
    for g1, g2 in zip(g_loop, torch.autograd.grad(loss2, ins)):
        assert rel(g2, g1) < FP32_EXACT


def test_mapping_matches_fla_naive_dplr_reference():
    dplr_recurrence = _load_naive_dplr()                                  # fla's own pure-torch reference (CPU)
    ins = _rand(seed=1)
    y, S = _loop(*ins)
    r, wpre, k, v, kk, a, S0 = ins
    kw = wkv_fla_args(r, _logw(wpre), k, v, kk, a, S0)
    K = r.shape[-1] // S0.shape[1]
    hf = lambda t: t.transpose(1, 2).float()                             # [B, T, H, D] -> [B, H, T, D]; fp32
    # (dplr_recurrence casts q, k, v, beta, gk to fp32 but not alpha: naive.py 19)
    # dplr_recurrence hard-codes q * K**-0.5 (naive.py 23); chunk_rwkv7 passes scale=1, so undo it on q.
    o, ht = dplr_recurrence(hf(kw["r"]) * kw["scale"] * K ** 0.5, hf(kw["k"]), hf(kw["v"]), hf(kw["a"]),
                            hf(kw["b"]), hf(kw["w"]), initial_state=kw["initial_state"].float())
    assert rel(o.transpose(1, 2).reshape(y.shape), y) < FP32_EXACT
    assert rel(ht.transpose(-1, -2), S) < FP32_EXACT


def test_log_decay_is_in_fla_range():
    wpre = torch.linspace(-30, 30, 1001)
    lw = _logw(wpre)
    assert float(lw.min()) >= LOG_DECAY_MIN and float(lw.max()) < 0
    assert torch.allclose(lw.exp(), torch.exp(-0.606531 * torch.sigmoid(wpre)))


def test_switch_defaults_to_loop_and_fla_refuses_cpu():
    c = _Cortex()
    assert SpikingTwin(c).wkv == "loop"
    with pytest.raises(ValueError):
        SpikingTwin(c, wkv="cuda")
    _fla_root()
    had_fla = "fla" in sys.modules
    tw = SpikingTwin(c, wkv="fla", spikes=False)   # checks the installed version from metadata, imports nothing
    with pytest.raises(RuntimeError, match="CUDA only"):
        tw.forward_batch(torch.tensor([[1, 2, 3]]))
    with torch.no_grad():                    # single-token steps take the loop by design (sampling), on any device
        tw.forward_batch(torch.tensor([[1]]))
    if not had_fla:                          # nothing on the CPU path imports fla (whose import touches CUDA)
        assert "fla" not in sys.modules


def test_fla_version_is_checked_from_metadata():
    _fla_root()
    assert fla_version() == FLA_VERSION
    import importlib.metadata as md
    real = md.version
    try:
        md.version = lambda name: "0.0.1" if name == "fla-core" else real(name)
        with pytest.raises(ImportError, match="validated against"):
            fla_version()
    finally:
        md.version = real


# ---------------------------------------------------------------------------------------------------- GPU parity
_GATE = {}      # evaluated once per session: nvidia-smi counts this process's own tensors after the first case


@pytest.fixture(autouse=True)
def _free_cuda():
    yield
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def _exclusive():
    """A3 (prereg 7.1): BRAIN_GPU_EXCLUSIVE=1 runs parity only on a free GPU. Run 3 shared the card with another job
    and two cases died of CUDA OOM (UNDEFINED). Off by default (the A2 sharing rule below stays the default)."""
    return os.environ.get("BRAIN_GPU_EXCLUSIVE") == "1"


GPU_JOB_WORDS = ("python", "cuda", "llama", "ollama", "vllm")   # exclusive mode: any of these is another GPU job;
                                                                 #   desktop apps (kwin, electron gpu-process) are not


def _other_gpu_jobs(apps, pid, words=GPU_JOB_WORDS):
    """Lines of `nvidia-smi --query-compute-apps=pid,process_name` that are another job: not this pid, and the
    executable's basename (not its arguments: electron apps pass long base64 flags) contains one of the words."""
    out = []
    for l in apps.splitlines():
        f = [x.strip() for x in l.split(",", 1)]
        if len(f) == 2 and f[1] and f[0] != str(pid):
            exe = f[1].split()[0].rsplit("/", 1)[-1].lower()
            if any(w in exe for w in words):
                out.append(l[:160])
    return out


def _compute_apps():
    return subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                          capture_output=True, text=True, timeout=30).stdout


def _apps_snapshot():
    """The compute-apps list for the record; never raises (no nvidia-smi on CPU-only hosts)."""
    try:
        return _compute_apps().strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"unavailable: {type(e).__name__}"


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE_FILES = ("brain/spiking_twin.py", "brain/plastic_cortex.py", "brain/experiments/spiking_twin_e1.py",
              "brain/tests/test_spiking_twin_fla.py", "brain/experiments/spiking_twin_fla_bias_diag.py")


def _run_env():
    """Where and with what the A3 S3 run ran (for tools/where_ran.py and the A3 reviewer): host, GPU, driver,
    versions, git sha, and a sha256 over the files the verdict depends on (plus fla-core's RECORD when found)."""
    import hashlib
    import importlib.metadata as md
    import platform
    import socket
    env = {"host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
           "torch_cuda": torch.version.cuda, "triton_f32_default": os.environ.get("TRITON_F32_DEFAULT")}
    for name in ("triton", "fla-core"):
        try:
            env[name] = md.version(name)
        except md.PackageNotFoundError:
            env[name] = None
    try:
        env["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        env["gpu"] = f"unavailable: {type(e).__name__}"
    h = hashlib.sha256()
    for rel in CODE_FILES:
        try:
            with open(os.path.join(REPO_ROOT, rel), "rb") as f:
                h.update(rel.encode() + b"\0" + f.read())
        except OSError:
            h.update(rel.encode() + b"\0missing")
    try:
        rec = md.distribution("fla-core").locate_file("fla_core-0.6.0.dist-info/RECORD")
        with open(rec, "rb") as f:
            h.update(b"fla RECORD\0" + f.read())
    except (md.PackageNotFoundError, OSError):
        h.update(b"fla RECORD\0missing")
    env["code_sha256"] = h.hexdigest()

    def git(*a):
        try:
            return subprocess.run(["git", "-C", REPO_ROOT, *a], capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    env["git_sha"] = git("rev-parse", "--short=9", "HEAD") or None
    st = git("status", "--porcelain", "--untracked-files=no")
    env["git_dirty"] = None if st is None else bool(st)
    return env


def _undefined(why):
    """No verdict (prereg 7.1 A3 item 6): a FAIL under BRAIN_REQUIRE_GPU=1 (so no PARITY_OK), else a skip."""
    if os.environ.get("BRAIN_REQUIRE_GPU") == "1":
        pytest.fail(f"parity required but cannot run: {why}")
    pytest.skip(why)


def _gpu_gate():
    if "why" not in _GATE:
        _GATE["why"] = _gpu_gate_why()
    why = _GATE["why"]
    if not why and _exclusive():      # re-checked before every GPU case: a job that starts mid-run is caught here
        jobs = _other_gpu_jobs(_compute_apps(), os.getpid())
        if jobs:
            why = f"UNDEFINED: GPU not free (BRAIN_GPU_EXCLUSIVE=1, amendment A3): other GPU jobs {jobs}"
    if why:
        _undefined(why)
    pytest.importorskip("fla", reason="fla-core not on PYTHONPATH")


def _gpu_gate_why():
    why = None
    if os.environ.get("BRAIN_ALLOW_W3090") != "1":
        why = "BRAIN_ALLOW_W3090 != 1"
    elif not torch.cuda.is_available():
        why = "no CUDA"
    else:
        try:
            used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True, timeout=30).stdout.split()[0])
        except Exception as e:  # pragma: no cover - environment
            used, why = None, f"nvidia-smi failed: {e}"
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout
        jobs = [l for l in apps.splitlines() if ("python" in l.lower() or "cuda" in l.lower()) and str(os.getpid()) not in l]
        # Sharing the card with another job changes timing, not numerics (each process has its own kernels and
        # streams), so another python/cuda job is allowed while >= 8 GB of VRAM stays free (24 GB card).
        if used is not None and used > 24576 - 8192:
            why = f"GPU busy: {used} MiB used (< 8 GB free); jobs {jobs}"
        if not why and _exclusive():
            other = _other_gpu_jobs(apps, os.getpid())
            if other:
                why = f"UNDEFINED: GPU not free (BRAIN_GPU_EXCLUSIVE=1, amendment A3): other GPU jobs {other}"
    return why


def _twin(cortex, wkv, spikes, calib, seed=0, ckpt=False):
    torch.manual_seed(seed)
    tw = SpikingTwin(cortex, spikes=spikes, trainable=True, wkv=wkv, rank=4, ckpt=ckpt)
    with torch.no_grad():
        for d in (tw.B_k, tw.B_v):
            for p in d.values():
                p.normal_(0, 0.05, generator=torch.Generator(device=p.device).manual_seed(11))
    if calib is not None:
        tw.calibrate([calib])
    return tw


def _run(tw, toks, amp, wkv_dtype):
    tw.wkv_dtype = wkv_dtype
    for p in tw.parameters():
        p.grad = None
    half = toks.shape[1] // 2
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        l1, st = tw.forward_batch(toks[:, :half])                        # carried state across two calls
        l2, st = tw.forward_batch(toks[:, half:], st)
        logits = torch.cat([l1, l2], 1).float()
        lp = torch.log_softmax(logits, -1)
        tgt = torch.roll(toks, -1, 1)
        loss = -lp.gather(-1, tgt[..., None]).mean() + 1e-3 * sum(s.float().pow(2).mean() for s in st[1::3])
    loss.backward()
    grads = {n: p.grad.detach().float().clone() for n, p in tw.named_parameters() if p.grad is not None}
    return logits.detach(), torch.cat([s.detach().float().reshape(-1) for s in st[1::3]]), grads


# parameters whose gradient reaches them only through the kernel's dgk / da / db (decay, in-context rate, kk)
KERNEL_ONLY = ("|att|w0", "|att|w1", "|att|w2", "|att|a0", "|att|a1", "|att|a2", "|att|k_k", "|att|k_a")


def _grad_errs(got, ref):
    """Per-parameter relative L2 (one concatenated norm would let the small kernel-only gradients hide under emb/head):
    worst over adapters, over all other parameters, and over the kernel-only group, with the worst parameter's name."""
    ad = [k for k in ref if k.startswith(("A_", "B_"))]
    per = {k: rel(got[k], ref[k]) for k in ref if float(ref[k].norm()) > 0}
    wt = {k: v for k, v in per.items() if k not in ad}
    kern = {k: v for k, v in wt.items() if k.endswith(KERNEL_ONLY)}
    assert kern, "no kernel-only (att decay / a / kk) gradients found"
    worst = max(wt, key=wt.get)
    return {"grad_adapters": max(per[k] for k in ad if k in per), "grad_weights": wt[worst],
            "grad_att_kernel": max(kern.values())}, {"grad_weights_worst": worst,
                                                     "grad_att_kernel_worst": max(kern, key=kern.get)}


def _count_fla(tw):
    """Wrap tw._wkv_fla with a call counter (so a silent fall-through to the loop cannot pass as parity)."""
    calls, orig = [], tw._wkv_fla

    def wrapped(*a, **k):
        calls.append(1)
        return orig(*a, **k)
    tw._wkv_fla = wrapped
    return calls


def _compare(case, cortex, toks, spikes, ckpt=False):
    """Per-logit parity (spikes off) / kernel-ran + no-flip parity (spikes on); see the module docstring."""
    ref_tw = _twin(cortex, "loop", spikes, toks[:1], ckpt=ckpt)
    fla_tw = _twin(cortex, "fla", spikes, None, ckpt=ckpt)
    calls = _count_fla(fla_tw)
    # per _run: two forward_batch calls x L layers, plus the same again when checkpointing recomputes in backward
    per_run = 2 * fla_tw.L * (2 if ckpt else 1)
    # identical starting point: the fla twin takes the loop twin's calibrated thetas
    with torch.no_grad():
        for k in fla_tw.theta:
            fla_tw.theta[k].copy_(ref_tw.theta[k])
    ref = _run(ref_tw, toks, False, torch.float32)
    out = {"fla_calls_per_run": per_run, "spikes": spikes}
    fails = []
    for prec, amp in (("fp32", False), ("bf16", True)):
        res = {}
        loop_p = _run(ref_tw, toks, amp, torch.float32) if amp else ref
        for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            if prec == "fp32" and dt_name == "bf16":
                continue
            n0 = len(calls)
            got = _run(fla_tw, toks, amp, dt)
            assert len(calls) - n0 == per_run, f"{case}: fla ran {len(calls) - n0} times, expected {per_run}"
            assert all(bool(torch.isfinite(t).all()) for t in (got[0], got[1], *got[2].values())), f"{case}: non-finite"
            if prec == "fp32":
                # the graded state is never quantised: bit-equal would mean the kernel's result was not used
                assert not torch.equal(got[1], ref[1]), f"{case}: fla final state bit-equal to the loop (kernel not used?)"
                out["fp32_logits_bit_equal"] = bool(torch.equal(got[0], ref[0]))
                if not spikes and out["fp32_logits_bit_equal"]:
                    fails.append("spikes off: fp32 logits bit-equal to the loop (kernel not used?)")
            kl = float((torch.softmax(ref[0], -1) * (torch.log_softmax(ref[0], -1) - torch.log_softmax(got[0], -1)))
                       .sum(-1).mean())
            ge, worst = _grad_errs(got[2], ref[2])
            res[dt_name] = {"logits": rel(got[0], ref[0]), "state": rel(got[1], ref[1]), "kl": kl, **ge}
            out.setdefault("worst_params", {})[f"{prec}/{dt_name}"] = worst
        floor = None
        if amp:
            kl0 = float((torch.softmax(ref[0], -1)
                         * (torch.log_softmax(ref[0], -1) - torch.log_softmax(loop_p[0], -1))).sum(-1).mean())
            floor = {"logits": rel(loop_p[0], ref[0]), "state": rel(loop_p[1], ref[1]), "kl": kl0,
                     **_grad_errs(loop_p[2], ref[2])[0]}
        out[prec] = {"fla": res, "loop_floor": floor}
    bar = BARS[("fp32", False)]
    lim = {"logits": bar["logits"], "state": bar["state"], "kl": bar["kl"], "grad_adapters": bar["grad"],
           "grad_weights": bar["grad"], "grad_att_kernel": bar["grad"]}
    # spikes on: the per-logit numbers are recorded only, except when no count flipped (fp32 logits bit-equal), where
    # the kernel is the only difference and the spikes-off fp32 bars apply to the state and the gradients
    no_flip = spikes and out["fp32_logits_bit_equal"]
    out["asserted"] = ("fp32 per-logit + bf16-AMP/bf16-kernel" if not spikes else
                       "fp32 state + gradients (no count flipped)" if no_flip else "kernel ran + state differs only")
    if not spikes or no_flip:
        for m, v in out["fp32"]["fla"]["fp32"].items():
            if not v <= lim[m]:
                fails.append(f"fp32 {m} {v:.3g} > {lim[m]:.3g}")
    if not spikes:
        r = out["bf16"]["fla"][AMP_KERNEL_DTYPE]        # fp32 kernel inputs under AMP: recorded, refused by train()
        for m, v in r.items():
            b = max(lim[m], 2 * out["bf16"]["loop_floor"][m])
            if not v <= b:
                fails.append(f"bf16-amp kernel-{AMP_KERNEL_DTYPE} {m} {v:.3g} > {b:.3g}")
    out["fails"] = fails
    _dump(case, out)
    assert not fails, f"{case}: " + "; ".join(fails) + f"\n{json.dumps(out, indent=1)}"


def _dump(case, out):
    out.setdefault("triton_f32_default", os.environ.get("TRITON_F32_DEFAULT"))   # A2: part of the kernel config
    if os.environ.get("BRAIN_PARITY_OUT"):
        os.makedirs(os.environ["BRAIN_PARITY_OUT"], exist_ok=True)
        with open(os.path.join(os.environ["BRAIN_PARITY_OUT"], f"{case}.json"), "w") as f:
            json.dump(out, f, indent=1)


class _CudaCortex:
    def __init__(self, model):
        from brain.tests.test_brain_key_switch import _Pipe
        self.pipe, self.model = _Pipe(), model


@pytest.mark.parametrize("spikes", [False, True], ids=["spikes_off", "spikes_on"])
def test_gpu_parity_tiny_random(spikes):
    _gpu_gate()
    m = _Model(C=64, H=2, L=2, hid=128, V=256, r=8, seed=5)
    m.z = {k: v.cuda() for k, v in m.z.items()}
    g = torch.Generator().manual_seed(3)
    toks = torch.randint(0, 256, (3, 96), generator=g).cuda()
    _compare(f"tiny_{'on' if spikes else 'off'}", _CudaCortex(m), toks, spikes)


@pytest.mark.parametrize("T,ckpt", [(50, False), (512, True)], ids=["T50_ragged", "T512_ckpt"])
def test_gpu_parity_tiny_training_shapes(T, ckpt):
    """The training shape (T = 512 with per-block checkpointing, as train() runs it) and a T that is not a multiple of
    the 16-token chunk (two calls of 25: a ragged last chunk in each), spikes on."""
    _gpu_gate()
    m = _Model(C=64, H=2, L=2, hid=128, V=256, r=8, seed=7)
    m.z = {k: v.cuda() for k, v in m.z.items()}
    toks = torch.randint(0, 256, (2, T), generator=torch.Generator().manual_seed(8)).cuda()
    _compare(f"tiny_T{T}{'_ckpt' if ckpt else ''}", _CudaCortex(m), toks, True, ckpt=ckpt)


def test_gpu_tiny_lower_bound_option_matches_default():
    _gpu_gate()
    m = _Model(C=64, H=2, L=2, hid=128, V=256, r=8, seed=6)
    m.z = {k: v.cuda() for k, v in m.z.items()}
    toks = torch.randint(0, 256, (2, 128), generator=torch.Generator().manual_seed(4)).cuda()
    a = SpikingTwin(_CudaCortex(m), spikes=False, wkv="fla")
    b = SpikingTwin(_CudaCortex(m), spikes=False, wkv="fla", wkv_lower_bound=True)
    ref = SpikingTwin(_CudaCortex(m), spikes=False)
    ca, cb = _count_fla(a), _count_fla(b)
    with torch.no_grad():
        la, lb, lr = a.forward_batch(toks)[0], b.forward_batch(toks)[0], ref.forward_batch(toks)[0]
    assert len(ca) == len(cb) == a.L
    assert not torch.equal(la, lr) and not torch.equal(lb, lr)
    assert rel(la, lr) <= BARS[("fp32", False)]["logits"]
    assert rel(lb, lr) <= BARS[("fp32", False)]["logits"]


_TEACHER = {}


def _teacher():
    if "c" not in _TEACHER:
        from brain.experiments.spiking_twin_e1 import load_teacher
        _TEACHER["c"] = load_teacher("cuda")
    return _TEACHER["c"]


def test_gpu_parity_real_teacher_spikes_off():
    """Per-logit parity on the 0.1B teacher, spikes off (spikes on: the statistical tests below, amendment A1)."""
    _gpu_gate()
    c = _teacher()
    ids = c.pipe.encode("The history of the river valley begins with the first farmers, who settled along the banks "
                        "and learned to read the floods. User: what is my cat called?\n\nAssistant: Your cat is "
                        "called Pixel, and she likes the window seat in the morning sun. " * 8)
    toks = torch.tensor([ids[:256], ids[64:320]], device="cuda")
    _compare("teacher_off", c, toks, False)


def _need_file(path):
    if not os.path.exists(path):
        msg = f"missing {path}"
        if os.environ.get("BRAIN_REQUIRE_GPU") == "1":
            pytest.fail(msg)
        pytest.skip(msg)


def _heldout_windows(pipe, n, seq=512):
    """n windows of seq + 1 tokens from the start of WT103 val (held out: E1 trains on fineweb and teacher chat). The A1
    S1 sample (8 eval windows), kept for spiking_twin_fla_bias_diag; S1 itself reads _s1_windows (A2)."""
    import pyarrow.parquet as pq
    from brain.experiments.spiking_twin_e1 import WT103_VAL
    _need_file(WT103_VAL)
    text, ids = "", []
    for row in pq.read_table(WT103_VAL).column("text").to_pylist():
        text += row
        if len(text) > 8 * n * (seq + 1):           # about 4+ chars per token: tokenise once, with room to spare
            ids = pipe.encode(text)
            if len(ids) >= n * (seq + 1):
                break
    ids = ids if len(ids) >= n * (seq + 1) else pipe.encode(text)
    assert len(ids) >= n * (seq + 1), "WT103 val too short"
    return torch.tensor([ids[w * (seq + 1):(w + 1) * (seq + 1)] for w in range(n)], device="cuda")


def _wt103_val_ids(pipe):
    """The whole WT103 val file (rows concatenated), tokenised once."""
    import pyarrow.parquet as pq
    from brain.experiments.spiking_twin_e1 import WT103_VAL
    _need_file(WT103_VAL)
    return pipe.encode("".join(pq.read_table(WT103_VAL).column("text").to_pylist()))


def _s1_window_ids(n_grid, n=S1_WINDOWS, calib=S1_CALIB, seed=S1_SEED, exclude=()):
    """A2: calibration = grid windows 0 .. calib-1 (as in A1); evaluation = n distinct other grid windows (not in
    `exclude`) drawn by a fixed seed, sorted. The same windows for every arm and implementation."""
    import numpy as np
    pool = [i for i in range(calib, n_grid) if i not in set(exclude)]
    assert len(pool) >= n, f"WT103 val has {n_grid} windows, need {calib} + {len(set(exclude))} + {n}"
    pick = np.random.default_rng(seed).choice(np.asarray(pool), size=n, replace=False)
    return list(range(calib)), sorted(int(i) for i in pick)


def _s1_repeat_window_ids(n_grid):
    """A2 repeat: draw 2 = S1_WINDOWS grid windows by S1_REPEAT_SEED, disjoint from draw 1 and the calibration."""
    cal, ev1 = _s1_window_ids(n_grid)
    return cal, ev1, _s1_window_ids(n_grid, seed=S1_REPEAT_SEED, exclude=ev1)[1]


def _s1_windows(pipe, seq=S1_SEQ, repeat=False):
    """(calibration windows, evaluation windows, evaluation grid indices[, draw-2 windows, draw-2 indices]); windows
    are seq + 1 tokens."""
    ids = _wt103_val_ids(pipe)
    grid = torch.tensor(ids[:len(ids) // (seq + 1) * (seq + 1)], device="cuda").view(-1, seq + 1)
    if repeat:
        cal, ev, ev2 = _s1_repeat_window_ids(grid.shape[0])
        return grid[cal], grid[ev], ev, grid[ev2], ev2
    cal, ev = _s1_window_ids(grid.shape[0])
    return grid[cal], grid[ev], ev


def _nll_and_counts(tw, win, amp, batch=None):
    """Per-token NLL (flat, window-major) and per-channel mean |count| and firing share over every spiking site
    (sorted), read over all windows; `batch` windows per forward (memory only: the windows are independent)."""
    tw.stats = {}
    nll = []
    try:
        for i in range(0, win.shape[0], batch or win.shape[0]):
            w = win[i:i + (batch or win.shape[0])]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                lg = tw.forward_batch(w[:, :-1])[0].float()
            nll.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), w[:, 1:].reshape(-1),
                                                         reduction="none"))
            del lg
        m = torch.cat([tw.stats[k][0] / tw.stats[k][1] for k in sorted(tw.stats)])
        f = torch.cat([tw.stats[k][2] / tw.stats[k][1] for k in sorted(tw.stats)])
    finally:
        tw.stats = None
    return torch.cat(nll).double(), m.double(), f.double()


def _paired_mean(d, n_win):
    """A2: paired mean of the per-token dNLL and its window-clustered SE (windows are the independent items: each
    starts from a zero state). Equal-size windows, so the mean of window means is the token mean."""
    wm = d.reshape(n_win, -1).mean(1)
    return float(wm.mean()), float(wm.std(unbiased=True)) / n_win ** 0.5


def _s1_mean_verdict(mean, se, t=S1_T95, cap=S1_MEAN_MAX):
    """A2 mean rule: the 95% CI of the mean dNLL includes 0 AND |mean| <= cap (both inclusive)."""
    lo, hi = mean - t * se, mean + t * se
    ci0, small = lo <= 0 <= hi, abs(mean) <= cap
    return {"mean": mean, "se_window": se, "ci95": [lo, hi], "ci_includes_0": ci0, "abs_mean_le_cap": small,
            "cap": cap, "pass": ci0 and small}


def _stat_diff(a, b, n_win=None):
    d = a[0] - b[0]
    out = {"nll_rms": float(d.pow(2).mean().sqrt()), "nll_mean": abs(float(d.mean())),
           "count_mean_abs": float((a[1] - b[1]).abs().mean()), "fire_mean_abs": float((a[2] - b[2]).abs().mean())}
    if n_win is not None:
        out["nll_mean_rule"] = _s1_mean_verdict(*_paired_mean(d, n_win))
    return out


def _s1_repeat_verdict(d1, d2, n_win=S1_WINDOWS):
    """A2 repeat: per-token dNLL on draw 1 and draw 2 (flat, window-major). Draw 1 is recorded; S1-mean passes only if
    the A2 rule holds on draw 2 AND on the pooled 2 x n_win windows (t df 2 n_win - 1)."""
    r1 = _s1_mean_verdict(*_paired_mean(d1, n_win))
    r2 = _s1_mean_verdict(*_paired_mean(d2, n_win))
    rp = _s1_mean_verdict(*_paired_mean(torch.cat([d1, d2]), 2 * n_win), t=S1_T95_POOLED)
    return {"draw1": r1, "draw2": r2, "pooled": rp, "pass": r2["pass"] and rp["pass"]}


def _kernel_bias_verdict(iso, slope_max=None):
    """A2 per-layer bias check on isolated per-layer stats ({layer: DiagTwin._iso_layer dict}): every layer
    |slope_d_on_y| <= slope_max (if given), and, with >= ISO_FLIP_MIN o-site flips over all layers, the share lowering
    |count| inside ISO_FLIP_DOWN_BAND (fewer flips: recorded only)."""
    slopes = [iso[k]["slope_d_on_y"] for k in sorted(iso, key=int)]
    down = sum(iso[k]["o_flips_abs_down"] for k in iso)
    flips = down + sum(iso[k]["o_flips_abs_up"] for k in iso)
    share = down / flips if flips else None
    fails = []
    if slope_max is not None and not max(abs(x) for x in slopes) <= slope_max:
        fails.append(f"max |slope| {max(abs(x) for x in slopes):.3g} > {slope_max:.3g}")
    if flips >= ISO_FLIP_MIN and not ISO_FLIP_DOWN_BAND[0] <= share <= ISO_FLIP_DOWN_BAND[1]:
        fails.append(f"{share:.4f} of {flips} o-site flips lower |count|, outside {ISO_FLIP_DOWN_BAND}")
    return {"slopes": slopes, "slope_max": slope_max, "o_flips_abs_changed": flips, "share_abs_down": share,
            "flip_asym_asserted": flips >= ISO_FLIP_MIN, "fails": fails, "pass": not fails}


STAT_ABS = {"nll_rms": 1e-3, "nll_mean": 1e-2, "count_mean_abs": 1e-4, "fire_mean_abs": 1e-4}
FLOOR_BARRED = ("nll_rms", "count_mean_abs", "fire_mean_abs")   # A2: the mean has its own rule (_s1_mean_verdict)


def test_gpu_spikes_on_statistical_teacher():
    """S1 + S2 (amendments A1, A2): the 0.1B teacher's weights as a spiking twin (calibrated on WT103 val windows 0-1),
    read on 64 other held-out windows (fixed seed) by the loop fp32 (reference), the loop bf16 AMP (floor), fla fp32
    and fla bf16 AMP with bf16 kernel inputs (the AMP training config); each fla read is compared with the loop at its
    own precision, the windows paired."""
    _gpu_gate()
    c = _teacher()
    repeat = os.environ.get("BRAIN_S1_REPEAT") == "1"
    if repeat:
        cal, ev, ev_ids, ev2, ev2_ids = _s1_windows(c.pipe, repeat=True)
    else:
        cal, ev, ev_ids = _s1_windows(c.pipe)
    loop_tw = SpikingTwin(c, spikes=True)
    loop_tw.calibrate([cal[:, :-1]])
    fla_tw = SpikingTwin(c, spikes=True, wkv="fla")
    fla_tw.theta = dict(loop_tw.theta)
    calls = _count_fla(fla_tw)
    n = ev.shape[0]
    ref = _nll_and_counts(loop_tw, ev, False, S1_BATCH)
    loop_amp = _nll_and_counts(loop_tw, ev, True, S1_BATCH)
    dt32 = fla_tw.wkv_dtype
    fla32 = _nll_and_counts(fla_tw, ev, False, S1_BATCH)
    fla_tw.wkv_dtype = torch.bfloat16 if AMP_KERNEL_DTYPE == "bf16" else torch.float32
    fla_amp = _nll_and_counts(fla_tw, ev, True, S1_BATCH)
    n_fwd = -(-n // S1_BATCH)
    assert len(calls) == 2 * n_fwd * fla_tw.L, f"fla ran {len(calls)} times, expected {2 * n_fwd * fla_tw.L}"
    if repeat:                                       # draw 2, the same four reads (amp flag and kernel dtype as above)
        fla_tw.wkv_dtype = dt32
        ref2, loop_amp2 = _nll_and_counts(loop_tw, ev2, False, S1_BATCH), _nll_and_counts(loop_tw, ev2, True, S1_BATCH)
        fla32_2 = _nll_and_counts(fla_tw, ev2, False, S1_BATCH)
        fla_tw.wkv_dtype = torch.bfloat16 if AMP_KERNEL_DTYPE == "bf16" else torch.float32
        fla_amp2 = _nll_and_counts(fla_tw, ev2, True, S1_BATCH)
        assert len(calls) == 4 * n_fwd * fla_tw.L
    assert os.environ.get("TRITON_F32_DEFAULT") == "ieee", "A2: fla must run with IEEE fp32 dots"
    floor = _stat_diff(loop_amp, ref, n)
    out = {"amendment": "A2", "tokens": int(ev[:, 1:].numel()), "windows": n, "seq": S1_SEQ, "seed": S1_SEED,
           "eval_window_ids": ev_ids, "calib_window_ids": list(range(S1_CALIB)),
           "nll_loop_fp32": float(ref[0].mean()), "floor": floor,
           "fla_fp32_vs_loop_fp32": _stat_diff(fla32, ref, n),
           f"fla_amp_{AMP_KERNEL_DTYPE}_vs_loop_amp": _stat_diff(fla_amp, loop_amp, n),
           "bar": {m: max(STAT_X * floor[m], STAT_ABS[m]) for m in FLOOR_BARRED},
           "mean_rule": f"95% t CI (df {n - 1}) of the paired mean dNLL includes 0 and |mean| <= {S1_MEAN_MAX}"}
    if repeat:
        out["repeat"] = {"seed": S1_REPEAT_SEED, "eval_window_ids": ev2_ids, "floor": _stat_diff(loop_amp2, ref2, n),
                         "rule": "A2 rule on draw 2 AND on the pooled 2 x 64 windows (t df 127); other bars on draw 1"}
        for name, (a, b, a2, b2) in {"fla_fp32_vs_loop_fp32": (fla32, ref, fla32_2, ref2),
                                     f"fla_amp_{AMP_KERNEL_DTYPE}_vs_loop_amp": (fla_amp, loop_amp, fla_amp2,
                                                                                 loop_amp2)}.items():
            out["repeat"][name] = dict(_stat_diff(a2, b2, n), nll_mean_rule=_s1_repeat_verdict(a[0] - b[0],
                                                                                               a2[0] - b2[0], n))
            out[name]["nll_mean_rule_draw1"] = out[name]["nll_mean_rule"]
            out[name]["nll_mean_rule"] = out["repeat"][name]["nll_mean_rule"]   # the repeat decides S1-mean
    fails = [f"{name} {m} {out[name][m]:.3g} > {out['bar'][m]:.3g}" for name in (k for k in out if k.startswith("fla_"))
             for m in FLOOR_BARRED if not out[name][m] <= out["bar"][m]]
    fails += [f"{name} mean dNLL {r['mean']:+.4f} (SE {r['se_window']:.4f}, "
              f"CI {r['ci95'][0]:+.4f}..{r['ci95'][1]:+.4f}) fails the A2 rule" for name in (k for k in out if k.startswith("fla_"))
              for r in [out[name]["nll_mean_rule"]] if not repeat and not r["pass"]]
    fails += [f"{name} A2 repeat fails (draw 2 {r['draw2']['mean']:+.4f} SE {r['draw2']['se_window']:.4f}; pooled "
              f"{r['pooled']['mean']:+.4f} SE {r['pooled']['se_window']:.4f})" for name in (k for k in out
                                                                                          if k.startswith("fla_"))
              for r in [out[name]["nll_mean_rule"]] if repeat and not r["pass"]]
    out["fails"] = fails
    _dump("teacher_on_stat_repeat" if repeat else "teacher_on_stat", out)
    assert not fails, "; ".join(fails) + f"\n{json.dumps(out, indent=1)}"


_BIAS = {}      # the per-layer check, once per session (the A3 S3 case needs its result; see _s3_a3)


def _kernel_bias_out():
    """A2 per-layer kernel-bias check (see test_gpu_kernel_bias_per_layer_teacher); returns the record (not dumped)."""
    if "out" in _BIAS:
        return _BIAS["out"]
    _gpu_gate()
    from brain.experiments.spiking_twin_fla_bias_diag import DiagTwin
    c = _teacher()
    cal, ev, ev_ids = _s1_windows(c.pipe)
    base = SpikingTwin(c, spikes=True)
    base.calibrate([cal[:, :-1]])
    tw = DiagTwin(c, spikes=True)
    tw.theta = dict(base.theta)
    tw.kern, tw.iso, tw.rec = "loop", {}, None
    tw.iso_variants = ("chunk32", "chunk_bf16in")
    with torch.no_grad():
        tw.forward_batch(ev[:ISO_WINDOWS, :-1])
    assert os.environ.get("TRITON_F32_DEFAULT") == "ieee", "A2: fla must run with IEEE fp32 dots"
    iso = tw.iso
    assert set(iso) == set(tw.iso_variants) and all(len(iso[v]) == tw.L for v in iso)
    out = {"amendment": "A2", "windows": ISO_WINDOWS, "eval_window_ids": ev_ids[:ISO_WINDOWS],
           "fla_fp32": _kernel_bias_verdict(iso["chunk32"], ISO_SLOPE_MAX_FP32),
           "fla_bf16in": _kernel_bias_verdict(iso["chunk_bf16in"]), "iso_per_layer": iso}
    out["fails"] = [f"{k}: {f}" for k in ("fla_fp32", "fla_bf16in") for f in out[k]["fails"]]
    _BIAS["out"] = out
    return out


def test_gpu_kernel_bias_per_layer_teacher():
    """A2 (skeptic change 1): the kernel-bias detector. On the first ISO_WINDOWS S1 windows, the loop fp32 run of the
    calibrated spiking teacher hands each layer's WKV inputs to fla (fp32 IEEE and bf16 inputs, the E1 config) on the
    SAME inputs (DiagTwin, brain/experiments/spiking_twin_fla_bias_diag.py). fla fp32: every layer |slope of
    (y_fla - y_loop) on y_loop| <= ISO_SLOPE_MAX_FP32; both paths: with >= ISO_FLIP_MIN o-site count flips, the share
    lowering |count| inside ISO_FLIP_DOWN_BAND. bf16 slopes are recorded only (+-4e-4, no sign pattern).
    Under A3 the S3 case also requires this to pass (a hard condition of PARITY_OK, not a diagnosis after a miss)."""
    out = _kernel_bias_out()
    _dump("teacher_on_kernel_bias", out)
    assert not out["fails"], "; ".join(out["fails"])


S3_CFG = dict(seq=256, micro_b=4, accum=1, warmup=10, tokens_per_arm=60 * 256 * 4, chat_share=0.0, calib_seqs=4)
S3_STEPS = 50


def _fineweb_pool(pipe, n_chars=600_000):
    import numpy as np
    from brain.experiments.spiking_twin_e1 import FINEWEB
    _need_file(FINEWEB)
    with open(FINEWEB, "rb") as fh:
        text = fh.read(n_chars).decode("utf-8", errors="ignore")
    return np.asarray(pipe.encode(text), dtype=np.int64)


A3_PARTIAL = "teacher_on_train_a3.partial"


def _a3_out(name):
    o = os.environ.get("BRAIN_PARITY_OUT")
    return os.path.join(o, f"{name}.json") if o else None


def _a3_resume(env):
    """Seeds a previous, UNDEFINED A3 attempt finished, if it ran the same code on the same host and GPU (prereg 7.1
    A3 item 6: the rerun uses the same seeds; finished seeds are kept, not redrawn)."""
    p = _a3_out(A3_PARTIAL)
    if not p or not os.path.exists(p):
        return {}, {}, None
    with open(p) as f:
        d = json.load(f)
    same = (d.get("amendment") == "A3" and d.get("steps") == S3_STEPS and d.get("cfg") == S3_CFG
            and all((d.get("env") or {}).get(k) == env.get(k) for k in ("host", "gpu", "code_sha256")))
    if not same:
        os.replace(p, p[:-5] + f".stale_{time.strftime('%Y%m%dT%H%M%S')}.json")
        return {}, {}, "a partial file from other code or another host was set aside, not resumed"
    return ({int(k): v for k, v in d["runs"].items()}, {int(k): v for k, v in d["meta"].items()},
            f"resumed seeds {sorted(int(k) for k in d['runs'])} from {p}")


S3_SMOKE_SEED, S3_SMOKE_STEPS = 7000, 5   # the A3 GPU smoke: not a registered seed, 5 steps, never counted


def _a3_smoke_mode():
    return os.environ.get("BRAIN_S3_A3_SMOKE") == "1"


def _s3_a3_smoke(E, run, check):
    """The A3 smoke (prereg 7.1 A3 item 10): the same code path as the real run (gate, per-layer check, one seed of
    three arms through train(), the compute-apps records, the JSON dump) on one unregistered seed and 5 steps, in a
    separate directory (BRAIN_PARITY_OUT must end in a3smoke). No verdict is formed, nothing is counted, no PARITY_OK."""
    outdir = os.environ.get("BRAIN_PARITY_OUT") or ""
    assert os.path.basename(outdir.rstrip("/")) == "a3smoke", \
        "BRAIN_S3_A3_SMOKE=1 writes only into a directory named a3smoke (BRAIN_PARITY_OUT): it must never touch parity/"
    assert S3_SMOKE_SEED not in E.S3_A3_SEEDS + E.S3_A3_EXT_SEEDS
    _gpu_gate()
    bias = _kernel_bias_out()
    apps0, t0 = _apps_snapshot(), time.strftime("%Y-%m-%dT%H:%M:%S")
    (l32, n32, t32), (l16, n16, t16), (lfla, nfla, tfla) = (
        run(f"loop_fp32_s{S3_SMOKE_SEED}", "fp32", "loop", S3_SMOKE_SEED),
        run(f"loop_bf16_s{S3_SMOKE_SEED}", "bf16", "loop", S3_SMOKE_SEED),
        run(f"fla_bf16_s{S3_SMOKE_SEED}", "bf16", "fla", S3_SMOKE_SEED))
    check(l32, l16, lfla, n32, n16, nfla)
    _dump("teacher_on_train_a3_smoke", {
        "smoke": True, "counted": False, "note": "A3 code-path smoke: no verdict; never read as S3 or PARITY",
        "seed": S3_SMOKE_SEED, "steps": S3_SMOKE_STEPS, "env": _run_env(), "fla_calls": nfla,
        "wall_s": {"loop_fp32": t32, "loop_bf16": t16, "fla_bf16": tfla}, "started": t0,
        "compute_apps_start": apps0, "compute_apps_end": _apps_snapshot(), "kernel_bias_fails": bias["fails"],
        "loss_loop_fp32": l32.tolist(), "loss_loop_bf16": l16.tolist(), "loss_fla_bf16": lfla.tolist()})


def _s3_a3(E, run, check):
    """S3 under amendment A3 (prereg 7.1): look 1 = six seeds; look 2 (only if look 1 is undecided) = six more;
    verdict by E.s3_a3_verdict. Every seed records the compute-apps list at its start and end; under
    BRAIN_GPU_EXCLUSIVE=1 another GPU job at either point makes the run UNDEFINED. A partial file (not a verdict)
    is written after each seed and resumed by the next attempt; teacher_on_train.json is written only with a verdict."""
    env = _run_env()
    final = _a3_out("teacher_on_train")
    if final and os.path.exists(final):   # a stale record (e.g. run 3's A1 file) must not sit beside an A3 attempt
        ts = time.strftime("%Y%m%dT%H%M%S")
        os.replace(final, final[:-5] + f".stale_{ts}.json")
        if os.path.exists(final + ".prov.json"):
            os.replace(final + ".prov.json", final[:-5] + f".stale_{ts}.json.prov.json")
    runs, meta, resumed = _a3_resume(env)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")

    def partial(extra=None):
        _dump(A3_PARTIAL, dict({"amendment": "A3", "steps": S3_STEPS, "cfg": S3_CFG, "env": env,
                                "done_seeds": sorted(runs), "runs": runs, "meta": meta, "resumed": resumed,
                                "note": "incomplete: not a verdict (prereg 7.1 A3 item 6: UNDEFINED until the "
                                        "registered seeds finish)"}, **(extra or {})))

    def seeds(todo):
        for seed in todo:
            if seed in runs:
                continue
            _gpu_gate()                                   # exclusive mode: re-checks for another GPU job per seed
            apps0, t0 = _apps_snapshot(), time.strftime("%Y-%m-%dT%H:%M:%S")
            (l32, n32, t32), (l16, n16, t16), (lfla, nfla, tfla) = (
                run(f"loop_fp32_s{seed}", "fp32", "loop", seed), run(f"loop_bf16_s{seed}", "bf16", "loop", seed),
                run(f"fla_bf16_s{seed}", "bf16", "fla", seed))
            apps1 = _apps_snapshot()
            if _exclusive():                              # a job that started mid-seed and is still there
                jobs = _other_gpu_jobs(apps1, os.getpid())
                if jobs:
                    _undefined(f"UNDEFINED: GPU not free at the end of seed {seed} (BRAIN_GPU_EXCLUSIVE=1, "
                               f"amendment A3): other GPU jobs {jobs}")
            check(l32, l16, lfla, n32, n16, nfla)
            runs[seed] = {"loop_fp32": l32.tolist(), "loop_bf16": l16.tolist(), "fla_bf16": lfla.tolist()}
            meta[seed] = {"fla_calls": nfla, "wall_s": {"loop_fp32": t32, "loop_bf16": t16, "fla_bf16": tfla},
                          "started": t0, "compute_apps_start": apps0, "compute_apps_end": apps1}
            partial()

    try:
        bias = _kernel_bias_out()   # A3 gates a shift above about 0.03 only: the per-layer check is part of the gate
        seeds(E.S3_A3_SEEDS)
        v = E.s3_a3_verdict({s: runs[s] for s in E.S3_A3_SEEDS})
        if v["decision"] == "extend":
            seeds(E.S3_A3_EXT_SEEDS)
            v = E.s3_a3_verdict(runs)
    except BaseException as e:                            # OOM, gate breach, a failed check: UNDEFINED, resumable
        partial({"undefined": f"{type(e).__name__}: {str(e)[:400]}"})
        raise
    used = {s: runs[s] for s in v["seeds"]}
    out = {"amendment": "A3", "steps": S3_STEPS, "cfg": S3_CFG, "seeds": v["seeds"], "runs": used,
           "meta": {s: meta[s] for s in v["seeds"]}, "env": env, "resumed": resumed, "s3_a3": v,
           "kernel_bias": bias, "kernel_bias_pass": not bias["fails"],
           "parity_rule": "S3 decision pass AND the per-layer kernel-bias check passes (A3 gates only a loss shift above "
                          "about 0.03)", "fails": v["fails"] + [f"per-layer kernel bias: {f}" for f in bias["fails"]], "gpu_exclusive": _exclusive(), "valid_host": "workstation RTX 3090 only",
           "rule": f"equivalence: the 95% t CI (df {v['n'] - 1}) of the seed-mean signed "
                   f"last-{E.S3_A3_LAST} loss difference (fla bf16 - loop bf16) lies inside +-{E.S3_A3_CAP}, and "
                   f"seed-mean mean|d loss| <= {E.S3_A3_ABS_X} x the seed-mean floor (loop bf16 - loop fp32); "
                   f"look 2 (seeds {list(E.S3_A3_EXT_SEEDS)} added) only if look 1 is undecided"}
    _dump("teacher_on_train", out)
    if final:                                             # sidecar for tools/where_ran.py
        with open(final + ".prov.json", "w") as f:
            json.dump({"host": env["host"], "started": started, "git_sha": env["git_sha"],
                       "git_dirty": env["git_dirty"], "argv": list(sys.argv), "runner": "pytest S3 A3",
                       "artifact": final, "env": env}, f, indent=1)
        part = _a3_out(A3_PARTIAL)
        if os.path.exists(part):
            os.remove(part)
    assert not bias["fails"], "A3: the per-layer kernel-bias check failed (a hard condition): " + "; ".join(bias["fails"])
    assert v["pass"], f"A3 S3 decision {v['decision']}: " + "; ".join(v["fails"]) + \
        f"\n{json.dumps({k: v[k] for k in v if k != 'per_seed'})}"


def test_gpu_spikes_on_training_run_teacher(tmp_path, monkeypatch):
    """S3 (amendment A1): 50 optimizer steps of the real train() (arm a, seed 7, teacher-initialised spiking student,
    per-block checkpointing, teacher targets through the same kernel) with the loop fp32, the loop bf16 AMP (the floor
    between them) and fla bf16 AMP with bf16 kernel inputs (the E1 config), compared with the loop bf16 AMP.
    With BRAIN_S3_A3=1 (amendment A3): the same three runs at each of the six seeds E.S3_A3_SEEDS, judged by
    E.s3_a3_verdict (paired over seeds). With BRAIN_S3_A3=1 and BRAIN_S1_REPEAT=1 (the A2 S1 repeat), S3 is not
    re-measured: the first A3 run's verdict (kept by the launcher in rerun_draw1/) is re-scored and carried."""
    _gpu_gate()
    from brain.experiments import spiking_twin_e1 as E
    a3 = os.environ.get("BRAIN_S3_A3") == "1"
    smoke = _a3_smoke_mode()
    assert a3 or not smoke, "BRAIN_S3_A3_SMOKE=1 needs BRAIN_S3_A3=1"
    steps = S3_SMOKE_STEPS if smoke else S3_STEPS
    if a3 and not smoke and os.environ.get("BRAIN_S1_REPEAT") == "1":
        prior = os.path.join(os.environ.get("BRAIN_PARITY_OUT", ""), "rerun_draw1", "teacher_on_train.json")
        _need_file(prior)
        with open(prior) as f:
            d = json.load(f)
        assert d.get("amendment") == "A3", f"{prior}: the A2 repeat carries an A3 S3 verdict only"
        assert isinstance(d.get("kernel_bias"), dict) and not d["kernel_bias"]["fails"], \
            f"{prior}: the A3 record must carry a passing per-layer kernel-bias check"
        v = E.s3_a3_verdict(d["runs"])
        assert (v["decision"], v["pass"]) == (d["s3_a3"]["decision"], d["s3_a3"]["pass"]), \
            "re-scored A3 verdict differs from the recorded one"
        _dump("teacher_on_train", dict(d, carried_from=prior))
        assert v["pass"], "; ".join(v["fails"])
        return
    c = _teacher()
    pool = _fineweb_pool(c.pipe)
    cfg = dict(E.CFG, **S3_CFG)
    calls, orig = [], SpikingTwin._wkv_fla

    def counted(self, *a, **k):
        calls.append(1)
        return orig(self, *a, **k)
    monkeypatch.setattr(SpikingTwin, "_wkv_fla", counted)
    L = c.n_layers

    def run(name, precision, wkv, seed=7):
        d = tmp_path / name
        d.mkdir()
        n0, t0 = len(calls), time.time()
        try:
            E.train("a", seed, str(d), device="cuda", precision=precision, max_steps=steps, cfg=cfg, cortex=c,
                    pools=(pool, None), log=lambda *a, **k: None, wkv=wkv, wkv_dtype=AMP_KERNEL_DTYPE)
            blob = torch.load(d / f"ckpt_a_s{seed}.pt", map_location="cpu", weights_only=False)
            losses = [row[1] for row in blob["losses"]]
            del blob
        finally:   # the resume ckpt (weights + AdamW, ~1-2 GB) sits in tmp_path, i.e. /tmp = RAM, charged to the
            shutil.rmtree(d, ignore_errors=True)   # memcap cgroup: A3's 18-36 runs would not fit; also on an error
        gc.collect()
        torch.cuda.empty_cache()
        return torch.tensor(losses, dtype=torch.float64), len(calls) - n0, time.time() - t0

    def check(l32, l16, lfla, n32, n16, nfla):
        assert n32 == n16 == 0
        # per step: teacher targets + student forward + the student's checkpoint recompute, L layers each
        assert nfla >= steps * 3 * L, f"fla ran {nfla} times in train(), expected >= {steps * 3 * L}"
        assert len(l32) == len(l16) == len(lfla) == steps
        assert bool(torch.isfinite(lfla).all())

    if smoke:
        _s3_a3_smoke(E, run, check)
        return
    if a3:
        _s3_a3(E, run, check)
        return

    (l32, n32, _), (l16, n16, _), (lfla, nfla, _) = (run("loop_fp32", "fp32", "loop"), run("loop_bf16", "bf16", "loop"),
                                                     run("fla_bf16", "bf16", "fla"))
    check(l32, l16, lfla, n32, n16, nfla)

    def diff(a, b):
        return {"loss_mean_abs": float((a - b).abs().mean()), "loss_last10": abs(float(a[-10:].mean() - b[-10:].mean()))}
    floor = diff(l16, l32)
    got = diff(lfla, l16)
    bar = {m: max(STAT_X * floor[m], 1e-5) for m in floor}
    out = {"steps": S3_STEPS, "cfg": S3_CFG, "fla_calls": nfla, "loss_loop_fp32": l32.tolist(),
           "loss_loop_bf16": l16.tolist(), "loss_fla_bf16": lfla.tolist(), "floor": floor,
           "fla_amp_vs_loop_amp": got, "bar": bar}
    fails = [f"{m} {v:.3g} > {bar[m]:.3g}" for m, v in got.items() if not v <= bar[m]]
    out["fails"] = fails
    _dump("teacher_on_train", out)
    assert not fails, "; ".join(fails) + f"\n{json.dumps({k: out[k] for k in ('floor', 'fla_amp_vs_loop_amp', 'bar')})}"


# ---------------------------------------------------------------------------------------------------- CPU (more)
def test_s1_windows_fixed_seed_distinct_and_held_apart_from_calibration():
    """A2: 64 eval windows drawn once by the fixed seed: reproducible, distinct, sorted, never a calibration window."""
    cal, ev = _s1_window_ids(489)            # 489 = the 513-token grid of the whole WT103 val file (rwkv vocab)
    assert cal == [0, 1] and ev == _s1_window_ids(489)[1]
    assert len(ev) == S1_WINDOWS == len(set(ev)) and ev == sorted(ev) and min(ev) >= S1_CALIB and max(ev) < 489
    assert _s1_window_ids(489, seed=S1_SEED + 1)[1] != ev
    with pytest.raises(AssertionError):
        _s1_window_ids(S1_WINDOWS + 1)


def test_s1_repeat_draw_fixed_disjoint_from_draw1_and_calibration():
    """A2 repeat: draw 2 is fixed by S1_REPEAT_SEED and shares no window with draw 1 or the calibration."""
    cal, ev1, ev2 = _s1_repeat_window_ids(489)
    assert ev1 == _s1_window_ids(489)[1] and (cal, ev1, ev2) == _s1_repeat_window_ids(489)
    assert len(ev2) == S1_WINDOWS == len(set(ev2)) and ev2 == sorted(ev2)
    assert not set(ev2) & set(ev1) and min(ev2) >= S1_CALIB and max(ev2) < 489


def _wins(means, seq=S1_SEQ):
    return torch.tensor(means, dtype=torch.float64)[:, None].expand(-1, seq).reshape(-1)


def test_s1_repeat_needs_draw2_and_pooled():
    """A2 repeat: S1-mean passes only if draw 2 AND the pooled 128 windows pass; draw 1 alone never decides."""
    g = torch.Generator().manual_seed(1)
    e = torch.randn(S1_WINDOWS, generator=g, dtype=torch.float64)
    e = (e - e.mean()) / e.std(unbiased=True)                    # window means with exactly mean 0, sd 1
    z = lambda m, sd: (m + sd * e).tolist()                      # mean m, window SE sd / 8
    ok, bad = z(0.0, 0.02), z(0.045, 0.2)                        # bad: CI includes 0 but |mean| > 0.03
    assert _s1_repeat_verdict(_wins(bad), _wins(ok))["draw1"]["pass"] is False
    r = _s1_repeat_verdict(_wins(bad), _wins(ok))
    assert r["draw2"]["pass"] and r["pooled"]["pass"] and r["pass"]          # draw 1 failed, the repeat decides
    assert _s1_repeat_verdict(_wins(z(0.06, 0.02)), _wins(ok))["pooled"]["pass"] is False   # pooled mean at 0.03, CI
    assert _s1_repeat_verdict(_wins(ok), _wins(bad))["pass"] is False        # draw 2 fails
    r = _s1_repeat_verdict(_wins(z(0.075, 0.15)), _wins(z(0.025, 0.15)))    # draw 2 passes, pooled mean 0.05 > cap
    assert r["draw2"]["pass"] and not r["pooled"]["pass"] and not r["pass"]
    assert abs(r["pooled"]["mean"] - (r["draw1"]["mean"] + r["draw2"]["mean"]) / 2) < 1e-12


def _iso(slopes, down, up):
    return {str(i): {"slope_d_on_y": s, "o_flips_abs_down": d, "o_flips_abs_up": u}
            for i, (s, d, u) in enumerate(zip(slopes, down, up))}


def test_kernel_bias_verdict_on_the_diagnosis_numbers():
    """A2 per-layer detector, on numbers of the size in bias_diagnosis.md: TF32 fp32 (slopes -2.9e-4..-9e-4, 63% of
    flips lower |count|) fails both parts; IEEE fp32 (slopes <= 1.5e-6, 10 flips: asymmetry recorded only) and bf16
    inputs (symmetric flips, slope not asserted) pass; each part fails alone."""
    tf32 = _kernel_bias_verdict(_iso([-2.9e-4, -9e-4], [6776, 6776], [3942, 3941]), ISO_SLOPE_MAX_FP32)
    assert not tf32["pass"] and len(tf32["fails"]) == 2
    ieee = _kernel_bias_verdict(_iso([-6.5e-8, -1.5e-6], [2, 2], [3, 3]), ISO_SLOPE_MAX_FP32)
    assert ieee["pass"] and not ieee["flip_asym_asserted"]
    assert _kernel_bias_verdict(_iso([4e-4, -9e-5], [33530, 33530], [33539, 33539]))["pass"]
    assert not _kernel_bias_verdict(_iso([1e-6, 2e-5], [3, 3], [3, 3]), ISO_SLOPE_MAX_FP32)["pass"]     # slope alone
    assert not _kernel_bias_verdict(_iso([1e-6, 1e-6], [540, 540], [460, 460]), ISO_SLOPE_MAX_FP32)["pass"]  # 0.54
    assert _kernel_bias_verdict(_iso([1e-6, 1e-6], [529, 0], [470, 0]))["pass"] is True   # 999 flips: recorded only


def test_s1_t_quantile_and_clustered_se():
    sp = pytest.importorskip("scipy.stats")
    assert abs(S1_T95 - sp.t.ppf(0.975, S1_WINDOWS - 1)) < 1e-12
    assert abs(S1_T95_POOLED - sp.t.ppf(0.975, 2 * S1_WINDOWS - 1)) < 1e-12
    g = torch.Generator().manual_seed(0)
    wm = torch.randn(S1_WINDOWS, generator=g, dtype=torch.float64)
    d = (wm[:, None] + 0.1 * torch.randn(S1_WINDOWS, S1_SEQ, generator=g, dtype=torch.float64)).reshape(-1)
    mean, se = _paired_mean(d, S1_WINDOWS)
    w = d.reshape(S1_WINDOWS, -1).mean(1)
    assert abs(mean - float(d.mean())) < 1e-12
    assert abs(se - float(w.std(unbiased=True)) / S1_WINDOWS ** 0.5) < 1e-12
    # the token-level SE would treat 32768 correlated tokens as independent and be about sqrt(512) x too small here
    assert se > 5 * float(d.std(unbiased=True)) / d.numel() ** 0.5


@pytest.mark.parametrize("mean,se,ok", [(0.0, 0.01, True), (0.02, 0.0101, True), (0.02, 0.0099, False),
                                        (-0.03, 0.02, True), (0.0301, 0.05, False), (-0.031, 0.05, False),
                                        (0.012, 0.005, False)])
def test_s1_mean_rule_needs_ci_through_zero_and_small_mean(mean, se, ok):
    """A2: pass only if the 95% CI includes 0 AND |mean| <= 0.03; each part fails alone (0.02 at SE 0.0099: CI
    excludes 0; 0.0301 / -0.031 at SE 0.05: CI includes 0 but over the cap)."""
    r = _s1_mean_verdict(mean, se)
    assert r["pass"] is ok
    assert r["ci_includes_0"] == (abs(mean) <= S1_T95 * se) and r["abs_mean_le_cap"] == (abs(mean) <= S1_MEAN_MAX)


class _NoisyLoop(SpikingTwin):
    """The loop with a kernel-sized relative perturbation (4e-5, the tiny spikes-off fla logits error) on its output
    and state: what fla's TF32 / reordered sums look like to the rest of the twin."""
    eps = 4e-5

    def _wkv_loop(self, *a):
        y, S = super()._wkv_loop(*a)
        g = torch.Generator().manual_seed(y.numel())
        return (y * (1 + self.eps * torch.randn(y.shape, generator=g, dtype=y.dtype)),
                S * (1 + self.eps * torch.randn(S.shape, generator=g, dtype=S.dtype)))


@pytest.mark.parametrize("T,seed,tseed,B", [(96, 5, 3, 3), (50, 7, 8, 2), (512, 7, 8, 2)],
                         ids=["tiny_on", "T50", "T512"])
def test_spike_counts_absorb_small_kernel_differences(T, seed, tseed, B):
    """Why the 11-27 GPU run saw fla logits bit-equal to the loop on the tiny cortex with spikes on although the kernel
    ran (its call count passed): the same cortex and tokens, a kernel-sized perturbation of the WKV output changes the
    spikes-off logits but not one spike count downstream, so the spikes-on logits stay bit-equal; the graded state
    differs. Not a bypass."""
    m = _Model(C=64, H=2, L=2, hid=128, V=256, r=8, seed=seed)
    toks = torch.randint(0, 256, (B, T), generator=torch.Generator().manual_seed(tseed))
    for spikes in (False, True):
        a, b = SpikingTwin(_CudaCortex(m), spikes=spikes), _NoisyLoop(_CudaCortex(m), spikes=spikes)
        a.calibrate([toks[:1]])
        b.theta = dict(a.theta)
        with torch.no_grad():
            la, sa = a.forward_batch(toks)
            lb, sb = b.forward_batch(toks)
        assert not torch.equal(sa[1], sb[1])
        assert torch.equal(la, lb) == spikes


def test_e1_train_refuses_fp32_kernel_inputs_under_amp(tmp_path):
    import numpy as np
    from brain.experiments import spiking_twin_e1 as E
    pools = (np.arange(4096) % 100, np.arange(4096) % 100)
    with pytest.raises(SystemExit, match="wkv-dtype bf16 only"):
        E.train("a", 7, str(tmp_path), device="cuda", precision="bf16", cortex=_Cortex(), pools=pools, max_steps=1,
                wkv="fla", wkv_dtype="fp32")
    import inspect
    assert inspect.signature(E.train).parameters["wkv_dtype"].default == "bf16"


def test_e1_train_flag_defaults_to_loop_and_fla_refuses_cpu(tmp_path):
    import numpy as np
    from brain.experiments import spiking_twin_e1 as E
    import inspect
    assert inspect.signature(E.train).parameters["wkv"].default == "loop"
    pools = (np.arange(4096) % 100, np.arange(4096) % 100)
    with pytest.raises(SystemExit, match="CUDA only"):
        E.train("a", 7, str(tmp_path), device="cpu", cortex=_Cortex(), pools=pools, max_steps=1, wkv="fla")


# ---------------------------------------------------------------------------------------------------- CPU (A3)
def _a3_runs(d_last, noise_first=0.0, floor=0.02, seeds=None, steps=S3_STEPS):
    """Synthetic per-seed losses: loop fp32 = a falling curve; loop bf16 = + floor (constant); fla = loop bf16 +
    d_last on the last 10 steps, and +/- noise_first alternating on the first 40 (cancels in the mean, not in |d|)."""
    from brain.experiments import spiking_twin_e1 as E
    if seeds is None:
        seeds = list(E.S3_A3_SEEDS) if len(d_last) == 6 else list(E.S3_A3_SEEDS + E.S3_A3_EXT_SEEDS)
    runs = {}
    for s, d in zip(seeds, d_last):
        l32 = [4.0 - 2.0 * i / steps + 0.01 * ((i * s) % 7) for i in range(steps)]
        l16 = [x + floor for x in l32]
        lf = [x + (noise_first * (1 if i % 2 else -1) if i < steps - 10 else d) for i, x in enumerate(l16)]
        runs[s] = {"loop_fp32": l32, "loop_bf16": l16, "fla_bf16": lf}
    return runs


LOOK1_WIDE = [0.05, -0.03, 0.04, -0.02, 0.03, 0.0]        # mean 0.012, CI too wide for +-0.03 at n 6: extend


def test_s3_a3_constants_fixed_before_data():
    """A3: six new seeds plus six registered extension seeds (not A1's seed 7, not the E1 science seeds), t quantiles
    for look 1 (95%, df 5) and look 2 (95%, df 11; revision 2: 97.5% quantile at both), cap = A2's 0.03."""
    from brain.experiments import spiking_twin_e1 as E
    assert E.S3_A3_SEEDS == (8, 9, 10, 11, 12, 13) and E.S3_A3_EXT_SEEDS == (14, 15, 16, 17, 18, 19)
    both = set(E.S3_A3_SEEDS) | set(E.S3_A3_EXT_SEEDS)
    assert len(both) == 12 and 7 not in both and not both & set(E.SEEDS)
    assert E.S3_A3_CAP == S1_MEAN_MAX == 0.03 and E.S3_A3_LAST == 10 and E.S3_A3_ABS_X == STAT_X
    sp = pytest.importorskip("scipy.stats")
    assert abs(E.S3_A3_T_EQ[1] - sp.t.ppf(0.975, 5)) < 1e-9 and abs(E.S3_A3_T_EQ[2] - sp.t.ppf(0.975, 11)) < 1e-9
    assert abs(E.S3_A3_T95[1] - sp.t.ppf(0.975, 5)) < 1e-9 and abs(E.S3_A3_T95[2] - sp.t.ppf(0.975, 11)) < 1e-9


def test_s3_a3_verdict_look1_outcomes():
    from brain.experiments import spiking_twin_e1 as E
    ok = E.s3_a3_verdict(_a3_runs([0.01, -0.01, 0.005, -0.005, 0.0, 0.002]))
    assert ok["decision"] == "pass" and ok["pass"] and ok["look"] == 1 and not ok["offset_resolved"]
    assert abs(ok["mean_d_last"] - 0.002 / 6) < 1e-12 and ok["fails"] == []
    assert all(abs(p["floor_last"] - 0.02) < 1e-12 for p in ok["per_seed"].values())
    off = E.s3_a3_verdict(_a3_runs([0.011, 0.012, 0.013, 0.012, 0.011, 0.013]))   # a small, resolved, sub-cap offset
    assert off["decision"] == "pass" and off["offset_resolved"] and not off["ci95_includes_0"]
    ext = E.s3_a3_verdict(_a3_runs(LOOK1_WIDE))
    assert ext["decision"] == "extend" and not ext["pass"] and ext["fails"] == []
    out = E.s3_a3_verdict(_a3_runs([0.05, 0.051, 0.052, 0.05, 0.049, 0.05]))         # a shift beyond the cap
    assert out["decision"] == "fail" and out["ci_eq_outside_cap"] and len(out["fails"]) == 1
    ab = E.s3_a3_verdict(_a3_runs([0.0] * 6, noise_first=0.2))                       # last 10 equal, |d| large
    assert ab["decision"] == "fail" and ab["ci_eq_inside_cap"] and not ab["mean_abs_pass"] and len(ab["fails"]) == 1
    edge = E.s3_a3_verdict(_a3_runs([0.0299] * 6))                                    # SD 0: CI = mean, inside
    assert edge["decision"] == "pass"
    assert E.s3_a3_verdict(_a3_runs([0.0301] * 6))["decision"] == "fail"


def test_s3_a3_verdict_look2_outcomes():
    from brain.experiments import spiking_twin_e1 as E
    p = E.s3_a3_verdict(_a3_runs(LOOK1_WIDE + [-0.01, 0.0, -0.005, 0.005, -0.01, 0.0]))
    assert p["look"] == 2 and p["n"] == 12 and p["decision"] == "pass" and p["t_eq"] == E.S3_A3_T_EQ[2]
    ns = E.s3_a3_verdict(_a3_runs(LOOK1_WIDE + [0.06, -0.05, 0.05, -0.04, 0.04, -0.03]))
    assert ns["decision"] == "not_shown" and not ns["pass"] and ns["abs_mean_le_cap"] and len(ns["fails"]) == 1
    hi1 = [0.05, 0.02, 0.04, 0.03, 0.035, 0.01]
    assert E.s3_a3_verdict(_a3_runs(hi1))["decision"] == "extend"
    f = E.s3_a3_verdict(_a3_runs(hi1 + [0.04, 0.03, 0.035, 0.03, 0.04, 0.025]))      # mean 0.032 > cap at look 2
    assert f["decision"] == "fail" and not f["ci_eq_outside_cap"] and not f["abs_mean_le_cap"]


def test_s3_a3_only_registered_seed_sets_can_be_scored():
    from brain.experiments import spiking_twin_e1 as E
    with pytest.raises(ValueError, match="registered seeds"):
        E.s3_a3_verdict(_a3_runs([0.0], seeds=[7]))                                  # run 3's seed alone
    with pytest.raises(ValueError, match="registered seeds"):
        E.s3_a3_verdict(_a3_runs([0.0] * 5, seeds=list(E.S3_A3_SEEDS[:5])))          # a subset
    with pytest.raises(ValueError, match="registered seeds"):                         # look 1 + part of the extension
        E.s3_a3_verdict(_a3_runs([0.0] * 9, seeds=list(E.S3_A3_SEEDS + E.S3_A3_EXT_SEEDS[:3])))
    with pytest.raises(ValueError, match="registered seeds"):                         # the extension alone
        E.s3_a3_verdict(_a3_runs([0.0] * 6, seeds=list(E.S3_A3_EXT_SEEDS)))
    bad = _a3_runs([0.0] * 6)
    bad[8]["fla_bf16"] = bad[8]["fla_bf16"][:-1]
    with pytest.raises(ValueError, match="equal length"):
        E.s3_a3_verdict(bad)


def test_s3_a3_rescore_cli_reads_json_with_string_keys(tmp_path, capsys):
    """The GPU test's JSON (seed keys become strings) re-scores to the recorded verdict; a non-A3 record is refused."""
    from brain.experiments import spiking_twin_e1 as E
    runs = _a3_runs([0.01, -0.01, 0.005, -0.005, 0.0, 0.002])
    v = E.s3_a3_verdict(runs)
    p = tmp_path / "teacher_on_train.json"
    p.write_text(json.dumps({"amendment": "A3", "runs": runs, "s3_a3": v}))
    E.main(["s3a3", "--json", str(p)])
    assert json.loads(capsys.readouterr().out)["pass"] is True
    p.write_text(json.dumps({"amendment": "A3", "runs": runs, "s3_a3": dict(v, decision="fail", **{"pass": False})}))
    with pytest.raises(SystemExit, match="differs"):
        E.main(["s3a3", "--json", str(p)])
    p.write_text(json.dumps({"steps": 50, "fails": ["loss_last10 0.0265 > 0.0211"]}))       # an A1 record
    with pytest.raises(SystemExit, match="not an A3"):
        E.main(["s3a3", "--json", str(p)])


NVSMI = ("2508, /usr/bin/kwin_wayland\n"
         "3170, /usr/lib/vesktop/vesktop --type=gpu-process --gpu-preferences=WAAAcudaAAApythonAA==\n"
         "144462, /home/u/.venv/bin/python\n"
         "999, /usr/bin/llama-server\n")


def test_exclusive_gate_off_by_default_and_counts_only_job_executables(monkeypatch):
    monkeypatch.delenv("BRAIN_GPU_EXCLUSIVE", raising=False)
    assert _exclusive() is False
    jobs = _other_gpu_jobs(NVSMI, pid=123)
    assert [j.split(",")[0] for j in jobs] == ["144462", "999"]        # desktop apps and their flags never count
    assert [j.split(",")[0] for j in _other_gpu_jobs(NVSMI, pid=144462)] == ["999"]   # this process never counts
    assert _other_gpu_jobs("2508, /usr/bin/kwin_wayland\n", pid=1) == []


def test_exclusive_gate_rechecks_before_each_case(monkeypatch):
    """BRAIN_GPU_EXCLUSIVE=1: a job that appears after the session gate passed is caught by the next case, as
    UNDEFINED (a FAIL under BRAIN_REQUIRE_GPU=1, so no PARITY_OK), before any GPU work."""
    monkeypatch.setenv("BRAIN_GPU_EXCLUSIVE", "1")
    monkeypatch.setenv("BRAIN_REQUIRE_GPU", "1")
    monkeypatch.setitem(_GATE, "why", None)                             # the session gate passed earlier
    monkeypatch.setattr(sys.modules[__name__], "_compute_apps", lambda: NVSMI)
    with pytest.raises(pytest.fail.Exception, match="UNDEFINED: GPU not free"):
        _gpu_gate()


def test_run_env_records_host_versions_and_code_hash():
    import socket
    env = _run_env()
    assert env["host"] == socket.gethostname() and len(env["code_sha256"]) == 64 and env["torch"] == torch.__version__
    assert {"gpu", "triton", "fla-core", "git_sha", "git_dirty", "triton_f32_default"} <= set(env)
    assert _run_env()["code_sha256"] == env["code_sha256"]


def _fake_s3(monkeypatch, tmp_path, d_fla=0.0, d_by_seed=None, apps=None, bias=None):
    """Drive test_gpu_spikes_on_training_run_teacher on CPU: the gate, teacher, pool and train() are stubs that write
    the same ckpt blob train() writes; fla runs call the (counted) kernel hook as often as the real one would.
    d_by_seed: {seed: signed last-10 shift of fla}; apps: a callable giving the compute-apps text per call."""
    import numpy as np
    from brain.experiments import spiking_twin_e1 as E
    mod = sys.modules[__name__]

    class _T:
        n_layers, pipe = 2, None
    monkeypatch.setattr(mod, "_gpu_gate", lambda: None)
    monkeypatch.setattr(mod, "_kernel_bias_out", lambda: dict(bias or {"fails": []}))
    monkeypatch.setattr(mod, "_teacher", lambda: _T())
    monkeypatch.setattr(mod, "_fineweb_pool", lambda pipe: np.arange(10))
    monkeypatch.setattr(mod, "_compute_apps", apps or (lambda: "2508, /usr/bin/kwin_wayland"))
    monkeypatch.setattr(SpikingTwin, "_wkv_fla", lambda self, *a, **k: None)
    seen = []

    def fake_train(arm, seed, out_dir, device, precision, max_steps, cfg, cortex, pools, log, wkv, wkv_dtype):
        seen.append((seed, precision, wkv))
        if wkv == "fla":
            for _ in range(max_steps * 3 * cortex.n_layers):
                SpikingTwin._wkv_fla(None)
        off = {"fp32": 0.0, "bf16": 0.02}[precision]
        losses = []
        for i in range(max_steps):
            x = 3.0 - i * 0.02 + 0.01 * ((i * seed) % 5) + off
            if wkv == "fla":
                x += d_by_seed[seed] if (d_by_seed and i >= max_steps - 10) else d_fla * (1 + 0.1 * (seed % 3))
            losses.append([i + 1, x, 0.0, 0.0])
        torch.save({"losses": losses}, os.path.join(out_dir, f"ckpt_{arm}_s{seed}.pt"))
    monkeypatch.setattr(E, "train", fake_train)
    out = tmp_path / "parity"
    monkeypatch.setenv("BRAIN_PARITY_OUT", str(out))
    (tmp_path / "w").mkdir(parents=True)
    return out, seen


def _s3(tmp_path, monkeypatch):
    test_gpu_spikes_on_training_run_teacher(tmp_path / "w", monkeypatch)


def test_s3_case_default_keeps_a1_rule_on_seed_7(monkeypatch, tmp_path):
    monkeypatch.delenv("BRAIN_S3_A3", raising=False)
    out, seen = _fake_s3(monkeypatch, tmp_path)
    _s3(tmp_path, monkeypatch)
    assert [s for s, _, _ in seen] == [7, 7, 7]
    d = json.loads((out / "teacher_on_train.json").read_text())
    assert "amendment" not in d and set(d["bar"]) == {"loss_mean_abs", "loss_last10"} and d["fails"] == []
    assert list((tmp_path / "w").iterdir()) == []                      # each run's ckpt dir is removed


def test_s3_case_a3_runs_six_seeds_writes_verdict_and_repeat_carries_it(monkeypatch, tmp_path):
    from brain.experiments import spiking_twin_e1 as E
    monkeypatch.setenv("BRAIN_S3_A3", "1")
    monkeypatch.delenv("BRAIN_S1_REPEAT", raising=False)
    out, seen = _fake_s3(monkeypatch, tmp_path)
    out.mkdir()
    (out / "teacher_on_train.json").write_text(json.dumps({"steps": 50, "fails": ["run 3, A1"]}))   # stale A1 file
    _s3(tmp_path, monkeypatch)
    assert [s for s, _, _ in seen] == [s for s in E.S3_A3_SEEDS for _ in range(3)]
    d = json.loads((out / "teacher_on_train.json").read_text())
    assert d["amendment"] == "A3" and d["s3_a3"]["decision"] == "pass" and d["s3_a3"]["look"] == 1
    assert sorted(map(int, d["runs"])) == list(E.S3_A3_SEEDS) and d["env"]["host"]
    assert all("compute_apps_start" in m and "compute_apps_end" in m for m in d["meta"].values())
    prov = json.loads((out / "teacher_on_train.json.prov.json").read_text())        # tools/where_ran.py reads this
    assert prov["host"] == d["env"]["host"] and prov["started"]
    assert [p.name for p in out.glob("teacher_on_train.stale_*.json")] and not (out / f"{A3_PARTIAL}.json").exists()
    # the A2 S1 repeat: S3 is not re-measured, the first A3 verdict is re-scored and carried
    (out / "rerun_draw1").mkdir()
    (out / "teacher_on_train.json").rename(out / "rerun_draw1" / "teacher_on_train.json")
    monkeypatch.setenv("BRAIN_S1_REPEAT", "1")
    seen.clear()
    _s3(tmp_path, monkeypatch)
    assert seen == []
    assert json.loads((out / "teacher_on_train.json").read_text())["carried_from"].endswith("rerun_draw1/teacher_on_train.json")


def test_s3_case_a3_fails_a_shift_beyond_the_cap_and_passes_a_small_offset(monkeypatch, tmp_path):
    """A kernel that shifts the late training loss by about 0.04 on every seed fails A3; a steady 0.012 offset
    (under half the cap) passes and is recorded as a resolved offset."""
    monkeypatch.setenv("BRAIN_S3_A3", "1")
    monkeypatch.delenv("BRAIN_S1_REPEAT", raising=False)
    out, _ = _fake_s3(monkeypatch, tmp_path, d_fla=0.04)
    with pytest.raises(AssertionError, match="decision fail"):
        _s3(tmp_path, monkeypatch)
    d = json.loads((out / "teacher_on_train.json").read_text())
    assert d["s3_a3"]["decision"] == "fail" and d["s3_a3"]["ci_eq_outside_cap"]
    out2, _ = _fake_s3(monkeypatch, tmp_path / "b", d_fla=0.012)
    _s3(tmp_path / "b", monkeypatch)
    v = json.loads((out2 / "teacher_on_train.json").read_text())["s3_a3"]
    assert v["decision"] == "pass" and v["offset_resolved"]


def test_s3_case_a3_extends_to_twelve_seeds_when_look1_is_undecided(monkeypatch, tmp_path):
    from brain.experiments import spiking_twin_e1 as E
    monkeypatch.setenv("BRAIN_S3_A3", "1")
    monkeypatch.delenv("BRAIN_S1_REPEAT", raising=False)
    ds = dict(zip(E.S3_A3_SEEDS + E.S3_A3_EXT_SEEDS, LOOK1_WIDE + [-0.01, 0.0, -0.005, 0.005, -0.01, 0.0]))
    out, seen = _fake_s3(monkeypatch, tmp_path, d_by_seed=ds)
    _s3(tmp_path, monkeypatch)
    assert [s for s, _, _ in seen][::3] == list(E.S3_A3_SEEDS + E.S3_A3_EXT_SEEDS)
    v = json.loads((out / "teacher_on_train.json").read_text())["s3_a3"]
    assert v["look"] == 2 and v["decision"] == "pass"


def test_s3_case_a3_mid_run_gpu_job_is_undefined_and_resumes(monkeypatch, tmp_path):
    """BRAIN_GPU_EXCLUSIVE=1: a GPU job seen at the end of a seed makes the run UNDEFINED (no teacher_on_train.json,
    the partial file says why); the next attempt keeps the finished seeds and runs only the rest."""
    from brain.experiments import spiking_twin_e1 as E
    monkeypatch.setenv("BRAIN_S3_A3", "1")
    monkeypatch.setenv("BRAIN_GPU_EXCLUSIVE", "1")
    monkeypatch.setenv("BRAIN_REQUIRE_GPU", "1")
    monkeypatch.delenv("BRAIN_S1_REPEAT", raising=False)
    n = {"k": 0}

    def apps():                       # two calls per seed (start, end): the 6th is the end of seed 10, busy
        n["k"] += 1
        return NVSMI if n["k"] == 6 else "2508, /usr/bin/kwin_wayland"
    out, seen = _fake_s3(monkeypatch, tmp_path, apps=apps)
    with pytest.raises(pytest.fail.Exception, match="UNDEFINED: GPU not free at the end of seed 10"):
        _s3(tmp_path, monkeypatch)
    assert not (out / "teacher_on_train.json").exists()
    part = json.loads((out / f"{A3_PARTIAL}.json").read_text())
    assert part["done_seeds"] == [8, 9] and "UNDEFINED" in part["undefined"]
    seen.clear()
    n["k"] = 100
    _s3(tmp_path, monkeypatch)
    assert [s for s, _, _ in seen][::3] == list(E.S3_A3_SEEDS[2:])
    d = json.loads((out / "teacher_on_train.json").read_text())
    assert d["s3_a3"]["decision"] == "pass" and "resumed seeds [8, 9]" in d["resumed"]


# ---------------------------------------------------------------------------------------------------- CPU (A3, revision 2)
def _a3_power(sd, shift, n_draw=400_000, seed=1, t1=None, t2=None, cap=0.03):
    """Planning simulation behind the prereg's A3 power table: per-seed D ~ N(shift, sd), condition (c) assumed to hold.
    Returns (pass, fail, not_shown, look2_needed). Vectorised copy of E.s3_a3_verdict's CI logic (checked against it)."""
    import numpy as np
    from brain.experiments import spiking_twin_e1 as E
    t1 = E.S3_A3_T_EQ[1] if t1 is None else t1
    t2 = E.S3_A3_T_EQ[2] if t2 is None else t2
    d = np.random.default_rng(seed).normal(shift, sd, (n_draw, 12))

    def ci(x, t):
        m = x.mean(1)
        se = x.std(1, ddof=1) / np.sqrt(x.shape[1])
        return m, m - t * se, m + t * se
    m, lo, hi = ci(d[:, :6], t1)
    out1 = (lo > cap) | (hi < -cap)
    in1 = (lo >= -cap) & (hi <= cap) & ~out1
    ext = ~out1 & ~in1
    m2, lo2, hi2 = ci(d, t2)
    out2 = (lo2 > cap) | (hi2 < -cap) | (np.abs(m2) > cap)
    in2 = (lo2 >= -cap) & (hi2 <= cap) & ~out2
    return (float((in1 | (ext & in2)).mean()), float((out1 | (ext & out2)).mean()),
            float((ext & ~out2 & ~in2).mean()), float(ext.mean()))


def test_a3_alpha_is_a_95_percent_ci_at_both_looks():
    """Revision 2 (skeptic review 2): the 97.5% t quantile at both looks, so the equivalence CI is a 95% CI throughout
    (not 90% at look 1), and the planning simulation that the prereg's power table prints reproduces its numbers."""
    from brain.experiments import spiking_twin_e1 as E
    sp = pytest.importorskip("scipy.stats")
    assert E.S3_A3_T_EQ == E.S3_A3_T95 and abs(E.S3_A3_T_EQ[1] - sp.t.ppf(0.975, 5)) < 1e-12
    assert E.S3_A3_T_EQ[1] > sp.t.ppf(0.95, 5) and E.S3_A3_T_EQ[1] > E.S3_A3_T_EQ[2]
    # the vectorised CI logic is the verdict's: same decision on random draws
    import numpy as np
    rng = np.random.default_rng(5)
    for sd, shift in [(0.012, 0.0), (0.025, 0.03), (0.05, 0.02), (0.012, 0.045), (0.02, 0.026)]:
        for _ in range(6):
            ds = rng.normal(shift, sd, 12)
            v = E.s3_a3_verdict(_a3_runs(list(ds[:6])))
            if v["decision"] == "extend":
                v = E.s3_a3_verdict(_a3_runs(list(ds)))
            # re-implement the decision from _a3_power's logic on this one draw
            ci = lambda x, t: (x.mean() - t * x.std(ddof=1) / len(x) ** 0.5, x.mean() + t * x.std(ddof=1) / len(x) ** 0.5)
            lo, hi = ci(ds[:6], E.S3_A3_T_EQ[1])
            if lo > 0.03 or hi < -0.03:
                want = "fail"
            elif lo >= -0.03 and hi <= 0.03:
                want = "pass"
            else:
                lo, hi = ci(ds, E.S3_A3_T_EQ[2])
                want = ("fail" if lo > 0.03 or hi < -0.03 or abs(ds.mean()) > 0.03 else
                        "pass" if lo >= -0.03 and hi <= 0.03 else "not_shown")
            assert v["decision"] == want
    # the prereg table (400k draws there; 60k here), revision 2 numbers
    p = lambda sd, sh: _a3_power(sd, sh, n_draw=60_000)
    assert p(0.012, 0.0)[0] > 0.999 and p(0.012, 0.013)[0] > 0.98
    assert abs(p(0.012, 0.03)[0] - 0.043) < 0.01 and abs(p(0.012, 0.0265)[0] - 0.187) < 0.02
    assert abs(p(0.025, 0.0)[0] - 0.936) < 0.01 and abs(p(0.025, 0.0)[3] - 0.595) < 0.012
    assert abs(p(0.05, 0.0)[1] - 0.038) < 0.008
    # a shift at the cap passes ~4% at most, and a true 0.0265 shift passes 3-19% (review 2 quoted 5-23% for the 90% look 1)
    assert all(p(sd, 0.03)[0] < 0.07 for sd in (0.012, 0.025, 0.05))
    assert 0.02 < p(0.05, 0.0265)[0] < p(0.012, 0.0265)[0] < 0.21


def test_s3_a3_bias_check_is_a_hard_condition(monkeypatch, tmp_path):
    """Item 2: A3 gates a loss shift above about 0.03 only, so a failing per-layer kernel-bias check fails the A3 S3 case
    even when the S3 statistic passes; the record carries both; a passing check is recorded; default S3 never runs it."""
    monkeypatch.setenv("BRAIN_S3_A3", "1")
    monkeypatch.delenv("BRAIN_S1_REPEAT", raising=False)
    bad = {"fails": ["fla_fp32: max |slope| 0.00029 > 1e-05"], "fla_fp32": {"pass": False}}
    out, _ = _fake_s3(monkeypatch, tmp_path, d_fla=0.0, bias=bad)
    with pytest.raises(AssertionError, match="per-layer kernel-bias check failed"):
        _s3(tmp_path, monkeypatch)
    d = json.loads((out / "teacher_on_train.json").read_text())
    assert d["s3_a3"]["decision"] == "pass" and d["kernel_bias_pass"] is False and d["kernel_bias"]["fails"]
    assert any("per-layer kernel bias" in f for f in d["fails"])
    out2, _ = _fake_s3(monkeypatch, tmp_path / "b")
    _s3(tmp_path / "b", monkeypatch)
    d2 = json.loads((out2 / "teacher_on_train.json").read_text())
    assert d2["kernel_bias_pass"] is True and d2["kernel_bias"] == {"fails": []} and d2["s3_a3"]["pass"]
    # the A2 S1 repeat carries an A3 verdict only if its per-layer check passed
    (out / "rerun_draw1").mkdir()
    (out / "teacher_on_train.json").rename(out / "rerun_draw1" / "teacher_on_train.json")
    monkeypatch.setenv("BRAIN_S1_REPEAT", "1")
    monkeypatch.setenv("BRAIN_PARITY_OUT", str(out))
    with pytest.raises(AssertionError, match="passing per-layer kernel-bias"):
        _s3(tmp_path, monkeypatch)
    # default (non-A3) path: the per-layer check is not part of S3
    monkeypatch.delenv("BRAIN_S3_A3", raising=False)
    monkeypatch.delenv("BRAIN_S1_REPEAT", raising=False)
    out3, seen = _fake_s3(monkeypatch, tmp_path / "c")
    monkeypatch.setattr(sys.modules[__name__], "_kernel_bias_out", lambda: pytest.fail("default S3 must not run it"))
    _s3(tmp_path / "c", monkeypatch)
    assert "kernel_bias" not in json.loads((out3 / "teacher_on_train.json").read_text())


def test_s3_a3_smoke_runs_one_unregistered_seed_in_its_own_dir_and_counts_nothing(monkeypatch, tmp_path):
    """Item 6: BRAIN_S3_A3_SMOKE=1 runs the A3 path on one unregistered seed for 5 steps, writes only
    teacher_on_train_a3_smoke.json in a directory named a3smoke, forms no verdict, and refuses any other directory."""
    from brain.experiments import spiking_twin_e1 as E
    monkeypatch.setenv("BRAIN_S3_A3", "1")
    monkeypatch.setenv("BRAIN_S3_A3_SMOKE", "1")
    monkeypatch.delenv("BRAIN_S1_REPEAT", raising=False)
    _, seen = _fake_s3(monkeypatch, tmp_path)
    monkeypatch.setenv("BRAIN_PARITY_OUT", str(tmp_path / "parity"))
    with pytest.raises(AssertionError, match="a3smoke"):
        _s3(tmp_path, monkeypatch)
    assert seen == [] and not (tmp_path / "parity").exists()
    sm = tmp_path / "run" / "a3smoke"
    monkeypatch.setenv("BRAIN_PARITY_OUT", str(sm))
    _s3(tmp_path, monkeypatch)
    assert seen == [(7000, "fp32", "loop"), (7000, "bf16", "loop"), (7000, "bf16", "fla")]
    assert 7000 not in E.S3_A3_SEEDS + E.S3_A3_EXT_SEEDS
    d = json.loads((sm / "teacher_on_train_a3_smoke.json").read_text())
    assert d["smoke"] is True and d["counted"] is False and d["steps"] == 5 and len(d["loss_fla_bf16"]) == 5
    assert sorted(p.name for p in sm.iterdir()) == ["teacher_on_train_a3_smoke.json"]    # no verdict, no partial
    monkeypatch.delenv("BRAIN_S3_A3")
    with pytest.raises(AssertionError, match="needs BRAIN_S3_A3=1"):
        _s3(tmp_path, monkeypatch)


# ---- the launcher (bash), driven only through its functions or with a stub queue and a stub nvidia-smi; nothing queued
LAUNCHER = os.path.join(REPO_ROOT, "brain", "experiments", "results", "2026-11-27-spiking-twin-e1", "launch_3090.sh")
FLA_LIB_DEFAULT = "/home/dant123/Projects/sim/_scratch/pylib_fla"


def _stubs(tmp_path, smi_text):
    """A stub gpu_queue (records the command, queues nothing) and a stub nvidia-smi on a private PATH dir."""
    bindir = tmp_path / "bin"
    bindir.mkdir(parents=True, exist_ok=True)
    smi = bindir / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\ncat <<'EOF'\n{smi_text}\nEOF\n")
    smi.chmod(0o755)
    q = tmp_path / "stub_queue.sh"
    q.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" >> "{tmp_path}/queued.txt"\n')
    q.chmod(0o755)
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", E1_OUT=str(tmp_path / "run"), GPU_QUEUE_SH=str(q),
               FLA_LIB=os.environ.get("FLA_LIB", FLA_LIB_DEFAULT))
    for k in ("S3_A3", "S1_REPEAT", "WAIT_BUSY_OK", "KERNEL_CHOICE", "WKV_DTYPE", "LAUNCH_3090_SOURCE_ONLY"):
        env.pop(k, None)
    return env


def _bash(script, env, **kw):
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=dict(env, **kw), timeout=120)


def _src(env, call, **kw):   # source the launcher's functions only (no stage runs), then call one
    return _bash(f'LAUNCH_3090_SOURCE_ONLY=1 source "{LAUNCHER}" && {call}', env, **kw)


BUSY = "2508, /usr/bin/kwin_wayland\n4242, /home/x/.venv/bin/python3\n777, /usr/bin/ollama"


def test_launcher_refuses_s3_a3_while_another_gpu_process_runs(tmp_path):
    """Item 5: busy_refusal exits 13 and prints the PIDs of python/cuda/llama/ollama/vllm processes (not desktop apps);
    WAIT_BUSY_OK=1 allows the old queued-waitfree behaviour; a free card passes."""
    env = _stubs(tmp_path, BUSY)
    r = _src(env, "busy_refusal")
    assert r.returncode == 13 and "PIDs: 4242 777" in r.stdout and "2508" not in r.stdout.split("PIDs:")[1].split("\n")[0]
    assert _src(env, "busy_refusal", WAIT_BUSY_OK="1").returncode == 0
    free = _stubs(tmp_path / "f", "2508, /usr/bin/kwin_wayland\n3170, /usr/lib/vesktop/vesktop --type=gpu-process")
    assert _src(free, "busy_refusal").returncode == 0


def test_launcher_a3_used_marker_survives_a_loop_kernel_choice(tmp_path):
    """Item 4: A3_USED (and pre_a3_* / teacher_on_train.stale_*) make any fla run need S3_A3=1; KERNEL_CHOICE=loop
    rewrites KERNEL (dropping its s3_rule=A3 line) but never the marker, so an fla run without S3_A3 is still refused."""
    env = _stubs(tmp_path, "")
    run = tmp_path / "run"
    (run / "parity").mkdir(parents=True)
    assert _src(env, "a3_used_marker").returncode != 0
    for mk in ("A3_USED", "parity/pre_a3_20261128T010101", "parity/teacher_on_train.stale_20261128T010101.json"):
        p = run / mk
        (p.mkdir() if "pre_a3" in mk else p.write_text("x"))
        assert _src(env, "a3_used_marker").returncode == 0, mk
        (shutil.rmtree(p) if p.is_dir() else p.unlink())
    # the re-roll: A3 was used, then the loop choice rewrites KERNEL, then fla without S3_A3
    (run / "A3_USED").write_text("a3_used=now\n")
    (run / "KERNEL").write_text("kernel=fla\ns3_rule=A3 (six seeds)\n")
    assert _bash(f'bash "{LAUNCHER}" kernel', env, KERNEL_CHOICE="loop").returncode == 0
    assert "s3_rule" not in (run / "KERNEL").read_text() and (run / "A3_USED").read_text() == "a3_used=now\n"
    r = _bash(f'bash "{LAUNCHER}" kernel', env)
    assert r.returncode == 12 and "A3 has been used" in r.stdout
    r = _bash(f'bash "{LAUNCHER}" kernel', env, WKV_DTYPE="bf16")
    assert r.returncode == 12 and not (tmp_path / "queued.txt").exists()
    assert not (run / "PARITY_OK").exists()


def test_launcher_a3_kernel_stage_needs_smoke_and_free_card_then_marks_a3_used(tmp_path):
    """Items 4-6 end to end with a stub queue and a stub nvidia-smi: S3_A3=1 is refused without a valid a3smoke
    (exit 14) and on a busy card (exit 13, nothing written); with both satisfied the stub queue gets one job that
    waits for a free card, runs the A3 test and a3ok, and A3_USED is written. WAIT_BUSY_OK=1 lets a busy card queue."""
    if not os.path.isdir(os.path.join(FLA_LIB_DEFAULT, "fla")):
        pytest.skip("fla-core install not present on this host")
    env = _stubs(tmp_path, BUSY)
    run = tmp_path / "run"
    r = _bash(f'bash "{LAUNCHER}" kernel', env, S3_A3="1", WKV_DTYPE="bf16")
    assert r.returncode == 14 and "a3smoke" in r.stdout and not (run / "A3_USED").exists()
    ch = _src(env, "code_hash").stdout.strip()
    (run / "a3smoke").mkdir(parents=True)
    (run / "a3smoke" / "SMOKE_OK").write_text(f"code={ch}\npassed=now\n")
    r = _bash(f'bash "{LAUNCHER}" kernel', env, S3_A3="1", WKV_DTYPE="bf16")
    assert r.returncode == 13 and "4242" in r.stdout
    assert not (run / "A3_USED").exists() and not (run / "KERNEL").exists() and not (tmp_path / "queued.txt").exists()
    (run / "a3smoke" / "SMOKE_OK").write_text("code=stale\n")          # a smoke for other code is not a smoke
    assert _bash(f'bash "{LAUNCHER}" kernel', env, S3_A3="1", WAIT_BUSY_OK="1").returncode == 14
    (run / "a3smoke" / "SMOKE_OK").write_text(f"code={ch}\n")
    r = _bash(f'bash "{LAUNCHER}" kernel', env, S3_A3="1", WKV_DTYPE="bf16", WAIT_BUSY_OK="1")
    assert r.returncode == 0, r.stdout + r.stderr
    q = (tmp_path / "queued.txt").read_text()
    assert "waitfree" in q and "BRAIN_S3_A3=1" in q and "launch_3090.sh a3ok" in q and "PARITY_OK" in q
    assert (run / "A3_USED").exists() and "s3_rule=A3" in (run / "KERNEL").read_text()


def test_launcher_a3smoke_stage_is_separate_and_refused_on_a_busy_card(tmp_path):
    """Item 6: the a3smoke stage runs only the smoke selectors, with BRAIN_PARITY_OUT=<out>/a3smoke, never touches
    parity/, KERNEL, PARITY_OK or A3_USED; it is refused (13) while another GPU process runs."""
    if not os.path.isdir(os.path.join(FLA_LIB_DEFAULT, "fla")):
        pytest.skip("fla-core install not present on this host")
    env = _stubs(tmp_path, BUSY)
    r = _bash(f'bash "{LAUNCHER}" a3smoke', env)
    assert r.returncode == 13 and not (tmp_path / "queued.txt").exists()
    env = _stubs(tmp_path / "f", "2508, /usr/bin/kwin_wayland")
    r = _bash(f'bash "{LAUNCHER}" a3smoke', env)
    assert r.returncode == 0, r.stdout + r.stderr
    q = (tmp_path / "f" / "queued.txt").read_text()
    run = tmp_path / "f" / "run"
    assert "BRAIN_S3_A3_SMOKE=1" in q and f"BRAIN_PARITY_OUT={run}/a3smoke " in q and "SMOKE_OK" in q \
        and "training_run_teacher or kernel_bias_per_layer" in q and "PARITY_OK" not in q and "/parity" not in q
    assert not any((run / n).exists() for n in ("KERNEL", "PARITY_OK", "A3_USED", "parity"))


def test_launcher_a3_state_and_a3ok_need_the_per_layer_check(tmp_path):
    """Item 2: an A3 record whose S3 passed but whose per-layer check failed reads as `fail` (final, refused on a rerun)
    and a3ok refuses it; an A3 pass with a passing check is `pass` and a3ok exits 0."""
    env = _stubs(tmp_path, "")
    f = tmp_path / "t.json"
    rec = {"amendment": "A3", "s3_a3": {"decision": "pass", "pass": True}, "kernel_bias": {"fails": []}}
    f.write_text(json.dumps(rec))
    assert _src(env, f'a3_state "{f}"').stdout.strip() == "pass"
    (tmp_path / "run" / "parity").mkdir(parents=True)
    (tmp_path / "run" / "parity" / "teacher_on_train.json").write_text(json.dumps(rec))
    assert _bash(f'bash "{LAUNCHER}" a3ok', env).returncode == 0
    rec["kernel_bias"] = {"fails": ["fla_fp32: max |slope| 0.00029 > 1e-05"]}
    f.write_text(json.dumps(rec))
    (tmp_path / "run" / "parity" / "teacher_on_train.json").write_text(json.dumps(rec))
    assert _src(env, f'a3_state "{f}"').stdout.strip() == "fail"
    assert _bash(f'bash "{LAUNCHER}" a3ok', env).returncode == 1
    del rec["kernel_bias"]
    (tmp_path / "run" / "parity" / "teacher_on_train.json").write_text(json.dumps(rec))
    assert _bash(f'bash "{LAUNCHER}" a3ok', env).returncode == 1       # no record of the check is not a pass
