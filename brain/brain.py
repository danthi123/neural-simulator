"""The brain: cortex + hippocampus + self + sleep, one continuous life saved to a directory.

The cortex the brain speaks with is the pretrained network plus the slow synapses sleep changed (LiveCortex). Every
restart is a night: a brain shut down or started with episodes stored since its last sleep replays them into those
synapses once (brain/sleep.py, unchanged), and the synapses are saved next to the hippocampus, so learning survives.
With no consolidated synapses the live cortex IS the pretrained one (same code path, byte-equal output).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import random

import torch
import torch.nn.functional as F

from brain import clock
from brain.cortex import END_OF_TEXT, Cortex, model_size, resolve_model
from brain.hippocampus import Episode, Hippocampus
from brain.hippocampus_keys import KeyedHippocampus
from brain.plastic_cortex import PlasticCortex
from brain.sleep import REPLY_HOLD_MODES, REPLY_HOLD_N, REPLY_HOLD_OFFSET, REPLY_HOLD_TOKENS
from brain.sleep import sleep as replay_into_cortex

# Scaffold (see SCAFFOLDS.md): a neutral "birth" context that sets the conversational register. Names and facts are
# NOT here; they live in memory.
BIRTH = "System: A friendly conversation between a young digital brain and a person.\n\n"


# Scaffold (SCAFFOLDS.md): which turns are experiences worth storing. Questions and requests are not stored.
_REQUEST = ("tell me", "can you", "could you", "please", "let's", "what", "how", "why", "who", "where", "when", "do you")


def _is_telling(text: str) -> bool:
    t = text.strip().lower()
    return not t.endswith("?") and not t.startswith(_REQUEST)


# Scaffold (SCAFFOLDS.md, sleep row): ordinary experience interleaved into every replay batch and held to the
# pretrained cortex by the KL guard. Same texts as brain/experiments/sleep_probe.py GENERIC (the six-seed setting).
ORDINARY = [
    "User: Hi, how are you?\n\nAssistant: I'm good, thanks! How about you?\n\nUser: Pretty good. It rained all day."
    "\n\nAssistant: Rain can be cozy.\n\n",
    "User: What's a good way to spend a rainy afternoon?\n\nAssistant: Reading a book with tea is nice.\n\n",
    "User: Can you count to five?\n\nAssistant: One, two, three, four, five.\n\n"]
# K-P keep bank (switch Brain(keep_bank="prior"), default OFF; brain/research/2026-11-21-sleep-language-keep-prereg.md):
# the host fixes these five numbers (SCAFFOLDS.md); the texts are the frozen cortex's own samples.
KEEP_BANK_N = 512
KEEP_BANK_TOKENS = 64
KEEP_BANK_TEMP = 1.0
KEEP_BANK_TOP_P = 1.0   # A1: a plain continuation, no top-p narrowing, no presence/frequency penalty, no turn-boundary stop
KEEP_BANK_FRAME = "User:"
KEEP_BANK_NIGHT = 64
KEEP_BANK_SEED_OFFSET = 104729
KEEP_BANK_FILE = "keep_bank.json"
# K-P-U / K-P-0 (brain/research/2026-11-23-kp-identity-prereg.md; switches, default OFF): "prior_u" = the K-P bank byte for
# byte, keep KL only on positions predicting a token inside a frame ("User") turn (brain/keep_mask.py); "prior_0" = the
# same sampler and numbers with no frame, sampled from the end-of-text start state (the unconditioned prior), whole-text KL.
KEEP_BANK_MODES = (None, "prior", "prior_u", "prior_0")
KEEP_BANK_FRAME_0 = ""   # declared scaffold (SCAFFOLDS.md): the K-P-0 empty frame
ADAPTERS = "cortex_adapters.pt"
EPISODES = "episodes"            # one file per episode (tensors), written once
EPISODE_INDEX = "episodes.json"  # text + strength/uses/times per episode, rewritten after a turn (small)
INQUIRY_FILE = "inquiry_episode.pt"   # the inquiry lesson (outside the episode list), written once
LOCK = ".lock"

# Sleep settings per cortex size (adopt-1.5b plan step 8), keyed by Cortex.model_name's size tag. No silent fallback:
# a cortex of another size must be given its sleep settings explicitly.
#   0.1b: the integration default (240 steps / lr 5e-4 / KL 1), unchanged.
#   0.4b: six seeds, brain/experiments/results/2026-11-03-sleep-overnight-0.4b-kl3-st480.md.
#   1.5b: PROVISIONAL (3 seeds, results/2026-11-03-cortex-size); not the default cortex until the six-seed bar holds.
SLEEP_DEFAULTS = {
    "0.1b": {"steps": 240, "lr": 5e-4, "kl_weight": 1.0, "rank": 8},
    "0.4b": {"steps": 480, "lr": 1e-3, "kl_weight": 3.0, "rank": 8},
    "1.5b": {"steps": 480, "lr": 5e-4, "kl_weight": 3.0, "rank": 8},
}


def sleep_defaults(cortex_model: str | None) -> dict:
    """The sleep settings for a cortex (by name or path). Raises KeyError for a size with no row in SLEEP_DEFAULTS."""
    size = model_size(cortex_model)
    if size not in SLEEP_DEFAULTS:
        raise KeyError(f"no sleep settings for cortex {cortex_model!r} (size {size}); pass sleep_steps, sleep_lr, "
                       f"sleep_kl_weight and adapter_rank explicitly or add a row to SLEEP_DEFAULTS")
    return dict(SLEEP_DEFAULTS[size])


class CortexMismatch(RuntimeError):
    """A brain home was made with another cortex: its deltas and adapters do not transfer (plan step 10: migrate)."""



# D2-PR2: exponent of the tempered loss-prioritised replay ("loss_a"): w_e = L_e ** REPLAY_ALPHA. 0.6 is the value of
# Schaul et al. 2016 (prioritized experience replay, proportional variant), taken as written, not tuned
# (brain/research/2026-11-22-replay-priority-2-prereg.md).
REPLAY_ALPHA = 0.6
# replay_release (switch, default OFF): an episode is released from tonight's replay when the cortex already predicts it,
# i.e. its mean per-token NLL under the current adapters is at most RELEASE_RHO x its NLL with the adapters off (the
# pretrained cortex). Not tuned: 0.5 = half of the prior's surprise is gone (EXPLORE explore_release, 12-02; declared
# scaffold, brain/SCAFFOLDS.md). The night's step count scales with the share still labile, so each labile episode gets
# the same expected dose as in the shipped night and the night's total dose tracks what is new.
RELEASE_RHO = 0.5
RELEASE_SEED_OFFSET = 15485863
# UCD (switch Brain(uncoupled=), default OFF): u = 1.0, the replay CE weight, not tuned. The sibling-draw seed offset lives
# in sleep.py (UNCOUPLED_SEED_OFFSET = 32452843; 104729 would equal the keep-subset seed).
UNCOUPLED_WEIGHT = 1.0
UNCOUPLED_MODES = (None, "store", "free", "foreign")
# A2 (12-03, before FOREIGN data): the "foreign" lesion's cue bank, the frozen cortex's own "User:" samples (declared, SCAFFOLDS.md)
FOREIGN_BANK_N = 64
FOREIGN_BANK_OFFSET = 67867967
# MSH (switch Brain(sleep_hold=), default OFF): minimum-snapshot hold, brain/research/2026-12-03-min-snapshot-hold.md.
# Meter texts = the FROZEN cortex's continuations of the night's heard user turns, one per turn, own seed per turn
# (sleep seed + sleeps + HOLD_METER_OFFSET + turn index; 86028121 = the 5,000,000th prime, no other offset collides).
HOLD_MODES = (None, "msh")
# HFC (switch Brain(sleep_frame_bind=), default OFF): heard-frame consolidation, brain/research/2026-12-03-heard-frame-
# consolidation.md. u = 1.0, the replay CE weight, not tuned (declared, SCAFFOLDS.md). The frame swap reuses the brain's own
# speaking channel token (self._asst); the onset rule is UCD's _news_onsets, restricted to the user line.
FRAME_BIND_MODES = (None, "mask", "bind", "bind_user")
FRAME_BIND_WEIGHT = 1.0
FRAME_BIND_USER_FRAME = "User:"
HOLD_METER_OFFSET = 86028121
HOLD_METER_FRAME = "\n\nAssistant:"
FOREIGN_FRAME = "User:"
FOREIGN_FILE = "foreign_cues.json"
UNCOUPLED_ONSET_MIN = 2   # news onset: positions >= 2, the last token excluded
MONITOR_OVERLAP = 0.75   # declared scaffold (reply_monitor): share of a draft's words found in one earlier text
# Night-allocated synapse blocks (switch Brain(synapse_blocks="night"), default OFF; brain/SCAFFOLDS.md rows "night-allocated
# synapse blocks" and "gain refill"; prereg brain/research/2026-12-09-silent-synapse-refill-step0-prereg.md). GAIN_LR: the
# released gains' Adam lr, a host constant set once and never tuned. BLOCK_CAP: no block recycling, a 6th block raises.
SYNAPSE_BLOCK_MODES = (None, "night")
GAIN_LR = 1e-2
BLOCK_CAP = 5
# Recognition-gated reinstatement (switch Brain(block_recog="onset"), default OFF; needs synapse_blocks; SCAFFOLDS.md row
# "recognition-gated reinstatement"). At sleep onset every frozen block that is neither held nor at full gain scores the
# night's episodes with its OWN likelihood ratio (mean-token log p with its gains at 1 minus at their current values, read
# from the birth base); r = the largest score. Its gains are raised to max(g, clip((r - RECOG_THETA) / RECOG_KAPPA, 0, 1)).
# RECOG_THETA / RECOG_KAPPA: host constants set once on 12-10 before any RGR data (1 nat per token is a large likelihood
# ratio; full gain at 2), never tuned.
BLOCK_RECOG_MODES = (None, "onset")
RECOG_THETA = 1.0
RECOG_KAPPA = 1.0
# Use-gated expression decay with consolidation retirement (UGE-CR; switch Brain(block_decay="use"), default OFF = None: no
# code runs; needs synapse_blocks and block_recog="onset"; SCAFFOLDS.md rows "use-gated expression decay" and "consolidation
# retirement"; design brain/research/2026-12-10-expression-decay-design.md). At sleep onset: (1) every non-permanent, not
# silent episode NOT used since the last sleep (Episode.last_used <= meta last_sleep) whose mean-token log-prob gain of the
# cortex (blocks at current gains) over the birth base is >= RECOG_THETA goes silent (it leaves replay; key and delta stay);
# (2) every non-held block scores the night's USED episodes with its marginal ratio (gains at 1 minus gains at 0, the other
# blocks as they are); u >= RECOG_THETA raises it as RGR does and releases it, otherwise its gains are multiplied by
# 0.5 ** (dt / GAIN_HALF_LIFE_DAYS) (dt = days since the last sleep) and fixed. GAIN_HALF_LIFE_DAYS: a Step-0 value set
# once on 12-10 before any UGE-CR data, never tuned; gains stay in [0, 1], nothing is deleted.
BLOCK_DECAY_MODES = (None, "use")
GAIN_HALF_LIFE_DAYS = 1.0
# Recollection-and-familiarity gate (RFG; switch Brain(block_gate="rf"), default OFF = None: no code runs, nothing new is
# written; needs block_decay="use"; SCAFFOLDS.md row "RFG provenance index + cue record + freeze-time self-scale"; design
# brain/research/2026-12-11-recognition-v2-design.md section 2). Replaces UGE-CR step 3: a block is raised to 1 only if a
# heard cue fetched an episode indexed to it (recollection) AND the block alone finds that cue familiar on its own
# freeze-time scale m_k (rho = ell_k(cue) / m_k >= RFG_RHO_STAR); otherwise it decays as registered. RFG_RHO_STAR: the
# design's one new constant (the midpoint between the null 0 and the block's own median 1), set 12-11, never tuned.
BLOCK_GATE_MODES = (None, "rf")
RFG_RHO_STAR = 0.5


def _sample_full(logits, temperature: float = 1.0) -> int:
    """K-P A1 sampler: one token from the FULL softmax(logits / temperature) (top_p 1.0, no top-k, no penalties), drawn
    with the global numpy RNG (the caller seeds and restores it), on any device. Not rwkv PIPELINE.sample_logits with
    top_p=1.0: it keeps tokens with prob >= the sorted prob where the float32 cumsum first reaches top_p, and over the
    65536-token vocabulary the cumsum ends below 1.0 (0.99989 on the 0.1B "User:" logits), so np.argmax finds no True,
    the cutoff is the top prob and every draw is GREEDY. Here: float64, renormalised, so np.random.choice accepts it."""
    import numpy as np
    p = torch.softmax(logits.detach().float().cpu().double() / float(temperature), -1).numpy()
    return int(np.random.choice(len(p), p=p / p.sum()))


def _words(t: str) -> list[str]:
    return [w for w in "".join(c.lower() if c.isalnum() or c in "'" else " " for c in t).split() if w]


def _is_copy(reply: str, earlier: list[str]) -> bool:
    """True if >= MONITOR_OVERLAP of the draft's words (>= 3 of them) occur in one earlier text."""
    w = _words(reply)
    if len(w) < 3:
        return False
    for e in earlier:
        ew = set(_words(e))
        if ew and sum(x in ew for x in w) / len(w) >= MONITOR_OVERLAP:
            return True
    return False


class BrainBusy(RuntimeError):
    """Another process (chat or night) holds this brain home."""


class LiveCortex:
    """The cortex as the brain has it today: the pretrained network plus the slow synapses sleep consolidated.

    While no synapse has changed (or the consolidated lesion is on) every call goes to the pretrained cortex unchanged.
    Otherwise the network runs through PlasticCortex's forward (adapters on), without gradients.
    """

    def __init__(self, cortex: Cortex):
        self.raw = cortex
        self.plastic: PlasticCortex | None = None
        self.consolidated_on = True   # lesion switch: False = speak with the pretrained synapses only
        self._changed = False         # any consolidated synapse non-zero

    def __getattr__(self, name):      # pipe, model, n_layers, matrix_delta, key_of, add_delta
        return getattr(self.raw, name)

    def refresh(self):
        p = self.plastic
        self._changed = p is not None and any(bool(b.detach().abs().sum() > 0) for d in (p.B_k, p.B_v)
                                               for b in d.values())
        if p is not None and not self._changed and len(getattr(p, "blocks", ())):   # synapse blocks: a live block with a gain above 0
            self._changed = any(not blk.held and any(bool((g.detach() > 0).any()) for g in blk.gains())
                                for blk in p.blocks)

    @property
    def active(self) -> bool:
        return self._changed and self.consolidated_on

    def forward(self, tokens, state):
        if not self.active:
            return self.raw.forward(tokens, state)
        p = self.plastic
        dt = p.z["emb.weight"].dtype
        was = p.enabled
        p.enabled = True
        with torch.no_grad():
            st = None if state is None else [s.to(dt) for s in state]
            logits, new = p(tokens, st)
        p.enabled = was
        if state is not None:
            new = [n.to(s.dtype) for n, s in zip(new, state)]
        return logits[-1], new

    def read(self, text, state=None):
        return Cortex.read(self, text, state) if self.active else self.raw.read(text, state)

    def speak(self, logits, state, **kw):
        return Cortex.speak(self, logits, state, **kw) if self.active else self.raw.speak(logits, state, **kw)

    def read_nll(self, text, state=None):
        """Read with the per-token prediction error (Brain(arousal_gain)). Declared scope: the pretrained cortex only;
        once sleep has consolidated slow synapses the full-output pass is not wired through the adapters."""
        if self.active:
            raise RuntimeError("Brain(arousal_gain) is declared for brains that have not slept (consolidated cortex "
                               "active); lesion it (consolidated_on=False) or leave the switch off")
        return self.raw.read_nll(text, state)

    def cue_response(self, text, base) -> float:
        """Cortical (perirhinal-like) familiarity of a cue: how strongly the synapses sleep changed respond to it. The
        largest per-token log-prob gain of the cue's own tokens, consolidated synapses on minus off, read from the birth
        base (brain/experiments/confidence_probe.py cue_gain_max). 0.0 while nothing is consolidated."""
        if not self.active:
            return 0.0
        p = self.plastic
        ids = self.pipe.encode(text)
        dt = p.z["emb.weight"].dtype
        st = [s.to(dt) for s in base]
        was = p.enabled
        with torch.no_grad():
            p.enabled = False
            off = F.log_softmax(p(ids, st)[0].float(), -1)
            p.enabled = True
            on = F.log_softmax(p(ids, st)[0].float(), -1)
        p.enabled = was
        tgt = torch.tensor(ids[1:], device=on.device)[:, None]
        return float((on[:-1].gather(1, tgt) - off[:-1].gather(1, tgt)).max())


class Brain:
    # Feeling-of-knowing bars, fitted on the 36-question fitting set only (brain/experiments/abstain_in_brain.py;
    # SCAFFOLDS.md). Hippocampus on: its familiarity score; off: the cortex's cue response in the consolidated synapses.
    KNOW_BAR_HIPPOCAMPUS = 0.22
    KNOW_BAR_CORTEX = 1.0

    def __init__(self, home: str, name: str = "Nova", friend: str = "Dan", device: str = "cpu", cortex: Cortex = None,
                 sleep_on_restart: bool = True, sleep_steps: int | None = None, sleep_lr: float | None = None,
                 sleep_kl_weight: float | None = None, adapter_rank: int | None = None, sleep_log=None,
                 sleep_seed: int = 0, abstain: bool = False, cortex_model: str | None = None, lock: bool = False,
                 key: str | None = None, key_bar: str = "default", gain: str = "auto",
                 episode: str = "tell", speaker_contrast: float = 0.0,
                 near_miss: int = 0, near_miss_frame: str = "N1", near_miss_exclude=None, teacher_context: bool = False,
                 self_completion: bool = True, self_key: str = "exchange", sleep_rehearse: bool | str = False,
                 habituation: int = 0, reply_monitor: int = 0,
                 own_gain: float | None = None, own_gain_copies: bool = False, own_decay: float | None = None,
                 carry_penalty: bool = False, fake_think: bool = False, inquiry: float | str | None = "auto",
                 arousal_gain: float | None = None, arousal_pin: bool = False,
                 arousal_calibration: tuple | None = None, use_gate: str | None = None,
                 sleep_downscale: float | None = None, rank: str | None = None,
                 downscale_factors: str = "B", downscale_when: str = "before",
                 replay_priority: str | None = None, keep_bank: str | None = None,
                 recall_skip_permanent: bool = False, replay_strengthen: float | None = None,
                 strength_setpoint: float | None = None, store_answers: bool = False,
                 replay_release: str | None = None, sleep_trace: tuple | None = None,
                 uncoupled: str | None = None, sleep_hold: str | None = None, sleep_frame_bind: str | None = None,
                 recollection_boundary: str | None = None, owner_recall: str | None = None,
                 reply_hold: str | None = None, synapse_blocks: str | None = None, block_recog: str | None = None,
                 block_decay: str | None = None, block_gate: str | None = None):
        """inquiry: novelty gate for "it asks about what is new to it". Default ON since 2026-11-19 = "auto": the size bar
        (INQUIRY_BAR_BY_SIZE; a size with no row, e.g. 0.1B, stays off) and, in a new home, the lesson lived at birth.
        Six-seed PASS NARROWED + weekly-with-sleep guard (results/2026-11-19-inquiry-{test,weekly}-1.5b.md). None = off
        (the lesion). A float is the bar in
        nats: when a heard telling holds a word whose surprisal, read from the current state (brain/novelty.py), exceeds
        it and nothing was recalled, the brain reinstates its lived inquiry episode (live_inquiry, a declared teacher
        scaffold) before replying. Lesion = None. brain/research/2026-11-18-novelty-inquiry-record.md. "auto" = the
        size-fitted bar (INQUIRY_BAR_BY_SIZE; off for a size with no row) and, in a new home, INQUIRY_LESSON lived at
        birth. Not saved in the home: pass it each time.
        arousal_gain: (switch, default OFF = None: hear() and commit_exchange() are byte-identical to before) arousal as
        encoding gain (mood iteration 6, brain/research/2026-11-03-mood-state-design.md section 19). A float is SPAN.
        The heard turn is read split ("User: ...\n\n" then the reply prompt) with the cortex's own per-token
        prediction error; the mean of its two highest values drives a leaky arousal (Affect.drive_arousal, normalised by
        MU/SD); the turn's matrix-memory write is scaled by g = min(1 + SPAN * arousal, 2), for this reply and in the
        committed state (commit_exchange); the reply's own write keeps the current rule. No direction, no words.
        0.0 = the split read with no gain (the control path). Declared scope: a cortex that has not slept (raises if the
        consolidated cortex is active). Not saved.
        arousal_pin: (default False) the lesion: g held at 1, arousal still computed and read out (info["arousal"]).
        arousal_calibration: (MU, SD) of the drive; None = affect.AROUSAL_CALIBRATION for this cortex size (an error if
        it has no row). The harness may set `arousal_gains` (a list consumed one per heard turn) to replay another
        conversation's g (SHUFFLED) or a constant (CONSTANT), and `arousal.TAU_AROUSAL = 1.0` for the CURRENT arm.
        use_gate: (switch, default OFF = None: the hippocampus is byte-identical to before) M-use, content-confirmed use
        (brain/research/2026-11-19-life-muse-mscale-prereg.md): "raw_win" = a fetch raises its episode's strength only if
        the raw similarity names the same winner by Hippocampus.MARGIN_USE. None = what the home stored. A non-default
        choice is saved in meta.json (like key).
        sleep_downscale: (switch, default OFF = None) M-scale, the night budget homeostat: K (1.0 pre-registered). The
        first slept night sets budget = K * adapter norm (meta adapter_budget); each later night, before replay, B is
        scaled by budget / norm if the norm exceeds it (meta norm_pre_night, downscale_g). Not saved: pass it each time.
        downscale_factors: "B" (the pre-registered M-scale) or "AB" (the M-scale-3 variant: A and B each scaled by
        sqrt(g); same norm cut). Only read when sleep_downscale is set. Not saved: pass it each time.
        downscale_when: "before" (the pre-registered cut, at the start of the night, before replay) or "end" (M-scale-E:
        the same cut after replay, so the waking cortex runs at the budget; SHY renormalization by morning). Only
        read when sleep_downscale is set. Not saved: pass it each time.
        replay_priority: (switch, default OFF = None: Brain.sleep byte-identical) D2-PR, loss-prioritised replay
        (brain/research/2026-11-21-replay-priority-prereg.md): at the start of a night, before replay, each replayed
        episode gets L_e = the cortex's mean per-token NLL of its replay text under the current adapters (no gradient,
        no RNG). "strength_x_loss" = replay weight effective_strength * L_e; "loss" = L_e; "loss_a" (D2-PR2, brain/research/2026-11-22-replay-priority-2-prereg.md) = L_e ** REPLAY_ALPHA
        (0.6, Schaul et al. 2016), the tempered form. The night's weights are in
        last_replay_weights. A non-default choice is saved in meta.json (like use_gate).
        keep_bank: (switch, default OFF = None: Brain.sleep byte-identical, no keep_bank.json) K-P, the sleep keep set drawn
        from the cortex's own prior (brain/research/2026-11-21-sleep-language-keep-prereg.md). "prior" = once per life, the
        FROZEN cortex (adapters off, birth state) samples KEEP_BANK_N texts of up to KEEP_BANK_TOKENS tokens after the frame
        KEEP_BANK_FRAME at temperature KEEP_BANK_TEMP (own RNG fork, seed sleep_seed + 104729), stored in
        <home>/keep_bank.json; each night replaces ORDINARY with a fresh random subset of KEEP_BANK_NIGHT of them (seed
        sleep_seed + sleeps + 104729). The night record is in last_keep_record. A non-default choice is saved in meta.json;
        reopening a home saved with "prior" under keep_bank=None adopts it (like replay_priority), but switching it ON in a
        home that already slept without it is refused (a life is one condition).
        "prior_u" (K-P-U, brain/research/2026-11-23-kp-identity-prereg.md): the same bank file and nightly subset as
        "prior"; the keep KL counts only positions that predict a token inside a frame ("User") turn
        (brain/keep_mask.py); the record adds kept_pos_share. "prior_0" (K-P-0): the same sampler and numbers with frame
        "" from the end-of-text start state (bank file records frame ""), whole-text KL. Switching between modes in a
        home that already slept is refused, as for "prior".
        uncoupled: (switch, default OFF = None: Brain.sleep byte-identical) UCD, uncoupled-reactivation depression
        (brain/research/2026-12-03-uncoupled-reactivation.md). "store": each night step also reads episode i's tail (from its
        news onset to its end) after a sibling's text up to the sibling's onset, and a hinge UNCOUPLED_WEIGHT * mean relu(
        logp_adapters - logp_frozen) holds the tail to the frozen cortex. "free": the same tail read with no cue (the
        first lesion; failed its smoke, kept recorded). "foreign" (A2, the lesion): the tail read after a length-matched piece
        of the frozen cortex's own "User:" samples (no stored memory; <home>/foreign_cues.json). Onsets = _news_onsets (the frozen cortex's surprisal peak). The night record is in last_uncoupled_record. A
        non-default choice is saved in meta.json; switching it in a home that already slept is refused (like keep_bank).
        sleep_frame_bind: (switch, default OFF = None: Brain.sleep byte-identical) HFC, heard-frame consolidation
        (brain/research/2026-12-03-heard-frame-consolidation.md). Eligible episodes (source "other", not permanent, text
        starting "User: ") replay with the CE only from their news onset (_news_onsets on the user line) on ("mask");
        "bind" adds FRAME_BIND_WEIGHT * mean relu(logp_adapters - logp_frozen) over the tail (onset to the end of the user
        line, never the brain's reply) read after the brain's own speaking frame (self._asst) + the pre-onset text;
        "bind_user" reads that hinge in the unchanged "User:" frame (the lesion). The night record is in
        last_frame_bind_record. Saved in meta.json when not None; a home saved with another value is refused; switching it
        on in a home that slept without it is allowed (Step 1 re-sleeps one night of a plain-replay life).
        rank: (switch, default OFF = None: recall competition verbatim) R-raw: "raw" = the winner is the highest raw
        similarity, strength only gates firing (Hippocampus.RANK_ON_RAW; brain/research/2026-11-20-hub-rank-raw-prereg.md).
        Not saved: pass it each time.
        cortex_model: checkpoint path or size tag ("0.1b", "1.5b") used when no `cortex` is given; None = the
        default cortex (0.1B). Sleep settings left None come from SLEEP_DEFAULTS for the cortex's size.
        lock: hold <home>/.lock for this object's life (chat and brain.night set it), so two processes never
        live one brain at once; raises BrainBusy if another holds it.
        key: pattern-completion key (switch, default OFF = "S0": the default Hippocampus, store unchanged). "S_all":
        the meaning key read from every layer's stored matrix-memory delta (brain/hippocampus_keys.py) with its own
        dev-fit bar (2026-11-03-meaning-selection-realpath). None = what the home stored, else "S0". A non-S0 choice
        is saved in meta.json; an S0 home is written without a key entry. "dg": the DG pattern-separated code of the
        same read-out (brain/dg_separation.py; needs Brain.DG_BAR, no shipped bar; DRAFT prereg 2026-11-27).
        key_bar: which selection bar a non-S0 key uses (switch, default OFF = "default": KEY_BARS, fit at 0.1B).
        "size": the bar refit for this key at this cortex size (KEY_BARS_BY_SIZE; brain/research/
        2026-11-03-hippo-routing-1.5b.md); a size with no row is an error. "slept": the bar refit on slept live reads
        (KEY_BARS_SLEPT_BY_SIZE; brain/research/2026-11-15-sall-slept-bar-1.5b.md). Not saved in the home: pass it each time.
        gain: reinstatement gain. Default ON since 2026-11-14 = "auto": GAIN_BY_SIZE for this cortex size if it has a row
        (1.5B: 0.5; results/2026-11-13-gain-refit-1.5b.md oracle, 2026-11-13-live-gain-1.5b.md live six-seed GO), else
        Hippocampus.GAIN (4.0; 0.1B unchanged). "fixed": always Hippocampus.GAIN (the pre-11-14 behaviour, the flag-off
        arm). "size": GAIN_BY_SIZE, a size with no row is an error. Not saved in the home: pass it each time.
        episode: what a telling stores (switch, default OFF = "tell": the user's sentence). "lived": the exchange, the
        user's sentence and the brain's own reply to it (brain/research/2026-11-14-lived-episode-live-1.5b.md: NO-GO, the
        S0 key read from the exchange routes to the self episodes). "lived_key": the same content, keyed by the telling
        alone (S0 only; brain/research/2026-11-14-lived-key-1.5b.md). Sleep
        replays the stored text, so this also changes what a night replays. Not saved in the home.
        speaker_contrast: (switch, default OFF = 0.0) a telling's stored content becomes d + mu (d - d_self), d_self =
        the change from reading the telling as the brain's own words (oracle LEAD at mu 3, gain 0.5:
        results/2026-11-14-speaker-contrast-2-1.5b.md). S0, or S_all (routing then reads a kept plain copy of the
        change, so routing is unchanged; twice the episode's bytes). Not saved in the home.
        self_completion: default ON since 2026-11-15: the permanent self episodes grown at birth store only their
        completion (what the answer adds after the question; Hippocampus.store completion_of), routing unchanged
        (results/2026-11-15-own-name-day1-probe-1.5b.md; registered weekly test NARROWED, replication on seeds 300-305
        GO: results/2026-11-15-self-completion-replication-1.5b.md). False = the pre-11-15 behaviour, the flag-off arm.
        Acts at birth only: a home keeps what it was born with.
        self_key: what the permanent self episodes grown at birth are keyed by (switch, default OFF = "exchange": the
        whole question-and-answer text). "question": the question alone (Hippocampus.store key_text); content unchanged.
        S0 only (brain/research/2026-11-15-self-key-question-1.5b.md). Acts at birth only.
        sleep_rehearse: (switch, default OFF) the night also holds, by the second KL term, the pretrained cortex's own
        reply to every user turn heard since birth (near_miss.guard_texts on the told episodes), so replay cannot
        teach the cortex to answer with stored user sentences (results/2026-11-15-open-conv-baseline-1.5b.md: day 2
        collapses into one repeated sentence on 4/6 seeds). "reply": the KL covers only the reply tokens, so the heard
        turn itself stays free to be consolidated (prereg addendum 3: the whole-text guard fought the replay of the
        fact sentence). Not saved in the home.
        habituation: (switch, default OFF = 0) the mouth may not repeat a 4-token sequence from its own last
        `habituation` replies or from the user's current turn (no-repeat n-gram across turns; a declared scaffold,
        brain/SCAFFOLDS.md): the cortex's in-context loops (echoing every turn, one line x14) cannot form. Not saved.
        reply_monitor: (switch, default OFF = 0) before a reply enters the conversation state it is compared with the
        turn it answers and with the brain's own earlier replies since waking; a copy (>= MONITOR_OVERLAP of its words
        in one of them, >= 3 words) is withheld and the cortex speaks again from the same state, up to reply_monitor
        times (the last draft is kept if every one is a copy). A declared scaffold (brain/SCAFFOLDS.md): the
        sampled onset of an in-context echo or loop, which the conversation state then repeats on every later turn
        (results/2026-11-16-reply-rehearse-1.5b.md, echo-onset probe), never enters the state. Not saved.
        own_gain: (switch, default OFF = None: the exchange is read into the conversation state as one text) the
        brain's own reply is written into the conversation state's matrix memory at gain own_gain (the heard turn
        at full gain): speaking-induced suppression of self-produced speech, so a sampled copy cannot reinforce itself
        turn after turn (research round 11-16, brain/research/2026-11-16-own-gain-1.5b.md). 1.0 = the split read at
        full gain (the control). Not saved.
        own_gain_copies: (switch, default OFF) own_gain applies only to a reply the reply monitor's comparison calls a
        copy (_is_copy against the heard turn and the brain's own replies since waking); every other reply is written
        at full gain, so the turn structure stays (a flat gain <= 0.25 lost it: results/2026-11-16-own-gain-probe.md).
        The copy is still said; it is not reinforced. Same declared scaffold as reply_monitor. Not saved.
        recollection_boundary: (switch, default OFF = None: hear() is byte-identical) "plain" | "guard". On a heard
        question, recall is B* (brain/recollection.py: rho-ranked raw-S0 top 8 on the pretrained cortex, fire iff rho >=
        recollection.BAR_BY_SIZE; no row for this size = an error). No fire: no recall this turn. A fire opens a
        boundary: the reply is spoken from the birth state with the episode reinstated, the slept synapses off and no
        recent-reply history; the exchange is then read into the carried conversation state with the slept synapses
        on. "guard": if today's strength-weighted winner is a permanent episode, the turn takes the native recall path
        unchanged. "owner": the fitted owner read o(question) of the frozen cortex (recollection.owner_score, declared
        scaffold brain/recollection_owner.pt, fitted on the B* lives s200-211 only) routes: o > 0 (a question about the
        brain) -> the native recall path; else B* over the non-permanent episodes only (a missing probe or another
        cortex size = an error; brain/research/2026-12-08-owner-matched-recall-prereg.md). "selfmon": the draft is
        spoken as with the switch off (native recall, slept on) and not committed; if o("User: q") < 0 and
        o("User: q\n\nAssistant: draft") > 0 the draft is withheld and the "owner" path speaks the turn from the same
        pre-turn state; else the draft is the reply. Only the final reply is committed or stored (same probe refusal as
        "owner"; brain/research/2026-12-08-selfmon-gate-prereg.md).
        Prereg brain/research/2026-12-04-recollection-boundary-confirm-prereg.md (EXPLORE LEAD, narrow,
        2026-12-04-recollection-boundary-prereg.md). Not saved in the home: pass it each time.
        reply_hold: (switch, default OFF = None: Brain.sleep byte-identical) SIRH, the self-interview reply hold
        (brain/research/2026-12-08-blurting-lever-prereg.md sections 2 and 6, Amendment S1). Once per night, before the
        replay RNG fork (_reply_hold_items, own forks, seed sleep_seed + sleeps + REPLY_HOLD_OFFSET): REPLY_HOLD_N dreams of
        the FROZEN cortex after "User:" (_sample_prior, sleep.REPLY_HOLD_DREAM_TOKENS), cut at the first blank line; U = the dreamed
        turns on which B* does not fire and the permanent weighted winner is False ("unsel": every cut dream); live recall
        per q (use counters restored); prefixes none / told exchange / dream exchange (greedy night-start replies). Each
        night step then holds the slept cortex's on-policy reply after one U turn to the frozen readout (brain/sleep.py).
        "sirh" (reverse KL, slept sample), "unsel" (no selection), "sham" (forward KL along the frozen sample), "sham_onpol"
        (forward KL along the slept sample; Stage 0b only). 1.5B only (B*'s bar; the private class flag
        _reply_hold_select_all = all cut dreams in U is for 0.1B tests only). Saved in meta.json; switching it in a home that
        already slept is refused (like keep_bank). Not with sleep_rehearse, near_miss, sleep_hold, uncoupled,
        sleep_frame_bind, replay_release or replay_priority. The night record is in last_reply_hold_record.
        synapse_blocks: (switch, default OFF = None: Brain.sleep, the forward, the optimizer and cortex_adapters.pt
        byte-identical) "night" = night-allocated synapse blocks (declared scaffold, brain/SCAFFOLDS.md; prereg
        brain/research/2026-12-09-silent-synapse-refill-step0-prereg.md). At the end of every night the trainable factors
        (A_k, B_k, A_v, B_v, every layer) are frozen into a FrozenBlock (plastic_cortex.py) with per-unit gains fixed at
        1, and the trainable adapters restart from fresh factors (A from a torch.Generator seeded sleep_seed + sleeps after
        the night, B = 0; no global RNG draw), so the waking output is unchanged. A released block's gains train on the
        night's own loss at GAIN_LR (sleep.py, second Adam group, clamp [0, 1]); Brain itself never holds or releases a
        block (that is the Step-0 runner's stand-in). BLOCK_CAP blocks at most (a night that would make one more raises
        before replay). Saved in meta.json; a home that slept without it refuses it. Not with sleep_downscale (its budget
        and PlasticCortex.adapter_norm read only the trainable adapters, never a block). sleep_trace's adapter_norm is
        then the night's fresh adapters only.
        block_recog: (switch, default OFF = None: no code runs) "onset" = recognition-gated reinstatement (declared
        scaffold, brain/SCAFFOLDS.md): at sleep onset, before replay, each frozen block that is not held and not at full
        gain reads the night's episodes (f"{e.text}\n\n", the replayed strings) from the birth base with its gains at 1
        and at their current values; r = the largest mean-token log-prob gain over the episodes; its gains become
        max(g, clip((r - RECOG_THETA) / RECOG_KAPPA, 0, 1)). No RNG is drawn. Needs synapse_blocks. Record in
        last_block_recog_record.
        block_decay: (switch, default OFF = None: no code runs) "use" = use-gated expression decay with consolidation
        retirement (UGE-CR, declared scaffold, brain/SCAFFOLDS.md; design brain/research/2026-12-10-expression-decay-
        design.md). Needs synapse_blocks and block_recog="onset". "Used" = Episode.last_used > meta last_sleep (heard or
        recalled since the last night). At sleep onset, before the night list is taken: _retire_consolidated marks silent
        every non-permanent, not silent, unused episode whose mean-token log-prob gain (cortex with its blocks at their
        current gains minus the birth-base cortex, read from the birth base) is >= RECOG_THETA (key and delta stay; record
        in last_retire_record). Then _recognise_blocks takes its "use" branch: every non-held block scores the night's used
        episodes with its marginal ratio u (gains at 1 minus gains at 0, other blocks at their current gains); u >=
        RECOG_THETA: gains max(g, clip((u - RECOG_THETA) / RECOG_KAPPA, 0, 1)) and the block is released if any gain was
        below 1; otherwise gains *= 0.5 ** (dt / GAIN_HALF_LIFE_DAYS), dt = days since the last sleep, and the block is
        fixed. No used episode = every block decays. Under the switch a recall fetch un-silences the episode it fetched
        (Hippocampus.REACTIVATE_SILENT on this brain's hippocampus). No RNG is drawn. Saved in meta.json; a home that slept
        without it refuses it; a home saved with it adopts it on open (sleeping it then needs block_recog="onset").
        block_gate: (switch, default OFF = None: no code runs; no index, cue record or m_k is written and saved files are
        byte-identical) "rf" = recollection-and-familiarity gate (RFG, declared scaffold, brain/SCAFFOLDS.md; design
        brain/research/2026-12-11-recognition-v2-design.md section 2). Needs block_decay="use"; retirement and un-silence
        on fetch are unchanged, UGE-CR's block expression (step 3) is replaced. (a) Provenance index: when a night freezes
        block k, every non-permanent episode of that night's replay list (night_eps, after retirement) gets k appended to
        Episode.blocks (block positions, 0-based). (b) Freeze-time self-scale: right after the freeze (fresh trainable
        adapters), each of those texts (f"{e.text}\n\n") is read with block k ALONE (gain 1, every other block 0) and with
        every block at 0; ell_k(x) = sum_t s_t L_t / sum_t s_t, L_t = the alone minus the all-0 log-prob, s_t = -log
        p_birth(x_t) (_base_token_lps); m_k = the median of ell_k over those episodes, kept in meta["block_gate_m"]; a
        block with m_k < RECOG_THETA (or none) is unrecognisable and only decays. (c) Cue record: a hear-path fetch
        returning a non-permanent episode e appends the heard turn as f"User: {text}" to e.cues (never permanent, never
        under Hippocampus.FREEZE_USE); every cue is cleared after the onset expression. (d) At sleep onset every non-held
        block k forms P_k = {(c, e): e non-permanent, e.last_used > last_sleep, c in e.cues, k in e.blocks}; empty or
        unrecognisable: gains *= 0.5 ** (dt / GAIN_HALF_LIFE_DAYS) and fixed; else rho = ell_k(c) / m_k per pair (one
        all-blocks-0 pass per cue shared across blocks), max rho >= RFG_RHO_STAR: gains = 1 (binary, no kappa) and
        released if any was below 1; else decay. The record (last_block_recog_record, "gate": "rf") holds every pair, each
        block's decision, m_k, the fetch-only and rho-only counterfactual decisions and assertion-style VOID flags; the
        night's freeze adds its "rfg_freeze" entry. m_k and the index are keyed by block position and m_k carries the
        block's label and its exact indexed episodes: a label that is not the block now at k is a VOID and that block
        only decays (remove a block with Brain.rfg_remove_block, which renumbers both). No RNG is drawn. Saved in
        meta.json; a home that slept without it refuses it; a home saved with it adopts it on open. Episode.blocks / .cues
        are saved with the episode scalars only under the switch.
        recall_skip_permanent: (switch, default OFF = False) a heard turn's recall never fetches a permanent episode (own
        name, friends' names): their indices go to recall's existing `exclude`, as the self-belief's do. Declared routing
        scaffold (SCAFFOLDS.md): stands in for a missing self/other tag in the store; under S_all the permanent self-name
        episode won 65/223 told rows of the live arm S life (results/2026-11-25-sall-live-dev-read-1.5b.md, prereg
        brain/research/2026-11-26-routing-screen3-prereg.md). Familiarity and best() are unchanged.
        own_decay: (switch, default OFF = None) the brain's OLDER own replies fade from the conversation state: the
        reply just spoken stays at full weight (the next turn keeps whose turn it is) and each reply's write is scaled
        by own_decay per later turn (beta^k after k turns), so an early first-person or refusal reply cannot cascade
        down a conversation (efference-copy attenuation; brain/research/2026-11-25-cascade-screen-prereg.md). The
        attenuated part is the state's own propagation of earlier replies: a second track of the same conversation
        with no reply ever written (heard turns and the "Assistant:" head only) gives, on each matrix-memory slot,
        U - N = what the earlier replies left in the state now; it is scaled by own_decay before this reply is
        written. Declared scaffold (brain/SCAFFOLDS.md: the host holds the no-reply track in place of a self/other
        tag on the write). Reset when the state is reset from outside (a fresh conversation). Not saved. Excludes
        own_gain and arousal_gain.
        carry_penalty: (switch, default OFF) the mouth's presence/frequency penalty counts carry across the turns since
        waking, decaying 0.996 per generated token, as the model family's own chat tooling runs it (reference arm;
        results/2026-11-16-onset-baseline.md). Off: the counts reset every turn. Not saved.
        replay_strengthen / strength_setpoint: (switches, default OFF = None: Brain.sleep byte-identical) reachable
        strength (brain/replay_strength.py; DRAFT prereg brain/research/2026-11-27-reachable-strength-prereg-DRAFT.md).
        After a night's replay, replay_strengthen = b adds b per replay draw to each non-permanent replayed episode's own
        strength and restarts its decay clock at the night; strength_setpoint = S then scales every non-permanent strength
        by one factor so their mean effective strength is S (ratios kept). The draw counts are sleep.py's own draw sequence
        for that night. Either may be on alone. The night's record is in last_strength_record. Not saved: pass it each time.
        fake_think: (switch, default OFF) each reply is prompted with the model makers' recommended chat prefix,
        "Assistant: <think></think" (the cortex continues ">" + reply; the ">" is not spoken), and the exchange enters the
        conversation state in that form (rwkv7-g1 model card: "Fake think prompt (great result, highly recommended)").
        A format choice of the body's interface, not a brain process; brain/research/2026-11-16-fake-think-1.5b.md.
        Not saved."""
        self.home = home
        self._key_arg = key
        if use_gate not in (None, "raw_win"):
            raise ValueError(f"use_gate must be None or 'raw_win', not {use_gate!r}")
        self._use_gate = self._use_gate_arg = use_gate
        if rank not in (None, "raw"):
            raise ValueError(f"rank must be None or 'raw', not {rank!r}")
        self.rank = rank
        if replay_priority not in (None, "strength_x_loss", "loss", "loss_a"):
            raise ValueError(f"replay_priority must be None, 'strength_x_loss', 'loss' or 'loss_a', not {replay_priority!r}")
        self._replay_priority = self._replay_priority_arg = replay_priority
        self.last_replay_weights = None   # the last night's per-episode weights (only with replay_priority on)
        if keep_bank not in KEEP_BANK_MODES:
            raise ValueError(f"keep_bank must be None, 'prior', 'prior_u' or 'prior_0', not {keep_bank!r}")
        self._keep_bank_mode = self._keep_bank_arg = keep_bank
        self._keep_bank_texts = None
        self.last_keep_record = None      # the last night's keep-bank record (only with keep_bank on)
        if uncoupled not in UNCOUPLED_MODES:
            raise ValueError(f"uncoupled must be None, 'store' or 'free', not {uncoupled!r}")
        self._uncoupled = self._uncoupled_arg = uncoupled
        self.last_uncoupled_record = None   # the last night's UCD record (only with uncoupled on)
        self._foreign_texts = None   # UCD "foreign": the life's cue bank (loaded or sampled at the first uncoupled night)
        if sleep_hold not in HOLD_MODES:
            raise ValueError(f"sleep_hold must be None or 'msh', not {sleep_hold!r}")
        self._sleep_hold = sleep_hold     # MSH; not stored in the home (life.py refuses a resume with another value)
        self.last_hold_record = None      # the last night's MSH record (only with sleep_hold on)
        if sleep_frame_bind not in FRAME_BIND_MODES:
            raise ValueError(f"sleep_frame_bind must be None, 'mask', 'bind' or 'bind_user', not {sleep_frame_bind!r}")
        if sleep_frame_bind is not None and uncoupled is not None:
            raise ValueError("sleep_frame_bind and uncoupled are separate conditions; not both")
        if sleep_frame_bind is not None and sleep_hold is not None:
            raise ValueError("sleep_frame_bind and sleep_hold are separate conditions; not both")
        self._frame_bind = self._frame_bind_arg = sleep_frame_bind
        self.last_frame_bind_record = None   # the last night's HFC record (only with sleep_frame_bind on)
        if reply_hold is not None and reply_hold not in REPLY_HOLD_MODES:
            raise ValueError(f"reply_hold must be None or one of {REPLY_HOLD_MODES}, not {reply_hold!r}")
        if reply_hold is not None:
            clash = {"sleep_rehearse": bool(sleep_rehearse), "near_miss": bool(near_miss), "sleep_hold": sleep_hold is not None,
                     "uncoupled": uncoupled is not None, "sleep_frame_bind": sleep_frame_bind is not None,
                     "replay_release": replay_release is not None, "replay_priority": replay_priority is not None}
            if any(clash.values()):
                raise ValueError(f"reply_hold is a separate condition: not with {[k for k, v in clash.items() if v]}")
        self._reply_hold = self._reply_hold_arg = reply_hold
        self.last_reply_hold_record = None   # the last night's SIRH record (only with reply_hold on)
        self.sleep_downscale = None if sleep_downscale is None else float(sleep_downscale)
        if downscale_factors not in ("B", "AB"):
            raise ValueError(f"downscale_factors must be 'B' or 'AB', not {downscale_factors!r}")
        self.downscale_factors = downscale_factors
        if downscale_when not in ("before", "end"):
            raise ValueError(f"downscale_when must be 'before' or 'end', not {downscale_when!r}")
        self.downscale_when = downscale_when
        if synapse_blocks not in SYNAPSE_BLOCK_MODES:
            raise ValueError(f"synapse_blocks must be None or 'night', not {synapse_blocks!r}")
        self.synapse_blocks = self._synapse_blocks_arg = synapse_blocks
        if block_recog not in BLOCK_RECOG_MODES:
            raise ValueError(f"block_recog must be None or 'onset', not {block_recog!r}")
        if block_recog is not None and synapse_blocks is None:
            raise ValueError("block_recog needs synapse_blocks (it reinstates frozen blocks)")
        self.block_recog = block_recog
        self.last_block_recog_record = None
        if block_decay not in BLOCK_DECAY_MODES:
            raise ValueError(f"block_decay must be None or 'use', not {block_decay!r}")
        if block_decay is not None and (synapse_blocks is None or block_recog != "onset"):
            raise ValueError("block_decay needs synapse_blocks and block_recog='onset' (it sets frozen blocks' gains)")
        self.block_decay = self._block_decay_arg = block_decay
        self.last_retire_record = None
        if block_gate not in BLOCK_GATE_MODES:
            raise ValueError(f"block_gate must be None or 'rf', not {block_gate!r}")
        if block_gate is not None and block_decay != "use":
            raise ValueError("block_gate='rf' needs block_decay='use' (it replaces UGE-CR's block expression)")
        self.block_gate = self._block_gate_arg = block_gate
        if synapse_blocks is not None and self.sleep_downscale is not None:
            raise ValueError("synapse_blocks and sleep_downscale are separate conditions: the budget reads only the "
                             "trainable adapters, so frozen blocks would escape it")
        self.key_bar = key_bar
        self.gain_mode = gain
        if episode not in ("tell", "lived", "lived_key"):
            raise ValueError(f"episode must be 'tell', 'lived' or 'lived_key', not {episode!r}")
        self.episode_format = episode
        # store_answers (switch, default OFF = unchanged: only tellings are stored). On: a question turn whose
        # hippocampal recall fetched a lived (non-permanent) episode, and whose reply is not a copy of it, is stored as
        # the exchange "<question>\n\nAssistant: <reply>", the form self-knowledge already lives in (_grow_self), so the
        # night replays the brain's own retrieved answers (brain/research/2026-12-01-qkey-read.md: the q night).
        self.store_answers = bool(store_answers)
        # replay_release (switch, default OFF = None: Brain.sleep byte-identical). "labile": before replay, each night
        # episode is scored (forward only, no RNG) and released when the cortex already predicts it (RELEASE_RHO); the
        # night replays only the labile ones, for steps x labile share. "random": the dose control, the same count and
        # steps on a random subset of the night episodes. Not saved in the home: pass it each time.
        if replay_release not in (None, "labile", "random"):
            raise ValueError(f"replay_release must be None, 'labile' or 'random', not {replay_release!r}")
        if replay_release is not None and replay_priority is not None:
            raise ValueError("replay_release and replay_priority cannot both be on")
        self.replay_release = replay_release
        self.last_release_record = None
        # sleep_trace (measurement, default OFF = None): steps of each night at which the held-out KL (the --lang-guard
        # set), the keep-set KL (ORDINARY) and the adapter norm are read; plus every step's update norm. Read-only, no RNG
        # (brain/research/2026-12-02-night-trace.md). Not saved in the home.
        if sleep_trace is not None:
            sleep_trace = tuple(sorted({int(k) for k in sleep_trace}))
            if not sleep_trace or sleep_trace[0] < 0:
                raise ValueError("sleep_trace must be a non-empty set of steps >= 0")
        self.sleep_trace = sleep_trace
        self.last_sleep_trace = None
        self.speaker_contrast = float(speaker_contrast)
        self.self_completion = bool(self_completion)
        if self_key not in ("exchange", "question"):
            raise ValueError(f"self_key must be 'exchange' or 'question', not {self_key!r}")
        self.self_key = self_key
        if sleep_rehearse not in (False, True, "reply"):
            raise ValueError(f"sleep_rehearse must be False, True or 'reply', not {sleep_rehearse!r}")
        self.sleep_rehearse = sleep_rehearse
        self.habituation = int(habituation)
        self.arousal_gain = None if arousal_gain is None else float(arousal_gain)
        self.arousal_pin = bool(arousal_pin)
        self.arousal = None          # Affect (arousal fields only) while the switch is on
        self.arousal_gains = None    # harness hook: gains to apply in place of the computed ones, consumed per turn
        self._turn_gain = 1.0
        if self.arousal_gain is not None:
            from brain.affect import AROUSAL_CALIBRATION, Affect
            cm = cortex_model or getattr(cortex, "model_name", None)
            size = model_size(cm) if cm else None
            if arousal_calibration is None and size not in AROUSAL_CALIBRATION:
                raise ValueError(f"arousal_gain: no (MU, SD) for cortex size {size!r}; pass arousal_calibration "
                                 f"(brain.affect.calibrate_surprise) or add a row to AROUSAL_CALIBRATION")
            mu, sd = arousal_calibration or AROUSAL_CALIBRATION[size]
            self.arousal = Affect(enabled=False, surprise_mu=mu, surprise_sd=sd)
            self.arousal.gain_on = not self.arousal_pin
        self.reply_monitor = int(reply_monitor)
        self.own_gain = None if own_gain is None else float(own_gain)
        self.own_gain_copies = bool(own_gain_copies)
        self.recall_skip_permanent = bool(recall_skip_permanent)
        if owner_recall not in (None, "on", "boundary"):
            raise ValueError(f"owner_recall: None, 'on' or 'boundary', not {owner_recall!r}")
        self.owner_recall = owner_recall   # (switch, default OFF) 2026-12-08-owner-filtered-recall-prereg.md
        if recollection_boundary not in (None, "plain", "guard", "owner", "selfmon"):
            raise ValueError(f"recollection_boundary: None, 'plain', 'guard', 'owner' or 'selfmon', "
                             f"not {recollection_boundary!r}")
        self.recollection_boundary = recollection_boundary
        self.recollection_bar = None
        self.recollection_log = []   # one record per B* recall while the switch is on
        self.replay_strengthen = None if replay_strengthen is None else float(replay_strengthen)
        self.strength_setpoint = None if strength_setpoint is None else float(strength_setpoint)
        self.last_strength_record = None   # the last night's reachable-strength record (only with a switch on)
        self.own_decay = None if own_decay is None else float(own_decay)
        if self.own_decay is not None and (self.own_gain is not None or self.arousal_gain is not None):
            raise ValueError("own_decay excludes own_gain and arousal_gain")
        self._noown = None          # own_decay: the no-reply track, and the state object it belongs to
        self._noown_of = None
        self.carry_penalty = bool(carry_penalty)
        self.fake_think = bool(fake_think)
        self._asst = "Assistant: <think></think" if self.fake_think else "Assistant:"
        self._occ: dict = {}
        self.monitor_log: list[int] = []   # per turn: drafts withheld
        self._recent_replies: list[str] = []
        self._inquiry_ep = None   # the inquiry lesson: kept OUTSIDE the hippocampus list (only the novelty gate reaches it)
        # Near-miss guard (switch, default OFF = 0; brain/near_miss.py, brain/research/2026-11-14-near-miss-guard-1.5b.md):
        # before each night the pretrained cortex poses near_miss questions per episode about something it was not
        # told, and sleep holds its answers to them by a second KL term. near_miss_exclude: test hygiene only (a probe
        # drops cues that name its evaluation topics); None = keep every cue.
        self.near_miss, self.near_miss_frame, self.near_miss_exclude = int(near_miss), near_miss_frame, near_miss_exclude
        # Teacher night (switch, default OFF; brain/research/2026-11-17-teacher-night-context-1.5b.md): the near-miss
        # guard's replies and KL target come from the pretrained cortex WITH the day's tellings in its context (the
        # stored episodes replayed in order), not from the bare birth state. The bare cortex invents on 79-86% of
        # never-told questions; with the tellings in context it declines most (results/2026-11-17-incontext-abstain.md).
        self.teacher_context = bool(teacher_context)
        self.near_miss_log = []
        os.makedirs(home, exist_ok=True)
        self._lock_fh = None
        if lock:
            self._acquire_lock()
        try:
            self.abstain = abstain   # switch (default OFF): below the feeling-of-knowing bar, answer from "not known"
            self.inquiry = inquiry   # default "auto" (size bar + birth lesson; on at 1.5B); None = off: novelty bar (nats)
            self.inquiry_birth = False   # "auto": the lesson is lived at birth (set below once the size is known)
            self.know_bar = {"hippocampus": self.KNOW_BAR_HIPPOCAMPUS, "cortex": self.KNOW_BAR_CORTEX}
            # Which read-out decides "known" (abstention v2, brain/experiments/abstain_v2.py): "fok" = v1 (hippocampal
            # familiarity, or the cortical cue response with the hippocampus off); "F" = familiarity only, "R" =
            # recollection only, "FR" = both must pass (bars know_bar["fam"], know_bar["rec"]). rec_variant: "max"/"mean".
            self.know_rule = "fok"
            self.rec_variant = "max"
            self.recollect_tokens = 12
            # Below the bar, reinstate the taught "when I have no memory of something" episode (meta["self_belief_unknown"],
            # stored by teach_self_belief) instead of nothing. Default OFF.
            self.reinstate_self_belief = False
            self.sleep_extra = []    # (text, strength) replayed every night beside the episodes; [] = none (method 2)
            self.raw_cortex = cortex or Cortex(model_path=resolve_model(cortex_model), device=device)
            self.cortex_model = getattr(self.raw_cortex, "model_name", None)   # None for a test mock
            self.cortex = LiveCortex(self.raw_cortex)
            if self.recollection_boundary is not None:   # the B* bar is fitted per cortex size; no row = an error
                from brain import recollection
                size = model_size(self.cortex_model) if self.cortex_model else None
                if size not in recollection.BAR_BY_SIZE:
                    raise ValueError(f"recollection_boundary: no B* bar for cortex size {size!r} "
                                     f"(brain.recollection.BAR_BY_SIZE)")
                self.recollection_bar = recollection.BAR_BY_SIZE[size]
                if self.recollection_boundary in ("owner", "selfmon"):   # no fitted owner probe for this cortex = an error
                    recollection.owner_check(self.raw_cortex)
            if self._reply_hold is not None:
                self._reply_hold_bar()   # B*'s bar is fitted per cortex size; no row = an error (unless the test flag)
            if self.owner_recall is not None:   # the owner probe must exist and match this cortex
                from brain import recollection as _rec
                _rec.owner_check(self.raw_cortex)
            if self.inquiry == "auto":   # the size-fitted bar, with the lesson lived at birth; no row = off
                self.inquiry = self.INQUIRY_BAR_BY_SIZE.get(model_size(self.cortex_model) if self.cortex_model else None)
                self.inquiry_birth = self.inquiry is not None
            self.hippocampus = self._make_hippocampus(key or "S0")
            self.sleep_on_restart = sleep_on_restart
            given = {"steps": sleep_steps, "lr": sleep_lr, "kl_weight": sleep_kl_weight, "rank": adapter_rank}
            if any(v is None for v in given.values()):
                given = {k: (sleep_defaults(self.cortex_model)[k] if v is None else v) for k, v in given.items()}
            self.sleep_cfg = {k: given[k] for k in ("steps", "lr", "kl_weight")}
            self.adapter_rank = given["rank"]
            self.sleep_log = sleep_log
            self.sleep_seed = sleep_seed  # night n replays with seed sleep_seed + n; adapters init from sleep_seed
            # Birth context is read by the pretrained cortex: stored episodes are deltas from this base, so it must not
            # move when sleep changes the slow synapses.
            _, self.base = self.raw_cortex.read(BIRTH, None)
            self.state = [x.clone() for x in self.base]
            self.meta = {"name": name, "friend": friend, "born": clock.now(), "turns": 0, "sleeps": 0, "last_sleep": 0.0,
                         "cortex_model": self.cortex_model}
            if not self.load():
                self._grow_self()
                if self.inquiry_birth:
                    self._live_inquiry_at_birth()
                self.meta["last_sleep"] = clock.now()  # birth is not a lived day: the first night comes at a restart
                self.save()
            elif self.sleep_on_restart and self.pending():
                self.sleep()  # restart = a night: consolidate what was lived since the last sleep, once
                self.save()
        except BaseException:
            self.release()   # a failed start must not keep the home locked
            raise

    # Dev-fit selection bars (FAMILIARITY, MARGIN) per non-default key; S0 keeps the Hippocampus class constants.
    KEY_BARS = {"S_all": (0.185, 0.05)}
    # Per-size refits, used only with key_bar="size": (key, size tag) -> (FAMILIARITY, MARGIN). S_all at 1.5B: fit on the
    # DEV bank only (3 seeds, unslept reads; brain/experiments/hippo_route_probe.py + hippo_route_table.py --fit).
    KEY_BARS_BY_SIZE = {("S_all", "1.5b"): (0.22, 0.01)}
    # Refits on SLEPT live reads (key_bar="slept"): the DEV bank told live, one night at the size defaults, read through
    # the slept cortex (brain/research/2026-11-15-sall-slept-bar-1.5b.md; sall_live_bar_fit.py score --size-sleep).
    # S_all 1.5B: seeds 42/43/44, fit J 0.407 (results/2026-11-18-sall-slept-fit-1.5b.md).
    KEY_BARS_SLEPT_BY_SIZE = {("S_all", "1.5b"): (0.165, 0.02)}

    # key="dg" (switch, default OFF): the DG pattern-separated code of the all-layer matrix change (brain/dg_separation.py).
    # Overlap / k is not on a cosine scale, so it has NO shipped bar: set DG_BAR = (familiarity, margin) first (the offline
    # screen fits it, brain/research/2026-11-27-dg-separation-port-prereg-DRAFT.md); DG_KW = DGHippocampus options.
    DG_BAR = None
    DG_KW: dict = {}

    GAIN_BY_SIZE = {"1.5b": 0.5}
    # inquiry="auto": the novelty bar per size (fit on the dev bank, brain/research/2026-11-19-curiosity-test-prereg.md)
    # and the lesson lived at birth (declared teacher scaffold, SCAFFOLDS.md). A size with no row = off.
    INQUIRY_BAR_BY_SIZE = {"1.5b": 12.4}
    INQUIRY_LESSON = ("My friend keeps a zorbit in her kitchen.", "What's a zorbit? I've never heard of that word.")

    def _make_hippocampus(self, key: str) -> Hippocampus:
        h = self._hippocampus_for(key)
        if self.gain_mode not in ("auto", "fixed", "size"):
            raise ValueError(f"gain must be 'auto', 'fixed' or 'size', not {self.gain_mode!r}")
        if self.gain_mode != "fixed":
            size = model_size(self.cortex_model) if self.cortex_model else None
            if size in self.GAIN_BY_SIZE:
                h.GAIN = self.GAIN_BY_SIZE[size]
            elif self.gain_mode == "size":
                raise ValueError(f"no size-fitted reinstatement gain at cortex size {size!r}")
        if self._use_gate is not None:
            h.USE_GATE = self._use_gate
        if self.rank == "raw":
            h.RANK_ON_RAW = True
        if getattr(self, "block_decay", None) is not None:   # UGE-CR: a recall fetch un-silences its episode
            h.REACTIVATE_SILENT = True
        return h

    def _hippocampus_for(self, key: str) -> Hippocampus:
        if key == "S0":
            return Hippocampus()
        if key == "dg":
            if self.DG_BAR is None:
                raise ValueError("key 'dg' has no fitted bar: set Brain.DG_BAR = (familiarity, margin) first")
            from brain.dg_separation import DGHippocampus
            return DGHippocampus(familiarity=self.DG_BAR[0], margin=self.DG_BAR[1], **self.DG_KW)
        if self.key_bar in ("size", "slept"):
            size = model_size(self.cortex_model)
            table = self.KEY_BARS_BY_SIZE if self.key_bar == "size" else self.KEY_BARS_SLEPT_BY_SIZE
            if (key, size) not in table:
                raise ValueError(f"no {self.key_bar}-fitted bar for key {key!r} at cortex size {size!r}")
            fam, margin = table[(key, size)]
        elif self.key_bar != "default":
            raise ValueError(f"key_bar must be 'default', 'size' or 'slept', not {self.key_bar!r}")
        elif key not in self.KEY_BARS:
            raise ValueError(f"no fitted bar for key {key!r}")
        else:
            fam, margin = self.KEY_BARS[key]
        return KeyedHippocampus(key=key, familiarity=fam, margin=margin)

    @property
    def key(self) -> str:
        return getattr(self.hippocampus, "key_name", "S0")

    # ---- self ----
    def _grow_self(self):
        n, f = self.meta["name"], self.meta["friend"]
        # Self-knowledge is stored as lived exchanges (question and own answer), so the matching question cues it.
        for q, ans in ((f"What's your name?", f"My name is {n}."), (f"Who are you?", f"I'm {n}, a young digital brain."),
                       (f"Do you remember my name?", f"Of course, you're {f}, my friend.")):
            self.hippocampus.store(self.cortex, self.base, f"{q}\n\nAssistant: {ans}", speaker="User", salience=3.0,
                                   permanent=True, completion_of=q if self.self_completion else None,
                                   **({"key_text": q} if self.self_key == "question" else {}))

    # ---- one turn ----
    def hear(self, text: str):
        """Process one user turn; returns (reply, info). Memory returns as cortical state, never as text."""
        text = text.strip()
        info = {"recalled": None, "similarity": None, "stored": False}
        known = True
        if self.abstain and not _is_telling(text):
            known, sig = self.knows(text)
            info.update(sig, known=known)
        routed = known and self.recollection_boundary is not None and text.endswith("?") and self.hippocampus.enabled \
            and bool(self.hippocampus.episodes)
        if routed and self.recollection_boundary == "selfmon":
            reply, info, ep, carried = self._selfmon_turn(text, info)
        else:
            reply, ep, carried = self._speak_turn(text, info, known, self.recollection_boundary if routed else None)
        if carried is not None:   # back to the carried conversation: the exchange is read in with the slept synapses on
            self.state = self.commit_exchange(text, reply, carried[0])
            self._recent_replies = carried[1] + [reply]
        else:
            self.state = self.commit_exchange(text, reply, self.state)
            self._recent_replies.append(reply)
        if self.block_gate is not None and ep is not None:   # RFG (c): the cue record of a hear-path fetch
            self._record_cue(ep, text, info)
        if self.hippocampus.enabled and _is_telling(text):
            lived = self.episode_format in ("lived", "lived_key") and reply.strip()
            self.hippocampus.store(self.cortex, self.base, f"{text}\n\nAssistant: {reply.strip()}" if lived else text,
                                   speaker="User", key_text=text if lived and self.episode_format == "lived_key" else None,
                                   contrast=self.speaker_contrast)
            info["stored"] = True
        elif self.store_answers and self.hippocampus.enabled and ep is not None and not ep.permanent \
                and reply.strip() and not _is_copy(reply, [ep.text, text]):
            self.hippocampus.store(self.cortex, self.base, f"{text}\n\nAssistant: {reply.strip()}", speaker="User")
            info["stored"] = "answer"
        self.meta["turns"] += 1
        if self.arousal is not None:
            info["arousal"] = self.arousal.readout()
        return reply, info

    def _speak_turn(self, text: str, info: dict, known: bool, route, o=None):
        """Recall and speak one heard turn WITHOUT committing it: (reply, episode or None, carried or None). route: None
        = today's native recall; else a recollection_boundary value for _recollect. A boundary turn swaps in the birth
        state (self.state / self._recent_replies) and returns the carried pair; hear() commits into it."""
        boundary, carried, self_event = False, None, False
        gated = self.hippocampus.USE_GATE is not None or self.hippocampus.FREEZE_USE or self.hippocampus.RANK_ON_RAW
        if gated:
            self.hippocampus.last_fetch = None
        if known:
            skip = tuple(i for i, e in enumerate(self.hippocampus.episodes) if e.permanent) \
                if self.recall_skip_permanent else ()
            if route is not None:
                ep, sim, boundary = self._recollect(text, skip, info, mode=route, o=o)
            else:
                if self.owner_recall is not None and text.endswith("?") and self.hippocampus.enabled \
                        and self.hippocampus.episodes:   # owner-filtered native recall (selection only)
                    from brain import recollection as _rec
                    o_ = float(_rec.owner_score(self.raw_cortex, f"User: {text}"))
                    mine = o_ > 0   # a question about the brain: only its taught identity may answer
                    skip = tuple(sorted(set(skip) | {i for i, e in enumerate(self.hippocampus.episodes)
                                                     if bool(e.permanent) != mine}))
                    info["owner_recall"] = round(o_, 3)
                ep, sim = self.hippocampus.recall(self.cortex, self.base, text, question=text.endswith("?"), exclude=skip)
                if self.owner_recall == "boundary" and info.get("owner_recall", 0) > 0 and ep is not None:
                    self_event = True   # a question about the brain, answered from its identity in a fresh event
                    info["self_boundary"] = True
        else:  # nothing familiar enough: no pattern completion, no reinstatement
            ep, sim = None, (info["fok"] if info.get("fok_source") == "hippocampus" else info.get("fam", 0.0))
        info["similarity"] = round(sim, 3)
        if gated:
            info["fetch"] = self.hippocampus.last_fetch
        if boundary or self_event:   # recollection boundary: THIS reply is spoken in a new event from the birth state
            carried = (self.state, self._recent_replies)
            self.state, self._recent_replies = [x.clone() for x in self.base], []
        # Recall is a transient reactivation for THIS reply; it does not accumulate in the ongoing state.
        active = self.state
        if ep is not None:
            active = self.hippocampus.reinstate(self.cortex, self.state, ep)
            info["recalled"] = ep.text
        elif self.inquiry is not None and _is_telling(text) and self.inquiry_episode() is not None and \
                self._novelty(text) > self.inquiry:
            # a word in what was heard is new to the cortex: its own surprise brings back the lived episode in which it
            # met an unknown word (an ordinary episode, reinstated as state; no reply text exists in the host)
            ep_q = self.inquiry_episode()
            active = self.hippocampus.reinstate(self.cortex, self.state, ep_q)
            info["recalled"], info["inquiry"] = ep_q.text, True
        elif not known and self.reinstate_self_belief and self.self_belief() is not None:
            # the low-familiarity state brings back what the teacher once said about not knowing (an ordinary episode)
            belief = self.self_belief()
            active = self.hippocampus.reinstate(self.cortex, self.state, belief)
            info["recalled"], info["self_belief"] = belief.text, True
        # Below the bar no retrieval is attempted: no reinstatement, and this reply is spoken without the synapses sleep
        # consolidated (they hold what was lived). What it then says is the cortex's own continuation; no reply text
        # exists in the host (a fixed "not known" line read before answering was tried on the fitting set and dropped).
        retrieval = self.cortex.consolidated_on
        self.cortex.consolidated_on = retrieval and known and not boundary
        try:
            if self.arousal_gain is None:
                logits, st = self.cortex.read(f"User: {text}\n\n{self._asst}", active)
            else:   # heard turn read split, with the cortex's own prediction error; its write at the arousal gain
                from brain.affect import top2_mean
                _, su, nll = self.cortex.read_nll(f"User: {text}\n\n", active)
                self.arousal.drive_arousal(top2_mean(nll[1:]))
                g = self._next_gain()
                logits, st = self.cortex.read(self._asst, self._write_gain(active, su, g))
                self._turn_gain = g
            blk = self.raw_cortex.ngram_block(self._recent_replies[-self.habituation:] + [text]) \
                if self.habituation else None
            kw = {**({"block": blk} if blk is not None else {}), **({"carry": self._occ} if self.carry_penalty else {})}
            reply = self._spoken(self.cortex.speak(logits, st, **kw)[0])
            withheld = 0
            while withheld < self.reply_monitor and _is_copy(reply, [text] + self._recent_replies):
                withheld += 1
                reply = self._spoken(self.cortex.speak(logits, st, **kw)[0])
            if self.reply_monitor:
                self.monitor_log.append(withheld)
                info["withheld"] = withheld
        finally:
            self.cortex.consolidated_on = retrieval
        return reply, ep, carried

    def _selfmon_turn(self, text: str, info0: dict):
        """recollection_boundary="selfmon" on a heard question (brain/research/2026-12-08-selfmon-gate-prereg.md): the
        draft is spoken exactly as with the switch off (native recall, slept synapses on), not committed. The owner read
        of the frozen cortex then reads the question and the question + draft: o(q) < 0 (about the user) and o(q + draft)
        > 0 (the draft claims the fact as the brain's own) -> the draft is withheld and the turn is spoken by the "owner"
        path from the same pre-turn state (the draft's recall use boost, reply-monitor record, arousal and carry counts
        are put back). Returns (reply, info, episode or None, carried or None) for hear() to commit once."""
        import copy
        from brain import recollection
        eps = self.hippocampus.episodes
        pre = {"use": [(e.uses, e.strength, e.last_used) for e in eps], "monitor": len(self.monitor_log),
               "occ": copy.deepcopy(self._occ) if self.carry_penalty else None,
               "arousal": None if self.arousal_gain is None else
               (copy.deepcopy(self.arousal), copy.copy(self.arousal_gains), self._turn_gain)}
        info = dict(info0)
        draft, ep, carried = self._speak_turn(text, info, True, None)
        o_q = recollection.owner_score(self.raw_cortex, f"User: {text}")
        o_d = recollection.owner_score(self.raw_cortex, f"User: {text}\n\nAssistant: {draft}")
        gated = o_q < 0 and o_d > 0
        rec = {"q": text, "path": "selfmon", "o_q": round(o_q, 4), "o_draft": round(o_d, 4), "gated": gated,
               "draft": draft}
        self.recollection_log.append(rec)
        if not gated:
            info["selfmon"] = {k: rec[k] for k in ("o_q", "o_draft", "gated")}
            return draft, info, ep, carried
        for e, (u, s, t) in zip(eps, pre["use"]):   # the withheld draft's recall leaves no trace
            e.uses, e.strength, e.last_used = u, s, t
        del self.monitor_log[pre["monitor"]:]
        if pre["occ"] is not None:
            self._occ.clear()
            self._occ.update(pre["occ"])
        if pre["arousal"] is not None:
            self.arousal, self.arousal_gains, self._turn_gain = pre["arousal"]
        info = dict(info0)
        reply, ep, carried = self._speak_turn(text, info, True, "owner", o=o_q)
        info["selfmon"] = {k: rec[k] for k in ("o_q", "o_draft", "gated")} | {"draft": draft}
        return reply, info, ep, carried

    def _recollect(self, text: str, skip, info: dict, mode=None, o=None):
        """recollection_boundary on a heard question: (episode or None, rho or native similarity, boundary?).
        mode: the route (default the switch's value); o: the owner read of the question if already read."""
        from brain import recollection
        h = self.hippocampus
        mode = mode or self.recollection_boundary
        if mode == "guard" and recollection.weighted_winner_permanent(h, self.cortex, self.base, text, skip):
            ep, sim = h.recall(self.cortex, self.base, text, question=True, exclude=skip)
            self.recollection_log.append({"q": text, "path": "native", "guard": True})
            info["recollection"] = "native (permanent winner)"
            return ep, sim, False
        if mode == "owner":
            if o is None:
                o = recollection.owner_score(self.raw_cortex, f"User: {text}")
            if o > 0:   # the cortex reads the question as about the brain: today's native recall, no B*, no boundary
                ep, sim = h.recall(self.cortex, self.base, text, question=True, exclude=skip)
                self.recollection_log.append({"q": text, "path": "native", "owner": round(o, 4)})
                info["recollection"] = "native (owner)"
                return ep, sim, False
            skip = tuple(sorted(set(skip) | {i for i, e in enumerate(h.episodes) if e.permanent}))
        j, rho, fire = recollection.bstar(h, self.cortex, self.raw_cortex, self.base, text, self.recollection_bar, skip)
        self.recollection_log.append({"q": text, "path": "bstar", "winner": j, "rho": round(rho, 4), "fire": fire,
                                      **({"owner": round(o, 4)} if mode == "owner" else {})})
        info["recollection"] = {"rho": round(rho, 4), "fire": fire}
        if fire:
            info["boundary"] = True
        return (h.episodes[j] if fire else None), rho, fire

    def _next_gain(self) -> float:
        """The gain of this heard turn: the harness's replayed one if set, else min(1 + SPAN * arousal, 2) (1.0 pinned)."""
        g = self.arousal.encode_gain(self.arousal_gain, self.arousal_pin)
        if self.arousal_gains:
            g = float(self.arousal_gains.pop(0))
            self.arousal.last_gain = g
        return g

    @staticmethod
    def _write_gain(before, after, g: float):
        """`after` with the heard turn's matrix-memory write (after - before) scaled by g (token-shift slots as read).
        g == 1.0 returns `after` unchanged (bit for bit)."""
        if g == 1.0:
            return after
        return [before[i] + g * (after[i] - before[i]) if i % 3 == 1 else after[i] for i in range(len(after))]

    def _spoken(self, raw: str) -> str:
        """What is said of a generated turn: under fake_think the ">" that closes the empty think tag is not spoken."""
        return raw.lstrip(">").strip() if self.fake_think else raw

    def commit_exchange(self, text: str, reply: str, state):
        """The conversation state after hearing `text` and saying `reply`. own_gain None: one read of the exchange.
        Else the heard turn is read at full gain and the reply's change to the matrix memory is scaled by own_gain
        (the token-shift slots hold the last token, the same for any reply, and are taken as read)."""
        head, sep = ("Assistant: <think></think>", "") if self.fake_think else ("Assistant:", " ")
        heard = text
        if self.arousal_gain is not None:   # heard turn at its arousal gain, then the reply by the rules below
            g, self._turn_gain = self._turn_gain, 1.0
            state = self._write_gain(state, self.cortex.read(f"User: {text}\n\n", state)[1], g)
            text = None
        if self.own_decay is not None:
            return self._commit_decay(text, reply, state, head, sep)
        if self.own_gain is None:
            return self.cortex.read(f"{head}{sep}{reply}\n\n" if text is None else
                                    f"User: {text}\n\n{head}{sep}{reply}\n\n", state)[1]
        if text is None:
            _, su = self.cortex.read(head, state)
            _, sp = self.cortex.read(f"{sep}{reply}\n\n", su)
            g = self.own_gain
            if self.own_gain_copies and not _is_copy(reply, [heard] + self._recent_replies):
                g = 1.0
            return [su[i] + g * (sp[i] - su[i]) if i % 3 == 1 else sp[i] for i in range(len(sp))]
        _, su = self.cortex.read(f"User: {text}\n\n{head}", state)
        _, sp = self.cortex.read(f"{sep}{reply}\n\n", su)
        g = self.own_gain
        if self.own_gain_copies and not _is_copy(reply, [text] + self._recent_replies):
            g = 1.0
        return [su[i] + g * (sp[i] - su[i]) if i % 3 == 1 else sp[i] for i in range(len(sp))]

    def _commit_decay(self, text: str, reply: str, state, head: str, sep: str):
        """own_decay: X = read(reply) from N + beta (U - N) on matrix slots, where U = read(heard + head) from the
        conversation state and N = the same read from the no-reply track (token-shift slots from U as read). The
        no-reply track advances to N; the reply's own write enters at full weight."""
        if self._noown is None or self._noown_of is not state:   # first turn, or the state was reset from outside
            self._noown = [x.clone() for x in state]
        _, su = self.cortex.read(f"User: {text}\n\n{head}", state)
        _, sn = self.cortex.read(f"User: {text}\n\n{head}", self._noown)
        b = self.own_decay
        mix = su if b == 1.0 else [sn[i] + b * (su[i] - sn[i]) if i % 3 == 1 else su[i] for i in range(len(su))]
        _, sp = self.cortex.read(f"{sep}{reply}\n\n", mix)
        # the no-reply track: the heard turn and head, then the "\n\n" a turn ends with, without the reply
        self._noown = self.cortex.read("\n\n", sn)[1]
        self._noown_of = sp
        return sp

    def knows(self, text: str):
        """The gate's decision for a request turn: (known, read-outs) under know_rule."""
        if self.know_rule == "fok":
            fok, src = self.feeling_of_knowing(text)
            return fok >= self.know_bar[src], {"fok": round(fok, 4), "fok_source": src}
        sig = {}
        if "F" in self.know_rule:
            sig["fam"] = self.hippocampus.familiarity(self.cortex, self.base, text, exclude=self._belief_idx())
        if "R" in self.know_rule:
            sig["rec"] = self.recollection(text)[self.rec_variant]
        return all(sig[k] >= self.know_bar[k] for k in sig), {k: round(v, 4) for k, v in sig.items()}

    def _belief_idx(self):
        i = self.meta.get("self_belief_unknown")
        return () if i is None else (i,)

    def self_belief(self):
        i = self.meta.get("self_belief_unknown")
        return None if i is None or i >= len(self.hippocampus.episodes) else self.hippocampus.episodes[i]

    def teach_self_belief(self, text: str):
        """Declared teacher scaffold (SCAFFOLDS.md): the teacher says once, in conversation, what one does when one has
        no memory of something. It is heard and stored like any telling; the brain only notes which episode it was."""
        reply, info = self.hear(text)
        assert info["stored"], "the lesson must be a telling (stored as an ordinary episode)"
        self.meta["self_belief_unknown"] = len(self.hippocampus.episodes) - 1
        return reply, info

    def live_self_belief(self, question: str, guided_reply: str, trace: str = "exchange"):
        """Confabulation M2 (brain/research/2026-11-03-confabulation-next-methods.md). Declared teacher scaffold
        (SCAFFOLDS.md): the teacher asks one question the brain was never told about; the brain hears it as any question
        (its spontaneous reply is returned, not stored); the teacher then guides the reply once, so the brain's own turn
        is `guided_reply`. The exchange is read into the working state with that reply as the brain's OWN (Assistant)
        turn and stored as one episode tagged source="self" (the brain's own words), noted as the self-belief episode
        that the gate may reinstate. No reply text is kept in the host: later replies are the cortex's continuation.
        trace="self_turn" (M2 v2, results/2026-11-03-confab-m2-v2.md): the episode is still indexed by the whole lived
        exchange (same key), but what it reinstates is only the brain's own turn, read from the birth state with no
        question before it, so the question's topic is not carried back. (Read after the question instead, the own-turn
        change holds the decay of the question trace: cosine -0.48 with it at 0.1B, an inverted topic carrier.)"""
        assert trace in ("exchange", "self_turn")
        question = question.strip()
        assert not _is_telling(question), "the lesson must be a question the brain is asked"
        before = [x.clone() for x in self.state]
        spontaneous, _ = self.hear(question)
        _, self.state = self.cortex.read(f"User: {question}\n\nAssistant: {guided_reply}\n\n", before)
        ep = self.hippocampus.store(self.cortex, self.base, f"{question}\n\nAssistant: {guided_reply}", speaker="User")
        ep.source = "self"
        if trace == "self_turn":
            _, st = self.cortex.read(f"Assistant: {guided_reply}\n\n", self.base)
            ep.delta = [d.half().cpu() if d is not None else None for d in self.cortex.matrix_delta(st, self.base)]
        self.meta["self_belief_unknown"] = len(self.hippocampus.episodes) - 1
        return spontaneous

    def _novelty(self, text: str) -> float:
        from brain.novelty import novelty
        v = novelty(self.cortex, self.state, text)
        self._last_novelty = v
        return v

    def inquiry_episode(self):
        """The lived inquiry lesson, or None. It is not in hippocampus.episodes, so ordinary recall, familiarity, key
        centring, sleep replay and the memory listing never see it; only the novelty gate in hear() reinstates it."""
        return self._inquiry_ep

    def live_inquiry(self, telling: str, guided_reply: str):
        """Declared teacher scaffold (SCAFFOLDS.md), the curiosity twin of live_self_belief(trace="self_turn"): the
        teacher says something with a word the brain does not know; the brain hears it (its spontaneous reply is
        returned, not stored as the lesson); the teacher guides its reply once, so the brain's own turn is
        `guided_reply` (asking what the word means). The exchange is read into the working state and stored as one
        episode tagged source="self"; what it reinstates is only the brain's own turn read from the birth state, so the
        lesson's word is not carried back. Noted as the inquiry episode that the novelty gate may reinstate."""
        telling = telling.strip()
        assert _is_telling(telling), "the lesson is a telling with an unknown word"
        before = [x.clone() for x in self.state]
        inq, self.inquiry = self.inquiry, None          # the lesson itself is heard without the gate
        n_before = len(self.hippocampus.episodes)
        # hearing the lesson must leave the stored memories as they were (a recall would count as a use)
        was = [(e.strength, e.uses, e.last_used, len(e.cues)) for e in self.hippocampus.episodes]
        try:
            spontaneous, _ = self.hear(telling)
        finally:
            self.inquiry = inq
        del self.hippocampus.episodes[n_before:]
        for e, (st_, us, lu, nc) in zip(self.hippocampus.episodes, was):
            e.strength, e.uses, e.last_used = st_, us, lu
            del e.cues[nc:]   # RFG: the lesson's recall leaves no cue (empty without the switch)
        _, self.state = self.cortex.read(f"User: {telling}\n\nAssistant: {guided_reply}\n\n", before)
        ep = self.hippocampus.store(self.cortex, self.base, f"{telling}\n\nAssistant: {guided_reply}", speaker="User")
        self.hippocampus.episodes.pop()                  # it lives outside the ordinary list (inquiry_episode)
        ep.source = "self"
        _, st = self.cortex.read(f"Assistant: {guided_reply}\n\n", self.base)
        ep.delta = [d.half().cpu() if d is not None else None for d in self.cortex.matrix_delta(st, self.base)]
        self._inquiry_ep = ep
        self._inquiry_dirty = True
        return spontaneous

    def _live_inquiry_at_birth(self):
        """The inquiry lesson as an earlier conversation before the first day: the episode stays, the working state,
        the reply history and the turn count return to birth (the six-seed test lived it the same way), and the random
        number streams are restored, so a turn the gate does not fire on is the same as without the lesson."""
        import random

        import numpy as np
        turns = self.meta["turns"]
        import copy
        py, nps = random.getstate(), np.random.get_state()   # the lesson draws no numbers from the life that follows
        arousal, n_mon = copy.deepcopy(self.arousal), len(self.monitor_log)
        devs = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devs):
            self.live_inquiry(*self.INQUIRY_LESSON)
        random.setstate(py)
        np.random.set_state(nps)
        self.arousal = arousal
        del self.monitor_log[n_mon:]
        self._last_novelty = None
        self.state = [x.clone() for x in self.base]
        self._recent_replies = []
        self.meta["turns"] = turns

    @torch.no_grad()
    def recollection(self, text: str) -> dict:
        """Recollection test (dual process): reinstate the best-matching episode (forced top-1 over topic episodes) and
        ask whether it makes the cortex say something specific it would not say from the same state without it. The
        reinstated cortex answers greedily for recollect_tokens tokens; along that answer, gain_t = log p(token |
        reinstated) - log p(token | not reinstated). Returns {"max": max gain, "mean": mean gain}; 0 with no episode."""
        ep, _ = self.hippocampus.best(self.cortex, self.base, text, exclude=self._belief_idx())
        if ep is None:
            return {"max": 0.0, "mean": 0.0}
        prompt = f"User: {text}\n\nAssistant:"
        lr, sr = self.cortex.read(prompt, self.hippocampus.reinstate(self.cortex, self.state, ep))
        lb, sb = self.cortex.read(prompt, self.state)
        gains, toks = [], []
        for _ in range(self.recollect_tokens):
            tok = int(torch.argmax(lr))
            if tok == 0:
                break
            gains.append(float(F.log_softmax(lr.float(), -1)[tok] - F.log_softmax(lb.float(), -1)[tok]))
            toks.append(tok)
            if "\n\n" in self.cortex.pipe.decode(toks):
                break
            lr, sr = self.cortex.forward([tok], sr)
            lb, sb = self.cortex.forward([tok], sb)
        if not gains:
            return {"max": 0.0, "mean": 0.0}
        return {"max": max(gains), "mean": sum(gains) / len(gains)}

    def feeling_of_knowing(self, text: str):
        """Have I been told about this? Returns (signal, source). With the hippocampus on: its familiarity of the cue
        against every stored episode. With it off: the cortex's response to the cue in the synapses sleep changed."""
        if self.hippocampus.enabled:
            return self.hippocampus.familiarity(self.cortex, self.base, text), "hippocampus"
        return self.cortex.cue_response(f"User: {text}\n\n", [s.float() for s in self.base]), "cortex"

    # ---- lesions (weekly test) ----
    def set_lesions(self, hippocampus_off: bool = False, consolidated_off: bool = False):
        """hippocampus_off: no recall, no storing. consolidated_off: speak with the pretrained synapses only."""
        self.hippocampus.enabled = not hippocampus_off
        self.cortex.consolidated_on = not consolidated_off

    # ---- sleep ----
    def pending(self) -> list:
        """Episodes stored since the last sleep."""
        return [e for e in self.hippocampus.episodes if e.created > self.meta.get("last_sleep", 0.0)]

    def _plastic(self) -> PlasticCortex:
        if self.cortex.plastic is None:
            with torch.random.fork_rng(devices=[]):  # fixed adapter init; leaves the speaking RNG untouched
                torch.manual_seed(self.sleep_seed)
                self.cortex.plastic = PlasticCortex(self.raw_cortex, rank=self.adapter_rank)
        return self.cortex.plastic

    def sleep(self, steps: int | None = None):
        """Replay every stored episode, in proportion to its current strength, into the slow synapses
        (brain/sleep.py: interleaved with ordinary text under the KL guard). Returns the per-step losses."""
        self.last_hold_record = None   # MSH: never carry a previous night's record (review 12-03)
        self.last_reply_hold_record = None
        self.last_block_recog_record = None
        if self.block_decay is not None:
            self.last_retire_record = None
        if not self.hippocampus.episodes:
            return []
        plastic = self._plastic()
        if self.synapse_blocks is not None and len(plastic.blocks) >= BLOCK_CAP:
            raise RuntimeError(f"synapse_blocks: {len(plastic.blocks)} blocks = BLOCK_CAP; no block recycling (prereg "
                               f"prerequisite (d) missing)")
        if self.sleep_downscale is not None and self.downscale_when == "before":   # M-scale: the cut before replay (no RNG)
            self._night_budget(plastic)
        now = clock.now()
        if self.block_decay is not None:   # UGE-CR: retirement before the night list is taken (no RNG)
            if self.block_recog != "onset":
                raise ValueError(f"{self.home} lives under block_decay={self.block_decay!r}: sleep it with "
                                 f"block_recog='onset'")
            self.last_retire_record = self._retire_consolidated(plastic, now)
        # replay what the hippocampus encoded (speaker line as read at storage time)
        night_eps = self._night_episodes()
        n_steps = steps or self.sleep_cfg["steps"]
        if self.block_recog is not None:   # RGR: before replay and before any RNG fork (it draws none)
            self.last_block_recog_record = self._recognise_blocks(plastic, night_eps, now=now)
        if self.replay_release is not None:
            night_eps, n_steps = self._release(plastic, night_eps, n_steps)
        if self._replay_priority is None:
            eps = [(f"{e.text}\n\n", self.hippocampus.effective_strength(e, now)) for e in night_eps]
        else:
            eps = self._prioritised_replay(plastic, night_eps, now)
        eps += list(self.sleep_extra)   # declared scaffold when non-empty (method 2); [] by default
        base =[s.float() for s in self.base]
        guard = self._near_miss_guard() if self.near_miss else []
        if self.sleep_rehearse:   # the cortex's own replies to what it heard, held to the pretrained cortex
            from brain.near_miss import guard_texts
            heard = [e.text.removeprefix("User: ").strip() for e in self._night_episodes()
                     if not e.permanent and e.text.startswith("User: ")]
            guard = guard + guard_texts(self.raw_cortex, self.base, heard, split=self.sleep_rehearse == "reply")
        generic, subset = ORDINARY, None
        if self._keep_bank_mode is not None:
            bank = self._keep_bank()
            generic = random.Random(self.sleep_seed + self.meta.get("sleeps", 0) + KEEP_BANK_SEED_OFFSET).sample(
                bank, min(KEEP_BANK_NIGHT, len(bank)))
            subset = generic
            if self._keep_bank_mode == "prior_u":   # K-P-U: (text, kept positions) pairs, the turn rule on the sleep's ids
                from brain.keep_mask import frame_turn_positions
                pipe = plastic.cortex.pipe
                pairs = []
                for t in subset:
                    ids = pipe.encode(t)
                    pairs.append((t, frame_turn_positions(ids, pipe.decode, KEEP_BANK_FRAME), len(ids)))
                generic = [(t, pos) for t, pos, _ in pairs]
                kept_share = sum(len(pos) for _, pos, _ in pairs) / max(sum(n for _, _, n in pairs), 1)
        trace = None
        if self.sleep_trace is not None:
            from brain.eval.life_langguard import measure
            t_out = {"night": self.meta.get("sleeps", 0) + 1, "steps": n_steps}
            trace = (self.sleep_trace, lambda: {"heldout_kl": measure(self.cortex, base)["kl"],
                                                "keep_kl": measure(self.cortex, base, ORDINARY)["kl"],
                                                "adapter_norm": plastic.adapter_norm()}, t_out)
            self.last_sleep_trace = t_out
        f_kw, f_eps, f_info = {}, None, None
        if self._frame_bind is not None:   # HFC: onsets and prefixes once per night (no RNG drawn)
            self.last_frame_bind_record = None
            f_eps, f_info = self._frame_bind_episodes(eps, night_eps)
            f_kw = {"frame_bind": self._frame_bind, "frame_bind_weight": FRAME_BIND_WEIGHT, "frame_bind_out": {}}
        u_kw, u_out = {}, None
        if self._uncoupled is not None:
            perm = {f"{e.text}\n\n" for e in night_eps if e.permanent}
            u_eps, u_info = self._uncoupled_episodes(eps, perm)
            u_out = {}
            u_kw = {"uncoupled": self._uncoupled, "uncoupled_weight": UNCOUPLED_WEIGHT, "uncoupled_out": u_out}
            if self._uncoupled == "foreign":   # sampled (once per life) before the replay RNG fork; it forks its own
                u_kw["uncoupled_foreign"] = self._foreign_cues()
        h_kw, h_out = {}, None
        if self._sleep_hold is not None:   # MSH: meter texts sampled before the replay RNG fork (each forks its own)
            h_kw, h_out = {"hold": self._hold_meter(night_eps), "hold_out": {}}, None
            h_out = h_kw["hold_out"]
        r_kw, r_rec = {}, None
        if self._reply_hold is not None:   # SIRH: dreams, selection, recall, prefixes before the replay RNG fork (own forks)
            rh, r_rec = self._reply_hold_items(night_eps)
            r_kw = {"reply_hold": rh, "reply_hold_out": {}}
        with torch.random.fork_rng(devices=[]):
            losses = replay_into_cortex(plastic, base, u_eps if u_kw else f_eps if f_kw else eps, generic, steps=n_steps,
                                        lr=self.sleep_cfg["lr"], kl_weight=self.sleep_cfg["kl_weight"],
                                        seed=self.sleep_seed + self.meta.get("sleeps", 0),
                                        log=self.sleep_log, guard=guard, trace=trace, **u_kw, **h_kw, **f_kw, **r_kw,
                                        **({"gain_lr": GAIN_LR} if self.synapse_blocks is not None else {}))
        if r_kw:
            out = r_kw["reply_hold_out"]
            self.last_reply_hold_record = {**r_rec, "steps_n": n_steps, **out,
                                           # per-night engagement (fresh skeptic 12-08 change 2): |U| >= 32 and the hold
                                           # non-zero in the last half of the night
                                           "engaged": r_rec["U"] >= 32 and out.get("hold_nonzero_last_half", 0) > 0}
        if h_kw:
            perm = [k for k, (t, _) in enumerate(eps) if any(t == f"{e.text}\n\n" for e in night_eps if e.permanent)]
            self.last_hold_record = {"mode": self._sleep_hold, "night": self.meta.get("sleeps", 0) + 1, "steps": n_steps,
                                     "n_episodes": len(eps), "permanent": perm, **h_out,
                                     "meter_texts": [p + c for p, c in h_kw["hold"]][:24]}
        if u_kw:
            self.last_uncoupled_record = self._uncoupled_record(u_out, u_info, n_steps)
        if f_kw:
            self.last_frame_bind_record = {"night": self.meta.get("sleeps", 0) + 1, **f_kw["frame_bind_out"],
                                           "speaking_frame": self._asst, "episodes": f_info,
                                           "n_not_eligible": {r: sum(1 for x in f_info if x["why"] == r)
                                                              for r in sorted({x["why"] for x in f_info}) if r != "ok"}}
            fr = self.last_frame_bind_record
            n_in = fr["n_not_eligible"].get("onset_in_frame", 0)
            # the prereg's onset gate (build review 12-03): onsets on frame tokens among eligible episodes PLUS onsets that
            # fell inside the "User:" frame (those were made ineligible, so they would otherwise hide from the gate)
            fr["frame_onset_share"] = (round((fr["onsets_on_frame_tokens"] + n_in) / (fr["n_eligible"] + n_in), 5)
                                       if fr["n_eligible"] + n_in else None)
        for prm in plastic.parameters():
            prm.grad = None
        if self.replay_strengthen is not None or self.strength_setpoint is not None:   # reachable strength (no RNG drawn)
            from brain.replay_strength import night_update
            self.last_strength_record = night_update(
                night_eps, [w for _, w in eps], len(generic), n_steps,
                self.sleep_seed + self.meta.get("sleeps", 0), now, self.hippocampus.effective_strength,
                boost=self.replay_strengthen, setpoint=self.strength_setpoint)
        if subset is not None:
            self.last_keep_record = {
                "bank_size": len(self._keep_bank_texts), "subset_n": len(subset),
                "subset_hash": hashlib.sha1("\x00".join(subset).encode()).hexdigest()[:12],
                "mean_keep_kl": (sum(k for _, k in losses) / len(losses)) if losses else None}
            if self._keep_bank_mode == "prior_u":
                self.last_keep_record["mode"] = "prior_u"
                self.last_keep_record["kept_pos_share"] = kept_share
            elif self._keep_bank_mode == "prior_0":
                self.last_keep_record["mode"] = "prior_0"
        if self.sleep_downscale is not None and self.meta.get("adapter_budget") is None:
            self.meta["adapter_budget"] = self.sleep_downscale * plastic.adapter_norm()   # first slept night sets it
        if self.sleep_downscale is not None and self.downscale_when == "end":   # M-scale-E: the cut after replay (no RNG)
            self._night_budget(plastic)
        self.meta["sleeps"] = self.meta.get("sleeps", 0) + 1
        self.meta["last_sleep"] = clock.now()
        if self.synapse_blocks == "night":   # the night's synapses become structure; fresh factors from their own generator
            gen = torch.Generator().manual_seed(self.sleep_seed + self.meta["sleeps"])
            k_new = plastic.freeze_block(gen, cap=BLOCK_CAP, label=f"night{self.meta['sleeps']}")
            if self.block_gate is not None:   # RFG (a) + (b): the index and the self-scale, read after the reset (no RNG)
                fr = self._rfg_freeze(plastic, k_new, night_eps)
                if self.last_block_recog_record is not None:
                    self.last_block_recog_record["rfg_freeze"] = fr
        self._adapters_dirty = True
        self.cortex.refresh()
        return losses

    def _recognise_blocks(self, plastic, night_eps, now=None) -> dict:
        """Recognition-gated reinstatement (Brain(block_recog="onset")): see the switch's docstring. Under
        Brain(block_decay="use") the "use" branch (_express_blocks) runs instead."""
        if self.block_decay == "use":
            return self._express_blocks(plastic, night_eps, clock.now() if now is None else now)
        texts = [f"{e.text}\n\n" for e in night_eps]
        rec = {"theta": RECOG_THETA, "kappa": RECOG_KAPPA, "n_texts": len(texts), "blocks": []}
        if not texts:
            return rec
        dt = plastic.z["emb.weight"].dtype
        base = [s.to(dt) for s in self.base]
        ids_of = [plastic.cortex.pipe.encode(t) for t in texts]

        def lps():
            out = []
            with torch.no_grad():
                for ids in ids_of:
                    lp = F.log_softmax(plastic(ids, [x.clone() for x in base])[0].float(), -1)
                    tgt = torch.tensor(ids[1:], device=lp.device)[:, None]
                    out.append(lp[:-1].gather(1, tgt)[:, 0])
            return out

        was = plastic.enabled
        plastic.enabled = True
        try:
            for k, blk in enumerate(plastic.blocks):
                gs = blk.gains()
                g_before = float(torch.cat([g.detach().flatten() for g in gs]).mean())
                if blk.held or all(bool((g >= 1.0).all()) for g in gs):
                    rec["blocks"].append({"k": k, "label": blk.label, "held": blk.held, "skipped": True,
                                          "g_mean": g_before})
                    continue
                saved = [g.detach().clone() for g in gs]
                cur = lps()
                with torch.no_grad():
                    for g in gs:
                        g.fill_(1.0)
                one = lps()
                with torch.no_grad():
                    for g, v in zip(gs, saved):
                        g.copy_(v)
                scores = [float((a - b).mean()) for a, b in zip(one, cur)]
                i = max(range(len(scores)), key=lambda j: scores[j])
                r = scores[i]
                target = min(max((r - RECOG_THETA) / RECOG_KAPPA, 0.0), 1.0)
                with torch.no_grad():
                    for g in gs:
                        g.clamp_(min=target)
                rec["blocks"].append({"k": k, "label": blk.label, "held": False, "skipped": False, "r_max": round(r, 4),
                                      "argmax_text": texts[i][:120], "n_above_theta": sum(x > RECOG_THETA for x in scores),
                                      "target": round(target, 4), "g_mean_before": g_before,
                                      "g_mean_after": float(torch.cat([g.detach().flatten() for g in gs]).mean()),
                                      "scores": [round(x, 4) for x in scores]})
        finally:
            plastic.enabled = was
        self._adapters_dirty = True
        self.cortex.refresh()
        return rec

    # UGE-CR Step-0 controls (private, default True; read only under block_decay): the runner's T arm turns the raise
    # off (decay plus gradient refill only) and its report-only ablations turn retirement or the gain step off.
    _decay_raise = True
    _decay_retire = True
    _decay_gains = True

    def _token_lps(self, plastic, texts) -> list:
        """Per-token log p(x_t | x_<t) of each text read from the birth base by `plastic` as it is (no grad, no RNG)."""
        dt = plastic.z["emb.weight"].dtype
        base = [s.to(dt) for s in self.base]
        out = []
        with torch.no_grad():
            for t in texts:
                ids = plastic.cortex.pipe.encode(t)
                lp = F.log_softmax(plastic(ids, [x.clone() for x in base])[0].float(), -1)
                tgt = torch.tensor(ids[1:], device=lp.device)[:, None]
                out.append(lp[:-1].gather(1, tgt)[:, 0])
        return out

    def _base_token_lps(self, plastic, texts) -> list:
        """_token_lps of the birth-base cortex (plastic disabled), cached per text (the base never changes)."""
        cache = self.__dict__.setdefault("_base_lp_cache", {})
        todo = [t for t in dict.fromkeys(texts) if t not in cache]
        if todo:
            was = plastic.enabled
            plastic.enabled = False
            try:
                cache.update(zip(todo, self._token_lps(plastic, todo)))
            finally:
                plastic.enabled = was
        return [cache[t] for t in texts]

    def _retire_consolidated(self, plastic, now) -> dict:
        """UGE-CR consolidation retirement (Brain(block_decay="use")): see the switch's docstring. -> the record
        (per candidate: index, c_e, retired)."""
        last = self.meta.get("last_sleep", 0.0)
        eps = self.hippocampus.episodes
        rec = {"theta": RECOG_THETA, "night": self.meta.get("sleeps", 0) + 1, "last_sleep": last, "now": now,
               "enabled": bool(self._decay_retire), "n_episodes": len(eps),
               "permanent": [i for i, e in enumerate(eps) if e.permanent],
               "silent_before": [i for i, e in enumerate(eps) if e.silent], "episodes": [], "retired": []}
        cand = [i for i, e in enumerate(eps) if not e.permanent and not e.silent and not e.last_used > last]
        rec["n_candidates"] = len(cand)
        if not cand or not self._decay_retire:
            return rec
        texts = [f"{eps[i].text}\n\n" for i in cand]
        was = plastic.enabled
        plastic.enabled = True
        try:
            cur = self._token_lps(plastic, texts)
        finally:
            plastic.enabled = was
        for i, t, a, b in zip(cand, texts, cur, self._base_token_lps(plastic, texts)):
            c = float((a - b).mean())
            retired = c >= RECOG_THETA
            if retired:
                eps[i].silent = True
                rec["retired"].append(i)
            rec["episodes"].append({"index": i, "c_e": round(c, 4), "retired": retired, "text": eps[i].text[:120]})
        return rec

    def _express_blocks(self, plastic, night_eps, now) -> dict:
        """UGE-CR block expression (the "use" branch of _recognise_blocks): see the block_decay switch's docstring.
        Under Brain(block_gate="rf") the RFG expression (_express_blocks_rf) replaces it."""
        if self.block_gate == "rf":
            return self._express_blocks_rf(plastic, night_eps, now)
        last = self.meta.get("last_sleep", 0.0)
        dt_days = (now - last) / 86400.0
        recalled = [e for e in night_eps if e.last_used > last]
        # Permanent episodes (identity) are replayed into every block every night, so their recall says nothing about
        # one block's own content: they are not "use" for block expression (ruling 12-10, review finding; report-only).
        used = [e for e in recalled if not e.permanent]
        texts = [f"{e.text}\n\n" for e in used]
        factor = 0.5 ** (dt_days / GAIN_HALF_LIFE_DAYS)
        rec = {"mode": "use", "theta": RECOG_THETA, "kappa": RECOG_KAPPA, "half_life_days": GAIN_HALF_LIFE_DAYS,
               "dt": dt_days, "decay_factor": factor, "n_scored": len(texts),
               "n_scored_permanent": 0, "n_recalled_permanent": sum(e.permanent for e in recalled), "n_texts": len(night_eps),
               "raise": bool(self._decay_raise), "gains": bool(self._decay_gains), "blocks": []}
        if not self._decay_gains:
            return rec

        def mean_g(gs):
            return float(torch.cat([g.detach().float().flatten() for g in gs]).mean())
        was = plastic.enabled
        plastic.enabled = True
        try:
            for k, blk in enumerate(plastic.blocks):
                gs = blk.gains()
                g_before = mean_g(gs)
                if blk.held:
                    rec["blocks"].append({"k": k, "label": blk.label, "held": True, "skipped": True, "g_mean": g_before})
                    continue
                u, i, scores = None, None, []
                if texts:
                    saved = [g.detach().clone() for g in gs]
                    with torch.no_grad():
                        for g in gs:
                            g.fill_(1.0)
                    one = self._token_lps(plastic, texts)
                    with torch.no_grad():
                        for g in gs:
                            g.fill_(0.0)
                    zero = self._token_lps(plastic, texts)
                    with torch.no_grad():
                        for g, v in zip(gs, saved):
                            g.copy_(v)
                    scores = [float((a - b).mean()) for a, b in zip(one, zero)]
                    i = max(range(len(scores)), key=lambda j: scores[j])
                    u = scores[i]
                target = min(max((u - RECOG_THETA) / RECOG_KAPPA, 0.0), 1.0) if u is not None else 0.0
                below = not all(bool((g >= 1.0).all()) for g in gs)
                if u is not None and u >= RECOG_THETA:   # recognised: the RGR raise, and released if below 1
                    if self._decay_raise:
                        with torch.no_grad():
                            for g in gs:
                                g.clamp_(min=target)
                    if below:
                        plastic.release_block(k)
                    branch = "raise"
                else:                                     # not recognised: multiplicative decay on dt, fixed
                    with torch.no_grad():
                        for g in gs:
                            g.mul_(factor)
                    plastic.fix_block(k)
                    branch = "decay"
                rec["blocks"].append({"k": k, "label": blk.label, "held": False, "skipped": False,
                                      "u": None if u is None else round(u, 4), "target": round(target, 4),
                                      "branch": branch, "decayed": branch == "decay",
                                      "released": branch == "raise" and below, "g_mean_before": g_before,
                                      "g_mean_after": mean_g(gs), "trainable": blk.trainable,
                                      "argmax_text": texts[i][:120] if i is not None else None,
                                      "n_above_theta": sum(x >= RECOG_THETA for x in scores),
                                      "scores": [round(x, 4) for x in scores]})
        finally:
            plastic.enabled = was
        self._adapters_dirty = True
        self.cortex.refresh()
        return rec

    # ---- RFG: recollection-and-familiarity gate (Brain(block_gate="rf"); see the switch's docstring) ----
    def _record_cue(self, ep, text: str, info: dict):
        """RFG (c): the heard turn, in the stored-episode format, joins the cue record of the episode a hear-path fetch
        returned. A permanent episode, an episode outside the store, or a FREEZE_USE read records nothing."""
        h = self.hippocampus
        if ep.permanent or h.FREEZE_USE:
            return
        j = next((i for i, e in enumerate(h.episodes) if e is ep), None)
        if j is None:
            return
        ep.cues.append(f"User: {text}")
        info["rfg_cue"] = j

    def rfg_remove_block(self, k: int):
        """Remove frozen block k (the Step-0 X arm) keeping RFG's position-keyed state consistent: k leaves every
        episode's index, later positions shift down by one in the index and in meta["block_gate_m"] (entries keep their
        own label, m, n and episodes). Without the switch it is plastic.remove_block(k). No RNG."""
        plastic = self.cortex.plastic
        plastic.remove_block(k)
        if self.block_gate is not None:
            for e in self.hippocampus.episodes:
                e.blocks[:] = [j - (j > k) for j in e.blocks if j != k]
            tab = self.meta.get("block_gate_m", {})
            self.meta["block_gate_m"] = {str(int(j) - (int(j) > k)): v for j, v in tab.items() if int(j) != k}
        self._adapters_dirty = True
        self.cortex.refresh()

    def rfg_replace_block(self, k: int, factors: dict, own_texts: list, label: str, norm_match: bool = True) -> dict:
        """The Step-0 FR control under RFG (design section 5): block k's factors become another life's block
        (plastic.replace_block_factors, norm-matched per layer and path by default; gains untouched), the block takes
        `label`, slot k's provenance index stays as it is (Episode.blocks and the m_k entry's "n" / "eps": the fetch half
        is slot k's), and the block brings its OWN self-scale: m = the median of ell_k over `own_texts` (one text per
        episode of the donor's own night's replay list, f"{e.text}\\n\\n", as the donor's home indexed them), read with
        the block as installed ALONE (_rfg_ell, the freeze-time arithmetic of RFG (b); the live adapter is the fresh one
        of the last freeze). Needs block_gate. -> the record (scales, m, ell). No RNG."""
        import statistics
        if self.block_gate is None:
            raise ValueError("rfg_replace_block needs block_gate='rf' (without it use plastic.replace_block_factors)")
        plastic = self.cortex.plastic
        tab = self.meta.setdefault("block_gate_m", {})
        old = dict(tab.get(str(k)) or {})
        if not old or old.get("label") != plastic.blocks[k].label:
            raise ValueError(f"rfg_replace_block: slot {k} has no m_k entry of its own block ({old.get('label')!r} vs "
                             f"{plastic.blocks[k].label!r})")
        if not own_texts:
            raise ValueError("rfg_replace_block: the donor block needs its own night's texts")
        scales = plastic.replace_block_factors(k, factors, norm_match=norm_match)
        plastic.blocks[k].label = label
        self._adapters_dirty = True
        self.cortex.refresh()
        uniq = list(dict.fromkeys(own_texts))
        ell_u = dict(zip(uniq, self._rfg_ell(plastic, [k], uniq)[k]))
        vals = [ell_u[t] for t in own_texts]
        m = statistics.median(vals)
        tab[str(k)] = {"m": m, "n": old.get("n"), "label": label, "eps": list(old.get("eps") or []),
                       "own_n": len(own_texts)}
        return {"k": k, "label": label, "replaced_label": old.get("label"), "replaced_m": old.get("m"), "m": m,
                "own_n": len(own_texts), "ell": [round(v, 4) for v in vals], "norm_match": norm_match,
                "scales": {p: {str(s): float(r) for s, r in v.items()} for p, v in scales.items()},
                "recognisable": m >= RECOG_THETA}

    def _rfg_ell(self, plastic, ks, texts) -> dict:
        """{k: [ell_k(x) per text]}: block k ALONE (gain 1, every other block 0, held flags lifted for the read) minus
        every block at 0, per token L_t, weighted by the birth base's surprisal s_t = -log p_birth(x_t):
        ell = sum_t s_t L_t / sum_t s_t (the arithmetic of the RFG offline screen's score_blocks S1). ONE all-blocks-0 pass
        shared by every k, one alone pass per k. Gains, held flags and `enabled` are restored. No grad, no RNG."""
        out = {k: [] for k in ks}
        if not ks or not texts:
            return out
        blocks = list(plastic.blocks)
        saved = [[g.detach().clone() for g in bl.gains()] for bl in blocks]
        held = [bl.held for bl in blocks]
        was = plastic.enabled
        plastic.enabled = True
        ones = {}
        try:
            with torch.no_grad():
                for bl in blocks:
                    bl.held = False
                    for g in bl.gains():
                        g.fill_(0.0)
            zero = self._token_lps(plastic, texts)
            for k in ks:
                with torch.no_grad():
                    for j, bl in enumerate(blocks):
                        for g in bl.gains():
                            g.fill_(1.0 if j == k else 0.0)
                ones[k] = self._token_lps(plastic, texts)
        finally:
            with torch.no_grad():
                for bl, sv, h in zip(blocks, saved, held):
                    for g, v in zip(bl.gains(), sv):
                        g.copy_(v)
                    bl.held = h
            plastic.enabled = was
        base = self._base_token_lps(plastic, texts)
        for k in ks:
            for a, z, bs in zip(ones[k], zero, base):
                L, s = (a - z).float().cpu(), (-bs).float().cpu()
                out[k].append(float((s * L).sum() / s.sum().clamp_min(1e-6)))
        return out

    def _rfg_freeze(self, plastic, k: int, night_eps) -> dict:
        """RFG (a) + (b) at the freeze of block k: the provenance index (k appended to Episode.blocks of every
        non-permanent episode of the night's replay list) and the self-scale m_k (median ell_k over those episodes, in
        meta["block_gate_m"][str(k)] with the count and the block label). -> the freeze record (with VOID flags)."""
        import statistics
        eps = self.hippocampus.episodes
        night = {id(e) for e in night_eps}
        idx = [i for i, e in enumerate(eps) if id(e) in night and not e.permanent]
        for i in idx:
            eps[i].blocks.append(k)
        texts = [f"{eps[i].text}\n\n" for i in idx]
        uniq = list(dict.fromkeys(texts))
        ell_u = dict(zip(uniq, self._rfg_ell(plastic, [k], uniq)[k]))
        vals = [ell_u[t] for t in texts]
        m = statistics.median(vals) if vals else None
        tab = self.meta.setdefault("block_gate_m", {})
        overwritten = str(k) in tab
        label = plastic.blocks[k].label
        tab[str(k)] = {"m": m, "n": len(idx), "label": label, "eps": list(idx)}   # eps: the exact index, checked at onset
        indexed = [i for i, e in enumerate(eps) if k in e.blocks]
        void = {"index_not_in_replay": sorted(set(indexed) ^ set(idx)),
                "permanent_indexed": [i for i, e in enumerate(eps) if e.permanent and e.blocks],
                "m_overwritten": [k] if overwritten else []}
        return {"k": k, "label": label, "night": self.meta.get("sleeps", 0), "theta": RECOG_THETA, "m": m,
                "recognisable": m is not None and m >= RECOG_THETA, "n_eps": len(idx), "indexed": idx,
                "ell": [round(v, 4) for v in vals], "void": void, "void_any": any(bool(v) for v in void.values())}

    def _express_blocks_rf(self, plastic, night_eps, now) -> dict:
        """RFG (d): block expression at sleep onset (replaces UGE-CR step 3 under Brain(block_gate="rf")); see the
        switch's docstring. Every cue is cleared at the end. -> the onset record."""
        last = self.meta.get("last_sleep", 0.0)
        dt_days = (now - last) / 86400.0
        factor = 0.5 ** (dt_days / GAIN_HALF_LIFE_DAYS)
        theta, rho_star = RECOG_THETA, RFG_RHO_STAR
        eps = self.hippocampus.episodes
        tab = self.meta.get("block_gate_m", {})
        n_blocks = len(plastic.blocks)

        def m_of(k):
            ent = tab.get(str(k))
            return None if ent is None else ent.get("m")
        # m_k and the index are keyed by block position: a block whose stored label is not the block now at k (a plain
        # plastic.remove_block shifts later blocks; use rfg_remove_block) is never raised on another block's m_k
        mislabel = [k for k in range(n_blocks) if str(k) in tab and tab[str(k)].get("label") != plastic.blocks[k].label]
        m_ok = {k: m_of(k) is not None and m_of(k) >= theta and k not in mislabel for k in range(n_blocks)}
        cued = [(i, e) for i, e in enumerate(eps) if e.cues]
        cue_texts = list(dict.fromkeys(c for i, e in cued if not e.permanent for c in e.cues))
        rec = {"mode": "use", "gate": "rf", "theta": theta, "rho_star": rho_star, "half_life_days": GAIN_HALF_LIFE_DAYS,
               "dt": dt_days, "decay_factor": factor, "n_texts": len(night_eps), "raise": bool(self._decay_raise),
               "gains": bool(self._decay_gains), "m": {str(k): m_of(k) for k in range(n_blocks)},
               "cues": [{"ep": i, "cues": list(e.cues), "used": e.last_used > last, "permanent": e.permanent,
                         "blocks": list(e.blocks)} for i, e in cued],
               "n_cues": len(cue_texts), "pairs": [], "blocks": [], "decisions": None}
        # assertion-style VOID flags (design section 5): the index against each freeze's exact replay-list episodes, an
        # m_k whose label is not the block at its position or with no block, permanent episodes indexed or cued, a pair
        # on a block outside its episode's index (guaranteed empty by construction: a self-check), a block with no m_k
        have = {k: [i for i, e in enumerate(eps) if k in e.blocks] for k in range(n_blocks)}
        stale = {k for k in range(n_blocks) if str(k) in tab and (len(have[k]) != tab[str(k)].get("n") or (
            "eps" in tab[str(k)] and have[k] != sorted(tab[str(k)]["eps"])))}   # the exact episodes, not only the count
        stray = {k for e in eps for k in e.blocks if not 0 <= k < n_blocks or str(k) not in tab}
        void = {"index_not_in_replay": sorted(stale | stray), "m_label_mismatch": mislabel,
                "m_orphan": sorted(j for j in tab if not (j.isdigit() and int(j) < n_blocks)),
                "permanent_indexed": [i for i, e in enumerate(eps) if e.permanent and e.blocks],
                "permanent_cued": [i for i, e in enumerate(eps) if e.permanent and e.cues],
                "pair_outside_index": [], "missing_m": [k for k in range(n_blocks) if str(k) not in tab]}
        try:
            if not self._decay_gains:
                return rec
            live = [k for k, blk in enumerate(plastic.blocks) if not blk.held]
            pairs = {k: [(c, i) for i, e in enumerate(eps)
                         if not e.permanent and e.last_used > last and k in e.blocks for c in dict.fromkeys(e.cues)]
                     for k in live}
            scored = [k for k in live if m_ok[k]]
            ell = self._rfg_ell(plastic, scored, [f"{c}\n\n" for c in cue_texts]) if cue_texts else {k: [] for k in scored}
            rho = {k: {c: v / m_of(k) for c, v in zip(cue_texts, ell[k])} for k in scored}

            def mean_g(gs):
                return float(torch.cat([g.detach().float().flatten() for g in gs]).mean())
            for k, blk in enumerate(plastic.blocks):
                gs = blk.gains()
                g_before = mean_g(gs)
                if blk.held:
                    rec["blocks"].append({"k": k, "label": blk.label, "held": True, "skipped": True, "g_mean": g_before})
                    continue
                pk = pairs[k]
                for c, i in pk:
                    if k not in eps[i].blocks:
                        void["pair_outside_index"].append([c, i, k])
                    rec["pairs"].append({"cue": c, "ep": i, "k": k,
                                         "rho": round(rho[k][c], 4) if k in rho else None})
                r = [rho[k][c] for c, _ in pk] if k in rho else []
                rmax = max(r) if r else None
                if not m_ok[k]:
                    reason = "missing_m" if str(k) not in tab else "m_label_mismatch" if k in mislabel else \
                        "unrecognisable"
                elif not pk:
                    reason = "no_pairs"
                else:
                    reason = "recognised" if rmax >= rho_star else "below_rho"
                below = not all(bool((g >= 1.0).all()) for g in gs)
                if reason == "recognised":   # recollection AND familiarity: the binary raise, released if below 1
                    if self._decay_raise:
                        with torch.no_grad():
                            for g in gs:
                                g.fill_(1.0)
                    if below:
                        plastic.release_block(k)
                    branch = "raise"
                else:                        # the registered decay on dt, fixed
                    with torch.no_grad():
                        for g in gs:
                            g.mul_(factor)
                    plastic.fix_block(k)
                    branch = "decay"
                rec["blocks"].append({
                    "k": k, "label": blk.label, "held": False, "skipped": False, "m": m_of(k), "recognisable": m_ok[k],
                    "n_pairs": len(pk), "max_rho": None if rmax is None else round(rmax, 4),
                    "argmax_cue": pk[r.index(rmax)][0] if r else None, "reason": reason, "branch": branch,
                    "decayed": branch == "decay", "released": branch == "raise" and below,
                    "fetch_only_raise": m_ok[k] and bool(pk),
                    "rho_only_raise": m_ok[k] and any(v >= rho_star for v in rho[k].values()),
                    "g_mean_before": g_before, "g_mean_after": mean_g(gs), "trainable": blk.trainable})
            done = [b for b in rec["blocks"] if not b["skipped"]]   # the raised blocks under the rule and each read alone
            rec["decisions"] = {"rfg": [b["k"] for b in done if b["branch"] == "raise"],
                                "fetch_only": [b["k"] for b in done if b["fetch_only_raise"]],
                                "rho_only": [b["k"] for b in done if b["rho_only_raise"]]}
            self._adapters_dirty = True
            self.cortex.refresh()
            return rec
        finally:
            rec["void"] = void
            rec["void_any"] = any(bool(v) for v in void.values())
            rec["n_cues_cleared"] = sum(len(e.cues) for e in eps)
            for e in eps:   # the cue record lives one day: cleared after the onset expression
                e.cues.clear()

    def _hold_meter(self, night_eps) -> list:
        """MSH meter texts: (prefix, continuation) pairs. Prefix = a heard user turn of the night (non-permanent episodes that
        start with "User: ", in episode order, duplicates once) + HOLD_METER_FRAME; continuation = the FROZEN cortex's own
        sample after it (_sample_prior, one per turn, seed sleep_seed + sleeps + HOLD_METER_OFFSET + index). Read only: the
        meter never trains on them. No heard turn = the permanent episodes' user lines are used instead."""
        heard = []
        for e in night_eps:
            t = e.text.split("\n\n")[0].strip()
            if not e.permanent and t.startswith("User: ") and t not in heard:
                heard.append(t)
        if not heard:
            heard = [e.text.split("\n\n")[0].strip() for e in night_eps if e.text.startswith("User: ")][:8]
        base_seed = self.sleep_seed + self.meta.get("sleeps", 0) + HOLD_METER_OFFSET
        out = []
        for k, t in enumerate(heard):
            frame = t + HOLD_METER_FRAME
            texts, _ = self._sample_prior(frame, base_seed + k, 1)
            out.append((frame, texts[0][len(frame):]))
        return out

    # SIRH test seam (0.1B tests only): every cut dream enters U, B* and the permanent-winner guard are not read (no bar
    # exists below 1.5B). Never set in a run.
    _reply_hold_select_all = False

    def _reply_hold_bar(self):
        """B*'s bar for this cortex size (recollection.BAR_BY_SIZE); None under the 0.1B test seam; no row = an error."""
        if self._reply_hold_select_all:
            return None
        from brain import recollection
        size = model_size(self.cortex_model) if self.cortex_model else None
        if size not in recollection.BAR_BY_SIZE:
            raise ValueError(f"reply_hold: no B* bar for cortex size {size!r} (brain.recollection.BAR_BY_SIZE)")
        return recollection.BAR_BY_SIZE[size]

    def _reply_hold_items(self, night_eps) -> tuple:
        """SIRH, once per night at night start (prereg section 2 steps 1-4, Amendment S1): (the sleep() reply_hold dict,
        the night record). Dreams and selection reuse brain/experiments/sirh_stage0r.py's code (the Stage 0-R probe):
        dreams() = _sample_prior(KEEP_BANK_FRAME, s, REPLY_HOLD_N) at sleep.REPLY_HOLD_DREAM_TOKENS with its own np/torch fork,
        cut_dream(); select() = B* (exclude=(), permanents included) and weighted_winner_permanent, read on the night-start
        live cortex. Recall per U turn: the live hippocampus.recall with _speak_turn's skip. Prefix replies: greedy (T 0,
        REPLY_HOLD_TOKENS) of the night-start live cortex from the birth state, in commit_exchange's format. Every
        episode's uses / strength / last_used are put back. No RNG is drawn outside the forks (greedy, B*, recall)."""
        from brain.experiments import sirh_stage0r as S0R   # dreams() cuts at S0R.DREAM_TOKENS (== REPLY_HOLD_DREAM_TOKENS, tested)
        mode = self._reply_hold
        bar = self._reply_hold_bar()
        h = self.hippocampus
        s = self.sleep_seed + self.meta.get("sleeps", 0) + REPLY_HOLD_OFFSET
        snap = S0R.snapshot(h)
        head, sep = ("Assistant: <think></think>", "") if self.fake_think else ("Assistant:", " ")
        try:
            rows = S0R.dreams(self, s, REPLY_HOLD_N)
            # prereg (fresh skeptic 12-08): no weekly / open_conv / teacher prompt text may enter U or a prefix. Enforced
            # here, for every mode (Stage 0-R run 2 found 2/724 U turns containing "Hi, how are you?" on 1.5B dreams).
            fb = S0R.forbidden_prompts()
            for r in rows:
                if r["q"] is None:
                    continue
                if bar is None:
                    r.update({"rho": None, "fire": False, "winner": None, "pwin": False, "in_U": True})
                else:
                    r.update(S0R.select(self, r["q"], bar, night_start_frozen=False))
                r["in_set"] = True if mode == "unsel" else r["in_U"]
                r["forbidden"] = S0R.forbidden_hit(r["q"], fb)
                if r["forbidden"] is not None:
                    r["in_set"] = False
            U = [r for r in rows if r["q"] is not None and r["in_set"]]
            skip = tuple(i for i, e in enumerate(h.episodes) if e.permanent) if self.recall_skip_permanent else ()
            items, u_rec = [], []
            for r in U:
                ep, sim = h.recall(self.cortex, self.base, r["q"], question=r["q"].endswith("?"), exclude=skip)
                S0R.restore(h, snap)
                items.append((r["q"], None if ep is None else ep.delta))
                u_rec.append({"dream": r["i"], "q": r["q"], "recalled": None if ep is None else ep.text,
                              "sim": round(float(sim), 4), "rho": r.get("rho"), "fire": r["fire"], "pwin": r["pwin"],
                              "selected": r["in_U"]})

            def greedy(prompt):
                lg, st = self.cortex.read(prompt, self.base)
                return self.cortex.speak(lg, st, max_tokens=REPLY_HOLD_TOKENS, temperature=0)[0]

            told_src = []
            for e in night_eps:   # tonight's plain tellings (not permanent, not an exchange), once each
                if not e.permanent and getattr(e, "source", "other") == "other" and e.text.startswith("User: ") \
                        and "\n\n" not in e.text and e.text not in told_src:
                    told_src.append(e.text)
            nn = "\n\n"
            told = [t + nn + head + sep + greedy(t + nn + self._asst) + nn for t in told_src]
            dream = [(k, f"User: {q}" + nn + head + sep + greedy(f"User: {q}" + nn + self._asst) + nn)
                     for k, (q, _) in enumerate(items)]
        finally:
            S0R.restore(h, snap)
        cut = [r for r in rows if r["q"] is not None]
        rec = {"mode": mode, "night": self.meta.get("sleeps", 0) + 1, "seed": s, "n_dreams": len(rows),
               "dream_tokens": S0R.DREAM_TOKENS, "cut": len(cut),
               "drop": {k: sum(r["drop"] == k for r in rows) for k in ("no_boundary_eot", "no_boundary_cap", "empty")},
               "selection": "all cut dreams (0.1B test seam)" if bar is None else f"B* bar {bar} + permanent winner",
               "bstar_fired": sum(bool(r["fire"]) for r in cut), "pwin": sum(bool(r["pwin"]) for r in cut),
               "U": len(items), "U_selected": sum(bool(r["in_U"]) for r in cut), "U_items": u_rec,
               "forbidden_excluded": [r["q"] for r in cut if r.get("forbidden") is not None],
               "told_prefixes": told, "dream_prefixes": [t for _, t in dream],
               "dreams": [r["dream"] for r in rows]}
        rh = {"mode": mode, "seed": s, "gain": h.GAIN, "asst": self._asst, "items": items, "told": told, "dream": dream}
        return rh, rec

    def _news_onsets(self, ids_list) -> list:
        """UCD: per episode the token index of its news onset = the argmax of the FROZEN cortex's surprisal (adapters off,
        birth state, no grad, no RNG) over positions >= UNCOUPLED_ONSET_MIN, the last token excluded; None when the text
        has no such position. A declared host rule (SCAFFOLDS.md)."""
        plastic = self._plastic()
        base = [s.float() for s in self.base]
        was = plastic.enabled
        out = []
        try:
            plastic.enabled = False
            with torch.no_grad():
                for ids in ids_list:
                    if len(ids) - 1 <= UNCOUPLED_ONSET_MIN:
                        out.append(None)
                        continue
                    lp = torch.log_softmax(plastic(ids, base)[0].float(), -1)
                    pos = list(range(UNCOUPLED_ONSET_MIN, len(ids) - 1))
                    sur = [float(-lp[t - 1, ids[t]]) for t in pos]
                    out.append(pos[max(range(len(sur)), key=lambda q: (sur[q], -q))])
        finally:
            plastic.enabled = was
        return out

    def _uncoupled_episodes(self, eps, perm=frozenset()) -> tuple:
        """UCD: (text, strength, onset) triples for the night (onsets once per night) and the onset facts for the record."""
        pipe = self.cortex.pipe
        ids_list = [pipe.encode(t) for t, _ in eps]
        onsets = self._news_onsets(ids_list)
        info = [{"text": t[:200], "len": len(ids), "onset": o, "permanent": t in perm,
                 "onset_token": None if o is None else pipe.decode([ids[o]]),
                 "tail": None if o is None else pipe.decode(ids[o:])}
                for (t, _), ids, o in zip(eps, ids_list, onsets)]
        return [(t, s, o) for (t, s), o in zip(eps, onsets)], info

    def _frame_bind_episodes(self, eps, night_eps) -> tuple:
        """HFC: (text, strength, onset, end, prefix) per night episode and per-episode facts for the record. Eligible: the
        text is a non-permanent "other"-source episode starting "User: " (matched on the night text). end = the token
        index where the user line ends (its first "\n\n"), so the tail [onset, end) never holds the brain's reply;
        onset = _news_onsets on the user line + its separator token (UCD's rule; equal to UCD's onset for a user-line-only
        episode), kept only when it falls after the "User:" frame tokens. prefix = the brain's speaking frame
        (self._asst) + the pre-onset tokens ("bind"), the unchanged "User:" frame + pre-onset tokens ("bind_user"), None
        ("mask"). No RNG is drawn."""
        pipe = self.cortex.pipe
        elig = {f"{e.text}\n\n" for e in night_eps if getattr(e, "source", "other") == "other" and not e.permanent
                and e.text.startswith("User: ")}
        elig -= {f"{e.text}\n\n" for e in night_eps if e.permanent}
        asst = pipe.encode(self._asst)
        rows, cand = [], []
        for k, (t, _s) in enumerate(eps):
            ids = pipe.encode(t)
            row = {"index": k, "text": t[:200], "len": len(ids), "onset": None, "end": None, "why": "ok"}
            rows.append(row)
            if t not in elig:
                row["why"] = "not_heard"
                continue
            cut = t.find("\n\n")
            line = t if cut < 0 else t[:cut]
            u_ids = pipe.encode(line)
            if ids[:len(u_ids)] == u_ids:
                end = len(u_ids)
            else:   # tokenization differs at the boundary: the longest token prefix that decodes inside the line
                end = max((q for q in range(1, len(ids) + 1) if line.startswith(pipe.decode(ids[:q]))), default=0)
            n_frame = next((q for q in range(1, min(len(ids), 8) + 1) if pipe.decode(ids[:q]) == FRAME_BIND_USER_FRAME), None)
            if n_frame is None:
                row["why"] = "no_user_frame"
                continue
            row["end"], row["n_frame"] = end, n_frame
            cand.append((k, ids, end, n_frame))
        onsets = self._news_onsets([ids[:end + 1] for _, ids, end, _ in cand])
        on = {}
        for (k, ids, end, n_frame), o in zip(cand, onsets):
            row = rows[k]
            if o is None or o >= end:
                row["why"] = "no_onset"
                continue
            if o < n_frame:
                row["why"] = "onset_in_frame"
                row["onset"] = o
                continue
            row.update(onset=o, onset_token=pipe.decode([ids[o]]), tail=pipe.decode(ids[o:end]),
                       pre_onset=pipe.decode(ids[n_frame:o]))
            pre = None if self._frame_bind == "mask" else (asst + ids[n_frame:o] if self._frame_bind == "bind" else ids[:o])
            on[k] = (o, end, pre)
        out = [(t, s, *on[k]) if k in on else (t, s, None, None, None) for k, (t, s) in enumerate(eps)]
        return out, rows

    def _uncoupled_record(self, out, info, n_steps) -> dict:
        import statistics
        share, depr = out.get("share", []), out.get("depression", [])

        def summ(v):
            late = [x for x in v[64:] if x is not None]
            v = [x for x in v if x is not None]
            return {"mean": statistics.fmean(v) if v else None,
                    "median_ge64": statistics.median(late) if late else None}
        return {"mode": self._uncoupled, "weight": UNCOUPLED_WEIGHT, "night": self.meta.get("sleeps", 0) + 1,
                "steps": n_steps, "pairs": out.get("pairs", []), "share": share, "depression": depr, "share_summary": summ(share),
                "depression_summary": summ(depr), "grad": out.get("grad", []), "top_excess": out.get("top_excess", []),
                "onsets": info, "n_skipped_episodes": sum(1 for r in info if r["onset"] is None),
                "n_skipped_steps": out.get("n_skipped_steps", 0),
                **({"shortfall_steps": out.get("shortfall_steps", [])} if self._uncoupled == "foreign" else {})}

    def _keep_bank(self) -> list:
        """K-P: the life's keep bank. Loaded from <home>/keep_bank.json when it exists, else sampled once from the frozen
        cortex (raw_cortex = adapters off, from the birth state `base`) and written there. The sampling forks the torch
        RNG and seeds it sleep_seed + KEEP_BANK_SEED_OFFSET, so the global RNG and the replay draws are untouched.
        Each text is the frame plus the cortex's continuation, closed with a blank line like an ORDINARY text."""
        if self._keep_bank_texts is not None:
            return self._keep_bank_texts
        path = os.path.join(self.home, KEEP_BANK_FILE)
        frame = KEEP_BANK_FRAME_0 if self._keep_bank_mode == "prior_0" else KEEP_BANK_FRAME
        if os.path.exists(path):
            with open(path) as fh:
                blob = json.load(fh)
            texts = blob["texts"]
            if blob.get("frame", KEEP_BANK_FRAME) != frame:
                raise ValueError(f"{path}: bank frame {blob.get('frame')!r} does not match keep_bank="
                                 f"{self._keep_bank_mode!r} (frame {frame!r})")
        else:
            seed = self.sleep_seed + KEEP_BANK_SEED_OFFSET
            texts, lens = self._sample_prior(frame, seed, KEEP_BANK_N)
            self._write_json(KEEP_BANK_FILE, {"n": KEEP_BANK_N, "tokens": KEEP_BANK_TOKENS, "temperature": KEEP_BANK_TEMP,
                                              "frame": frame, "seed": seed,
                                              "top_p": KEEP_BANK_TOP_P, "presence_penalty": 0.0,
                                              "frequency_penalty": 0.0,
                                              "stop_rule": "64 tokens or end of text",
                                              "sampler": "full softmax, float64, np.random.choice (not rwkv top_p)",
                                              "mean_tokens": sum(lens) / len(lens),
                                              **({} if frame else {"start": "eot from a fresh state"}),
                                              "texts": texts})
        self._keep_bank_texts = texts
        return texts

    def _sample_prior(self, frame, seed, n) -> tuple:
        """(texts, lens): n plain continuations of the FROZEN cortex (raw_cortex, from the birth state `base` after `frame`;
        frame "" = end of text from a fresh state), KEEP_BANK_TOKENS tokens or end of text, full softmax at KEEP_BANK_TEMP,
        no penalties. np and torch RNG are seeded with `seed` inside a fork and restored (the global streams are untouched).
        Each text is the frame plus the continuation, closed with a blank line. Shared by the K-P keep bank and the UCD
        foreign bank."""
        import numpy as np
        texts, lens = [], []
        if frame:
            lg, st = self.raw_cortex.read(frame, self.base)
        else:   # K-P-0: end of text from a FRESH state (not the birth state), the cortex's unconditioned prior
            lg, st = self.raw_cortex.forward([END_OF_TEXT], None)
        # _sample_full draws with np.random (any device); torch is forked too: seed both, restore both
        nps = np.random.get_state()
        devs = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        try:
            with torch.random.fork_rng(devices=devs):
                torch.manual_seed(seed)
                np.random.seed(seed % (2 ** 32))
                pipe = self.raw_cortex.pipe   # decode only: the draw is _sample_full (rwkv top_p=1.0 is greedy)
                for _ in range(n):
                    # A1: plain continuation (not speak): 64 tokens or end of text, full softmax (top_p 1.0), no penalties, no turn stop
                    lg_i, st_i, ids = lg, st, []
                    for _ in range(KEEP_BANK_TOKENS):
                        tok = _sample_full(lg_i, KEEP_BANK_TEMP)
                        if tok == END_OF_TEXT:
                            break
                        ids.append(tok)
                        lg_i, st_i = self.raw_cortex.forward([tok], st_i)
                    t = pipe.decode(ids).strip()
                    lens.append(len(ids))
                    texts.append((frame + ("" if t.startswith(("'", ",", ".", "?", "!")) else " ") if frame else "")
                                 + t + "\n\n")
        finally:
            np.random.set_state(nps)
        return texts, lens

    def _foreign_cues(self) -> list:
        """UCD "foreign" (A2): the life's foreign-cue bank, FOREIGN_BANK_N texts sampled once from the FROZEN cortex after
        the "User:" frame (_sample_prior, seed sleep_seed + FOREIGN_BANK_OFFSET), stored in <home>/foreign_cues.json without
        the closing blank line. Sampled at the first uncoupled night; a home that already slept must hold the file
        (refused, never resampled)."""
        if self._foreign_texts is not None:
            return self._foreign_texts
        path = os.path.join(self.home, FOREIGN_FILE)
        if os.path.exists(path):
            with open(path) as fh:
                texts = json.load(fh)["texts"]
        else:
            if self.meta.get("sleeps", 0) > 0:
                raise ValueError(f"{self.home} slept {self.meta['sleeps']} night(s) with uncoupled='foreign' but has no "
                                 f"{FOREIGN_FILE}: refused (never resampled)")
            seed = self.sleep_seed + FOREIGN_BANK_OFFSET
            texts, lens = self._sample_prior(FOREIGN_FRAME, seed, FOREIGN_BANK_N)
            texts = [t.removesuffix("\n\n") for t in texts]
            self._write_json(FOREIGN_FILE, {"n": FOREIGN_BANK_N, "tokens": KEEP_BANK_TOKENS, "temperature": KEEP_BANK_TEMP,
                                            "frame": FOREIGN_FRAME, "seed": seed, "mean_tokens": sum(lens) / len(lens),
                                            "texts": texts})
        self._foreign_texts = texts
        return texts

    def _release(self, plastic, night_eps, steps) -> tuple:
        """replay_release: (kept episodes, steps). Scores every night episode's mean per-token NLL with the current
        adapters on and off (no gradient, birth state, torch RNG forked, so the replay draws are untouched). "labile"
        keeps the episodes with nll_on > RELEASE_RHO * nll_off; "random" keeps a random subset of the same size
        (Random(sleep_seed + sleeps + RELEASE_SEED_OFFSET)). steps scale by kept / all (round half up); 0 kept = 0 steps.
        Records self.last_release_record."""
        base = [s.float() for s in self.base]
        was = plastic.enabled
        rows = []
        try:
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                for e in night_eps:
                    ids = self.cortex.pipe.encode(f"{e.text}\n\n")
                    tgt = torch.tensor(ids[1:])
                    nll = []
                    for on in (True, False):
                        plastic.enabled = on
                        lp = torch.log_softmax(plastic(ids, base)[0].float(), -1)
                        nll.append(float(torch.nn.functional.nll_loss(lp[:-1], tgt.to(lp.device))))
                    rows.append({"text": e.text[:80], "permanent": bool(e.permanent), "nll_on": round(nll[0], 4),
                                 "nll_off": round(nll[1], 4), "labile": nll[0] > RELEASE_RHO * nll[1]})
        finally:
            plastic.enabled = was
        labile = [i for i, r in enumerate(rows) if r["labile"]]
        if self.replay_release == "labile":
            keep = labile
        else:
            rng = random.Random(self.sleep_seed + self.meta.get("sleeps", 0) + RELEASE_SEED_OFFSET)
            keep = sorted(rng.sample(range(len(rows)), len(labile)))
        for i, r in enumerate(rows):
            r["kept"] = i in set(keep)
        n_all = len(rows)
        n_steps = int(steps * len(keep) / n_all + 0.5) if n_all else 0
        self.last_release_record = {"mode": self.replay_release, "rho": RELEASE_RHO, "n_episodes": n_all,
                                    "n_labile": len(labile), "n_kept": len(keep), "steps": n_steps,
                                    "steps_full": steps, "rows": rows}
        if self.sleep_log:
            self.sleep_log(f"replay_release {self.replay_release}: {len(keep)}/{n_all} kept ({len(labile)} labile), "
                           f"{n_steps}/{steps} steps")
        return [night_eps[i] for i in keep], n_steps

    def _prioritised_replay(self, plastic, night_eps, now) -> list:
        """D2-PR: [(replay text, weight)] with weight = effective_strength * L_e or L_e, L_e the mean per-token NLL of the
        replay text under the current adapters (no gradient, base state, no RNG draw: the torch RNG is forked and the
        replay order seed is untouched). Records self.last_replay_weights."""
        base = [s.float() for s in self.base]
        was = plastic.enabled
        rows = []
        try:
            plastic.enabled = True
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                for e in night_eps:
                    text = f"{e.text}\n\n"
                    ids = self.cortex.pipe.encode(text)
                    tgt = torch.tensor(ids[1:])
                    lp = torch.log_softmax(plastic(ids, base)[0].float(), -1)
                    tgt = tgt.to(lp.device)
                    loss = float(torch.nn.functional.nll_loss(lp[:-1], tgt))
                    st = float(self.hippocampus.effective_strength(e, now))
                    if self._replay_priority == "loss":
                        w = loss
                    elif self._replay_priority == "loss_a":
                        w = loss ** REPLAY_ALPHA
                    else:
                        w = st * loss
                    rows.append({"text": e.text, "permanent": bool(e.permanent), "strength": st, "loss": loss, "weight": w})
        finally:
            plastic.enabled = was
        tot = sum(max(r["weight"], 1e-3) for r in rows) or 1.0
        for r in rows:
            r["share"] = max(r["weight"], 1e-3) / tot
        self.last_replay_weights = rows
        return [(f"{e.text}\n\n", r["weight"]) for e, r in zip(night_eps, rows)]

    def _night_budget(self, plastic):
        """M-scale at the start of a night: n = adapter norm; with a budget b and n > b, B *= b / n. Records
        norm_pre_night and downscale_g in meta. A home that has adapters but no budget takes the current norm as its
        budget and is not scaled that night (logged)."""
        n = plastic.adapter_norm()
        b = self.meta.get("adapter_budget")
        g = 1.0
        if b is None and n > 0.0:
            b = self.meta["adapter_budget"] = n
            if self.sleep_log:
                self.sleep_log(f"M-scale: home has adapters but no budget; budget = current norm {n:.4f}, no downscale tonight")
        elif b is not None and n > b:
            g = b / n
            plastic.downscale(g, self.downscale_factors)
        self.meta["norm_pre_night"] = n
        self.meta["downscale_g"] = g
        if self.sleep_log:
            self.sleep_log(f"M-scale: norm {n:.4f} budget {b} g {g:.4f}")

    def _night_episodes(self) -> list:
        """What a night replays: the stored episodes. The inquiry lesson is never among them (it lives outside the
        list): replayed, the slow synapses learned its made-up word (weekly s102 "the lost city of Zorbit",
        results/2026-11-19-inquiry-weekly-1.5b.md). A silent episode (Episode.silent, declared scaffold, default False) is
        never among them: it keeps its key and delta (recall still sees it) but leaves replay
        (brain/research/2026-12-09-silent-replay-step0-prereg.md)."""
        return [e for e in self.hippocampus.episodes if not e.silent]

    def _near_miss_guard(self):
        """The near-miss guard texts for tonight, all generated by the pretrained cortex (adapters off, nothing
        reinstated, birth state): per episode its own question, near_miss rewrites, and its reply to each."""
        from brain.near_miss import frame_cues, guard_texts, near_miss_cues
        texts = []
        if self.near_miss_frame in ("F", "FT"):   # the frame guard: the cortex's own "my X" questions, once per night
            cues = frame_cues(self.raw_cortex, self.base, k=self.near_miss, seed=self.sleep_seed + self.meta.get("sleeps", 0))
            kept = [q for q in cues if not (self.near_miss_exclude and self.near_miss_exclude(q))]
            if self.near_miss_frame == "FT":   # M4b: drop cues about a told topic (brain-side, from its own episodes)
                from brain.near_miss import told_topic
                told = [e.text for e in self._night_episodes()]
                kept = [q for q in kept if not told_topic(q, told)]
            t = guard_texts(self.raw_cortex, self.base, kept, context=self._teacher_context())
            self.near_miss_log.append({"episode": None, "own": None, "cues": cues, "kept": kept, "texts": t})
            return t
        # Paired night ("P:<rewrite frame>", 2026-11-17, needs teacher_context): per TOLD episode the cortex's own
        # question about it AND its near-miss rewrites, all answered by the teacher that has read the day's tellings,
        # so the night holds "told detail -> the name" next to "untold detail of the same topic -> no name".
        paired = self.near_miss_frame.startswith("P:")
        frame = self.near_miss_frame[2:] if paired else self.near_miss_frame
        assert not paired or self.teacher_context, "the paired night needs teacher_context=True"
        with torch.random.fork_rng(devices=[]):
            for i, e in enumerate(self.hippocampus.episodes):
                if paired and (e.permanent or not e.text.startswith("User: ")):
                    continue
                own, cues = near_miss_cues(self.raw_cortex, self.base, e.text, k=self.near_miss,
                                           frame=frame, seed=self.sleep_seed * 100 + i)
                if paired:
                    cues = [own] + cues
                kept = [q for q in cues if not (self.near_miss_exclude and self.near_miss_exclude(q))]
                t = guard_texts(self.raw_cortex, self.base, kept, context=self._teacher_context())
                self.near_miss_log.append({"episode": e.text, "own": own, "cues": cues, "kept": kept, "texts": t})
                texts += t
        return texts

    TEACHER_OPEN, TEACHER_ACK = "A few things about me.", "Thanks for telling me. I'll keep that in mind."

    def _teacher_context(self):
        """The teacher night's context: what the user told (every non-permanent told episode's user words, in storage
        order) in ONE user turn and one acknowledgement. Layout measured in results/2026-11-17-incontext-abstain.md:
        one turn names 22/24 told rewordings and invents on 19/48 never-told, the episodes replayed turn by turn 17/24
        and 22/48 with persona leaks. Declared scaffold (brain/SCAFFOLDS.md): the opening and acknowledgement words,
        read by the teacher only and never a training target. None when the switch is off (guard_texts unchanged)."""
        if not self.teacher_context:
            return None
        said = [e.text.removeprefix("User: ").split("\n\nAssistant:")[0].strip()
                for e in self._night_episodes() if not e.permanent and e.text.startswith("User: ")]
        if not said:
            return None
        return f"User: {self.TEACHER_OPEN} {' '.join(said)}\n\nAssistant: {self.TEACHER_ACK}\n\n"

    def close(self):
        """Shut down: sleep once if anything was lived since the last sleep (and sleep_on_restart), then save and
        release the home lock."""
        if self.sleep_on_restart and self.pending():
            self.sleep()
        self.save()
        self.release()

    # ---- one process per home ----
    def _acquire_lock(self):
        fh = open(os.path.join(self.home, LOCK), "a+")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            raise BrainBusy(f"{self.home} is in use by another process (chat or night)") from None
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n")
        fh.flush()
        self._lock_fh = fh

    def release(self):
        if self._lock_fh is not None:
            fcntl.flock(self._lock_fh, fcntl.LOCK_UN)
            self._lock_fh.close()
            self._lock_fh = None

    # ---- memory accounting ----
    def memory_report(self) -> dict:
        """Bytes held by the hippocampus (by device) and by the consolidated synapses, plus what is on disk."""
        eps = self.hippocampus.episodes
        by_dev = self.hippocampus.nbytes()
        total = sum(by_dev.values())
        p = self.cortex.plastic
        ad = 0 if p is None else sum(v.numel() * v.element_size() for v in p.parameters())
        disk = 0
        for root, _, files in os.walk(self.home):
            disk += sum(os.path.getsize(os.path.join(root, f)) for f in files)
        return {"cortex_model": self.cortex_model, "episodes": len(eps), "episode_bytes": by_dev,
                "bytes_per_episode": total // len(eps) if eps else 0, "adapter_bytes": ad, "home_disk_bytes": disk}

    # ---- persistence ----
    # Layout (adopt-1.5b plan step 5): <home>/episodes/<n>.pt holds one episode's tensors and is written once (again
    # only if its key object was replaced); <home>/episodes.json holds every episode's text and the scalars that change
    # with use; adapters are written only after a night changed them. Homes in the older single-file layout
    # (memory.pt) load unchanged and are written in the new layout at their next save.
    _SCALARS = ("text", "strength", "created", "last_used", "uses", "permanent", "source")
    _legacy_key = None

    def save(self):
        d = os.path.join(self.home, EPISODES)
        os.makedirs(d, exist_ok=True)
        index = []
        # The counter lives in meta.json, written after episodes.json: a save cut between the two leaves it behind
        # the index, so never hand out a name a loaded episode or a file on disk already has.
        used = {getattr(e, "_file", None) for e in self.hippocampus.episodes} | set(os.listdir(d))
        for e in self.hippocampus.episodes:
            f = getattr(e, "_file", None)
            if f is None:
                n = self.meta.get("episode_files", 0)
                while f"{n:07d}.pt" in used:
                    n += 1
                f = e._file = f"{n:07d}.pt"
                used.add(f)
                self.meta["episode_files"] = n + 1
            if getattr(e, "_saved_key", None) is not e.key or not os.path.exists(os.path.join(d, f)):
                blob = {"delta": e.delta, "key": e.key}
                if getattr(e, "activity", None) is not None:
                    blob["activity"] = e.activity
                if getattr(e, "route_delta", None) is not None:
                    blob["route_delta"] = e.route_delta
                torch.save(blob, os.path.join(d, f + ".tmp"))
                os.replace(os.path.join(d, f + ".tmp"), os.path.join(d, f))
                e._saved_key = e.key   # the object written (identity, so a replaced key is rewritten)
            index.append({"file": f, **{k: getattr(e, k) for k in self._SCALARS}})
            if e.silent:   # written only when True, so a home with no silent episode is byte-identical to before
                index[-1]["silent"] = True
            if self.block_gate is not None:   # RFG: the index and the cue record, written only under the switch
                index[-1]["blocks"] = list(e.blocks)
                index[-1]["cues"] = list(e.cues)
        self._write_json(EPISODE_INDEX, index)
        if self._inquiry_ep is not None and (getattr(self, "_inquiry_dirty", False)
                                             or not os.path.exists(os.path.join(self.home, INQUIRY_FILE))):
            e = self._inquiry_ep
            tmp = os.path.join(self.home, INQUIRY_FILE + ".tmp")
            torch.save({"delta": e.delta, "key": e.key, **{k: getattr(e, k) for k in self._SCALARS}}, tmp)
            os.replace(tmp, os.path.join(self.home, INQUIRY_FILE))
            self._inquiry_dirty = False
        meta = dict(self.meta)
        if self.key != "S0":  # an S0 home is written without a key entry
            meta["key"] = self.key
        else:
            meta.pop("key", None)
        if self._use_gate is not None:
            meta["use_gate"] = self._use_gate
        else:
            meta.pop("use_gate", None)
        if self._replay_priority is not None:
            meta["replay_priority"] = self._replay_priority
        else:
            meta.pop("replay_priority", None)
        if self._keep_bank_mode is not None:
            meta["keep_bank"] = self._keep_bank_mode
        else:
            meta.pop("keep_bank", None)
        if self._uncoupled is not None:
            meta["uncoupled"] = self._uncoupled
        else:
            meta.pop("uncoupled", None)
        if self._frame_bind is not None:
            meta["sleep_frame_bind"] = self._frame_bind
        else:
            meta.pop("sleep_frame_bind", None)
        if self._reply_hold is not None:
            meta["reply_hold"] = self._reply_hold
        else:
            meta.pop("reply_hold", None)
        if self.synapse_blocks is not None:
            meta["synapse_blocks"] = self.synapse_blocks
        else:
            meta.pop("synapse_blocks", None)
        if self.block_decay is not None:
            meta["block_decay"] = self.block_decay
        else:
            meta.pop("block_decay", None)
        if self.block_gate is not None:   # RFG (m_k lives in self.meta["block_gate_m"], written only under the switch)
            meta["block_gate"] = self.block_gate
        else:
            meta.pop("block_gate", None)
        self._write_json("meta.json", meta)
        p = self.cortex.plastic
        if p is not None and (self._adapters_dirty or not os.path.exists(os.path.join(self.home, ADAPTERS))):
            tmp = os.path.join(self.home, ADAPTERS + ".tmp")
            blob = {"rank": self.adapter_rank, "layers": p.layers,
                    "adapters": {k: v.detach().cpu() for k, v in p.state_dict().items()}}
            if len(getattr(p, "blocks", ())):   # synapse blocks: their states (held / trainable / label) beside the state_dict
                blob["blocks"] = p.blocks_state()
            torch.save(blob, tmp)
            os.replace(tmp, os.path.join(self.home, ADAPTERS))
            self._adapters_dirty = False

    _adapters_dirty = False

    def _write_json(self, name, obj):
        tmp = os.path.join(self.home, name + ".tmp")
        with open(tmp, "w") as fh:
            json.dump(obj, fh, indent=1)
        os.replace(tmp, os.path.join(self.home, name))

    def _load_episodes(self):
        idx = os.path.join(self.home, EPISODE_INDEX)
        if os.path.exists(idx):
            with open(idx) as fh:
                index = json.load(fh)
            eps = []
            for row in index:
                blob = torch.load(os.path.join(self.home, EPISODES, row["file"]), map_location="cpu",
                                  weights_only=False)
                e = Episode(delta=blob["delta"], key=blob["key"], **{k: row[k] for k in self._SCALARS if k in row})  # "source" absent in older homes -> default
                if "activity" in blob:
                    e.activity = blob["activity"]
                if "route_delta" in blob:
                    e.route_delta = blob["route_delta"]
                if row.get("silent"):
                    e.silent = True
                if "blocks" in row:   # RFG (saved only under block_gate)
                    e.blocks = list(row["blocks"])
                if "cues" in row:
                    e.cues = list(row["cues"])
                e._file, e._saved_key = row["file"], e.key
                eps.append(e)
            return eps
        p = os.path.join(self.home, "memory.pt")
        if os.path.exists(p):  # older single-file layout
            blob = torch.load(p, map_location="cpu", weights_only=False)
            self._legacy_key = blob.get("key")   # a non-S0 key the old home stored (now kept in meta.json)
            return [Episode(**e) for e in blob["episodes"]]
        return None

    def _check_cortex(self, saved: str | None):
        """Refuse a home made with another cortex: by recorded name, and (homes older than the record) by the shape
        of the stored traces against this cortex's state."""
        if saved is not None and self.cortex_model is not None and saved != self.cortex_model:
            raise CortexMismatch(f"{self.home} was made with cortex {saved}, not {self.cortex_model}; its episodes "
                                 f"and adapters do not transfer (migrate it: adopt-1.5b plan step 10)")
        for e in self.hippocampus.episodes:
            shapes = [None if x is None else tuple(x.shape) for x in e.delta]
            want = [tuple(b.shape) if i % 3 == 1 else None for i, b in enumerate(self.base)]
            if shapes != want:
                raise CortexMismatch(f"{self.home}: stored traces have shapes of another cortex than "
                                     f"{self.cortex_model or 'this one'}")

    def load(self) -> bool:
        if not os.path.exists(os.path.join(self.home, "meta.json")):
            return False
        eps = self._load_episodes()
        if eps is None:
            return False
        with open(os.path.join(self.home, "meta.json")) as fh:
            meta = json.load(fh)
        key = self._key_arg or meta.pop("key", None) or self._legacy_key or "S0"
        meta.pop("key", None)
        ug = self._use_gate_arg or meta.pop("use_gate", None)
        meta.pop("use_gate", None)
        if ug not in (None, "raw_win"):
            raise ValueError(f"use_gate in {self.home}/meta.json must be 'raw_win', not {ug!r}")
        self._use_gate = ug
        rp = self._replay_priority_arg or meta.pop("replay_priority", None)
        meta.pop("replay_priority", None)
        if rp not in (None, "strength_x_loss", "loss", "loss_a"):
            raise ValueError(f"replay_priority in {self.home}/meta.json must be 'strength_x_loss', 'loss' or 'loss_a', not {rp!r}")
        self._replay_priority = rp
        kb = meta.pop("keep_bank", None)
        if kb not in KEEP_BANK_MODES:
            raise ValueError(f"keep_bank in {self.home}/meta.json must be 'prior', 'prior_u' or 'prior_0', not {kb!r}")
        if self._keep_bank_arg is not None and kb is None and meta.get("sleeps", 0) > 0:
            raise ValueError(f"resume: {self.home} slept {meta['sleeps']} night(s) without keep_bank; a life keeps one "
                             f"condition (keep_bank={self._keep_bank_arg!r} refused)")
        if self._keep_bank_arg is not None and kb is not None and kb != self._keep_bank_arg and meta.get("sleeps", 0) > 0:
            raise ValueError(f"resume: {self.home} slept {meta['sleeps']} night(s) with keep_bank={kb!r}; a life keeps one "
                             f"condition (keep_bank={self._keep_bank_arg!r} refused)")
        self._keep_bank_mode = self._keep_bank_arg or kb
        uc = meta.pop("uncoupled", None)
        if uc not in UNCOUPLED_MODES:
            raise ValueError(f"uncoupled in {self.home}/meta.json must be 'store' or 'free', not {uc!r}")
        if self._uncoupled_arg is not None and uc is None and meta.get("sleeps", 0) > 0:
            raise ValueError(f"resume: {self.home} slept {meta['sleeps']} night(s) without uncoupled; a life keeps one "
                             f"condition (uncoupled={self._uncoupled_arg!r} refused)")
        if self._uncoupled_arg is not None and uc is not None and uc != self._uncoupled_arg and meta.get("sleeps", 0) > 0:
            raise ValueError(f"resume: {self.home} slept {meta['sleeps']} night(s) with uncoupled={uc!r}; a life keeps one "
                             f"condition (uncoupled={self._uncoupled_arg!r} refused)")
        self._uncoupled = self._uncoupled_arg or uc
        fb = meta.pop("sleep_frame_bind", None)
        if fb not in FRAME_BIND_MODES:
            raise ValueError(f"sleep_frame_bind in {self.home}/meta.json must be 'mask', 'bind' or 'bind_user', not {fb!r}")
        if self._frame_bind_arg is not None and fb is not None and fb != self._frame_bind_arg and meta.get("sleeps", 0) > 0:
            raise ValueError(f"resume: {self.home} slept {meta['sleeps']} night(s) with sleep_frame_bind={fb!r}; a life keeps "
                             f"one condition (sleep_frame_bind={self._frame_bind_arg!r} refused)")
        self._frame_bind = self._frame_bind_arg or fb
        if self._frame_bind is not None and self._uncoupled is not None:
            raise ValueError("sleep_frame_bind and uncoupled are separate conditions; not both")
        rh = meta.pop("reply_hold", None)
        if rh is not None and rh not in REPLY_HOLD_MODES:
            raise ValueError(f"reply_hold in {self.home}/meta.json must be one of {REPLY_HOLD_MODES}, not {rh!r}")
        if self._reply_hold_arg is not None and rh != self._reply_hold_arg and meta.get("sleeps", 0) > 0:
            raise ValueError(f"resume: {self.home} slept {meta['sleeps']} night(s) with reply_hold={rh!r}; a life keeps one "
                             f"condition (reply_hold={self._reply_hold_arg!r} refused)")
        self._reply_hold = self._reply_hold_arg or rh
        sb = meta.pop("synapse_blocks", None)
        if sb not in SYNAPSE_BLOCK_MODES:
            raise ValueError(f"synapse_blocks in {self.home}/meta.json must be 'night', not {sb!r}")
        if self._synapse_blocks_arg is not None and sb is None and meta.get("sleeps", 0) > 0:
            raise ValueError(f"resume: {self.home} slept {meta['sleeps']} night(s) without synapse_blocks; a life keeps one "
                             f"condition (synapse_blocks={self._synapse_blocks_arg!r} refused)")
        self.synapse_blocks = self._synapse_blocks_arg or sb
        if self.synapse_blocks is not None and self.sleep_downscale is not None:
            raise ValueError(f"{self.home} holds synapse blocks: not with sleep_downscale (the budget reads only the "
                             f"trainable adapters)")
        bd = meta.pop("block_decay", None)
        if bd not in BLOCK_DECAY_MODES:
            raise ValueError(f"block_decay in {self.home}/meta.json must be 'use', not {bd!r}")
        if self._block_decay_arg is not None and bd is None and meta.get("sleeps", 0) > 0:
            raise ValueError(f"resume: {self.home} slept {meta['sleeps']} night(s) without block_decay; a life keeps one "
                             f"condition (block_decay={self._block_decay_arg!r} refused)")
        self.block_decay = self._block_decay_arg or bd
        if self.block_decay is not None and self.synapse_blocks is None:
            raise ValueError(f"{self.home} lives under block_decay={self.block_decay!r}: it needs synapse_blocks='night'")
        bg = meta.pop("block_gate", None)
        if bg not in BLOCK_GATE_MODES:
            raise ValueError(f"block_gate in {self.home}/meta.json must be 'rf', not {bg!r}")
        if self._block_gate_arg is not None and bg is None and meta.get("sleeps", 0) > 0:
            raise ValueError(f"resume: {self.home} slept {meta['sleeps']} night(s) without block_gate; a life keeps one "
                             f"condition (block_gate={self._block_gate_arg!r} refused)")
        self.block_gate = self._block_gate_arg or bg
        if self.block_gate is not None and self.block_decay != "use":
            raise ValueError(f"{self.home} lives under block_gate={self.block_gate!r}: it needs block_decay='use'")
        if self._reply_hold is not None and (self.sleep_rehearse or self.near_miss or self._sleep_hold is not None
                                             or self._uncoupled is not None or self._frame_bind is not None
                                             or self.replay_release is not None or self._replay_priority is not None):
            raise ValueError("reply_hold is a separate condition: not with sleep_rehearse, near_miss, sleep_hold, "
                             "uncoupled, sleep_frame_bind, replay_release or replay_priority")
        if key != self.key:
            enabled = self.hippocampus.enabled
            self.hippocampus = self._make_hippocampus(key)
            self.hippocampus.enabled = enabled
        self.hippocampus.episodes = eps
        if ug is not None:
            self.hippocampus.USE_GATE = ug
        if self.block_decay is not None:   # UGE-CR: a recall fetch un-silences its episode
            self.hippocampus.REACTIVATE_SILENT = True
        q = os.path.join(self.home, INQUIRY_FILE)
        if os.path.exists(q):
            blob = torch.load(q, weights_only=False)
            self._inquiry_ep = Episode(delta=blob["delta"], key=blob["key"],
                                       **{k: blob[k] for k in self._SCALARS if k in blob})
        if key == "S0":  # a store written under a delta-read key holds no S0 key: rebuild it from the stored delta
            for e in eps:
                if e.key is None:
                    e.key = self.raw_cortex.key_of([None if d is None else d.float() for d in e.delta])
        else:  # a delta-read key keeps no separate key per episode
            for e in eps:
                e.key = None
        try:
            self._check_cortex(meta.get("cortex_model"))
        except CortexMismatch:
            self.hippocampus.episodes = []
            self.release()
            raise
        # A restart is a new day: working state starts from the base (plus, later, what sleep consolidated); the
        # previous day's live state is NOT restored (that would be working memory surviving sleep).
        self.meta = meta
        if self.meta.get("cortex_model") is None:
            self.meta["cortex_model"] = self.cortex_model
        a = os.path.join(self.home, ADAPTERS)
        if os.path.exists(a):  # what earlier nights consolidated
            blob = torch.load(a, weights_only=False)
            self.adapter_rank = blob["rank"]
            p = self._plastic()
            dev = p.z["emb.weight"].device
            if "blocks" in blob:   # synapse blocks: rebuild the empty blocks, then the state_dict fills them
                if self.synapse_blocks is None:
                    raise ValueError(f"{self.home} holds synapse blocks; open it with synapse_blocks='night'")
                p.load_blocks_state(blob["blocks"])
            p.load_state_dict({k: v.to(dev) for k, v in blob["adapters"].items()})
            self.cortex.refresh()
        return True
