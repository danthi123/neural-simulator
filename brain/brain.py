"""The brain: cortex + hippocampus + self + sleep, one continuous life saved to a directory.

The cortex the brain speaks with is the pretrained network plus the slow synapses sleep changed (LiveCortex). Every
restart is a night: a brain shut down or started with episodes stored since its last sleep replays them into those
synapses once (brain/sleep.py, unchanged), and the synapses are saved next to the hippocampus, so learning survives.
With no consolidated synapses the live cortex IS the pretrained one (same code path, byte-equal output).
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import random
import re

import torch
import torch.nn.functional as F

from brain import clock
from brain import turn_labels as _tl
from brain.cortex import END_OF_TEXT, Cortex, model_size, resolve_model
from brain.hippocampus import Episode, Hippocampus
from brain.hippocampus_keys import KeyedHippocampus
from brain.plastic_cortex import GATE_FEATURE, SLEPT_GATE_MODES, PlasticCortex, deposit_map
from brain.sleep import REPLY_HOLD_MODES, REPLY_HOLD_N, REPLY_HOLD_OFFSET, REPLY_HOLD_TOKENS
from brain.sleep import sleep as replay_into_cortex

# Scaffold (see SCAFFOLDS.md): a neutral "birth" context that sets the conversational register. Names and facts are
# NOT here; they live in memory.
BIRTH = "System: A friendly conversation between a young digital brain and a person.\n\n"


# Scaffold (SCAFFOLDS.md): which turns are experiences worth storing. Questions and requests are not stored.
_REQUEST = ("tell me", "can you", "could you", "please", "let's", "what", "how", "why", "who", "where", "when", "do you")
# Brain(telling_prefix_fix=True) only (SCAFFOLDS.md): the wh-starts of _REQUEST, and the shape that makes one a telling.
_WH = ("what", "how", "why", "who", "where", "when")
_WH_TELL_MIN_WORDS = 8
_WH_TELL_BREAK = re.compile(r"[.!;,]\s+\S")   # more text after a clause break


def _check_supersede(v):
    """Brain(supersede=...): None (off) or (sim_bar, demote) with sim_bar in (-1, 1] and demote in [0, 1]."""
    if v is None:
        return None
    if not isinstance(v, (list, tuple)) or len(v) != 2 or isinstance(v, str):
        raise ValueError(f"supersede must be None or (sim_bar, demote), not {v!r}")
    bar, demote = float(v[0]), float(v[1])
    if not (-1.0 < bar <= 1.0 and 0.0 <= demote <= 1.0):
        raise ValueError(f"supersede: sim_bar in (-1, 1] and demote in [0, 1], not {v!r}")
    return (bar, demote)


COREFER_DEFAULT = {"z0": 2.0, "q": 0.5, "boost": 3.0, "demote": 0.333}   # r1_math2 host constants (SCAFFOLDS.md)


def _check_corefer(v):
    """Brain(corefer_supersede=...): None (off), True (the defaults) or a dict over {z0, q, boost, demote}. -> the full
    dict or None. z0 > 0, q in (0, 1), boost >= 1, demote in [0, 1]."""
    if v is None or v is False:
        return None
    if v is True:
        v = {}
    if not isinstance(v, dict) or set(v) - set(COREFER_DEFAULT):
        raise ValueError(f"corefer_supersede must be None, True or a dict over {sorted(COREFER_DEFAULT)}, not {v!r}")
    d = {**COREFER_DEFAULT, **{k: float(x) for k, x in v.items()}}
    if not (d["z0"] > 0 and 0.0 < d["q"] < 1.0 and d["boost"] >= 1.0 and 0.0 <= d["demote"] <= 1.0):
        raise ValueError(f"corefer_supersede: z0 > 0, q in (0, 1), boost >= 1, demote in [0, 1], not {v!r}")
    return d


REPLY_MISMATCH_DEFAULT = {"bar": 4.0}   # r1_hip2 host constant (nats), SCAFFOLDS.md; EXPLORE sets it from Step 0


def _check_reply_mismatch(v):
    """Brain(reply_mismatch=...): None (off) or a dict {"bar": nats} (True = the default bar). -> the dict or None."""
    if v is None or v is False:
        return None
    if v is True:
        v = {}
    if not isinstance(v, dict) or set(v) - set(REPLY_MISMATCH_DEFAULT):
        raise ValueError(f"reply_mismatch must be None, True or a dict over {sorted(REPLY_MISMATCH_DEFAULT)}, not {v!r}")
    d = {**REPLY_MISMATCH_DEFAULT, **{k: float(x) for k, x in v.items()}}
    if not d["bar"] > 0:
        raise ValueError(f"reply_mismatch: bar > 0, not {v!r}")
    return d


IR_TURNS = ("all", "questions")      # Brain(inner_recollection): which heard turns take the two passes
IR_SPEAKERS = ("carried", "fresh")  # ... and the state pass 2 speaks from (the carried conversation, or the birth state)
IR_GATES = ("bstar",)               # Brain(inner_recollection={"mode": "blend"}): the gate that decides a blend turn
BLEND_DEFAULTS = {"lam": 1.0, "gain": 0.5, "gate": "bstar", "speaker": "carried"}   # the B*-gated Step 0 primary


def _ir_number(v, key: str) -> float:
    x = v[key]
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"inner_recollection {key} must be a number, not {x!r}")
    x = float(x)
    if not (x >= 0.0 and x != float("inf")):
        raise ValueError(f"inner_recollection {key} must be finite and >= 0, not {v[key]!r}")
    return x


def _check_blend(v: dict) -> dict:
    """{"mode": "blend", "lam": L, "gain": g, "gate": "bstar", "speaker": ...[, "bar": b]} -> the full dict (lam, gain
    finite >= 0, defaults BLEND_DEFAULTS; speaker in IR_SPEAKERS; "bar" only when given: a fixed B* bar in place of the
    cortex size's recollection.BAR_BY_SIZE row)."""
    extra = set(v) - {"mode", "lam", "gain", "gate", "speaker", "bar"}
    if extra:
        raise ValueError(f"inner_recollection blend takes mode, lam, gain, gate, speaker, bar; not {sorted(extra)}")
    v = {**BLEND_DEFAULTS, **v}
    out = {"mode": "blend", "lam": _ir_number(v, "lam"), "gain": _ir_number(v, "gain")}
    if v["gate"] not in IR_GATES:
        raise ValueError(f"inner_recollection gate must be one of {IR_GATES}, not {v['gate']!r}")
    if v["speaker"] not in IR_SPEAKERS:
        raise ValueError(f"inner_recollection speaker must be one of {IR_SPEAKERS}, not {v['speaker']!r}")
    out.update(gate=v["gate"], speaker=v["speaker"])
    if "bar" in v:
        if isinstance(v["bar"], bool) or not isinstance(v["bar"], (int, float)) or v["bar"] != v["bar"]:
            raise ValueError(f"inner_recollection bar must be a number, not {v['bar']!r}")
        out["bar"] = float(v["bar"])
    return out


IDH_DEFAULT = {"tau": 0.6931471805599453, "ladder": (0.25, 0.5, 1.0), "commit_gate": True}


def _check_self_homeostat(v):
    """Brain(self_homeostat=...): None / False = off; True = IDH_DEFAULT; a dict may override tau, ladder, commit_gate."""
    if v is None or v is False:
        return None
    if v is True:
        return dict(IDH_DEFAULT)
    if not isinstance(v, dict) or set(v) - set(IDH_DEFAULT):
        raise ValueError(f"self_homeostat must be None, True or a dict of {sorted(IDH_DEFAULT)}, not {v!r}")
    out = {**IDH_DEFAULT, **v}
    out["ladder"] = tuple(float(x) for x in out["ladder"])
    if not out["ladder"] or any(x <= 0 for x in out["ladder"]) or list(out["ladder"]) != sorted(out["ladder"]):
        raise ValueError("self_homeostat ladder must be a non-empty increasing list of positive gains")
    out["tau"], out["commit_gate"] = float(out["tau"]), bool(out["commit_gate"])
    return out


def _check_inner_recollection(v):
    """Brain(inner_recollection=...): None / False (off); IR mode {"gain": g, "turns": ..., "speaker": ...} (a bare
    number is the gain; "mode": "ir" may be given and is dropped) -> the full dict (g finite and >= 0; turns in IR_TURNS,
    default "all"; speaker in IR_SPEAKERS, default "carried"); or BLEND mode {"mode": "blend", ...} -> _check_blend."""
    if v is None or v is False:
        return None
    if isinstance(v, bool) or isinstance(v, str):
        raise ValueError(f"inner_recollection must be None, a gain or {{'gain': g}}, not {v!r}")
    if isinstance(v, (int, float)):
        v = {"gain": v}
    if isinstance(v, dict) and "mode" in v:
        if v["mode"] == "blend":
            return _check_blend(v)
        if v["mode"] != "ir":
            raise ValueError(f"inner_recollection mode must be 'ir' or 'blend', not {v['mode']!r}")
        v = {k: x for k, x in v.items() if k != "mode"}
    if not isinstance(v, dict) or "gain" not in v or set(v) - {"gain", "turns", "speaker"}:
        raise ValueError(f"inner_recollection must be None, a gain or {{'gain': g[, 'turns': ..., 'speaker': ...]}}, "
                         f"not {v!r}")
    if isinstance(v["gain"], bool) or not isinstance(v["gain"], (int, float)):
        raise ValueError(f"inner_recollection gain must be a number, not {v['gain']!r}")
    g = float(v["gain"])
    if not (g >= 0.0 and g != float("inf")):
        raise ValueError(f"inner_recollection gain must be finite and >= 0, not {v['gain']!r}")
    turns, speaker = v.get("turns", "all"), v.get("speaker", "carried")
    if turns not in IR_TURNS:
        raise ValueError(f"inner_recollection turns must be one of {IR_TURNS}, not {turns!r}")
    if speaker not in IR_SPEAKERS:
        raise ValueError(f"inner_recollection speaker must be one of {IR_SPEAKERS}, not {speaker!r}")
    return {"gain": g, "turns": turns, "speaker": speaker}


# ---- the DEFAULT recall/speech stack (flipped 2026-12-18 after CONFIRM 4 PASS on rules 1-7,
# brain/research/2026-12-18-hledg-confirm4-prereg.md; declared constants: SCAFFOLDS.md "Default recall/speech stack") ----
class _DefaultStack:
    """Sentinel for Brain(recall_choice=, recall_led_gain=, inner_recollection=) left unset: 'the default stack',
    resolved once in Brain.__init__ (resolve_default_stack). A singleton (copy / deepcopy / pickle keep it)."""
    _inst = None

    def __new__(cls):
        if cls._inst is None:
            cls._inst = super().__new__(cls)
        return cls._inst

    def __repr__(self):
        return "DEFAULT"

    def __reduce__(self):
        return (_DefaultStack, ())

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


DEFAULT = _DefaultStack()
STACK_KEYS = ("recall_choice", "recall_led_gain", "inner_recollection")
# Brain(sleep_rule="kv"): the knobs sleep_rule_kw may set (kv_write.kv_night keyword arguments; the rest stay its defaults)
KV_RULE_KEYS = ("layers", "window", "shrink", "eps", "clamp", "n_targets", "n_dir", "sigma", "max_iters", "value",
                "budget_mult")
DEFAULT_STACK = {"recall_choice": "hwq_led", "recall_led_gain": 0.5,
                 "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}
# The stack's constants were fitted / confirmed at 1.5B only (rule-D z0/kap and the layer-8 read: rbench's 1.5B dev
# trunks; the led gain and the blend: CONFIRM 4 at 1.5B; the blend gate's bar is recollection.BAR_BY_SIZE's 1.5B row). A
# cortex size with no row resolves the default to OFF, as inquiry="auto" does (a test stub carries no size).
# What resolves per size (12-18; test_default_stack::test_sizes_without_a_row_resolve_off):
#   1.5b (rwkv7-g1l-1.5b, the CONFIRM 4 model)         -> ON, the stack
#   0.1b (DEFAULT_MODEL: Brain() with no cortex), 0.4b, 2.9b, a sizeless checkpoint path or stub -> OFF, recorded
#     (default_stack["reason"] = "no fitted row for cortex size ...").
# OFF there is required, not only cautious: the stack is one unit and its blend cannot run without a B* bar, and
# BAR_BY_SIZE has only the 1.5B row (the explicit stack raises "no B* bar for cortex size" at 0.1B/0.4B/2.9B); nor were
# rule D's z0/kap, the layer-8 read or the led gain ever tested at another size. A new row needs that size's B* bar fit
# and its own CONFIRM (six seeds, lesion, skeptic), then the size is added here.
DEFAULT_STACK_SIZES = ("1.5b",)
# Explicit OFF for all three (the pre-flip default). inner_recollection False = off even if the home stored a value; pass
# None instead to keep "what the home stored, else off" (the pre-flip None semantics, unchanged).
STACK_OFF = {"recall_choice": None, "recall_led_gain": None, "inner_recollection": False}
# The constructor switches that raise ValueError beside a stack part (inner_recollection's _check_ir_clash; expression_mode
# also clashes with recall_led_gain). Given explicitly, each turns the DEFAULTED stack parts off instead. know_rule (an
# attribute, never a kwarg) and abstain set after construction are re-checked at each turn (Brain._stack_turn_check).
OWN_FATIGUE_LAMBDA = 0.5   # Brain(own_fatigue): leaky mean of the own / heard matrix writes (hand-set, SCAFFOLDS.md)
OWN_FATIGUE_THETA = 0.0    # the perseveration index above which the own trace is fatigued (a priori, not fitted)
STACK_CLASH_KW = ("abstain", "recollection_boundary", "owner_recall", "expression_mode", "arousal_gain")


def _stack_value_is_default(key: str, v) -> bool:
    """A given stack value equal to the default stack's (normalised for inner_recollection)."""
    if key == "inner_recollection":
        try:
            return _check_inner_recollection(v) == _check_inner_recollection(DEFAULT_STACK[key])
        except ValueError:
            return False
    if key == "recall_led_gain":
        return v is not None and not isinstance(v, bool) and isinstance(v, (int, float)) and float(v) == 0.5
    return v == DEFAULT_STACK[key]


def resolve_default_stack(given: dict, clash: dict, size, saved_ir=None) -> tuple:
    """The default stack's resolution (Brain.__init__; also callable by an eval to record what a run will get).

    given: {recall_choice, recall_led_gain, inner_recollection} as passed (DEFAULT = not given). clash: {switch: on?} for
    STACK_CLASH_KW as passed. size: the cortex size tag (model_size). saved_ir: the home's saved inner_recollection
    (meta.json), or None.
    -> (values, record). values: the three kwargs to run with. record = {"on", "reason", "defaulted"}.

    Precedence, per part: (1) an explicit value wins (None / False = off, exactly as before the flip; explicit clashes
    still raise); (2) for inner_recollection, else the home's saved value (meta.json; the pre-flip restore semantics);
    (3) else the default stack. The default stack is ONE unit (the configuration CONFIRM 4 tested): the defaulted parts take
    the stack's values only when every part that IS given (or restored) equals the stack's value, no clashing switch is
    given and the cortex size has a row (DEFAULT_STACK_SIZES). Otherwise every defaulted part resolves OFF (recall_choice /
    recall_led_gain None, inner_recollection None = nothing stored to restore) and the record says why."""
    defaulted = [k for k in STACK_KEYS if given[k] is DEFAULT]
    if not defaulted:
        return dict(given), {"on": False, "reason": "not defaulted: all three given", "defaulted": []}
    eff = dict(given)
    restored = given["inner_recollection"] is DEFAULT and saved_ir is not None
    if restored:
        eff["inner_recollection"] = saved_ir
        defaulted.remove("inner_recollection")
    off_given = [k for k in STACK_KEYS if eff[k] is not DEFAULT and not _stack_value_is_default(k, eff[k])]
    on_clash = [k for k in STACK_CLASH_KW if clash.get(k)]
    if on_clash:
        reason = "clash: " + ", ".join(on_clash)
    elif off_given:
        reason = "given off-stack: " + ", ".join(
            f"{k}={'saved ' if k == 'inner_recollection' and restored else ''}{eff[k]!r}" for k in off_given)
    elif size not in DEFAULT_STACK_SIZES:
        reason = f"no fitted row for cortex size {size!r} (DEFAULT_STACK_SIZES)"
    else:
        reason = None
    on = reason is None and bool(defaulted)
    if reason is None and not defaulted:
        reason = "not defaulted: the home's saved inner_recollection and the given parts"
    out = {}
    for k in STACK_KEYS:
        if eff[k] is not DEFAULT:
            out[k] = eff[k]
        else:
            out[k] = copy.deepcopy(DEFAULT_STACK[k]) if on else None
    return out, {"on": on, "reason": reason, "defaulted": defaulted, **({"restored_ir": True} if restored else {})}


def stack_off(kw: dict) -> dict:
    """kw with every default-stack part it does not set made explicitly OFF (STACK_OFF): for an eval's OFF life and its
    true null arm (both-off), so neither silently gains the default stack. Parts kw sets are kept."""
    return {**{k: v for k, v in STACK_OFF.items() if k not in kw}, **kw}


# The pre-flip meaning of an ABSENT stack kwarg (all three None: inner_recollection None = what the home stored, else
# off). A harness whose arms are defined over the pre-flip default (lw_probe) or a life started before the flip (a
# life.py resume) fills absent parts with these.
PRE_FLIP_ABSENT = {"recall_choice": None, "recall_led_gain": None, "inner_recollection": None}


def stack_record(kw: dict, model) -> dict | None:
    """What Brain(**kw) on a cortex `model` (checkpoint name or path, or None) resolves the default stack to, ignoring
    a saved home value (a new home). None when kw gives all three parts. For an eval's JSON."""
    given = {k: kw.get(k, DEFAULT) for k in STACK_KEYS}
    if not any(v is DEFAULT for v in given.values()):
        return None
    clash = {"abstain": bool(kw.get("abstain", False))}
    clash.update({k: kw.get(k) is not None for k in STACK_CLASH_KW if k != "abstain"})
    vals, rec = resolve_default_stack(given, clash, model_size(model) if model else None)
    return {**rec, "values": vals}


def _rng_get():
    """The global RNG states a spoken turn may draw from (Python, numpy, torch CPU, and CUDA once initialised)."""
    import numpy as np
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), cuda


def _rng_set(s):
    import numpy as np
    random.setstate(s[0])
    np.random.set_state(s[1])
    torch.set_rng_state(s[2])
    if s[3] is not None:
        torch.cuda.set_rng_state_all(s[3])


def _is_telling(text: str, prefix_fix: bool = False) -> bool:
    t = text.strip().lower()
    old = not t.endswith("?") and not t.startswith(_REQUEST)
    if old or not prefix_fix or t.endswith("?"):
        return old
    if t.startswith("please"):   # "Pleased with myself ..." is not "please ..."
        return re.match(r"please(?![a-z])", t) is None
    if t.startswith(_WH):   # an exclamative or a wh-clause telling: long, and it goes on after a clause break
        return len(t.split()) >= _WH_TELL_MIN_WORDS and _WH_TELL_BREAK.search(t) is not None
    return False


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
CARRY_FILE = "carried_state.pt"   # Brain(carry_state=True) only: the working state + recent replies at the last save
GIST_FILE = "morning_gist.json"   # Brain(morning_gist=...) only: the gist the cortex wrote at the last night (_scratch_mg/BARS.md)
# Brain(morning_gist): declared host frames (brain/SCAFFOLDS.md), caps. WRITE = the cue after the replayed episodes at night (the
# cortex speaks the gist after it); READ = the line the gist is read in behind the birth context each morning (the brain's own note).
GIST_WRITE = "System: Later, alone, {name} writes a short private note, in its own words, of what it knows about {friend}.\n\n"
GIST_READ = "System: {name}'s own note from last night, about {friend}: {gist}\n\n"
GIST_DEFAULTS = {"cap": 120, "read_cap": 2000}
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
# CDS, cue-deposit synapses (switch Brain(sleep_route="deposit"), default OFF = None; brain/research/
# 2026-12-10-blurting-write-side-round.md Pick; SCAFFOLDS.md sleep-learning row). DEPOSIT_RANK: the declared host
# constant r_d (about the readout adapters' parameter count). DEPOSIT_SEED_OFFSET: the deposit factors' own generator
# seed is sleep_seed + DEPOSIT_SEED_OFFSET (a seed constant, not behaviour). "deposit_bonus" (DEP-BONUS, the known-technique
# value-LoRA control) is test-only: refused unless the module flag _ALLOW_TEST_ROUTES is set.
SLEEP_ROUTES = (None, "deposit")
TEST_SLEEP_ROUTES = ("deposit_bonus",)
DEPOSIT_RANK = 32
DEPOSIT_SEED_OFFSET = 130363
_ALLOW_TEST_ROUTES = False
# ACS-2 slept gate (switch Brain(slept_gate=...), default OFF = None; prereg brain/research/2026-12-16-acs2-step0-prereg.md;
# SCAFFOLDS.md rows "slept gate", "lived-turn day buffer", "negative selection and hold", "control modes"). GATE_LR: the
# gate's Adam lr (second group; the adapters keep the night's lr). GATE_SEED_OFFSET: the gate's own generator seed is
# sleep_seed + GATE_SEED_OFFSET (the 10,000,000th prime; equal to basin_meter.BSH_OFFSET, so slept_gate refuses
# sleep_basin_homeostasis). LIVED_FILE: the day's heard non-telling turns (heard text only), written only when on.
# UNG2_SEED_OFFSET: the noise-floor arms' sleep_seed shift (harness only).
GATE_LR = 1e-3
GATE_SEED_OFFSET = 179424673
HSW_SEED_OFFSET = 32452843   # the 2,000,000th prime: HSW's own split-point RNG fork (seed constant, not behaviour)
LIVED_FILE = "lived_turns.json"
UNG2_SEED_OFFSET = 1000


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


XCR_CYCLES, XCR_SEED_OFFSET, XCR_CYCLE_STRIDE = 3, 32452843, 1000003   # XCR (sleep_habit_contract): cycles, own-RNG prime, per-cycle seed step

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
        if p is not None and not self._changed and getattr(p, "B_d", None) is not None:   # CDS: a deposit synapse changed
            self._changed = any(bool(b.detach().abs().sum() > 0) for b in p.B_d.values())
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
    recall_onset = None   # class default (Brain(recall_onset)): OFF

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
                 sleep_route: str | None = None, deposit_rank: int = DEPOSIT_RANK,
                 expression_mode: str | None = None, expression_shuf_from=None,
                 sleep_basin_homeostasis: str | None = None, expression_window: str = "turn",
                 slept_gate: str | None = None, supersede=None, inner_recollection=DEFAULT,
                 recall_choice=DEFAULT, recall_led_gain=DEFAULT, recall_sup_gain: float | None = None,
                 recall_assembly_tie: bool = False, sleep_assembly_replay: int | None = None,
                 recall_schema: bool | None = None,
                 sleep_write_stream: str | None = None, sleep_split: str = "uniform", heard_gain: float = 1.0,
                 sleep_rule: str | None = None, sleep_rule_kw: dict | None = None, corefer_supersede=None,
                 reply_mismatch=None, habit_mismatch=None, comparator_write: bool = False, recall_seq_k: int | None = None,
                 sleep_dream_renorm: float | None = None, sleep_habit_contract: bool | None = None,
                 act_read: str | None = None, self_homeostat=None, reader_path: str | None = None, turn_labels=None,
                 carry_state: bool = False, morning_gist: bool | dict = False, remind_every_turn=None,
                 remind_gold: dict | None = None, dream_nights: str | None = None,
                 think_rescue: int | None = None, telling_prefix_fix: bool = False, recall_onset: bool | None = None,
                 own_fatigue: str | float | None = None):
        """own_fatigue: (switch, default OFF = None: hear() is byte-identical to before, no info key) own-trace fatigue
        with a persistence gate (BET-0102 loop wall; use-dependent synaptic depression of the brain's recent own output).
        Matrix-memory slots only (i % 3 == 1). At each commit two extra split reads from the pre-turn state S give the
        heard write dH = read("User: <text>\n\n", S) - S and the own write dO = read(" <reply>\n\n", su) - su (su = the
        state after "Assistant:"); E_O and E_H are their leaky means (lambda OWN_FATIGUE_LAMBDA = 0.5). The perseveration
        index pi = cos(dO, E_O before) - cos(dH, E_H before) is high when the brain's own writes stay alike while the
        heard lines change; a = clip(pi - OWN_FATIGUE_THETA, 0, 1) (theta 0.0, set a priori; the first turn has pi None
        and a 0). The NEXT turn is spoken from a copy of the state, S - k * a * E_O; the committed exchange is read into
        the UNADAPTED state, so memory and turn structure are never altered. None = off; "meter" = measure and log only
        (replies and state as off); a float = k; "sham" = k 1.0 and the same a, but the subtracted vector is Gaussian noise
        (seeded by the turn index) rescaled per slot to the norm of k * a * E_O. Engagement: info["own_fatigue"] = {pi,
        gate (a, applied from the next turn), e_norm}. The trace lives as long as the Brain object. Not with own_decay,
        own_gain or arousal_gain. Not saved: pass it each time.
        recall_onset: (switch, default OFF = None: _speak_turn and _say run as before, no info key; runtime only, not saved
        in the home) speech-onset reinstatement (_scratch_ro/REPLAY_PREREG.md, placement "onset"). True: on a turn where the
        hwq_led choice takes a LIVED winner whose episode would be reinstated into the speaking state before the heard turn
        is read, "User: <text>\\n\\n" is read from the state WITHOUT the episode, the same delta is then added at the same gain
        (Hippocampus.reinstate), and the reply frame is read and spoken from there. Only the placement differs: the recall,
        the lived-take adapter setting and the commit of the exchange are unchanged. Inert without recall_choice 'hwq_led'
        (so a both-off probe arm can carry the keyword). Not with recall_seq_k, remind_every_turn or habit_mismatch (each
        builds its own speaking state). Engagement: info["recall_onset"] = True / False on every spoken turn.
        telling_prefix_fix: (switch, default OFF = False: _is_telling is the old rule; not saved in the home) True: a
        turn with no '?' that starts with a wh-word is still a telling when it has at least 8 words and goes on after a
        clause break ('.', '!', ';', ','), and "please" is matched as a whole word ("Pleased ..." is a telling).

        inquiry: novelty gate for "it asks about what is new to it". Default ON since 2026-11-19 = "auto": the size bar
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
        sleep_route: (switch, default OFF = None: no deposit parameter, no state_dict key, no RNG drawn; the forward,
        Brain.sleep, cortex_adapters.pt and meta.json byte-identical) CDS, cue-deposit synapses
        (brain/research/2026-12-10-blurting-write-side-round.md Pick). "deposit": sleep's slow synapses move from the
        channel-mix readout to the time-mix value WRITE into the recurrent matrix state: per layer dv = (xv @ A_d) @ B_d
        (A_d C x deposit_rank drawn from its own generator seeded sleep_seed + DEPOSIT_SEED_OFFSET, B_d = 0) enters only
        the state write, after the token's own read (plastic_cortex.py), never v_first, the value-residual mix or the
        same-token bonus; the channel-mix adapters are not trainable and stay at B = 0. Replay text, draws, CE targets and
        keep KL are unchanged. The night's attachment map (plastic_cortex.deposit_map, no RNG) is in last_deposit_record.
        Saved in meta.json with deposit_rank (a saved home's value wins); a home that slept on the readout route refuses
        it (no mid-life route switch). Not with synapse_blocks, reply_hold, sleep_frame_bind, uncoupled or sleep_hold.
        deposit_rank: the declared host constant r_d (DEPOSIT_RANK = 32); read only when sleep_route is set.
        block_recog: (switch, default OFF = None: no code runs) "onset" = recognition-gated reinstatement (declared
        scaffold, brain/SCAFFOLDS.md): at sleep onset, before replay, each frozen block that is not held and not at full
        gain reads the night's episodes (f"{e.text}\n\n", the replayed strings) from the birth base with its gains at 1
        and at their current values; r = the largest mean-token log-prob gain over the episodes; its gains become
        max(g, clip((r - RECOG_THETA) / RECOG_KAPPA, 0, 1)). No RNG is drawn. Needs synapse_blocks. Record in
        last_block_recog_record.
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
        Not saved.
        expression_mode: (switch, default OFF = None: brain/erm.py is never imported, PlasticCortex.expr_gain stays None
        and every output is byte-identical) "erm" | "erm_r" | "erm_e" | "damp:<g>" | "shuf". A gain g in [0, 1] on every
        slept low-rank term of the cortex for one heard turn's read and its reply only (set and restored where
        consolidated_on is); recall, commit_exchange and sleep run at full gain. erm / erm_r / erm_e / shuf read the
        heard turn's R (cue_response) and E (frozen surprisal) from the birth base against length-matched CDFs of the
        frozen cortex's own dreamed "User:" turns, calibrated after each night (mode on only) into <home>/erm_calib.pt
        (an existing slept home without a fitting file is calibrated once at load); damp:<g> is a constant; shuf applies
        expression_shuf_from (the erm_r gains of the same conversation, given by the harness) permuted by its own
        generator. "hil:<g_fire>:<g_nofire>" (HIL, hippocampal-index licensing; 2026-12-13-hil-0b-prereg.md): g = g_fire
        when B* (the recollection path's call and size bar, brain/recollection.py) fires on the heard question, else
        g_nofire; no dream read, no calibration; "hilshuf:..." applies the same gains to expression_shuf_from (the hil
        arm's fire flags of the same conversation) permuted by the shuf generator, B* still read and logged;
        "hilfix:..." applies the same gains to licence flags given verbatim (expression_shuf_from, one per heard turn; no
        B* read: the 0b licence controls). "hilsb:<g_fire>:<g_nofire>" (SBL, semantic-recollection licensing;
        2026-12-15-sbl-0b-prereg.md): as hil, but the licence fires on a heard question when B* fires OR the S_all top-1
        candidate (recollection.sb_read: a KeyedHippocampus S_all view of the same episodes, same skip; the Brain's
        hippocampus is never changed) has S_all similarity >= SB_SIM and its own B* rho >= SB_RHO (recollection.SB_BY_SIZE
        per cortex size, a declared scaffold; no row = an error). hil / hilshuf / hilfix / hilsb raise with abstain on (B*
        is read on every heard question; the recollection path reads it only when known).
        info["erm"] = {R, E, S, g, ...} per spoken turn (hil: + fire, j, rho; hilshuf: + fire_shuf; hilfix: fire_fix;
        hilsb: fire = the OR, j / rho = B*'s, + fire_bstar, fire_sb, j_sb, sim_sb, rho_sb). With
        recollection_boundary="selfmon" or sleep_route it raises, and a turn raises on a cortex with a CDS deposit or a source tag (terms the gain does not scale).
        brain/research/2026-12-11-next-arc-design-round.md section 6; 2026-12-13-erm-r-plumbing-0b-prereg.md. Not saved.
        expression_window: (switch, default "turn" = the expression gain's window as above, byte-identical) "reply": the
        heard turn is read at full gain (expr_gain None, as with the mode unset) and g is set only while the reply is
        spoken (Cortex.speak, incl. reply_monitor re-drafts); the reply is then committed / read back at full gain as
        always. info["erm"]["window"] = "reply" is then logged. Needs expression_mode (raises without it). After the
        HIL 0b KILL (carry-over: turns read at g=0 change the carried state; 2026-12-13-hil-0b-prereg.md Result). Not saved.
        sleep_basin_homeostasis: (switch, default OFF = None: brain/basin_meter.py is never imported, Brain.sleep
        byte-identical) "meter" = the BSH capture meter, READ-ONLY (brain/basin_meter.py; design round 12-13 section 4,
        brain/research/2026-12-13-echo-attractor-design-round.md). At night start the FROZEN cortex dreams "User:" turns
        (sirh_stage0r.dreams, own np / torch fork, seed sleep_seed + sleeps + basin_meter.BSH_OFFSET; forbidden filter;
        the first 48 usable); at step 0, every 60 steps and after the last step the SLEPT cortex answers each greedily
        (24 tokens) and every replayed / permanent trace's capture count c_j is recorded in last_basin_record. No loss
        term, no synapse change, no global RNG draw (adapters, losses, draws and episodes equal to OFF: test_basin_meter).
        The night's record is also written to <home>/basin_meter_night<N>.json (read-out only, never loaded). The bsh /
        sham loss arms are not built (they need a second sleep-side slot from the owner). Not with uncoupled or
        sleep_frame_bind (their records read sleep()'s trace steps). The switch itself is not saved.
        slept_gate: (switch, default OFF = None: no gate parameter, no state_dict key, no lived_turns.json, no RNG draw;
        hear(), Brain.sleep, the forward and every saved file byte-identical) ACS-2, a conjunctive slept store
        (brain/research/2026-12-16-acs2-step0-prereg.md, section 2). One of plastic_cortex.SLEPT_GATE_MODES. hear() keeps
        the heard text of every non-telling turn (_is_telling False) in a day buffer (<home>/lived_turns.json). At night
        start, before the replay RNG fork, _slept_gate_negatives drops the turns B* fires on or whose weighted winner is
        permanent (sirh_stage0r.select, B*'s 1.5B bar) and the texts in the host exclusion set slept_gate_exclude (a
        teacher label: told-item questions and read rows, set by the harness; class attribute, default empty); each kept
        turn t is a guard pair ("User:", " " + t) held at kl_weight on its own heard-text positions (no "Assistant:"
        frame, no reply token). "ungated": the negatives only. "wkv" / "wkv_frame" / "hist" / "bow" / "hid": also the
        SleptGate on every slept low-rank term (attached at the night, seed sleep_seed + GATE_SEED_OFFSET), trained
        jointly in a second Adam group at GATE_LR; "wkv_frame" feeds each replay positive the gate input of a donor
        telling (the next non-permanent episode in the night's episode list, cyclically). The night's record is in
        last_slept_gate_record and <home>/slept_gate_night<N>.json. May be switched on in a home that already slept (the
        gate starts at the next night); once a gated night is saved, changing it or turning it off is refused. Not with
        synapse_blocks, sleep_route, expression_mode, reply_hold, near_miss, sleep_rehearse, sleep_hold, uncoupled,
        sleep_frame_bind, replay_release, sleep_downscale or sleep_basin_homeostasis.
        supersede: (switch, default OFF = None: hear() calls Hippocampus.store exactly as before; meta.json and
        episodes.json carry no new key) L1 mismatch-triggered supersession at encoding (declared scaffold, SCAFFOLDS.md;
        brain/research/2026-12-17-reset-explore-week1-plan.md L1). (sim_bar, demote): when a heard telling is stored, its
        all-layer matrix change is compared with every stored episode (the S_all similarity,
        hippocampus_keys.delta_cosines); each non-permanent, non-silent, non-self episode at cosine >= sim_bar is made
        silent (the night's replay skips it) and its strength multiplied by demote. Only the lived telling store in
        hear() passes it (never the self, inquiry, guided or store_answers writes). The write's record is
        info["supersede"] and appended to supersede_log; the new episode keeps ep.supersedes (in episodes.json when
        non-empty). Saved in meta.json when set, so a reopened home keeps it (a given value wins over the saved one).
        EXPLORE only: --brain-kw '{"supersede": [BAR, 0.25]}'.
        corefer_supersede: (switch, default OFF = None: hear() calls Hippocampus.store exactly as before and the chooser
        runs verbatim; meta.json and episodes.json carry no new key) r1_math2 co-reference version chains (declared
        scaffold, SCAFFOLDS.md). True or a dict over {z0 2.0, q 0.5, boost 3.0, demote 0.333}. At the lived telling store
        a token that is surprising for the telling and that exactly one stored episode owns through layer-0 synaptic
        co-activation (hippocampus.corefer_links, robust z >= z0, runner-up < z0) links the new episode to it: the old one
        becomes silent (the night skips it) with strength x demote, the new one x boost (the oracle REPLAY arm), and
        ep.supersedes records the edge. At recall (HwqChooser.chain) a fired rule-D choice is replaced by the newest
        superseder inside its near set G when an edge exists there; with no edge in G the choice is rule D's exactly.
        Needs recall_choice 'hwq' or 'hwq_led' (resolved) and not supersede. Saved in meta.json when set (a given value
        wins). Engagement: info["corefer"] (the write's record), corefer_log, recall_choice record "chain".
        EXPLORE only: --brain-kw '{"corefer_supersede": {"z0": 2.0, "q": 0.5, "boost": 3.0, "demote": 0.333}}'.
        reply_mismatch: (switch, default OFF = None: _say_checked calls _say verbatim, no extra read, no RNG draw, no new
        info key) r1_hip2 comparator-driven cholinergic mode switch (declared scaffold, SCAFFOLDS.md). {"bar": nats}. On a
        question turn where the hippocampus reinstated an episode and the reply was spoken with the slept synapses engaged,
        brain.reply_mismatch.contradiction reads the spoken reply on the frozen raw cortex: max over its words after the
        first of s(base + GAIN*ep.delta) - s(base). c >= bar: the reply is discarded unspoken and the SAME speaking state
        is re-spoken with the slept synapses off (consolidated_on False; the trace stays). No trace, a telling or synapses
        already off: nothing changes. Engagement: info["reply_mismatch"] = {c, word, vetoed, support}; reply_mismatch_log.
        Runtime only (not saved in meta.json). EXPLORE only: --brain-kw '{"reply_mismatch": {"bar": 4.0}}'.
        habit_mismatch: (switch, default OFF = None: no stream, no extra read, no info key, byte-identical) r1_voice2 "HAB",
        a CA1-comparator mouth (declared scaffold, SCAFFOLDS.md). A float kappa > 0 (True = 1.0). On a question turn where
        hwq_led took a LIVED winner (the scope of recall_led_gain) and the slept synapses are engaged, two extra streams of
        the consolidated cortex (adapters at full gain, set only around each stream's own forward) read the turn prompt
        from the reinstated state (H1) and from the state alone (H0); the speaker's logits get kappa * [log_softmax(H1) -
        log_softmax(H0)] at every token (brain/habit_mouth.py), also inside the blend's pass 2 (one pair-contrast loop).
        Needs recall_choice 'hwq_led' and recall_led_gain (resolved). Engagement: info["habit"] = {applied, kappa, flips,
        steps}; habit_log. Runtime only (not saved in meta.json). EXPLORE only: --brain-kw '{"habit_mismatch": 1.0}'.
        reader_path: (switch, default OFF = None: nothing here runs, the cortex, meta.json and every output are byte-identical to before;
        brain/reader_merge.py, _scratch_tu/D3_BARS.md section B) a trained reader (a dir holding cortex_adapters.pt, or the file; rank-r
        channel-mix LoRA from _scratch_tu/train_reader.py) merged ONCE into the frozen cortex weights (raw_cortex.model.z, in place) before
        the birth state is read. Nightly sleep then trains its own adapters from zero on top of the reader-merged base and its KL guard
        (adapters off) references that base, so sleep neither erases nor fights the reader; the consolidated_off lesion leaves it on;
        raw-cortex reads (inner recollection, B*, HWQ off-pass, blend) see it. Refused: a Cortex already merged with another reader (or a
        default Brain on a merged Cortex), a home made without / with another reader. meta.json records meta["reader"] when on.
        turn_labels: (switch, default OFF = None: no view of the cortex is made, no home key, byte-identical) declared
        scaffold (SCAFFOLDS.md, brain/turn_labels.py): (user_label, self_label) replace the speaker tags "User:" /
        "Assistant:" in every text this Brain's cortex reads (heard turn, reply frame, committed exchange, episode write,
        recall reads, sleep replay); a None entry = "User" / the brain's own name. Stored episode text keeps the canonical
        tags; replies are never rewritten (the new user tag is also a turn-boundary stop, as "\nUser:" is). Saved in
        meta.json when on and restored; a lived home keeps one pair. Calibrations a caller makes on its own Cortex
        (brain.affect) stay "User:". Refused with keep_bank, sleep_frame_bind, uncoupled, reply_hold, think_rescue, habit_mismatch.
        carry_state: (switch, default OFF = False: nothing here runs, no file, no info key; every session starts from the birth
        state exactly as before; _scratch_cs/BARS.md) the working context persists. In an RWKV cortex the conversation's
        context IS the recurrent state; on, save() also writes self.state (every tensor exactly, dtype kept, on CPU) and the
        recent-reply list to <home>/carried_state.pt, and opening an existing home loads them back (before the restart night),
        so the next session goes on from where the last one ended, through the nights. No retrieval and no gate: the state is
        read on every token of every turn; consolidation still runs at night (the state was written by the cortex of before
        that night). A home with no carried file (born now, or lived with the switch off) starts from birth. carry_reset()
        puts the loaded state back (a probe question starts from a clone of it and commits nothing). Engagement:
        info["carry_state"] = {source: carried | birth, tokens (read into this state since it began, before the turn),
        tokens_since_load, nights (slept since the state began)}. Runtime only (meta.json unchanged); pass it each time.
        morning_gist: (switch, default OFF = False: nothing here runs, no file, no info key; _scratch_mg/BARS.md) True or a dict
        {"cap": 120, "read_cap": 2000}. At the end of every night that ran, the consolidated live cortex reads from the birth
        state the night's non-permanent episodes (strongest first by effective strength until read_cap tokens, then in storage
        order, each as the night replays it) and the declared GIST_WRITE cue, and speaks a gist greedily (<= cap tokens, stops at
        a blank line) into <home>/morning_gist.json, rebuilt from scratch each night. At open (after any restart night) the gist
        is read by the frozen (reader-merged) cortex from the birth state behind GIST_READ: the session and every probe question
        start there (gist_reset; nothing committed). No query, no gate: the same bounded note precedes every turn. Honesty: it IS
        text in context (declared scaffold), a test of an always-present self-written context, not a brain-native carrier.
        Episodes stay deltas from the birth base. Excludes carry_state. Engagement: info["morning_gist"] = {source: gist | birth,
        night, tokens, sha}. Runtime only (meta.json unchanged); pass it each time.
        remind_every_turn: (switch, default OFF = None: nothing here runs, no info key; _scratch_rm/BARS.md) "natural", "oracle"
        or {"mode": "natural", "z": float}. In _speak_turn, after the turn's own recall and reinstatement (unchanged): natural =
        if the turn's own path reinstated nothing, the hippocampus's own HWQ choice (rule D, z0 = "z" or the chooser's Z0; without
        a chooser the shipped competition at the question bars) runs on the heard turn as cue over the non-permanent episodes and
        a pick is reinstated into the speaking state at the default gain (no use update, no RNG, the adapter setting the turn's
        own); on every user turn, '?' or not, lived or probed. oracle (eval-only) = when remind_gold holds this cue, the gold
        episodes (stored texts containing a gold telling; the C2 patch's set) are reinstated into the pre-recall state instead of
        the turn's own pick; any cue without gold = the switch-off turn. Not a query and not text: the brain's own episodic state,
        but still a per-turn similarity selection (the RAG boundary in the bars). remind_gold: (eval-only, default None) {cue
        text: [telling texts]}, the harness's gold for the UU probe pass; natural mode only records whether its pick is gold.
        Engagement: info["remind"] = {mode, fired, source, idx, z, score, n_cand, natural_idx, text, gold, gold_idx}. Runtime only.
        dream_nights: (switch, default OFF = None: nothing here runs, no file, no meta key, no info key; brain/dream_nights.py,
        brain/research/2026-12-26-dream-nights-v2-design.md) "rebuild": every night runs the dream night INSTEAD of the episode
        replay: the frozen (reader-merged) cortex, adapters off, reads the self episodes + tonight's new tellings (each with
        its top-2 hippocampal neighbours, C1 layout, 1024-token cap) once; it dreams user turns (G1: 8 per new telling after
        a neighbour exchange and the telling; G2: 64 spontaneous SIRH dreams; first night also 8 per permanent episode) and
        answers each with the speak sampler from that context; the top-64 targets go to <home>/dream_bank.jsonl (night-only,
        strength-weighted, superseded items deleted, cap 6000). Then the adapters are re-initialised (A from
        Generator(sleep_seed + night), B = 0) and trained for the size steps on KL(teacher || student) over the reply
        positions with NO context, plus the ORDINARY keep KL; norm cap 1.5 x the night-1 norm (counted). Awake: unchanged,
        the bank is never read (counted: info["dream_nights"] = {bank_reads_awake}). Record: <home>/dream_night<N>.json and
        self.last_dream_record; meta["dream_nights"] = {night1_norm, cap_fires, nights, reader}. Refuses the other night
        levers (DN_CLASH) and a home whose dream nights ran on another reader; a home with dream nights refuses an OFF night.
        self_homeostat: (switch, default OFF = None: hear() is byte-identical to before; the identity homeostat, round 3 B1-IDH,
        _scratch_rp/DESIGN.md) None / False = off; True or {"tau": ln 2, "ladder": [0.25, 0.5, 1.0], "commit_gate": True} = on.
        The self read s(S) is the mean per-token NLL of each permanent self episode's stored answer given its stored
        question, from state S with that episode reinstated at GAIN (a clone; nothing committed). The set point s* = s(base)
        is read once. On a heard turn the drift d = s(state after hearing) - s* is read before speaking; if d > tau the
        carried state gets sum_P g*GAIN*delta_P for the smallest g on the ladder that brings d back to <= tau (none:
        g = last rung, "unresolved"), speaks from it and keeps it. Commit gate: a reply whose commit would raise d by
        more than tau over the heard turn's is committed with its matrix write at gain 0. No text, no word lists.
        info["self_homeostat"] = {d_pre, d_post, fired, g, unresolved, gated, ...}, also appended to self_homeostat_log.
        Excludes own_decay.
        inner_recollection: (switch; default = THE DEFAULT STACK below since 12-18; None / False = OFF: hear()
        byte-identical to the pre-flip default; meta.json carries no key) IR, #1 Inner
        recollection (declared scaffold, SCAFFOLDS.md; brain/research/2026-12-17-voice-wall-research-round.md, Step 0
        brain/experiments/voice_ir_step0.py: g=1.0 passed S1-S4 alone). {"gain": g} or a bare g; optional "turns":
        "all" (default, every heard turn) | "questions" (a turn ending "?"); optional "speaker": "carried" (default) |
        "fresh". On a heard turn: PASS 1 = the turn exactly as with the switch off (native recall, hippocampus as
        configured, slept synapses as configured, the same RNG) spoken silently: the DRAFT. Nothing of pass 1 is committed:
        no state advanced, no episode stored, no reply history, the reply-monitor record and carry counts put back, and
        the global RNG put back to where pass 1 started (so pass 2 draws the numbers a single-pass turn would). The
        pass-1 fetch keeps its use update (it is this turn's one hippocampal fetch, as with the switch off; none under
        FREEZE_USE). PASS-2 READ: the frozen cortex (raw_cortex, slept synapses off) reads "<draft>\n\n" (no speaker label;
        the host never edits the draft) from the birth state; the matrix-state change (Hippocampus.store's read, fp16 on
        the CPU) is used once, never stored. PASS 2: that change is added at gain g (Cortex.add_delta, the reinstatement
        path) to the speaking state, and the reply is read and spoken with the slept synapses OFF (the frozen speaker); no
        second recall. g = 0 = nothing reinstated (the IR-NONE lesion). Speaking state: "carried" = the carried
        conversation (live chat: the speaker sees the conversation); "fresh" = the birth state with no reply history (a
        recollection-boundary-like event). In the life_weekly frozen probe the state is reset to birth before every
        question, so both equal voice_ir_step0's IR-U@g turn row for row (test_inner_recollection). Then, as every
        turn: the exchange (heard text + spoken reply) is read into the CARRIED state with the slept synapses as
        configured (on), a telling is stored exactly as today, store_answers sees the pass-1 fetch.
        info["inner_recollection"] = {draft, gain, applied, delta_norm, speaker, draft_withheld?} per IR turn (info
        "recalled" / "similarity" / "fetch" are the pass-1 fetch's), also appended to inner_recollection_log.
        Saved in meta.json when set; a reopened home keeps it unless a value is given (False = explicitly off). Not with
        abstain, recollection_boundary, owner_recall, expression_mode or arousal_gain (each changes the pass-1 path or
        reads per-turn state pass 1 would consume). EXPLORE only: --brain-kw '{"inner_recollection": 1.0}'.
        BLEND mode (declared scaffold, SCAFFOLDS.md; round doc 'B*-gated blend Step 0', brain/experiments/
        voice_blend_gated.py PASS at lam 1.0 / g 0.5): {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar",
        "speaker": "carried" | "fresh"[, "bar": b]} (those are the defaults; "bar" default = recollection.BAR_BY_SIZE of
        the cortex size, 1.5B 0.873). Per heard turn: (1) GATE: B* read-only on the heard text (_blend_gate: the probe's
        crm_s0.bstar_read; B* reads the birth base, not the conversation state, so "carried" and "fresh" gate alike; a
        non-question is not read and does not fire); the global RNG is put back after it. (2) NOT FIRED: the turn is
        EXACTLY the switch-off turn (same reply, state, RNG, store; info carries the record). (3) FIRED: PASS 1 = the
        native turn spoken silently = the DRAFT, nothing committed (as IR pass 1: state, reply history, monitor record,
        carry counts and RNG put back; the one fetch's use update kept). PASS 2 = the same speaking state pass 1 spoke
        from (its recall, slept synapses as configured; no second recall) read and spoken by brain/blend.py: per token,
        slept logits + lam * [log p_frozen(birth + the unlabelled draft's read at gain g; heard turn) - log p_frozen(birth;
        heard turn)], through the brain's own sampler, penalties, habituation, carry counts, reply monitor and stop
        rules (the probes' code, shared). "carried" (default, live chat) = pass 1 and 2 speak from the carried
        conversation; "fresh" = both from the birth state with no reply history (the probe geometry; life_weekly's probe
        resets to birth before every question, so there both are voice_blend_gated's GATED@lam/g row for row). Then the
        exchange is committed to the CARRIED state as usual. info["inner_recollection"] = {mode, gate, bar, read, fired,
        j, rho, lam, gain, speaker, draft (None unless fired), applied, and on a fired turn speak_calls, flips / steps
        (tokens where the blend changed the argmax, all speak calls), reply_flips / reply_steps / first_flips (the spoken
        reply's), delta_norm[, draft_withheld]} on every heard turn, also appended to inner_recollection_log. EXPLORE only:
        --brain-kw '{"inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}'.
        comparator_write: (switch, default OFF = False: hear() calls Hippocampus.store exactly as before, no extra read, no
        RNG draw) r2_hip1, the CA1 comparator write (declared scaffold, SCAFFOLDS.md). On a lived telling the brain's own HWQ
        cell (HwqChooser.choose, the telling as the cue, over stored episodes that are not permanent, silent or source
        "self") reactivates its best neighbour j if the robust z >= Z0 (rule D's fire test, no new constant); the telling
        and the reply are then encoded over base + GAIN * delta_j (Hippocampus.store encode_over), so only what the
        neighbour does not already predict is written. Key, routing and HWQ reads unchanged. Needs recall_choice
        (resolved). Engagement: info["comparator"] = {idx, z, old_text, norm_ratio} (None idx = no reactivation),
        comparator_log. Runtime only (not saved in meta.json). EXPLORE: --brain-kw '{"comparator_write": true}'.
        recall_seq_k: (switch, default None = OFF: the recalled episode is reinstated alone, no ranking is kept, no 'seq'
        info key, byte-identical) r2_math1, SEQ-k (declared scaffold, SCAFFOLDS.md). When the recalled episode (chosen, or
        the shipped fallback after an abstain) is LIVED, the k-1 best-scoring OTHER lived candidates of the same HWQ decide()
        call join it; the set is reinstated in stored order (newest last), and between members the frozen birth cortex
        reads the turn separator "\\n\\n" (brain/seq_reinstate.py). k=1 is exactly today's reinstatement. Needs
        recall_choice 'hwq_led'. Engagement: info["seq"] = {members, z, why, seps}, seq_log. Runtime only. EXPLORE:
        --brain-kw '{"recall_seq_k": 3}'.
        recall_choice: (switch; default = THE DEFAULT STACK below since 12-18; None = OFF: hear(), Hippocampus.recall and
        the saved home are byte-identical to
        before; no recall_stats.pt is read or written) the hippocampal episode choice of rbench's bench winner S1_HWQ +
        rule D (z0 2.0, kap 1.0), with statistics the brain keeps online (brain/recall_choice.py;
        brain/research/2026-12-17-next-step-decision.md, last section). After every heard turn's reply, the turn is read
        (residual after block 8, adapters off, from the birth base) into a running heard-stream mean and, for a question
        turn ('?' ending), into a per-text cue history; both are saved in <home>/recall_stats.pt (a home without the file
        bootstraps them from its stored lived episodes, HwqChooser.bootstrap; a LIVED home without it also warns and marks
        the records stats_missing). On a question cue inside
        hear()'s own speaking turn (not the night's dream recall), Hippocampus.recall's choice is the HWQ choice (the
        shipped use update on a fetch); a rule-D abstention runs the shipped recall ("hwq") or keeps only a permanent
        (self-knowledge) shipped winner, else recalls nothing ("hwq_abs"). Non-question turns and everything after the
        choice (reinstatement, gain) are the shipped path. info["recall_choice"] = the last question-cue record of the
        turn ({chosen, z, abstained, took, score, near, ...}) or None; info["recall_choice_ms"] = {observe, choose,
        reads} milliseconds. The birth inquiry lesson is rewound from the statistics. Not saved in meta: pass it each
        time. EXPLORE: --brain-kw '{"recall_choice": "hwq"}'. "hwq_led" (hippocampus-led speech, brain/recall_choice.py):
        the choice runs over ALL episodes (permanent included); a permanent winner is recalled with the slept adapters on,
        a lived winner is recalled and THAT reply (with the blend: its draft too) is spoken with the slept adapters off
        (consolidated_on False inside _say only), an abstention runs the shipped recall; the record adds took
        (permanent / lived / abstain) and adapters_on, plus n_near_lived and superseded (recall_choice.supersession;
        read by recall_sup_gain, see there).
        THE DEFAULT STACK (flipped 2026-12-18, CONFIRM 4 PASS, brain/research/2026-12-18-hledg-confirm4-prereg.md):
        recall_choice, recall_led_gain and inner_recollection default to DEFAULT (the sentinel), which resolves here
        (resolve_default_stack) to DEFAULT_STACK = recall_choice 'hwq_led', recall_led_gain 0.5 and the B*-gated blend
        {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}. Precedence per part: an explicit value wins (None /
        False = off, exactly as before; explicit clashes still raise); else, for inner_recollection, the home's saved
        meta.json value (the pre-flip restore); else the default stack. The stack is one unit: the defaulted parts resolve
        OFF (None) when a given or restored part differs from the stack, when a clashing switch (STACK_CLASH_KW: abstain,
        recollection_boundary, owner_recall, expression_mode, arousal_gain) is given, or when the cortex size has no
        row (DEFAULT_STACK_SIZES: 1.5b only, the CONFIRM 4 model; the 0.1B DEFAULT_MODEL, 0.4B, 2.9B and a sizeless
        stub resolve OFF, see DEFAULT_STACK_SIZES for why). self.default_stack = {"on", "reason", "defaulted",
        "values"} records the outcome. abstain / know_rule set on the attribute after construction turn the
        defaulted parts off at the next turn (recorded) instead of raising. Explicit OFF for all three: STACK_OFF. A
        defaulted blend is not written to meta.json (a reopen resolves the default again); a given one is, as before."""
        self.home = home
        given_stack = {"recall_choice": recall_choice, "recall_led_gain": recall_led_gain,
                       "inner_recollection": inner_recollection}
        if any(v is DEFAULT for v in given_stack.values()):
            try:   # the cortex size the default stack is resolved for (the same model the cortex below is built from)
                size_ = model_size(getattr(cortex, "model_name", None) if cortex is not None
                                   else resolve_model(cortex_model))
            except Exception:
                size_ = None
            saved_ir = None
            if inner_recollection is DEFAULT and os.path.exists(os.path.join(home, "meta.json")):
                try:
                    with open(os.path.join(home, "meta.json")) as fh:
                        saved_ir = json.load(fh).get("inner_recollection")
                except (OSError, ValueError):
                    saved_ir = None
            clash_kw = {"abstain": bool(abstain), "recollection_boundary": recollection_boundary is not None,
                        "owner_recall": owner_recall is not None, "expression_mode": expression_mode is not None,
                        "arousal_gain": arousal_gain is not None}
            vals, self.default_stack = resolve_default_stack(given_stack, clash_kw, size_, saved_ir)
            recall_choice, recall_led_gain = vals["recall_choice"], vals["recall_led_gain"]
            if inner_recollection is DEFAULT:   # the stack's blend, or None: load() restores a saved value as before
                inner_recollection = vals["inner_recollection"] if self.default_stack["on"] \
                    and "inner_recollection" in self.default_stack["defaulted"] else None
            self.default_stack["values"] = {"recall_choice": recall_choice, "recall_led_gain": recall_led_gain,
                                            "inner_recollection": vals["inner_recollection"]}
        else:
            self.default_stack = {"on": False, "reason": "not defaulted: all three given", "defaulted": [],
                                  "values": dict(given_stack)}
        if recall_choice is not None:
            from brain import recall_choice as _rcm
            if recall_choice not in _rcm.MODES:
                raise ValueError(f"recall_choice must be None or one of {_rcm.MODES}, not {recall_choice!r}")
        self.recall_choice = recall_choice
        # recall_led_gain (switch, default None = hwq_led speaks lived-winner replies with the slept adapters fully OFF,
        # byte-identical): a float g in (0, 1) instead speaks them with every slept low-rank term scaled by g (the
        # expression-gain path, _cmix_expr), keeping part of the brain's own consolidated voice. Only with 'hwq_led'.
        if recall_led_gain is not None:
            if recall_choice != "hwq_led":
                raise ValueError("recall_led_gain needs recall_choice='hwq_led'")
            if expression_mode is not None:
                raise ValueError("recall_led_gain and expression_mode both set the expression gain; use one")
            if not 0.0 < float(recall_led_gain) < 1.0:
                raise ValueError("recall_led_gain must be in (0, 1)")
        self.recall_led_gain = recall_led_gain
        # recall_sup_gain (switch, default None = byte-identical; EXPLORE 2026-12-19): the supersession signal. When rule
        # D's near-tie set holds >= 2 LIVED episodes and the lived winner is the newest of them (HwqChooser.last
        # superseded, brain/recall_choice.py supersession), the brain trusts the new telling over the consolidated
        # (older) prior: that reply (with the blend: its pass 2 too) is spoken at expression gain recall_sup_gain
        # instead of recall_led_gain. Every other turn is as before. Needs recall_choice='hwq_led' and recall_led_gain.
        if recall_sup_gain is not None:
            if recall_choice != "hwq_led" or recall_led_gain is None:
                raise ValueError("recall_sup_gain needs recall_choice='hwq_led' and recall_led_gain")
            if not 0.0 < float(recall_sup_gain) < 1.0:
                raise ValueError("recall_sup_gain must be in (0, 1)")
        self.recall_sup_gain = recall_sup_gain
        # recall_assembly_tie (switch, default False = byte-identical; brain/assembly_tie.py, the corrected-facts round
        # section 5, design 2; CONFIRM prereg brain/research/2026-12-19-asm-confirm-prereg.md): on a rule-D abstention
        # whose near set G is exactly two LIVED episodes that the store links (mutual nearest neighbours under the
        # store's own trace-to-trace completion, pair robust z >= Z0 = 2.0), the newest of G wins and is spoken as any
        # lived winner (hwq_led: at recall_led_gain, the blend as configured). The pair table is built at the end of each
        # night from the store and kept in the recall statistics (recall_stats.pt); with none, or a store changed since
        # the night, it is built lazily (recorded). The chooser record gains 'asm' (fired, G, pair z, mutual_nn,
        # winner, table). Needs recall_choice 'hwq' or 'hwq_led' (resolved, the default stack included); otherwise the
        # switch is OFF and self.assembly_tie records why (no raise: a both-off null arm keeps its kwargs).
        if not isinstance(recall_assembly_tie, bool):
            raise ValueError(f"recall_assembly_tie must be True or False, not {recall_assembly_tie!r}")
        self.recall_assembly_tie = recall_assembly_tie
        self.assembly_tie = None   # the switch's record (None = switch not given)
        if recall_assembly_tie:
            ok_ = recall_choice in ("hwq", "hwq_led")
            self.assembly_tie = {"on": ok_, "reason": None if ok_ else
                                 f"needs recall_choice 'hwq' or 'hwq_led' (resolved: {recall_choice!r})",
                                 "nights_built": 0, "night": None}
        # recall_schema (SRC, switch, default None = byte-identical: no link pass, no key in recall_stats.pt, HwqChooser.choose
        # unchanged; brain/recall_schema.py, _scratch_mn/R2_DESIGN.md + R2_SRC.md): each night links every lived episode to the
        # lived episodes it mutually retrieves (the store's own trace-to-trace completion, robust z >= Z0); on a question turn whose
        # stage-1 choice (today's, unchanged) fires on an episode that has links, the schema's mean is subtracted from the cue and the
        # candidates and rule D's newest-near-tie runs again inside the schema. Needs recall_choice 'hwq' / 'hwq_led' (resolved);
        # otherwise OFF and self.recall_schema_info records why. Record: chooser.last['schema'], last_schema_record (the night's).
        if recall_schema not in (None, True, False):
            raise ValueError(f"recall_schema must be None or True, not {recall_schema!r}")
        self.recall_schema = recall_schema or None
        self.recall_schema_info = None   # the switch's record (None = switch not given)
        self.last_schema_record = None
        if recall_schema:
            ok_s = recall_choice in ("hwq", "hwq_led")
            self.recall_schema_info = {"on": ok_s, "reason": None if ok_s else
                                       f"needs recall_choice 'hwq' or 'hwq_led' (resolved: {recall_choice!r})", "nights_built": 0}
        # sleep_assembly_replay (switch, default None = byte-identical; brain/research/2026-12-20-asm-test3u-prereg.md
        # RESULT, the night-side follow-up): at the START of each night the store's assembly pair table is built from the
        # brain's own recall statistics (assembly_tie.store_table: mutual-NN lived pairs, pair z >= Z0, the same table
        # night_build keeps), and the NEWER member (created time) of every assembly gets K extra replay passes that night:
        # its replay weight is x (1 + K) in the night's fixed step budget (the oracle REPLAY dosage: new telling x3 =
        # K 2, brain/experiments/update_oracle_night.py REPLAY_BOOST; the older member is NOT silenced, since a sibling pair
        # holds two true facts). A REPLAY PRIORITY only: nothing spoken changes directly. Needs the HwqChooser
        # (recall_choice 'hwq' / 'hwq_led', the default stack included); without it the night records why and replays as
        # OFF. Works with or without recall_assembly_tie. The night's record: self.last_assembly_replay_record.
        if sleep_assembly_replay is not None and (isinstance(sleep_assembly_replay, bool)
                                                  or not isinstance(sleep_assembly_replay, int)
                                                  or sleep_assembly_replay < 1):
            raise ValueError(f"sleep_assembly_replay must be None or an int >= 1, not {sleep_assembly_replay!r}")
        self.sleep_assembly_replay = sleep_assembly_replay
        # sleep_write_stream (switch, default None = Brain.sleep and _say byte-identical, no mask built; HSW, brain/research/
        # 2026-12-24-hsw-heard-stream-write.md). "heard": the night's slept low-rank terms act only on the heard prefix of
        # each replayed episode (tokens before a split u drawn from its own RNG fork, seed sleep_seed + sleeps +
        # HSW_SEED_OFFSET), the loss is taken on the frozen suffix only (adapters off there, state carried), so the adapters
        # learn only through the state the listening pass writes. Wake: the heard turn is read with the slept terms on
        # (heard_gain), the reply frame and the reply are produced with them off (efference: the brain's own motor span).
        # Not saved: pass it each time. Not with expression_mode, arousal_gain, sleep_rule or any other night variant.
        if sleep_write_stream not in (None, "heard"):
            raise ValueError(f"sleep_write_stream must be None or 'heard', not {sleep_write_stream!r}")
        if sleep_write_stream is None and (sleep_split != "uniform" or heard_gain != 1.0):
            raise ValueError("sleep_split / heard_gain need sleep_write_stream")
        if sleep_split != "uniform":
            raise ValueError(f"sleep_split must be 'uniform', not {sleep_split!r}")
        self.sleep_write_stream, self.sleep_split, self.heard_gain = sleep_write_stream, sleep_split, float(heard_gain)
        self.last_write_stream_record = None
        self.hsw_wake = {"replies": 0}   # wake engagement counter (only with the switch on)
        if sleep_write_stream is not None:
            clash = {"expression_mode": expression_mode, "arousal_gain": arousal_gain, "sleep_rule": sleep_rule,
                     "synapse_blocks": synapse_blocks, "sleep_route": sleep_route, "reply_hold": reply_hold,
                     "sleep_frame_bind": sleep_frame_bind, "uncoupled": uncoupled, "sleep_hold": sleep_hold,
                     "sleep_basin_homeostasis": sleep_basin_homeostasis, "sleep_assembly_replay": sleep_assembly_replay,
                     "slept_gate": slept_gate}
            on_ = [k for k, v in clash.items() if v is not None and v is not False]
            if on_:
                raise ValueError(f"sleep_write_stream is a separate night: not with {on_}")
        self.last_assembly_replay_record = None   # the last night's record (switch on only)
        # sleep_rule (switch, default None = Brain.sleep byte-identical: the gradient replay of brain/sleep.py). "kv" = the
        # write-layer EXPLORE (brain/research/2026-12-22-write-layer-explore-plan.md): the night does NOT run the gradient
        # replay; it writes the channel-mix VALUE path of the layers in sleep_rule_kw["layers"] (the plastic layer on the
        # frozen cortex) with the forward-only key-value rule of brain/experiments/kv_write.py (kv_night: surprise targets
        # in heard turns, keys = the hidden activity before them, values = a forward-only mixture of the cortex's own
        # in-context residual differences, one closed-form decorrelated outer-product write; no backward pass, its
        # backprop instrument off). Every night rewrites those layers from ALL replayed episodes (the store replays every
        # episode each night), so the layer holds the whole lived store, never a stack of nights. The other adapters stay
        # at B = 0. sleep_rule_kw: kv_night's knobs (KV_RULE_KEYS; "layers" required). Not saved in the home: pass it
        # each time. The night's record: self.last_write_record and <home>/kv_write_night<N>.json. Not with any other
        # sleep-side lever (each changes the gradient night this rule replaces).
        if sleep_rule not in (None, "kv"):
            raise ValueError(f"sleep_rule must be None or 'kv', not {sleep_rule!r}")
        if sleep_rule is None and sleep_rule_kw is not None:
            raise ValueError("sleep_rule_kw needs sleep_rule")
        self.sleep_rule, self.sleep_rule_kw = sleep_rule, None
        self.last_write_record = None   # the last night's write record (switch on only)
        if sleep_rule is not None:
            kw_ = dict(sleep_rule_kw or {})
            bad = sorted(set(kw_) - set(KV_RULE_KEYS))
            if bad or "layers" not in kw_:
                raise ValueError(f"sleep_rule_kw: unknown keys {bad} or no 'layers' (keys: {KV_RULE_KEYS})")
            kw_["layers"] = sorted(int(x) for x in kw_["layers"])
            if not kw_["layers"] or len(set(kw_["layers"])) != len(kw_["layers"]):
                raise ValueError(f"sleep_rule_kw['layers'] must be distinct layer indices, not {sleep_rule_kw['layers']!r}")
            if kw_.get("value", "search") not in ("search", "context"):
                raise ValueError("sleep_rule_kw['value'] must be 'search' or 'context' (the backprop value is not a sleep rule)")
            clash = {"synapse_blocks": synapse_blocks, "sleep_route": sleep_route, "reply_hold": reply_hold,
                     "sleep_frame_bind": sleep_frame_bind, "uncoupled": uncoupled, "sleep_hold": sleep_hold,
                     "slept_gate": slept_gate, "replay_priority": replay_priority, "replay_release": replay_release,
                     "sleep_downscale": sleep_downscale, "sleep_trace": sleep_trace, "block_recog": block_recog,
                     "sleep_basin_homeostasis": sleep_basin_homeostasis, "sleep_assembly_replay": sleep_assembly_replay,
                     "near_miss": near_miss or None, "sleep_rehearse": sleep_rehearse or None}
            on = sorted(k for k, v in clash.items() if v is not None)
            if on:
                raise ValueError(f"sleep_rule is a separate night: not with {on}")
            self.sleep_rule_kw = kw_
        self._rc = None   # the HwqChooser (switch on only), built with the hippocampus below
        self.inner_recollection = _check_inner_recollection(inner_recollection)
        self._ir_arg = inner_recollection   # None = what the home stored; False = off even if stored
        self.inner_recollection_log = []    # one record per IR turn while the switch is on
        self.self_homeostat = _check_self_homeostat(self_homeostat)
        self.self_homeostat_log = []        # one record per heard turn while the switch is on
        self._idh_sstar = None              # the set point s(base), read once on the first on-turn
        self.expression_mode = expression_mode
        self.supersede = self._supersede_arg = _check_supersede(supersede)
        self.supersede_log = []   # one record per lived telling store while supersede is on
        self.corefer_supersede = self._corefer_arg = _check_corefer(corefer_supersede)
        self.corefer_log = []     # one record per lived telling store while corefer_supersede is on
        if act_read not in (None, "cae", "cae2", "cae3"):
            raise ValueError(f"act_read must be None, 'cae', 'cae2' or 'cae3', not {act_read!r}")
        # act_read: (switch, default None = OFF: _turn_q / _turn_tell return exactly text.endswith('?') / _is_telling(text),
        # no extra read, no 'act' info key, byte-identical) "cae" = the cortical act expectation (brain/act_read.py,
        # _scratch_sa/DESIGN.md): the raw cortex's own expectation of how each clause closes decides ask vs tell; an
        # abstain falls back to the host rule; "cae2" = a typed trailing '?' stays ASK, else s* >= THETA2 (one dev-calibrated
        # threshold, no abstain, no host fallback; brain/research/2026-12-24-cae2.md); "cae3" = cae2, and on a turn cae2 reads TELL a second read r3 (1 - the reply-start mass on the cortex's own acknowledgement tokens, brain/act_ack.json) >= THETA3 is ASK. Engagement: info["act"] per heard turn, act_log. Runtime only (not saved).
        self.telling_prefix_fix = bool(telling_prefix_fix)
        self.act_read = act_read
        self.act_log = []
        self._act_cache = {}
        self._act_reader = None
        self.comparator_write = bool(comparator_write)
        self.comparator_log = []   # one record per lived telling store while comparator_write is on
        if self.comparator_write and recall_choice not in ("hwq", "hwq_led"):
            raise ValueError(f"comparator_write needs recall_choice 'hwq' or 'hwq_led' (resolved: {recall_choice!r})")
        if recall_seq_k is not None and (isinstance(recall_seq_k, bool) or not isinstance(recall_seq_k, int)
                                         or recall_seq_k < 1):
            raise ValueError(f"recall_seq_k must be None or an int >= 1, not {recall_seq_k!r}")
        if recall_seq_k is not None and recall_choice != "hwq_led":
            raise ValueError(f"recall_seq_k needs recall_choice='hwq_led' (resolved: {recall_choice!r})")
        self.recall_seq_k = recall_seq_k
        if recall_onset not in (None, False, True):
            raise ValueError(f"recall_onset must be None or a bool, not {recall_onset!r}")
        if recall_onset:
            clash = [k for k, v in (("recall_seq_k", recall_seq_k), ("remind_every_turn", remind_every_turn),
                                    ("habit_mismatch", habit_mismatch)) if v not in (None, False)]
            if clash:
                raise ValueError(f"recall_onset is not with {clash}")
        self.recall_onset = True if recall_onset else None
        self.seq_log = []   # one record per SEQ-composed question turn while recall_seq_k is on
        self.reply_mismatch = _check_reply_mismatch(reply_mismatch)
        self.reply_mismatch_log = []   # one record per checked question turn while reply_mismatch is on
        from brain import habit_mouth as _hm
        self.habit_mismatch = _hm.check(habit_mismatch)
        self.habit_log = []            # one record per habit-spoken question turn while habit_mismatch is on
        if self.habit_mismatch is not None and (recall_choice != "hwq_led" or recall_led_gain is None):
            raise ValueError("habit_mismatch needs recall_choice='hwq_led' and recall_led_gain")
        if self.corefer_supersede is not None:
            if self.supersede is not None:
                raise ValueError("corefer_supersede is not with supersede (two supersession rules)")
            if recall_choice not in ("hwq", "hwq_led"):
                raise ValueError(f"corefer_supersede needs recall_choice 'hwq' or 'hwq_led' (resolved: {recall_choice!r})")
        if expression_window not in ("turn", "reply"):
            raise ValueError(f"expression_window must be 'turn' or 'reply', not {expression_window!r}")
        if expression_window == "reply" and expression_mode is None:
            raise ValueError("expression_window='reply' needs expression_mode (with the mode unset there is no gain)")
        self.expression_window = expression_window
        self._erm = None   # the night's dream calibration (mode on only)
        if expression_mode is not None:
            from brain import erm as _erm
            self._erm_kind, self._erm_const = _erm.parse_mode(expression_mode)
            if recollection_boundary == "selfmon":
                raise ValueError("expression_mode with recollection_boundary='selfmon': that path speaks the draft twice "
                                 "and bypasses the gain site (design section 6)")
            if sleep_route is not None:
                raise ValueError("expression_mode with sleep_route: the CDS deposit path (A_d B_d) is not scaled by the "
                                 "gain, so part of the slept store would stay open")
            if (self._erm_kind in _erm.SHUF_KINDS) != (expression_shuf_from is not None):
                raise ValueError("expression_shuf_from (the erm_r gains, or for hilshuf / hilfix the licence flags, of the "
                                 "same conversation) is given with expression_mode='shuf', 'hilshuf:...' or 'hilfix:...' "
                                 "and only then")
            if self._erm_kind in _erm.HIL_KINDS and abstain:
                raise ValueError("expression_mode hil / hilshuf / hilfix / hilsb with abstain: the recollection path reads "
                                 "B* only on known turns, HIL on every heard question (2026-12-13-hil-0b-prereg.md A1)")
            self._erm_shuf_src = None if expression_shuf_from is None else [float(x) for x in expression_shuf_from]
            self._erm_shuf = None
            self._erm_turn = 0
            self._hil_bar = None   # hil / hilshuf / hilsb: B*'s size bar (recollection.BAR_BY_SIZE), set with the cortex
            self._sb_consts = None   # hilsb: (SB_SIM, SB_RHO) (recollection.SB_BY_SIZE), set with the cortex
        elif expression_shuf_from is not None:
            raise ValueError("expression_shuf_from needs expression_mode='shuf', 'hilshuf:...' or 'hilfix:...'")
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
        # sleep_dream_renorm (DCR, switch, default None = Brain.sleep byte-identical: no dream sampling, no extra RNG draw,
        # no SVD; brain/dream_renorm.py, _scratch_mn/JUDGE.md eng-1): kappa > 0 (1.0 pre-registered). After replay each night
        # the plastic cortex dreams its own Assistant turns after stored lived lines; per SVD component of every adapter
        # (A B) a drift tag (first-order KL removal effect on the dreams) is set against a recall tag (first-order NLL
        # removal effect on the engram tokens of the stored episodes); sigma_i /= 1 + kappa max(d,0)/(max(r,0)+eps).
        # Saved in meta.json; a home that slept without it refuses it (like keep_bank).
        if sleep_dream_renorm is not None and (isinstance(sleep_dream_renorm, bool)
                                               or not isinstance(sleep_dream_renorm, (int, float))
                                               or not sleep_dream_renorm > 0):
            raise ValueError(f"sleep_dream_renorm must be None or a number > 0, not {sleep_dream_renorm!r}")
        if sleep_dream_renorm is not None and (self.sleep_downscale is not None or synapse_blocks is not None
                                               or sleep_rule is not None):
            raise ValueError("sleep_dream_renorm is a separate night condition: not with sleep_downscale, synapse_blocks "
                             "or sleep_rule")
        self.sleep_dream_renorm = self._dream_renorm_arg = None if sleep_dream_renorm is None else float(sleep_dream_renorm)
        self.last_dream_renorm_record = None
        # sleep_habit_contract (XCR, switch, default None = Brain.sleep byte-identical: one replay call, no partition, no snapshot;
        # brain/habit_contract.py, _scratch_mn/R2_DESIGN.md). True: the night's steps run as 3 sequential cycles, each replaying a
        # disjoint seeded third of the non-permanent episodes (permanent texts and sleep_extra in every cycle); per (layer, proj) the
        # change of A B over each cycle is read, the part that all cycles write alike (consistency rho~, measured) is contracted out
        # of B on its top-rank output singular vectors. Record: last_habit_contract_record and <home>/habit_contract_night<N>.json.
        # Not saved: pass it each time. Not with another night variant.
        if sleep_habit_contract not in (None, True):
            raise ValueError(f"sleep_habit_contract must be None or True, not {sleep_habit_contract!r}")
        self.sleep_habit_contract = sleep_habit_contract
        self.last_habit_contract_record = None
        if sleep_habit_contract:
            clash = {"expression_mode": expression_mode, "arousal_gain": arousal_gain, "sleep_rule": sleep_rule,
                     "synapse_blocks": synapse_blocks, "sleep_route": sleep_route, "reply_hold": reply_hold,
                     "sleep_frame_bind": sleep_frame_bind, "uncoupled": uncoupled, "sleep_hold": sleep_hold,
                     "sleep_basin_homeostasis": sleep_basin_homeostasis, "sleep_assembly_replay": sleep_assembly_replay,
                     "slept_gate": slept_gate, "sleep_write_stream": sleep_write_stream, "sleep_dream_renorm": sleep_dream_renorm,
                     "sleep_downscale": self.sleep_downscale}
            on_ = [k for k, v in clash.items() if v is not None and v is not False]
            if on_:
                raise ValueError(f"sleep_habit_contract is a separate night: not with {on_}")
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
        if synapse_blocks is not None and self.sleep_downscale is not None:
            raise ValueError("synapse_blocks and sleep_downscale are separate conditions: the budget reads only the "
                             "trainable adapters, so frozen blocks would escape it")
        if sleep_route not in SLEEP_ROUTES and not (_ALLOW_TEST_ROUTES and sleep_route in TEST_SLEEP_ROUTES):
            raise ValueError(f"sleep_route must be None or 'deposit', not {sleep_route!r}")
        self.sleep_route = self._sleep_route_arg = sleep_route
        self.deposit_rank = int(deposit_rank)
        self.last_deposit_record = None   # the last night's CDS attachment map (only with sleep_route on)
        if sleep_route is not None:
            if self.deposit_rank < 1:
                raise ValueError(f"deposit_rank must be >= 1, not {deposit_rank!r}")
            self._check_route_clash(synapse_blocks=synapse_blocks, reply_hold=reply_hold,
                                    sleep_frame_bind=sleep_frame_bind, uncoupled=uncoupled, sleep_hold=sleep_hold)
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
        if sleep_basin_homeostasis not in (None, "meter"):
            raise ValueError(f"sleep_basin_homeostasis must be None or 'meter', not {sleep_basin_homeostasis!r}")
        if sleep_basin_homeostasis is not None and (uncoupled is not None or sleep_frame_bind is not None):
            raise ValueError("sleep_basin_homeostasis: not with uncoupled or sleep_frame_bind (their records read the "
                             "trace steps)")
        self.sleep_basin_homeostasis = sleep_basin_homeostasis
        self.last_basin_record = None
        if slept_gate is not None and slept_gate not in SLEPT_GATE_MODES:
            raise ValueError(f"slept_gate must be None or one of {SLEPT_GATE_MODES}, not {slept_gate!r}")
        if slept_gate is not None:
            clash = {"synapse_blocks": synapse_blocks is not None, "sleep_route": sleep_route is not None,
                     "expression_mode": expression_mode is not None, "reply_hold": reply_hold is not None,
                     "near_miss": bool(near_miss), "sleep_rehearse": bool(sleep_rehearse),
                     "sleep_hold": sleep_hold is not None, "uncoupled": uncoupled is not None,
                     "sleep_frame_bind": sleep_frame_bind is not None, "replay_release": replay_release is not None,
                     "sleep_downscale": sleep_downscale is not None,
                     "sleep_basin_homeostasis": sleep_basin_homeostasis is not None}
            if any(clash.values()):
                raise ValueError(f"slept_gate is a separate condition: not with {[k for k, v in clash.items() if v]}")
        self.slept_gate = slept_gate
        self._lived_turns = []            # ACS-2 day buffer (heard text only; used and saved only with the switch on)
        self.last_slept_gate_record = None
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
        if self.self_homeostat is not None and self.own_decay is not None:
            raise ValueError("self_homeostat excludes own_decay")
        if self.own_decay is not None and (self.own_gain is not None or self.arousal_gain is not None):
            raise ValueError("own_decay excludes own_gain and arousal_gain")
        if own_fatigue is not None:
            if isinstance(own_fatigue, str):
                if own_fatigue not in ("meter", "sham"):
                    raise ValueError(f"own_fatigue: None, 'meter', 'sham' or a float k, not {own_fatigue!r}")
            elif isinstance(own_fatigue, bool) or not own_fatigue >= 0:
                raise ValueError(f"own_fatigue: None, 'meter', 'sham' or a float k >= 0, not {own_fatigue!r}")
            else:
                own_fatigue = float(own_fatigue)
            if self.own_decay is not None or self.own_gain is not None or self.arousal_gain is not None:
                raise ValueError("own_fatigue excludes own_decay, own_gain and arousal_gain")
        self.own_fatigue = own_fatigue
        self._of = None             # own_fatigue: {"E_O", "E_H" (per matrix slot), "a" (the gate for the next turn)}
        self._noown = None          # own_decay: the no-reply track, and the state object it belongs to
        self._noown_of = None
        self.carry_penalty = bool(carry_penalty)
        self.fake_think = bool(fake_think)
        self._asst = "Assistant: <think></think" if self.fake_think else "Assistant:"
        self._occ: dict = {}
        self.monitor_log: list[int] = []   # per turn: drafts withheld
        self._recent_replies: list[str] = []
        self._inquiry_ep = None   # the inquiry lesson: kept OUTSIDE the hippocampus list (only the novelty gate reaches it)
        # CRM Step 0 (brain/research/2026-12-16-crm-step0-prereg.md): the self-belief lesson lived with
        # live_self_belief(outside=True) (kept OUTSIDE the hippocampus list; only the gate link reaches it; not saved), and
        # know_rule "B"'s per-turn B* read (text, skip, j, rho, fire), cleared at the end of hear(). Both None by default.
        self._self_belief_ep = None
        self._bstar_turn = None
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
            if self.inner_recollection is not None:
                self._check_ir_clash()
            self.inquiry = inquiry   # default "auto" (size bar + birth lesson; on at 1.5B); None = off: novelty bar (nats)
            self.inquiry_birth = False   # "auto": the lesson is lived at birth (set below once the size is known)
            self.know_bar = {"hippocampus": self.KNOW_BAR_HIPPOCAMPUS, "cortex": self.KNOW_BAR_CORTEX}
            # Which read-out decides "known" (abstention v2, brain/experiments/abstain_v2.py): "fok" = v1 (hippocampal
            # familiarity, or the cortical cue response with the hippocampus off); "F" = familiarity only, "R" =
            # recollection only, "FR" = both must pass (bars know_bar["fam"], know_bar["rec"]). rec_variant: "max"/"mean".
            # "B" (CRM Step 0, brain/research/2026-12-16-crm-step0-prereg.md) = B*'s fire on a question (Brain._knows_bstar;
            # needs recollection_boundary "plain"); never read unless set.
            self.know_rule = "fok"
            self.rec_variant = "max"
            self.recollect_tokens = 12
            # Below the bar, reinstate the taught "when I have no memory of something" episode (meta["self_belief_unknown"],
            # stored by teach_self_belief) instead of nothing. Default OFF.
            self.reinstate_self_belief = False
            self.sleep_extra = []    # (text, strength) replayed every night beside the episodes; [] = none (method 2)
            # Harness diagnostic hook (never set by Brain; not saved): a function replay_fn -> replay_fn applied to the
            # night's sleep call (brain/experiments/update_oracle_night.py ORACLE arms). None = the night unchanged.
            self.sleep_wrap = None
            self.raw_cortex = cortex or Cortex(model_path=resolve_model(cortex_model), device=device)
            self.cortex_model = getattr(self.raw_cortex, "model_name", None)   # None for a test mock
            self.reader_path, self.reader_info = reader_path, None
            if think_rescue is not None:   # TR (default OFF = None: nothing set, no info key; brain/think_rescue.py)
                from brain import think_rescue as _tr
                self.think_rescue = _tr.check_cfg(think_rescue)
            self.carry_state = bool(carry_state)   # CS (default OFF: no file read or written, no info key)
            self.morning_gist = self._gist_cfg(morning_gist)   # MG (default OFF = None: no file, no info key)
            if self.morning_gist is not None and self.carry_state:
                raise ValueError("morning_gist excludes carry_state")
            self.remind_every_turn = self._remind_cfg(remind_every_turn)   # RM (default OFF = None: no info key)
            if remind_gold is not None and not (isinstance(remind_gold, dict) and all(
                    isinstance(k, str) and isinstance(v, (list, tuple)) for k, v in remind_gold.items())):
                raise ValueError("remind_gold must be None or a dict {cue text: [telling texts]}")
            if remind_gold is not None and self.remind_every_turn is None:
                raise ValueError("remind_gold needs remind_every_turn")
            self.remind_gold = None if remind_gold is None else {k.strip(): [str(t).strip() for t in v]
                                                                 for k, v in remind_gold.items()}
            if dream_nights is not None:   # DN (default OFF = None: nothing set, no info key, no file)
                from brain import dream_nights as _dn
                self.dream_nights = _dn.check_cfg(dream_nights)
                self._dn_check_clash()
            if reader_path is not None or vars(self.raw_cortex).get("reader_merge") is not None \
                    or os.path.exists(os.path.join(home, "meta.json")):
                self._merge_reader(reader_path)   # TU D3-B (default OFF: reader_path None, no merge, no record, no home key)
            self.turn_labels = self._resolve_turn_labels(turn_labels, name)   # default OFF = None: no view
            if self.turn_labels is not None:
                on_ = [k for k, v in {"keep_bank": keep_bank, "sleep_frame_bind": sleep_frame_bind,
                                      "uncoupled": uncoupled, "reply_hold": reply_hold, "think_rescue": think_rescue,
                                      "habit_mismatch": habit_mismatch}.items() if v is not None and v is not False]
                if on_:
                    raise ValueError(f"turn_labels: not with {on_} (they parse the 'User:' tag or stop on it)")
                self.raw_cortex = _tl.view(self.raw_cortex, self.turn_labels)   # after the reader merge: same weights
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
            if expression_mode is not None and self._erm_kind in ("hil", "hilshuf", "hilsb"):   # B*'s size bar; no row
                #                                                     = an error (hilfix reads no B*: its flags are given)
                from brain import recollection
                size = model_size(self.cortex_model) if self.cortex_model else None
                if size not in recollection.BAR_BY_SIZE:
                    raise ValueError(f"expression_mode={expression_mode!r}: no B* bar for cortex size {size!r} "
                                     f"(brain.recollection.BAR_BY_SIZE)")
                self._hil_bar = recollection.BAR_BY_SIZE[size]
                if self._erm_kind == "hilsb":   # SBL's S_all constants per size; no row = an error
                    if size not in recollection.SB_BY_SIZE:
                        raise ValueError(f"expression_mode={expression_mode!r}: no SBL constants for cortex size "
                                         f"{size!r} (brain.recollection.SB_BY_SIZE)")
                    self._sb_consts = tuple(recollection.SB_BY_SIZE[size])
            if self._reply_hold is not None:
                self._reply_hold_bar()   # B*'s bar is fitted per cortex size; no row = an error (unless the test flag)
            if self.owner_recall is not None:   # the owner probe must exist and match this cortex
                from brain import recollection as _rec
                _rec.owner_check(self.raw_cortex)
            if self.inquiry == "auto":   # the size-fitted bar, with the lesson lived at birth; no row = off
                self.inquiry = self.INQUIRY_BAR_BY_SIZE.get(model_size(self.cortex_model) if self.cortex_model else None)
                self.inquiry_birth = self.inquiry is not None
            if self.recall_choice is not None:   # before the hippocampus: _make_hippocampus attaches it
                from brain import recall_choice as _rcm
                self._rc = _rcm.HwqChooser(self.recall_choice, self._rc_plastic, self.raw_cortex.pipe.encode, self._asst,
                                           _rcm.RecallStats.load(home, _rcm.LAYER), _rcm.LAYER)
                self._rc.seq_k = recall_seq_k
                if self.assembly_tie is not None and self.assembly_tie["on"]:   # Brain(recall_assembly_tie)
                    from brain import assembly_tie as _at
                    self._rc.tie = _at.AssemblyTie("asm", use_night=True, keep=1)
                if self.recall_schema_info is not None and self.recall_schema_info["on"]:   # Brain(recall_schema)
                    self._rc.schema = True
                rc_had_stats = os.path.exists(os.path.join(home, _rcm.STATS_FILE))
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
            loaded = self.load()
            if self.carry_state:   # CS: the working state of the last save (else the birth state), before the restart night
                self._carry_load(loaded)
            if loaded and self._rc is not None and not rc_had_stats:
                # BEFORE the restart night: its save() then writes the bootstrapped statistics (bootstrapping after it
                # left an EMPTY recall_stats.pt on disk, so the next open neither loaded nor rebuilt them) and the
                # episodes read are the ones lived, before the night's replay changes their strengths
                self._rc_bootstrap(home)
            if not loaded:
                self._grow_self()
                if self.inquiry_birth:
                    self._live_inquiry_at_birth()
                self.meta["last_sleep"] = clock.now()  # birth is not a lived day: the first night comes at a restart
                if self._rc is not None and not rc_had_stats:
                    self._rc_bootstrap(home)   # a fresh home: no lived episode, nothing is read (empty statistics)
                self.save()
            elif self.sleep_on_restart and self.pending():
                self.sleep()  # restart = a night: consolidate what was lived since the last sleep, once
                self.save()
            if self.expression_mode is not None:
                self._erm_load()
            if self.morning_gist is not None:   # MG: after any restart night (it rebuilds the gist), the morning state
                self._gist_load()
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

    # 2.9b: 1.0 (12-25, _scratch_sc/EMPTY_BARS.md + EMPTY_DIAGNOSIS.md): at 2.9B the unfitted 4.0 put 0.3-0.4 of the first-token
    # mass on EOT / newline after a reinstated identity episode (empty replies). Fit on dev lives + generic probes only.
    # 7.2b has no row (not fitted; a night does not fit the 24 GiB card, _scratch_sc/FEASIBILITY.md).
    GAIN_BY_SIZE = {"1.5b": 0.5, "2.9b": 1.0}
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
        if getattr(self, "_rc", None) is not None:   # Brain(recall_choice): the HWQ choice hook (default None = off)
            h.choice = self._rc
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

    def _comparator_reactivate(self, text: str):
        """r2_hip1: the HWQ cell with the telling as the cue over the stored lived episodes. -> (store kwargs, record)."""
        from brain import recall_choice as _rcm
        eps = self.hippocampus.episodes
        ex = {i for i, e in enumerate(eps) if e.permanent or e.silent or e.source == "self"}
        rec = {"idx": None, "z": None, "old_text": None, "norm_ratio": None}
        if len(ex) < len(eps):
            _, info = self._rc.choose(self.hippocampus, self.base, text, exclude=ex)
            j, z = info.get("argmax"), info.get("z")
            rec["z"] = None if z is None else float(z)
            if j is not None and z is not None and float(z) >= _rcm.Z0:
                rec.update(idx=int(j), old_text=eps[j].text[:160])
                return {"encode_over": (eps[j].delta, self.hippocampus.GAIN)}, rec
        return {}, rec

    # ---- one turn ----
    # ---- the act read (Brain(act_read=...)): ask vs tell for THIS turn ----
    def _act(self, text: str):
        """The cached CAE read of this turn's text (None with the switch off)."""
        if self.act_read is None:
            return None
        text = text.strip()
        rec = self._act_cache.get(text)
        if rec is None:
            if self._act_reader is None:
                from brain.act_read import ActReader
                self._act_reader = ActReader(self.raw_cortex, self.base)
            rec = dict(self._act_reader.read3(text) if self.act_read == "cae3" else
                       self._act_reader.read2(text) if self.act_read == "cae2" else self._act_reader.read(text))
            rec["fell_back"] = rec["decision"] == "abstain"
            self._act_cache[text] = rec
            self.act_log.append({"text_len": len(text), **rec})
        return rec

    def _turn_q(self, text: str) -> bool:
        """Does this turn ask (recall mode)? OFF: the trailing '?'. ON: the cortex's act read; abstain = the old rule."""
        rec = self._act(text)
        if rec is None or rec["decision"] == "abstain":
            return text.endswith("?")
        return rec["decision"] == "ask"

    def _turn_tell(self, text: str) -> bool:
        """Is this turn a telling (store mode)? OFF: _is_telling. ON: the act read; abstain = the old rule.
        Brain(telling_prefix_fix=True) changes the _is_telling rule used here."""
        rec = self._act(text)
        if rec is None or rec["decision"] == "abstain":
            return _is_telling(text, self.telling_prefix_fix)
        return rec["decision"] == "tell"

    def hear(self, text: str):
        """Process one user turn; returns (reply, info). Memory returns as cortical state, never as text."""
        text = text.strip()
        info = {"recalled": None, "similarity": None, "stored": False}
        if self.carry_state:   # CS engagement: the state this reply is spoken from (before the turn)
            info["carry_state"] = self.carry_record()
        if self.morning_gist is not None:   # MG engagement: the gist this day's context starts from
            info["morning_gist"] = self.gist_record()
        if self.act_read is not None:   # engagement record: the read is made once, before anything else
            self._act_cache = {}
            info["act"] = dict(self._act(text))
        if self.think_rescue is not None:   # TR: info["think_rescue"] only on a turn whose reply was empty
            self._tr_log = []
        if self.dream_nights is not None:   # DN engagement (E5): the bank is never read awake
            from brain import dream_nights as _dn
            info["dream_nights"] = {"bank_reads_awake": _dn.READS["awake"]}
        known = True
        if (getattr(self, "default_stack", None) or {}).get("on"):
            self._stack_turn_check()
        self._bstar_turn = None   # know_rule "B": a B* read is cached for THIS turn only
        idh = self._idh_anchor(text, info) if self.self_homeostat is not None else None
        if self._rc is not None:   # Brain(recall_choice): the HWQ choice runs only inside this turn's speaking
            self._rc.last = None
            self._rc.chain = self.corefer_supersede is not None   # r1_math2: resolve to the version-chain head
            self._rc.active = True
            rc_c0 = (self._rc.cost["read_s"], self._rc.cost["choose_s"])
        pre = adapted = None
        if self.own_fatigue is not None:   # speak from the adapted copy; commit from the unadapted pre-turn state
            pre = self.state
            self.state = adapted = self._of_adapt(pre)
        try:
            if self.abstain and not self._turn_tell(text):
                known, sig = self.knows(text)
                info.update(sig, known=known)
            routed = known and self.recollection_boundary is not None and self._turn_q(text) \
                and self.hippocampus.enabled and bool(self.hippocampus.episodes)
            if routed and self.recollection_boundary == "selfmon":
                reply, info, ep, carried = self._selfmon_turn(text, info)
            elif self.inner_recollection is not None and self.inner_recollection.get("mode") == "blend":
                reply, ep, carried = self._blend_turn(text, info)
            elif self.inner_recollection is not None and (self.inner_recollection["turns"] == "all"
                                                          or self._turn_q(text)):
                reply, ep, carried = self._ir_turn(text, info)
            else:
                reply, ep, carried = self._speak_turn(text, info, known, self.recollection_boundary if routed else None)
        finally:
            if self._rc is not None:
                self._rc.active = False
            if adapted is not pre and self.state is adapted:
                self.state = pre
        if adapted is not pre and carried is not None and carried[0] is adapted:   # a recollection-boundary turn
            carried = (pre, carried[1])
        self._bstar_turn = None
        if idh is not None:   # the homeostat's commit gate: a reply that pushes the drift up is said, not believed
            self.state = self._idh_commit(text, reply, carried[0] if carried is not None else self.state, idh, info)
            self._recent_replies = (carried[1] if carried is not None else self._recent_replies) + [reply]
        elif carried is not None:   # back to the carried conversation: the exchange is read in with the slept synapses on
            self.state = self.commit_exchange(text, reply, carried[0])
            self._recent_replies = carried[1] + [reply]
        else:
            self.state = self.commit_exchange(text, reply, self.state)
            self._recent_replies.append(reply)
        if self.own_fatigue is not None:
            info["own_fatigue"] = self._of_measure(text, reply, pre)
        if self.hippocampus.enabled and self._turn_tell(text):
            lived = self.episode_format in ("lived", "lived_key") and reply.strip()
            eo_kw = {}
            if self.comparator_write:   # r2_hip1: reactivate the best neighbour, encode over it
                eo_kw, crec = self._comparator_reactivate(text)
                info["comparator"] = crec
                self.comparator_log.append(crec)
            self.hippocampus.store(self.cortex, self.base, f"{text}\n\nAssistant: {reply.strip()}" if lived else text,
                                   speaker="User", key_text=text if lived and self.episode_format == "lived_key" else None,
                                   contrast=self.speaker_contrast, **eo_kw,
                                   **({} if self.supersede is None else {"supersede": self.supersede}),
                                   **({} if self.corefer_supersede is None else
                                      {"corefer": tuple(self.corefer_supersede[k] for k in ("z0", "q", "boost", "demote"))}))
            info["stored"] = True
            if self.comparator_write:
                info["comparator"]["norm_ratio"] = (self.hippocampus.last_encode_over or {}).get("norm_ratio")
            if self.corefer_supersede is not None:   # r1_math2 engagement record (switch on only)
                info["corefer"] = self.hippocampus.last_corefer
                self.corefer_log.append(self.hippocampus.last_corefer)
            if self.supersede is not None:   # L1 engagement record (switch on only)
                info["supersede"] = self.hippocampus.last_supersede
                self.supersede_log.append(self.hippocampus.last_supersede)
        elif self.store_answers and self.hippocampus.enabled and ep is not None and not ep.permanent \
                and reply.strip() and not _is_copy(reply, [ep.text, text]):
            self.hippocampus.store(self.cortex, self.base, f"{text}\n\nAssistant: {reply.strip()}", speaker="User")
            info["stored"] = "answer"
        if self.slept_gate is not None and not self._turn_tell(text):   # ACS-2 day buffer: the heard text only
            self._lived_turns.append(text)
        if self._rc is not None:   # Brain(recall_choice): the turn is lived; its read joins the online statistics
            info["recall_choice"] = self._rc.last
            obs = self._rc.observe(self.base, text, reply, **({} if self.act_read is None else {"asked": self._turn_q(text)}))   # ms: the update; the choice (its new row reads within)
            info["recall_choice_ms"] = {"observe": round(1e3 * obs, 2),
                                        "choose": round(1e3 * (self._rc.cost["choose_s"] - rc_c0[1]), 2),
                                        "reads": round(1e3 * (self._rc.cost["read_s"] - rc_c0[0]), 2)}
        self.meta["turns"] += 1
        if self.arousal is not None:
            info["arousal"] = self.arousal.readout()
        if self.carry_state:   # CS: what the exchange read into the carried state (the turn's record was taken before speaking)
            n = self._carry_count(text, reply)
            self._carry_tokens += n
            self._carry_since += n
        return reply, info

    def _speak_turn(self, text: str, info: dict, known: bool, route, o=None, keep: dict | None = None):
        """Recall and speak one heard turn WITHOUT committing it: (reply, episode or None, carried or None). route: None
        = today's native recall; else a recollection_boundary value for _recollect. A boundary turn swaps in the birth
        state (self.state / self._recent_replies) and returns the carried pair; hear() commits into it. keep (blend mode
        only; None = unchanged): receives the speaking state and synapse setting handed to _say ("active", "on")."""
        boundary, carried, self_event = False, None, False
        # Brain(recall_choice='hwq_led'): the chooser's record of THIS recall (a new record object) sets who speaks
        led = self._rc if self._rc is not None and self._rc.mode == "hwq_led" else None
        led_pre = led.last if led is not None else None
        gated = self.hippocampus.USE_GATE is not None or self.hippocampus.FREEZE_USE or self.hippocampus.RANK_ON_RAW
        if gated:
            self.hippocampus.last_fetch = None
        if known:
            skip = tuple(i for i, e in enumerate(self.hippocampus.episodes) if e.permanent) \
                if self.recall_skip_permanent else ()
            if route is not None:
                ep, sim, boundary = self._recollect(text, skip, info, mode=route, o=o)
            else:
                if self.owner_recall is not None and self._turn_q(text) and self.hippocampus.enabled \
                        and self.hippocampus.episodes:   # owner-filtered native recall (selection only)
                    from brain import recollection as _rec
                    o_ = float(_rec.owner_score(self.raw_cortex, f"User: {text}"))
                    mine = o_ > 0   # a question about the brain: only its taught identity may answer
                    skip = tuple(sorted(set(skip) | {i for i, e in enumerate(self.hippocampus.episodes)
                                                     if bool(e.permanent) != mine}))
                    info["owner_recall"] = round(o_, 3)
                ep, sim = self.hippocampus.recall(self.cortex, self.base, text, question=self._turn_q(text), exclude=skip,
                                                  **({} if self.act_read is None else {"asks": self._turn_q(text)}))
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
        onset = None   # Brain(recall_onset): (the state without the episode, the episode) for _say; None = as before
        if ep is not None:
            active = self.hippocampus.reinstate(self.cortex, self.state, ep)
            info["recalled"] = ep.text
            if self.recall_seq_k is not None and led is not None and led.last is not None and led.last is not led_pre \
                    and not ep.permanent and led.last.get("seq_ranked") is not None:
                from brain import seq_reinstate as _sq   # r2_math1: the recalled lived episode with its HWQ competitors
                eps_ = self.hippocampus.episodes
                mem = _sq.members(eps_, ep, led.last["seq_ranked"], self.recall_seq_k)
                active = _sq.compose(self.raw_cortex, self.hippocampus, self.state, [eps_[i] for i in mem])
                info["seq"] = led.last["seq"] = {"members": mem, "k": self.recall_seq_k, "z": led.last.get("z"),
                                                 "why": led.last.get("why"), "seps": len(mem) - 1}
                self.seq_log.append(info["seq"])
        elif self.inquiry is not None and self._turn_tell(text) and self.inquiry_episode() is not None and \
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
        if self.remind_every_turn is not None:   # RM (default OFF: not run): every-turn reminding / the oracle (_remind)
            active = self._remind(text, info, ep, active)
        # Below the bar no retrieval is attempted: no reinstatement, and this reply is spoken without the synapses sleep
        # consolidated (they hold what was lived). What it then says is the cortex's own continuation; no reply text
        # exists in the host (a fixed "not known" line read before answering was tried on the fitting set and dropped).
        retrieval = self.cortex.consolidated_on
        erm = self._erm_read(text) if self.expression_mode is not None else None   # full gain, before the switch moves
        on = retrieval and known and not boundary
        if led is not None and led.last is not None and led.last is not led_pre:
            # hippocampus-led speech: a LIVED episode won the choice -> the birth cortex speaks this reply (slept adapters
            # off for _say only; _say restores the setting, also on an exception); a permanent winner or an abstention
            # keeps the configured setting
            if led.last.get("took") == "lived" and ep is not None:
                if self.recall_led_gain is None:
                    on = False
                elif on:   # scaled, not silenced: this reply is read and spoken at the led gain (expression path)
                    g_ = self.recall_led_gain
                    if self.recall_sup_gain is not None:   # a superseding telling speaks at the lower supersession gain
                        sup_ = self._sup_lower(led.last)
                        led.last["sup_applied"] = sup_
                        if sup_:
                            g_ = self.recall_sup_gain
                    erm = {"mode": "hwq_led", "g": float(g_), "R": None, "E": None, "S": None}
                    led.last["led_gain"] = erm["g"]
            led.last["adapters_on"] = bool(on)
        if self.recall_onset:   # default OFF: not run
            if led is not None and led.last is not None and led.last is not led_pre and ep is not None \
                    and led.last.get("took") == "lived":
                onset = (self.state, ep)
            info["recall_onset"] = onset is not None
        onset_kw = {} if onset is None else {"onset": onset}
        if keep is not None:   # blend mode: pass 2 continues this exact speaking state (no second recall)
            keep["active"], keep["on"] = active, on
            if onset is not None:
                keep["onset"] = onset
            keep["state0"] = self.state
            if erm is not None and erm.get("mode") == "hwq_led":   # recall_led_gain: pass 2 speaks at the same gain
                keep["led_erm"] = erm
        if self.habit_mismatch is not None and self._habit_scope(text, led, led_pre, ep, on, erm):
            from brain import habit_mouth as HM
            with HM.HabitMouth(self, text, active, self.state, self.habit_mismatch) as hm:
                reply = self._say_checked(text, info, active, on, erm, ep if keep is None else None)
            if keep is None:   # a blend pass-1 draft is not recorded (pass 2 is)
                self._habit_record(text, info, hm)
            return reply, ep, carried
        return self._say_checked(text, info, active, on, erm, ep if keep is None else None, **onset_kw), ep, carried

    # ---- the identity homeostat (switch, default OFF; Brain(self_homeostat); _scratch_rp/DESIGN.md section 3) ----
    def _idh_self_eps(self):
        return [e for e in self.hippocampus.episodes if e.permanent and "\n\nAssistant: " in e.text]

    @torch.no_grad()
    def _idh_read(self, state) -> float | None:
        """s(S): mean per-token NLL of the stored self answers given their stored questions, each from `state` with that
        episode reinstated at GAIN. A clone read; nothing is committed, no RNG is drawn."""
        eps = self._idh_self_eps()
        if not eps:
            return None
        enc, tot, n = self.raw_cortex.pipe.encode, 0.0, 0
        for e in eps:
            full = e.text
            q, a = full.split("\n\nAssistant: ", 1)
            ids, pre = enc(full), enc(q + "\n\nAssistant:")
            if ids[:len(pre)] != pre:
                continue
            # the frozen pretrained cortex reads (adapters off): a slept LiveCortex has no full-output pass, and a fixed
            # reader keeps the set point s* (read at birth) and every later d on one scale; unslept = the same call
            _, _, nll = self.raw_cortex.read_nll(full, self.hippocampus.reinstate(self.cortex, state, e))
            ans = nll[len(pre) - 1:]
            tot += float(ans.sum())
            n += int(ans.numel())
        return tot / n if n else None

    def _idh_anchored(self, state, g: float):
        """state + sum over the self episodes of g * GAIN * delta_P."""
        for e in self._idh_self_eps():
            state = self.cortex.add_delta(state, e.delta, g * self.hippocampus.GAIN)
        return state

    @torch.no_grad()
    def _idh_anchor(self, text: str, info: dict):
        """Before speaking: read the drift of the carried state after hearing `text`; re-anchor self.state if it passed tau.
        Returns the turn's record (also info["self_homeostat"]) or None when there is no self episode to read."""
        cfg, rng = self.self_homeostat, _rng_get()
        try:
            if self._idh_sstar is None:
                self._idh_sstar = self._idh_read(self.base)
            ss = self._idh_sstar
            if ss is None:
                return None
            heard = f"User: {text}\n\n"
            d_pre = self._idh_read(self.cortex.read(heard, self.state)[1]) - ss
            rec = {"d_pre": d_pre, "d_post": d_pre, "fired": False, "g": 0.0, "unresolved": False, "gated": False,
                   "tau": cfg["tau"], "s_star": ss}
            if d_pre > cfg["tau"]:
                rec["fired"] = True
                for g in cfg["ladder"]:
                    anchored = self._idh_anchored(self.state, g)
                    d = self._idh_read(self.cortex.read(heard, anchored)[1]) - ss
                    rec.update(g=g, d_post=d)
                    if d <= cfg["tau"]:
                        break
                else:
                    rec["unresolved"] = True
                self.state = anchored   # speaks from it and keeps it
            info["self_homeostat"] = rec
            return rec
        finally:
            _rng_set(rng)

    @torch.no_grad()
    def _idh_commit(self, text: str, reply: str, state, rec: dict, info: dict):
        """Commit the exchange; with the commit gate, a reply whose commit raises d by more than tau over the heard turn's
        has its matrix write committed at gain 0 (the own_gain arithmetic), so the slip is said but not believed."""
        cfg = self.self_homeostat
        full = self.commit_exchange(text, reply, state)
        if cfg["commit_gate"]:
            rng = _rng_get()
            try:
                d_full = self._idh_read(full) - self._idh_sstar
            finally:
                _rng_set(rng)
            rec["d_commit"] = d_full
            if d_full - rec["d_post"] > cfg["tau"]:
                og, self.own_gain = self.own_gain, 0.0
                try:
                    full = self.commit_exchange(text, reply, state)
                finally:
                    self.own_gain = og
                rec["gated"] = True
        self.self_homeostat_log.append({"q": text, **rec})
        return full

    def _habit_scope(self, text, led, led_pre, ep, on, erm) -> bool:
        """Brain(habit_mismatch): is this a question turn whose lived winner is spoken at the led gain (the scope of
        recall_led_gain)? Permanent winners, abstentions, tellings and synapses-off turns are outside it."""
        return bool(on and ep is not None and self._turn_q(text) and led is not None and led.last is not None
                    and led.last is not led_pre and led.last.get("took") == "lived" and erm is not None
                    and erm.get("mode") == "hwq_led")

    def _habit_record(self, text: str, info: dict, hm):
        rec = hm.record()
        info["habit"] = rec
        self.habit_log.append({"q": text, **rec})

    def _sup_lower(self, rec: dict) -> bool:
        """Brain(recall_sup_gain): is this lived-winner turn spoken at the supersession gain? The chooser's own record
        (superseded). One seam, so a probe's sham arm can move the same gain onto other turns."""
        return bool(rec.get("superseded"))

    def _say_checked(self, text: str, info: dict, active, on: bool, erm, ep, onset=None) -> str:
        """_say, then (Brain(reply_mismatch) only) the comparator: a reply the reinstated episode contradicts is discarded
        and the same speaking state re-speaks it with the slept synapses off. OFF: _say verbatim."""
        rm = self.reply_mismatch
        onset_kw = {} if onset is None else {"onset": onset}
        if rm is None or not on or ep is None or not self._turn_q(text):
            return self._say(text, info, active, on, erm, **onset_kw)
        import copy
        from brain import reply_mismatch as RM
        occ, n_mon = copy.deepcopy(self._occ), len(self.monitor_log)
        reply = self._say(text, info, active, on, erm, **onset_kw)
        rng = _rng_get()
        c, word, sup = RM.contradiction(self.raw_cortex, self.base, ep.delta, self.hippocampus.GAIN, reply)
        _rng_set(rng)   # the read draws nothing; put back anyway
        rec = {"c": round(c, 4), "word": word, "support": round(sup, 4), "bar": rm["bar"], "vetoed": c >= rm["bar"],
               "first": reply}
        info["reply_mismatch"] = rec
        self.reply_mismatch_log.append({"q": text, **rec})
        if not rec["vetoed"]:
            return reply
        # the draft is discarded unspoken: take back what its _say counted, then speak from the same state, synapses off
        del self.monitor_log[n_mon:]
        self._occ.clear()
        self._occ.update(occ)
        info.pop("erm", None)
        info.pop("withheld", None)
        return self._say(text, info, active, False, None, **onset_kw)

    def _say(self, text: str, info: dict, active, on: bool, erm=None, onset=None) -> str:
        """Read the heard turn into `active` and speak the reply (reply monitor, habituation, carry counts), with the
        consolidated synapses set to `on` for this read and reply only. Commits nothing. onset (Brain(recall_onset) only):
        (state, episode) - the heard turn is read from `state` and the episode is reinstated AFTER it, before the reply
        frame (`active`, the episode-first state, is then not used)."""
        if onset is not None:
            active = onset[0]
        retrieval = self.cortex.consolidated_on
        self.cortex.consolidated_on = on
        try:
            if erm is not None:   # expression mode: this turn's read and reply at gain g (window "reply": the reply only)
                info["erm"] = erm
                if self.expression_window == "reply":
                    erm["window"] = "reply"
                if self.cortex.plastic is not None:
                    p_ = self.cortex.plastic
                    if getattr(p_, "A_d", None) is not None or getattr(p_, "source_tag", None) is not None:
                        raise RuntimeError("expression_mode: this cortex has a CDS deposit or source tag, which the gain "
                                           "does not scale (only the _cmix slept terms are)")
                    if self.expression_window == "turn":
                        p_.expr_gain = erm["g"]
            if self.sleep_write_stream is not None and self.cortex.plastic is not None:   # HSW wake: listen / produce
                p_ = self.cortex.plastic
                p_.expr_gain = None if self.heard_gain == 1.0 else self.heard_gain
                _, su = self.cortex.read(f"User: {text}\n\n", active)
                if onset is not None:
                    su = self.hippocampus.reinstate(self.cortex, su, onset[1])
                p_.expr_gain = 0.0   # the reply frame and the reply are the brain's own production (efference); the
                logits, st = self.cortex.read(self._asst, su)   # finally below restores None after the reply is spoken
                self.hsw_wake["replies"] += 1
                info["hsw"] = {"reply_gain": 0.0, "heard_gain": self.heard_gain}
            elif self.arousal_gain is None:
                if onset is None:
                    logits, st = self.cortex.read(f"User: {text}\n\n{self._asst}", active)
                else:
                    _, su = self.cortex.read(f"User: {text}\n\n", active)
                    logits, st = self.cortex.read(self._asst, self.hippocampus.reinstate(self.cortex, su, onset[1]))
            else:   # heard turn read split, with the cortex's own prediction error; its write at the arousal gain
                from brain.affect import top2_mean
                _, su, nll = self.cortex.read_nll(f"User: {text}\n\n", active)
                self.arousal.drive_arousal(top2_mean(nll[1:]))
                g = self._next_gain()
                su = self._write_gain(active, su, g)
                if onset is not None:
                    su = self.hippocampus.reinstate(self.cortex, su, onset[1])
                logits, st = self.cortex.read(self._asst, su)
                self._turn_gain = g
            if erm is not None and self.expression_window == "reply" and self.cortex.plastic is not None:
                self.cortex.plastic.expr_gain = erm["g"]   # window "reply": the heard turn was read at full gain
            blk = self.raw_cortex.ngram_block(self._recent_replies[-self.habituation:] + [text]) \
                if self.habituation else None
            kw = {**({"block": blk} if blk is not None else {}), **({"carry": self._occ} if self.carry_penalty else {})}
            if self.think_rescue is not None and not self._tr_draft:   # TR (default OFF: kw unchanged)
                kw.update(think_rescue=self.think_rescue, rescue_log=self._tr_log)
            reply = self._spoken(self.cortex.speak(logits, st, **kw)[0])
            if self._tr_log and not self._tr_draft:
                info["think_rescue"] = list(self._tr_log)
            withheld = 0
            while withheld < self.reply_monitor and _is_copy(reply, [text] + self._recent_replies):
                withheld += 1
                reply = self._spoken(self.cortex.speak(logits, st, **kw)[0])
            if self.reply_monitor:
                self.monitor_log.append(withheld)
                info["withheld"] = withheld
        finally:
            self.cortex.consolidated_on = retrieval
            if (erm is not None or self.sleep_write_stream is not None) and self.cortex.plastic is not None:
                self.cortex.plastic.expr_gain = None
        return reply

    def _rc_bootstrap(self, home: str):
        """No recall_stats.pt (an old home lived with the switch off, or a fresh home): the HWQ statistics are
        bootstrapped from the brain's own stored lived episodes (HwqChooser.bootstrap; deterministic; a fresh home has
        none). Recorded: self._rc.bootstrapped, the statistics' own `bootstrapped` (saved in recall_stats.pt when it
        read an episode), stats_bootstrapped on every choice record, and a warning for a lived home."""
        from brain import recall_choice as _rcm
        boot = self._rc.bootstrap(self.base, [e.text for e in self.hippocampus.episodes if not e.permanent])
        if self.meta.get("turns", 0) > 0:
            import warnings
            self._rc.stats_missing = True
            warnings.warn(f"Brain(recall_choice={self.recall_choice!r}): {home} has lived {self.meta['turns']} "
                          f"turns but no {_rcm.STATS_FILE}; the HWQ statistics were bootstrapped from "
                          f"{boot['episodes']} stored lived episode(s) ({boot['rows']} rows), not the lived stream")

    # ---- the default stack (resolve_default_stack) ----
    def _stack_turn_check(self):
        """A switch that clashes with the stack, set on the attribute after construction (abstain, know_rule, ...):
        the DEFAULTED stack parts go off before this turn (recorded in default_stack), where an explicit or restored
        part would raise. Only called while default_stack["on"]."""
        clash = {"abstain": bool(getattr(self, "abstain", False)), "know_rule": getattr(self, "know_rule", "fok") != "fok",
                 "recollection_boundary": self.recollection_boundary is not None,
                 "owner_recall": self.owner_recall is not None, "expression_mode": self.expression_mode is not None,
                 "arousal_gain": self.arousal_gain is not None}
        on = [k for k, v in clash.items() if v]
        if on:
            self.default_stack_off("clash at turn " + str(self.meta.get("turns", 0)) + ": " + ", ".join(on))

    def default_stack_off(self, reason: str = "turned off by the caller"):
        """Turn the DEFAULTED stack parts off now (explicit or restored parts are kept); recorded in default_stack."""
        ds = self.default_stack
        d = ds.get("defaulted", [])
        if "recall_choice" in d:
            self.recall_choice, self._rc = None, None
            if getattr(self, "hippocampus", None) is not None:
                self.hippocampus.choice = None
            if getattr(self, "assembly_tie", None) is not None and self.assembly_tie["on"]:   # it rode on the chooser
                self.assembly_tie.update(on=False, reason=f"recall_choice turned off with the default stack: {reason}")
            if getattr(self, "recall_schema_info", None) is not None and self.recall_schema_info["on"]:   # likewise
                self.recall_schema_info.update(on=False, reason=f"recall_choice turned off with the default stack: {reason}")
        if "recall_led_gain" in d:
            self.recall_led_gain = None
        if "inner_recollection" in d:
            self.inner_recollection = None
        ds.update(on=False, reason=reason, values={"recall_choice": self.recall_choice,
                                                   "recall_led_gain": self.recall_led_gain,
                                                   "inner_recollection": self.inner_recollection})

    # ---- inner recollection (switch, default OFF; Brain(inner_recollection)) ----
    def _check_ir_clash(self):
        """inner_recollection is one condition: not with a switch that changes the pass-1 path or reads per-turn state."""
        clash = {"abstain": bool(getattr(self, "abstain", False)),
                 "recollection_boundary": self.recollection_boundary is not None,
                 "owner_recall": self.owner_recall is not None, "expression_mode": self.expression_mode is not None,
                 "arousal_gain": self.arousal_gain is not None,
                 "know_rule": getattr(self, "know_rule", "fok") != "fok"}
        if any(clash.values()):
            raise ValueError(f"inner_recollection is a separate condition: not with {[k for k, v in clash.items() if v]}")

    @torch.no_grad()
    def _ir_read(self, draft: str) -> list:
        """The frozen cortex's matrix-state change from reading the unlabelled draft + blank line from the birth state
        (Hippocampus.store's read, fp16 on the CPU; voice_ir_step0.read_delta). Used once, never stored."""
        _, st = self.raw_cortex.read(f"{draft}\n\n", self.base)
        return [None if d is None else d.half().cpu() for d in self.raw_cortex.matrix_delta(st, self.base)]

    def _ir_turn(self, text: str, info: dict):
        """Brain(inner_recollection) on one heard turn: (reply, pass-1 episode or None, None). See __init__."""
        import copy
        self._check_ir_clash()
        ir = self.inner_recollection
        g = ir["gain"]
        rng = _rng_get()
        keep = {"state": self.state, "recent": self._recent_replies, "monitor": len(self.monitor_log),
                "occ": copy.deepcopy(self._occ)}
        # PASS 1: the turn as with the switch off, spoken silently (the draft); nothing below is committed
        try:
            self._tr_draft = True   # TR: a silent draft is never rescued
            draft, ep, carried = self._speak_turn(text, info, True, None)
        finally:
            self._tr_draft = False
        assert carried is None, "inner_recollection: pass 1 opened a recollection boundary"
        draft_withheld = info.pop("withheld", None)
        self.state, self._recent_replies = keep["state"], keep["recent"]
        del self.monitor_log[keep["monitor"]:]
        self._occ.clear()
        self._occ.update(keep["occ"])
        _rng_set(rng)   # pass 2 draws the numbers a single-pass turn would
        # PASS-2 READ (frozen cortex, birth state, unlabelled) and PASS 2 (the frozen speaker)
        delta = self._ir_read(draft) if g > 0 else None
        fresh = ir["speaker"] == "fresh"
        src = [x.clone() for x in self.base] if fresh else self.state
        active = src if delta is None else self.cortex.add_delta(src, delta, g)
        if fresh:
            self._recent_replies = []
        info2 = {}
        try:
            reply = self._say(text, info2, active, False)
        finally:
            self._recent_replies = keep["recent"]
        if "think_rescue" in info2:
            info["think_rescue"] = info2["think_rescue"]
        if "withheld" in info2:
            info["withheld"] = info2["withheld"]
        rec = {"draft": draft, "gain": g, "applied": delta is not None, "speaker": ir["speaker"],
               "delta_norm": None if delta is None else
               round(float(sum(float(d.float().pow(2).sum()) for d in delta if d is not None) ** 0.5), 4)}
        if draft_withheld is not None:
            rec["draft_withheld"] = draft_withheld
        info["inner_recollection"] = rec
        self.inner_recollection_log.append({"q": text, **rec, "reply": reply})
        return reply, ep, None

    # ---- inner recollection, BLEND mode (Brain(inner_recollection={"mode": "blend", ...}); brain/blend.py) ----
    def _blend_bar(self) -> float:
        """The B* bar of the blend gate: the given "bar", else the cortex size's recollection.BAR_BY_SIZE row (the
        recollection-boundary bar; 1.5B 0.873). No row and no bar = an error."""
        ir = self.inner_recollection
        if "bar" in ir:
            return ir["bar"]
        from brain import recollection
        size = model_size(self.cortex_model) if self.cortex_model else None
        if size not in recollection.BAR_BY_SIZE:
            raise ValueError(f"inner_recollection blend: no B* bar for cortex size {size!r} "
                             f"(brain.recollection.BAR_BY_SIZE); give 'bar'")
        return recollection.BAR_BY_SIZE[size]

    def _blend_gate(self, text: str, bar: float) -> dict:
        """B* on the heard text, read-only (exactly the probe's crm_s0.bstar_read / Brain._hil_read: recollection.bstar,
        raw-S0 top K, rho on the frozen cortex, the same permanent-episode skip as _speak_turn, from the birth base).
        Only a question ("?") with an enabled, non-empty hippocampus is read; anything else does not fire. B* reads the
        birth base, never self.state, so the gate is the same in the carried and the fresh geometry."""
        h = self.hippocampus
        if not self._turn_q(text) or not h.enabled or not h.episodes:
            return {"read": False, "fired": False, "j": None, "rho": None}
        from brain import recollection
        skip = tuple(i for i, e in enumerate(h.episodes) if e.permanent) if self.recall_skip_permanent else ()
        j, rho, fire = recollection.bstar(h, self.cortex, self.raw_cortex, self.base, text, bar, skip)
        return {"read": True, "fired": bool(fire), "j": j,
                "rho": None if rho == float("-inf") else round(float(rho), 4)}

    def _blend_turn(self, text: str, info: dict):
        """Brain(inner_recollection) BLEND mode on one heard turn: (reply, episode or None, carried or None). See
        __init__. Not fired = the switch-off turn exactly; fired = the silent draft, then the per-token blend reply."""
        import copy
        from brain import blend as BL
        self._check_ir_clash()
        ir = self.inner_recollection
        lam, g = ir["lam"], ir["gain"]
        bar = self._blend_bar()
        rng = _rng_get()
        gate = self._blend_gate(text, bar)
        _rng_set(rng)   # the gate draws nothing (greedy reads); put back anyway, so a not-fired turn is the OFF turn
        rec = {"mode": "blend", "gate": ir["gate"], "bar": bar, **gate, "lam": lam, "gain": g,
               "speaker": ir["speaker"], "draft": None, "applied": False}
        if not gate["fired"]:   # the turn exactly as with the switch off
            reply, ep, carried = self._speak_turn(text, info, True, None)
            info["inner_recollection"] = rec
            self.inner_recollection_log.append({"q": text, **rec, "reply": reply})
            return reply, ep, carried
        keep = {"state": self.state, "recent": self._recent_replies, "monitor": len(self.monitor_log),
                "occ": copy.deepcopy(self._occ)}
        fresh = ir["speaker"] == "fresh"
        if fresh:   # the probe geometry: the draft and the reply spoken from the birth state, no reply history
            self.state, self._recent_replies = [x.clone() for x in self.base], []
        # PASS 1: the native turn spoken silently (the draft); nothing below is committed
        cap = {}
        try:
            self._tr_draft = True
            draft, ep, carried = self._speak_turn(text, info, True, None, keep=cap)
        finally:
            self._tr_draft = False
            self.state, self._recent_replies = keep["state"], keep["recent"]
        assert carried is None, "inner_recollection blend: pass 1 opened a recollection boundary"
        draft_withheld = info.pop("withheld", None)
        del self.monitor_log[keep["monitor"]:]
        self._occ.clear()
        self._occ.update(keep["occ"])
        _rng_set(rng)   # pass 2 draws the numbers a single-pass turn would (the same until the logits differ)
        # the frozen streams: the unlabelled draft's read (frozen cortex, birth state) at gain g, and nothing
        delta = self._ir_read(draft) if g > 0 else None
        fu, f0 = BL.frozen_streams(self, text, delta, g)
        # PASS 2: the same speaking state pass 1 spoke from (its recall, slept synapses as configured), blended per token
        self._recent_replies = [] if fresh else keep["recent"]
        info2 = {}
        try:
            if self.habit_mismatch is not None and self._habit_scope_cap(text, cap, ep):
                from brain import habit_mouth as HM
                with HM.HabitMouth(self, text, cap["active"], cap["state0"], self.habit_mismatch,
                                   blend=(fu, f0, lam)) as bl:
                    reply = self._say_checked(text, info2, cap["active"], cap["on"], cap.get("led_erm"), ep)
                hrec = bl.record()
                info["habit"] = hrec
                self.habit_log.append({"q": text, **hrec})
                bl.stats = {"calls": [{"steps": c["steps"], "flips": c["flips"].get("blend", [])}
                                      for c in bl.stats.get("calls", [])]}
            else:
                with BL.Blend(self, fu, f0, lam) as bl:
                    reply = self._say_checked(text, info2, cap["active"], cap["on"], cap.get("led_erm"), ep,
                                              **({"onset": cap["onset"]} if "onset" in cap else {}))
        finally:
            self._recent_replies = keep["recent"]
        if "think_rescue" in info2:
            info["think_rescue"] = info2["think_rescue"]
        if "withheld" in info2:
            info["withheld"] = info2["withheld"]
        if "reply_mismatch" in info2:
            info["reply_mismatch"] = info2["reply_mismatch"]
        calls = bl.stats.get("calls", [])
        last = calls[-1] if calls else {"steps": 0, "flips": []}
        rec.update(draft=draft, applied=delta is not None, speak_calls=len(calls),
                   flips=sum(len(c["flips"]) for c in calls), steps=sum(c["steps"] for c in calls),
                   reply_flips=len(last["flips"]), reply_steps=last["steps"],
                   first_flips=[list(f) for f in last["flips"][:8]],
                   delta_norm=None if delta is None else
                   round(float(sum(float(d.float().pow(2).sum()) for d in delta if d is not None) ** 0.5), 4))
        if draft_withheld is not None:
            rec["draft_withheld"] = draft_withheld
        info["inner_recollection"] = rec
        self.inner_recollection_log.append({"q": text, **rec, "reply": reply})
        return reply, ep, None

    def _habit_scope_cap(self, text, cap, ep) -> bool:
        """Blend pass 2 of a habit-scoped turn: pass 1 kept its speaking state and led erm in `cap`."""
        return bool(cap.get("on") and ep is not None and self._turn_q(text) and cap.get("led_erm") is not None
                    and cap["led_erm"].get("mode") == "hwq_led")

    # ---- expression mode (switch, default OFF; brain/erm.py) ----
    def _erm_load(self):
        """Mode on: the night's calibration from <home>/erm_calib.pt if it fits this night; else, on a slept home,
        calibrate once now (an existing home: the banked B* homes) and save it."""
        from brain import erm as E
        if self._erm_kind not in E.CALIB_KINDS:
            return
        c = E.load_calib(self.home)
        sl = self.meta.get("sleeps", 0)
        if E.calib_fits(c, sl, E.needs_e(self._erm_kind)):
            self._erm = c
        elif sl >= 1 and self.cortex.plastic is not None:
            self.erm_calibrate()

    def erm_calibrate(self) -> dict:
        """Calibrate the expression gain on this night's dreams (frozen cortex, birth base, own RNG fork) and save it."""
        from brain import erm as E
        self._erm = E.calibrate(self, need_e=E.needs_e(self._erm_kind))
        E.save_calib(self.home, self._erm)
        return self._erm

    def _erm_read(self, text: str) -> dict:
        """{mode, R, E, S, g, L, ...} of one heard turn, read at full gain (no state, no RNG, no synapse touched)."""
        from brain import erm as E
        kind = self._erm_kind
        rec = {"mode": self.expression_mode, "R": None, "E": None, "S": None, "g": None}
        if kind == "damp":
            rec["g"] = self._erm_const
            return rec
        if kind in E.HIL_KINDS:   # hippocampal-index licensing: B* on the heard turn sets g (no dream read)
            if kind == "hilfix":   # 0b licence control: the given flag of this turn, verbatim; no B* read
                if self._erm_turn >= len(self._erm_shuf_src):
                    raise RuntimeError(f"expression_mode={self.expression_mode!r}: turn {self._erm_turn + 1} but "
                                       f"expression_shuf_from holds {len(self._erm_shuf_src)} licence flags")
                lic = bool(self._erm_shuf_src[self._erm_turn])
                rec.update({"fire": None, "j": None, "rho": None, "bstar": "not read", "fire_fix": lic})
                rec["g"] = E.hil_gain(self._erm_const, lic)
                self._erm_turn += 1
                return rec
            rec.update(self._hil_read(text))
            lic = rec["fire"]
            if kind == "hilshuf":
                if self._erm_shuf is None:
                    self._erm_shuf = E.shuf_order(self._erm_shuf_src,
                                                  self.sleep_seed + E.SHUF_OFFSET + self.meta.get("sleeps", 0))
                if self._erm_turn >= len(self._erm_shuf):
                    raise RuntimeError(f"expression_mode={self.expression_mode!r}: turn {self._erm_turn + 1} but "
                                       f"expression_shuf_from holds {len(self._erm_shuf)} fire flags (one per heard turn)")
                lic = bool(self._erm_shuf[self._erm_turn])
                rec["fire_shuf"] = lic
            rec["g"] = E.hil_gain(self._erm_const, lic)
            self._erm_turn += 1
            return rec
        rec["L"] = len(E.turn_tokens(self.cortex.pipe, text))
        rec["R"] = E.read_r(self.cortex, self.base, text)
        if E.needs_e(kind):
            rec["E"] = E.read_e(self.cortex, self.base, text)[0]
        rec.update(E.turn_gain(self._erm, kind, rec["R"], rec["E"], rec["L"]))
        if kind == "shuf":
            if self._erm_shuf is None:
                self._erm_shuf = E.shuf_order(self._erm_shuf_src,
                                              self.sleep_seed + E.SHUF_OFFSET + self.meta.get("sleeps", 0))
            if self._erm_turn >= len(self._erm_shuf):
                raise RuntimeError(f"expression_mode='shuf': turn {self._erm_turn + 1} but expression_shuf_from holds "
                                   f"{len(self._erm_shuf)} gains (one per heard turn of the conversation)")
            rec["g_r"] = rec["g"]
            rec["g"] = self._erm_shuf[self._erm_turn]
        self._erm_turn = getattr(self, "_erm_turn", 0) + 1
        return rec

    def _hil_read(self, text: str) -> dict:
        """{fire, j, rho, bstar} of one heard turn for expression_mode hil / hilshuf / hilsb: the recollection path's B*
        call (recollection.bstar, its size bar, the same skip as _speak_turn: permanent episodes only under
        recall_skip_permanent) on the heard text from the birth base. Only a question ("?") with an enabled, non-empty
        hippocampus is read; anything else does not fire. Read-only: greedy reads, no RNG, no state, no episode touched.
        hilsb (SBL) also reads recollection.sb_read (the S_all top-1 candidate, same skip): fire_sb = its S_all similarity
        >= SB_SIM and its rho >= SB_RHO; fire = fire_bstar OR fire_sb; j / rho stay B*'s; + j_sb, sim_sb, rho_sb."""
        h = self.hippocampus
        sb = self._erm_kind == "hilsb"
        none_sb = {"fire_bstar": False, "fire_sb": False, "j_sb": None, "sim_sb": None, "rho_sb": None} if sb else {}
        if not self._turn_q(text):
            return {"fire": False, "j": None, "rho": None, "bstar": "not a question", **none_sb}
        if not h.enabled or not h.episodes:
            return {"fire": False, "j": None, "rho": None, "bstar": "no hippocampus", **none_sb}
        from brain import recollection
        skip = tuple(i for i, e in enumerate(h.episodes) if e.permanent) if self.recall_skip_permanent else ()
        j, rho, fire = recollection.bstar(h, self.cortex, self.raw_cortex, self.base, text, self._hil_bar, skip)
        rec = {"fire": bool(fire), "j": j, "rho": None if rho == float("-inf") else float(rho), "bstar": "read"}
        if sb:
            sim_bar, rho_bar = self._sb_consts
            js, sim, rs = recollection.sb_read(h, self.cortex, self.raw_cortex, self.base, text, skip)
            fsb = js is not None and sim >= sim_bar and rs >= rho_bar
            rec.update({"fire": bool(fire) or bool(fsb), "fire_bstar": bool(fire), "fire_sb": bool(fsb), "j_sb": js,
                        "sim_sb": sim, "rho_sb": None if rs is None or rs == float("-inf") else float(rs)})
        return rec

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
        cached = self._bstar_turn if self.know_rule == "B" else None
        if cached is not None:   # CRM Step 0: the gate's B* read of this turn IS the fetch (one B* call per turn)
            assert cached[0] == text and cached[1] == tuple(skip), "know_rule 'B': the cached B* read is of another turn"
            j, rho, fire = cached[2:]
        else:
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

    def _of_adapt(self, S):
        """own_fatigue: the copy of S the next reply is spoken from (S itself when off, metering, or the gate is shut):
        S - k * a * E_O on the matrix slots; "sham": noise of the same per-slot norm in place of E_O's direction."""
        of = self._of
        if self.own_fatigue == "meter" or of is None or not of["a"] > 0 or self.own_fatigue == 0:
            return S
        sham = self.own_fatigue == "sham"
        k = 1.0 if sham else self.own_fatigue
        gen = torch.Generator().manual_seed(self.meta["turns"]) if sham else None
        out = list(S)
        for i, e in of["E_O"].items():
            d = k * of["a"] * e
            if sham:
                z = torch.randn(d.shape, generator=gen).to(d.device)
                d = z * (d.norm() / z.norm())
            out[i] = S[i] - d.to(S[i].device, S[i].dtype)
        return out

    @torch.no_grad()
    def _of_measure(self, text: str, reply: str, S) -> dict:
        """own_fatigue: this turn's heard and own matrix writes, read from the pre-turn state S (reads only: nothing is
        committed), the perseveration index against the traces of the earlier turns, then the traces' update."""
        head, sep = ("Assistant: <think></think>", "") if self.fake_think else ("Assistant:", " ")
        _, sh = self.cortex.read(f"User: {text}\n\n", S)
        _, su = self.cortex.read(f"User: {text}\n\n{head}", S)
        _, sp = self.cortex.read(f"{sep}{reply}\n\n", su)
        slots = [i for i in range(len(S)) if i % 3 == 1]
        dh = {i: sh[i].float() - S[i].float() for i in slots}
        do = {i: sp[i].float() - su[i].float() for i in slots}

        def cos(x, y):
            u, v = (torch.cat([d[i].flatten() for i in slots]) for d in (x, y))
            return float(torch.nn.functional.cosine_similarity(u, v, dim=0))

        of, lam = self._of, OWN_FATIGUE_LAMBDA
        if of is None:
            pi, a, e_o, e_h = None, 0.0, do, dh
        else:
            pi = cos(do, of["E_O"]) - cos(dh, of["E_H"])
            a = min(max(pi - OWN_FATIGUE_THETA, 0.0), 1.0)
            e_o = {i: lam * of["E_O"][i] + (1 - lam) * do[i] for i in slots}
            e_h = {i: lam * of["E_H"][i] + (1 - lam) * dh[i] for i in slots}
        self._of = {"E_O": e_o, "E_H": e_h, "a": a}
        return {"pi": pi, "gate": a, "e_norm": float(sum(float(e.pow(2).sum()) for e in e_o.values()) ** 0.5)}

    def knows(self, text: str):
        """The gate's decision for a request turn: (known, read-outs) under know_rule. "B": _knows_bstar."""
        if self.know_rule == "B":
            return self._knows_bstar(text)
        if self.know_rule == "fok":
            fok, src = self.feeling_of_knowing(text)
            return fok >= self.know_bar[src], {"fok": round(fok, 4), "fok_source": src}
        sig = {}
        if "F" in self.know_rule:
            sig["fam"] = self.hippocampus.familiarity(self.cortex, self.base, text, exclude=self._belief_idx())
        if "R" in self.know_rule:
            sig["rec"] = self.recollection(text)[self.rec_variant]
        return all(sig[k] >= self.know_bar[k] for k in sig), {k: round(v, 4) for k, v in sig.items()}

    def _knows_bstar(self, text: str):
        """know_rule "B" (CRM Step 0, brain/research/2026-12-16-crm-step0-prereg.md section 2.1; declared scaffold: the
        host maps B*'s fire to the gate's "known"). A turn not ending in "?" is known with no B* read. A question:
        recollection.bstar with the recollection boundary's size bar and _speak_turn's skip (permanent episodes under
        recall_skip_permanent, else none); known = fire. The read is cached for this turn (self._bstar_turn), so a fired
        turn's _recollect fetches the same episode with no second B* call. Hippocampus disabled or empty: not known, no
        read. Needs recollection_boundary "plain" (None has no bar: ValueError)."""
        if self.recollection_boundary is None:
            raise ValueError("know_rule 'B' needs a recollection boundary (the B* bar): recollection_boundary is None")
        if self.recollection_boundary != "plain":
            raise ValueError(f"know_rule 'B' is defined with recollection_boundary='plain' only, "
                             f"not {self.recollection_boundary!r}")
        if not self._turn_q(text):
            return True, {"bstar": "not a question"}
        h = self.hippocampus
        if not h.enabled or not h.episodes:
            return False, {"bstar": "no hippocampus"}
        from brain import recollection
        skip = tuple(i for i, e in enumerate(h.episodes) if e.permanent) if self.recall_skip_permanent else ()
        j, rho, fire = recollection.bstar(h, self.cortex, self.raw_cortex, self.base, text, self.recollection_bar, skip)
        self._bstar_turn = (text, skip, j, rho, fire)
        return bool(fire), {"rho": rho, "bstar_fire": bool(fire), "bstar_winner": j}

    def _belief_idx(self):
        i = self.meta.get("self_belief_unknown")
        return () if i is None else (i,)

    def self_belief(self):
        if getattr(self, "_self_belief_ep", None) is not None:   # live_self_belief(outside=True): outside the list
            return self._self_belief_ep
        i = self.meta.get("self_belief_unknown")
        return None if i is None or i >= len(self.hippocampus.episodes) else self.hippocampus.episodes[i]

    def teach_self_belief(self, text: str):
        """Declared teacher scaffold (SCAFFOLDS.md): the teacher says once, in conversation, what one does when one has
        no memory of something. It is heard and stored like any telling; the brain only notes which episode it was."""
        reply, info = self.hear(text)
        assert info["stored"], "the lesson must be a telling (stored as an ordinary episode)"
        self.meta["self_belief_unknown"] = len(self.hippocampus.episodes) - 1
        return reply, info

    def live_self_belief(self, question: str, guided_reply: str, trace: str = "exchange", outside: bool = False):
        """Confabulation M2 (brain/research/2026-11-03-confabulation-next-methods.md). Declared teacher scaffold
        (SCAFFOLDS.md): the teacher asks one question the brain was never told about; the brain hears it as any question
        (its spontaneous reply is returned, not stored); the teacher then guides the reply once, so the brain's own turn
        is `guided_reply`. The exchange is read into the working state with that reply as the brain's OWN (Assistant)
        turn and stored as one episode tagged source="self" (the brain's own words), noted as the self-belief episode
        that the gate may reinstate. No reply text is kept in the host: later replies are the cortex's continuation.
        trace="self_turn" (M2 v2, results/2026-11-03-confab-m2-v2.md): the episode is still indexed by the whole lived
        exchange (same key), but what it reinstates is only the brain's own turn, read from the birth state with no
        question before it, so the question's topic is not carried back. (Read after the question instead, the own-turn
        change holds the decay of the question trace: cosine -0.48 with it at 0.1B, an inverted topic carrier.)
        outside=True (CRM Step 0, brain/research/2026-12-16-crm-step0-prereg.md section 2.4; default False = the code
        above, unchanged): mirrors live_inquiry. The question is heard with the gate OFF (abstain, know_rule and
        reinstate_self_belief saved, set to False / "fok" / False for that one hear() and restored after), every stored
        episode's strength / uses / last_used is put back, and the lesson episode is stored then popped out of the
        list: it is kept as self._self_belief_ep, which self_belief() returns first, so recall, familiarity, key
        centring, B* candidates and sleep never see it (meta["self_belief_unknown"] is not set). Not saved."""
        assert trace in ("exchange", "self_turn")
        question = question.strip()
        assert not _is_telling(question), "the lesson must be a question the brain is asked"
        if outside:
            return self._live_self_belief_outside(question, guided_reply, trace)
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

    def _live_self_belief_outside(self, question: str, guided_reply: str, trace: str):
        """live_self_belief(outside=True): see its docstring."""
        before = [x.clone() for x in self.state]
        saved = (self.abstain, self.know_rule, self.reinstate_self_belief)
        self.abstain, self.know_rule, self.reinstate_self_belief = False, "fok", False   # heard with the gate off
        n_before = len(self.hippocampus.episodes)
        was = [(e.strength, e.uses, e.last_used) for e in self.hippocampus.episodes]
        try:
            spontaneous, _ = self.hear(question)
        finally:
            self.abstain, self.know_rule, self.reinstate_self_belief = saved
        del self.hippocampus.episodes[n_before:]
        for e, (st_, us, lu) in zip(self.hippocampus.episodes, was):
            e.strength, e.uses, e.last_used = st_, us, lu
        _, self.state = self.cortex.read(f"User: {question}\n\nAssistant: {guided_reply}\n\n", before)
        ep = self.hippocampus.store(self.cortex, self.base, f"{question}\n\nAssistant: {guided_reply}", speaker="User")
        self.hippocampus.episodes.pop()                  # it lives outside the ordinary list (self_belief())
        ep.source = "self"
        if trace == "self_turn":
            _, st = self.cortex.read(f"Assistant: {guided_reply}\n\n", self.base)
            ep.delta = [d.half().cpu() if d is not None else None for d in self.cortex.matrix_delta(st, self.base)]
        self._self_belief_ep = ep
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
        was = [(e.strength, e.uses, e.last_used) for e in self.hippocampus.episodes]
        try:
            spontaneous, _ = self.hear(telling)
        finally:
            self.inquiry = inq
        del self.hippocampus.episodes[n_before:]
        for e, (st_, us, lu) in zip(self.hippocampus.episodes, was):
            e.strength, e.uses, e.last_used = st_, us, lu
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
        rc = self._rc.stats.copy() if self._rc is not None else None   # Brain(recall_choice): rewound like the turns
        with torch.random.fork_rng(devices=devs):
            self.live_inquiry(*self.INQUIRY_LESSON)
        if rc is not None:
            self._rc.stats = rc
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
                if self.sleep_route is None:
                    self.cortex.plastic = PlasticCortex(self.raw_cortex, rank=self.adapter_rank)
                else:   # CDS: the deposit factors from their own generator; the readout adapters frozen at B = 0
                    self.cortex.plastic = PlasticCortex(
                        self.raw_cortex, rank=self.adapter_rank, deposit_rank=self.deposit_rank,
                        deposit_seed=self.sleep_seed + DEPOSIT_SEED_OFFSET,
                        deposit_mode="bonus" if self.sleep_route == "deposit_bonus" else "deposit")
                    self.cortex.plastic.freeze_readout()
        return self.cortex.plastic

    def _note_plastic_dtype(self):
        """meta["plastic_dtype"]: the frozen-copy dtype of the last night, written ONLY when not fp32
        (BRAIN_PLASTIC_DTYPE); an fp32 night removes a stale value."""
        d = getattr(self.cortex.plastic, "frozen_dtype", "fp32")
        if d != "fp32":
            self.meta["plastic_dtype"] = d
        else:
            self.meta.pop("plastic_dtype", None)

    _rc_made_plastic = False   # Brain(recall_choice): the plastic cortex was built for the read, no night yet

    def _rc_plastic(self) -> PlasticCortex:
        """The plastic cortex the recall-choice read runs on (adapters off). Built here if no night built it yet; save()
        then writes no adapters file until a night runs (the shipped save writes one only once a night built them)."""
        if self.cortex.plastic is None:
            self._rc_made_plastic = True
        return self._plastic()

    @staticmethod
    def _check_route_clash(**switches):
        """CDS is one condition: not with the other sleep-side levers (the pattern of sleep.py's refusals)."""
        on = [k for k, v in switches.items() if v is not None]
        if on:
            raise ValueError(f"sleep_route is a separate condition: not with {on}")

    def sleep(self, steps: int | None = None):
        """Replay every stored episode, in proportion to its current strength, into the slow synapses
        (brain/sleep.py: interleaved with ordinary text under the KL guard). Returns the per-step losses."""
        self.last_hold_record = None   # MSH: never carry a previous night's record (review 12-03)
        self.last_reply_hold_record = None
        self.last_block_recog_record = None
        self.last_basin_record = None
        if not self.hippocampus.episodes:
            return []
        if self.dream_nights is not None:   # DN: the dream night replaces the episode replay (default OFF: never entered)
            losses = self._dream_night(steps)
            self._note_plastic_dtype()
            return losses
        if self.meta.get("dream_nights") is not None:
            raise ValueError(f"{self.home} slept dream nights (meta dream_nights); an episode-replay night is refused "
                             f"(open it with dream_nights='rebuild')")
        plastic = self._plastic()
        self._rc_made_plastic = False   # a night ran: the shipped adapter-save rule from here on
        self._note_plastic_dtype()
        if self.synapse_blocks is not None and len(plastic.blocks) >= BLOCK_CAP:
            raise RuntimeError(f"synapse_blocks: {len(plastic.blocks)} blocks = BLOCK_CAP; no block recycling (prereg "
                               f"prerequisite (d) missing)")
        if self.sleep_downscale is not None and self.downscale_when == "before":   # M-scale: the cut before replay (no RNG)
            self._night_budget(plastic)
        now = clock.now()
        # replay what the hippocampus encoded (speaker line as read at storage time)
        night_eps = self._night_episodes()
        n_steps = steps or self.sleep_cfg["steps"]
        if self.block_recog is not None:   # RGR: before replay and before any RNG fork (it draws none)
            self.last_block_recog_record = self._recognise_blocks(plastic, night_eps)
        if self.replay_release is not None:
            night_eps, n_steps = self._release(plastic, night_eps, n_steps)
        if self._replay_priority is None:
            eps = [(f"{e.text}\n\n", self.hippocampus.effective_strength(e, now)) for e in night_eps]
        else:
            eps = self._prioritised_replay(plastic, night_eps, now)
        sar = None
        if self.sleep_assembly_replay is not None:   # SAR: the store's own pair table, before replay (no RNG drawn)
            self.last_assembly_replay_record = None
            eps, sar = self._assembly_replay(night_eps, eps)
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
        g_kw = {}
        if self.slept_gate is not None:   # ACS-2: negatives selected before the replay RNG fork (no RNG drawn)
            self.last_slept_gate_record = None
            pairs, neg_rec = self._slept_gate_negatives(night_eps)
            guard = list(guard) + pairs
            mode = self.slept_gate
            if mode != "ungated" and plastic.slept_gate is None:
                plastic.attach_gate(GATE_FEATURE[mode], self.sleep_seed + GATE_SEED_OFFSET)
            donors = None
            if mode == "wkv_frame":   # the fixed derangement: the next non-permanent episode in the list, cyclically
                # eps[k] must be night_eps[k]'s replay text (permanence is read by index); sleep_extra entries are not
                # episodes: they neither donate nor receive a donor
                n_ep = len(night_eps)
                if len(eps) - len(self.sleep_extra) != n_ep or any(
                        eps[k][0] != f"{night_eps[k].text}\n\n" for k in range(n_ep)):
                    raise RuntimeError("slept_gate='wkv_frame': the replay list is not aligned with the night's episodes")
                perm = [bool(night_eps[k].permanent) for k in range(n_ep)]
                nonp = [k for k in range(n_ep) if not perm[k]]
                if len(nonp) < 2:
                    raise ValueError("slept_gate='wkv_frame' needs at least two non-permanent episodes (a donor that "
                                     "is not the episode itself)")
                donors = [None] * len(eps)
                for a, k in enumerate(nonp):
                    donors[k] = nonp[(a + 1) % len(nonp)]
            g_kw = {"slept_gate": {"mode": mode, "donors": donors}, "gate_lr": GATE_LR, "slept_gate_out": {}}
        ws_kw = {}
        if self.sleep_write_stream is not None:   # HSW: own RNG fork for the split points (replay/keep/guard draws unchanged)
            ws_kw = {"write_stream": {"split": self.sleep_split, "heard_gain": self.heard_gain,
                                      "seed": self.sleep_seed + self.meta.get("sleeps", 0) + HSW_SEED_OFFSET},
                     "write_stream_out": {}}
        replay, b_rec = replay_into_cortex, None
        if self.sleep_rule is not None:   # write-layer EXPLORE: the forward-only rule replaces the gradient night
            if guard or trace is not None:
                raise RuntimeError("sleep_rule: the night has guard texts or a trace (a gradient-night lever is on)")
            replay = self._kv_night
        if self.sleep_basin_homeostasis is not None:   # BSH meter: dreams at night start (own forks), read-only trace hook
            from brain import basin_meter
            b_rec = {}
            replay = basin_meter.wrap(replay_into_cortex, basin_meter.prepare(
                self, basin_meter.night_seed(self.sleep_seed, self.meta.get("sleeps", 0))), b_rec)
        if self.sleep_wrap is not None:   # harness diagnostic only (ORACLE arms); None = the night unchanged
            replay = self.sleep_wrap(replay)
        if self.sleep_habit_contract:   # XCR: the cycles (default OFF: never entered)
            if guard or trace is not None or replay is not replay_into_cortex:
                raise RuntimeError("sleep_habit_contract: the night has guard texts, a trace or a replaced replay")
            with torch.random.fork_rng(devices=[]):
                losses = self._habit_contract_night(plastic, base, eps, night_eps, generic, n_steps)
        else:
          with torch.random.fork_rng(devices=[]):
            losses = replay(plastic, base, u_eps if u_kw else f_eps if f_kw else eps, generic, steps=n_steps,
                                        lr=self.sleep_cfg["lr"], kl_weight=self.sleep_cfg["kl_weight"],
                                        seed=self.sleep_seed + self.meta.get("sleeps", 0),
                                        log=self.sleep_log, guard=guard, trace=trace, **u_kw, **h_kw, **f_kw, **r_kw,
                                        **({"gain_lr": GAIN_LR} if self.synapse_blocks is not None else {}), **g_kw, **ws_kw)
        if ws_kw:   # HSW: the night's engagement record (read-out file, never loaded)
            self.last_write_stream_record = {"night": self.meta.get("sleeps", 0) + 1, "n_steps": n_steps,
                                             **ws_kw["write_stream_out"]}
            self._write_json(f"write_stream_night{self.last_write_stream_record['night']}.json",
                             self.last_write_stream_record)
        if g_kw:   # ACS-2: the night's record (read-out file, never loaded); the day buffer is consumed
            self.last_slept_gate_record = self._slept_gate_record(neg_rec, g_kw["slept_gate_out"], n_steps)
            self._write_json(f"slept_gate_night{self.last_slept_gate_record['night']}.json", self.last_slept_gate_record)
            self._lived_turns = []
        if b_rec is not None:   # kept in memory and written beside the night (a read-out file; nothing reads it back)
            self.last_basin_record = {"night": self.meta.get("sleeps", 0) + 1, **b_rec}
            self._write_json(f"basin_meter_night{self.last_basin_record['night']}.json", self.last_basin_record)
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
        if sar is not None:   # SAR: the draws the boost moved (sleep.py's own draw sequence, recomputed; no RNG drawn)
            self.last_assembly_replay_record = self._assembly_replay_record(sar, eps, len(generic), n_steps)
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
        if self.sleep_dream_renorm is not None:   # DCR: dream-contrast renormalisation, own RNG fork (default OFF: never entered)
            self._dream_renorm_night(plastic, base)
        self.meta["sleeps"] = self.meta.get("sleeps", 0) + 1
        self.meta["last_sleep"] = clock.now()
        if self.synapse_blocks == "night":   # the night's synapses become structure; fresh factors from their own generator
            gen = torch.Generator().manual_seed(self.sleep_seed + self.meta["sleeps"])
            plastic.freeze_block(gen, cap=BLOCK_CAP, label=f"night{self.meta['sleeps']}")
        if self.sleep_route is not None:   # CDS attachment map: a no-grad read over the replayed episodes (no RNG)
            keep_texts = [g if isinstance(g, str) else g[0] for g in generic]
            self.last_deposit_record = {"night": self.meta["sleeps"], "route": self.sleep_route,
                                        **deposit_map(plastic, base, [e[0] for e in eps], keep_texts)}
        self._adapters_dirty = True
        self.cortex.refresh()
        if self.expression_mode is not None:
            from brain.erm import CALIB_KINDS
            if self._erm_kind in CALIB_KINDS:
                self.erm_calibrate()   # the night's criterion: the frozen cortex's own dreams (own RNG fork, no synapse)
        if self._rc is not None and self._rc.tie is not None:   # Brain(recall_assembly_tie): the night builds the pair
            # table of the store as it stands (adapters-off reads from the birth base; no RNG), kept in recall_stats
            self.assembly_tie["night"] = self._rc.tie.night_build(self._rc, self.hippocampus, self.base,
                                                                  self.meta["sleeps"])
            self.assembly_tie["nights_built"] += 1
        if self._rc is not None and self._rc.schema:   # Brain(recall_schema): the night links the lived episodes (no RNG)
            from brain import recall_schema as _rs
            self.last_schema_record = _rs.night_links(self._rc, self.hippocampus, self.base, self.meta["sleeps"])
            self.recall_schema_info["nights_built"] += 1
        if self.morning_gist is not None:   # MG: the night's last act, after the synapses moved (greedy: no RNG)
            self._gist_build(now)
        return losses

    def _habit_contract_night(self, plastic, base, eps, night_eps, generic, n_steps):
        """Brain(sleep_habit_contract=True): the night as XCR_CYCLES sequential replay cycles over disjoint seeded thirds of the
        non-permanent episodes (permanent texts and sleep_extra in every cycle), then the habit contraction
        (brain/habit_contract.py). The partition draws from its own Random (seed sleep_seed + sleeps + XCR_SEED_OFFSET)."""
        from brain import habit_contract as HC
        n_ep, K = len(night_eps), XCR_CYCLES
        if len(eps) - len(self.sleep_extra) != n_ep or any(eps[k][0] != f"{night_eps[k].text}\n\n" for k in range(n_ep)):
            raise RuntimeError("sleep_habit_contract: the replay list is not aligned with the night's episodes")
        if n_steps < K:
            raise ValueError(f"sleep_habit_contract needs at least {K} steps")
        nonp = [k for k in range(n_ep) if not night_eps[k].permanent]
        if len(nonp) < K:
            raise ValueError(f"sleep_habit_contract needs at least {K} non-permanent episodes")
        nonp = random.Random(self.sleep_seed + self.meta.get("sleeps", 0) + XCR_SEED_OFFSET).sample(nonp, len(nonp))
        parts = [sorted(nonp[c::K]) for c in range(K)]
        always = [k for k in range(n_ep) if night_eps[k].permanent]
        seed0 = self.sleep_seed + self.meta.get("sleeps", 0)
        per = n_steps // K
        snaps, losses = [HC.products(plastic)], []
        for c in range(K):
            idx = sorted(parts[c] + always)
            sub = [eps[k] for k in idx] + list(eps[n_ep:])
            steps_c = per if c < K - 1 else n_steps - per * (K - 1)
            losses += replay_into_cortex(plastic, base, sub, generic, steps=steps_c, lr=self.sleep_cfg["lr"],
                                         kl_weight=self.sleep_cfg["kl_weight"], seed=seed0 + c * XCR_CYCLE_STRIDE,
                                         log=self.sleep_log)
            snaps.append(HC.products(plastic))
        modes = HC.cycle_common_modes(snaps, plastic.rank if hasattr(plastic, "rank") else 8)
        norm_before = plastic.adapter_norm()
        crec = HC.contract(plastic, modes)
        s_ = HC.summary(modes)
        self.last_habit_contract_record = {
            "night": self.meta.get("sleeps", 0) + 1, "cycles": K, "steps": n_steps, "cycle_sizes": [len(p) for p in parts],
            "n_permanent": len(always), "norm_before": norm_before, "norm_after": plastic.adapter_norm(),
            "rho_overall": s_["rho_overall"], "rho_t_weighted": s_["rho_t_weighted"], "rho_t_mean": s_["rho_t_mean"],
            "engaged": s_["rho_t_mean"] > 0, "per_key": s_["per_key"]}
        self._write_json(f"habit_contract_night{self.last_habit_contract_record['night']}.json", self.last_habit_contract_record)
        return losses

    def _kv_night(self, plastic, base, eps, generic, *, steps, seed, log=None, **_unused):
        """Brain(sleep_rule="kv"): one forward-only key-value night (kv_write.kv_night, instrument off) on the value path
        of sleep_rule_kw["layers"]; called by sleep() in place of replay_into_cortex with the same arguments (lr,
        kl_weight, guard and trace belong to the gradient night and are not used). The record (engagement: the layers'
        value-path norms before and after, whether they changed, the rule's own counts) goes to last_write_record and
        <home>/kv_write_night<N>.json. Returns [] (no gradient steps)."""
        import time as _time
        from brain.experiments.kv_write import kv_night
        kw = dict(self.sleep_rule_kw)
        layers = kw["layers"]

        def norms():
            with torch.no_grad():
                return {str(L): float((plastic.A_v[str(L)] @ plastic.B_v[str(L)]).norm()) for L in layers}
        before = norms()
        t0 = _time.time()
        info = {}
        kv_night(plastic, base, eps, generic, grad_steps=steps, seed=seed, log=log, info=info, instrument=False, **kw)
        after = norms()
        night = self.meta.get("sleeps", 0) + 1
        rec = {"night": night, "rule": "kv", "rule_kw": kw, "n_episodes": len(eps), "seconds": round(_time.time() - t0, 1),
               "value_norm_before": before, "value_norm_after": after,
               "changed": any(abs(after[k] - before[k]) > 0 for k in after), **info}
        self.last_write_record = rec
        self._write_json(f"kv_write_night{night}.json", rec)
        return []

    def _assembly_replay(self, night_eps, eps) -> tuple:
        """Brain(sleep_assembly_replay=K) at the start of a night: the store's pair table (assembly_tie.store_table, the
        chooser's own reads and statistics; torch RNG forked, nothing else drawn) and, for every assembly, its NEWER
        member's replay weight x (1 + K). eps must be night_eps' replay list, aligned by index. -> (eps, record);
        the record's private '_w_off' (the weights without the boost) is consumed by _assembly_replay_record."""
        K = int(self.sleep_assembly_replay)
        rec = {"night": self.meta.get("sleeps", 0) + 1, "K": K, "on": False, "reason": None, "n_episodes": 0,
               "pairs": 0, "assemblies": 0, "boosted": [], "_w_off": [w for _, w in eps]}
        if self._rc is None:
            rec["reason"] = f"needs recall_choice 'hwq' or 'hwq_led' (resolved: {self.recall_choice!r})"
            return eps, rec
        store = self.hippocampus.episodes
        if not store:
            rec["reason"] = "empty store"
            return eps, rec
        if len(eps) != len(night_eps) or any(eps[k][0] != f"{night_eps[k].text}\n\n" for k in range(len(night_eps))):
            raise RuntimeError("sleep_assembly_replay: the replay list is not aligned with the night's episodes")
        import time
        from brain import assembly_tie as _at
        t0 = time.perf_counter()
        with torch.random.fork_rng(devices=[]):
            _, _, created, (tab, asm, _) = _at.store_table(self._rc, store, self.base)
        pos = {id(e): k for k, e in enumerate(night_eps)}
        eps = list(eps)
        boosted = []
        for new, old, z in _at.newer_members(tab, asm, created):
            k = pos.get(id(store[new]))
            row = {"idx": new, "partner": old, "z": round(z, 4), "text": store[new].text[:60],
                   "partner_text": store[old].text[:60], "replayed": k is not None}
            if k is not None:   # a silent newer member stays out of the night (as any silent episode)
                t, w = eps[k]
                eps[k] = (t, w * (1 + K))
                row.update(weight_off=w, weight_on=w * (1 + K), replay_pos=k)
            boosted.append(row)
        rec.update(on=True, n_episodes=len(store), pairs=len(tab), assemblies=len(asm), boosted=boosted,
                   build_s=round(time.perf_counter() - t0, 4))
        return eps, rec

    def _assembly_replay_record(self, sar: dict, eps, n_generic: int, n_steps: int) -> dict:
        """SAR's night record: per boosted newer member its replay draws with and without the boost (sleep.py's draw
        sequence for this night's seed: replay_strength.replay_counts), and the total extra replay count."""
        from brain.replay_strength import replay_counts
        rec = {k: v for k, v in sar.items() if k != "_w_off"}
        rec["steps"] = n_steps
        rows = [r for r in rec["boosted"] if r.get("replay_pos") is not None]
        if rows and n_generic >= 1:
            seed = self.sleep_seed + self.meta.get("sleeps", 0)
            w_off = sar["_w_off"] + [w for _, w in eps[len(sar["_w_off"]):]]   # sleep_extra entries, unchanged
            c_on = replay_counts([w for _, w in eps], n_generic, n_steps, seed)
            c_off = replay_counts(w_off, n_generic, n_steps, seed)
            for r in rows:
                r["draws_on"], r["draws_off"] = c_on[r["replay_pos"]], c_off[r["replay_pos"]]
            rec["extra_replay"] = sum(r["draws_on"] - r["draws_off"] for r in rows)
        else:
            rec["extra_replay"] = 0
        return rec

    def _recognise_blocks(self, plastic, night_eps) -> dict:
        """Recognition-gated reinstatement (Brain(block_recog="onset")): see the switch's docstring."""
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

    # ---- ACS-2 slept gate (switch, default OFF) ----
    # Host exclusion set (declared scaffold: a teacher label, SCAFFOLDS.md "negative selection and hold"): stripped texts
    # of told-item questions and read rows that may never become a negative. Set by the harness before the day (a class
    # attribute, so life.live_day's own Brain sees it); default empty; ignored when the switch is off.
    slept_gate_exclude = frozenset()
    # ACS-2 test seam (0.1B tests only, as _reply_hold_select_all): B* and the permanent-winner guard are not read; only the
    # host exclusion applies. Never set in a run.
    _slept_gate_select_all = False
    # ENGAGED thresholds (prereg section 6, lens a)
    SLEPT_GATE_STD_MIN = 0.02
    SLEPT_GATE_GAP_MIN = 0.05
    SLEPT_GATE_MIN_KEPT = 4

    def _slept_gate_negatives(self, night_eps) -> tuple:
        """ACS-2 negatives, once per night at night start (prereg section 2): each buffered heard turn is dropped when B*
        fires on it or its strength-weighted winner is permanent (sirh_stage0r.select, the SIRH U selection, B*'s 1.5B
        bar, use counters restored), or when its stripped text is in slept_gate_exclude; each kept turn t becomes the
        guard pair ("User:", " " + t). -> (pairs, record). No RNG is drawn. night_eps is accepted for the record only."""
        from brain import recollection
        excl = {str(t).strip() for t in self.slept_gate_exclude}
        bar = None if self._slept_gate_select_all else recollection.BAR_BY_SIZE["1.5b"]
        rows, pairs = [], []
        if bar is not None:
            from brain.experiments import sirh_stage0r as S0R
        for t in self._lived_turns:
            row = {"text": t, "continuation_source": "heard_text", "host_excluded": t.strip() in excl}
            if bar is None:
                row.update({"bstar_fire": None, "rho": None, "pwin": None})
            else:
                sel = S0R.select(self, t, bar)
                row.update({"bstar_fire": sel["fire"], "rho": sel["rho"], "pwin": sel["pwin"]})
            if row["bstar_fire"]:
                row["reason"] = "bstar"
            elif row["pwin"]:
                row["reason"] = "permanent"
            elif row["host_excluded"]:
                row["reason"] = "host"
            else:
                row["reason"] = "kept"
                pairs.append(("User:", " " + t))
            row["kept"] = row["reason"] == "kept"
            rows.append(row)
        rec = {"selection": "host exclusion only (0.1B test seam)" if bar is None else f"B* bar {bar} + permanent winner",
               "n_lived": len(rows), "n_bstar_excluded": sum(r["reason"] == "bstar" for r in rows),
               "n_permanent_excluded": sum(r["reason"] == "permanent" for r in rows),
               "n_host_excluded": sum(r["reason"] == "host" for r in rows), "n_kept": len(pairs),
               "kept_texts": [r["text"] for r in rows if r["kept"]], "rows": rows,
               "exclusion_set": sorted(excl), "continuation_source": "heard_text", "n_night_episodes": len(night_eps)}
        return pairs, rec

    def _slept_gate_record(self, neg_rec: dict, out: dict, n_steps: int) -> dict:
        """ACS-2 night record with the ENGAGED read (prereg section 6, lens a)."""
        mode = self.slept_gate
        rec = {"night": self.meta.get("sleeps", 0) + 1, "mode": mode, "steps_n": n_steps,
               "sleep_seed": self.sleep_seed + self.meta.get("sleeps", 0), "negatives": neg_rec, **out}
        kl = [v for v in out.get("guard_kl", [])]
        late = [v for v in kl[len(kl) // 2:] if v is not None]
        rec["late_guard_kl_mean"] = (sum(late) / len(late)) if late else None
        reads = out.get("reads") or []
        last = reads[-1] if reads else None
        D = None
        checks = {}
        if mode == "ungated":
            checks = {"kept_ge_4": neg_rec["n_kept"] >= self.SLEPT_GATE_MIN_KEPT,
                      "late_guard_kl_pos": rec["late_guard_kl_mean"] is not None and rec["late_guard_kl_mean"] > 0}
        else:
            rm = last["replay"]["mean"] if last else None
            nm = last["negatives"]["mean"] if last else None
            D = None if rm is None or nm is None else rm - nm
            gn = out.get("grad_norm", {})
            g0, gl = gn.get("0") or {}, gn.get(str(n_steps - 1)) or {}
            checks = {"i_std": last is not None and last.get("all_std") is not None
                      and last["all_std"] >= self.SLEPT_GATE_STD_MIN,
                      "ii_gap": D is not None and nm <= rm - self.SLEPT_GATE_GAP_MIN + 1e-9,
                      "iii_W": (out.get("W_norm") or 0) > 0 and (g0.get("W") or 0) > 0 and (gl.get("W") or 0) > 0}
            if GATE_FEATURE[mode] == "wkv":   # q's gradient is exactly 0 at step 0 (W = 0): read at the last step
                checks["iii_q"] = (out.get("q_norm") or 0) > 0 and (gl.get("q") or 0) > 0
            if mode == "wkv_frame":
                checks["frame_override"] = (out.get("override_forwards", 0) > 0
                                            and out.get("override_forwards") == out.get("nonpermanent_replay_forwards"))
        rec["D"] = D
        rec["engagement"] = checks
        rec["engaged"] = bool(checks) and all(checks.values())
        return rec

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

    def _frame_bind_episodes(self, eps, night_eps, mode: str | None = None) -> tuple:
        """HFC: (text, strength, onset, end, prefix) per night episode and per-episode facts for the record. Eligible: the
        text is a non-permanent "other"-source episode starting "User: " (matched on the night text). end = the token
        index where the user line ends (its first "\n\n"), so the tail [onset, end) never holds the brain's reply;
        onset = _news_onsets on the user line + its separator token (UCD's rule; equal to UCD's onset for a user-line-only
        episode), kept only when it falls after the "User:" frame tokens. prefix = the brain's speaking frame
        (self._asst) + the pre-onset tokens ("bind"), the unchanged "User:" frame + pre-onset tokens ("bind_user"), None
        ("mask"). mode (None = the switch's own, self._frame_bind; dream_nights "rebuild_mix_mask" passes "mask"). No RNG is
        drawn."""
        mode = self._frame_bind if mode is None else mode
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
            pre = None if mode == "mask" else (asst + ids[n_frame:o] if mode == "bind" else ids[:o])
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

    def _dream_renorm_night(self, plastic, base, kappa=None, apply=True):
        """DCR (Brain(sleep_dream_renorm=kappa)): see brain/dream_renorm.py. Reads the stored lived lines, dreams, tags the
        SVD components and rewrites the adapters. Record: last_dream_renorm_record and <home>/dream_renorm_night<N>.json.
        kappa/apply are for the Step-0 harness only (apply=False: read the tags, rewrite nothing, write no file)."""
        import time
        from brain import dream_renorm as DR
        t0 = time.time()
        night = self.meta.get("sleeps", 0) + 1
        lines = []
        for e in self.hippocampus.episodes:
            if e.permanent or not e.text.startswith("User: "):
                continue
            t = e.text.split("\n\n")[0].removeprefix("User: ").strip()
            if t:
                lines.append(t)
        pipe = plastic.cortex.pipe
        ep_ids = [pipe.encode(f"{e.text}\n\n") for e in self.hippocampus.episodes]
        was = plastic.enabled
        grad_was = torch.is_grad_enabled()
        try:
            dreams = DR.dream_items(self, plastic, base, lines, self.sleep_seed + night - 1 + DR.DCR_OFFSET)
            torch.set_grad_enabled(True)
            rec = DR.renormalise(plastic, base, dreams, ep_ids, self.sleep_dream_renorm if kappa is None else kappa,
                                 apply=apply)
            rec["_dreams"] = dreams if not apply else None
        finally:
            plastic.enabled = was
            torch.set_grad_enabled(grad_was)
        rec.update(night=night, n_lines=len(lines), seconds=round(time.time() - t0, 1),
                   engaged=rec["n_cut"] > 0)
        if not apply:
            return rec
        rec.pop("_dreams", None)
        self.last_dream_renorm_record = rec
        self._write_json(f"dream_renorm_night{night}.json", rec)
        if self.sleep_log:
            self.sleep_log(f"DCR: night {night} cut {rec['n_cut']}/{rec['n_components']} norm "
                           f"{rec['norm_before']:.1f}->{rec['norm_after']:.1f} dreams {rec['n_dreams']}")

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
            if getattr(e, "supersedes", None):   # L1: written only when the episode superseded something
                index[-1]["supersedes"] = e.supersedes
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
        if self.sleep_dream_renorm is not None:
            meta["sleep_dream_renorm"] = self.sleep_dream_renorm
        else:
            meta.pop("sleep_dream_renorm", None)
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
        if self.sleep_route is not None:
            meta["sleep_route"] = self.sleep_route
            meta["deposit_rank"] = self.deposit_rank
        else:
            meta.pop("sleep_route", None)
            meta.pop("deposit_rank", None)
        if self.slept_gate is not None:   # ACS-2: the value only when set (an OFF home is written without the key)
            meta["slept_gate"] = self.slept_gate
        else:
            meta.pop("slept_gate", None)
        if self.supersede is not None:   # L1: the value only when set (an OFF home is written without the key)
            meta["supersede"] = list(self.supersede)
        else:
            meta.pop("supersede", None)
        if self.turn_labels is not None:   # the value only when on (an OFF home is written without the key)
            meta["turn_labels"] = list(self.turn_labels)
        else:
            meta.pop("turn_labels", None)
        if self.reader_info is not None:   # TU D3-B: the merged reader's identity, only when set (an OFF home has no key)
            meta["reader"] = {k: self.reader_info[k] for k in ("sha256", "path", "rank", "layers", "lost_max", "lost_mean", "dtype")}
        else:
            meta.pop("reader", None)
        if self.corefer_supersede is not None:   # r1_math2: the value only when set (an OFF home has no key)
            meta["corefer_supersede"] = dict(self.corefer_supersede)
        else:
            meta.pop("corefer_supersede", None)
        ds = getattr(self, "default_stack", None) or {}
        ir_default = ds.get("on") and "inner_recollection" in ds.get("defaulted", ())
        if self.inner_recollection is not None and not ir_default:   # IR: the value only when GIVEN (an OFF home, and
            #   a home on the default stack, are written without the key: a reopen resolves the default again)
            meta["inner_recollection"] = dict(self.inner_recollection)
        else:
            meta.pop("inner_recollection", None)
        self._write_json("meta.json", meta)
        if self.carry_state:   # CS: the working state goes with the home (never written with the switch off)
            self._carry_save()
        if self.slept_gate is not None:   # ACS-2 day buffer (heard text only); never written with the switch off
            self._write_json(LIVED_FILE, list(self._lived_turns))
        if self._rc is not None:   # Brain(recall_choice): the online statistics (never written with the switch off)
            self._rc.stats.save(self.home)
        p = self.cortex.plastic
        if p is not None and (self._adapters_dirty or (not os.path.exists(os.path.join(self.home, ADAPTERS))
                                                       and not self._rc_made_plastic)):
            tmp = os.path.join(self.home, ADAPTERS + ".tmp")
            blob = {"rank": self.adapter_rank, "layers": p.layers,
                    "adapters": {k: v.detach().cpu() for k, v in p.state_dict().items()}}
            if len(getattr(p, "blocks", ())):   # synapse blocks: their states (held / trainable / label) beside the state_dict
                blob["blocks"] = p.blocks_state()
            if getattr(p, "A_d", None) is not None:   # CDS: the deposit factors are rebuilt from this before loading
                blob["deposit_rank"] = p.deposit_rank
                blob["deposit_mode"] = p.deposit_mode
            if getattr(p, "slept_gate", None) is not None:   # ACS-2: the gate is attached from this before loading
                blob["slept_gate"] = p.gate_feature
            torch.save(blob, tmp)
            os.replace(tmp, os.path.join(self.home, ADAPTERS))
            self._adapters_dirty = False

    _adapters_dirty = False
    carry_state = False   # class default: an object built without __init__ (a test stub) is OFF
    morning_gist = None   # class default (MG): OFF
    _gist = None          # MG: set by _gist_load(); None until then (the birth inquiry lesson can hear() before it)
    _gist_state = None
    remind_every_turn = None   # class default (RM): OFF
    remind_gold = None
    dream_nights = None   # class default (DN): OFF
    think_rescue = None   # class default (TR): OFF
    _tr_log = None        # TR: this turn's rescued speak calls
    _tr_draft = False     # TR: inside the blend's silent draft (never rescued: it is read, not said)
    last_dream_record = None

    # ---- dream nights (Brain(dream_nights="rebuild"); brain/dream_nights.py) ----
    # the levers a dream night cannot run with (design section 9 item 3, plus the other episode-replay night levers)
    DN_CLASH = ("sleep_rule", "_reply_hold", "sleep_habit_contract", "sleep_write_stream", "_uncoupled", "_frame_bind",
                "_keep_bank_mode", "synapse_blocks", "sleep_dream_renorm", "sleep_downscale", "carry_state", "morning_gist",
                "sleep_route", "slept_gate", "_sleep_hold", "replay_release", "near_miss", "sleep_rehearse",
                "sleep_assembly_replay", "_replay_priority", "sleep_basin_homeostasis", "sleep_trace", "expression_mode",
                "replay_strengthen", "strength_setpoint", "block_recog", "teacher_context")

    def _dn_check_clash(self):
        on = [k.lstrip("_") for k in self.DN_CLASH if getattr(self, k, None) not in (None, False, 0)]
        if on:
            raise ValueError(f"dream_nights is a separate night: not with {on}")

    def _dream_night(self, steps: int | None = None):
        """Brain(dream_nights="rebuild"): one dream night (brain/dream_nights.run_night) inside its own RNG forks, then the
        night's shared tail (meta, adapters dirty, the live cortex refreshed, the recall-choice night builds)."""
        import numpy as np
        from brain import dream_nights as _dn
        self._dn_check_clash()   # also the levers a home restored in load()
        dn = self.meta.get("dream_nights")
        if dn is not None and dn.get("reader") != (None if self.reader_info is None else self.reader_info["sha256"]):
            raise ValueError(f"{self.home}: dream nights ran on reader {str(dn.get('reader'))[:12]}, not this one: refused")
        plastic = self._plastic()
        self._rc_made_plastic = False
        now = clock.now()
        nps = np.random.get_state()
        pys = random.getstate()
        devs = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        try:
            with torch.random.fork_rng(devices=devs):
                losses, rec = _dn.run_night(self, plastic, now, log=self.sleep_log, steps=steps)
        finally:
            np.random.set_state(nps)
            random.setstate(pys)
        self.last_dream_record = rec
        self._write_json(_dn.RECORD_FILE.format(rec["night"]), rec)
        self.meta["sleeps"] = self.meta.get("sleeps", 0) + 1
        self.meta["last_sleep"] = clock.now()
        self._adapters_dirty = True
        self.cortex.refresh()
        if self._rc is not None and self._rc.tie is not None:   # as sleep(): the night's pair table
            self.assembly_tie["night"] = self._rc.tie.night_build(self._rc, self.hippocampus, self.base,
                                                                  self.meta["sleeps"])
            self.assembly_tie["nights_built"] += 1
        if self._rc is not None and self._rc.schema:
            from brain import recall_schema as _rs
            self.last_schema_record = _rs.night_links(self._rc, self.hippocampus, self.base, self.meta["sleeps"])
            self.recall_schema_info["nights_built"] += 1
        return losses

    # ---- every-turn reminding (Brain(remind_every_turn=...); _scratch_rm/BARS.md) ----
    @staticmethod
    def _remind_cfg(v):
        if v is None or v is False:
            return None
        if isinstance(v, str):
            v = {"mode": v}
        if isinstance(v, dict):
            bad = set(v) - {"mode", "z"}
            if bad:
                raise ValueError(f"remind_every_turn: unknown keys {sorted(bad)} (keys: mode, z)")
            cfg = {"mode": v.get("mode"), "z": v.get("z")}
            if cfg["mode"] not in ("natural", "oracle"):
                raise ValueError(f"remind_every_turn mode must be 'natural' or 'oracle', not {cfg['mode']!r}")
            if cfg["z"] is not None and (isinstance(cfg["z"], bool) or not isinstance(cfg["z"], (int, float))):
                raise ValueError(f"remind_every_turn z must be a number or None, not {cfg['z']!r}")
            if cfg["z"] is not None and cfg["mode"] != "natural":
                raise ValueError("remind_every_turn z is a natural-mode bar")
            return cfg
        raise ValueError(f"remind_every_turn must be None, 'natural', 'oracle' or a dict, not {v!r}")

    def _remind_gold_idx(self, texts: list) -> dict:
        """The C2 gold of a cue (_scratch_uc/run_arms.py Oracle): the non-permanent stored episodes whose text contains a gold
        telling, ordered by telling (oldest first); primary = the newest episode of the last telling found (else of any)."""
        eps = self.hippocampus.episodes
        found, missing = {}, []
        for t in texts:
            hit = [i for i, e in enumerate(eps) if not e.permanent and t in e.text]
            if hit:
                found[t] = hit
            else:
                missing.append(t)
        order = []
        for t in texts:
            for i in found.get(t, []):
                if i not in order:
                    order.append(i)
        primary = (max(found[texts[-1]]) if texts and texts[-1] in found else max(order)) if order else None
        return {"idx": order, "primary": primary, "missing": len(missing), "n_texts": len(texts)}

    def _remind_pick(self, text: str) -> tuple:
        """The hippocampus's own choice on the heard turn as cue, over the non-permanent episodes, with no side effect on
        any episode (no use update) and no RNG: HWQ + rule D (z0 = cfg z or the chooser's) when the brain has a recall
        chooser, else the shipped strength-weighted competition at the question bars. -> (index or None, z, score, n_cand)."""
        h = self.hippocampus
        perm = tuple(i for i, e in enumerate(h.episodes) if e.permanent)
        n = len(h.episodes) - len(perm)
        if n <= 0:
            return None, None, None, 0
        z0 = self.remind_every_turn.get("z")
        if self._rc is not None:
            rc = self._rc
            saved = rc.z0
            if z0 is not None:
                rc.z0 = float(z0)
            try:
                j, inf = rc.choose(h, self.base, text, "User", perm)
            finally:
                rc.z0 = saved
            z, sc = inf.get("z"), inf.get("score")
            return j, (None if z is None else round(float(z), 4)), (None if sc is None else round(float(sc), 4)), n
        score = h.scores(self.cortex, self.base, text).clone()
        for i in perm:
            score[i] = -1e9
        order = torch.argsort(score, descending=True)
        best = int(order[0])
        runner = float(score[order[1]]) if n > 1 else -1.0
        fire = float(score[best]) >= h.FAMILIARITY and float(score[best]) - runner >= h.MARGIN
        return (best if fire else None), None, round(float(score[best]), 4), n

    def _remind(self, text: str, info: dict, ep, active):
        """RM on one speaking turn (see __init__): -> the speaking state; info["remind"] = the record."""
        cfg, h = self.remind_every_turn, self.hippocampus
        eps = h.episodes
        own = None if ep is None else next((i for i, e in enumerate(eps) if e is ep), None)
        rec = {"mode": cfg["mode"], "fired": False, "source": "none", "idx": own, "z": None, "score": None, "n_cand": 0,
               "natural_idx": own, "text": None if ep is None else ep.text[:80]}
        if ep is not None:
            rec["source"] = "recall"
        elif info.get("inquiry"):
            rec["source"] = "inquiry"
        elif info.get("self_belief"):
            rec["source"] = "self_belief"
        texts = None if self.remind_gold is None else self.remind_gold.get(text.strip())
        gold = self._remind_gold_idx(texts) if texts is not None and h.enabled else None
        if cfg["mode"] == "oracle":
            if gold is not None and gold["idx"]:
                p = gold["primary"]
                st = h.reinstate(self.cortex, self.state, eps[p])
                for i in gold["idx"]:
                    if i != p:
                        st = self.cortex.add_delta(st, eps[i].delta, h.GAIN)
                active = st
                rec.update(fired=True, source="oracle", idx=p, text=eps[p].text[:80], n_gold=len(gold["idx"]))
        elif rec["source"] == "none" and h.enabled and eps:
            j, z, sc, n = self._remind_pick(text)
            rec.update(z=z, score=sc, n_cand=n)
            if j is not None:
                active = h.reinstate(self.cortex, self.state, eps[j])
                rec.update(fired=True, source="remind", idx=j, text=eps[j].text[:80])
        if gold is not None:
            rec.update(gold_idx=gold["idx"], gold_missing=gold["missing"], gold=rec["idx"] in gold["idx"],
                       natural_is_gold=own in gold["idx"])
        info["remind"] = rec
        return active

    # ---- the morning gist (Brain(morning_gist=...); _scratch_mg/BARS.md) ----
    @staticmethod
    def _gist_cfg(v):
        if v is None or v is False:
            return None
        if v is True:
            return dict(GIST_DEFAULTS)
        if isinstance(v, dict):
            bad = set(v) - set(GIST_DEFAULTS)
            if bad:
                raise ValueError(f"morning_gist: unknown keys {sorted(bad)} (keys: {sorted(GIST_DEFAULTS)})")
            cfg = {**GIST_DEFAULTS, **v}
            if not all(isinstance(cfg[k], int) and cfg[k] > 0 for k in cfg):
                raise ValueError(f"morning_gist: cap and read_cap must be positive ints, not {cfg}")
            return cfg
        raise ValueError(f"morning_gist must be False, True or a dict, not {v!r}")

    def _gist_build(self, now: float):
        """Write tonight's gist from scratch: the consolidated live cortex reads the non-permanent night episodes from the birth
        state (strongest first until read_cap tokens, presented in storage order) and the GIST_WRITE cue, then speaks greedily."""
        enc = self.raw_cortex.pipe.encode
        eps = [e for e in self._night_episodes() if not e.permanent]
        order = sorted(range(len(eps)), key=lambda i: (-self.hippocampus.effective_strength(eps[i], now), i))
        keep, used = set(), 0
        for i in order:
            n = len(enc(f"{eps[i].text}\n\n"))
            if used + n > self.morning_gist["read_cap"]:
                continue
            keep.add(i)
            used += n
        read = "".join(f"{eps[i].text}\n\n" for i in sorted(keep))
        cue = GIST_WRITE.format(name=self.meta["name"], friend=self.meta["friend"]) + self._asst
        on = self.cortex.consolidated_on
        self.cortex.consolidated_on = True
        try:
            with torch.no_grad():
                logits, st = self.cortex.read(read + cue, self.base)
                gist = self._spoken(self.cortex.speak(logits, st, max_tokens=self.morning_gist["cap"], temperature=0.0)[0])
        finally:
            self.cortex.consolidated_on = on
        rec = {"text": gist, "tokens": len(enc(gist)) if gist else 0, "night": int(self.meta.get("sleeps", 0)),
               "episodes_total": len(eps), "episodes_read": len(keep), "read_tokens": used, "cap": self.morning_gist["cap"],
               "read_cap": self.morning_gist["read_cap"], "made": float(clock.now()),
               "sha": hashlib.sha256(gist.encode()).hexdigest()[:12]}
        self._write_json(GIST_FILE, rec)
        self.last_gist = rec
        return rec

    def _gist_load(self):
        """The morning state: the birth state with this home's gist read in by the frozen cortex (else the birth state)."""
        p = os.path.join(self.home, GIST_FILE)
        self._gist = None
        if os.path.exists(p):
            with open(p) as fh:
                self._gist = json.load(fh)
        if self._gist is not None and self._gist.get("text"):
            line = GIST_READ.format(name=self.meta["name"], friend=self.meta["friend"], gist=self._gist["text"])
            _, st = self.raw_cortex.read(line, self.base)
            self._gist_state = st
        else:
            self._gist_state = [None if x is None else x.clone() for x in self.base]
        self.gist_reset()

    def gist_reset(self):
        """Back to the morning state (a clone) with no recent replies: a probe question starts here."""
        self.state = [None if x is None else x.clone() for x in self._gist_state]
        self._recent_replies = []

    def gist_record(self) -> dict:
        g = self._gist if self._gist is not None and self._gist.get("text") else None
        if g is None:
            return {"source": "birth", "night": None, "tokens": 0, "sha": None}
        return {"source": "gist", "night": g["night"], "tokens": g["tokens"], "sha": g["sha"]}

    # ---- carried working state (Brain(carry_state=True); _scratch_cs/BARS.md) ----
    def _carry_load(self, loaded: bool):
        """The working state and recent replies of the last save, if this home has them (else the birth state already in
        self.state). Keeps a private copy for carry_reset(). Refuses a file whose tensors do not match the birth base."""
        self._carry_source, self._carry_tokens, self._carry_nights0 = "birth", 0, int(self.meta.get("sleeps", 0))
        p = os.path.join(self.home, CARRY_FILE)
        if loaded and os.path.exists(p):
            blob = torch.load(p, map_location="cpu", weights_only=True)
            st = blob["state"]
            if len(st) != len(self.base) or any((x is None) != (b is None) or (x is not None and x.shape != b.shape)
                                                for x, b in zip(st, self.base)):
                raise ValueError(f"{p}: the carried state does not match this cortex's birth state (shapes)")
            self.state = [None if x is None else x.to(b.device) for x, b in zip(st, self.base)]
            self._recent_replies = list(blob["recent"])
            self._carry_source, self._carry_tokens = "carried", int(blob["tokens"])
            self._carry_nights0 = int(blob["nights0"])
        self._carry_since = 0
        self._carry0 = ([None if x is None else x.clone() for x in self.state], list(self._recent_replies), self._carry_tokens)

    def _carry_save(self):
        p = os.path.join(self.home, CARRY_FILE)
        blob = {"state": [None if x is None else x.detach().cpu().clone() for x in self.state],
                "recent": list(self._recent_replies), "tokens": int(self._carry_tokens), "nights0": int(self._carry_nights0),
                "sleeps": int(self.meta.get("sleeps", 0)), "turns": int(self.meta.get("turns", 0)), "saved": float(clock.now())}
        torch.save(blob, p + ".tmp")
        os.replace(p + ".tmp", p)

    def carry_reset(self):
        """Back to the state loaded at open (a clone), its recent replies and token count: a probe question starts here."""
        st, rec, tok = self._carry0
        self.state = [None if x is None else x.clone() for x in st]
        self._recent_replies = list(rec)
        self._carry_tokens, self._carry_since = tok, 0

    def carry_record(self) -> dict:
        return {"source": self._carry_source, "tokens": int(self._carry_tokens), "tokens_since_load": int(self._carry_since),
                "nights": int(self.meta.get("sleeps", 0)) - self._carry_nights0}

    def _carry_count(self, text: str, reply: str) -> int:
        """Tokens of the exchange as commit_exchange reads it (the heard turn, the reply prompt, the reply)."""
        head, sep = ("Assistant: <think></think>", "") if self.fake_think else ("Assistant:", " ")
        return len(self.raw_cortex.pipe.encode(f"User: {text}\n\n{head}{sep}{reply}\n\n"))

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
                if row.get("supersedes"):
                    e.supersedes = row["supersedes"]
                e._file, e._saved_key = row["file"], e.key
                eps.append(e)
            return eps
        p = os.path.join(self.home, "memory.pt")
        if os.path.exists(p):  # older single-file layout
            blob = torch.load(p, map_location="cpu", weights_only=False)
            self._legacy_key = blob.get("key")   # a non-S0 key the old home stored (now kept in meta.json)
            return [Episode(**e) for e in blob["episodes"]]
        return None

    def _resolve_turn_labels(self, given, name):
        """The labels this Brain runs with: the given pair, else the home's saved pair, else None. A home that has lived
        turns keeps the pair it lived them with (its episode traces were read under it)."""
        given = _tl.check(given)
        meta, path = {}, os.path.join(self.home, "meta.json")
        if os.path.exists(path):
            with open(path) as fh:
                meta = json.load(fh)
        saved = meta.get("turn_labels")
        saved = None if saved is None else tuple(saved)
        if given is None:
            return saved
        got = _tl.resolve(given, meta.get("name", name))
        if got != saved and meta.get("turns", 0) > 0:
            raise ValueError(f"resume: {self.home} lived {meta['turns']} turns with other turn labels; a life keeps one pair")
        return got

    def _merge_reader(self, reader_path):
        """Brain(reader_path): merge the reader into raw_cortex (once), or refuse a mismatch between this Brain, its Cortex and its home.
        Called only when a reader is given, the Cortex carries one, or the home has a meta.json (then it only checks)."""
        from brain import reader_merge as RM
        saved = None
        mp = os.path.join(self.home, "meta.json")
        if os.path.exists(mp):
            with open(mp) as fh:
                saved = json.load(fh).get("reader")
        have = vars(self.raw_cortex).get("reader_merge")
        if reader_path is None:
            if have is not None:
                raise ValueError(f"this Cortex carries reader {have['sha256'][:12]} (merged in place): a Brain with reader_path=None "
                                 f"would silently run on it; pass reader_path or build the Brain on an unmerged Cortex")
            if saved is not None:
                raise ValueError(f"{self.home} was made on a reader-merged cortex (reader {saved['sha256'][:12]}); open it with reader_path")
            return
        sha = RM.file_sha(reader_path)
        if saved is not None and saved["sha256"] != sha:
            raise ValueError(f"{self.home} was made with reader {saved['sha256'][:12]}, not {sha[:12]}")
        if saved is None and os.path.exists(mp):
            raise ValueError(f"{self.home} was made without a reader: its episodes and adapters are on the unmerged base")
        self.reader_info = RM.merge(self.raw_cortex, reader_path)
        if self.reader_info["merged_now"]:
            print(f"[reader] merged {self.reader_info['sha256'][:12]} rank {self.reader_info['rank']} into the {self.reader_info['dtype']} cortex "
                  f"(rounding lost: max {self.reader_info['lost_max']:.4f} mean {self.reader_info['lost_mean']:.4f} of the delta)", flush=True)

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
        dcr = meta.pop("sleep_dream_renorm", None)
        if self._dream_renorm_arg is not None and dcr is None and meta.get("sleeps", 0) > 0:
            raise ValueError(f"resume: {self.home} slept {meta['sleeps']} night(s) without sleep_dream_renorm; a life keeps "
                             f"one condition (sleep_dream_renorm={self._dream_renorm_arg!r} refused)")
        if self._dream_renorm_arg is not None and dcr is not None and dcr != self._dream_renorm_arg and meta.get("sleeps", 0) > 0:
            raise ValueError(f"resume: {self.home} slept {meta['sleeps']} night(s) with sleep_dream_renorm={dcr!r}; a life "
                             f"keeps one condition (sleep_dream_renorm={self._dream_renorm_arg!r} refused)")
        self.sleep_dream_renorm = self._dream_renorm_arg if self._dream_renorm_arg is not None else dcr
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
        sr = meta.pop("sleep_route", None)
        dr = meta.pop("deposit_rank", None)
        if sr not in SLEEP_ROUTES + TEST_SLEEP_ROUTES:
            raise ValueError(f"sleep_route in {self.home}/meta.json must be 'deposit', not {sr!r}")
        if self._sleep_route_arg is not None and sr != self._sleep_route_arg and meta.get("sleeps", 0) > 0:
            raise ValueError(f"resume: {self.home} slept {meta['sleeps']} night(s) with sleep_route={sr!r}; a life keeps one "
                             f"condition (sleep_route={self._sleep_route_arg!r} refused: no mid-life route switch)")
        self.sleep_route = self._sleep_route_arg or sr
        if sr is not None and dr is not None:
            self.deposit_rank = int(dr)   # the saved home's r_d wins
        if self.sleep_route is not None:
            self._check_route_clash(synapse_blocks=self.synapse_blocks, reply_hold=self._reply_hold,
                                    sleep_frame_bind=self._frame_bind, uncoupled=self._uncoupled,
                                    sleep_hold=self._sleep_hold)
        if self._reply_hold is not None and (self.sleep_rehearse or self.near_miss or self._sleep_hold is not None
                                             or self._uncoupled is not None or self._frame_bind is not None
                                             or self.replay_release is not None or self._replay_priority is not None):
            raise ValueError("reply_hold is a separate condition: not with sleep_rehearse, near_miss, sleep_hold, "
                             "uncoupled, sleep_frame_bind, replay_release or replay_priority")
        meta.pop("turn_labels", None)   # resolved before the cortex was wrapped (_resolve_turn_labels)
        sp = meta.pop("supersede", None)   # L1: a given value wins, else the saved one
        self.supersede = self._supersede_arg if self._supersede_arg is not None else _check_supersede(sp)
        cf = meta.pop("corefer_supersede", None)   # r1_math2: a given value wins, else the saved one
        self.corefer_supersede = self._corefer_arg if self._corefer_arg is not None else _check_corefer(cf)
        ir = meta.pop("inner_recollection", None)   # IR: a given value (False = off) wins, else the saved one
        if self._ir_arg is None:
            self.inner_recollection = _check_inner_recollection(ir)
        if self.inner_recollection is not None:
            self._check_ir_clash()
        sgm = meta.pop("slept_gate", None)   # ACS-2
        if sgm is not None and sgm not in SLEPT_GATE_MODES:
            raise ValueError(f"slept_gate in {self.home}/meta.json must be one of {SLEPT_GATE_MODES}, not {sgm!r}")
        a_path = os.path.join(self.home, ADAPTERS)
        blob_gate = None
        if (sgm is not None or self.slept_gate is not None) and os.path.exists(a_path):
            blob_gate = torch.load(a_path, weights_only=False).get("slept_gate")
        gated_saved = blob_gate is not None or (sgm is not None and any(
            f.startswith("slept_gate_night") and f.endswith(".json") for f in os.listdir(self.home)))
        if gated_saved and self.slept_gate != sgm:
            raise ValueError(f"resume: {self.home} slept a night with slept_gate={sgm!r}; changing it or turning it off "
                             f"(slept_gate={self.slept_gate!r}) is refused")
        if self.slept_gate is not None:
            clash = {"synapse_blocks": self.synapse_blocks is not None, "sleep_route": self.sleep_route is not None,
                     "reply_hold": self._reply_hold is not None, "uncoupled": self._uncoupled is not None,
                     "sleep_frame_bind": self._frame_bind is not None}
            if any(clash.values()):
                raise ValueError(f"slept_gate is a separate condition: {self.home} holds {[k for k, v in clash.items() if v]}")
            lf = os.path.join(self.home, LIVED_FILE)
            if os.path.exists(lf):
                with open(lf) as fh:
                    self._lived_turns = [str(t) for t in json.load(fh)]
        if key != self.key:
            enabled = self.hippocampus.enabled
            self.hippocampus = self._make_hippocampus(key)
            self.hippocampus.enabled = enabled
        self.hippocampus.episodes = eps
        if ug is not None:
            self.hippocampus.USE_GATE = ug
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
            if "deposit_rank" in blob:   # CDS: rebuild A_d / B_d (from the blob's rank) before load_state_dict fills them
                if self.sleep_route is None:
                    raise ValueError(f"{self.home} holds CDS deposit synapses; open it with sleep_route='deposit'")
                self.deposit_rank = int(blob["deposit_rank"])
            elif self.sleep_route is not None:
                raise ValueError(f"{self.home}: {ADAPTERS} holds no deposit synapses (slept on the readout route); "
                                 f"sleep_route={self.sleep_route!r} refused")
            p = self._plastic()
            dev = p.z["emb.weight"].device
            if "blocks" in blob:   # synapse blocks: rebuild the empty blocks, then the state_dict fills them
                if self.synapse_blocks is None:
                    raise ValueError(f"{self.home} holds synapse blocks; open it with synapse_blocks='night'")
                p.load_blocks_state(blob["blocks"])
            if "slept_gate" in blob:   # ACS-2: attach the gate (its own generator; values come from the state_dict)
                if self.slept_gate is None:
                    raise ValueError(f"{self.home} holds a slept gate ({blob['slept_gate']!r}); open it with slept_gate")
                if self.slept_gate == "ungated" or GATE_FEATURE[self.slept_gate] != blob["slept_gate"]:
                    raise ValueError(f"{self.home} holds a slept gate on {blob['slept_gate']!r}; "
                                     f"slept_gate={self.slept_gate!r} refused")
                if p.slept_gate is None:
                    p.attach_gate(blob["slept_gate"], self.sleep_seed + GATE_SEED_OFFSET)
            p.load_state_dict({k: v.to(dev) for k, v in blob["adapters"].items()})
            self.cortex.refresh()
        return True
