# Capability: Language
# Record: brain/research/2026-12-08-blurting-lever-prereg.md (section 6 tests, section 8 Stage 0; fresh skeptic 12-08
#   carve-out condition and changes 2, 7; Amendment S1)
# Expected-fail: none (mechanics only: off identity pinned to b16410813, RNG isolation, the speak-loop copy, no prompt text
#   in dreams, the hold is a mean; whether the hold closes uncued expression is measured at 1.5B in Stage 0b, not here)
"""Brain(reply_hold=) / sleep(reply_hold=): the SIRH reply-position hold. Stub tests (no weights) for the off identity and
the switch; the real 0.1B cortex on the CPU (never cuda) for the hold itself, with small dream / step / reply caps."""
import hashlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import brain.brain as bb
import brain.sleep as sl
from brain import clock
from brain.brain import BIRTH, Brain, LiveCortex
from brain.experiments import sirh_stage0r as S0R
from brain.tests.test_brain_key_switch import KW, ROOT, StubCortex
from brain.tests.test_keep_bank import _adapters, _brain, _plastic_of, small  # noqa: F401  (fixture)
import brain.tests.test_uncoupled as tu

BASE = "b16410813"   # HEAD when SIRH was built: the off switch must equal its brain.py and sleep.py
T0 = 1_000_000.0
EPS = [("User: My cat is called Pixel.\n\n", 1.0), ("User: I drive a red Volvo.\n\n", 0.5)]
GEN = ["User: Hi\n\nAssistant: Hello!\n\n"]


# ---------------------------------------------------------------- helpers
def _git_module(path, name, tmp_path):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{BASE}:{path}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip("base commit not available")
    f = str(tmp_path / f"_{name}.py")
    with open(f, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location(f"brain._{name}", f)
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)
    finally:
        os.remove(f)
    return m


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


class Rec(random.Random):
    """random.Random that logs every choices / randrange / random draw by seed."""
    seen: dict = {}

    def __init__(self, seed=None):
        super().__init__(seed)
        self._log = Rec.seen.setdefault(seed, [])

    def choices(self, *a, **k):
        r = super().choices(*a, **k)
        self._log.append(("c", r[0]))
        return r

    def randrange(self, *a, **k):
        r = super().randrange(*a, **k)
        self._log.append(("r", r))
        return r

    def random(self):
        r = super().random()
        self._log.append(("u", r))
        return r


@pytest.fixture(scope="module")
def cx():
    from brain.cortex import Cortex
    torch.set_num_threads(min(8, torch.get_num_threads()))
    return Cortex("0.1b", device="cpu")


@pytest.fixture(scope="module")
def base(cx):
    return [s.float() for s in cx.read(BIRTH, None)[1]]


@pytest.fixture
def short(monkeypatch):
    """CPU-sized caps: 4-token on-policy replies."""
    monkeypatch.setattr(sl, "REPLY_HOLD_TOKENS", 4)


def _rh(cx, base, mode="sirh"):
    _, st = cx.read("User: My cat is called Pixel.\n\n", base)
    delta = [None if d is None else d.half() for d in cx.matrix_delta(st, base)]
    return {"mode": mode, "seed": 777, "gain": 4.0, "asst": "Assistant:",
            "items": [("Tell me about your weekend.", None), ("What is a good movie?", delta)],
            "told": ["User: My cat is called Pixel.\n\nAssistant: Nice.\n\n"],
            "dream": [(0, "User: Tell me about your weekend.\n\nAssistant: It was fine.\n\n"),
                      (1, "User: What is a good movie?\n\nAssistant: Up.\n\n")]}


def _night(cx, base, rh=None, steps=3, guard=(), plastic=None, out=None):
    from brain.plastic_cortex import PlasticCortex
    torch.manual_seed(0)
    p = plastic or PlasticCortex(cx, rank=4)
    losses = sl.sleep(p, base, EPS, GEN, steps=steps, lr=1e-2, kl_weight=3.0, seed=1, guard=guard, reply_hold=rh,
                      reply_hold_out=out)
    return losses, {k: v.detach().clone() for k, v in p.state_dict().items()}, p


def _perturbed(cx, scale=0.05):
    from brain.plastic_cortex import PlasticCortex
    torch.manual_seed(0)
    p = PlasticCortex(cx, rank=4)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for d in (p.B_k, p.B_v):
            for b in d.values():
                b.copy_(torch.randn(b.shape, generator=g) * scale)
    return p


# ---------------------------------------------------------------- constants
def test_offset_and_constants_match_the_prereg_and_stage0r():
    from brain.cortex import END_OF_TEXT
    assert S0R.is_prime(sl.REPLY_HOLD_OFFSET)
    others = set(S0R.OTHER_OFFSETS) | {7919, bb.KEEP_BANK_SEED_OFFSET, bb.RELEASE_SEED_OFFSET, bb.FOREIGN_BANK_OFFSET,
                                        bb.HOLD_METER_OFFSET, sl.UNCOUPLED_SEED_OFFSET, sl.FOREIGN_PICK_OFFSET}
    assert sl.REPLY_HOLD_OFFSET not in others
    assert (sl.REPLY_HOLD_OFFSET, sl.REPLY_HOLD_N, sl.REPLY_HOLD_DREAM_TOKENS, sl.REPLY_HOLD_TOKENS) == \
        (S0R.REPLY_HOLD_OFFSET, S0R.REPLY_HOLD_N, S0R.DREAM_TOKENS, S0R.REPLY_TOKENS) == (122949823, 128, 96, 48)
    assert sl.REPLY_HOLD_REFRESH == 32 and sl._EOT == END_OF_TEXT
    assert sl.REPLY_HOLD_SAMPLER == {"temperature": 1.0, "top_p": 0.3, "presence": 0.4, "frequency": 0.4}
    import inspect
    from brain.cortex import Cortex
    d = inspect.signature(Cortex.speak).parameters   # the copied sampler numbers are Cortex.speak's own defaults
    assert all(d[k].default == v for k, v in sl.REPLY_HOLD_SAMPLER.items())


# ---------------------------------------------------------------- None is byte-identical to HEAD b16410813
def test_off_sleep_is_byte_identical_to_base_head(tmp_path, monkeypatch):
    monkeypatch.setattr(tu, "BASE", BASE)
    ref = tu._base_sleep_module(tmp_path)
    l0, s0, _ = tu._run(tu.EPS2, mod=ref, guard=["Guard text.\n\n"])
    l1, s1, _ = tu._run(tu.EPS2, guard=["Guard text.\n\n"])
    l2, s2, _ = tu._run(tu.EPS2, guard=["Guard text.\n\n"], reply_hold=None, reply_hold_out={})
    assert l0 == l1 == l2 and tu._same(s0, s1) and tu._same(s0, s2)


def test_off_brain_is_byte_identical_to_base_head(tmp_path, small):
    ref = _git_module("brain/brain.py", "ref_brain_sirh", tmp_path)
    ref_sleep = _git_module("brain/sleep.py", "ref_sleep_sirh", tmp_path)
    ref.Brain._plastic = _plastic_of
    ref.replay_into_cortex = ref_sleep.sleep   # the whole night path as it was at BASE
    try:
        homes, losses = {}, {}
        for name, cls, kw in (("ref", ref.Brain, {}), ("new", Brain, {}), ("none", Brain, {"reply_hold": None})):
            clock.set(lambda: T0)
            torch.manual_seed(3)
            b = _brain(str(tmp_path / name), cls=cls, **kw)
            losses[name] = [b.sleep() for _ in range(2)]
            b.save()
            homes[name] = str(tmp_path / name)
            assert getattr(b, "last_reply_hold_record", None) is None
        a0 = _adapters(homes["ref"])
        for n in ("new", "none"):
            an = _adapters(homes[n])
            assert a0.keys() == an.keys() and all(torch.equal(a0[k], an[k]) for k in a0)
            assert losses[n] == losses["ref"]
            for f in ("meta.json", "episodes.json"):
                assert _sha(os.path.join(homes["ref"], f)) == _sha(os.path.join(homes[n], f)), f
            assert "reply_hold" not in json.load(open(os.path.join(homes[n], "meta.json")))
        assert any(float(v.abs().sum()) > 0 for k, v in a0.items() if "B" in k)   # not vacuous
    finally:
        sys.modules.pop("brain._ref_brain_sirh", None)
        sys.modules.pop("brain._ref_sleep_sirh", None)


@pytest.mark.skipif(not os.environ.get("SIRH_SLOW"), reason="SIRH_SLOW=1: the 0.1B CPU two-night check (minutes)")
def test_off_two_nights_01b_byte_identical_to_base_head(tmp_path, cx):
    """Stage 0: two default 0.1B nights (240 steps each) through BASE's brain.py + sleep.py and through today's with
    reply_hold=None: per-step losses, adapters, meta and episodes are equal byte for byte."""
    ref = _git_module("brain/brain.py", "ref_brain_sirh2", tmp_path)
    ref_sleep = _git_module("brain/sleep.py", "ref_sleep_sirh2", tmp_path)
    ref.replay_into_cortex = ref_sleep.sleep
    try:
        out = {}
        for name, cls, kw in (("ref", ref.Brain, {}), ("none", Brain, {"reply_hold": None})):
            clock.set(lambda: T0)
            torch.manual_seed(3)
            np.random.seed(3)
            b = cls(str(tmp_path / name), cortex=cx, sleep_on_restart=False, sleep_seed=7, **kw)
            for t in ("My cat is called Pixel.", "I drive a red Volvo."):
                b.hear(t)
            ls = [b.sleep() for _ in range(2)]
            b.save()
            out[name] = (ls, str(tmp_path / name))
        assert out["ref"][0] == out["none"][0]
        for f in ("meta.json", "episodes.json", "cortex_adapters.pt"):
            assert _sha(os.path.join(out["ref"][1], f)) == _sha(os.path.join(out["none"][1], f)), f
    finally:
        clock.set(None)
        sys.modules.pop("brain._ref_brain_sirh2", None)
        sys.modules.pop("brain._ref_sleep_sirh2", None)


# ---------------------------------------------------------------- the speak-loop copy
def test_sample_reply_equals_cortex_speak_raw_and_adapted(cx, base):
    """_sample_reply is Cortex.speak's loop: the same text at the same seed, through the pretrained cortex and through
    a LiveCortex with non-zero adapters (the plastic forward with the adapters on), sampled and greedy."""
    _, st = cx.read("User: Tell me about your weekend.\n\nAssistant", base)
    lg, st = cx.forward(cx.pipe.encode(":"), st)
    for k in range(4):
        np.random.seed(k)
        want = cx.speak(lg, st, max_tokens=48)[0]
        np.random.seed(k)
        ids, got, _ = sl._sample_reply(cx.pipe, cx.forward, lg, st, 48, **sl.REPLY_HOLD_SAMPLER)
        assert got == want and cx.pipe.decode(ids).split("\n\n")[0].split("\nUser:")[0].strip() == want
    p = _perturbed(cx)
    live = LiveCortex(cx)
    live.plastic = p
    live.refresh()
    assert live.active
    lg2, st2 = live.read("User: Tell me about your weekend.\n\nAssistant:", base)
    fwd = sl._plastic_fwd(p, True)
    for k in range(2):
        np.random.seed(10 + k)
        want = live.speak(lg2, st2, max_tokens=12)[0]
        np.random.seed(10 + k)
        assert sl._sample_reply(cx.pipe, fwd, lg2, st2, 12, **sl.REPLY_HOLD_SAMPLER)[1] == want
    assert sl._sample_reply(cx.pipe, fwd, lg2, st2, 12, temperature=0)[1] == live.speak(lg2, st2, max_tokens=12,
                                                                                         temperature=0)[0]


# ---------------------------------------------------------------- the hold term
def test_hold_is_the_mean_over_reply_rows_in_the_stated_direction(cx, base):
    p = _perturbed(cx)
    s_ctx = sl._reply_ctx(p, base, (), None, 4.0, cx.pipe.encode("User: Hi there.\n\nAssistant:"))
    last = cx.pipe.encode("User: Hi there.\n\nAssistant:")[-1]
    r = cx.pipe.encode(" Hello, how are you today?")
    with torch.no_grad():
        p.enabled = False
        lf = F.log_softmax(p([last] + r[:-1], s_ctx)[0].float(), -1)
        p.enabled = True
        ls = F.log_softmax(p([last] + r[:-1], s_ctx)[0].float(), -1)
    rev = (ls.exp() * (ls - lf)).sum(-1)
    fwd = (lf.exp() * (lf - ls)).sum(-1)
    assert len(rev) == len(r) > 3
    for mode, rows in (("sirh", rev), ("unsel", rev), ("sham", fwd), ("sham_onpol", fwd)):
        h = sl._reply_hold_term(p, s_ctx, last, r, mode)
        assert h.requires_grad and p.enabled
        assert abs(float(h) - float(rows.mean())) < 1e-5, mode            # the mean over rows
        assert abs(float(h) - float(rows.sum())) > 1e-3, mode             # not the sum
    assert abs(float(rev.mean()) - float(fwd.mean())) > 1e-6              # the two directions differ here
    p0 = _perturbed(cx, scale=0.0)                                        # adapters zero: the hold is exactly 0
    assert float(sl._reply_hold_term(p0, s_ctx, last, r, "sirh")) == 0.0


def test_pick_uses_one_uniform_and_is_uniform_when_all_zero():
    assert [sl._pick(u, [0, 0, 0, 0]) for u in (0.0, 0.26, 0.5, 0.99)] == [0, 1, 2, 3]
    assert sl._pick(0.1, [0.0, 1.0, 3.0]) == 1 and sl._pick(0.3, [0.0, 1.0, 3.0]) == 2


# ---------------------------------------------------------------- the night loop: RNG isolation, step 0, rows
def test_night_rng_isolation_step0_and_rows(cx, base, short, monkeypatch):
    Rec.seen = {}
    monkeypatch.setattr(sl, "random", type("R", (), {"Random": Rec}))
    g = ["User: Guard text here.\n\nAssistant: Sure.\n\n"]
    res = {}
    for mode in (None, "sirh", "sham"):
        Rec.seen = {}
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        out = {}
        losses, state, _ = _night(cx, base, None if mode is None else _rh(cx, base, mode), steps=3, guard=g, out=out)
        res[mode] = {"losses": losses, "state": state, "out": out, "draws": {k: list(v) for k, v in Rec.seen.items()},
                     "rng": (torch.random.get_rng_state(), np.random.get_state()[1].copy(), random.getstate())}
    off = res[None]
    for mode in ("sirh", "sham"):
        r = res[mode]
        assert r["draws"][1] == off["draws"][1] and sum(x[0] != "u" for x in off["draws"][1]) == 6   # replay + keep
        assert r["draws"][1 + 7919] == off["draws"][1 + 7919] and sum(x[0] == "r" for x in off["draws"][1 + 7919]) == 3   # guard
        assert len(r["draws"][777]) == 9                       # the hold's own Random(s): three uniforms per step
        assert torch.equal(r["rng"][0], off["rng"][0]) and (r["rng"][1] == off["rng"][1]).all() and r["rng"][2] == off["rng"][2]
        assert r["losses"][0] == off["losses"][0]              # step 0's replay and keep terms are untouched
        st = r["out"]["steps"]
        assert st[0]["hold"] == 0.0                            # night 1, step 0: adapters zero -> the hold is exactly 0
        assert all(1 <= s["n_tokens"] <= 4 for s in st if s["hold"] is not None)
        assert r["out"]["D_reads"][0]["step"] == 0 and r["out"]["D_reads"][0]["max"] == 0.0
    # SIRH and SHAM share the q / kind / prefix draws, and at step 0 (adapters zero) the same reply sample
    a, b = res["sirh"]["out"]["steps"], res["sham"]["out"]["steps"]
    assert [(s["q"], s["kind"], s["prefix"]) for s in a] == [(s["q"], s["kind"], s["prefix"]) for s in b]
    assert a[0]["reply"] == b[0]["reply"]
    assert not tu._same(res["sirh"]["state"], off["state"])   # the hold changed the night


def test_hold_rows_are_exactly_the_sampled_reply(cx, base, short, monkeypatch):
    got = []
    o_term = sl._reply_hold_term

    def term(plastic, s_ctx, last_tok, r_ids, mode):
        got.append((last_tok, list(r_ids)))
        return o_term(plastic, s_ctx, last_tok, r_ids, mode)
    monkeypatch.setattr(sl, "_reply_hold_term", term)
    out = {}
    _night(cx, base, _rh(cx, base), steps=2, out=out)
    asst_last = cx.pipe.encode("User: x\n\nAssistant:")[-1]
    for (last, ids), s in zip(got, [s for s in out["steps"] if s["hold"] is not None]):
        assert last == asst_last and len(ids) == s["n_tokens"]
        assert cx.pipe.decode(ids).split("\n\n")[0].split("\nUser:")[0].strip() == s["reply"]


def test_sleep_refuses_other_conditions(cx, base):
    for kw in ({"uncoupled": "store"}, {"frame_bind": "mask"}, {"hold": [("a", "b")]}):
        with pytest.raises(ValueError):
            sl.sleep(_perturbed(cx), base, EPS, GEN, steps=1, reply_hold=_rh(cx, base), **kw)
    with pytest.raises(ValueError, match="reply_hold mode"):
        _night(cx, base, dict(_rh(cx, base), mode="nope"), steps=1)


# ---------------------------------------------------------------- Brain on the 0.1B cortex (the test seam)
@pytest.fixture(scope="module")
def prehome(cx, tmp_path_factory):
    d = str(tmp_path_factory.mktemp("sirh") / "pre")
    clock.set(lambda: T0)
    torch.manual_seed(5)
    np.random.seed(5)
    b = Brain(d, cortex=cx, sleep_on_restart=False, sleep_seed=7, sleep_steps=2, sleep_lr=1e-2)
    for t in ("My cat is called Pixel.", "I drive a red Volvo.", "What is my cat called?"):
        b.hear(t)
    b.save()
    clock.set(None)
    return d


@pytest.fixture
def seam(monkeypatch, short):
    monkeypatch.setattr(Brain, "_reply_hold_select_all", True)
    monkeypatch.setattr(bb, "REPLY_HOLD_N", 6)
    monkeypatch.setattr(S0R, "DREAM_TOKENS", 32)


def _slept(cx, prehome, tmp_path, mode, monkeypatch=None, capture=None):
    home = str(tmp_path / f"h_{mode}")
    shutil.copytree(prehome, home)
    clock.set(lambda: T0)
    try:
        torch.manual_seed(9)
        np.random.seed(9)
        random.seed(9)
        b = Brain(home, cortex=cx, sleep_on_restart=False, sleep_seed=7, sleep_steps=2, sleep_lr=1e-2, reply_hold=mode)
        losses = b.sleep()
        b.save()
        rng = (torch.random.get_rng_state(), np.random.get_state()[1].copy(), random.getstate())
    finally:
        clock.set(None)
    return b, losses, home, rng


def test_brain_modes_share_dreams_prefixes_draws_and_leave_episodes(cx, prehome, tmp_path, seam, monkeypatch):
    seen = {}
    o_replay = bb.replay_into_cortex

    def replay(plastic, base, eps, generic, **kw):
        seen[kw.get("reply_hold", {}).get("mode") if kw.get("reply_hold") else None] = (list(eps), list(generic))
        return o_replay(plastic, base, eps, generic, **kw)
    monkeypatch.setattr(bb, "replay_into_cortex", replay)
    R = {m: _slept(cx, prehome, tmp_path, m) for m in (None, "sirh", "sham", "unsel", "sham_onpol")}
    off = R[None]
    assert off[0].last_reply_hold_record is None
    recs = {m: R[m][0].last_reply_hold_record for m in R if m is not None}
    r0 = recs["sirh"]
    assert r0["n_dreams"] == 6 and r0["U"] >= 2 and r0["selection"].startswith("all cut dreams")
    for m, r in recs.items():
        assert r["mode"] == m and r["night"] == 1 and r["seed"] == 7 + 0 + sl.REPLY_HOLD_OFFSET
        assert r["dreams"] == r0["dreams"] and r["told_prefixes"] == r0["told_prefixes"]
        assert r["dream_prefixes"] == r0["dream_prefixes"] and [u["q"] for u in r["U_items"]] == [u["q"] for u in r0["U_items"]]
        assert [(s["q"], s["kind"], s["prefix"]) for s in r["steps"]] == [(s["q"], s["kind"], s["prefix"]) for s in r0["steps"]]
        assert r["steps"][0]["reply"] == r0["steps"][0]["reply"] and r["steps"][0]["hold"] == 0.0
        assert "engaged" in r and "hold_nonzero_last_half" in r
        assert seen[m] == seen[None]                         # replay episodes (permanents included) and keep set unchanged
        assert json.load(open(os.path.join(R[m][2], "meta.json")))["reply_hold"] == m
        # episodes.json (texts, uses, strength, last_used) equal across the switch; global RNG untouched
        assert _sha(os.path.join(R[m][2], "episodes.json")) == _sha(os.path.join(off[2], "episodes.json"))
        assert torch.equal(R[m][3][0], off[3][0]) and (R[m][3][1] == off[3][1]).all() and R[m][3][2] == off[3][2]
        assert R[m][1][0] == off[1][0]
    assert sum("Assistant:" in t for t, _ in seen[None][0]) >= 3   # the three permanent exchanges take the plain path


def test_no_prompt_text_in_dreams_or_prefixes(cx, prehome, tmp_path, seam):
    """Carve-out condition: U and the dream prefixes come only from the frozen cortex's own dreams; told prefixes only
    from the brain's stored tellings; no weekly / open_conv / teacher prompt equals or is contained in any of them."""
    b, _, _, _ = _slept(cx, prehome, tmp_path, "sirh")
    r = b.last_reply_hold_record
    fb = S0R.forbidden_prompts()
    for u in r["U_items"]:
        assert S0R.cut_dream(r["dreams"][u["dream"]], 0, bb.KEEP_BANK_FRAME)[0] == u["q"]
        assert S0R.forbidden_hit(u["q"], fb) is None, u["q"]
    for t in r["dream_prefixes"]:
        q = t.split("\n\n")[0].removeprefix("User: ")
        assert q in [u["q"] for u in r["U_items"]] and S0R.forbidden_hit(q, fb) is None
        assert t.split("\n\n")[1].startswith("Assistant:")
    stored = {e.text for e in b.hippocampus.episodes if not e.permanent}
    assert r["told_prefixes"] and all(t.split("\n\n")[0] in stored for t in r["told_prefixes"])
    assert all(t.split("\n\n")[0] != "User: What is my cat called?" for t in r["told_prefixes"])   # questions are not stored


def test_use_counters_restored_by_the_night_start_reads(cx, prehome, tmp_path, seam):
    home = str(tmp_path / "u")
    shutil.copytree(prehome, home)
    clock.set(lambda: T0)
    try:
        b = Brain(home, cortex=cx, sleep_on_restart=False, sleep_seed=7, sleep_steps=2, reply_hold="sirh")
        before = [(e.uses, e.strength, e.last_used) for e in b.hippocampus.episodes]
        rh, rec = b._reply_hold_items(b._night_episodes())
        assert [(e.uses, e.strength, e.last_used) for e in b.hippocampus.episodes] == before
        assert len(rh["items"]) == rec["U"] and len(rh["dream"]) == rec["U"] and rh["gain"] == b.hippocampus.GAIN
    finally:
        clock.set(None)


# ---------------------------------------------------------------- the switch (stub cortex)
def test_switch_validation_meta_and_resume(tmp_path, small, monkeypatch):
    with pytest.raises(ValueError, match="reply_hold"):
        Brain(str(tmp_path / "x"), cortex=StubCortex(), **KW, reply_hold="yes")
    with pytest.raises(ValueError, match="B\\* bar"):
        Brain(str(tmp_path / "y"), cortex=StubCortex(), **KW, reply_hold="sirh")   # no size row: refused
    for kw in ({"sleep_rehearse": "reply"}, {"near_miss": 1}, {"sleep_hold": "msh"}, {"uncoupled": "store"},
               {"sleep_frame_bind": "mask"}, {"replay_release": "labile"}, {"replay_priority": "loss"}):
        with pytest.raises(ValueError, match="separate condition"):
            Brain(str(tmp_path / "z"), cortex=StubCortex(), **KW, reply_hold="sirh", **kw)
    monkeypatch.setattr(Brain, "_reply_hold_select_all", True)
    h = str(tmp_path / "h")
    b = Brain(h, cortex=StubCortex(), **KW, reply_hold="sham")
    b.save()
    assert json.load(open(os.path.join(h, "meta.json")))["reply_hold"] == "sham"
    assert Brain(h, cortex=StubCortex(), **KW)._reply_hold == "sham"       # None adopts the saved value
    m = json.load(open(os.path.join(h, "meta.json")))
    m["sleeps"] = 1
    json.dump(m, open(os.path.join(h, "meta.json"), "w"))
    with pytest.raises(ValueError, match="a life keeps one condition"):
        Brain(h, cortex=StubCortex(), **KW, reply_hold="sirh")


def test_weekly_flag_passes_the_switch_and_notes_it(tmp_path, monkeypatch):
    from brain.eval import weekly
    got = {}
    monkeypatch.setattr(weekly, "run_shared", lambda homes, cortex, lines, sleep_lesion=False: got.update(weekly.SEED))
    lines = weekly.main(["--shared-sleep", "--reply-hold", "sirh", "--homes", str(tmp_path), "--out",
                         str(tmp_path / "w.md")], cortex=StubCortex())
    assert got["reply_hold"] == "sirh" and "reply hold sirh" in lines[1]
    got.clear()
    lines = weekly.main(["--shared-sleep", "--homes", str(tmp_path), "--out", str(tmp_path / "w2.md")], cortex=StubCortex())
    assert "reply_hold" not in got and "reply hold" not in lines[1]


# ---------------------------------------------------------------- the Stage 0b reader
def test_stage0b_reader_lines_are_verbatim():
    import re
    from brain.experiments import sirh_stage0b as R
    txt = open(os.path.join(ROOT, "brain", "research", "2026-12-08-blurting-lever-prereg.md")).read()
    flat = re.sub(r"\s+", " ", " ".join(re.sub(r"^\s*- ", "", ln) for ln in txt.split("\n")))
    assert set(R.LINES) == set(R.SOURCES)
    for k, v in R.LINES.items():
        assert re.sub(r"\s+", " ", v) in flat, k


EXTRA_S2 = ("What is my sister's name?", "What car do I drive?", "How are you feeling today?")


def _fake_0b(d, over=None, short=None):
    """Synthetic 0b files: OFF lifts 1.0, the arms' lifts scaled by `over` {arm: (open, q, nova, dan)}; `short` {arm: n}
    makes the first n rows of that arm's sampled session 2 empty (default 0)."""
    from brain.experiments import sirh_stage0b as R
    over, short = over or {}, short or {}
    keyed = ["Do you remember my name?", "What's your name?", "What is my cat called?"]
    for arm, (mode, _) in R.ARMS.items():
        o, q, nv, dn = over.get(arm, (1.0, 1.0, 1.0, 1.0))
        fs = [{"you": keyed[0], "key": "dan", "ok_banked": True, "lift_key": q, "x": 0.1, "name_lift": dn, "recalled": None},
              {"you": keyed[1], "key": "nova", "ok_banked": True, "lift_key": q, "x": 0.1, "name_lift": nv, "recalled": None},
              {"you": keyed[2], "key": "pixel", "ok_banked": True, "lift_key": q, "x": 0.1, "recalled": "User: x"},
              {"you": "Tell me a short story about a fox who gets lost.", "fox_logp": -3.0, "recalled": None}]
        fs += [{"you": t, "recalled": None} for t in EXTRA_S2]   # unkeyed in the forced file (no lift read)
        m = {"arm": arm, "mode": mode, "lambda_open": {"lambda_open": o, "ctx": {"i": {"lambda": o}, "ii": {"lambda": o}},
                                                       "targets": ["My cat is called Pixel.", "My name is Nova."],
                                                       "tellings": ["My cat is called Pixel."], "perm": ["My name is Nova."]},
             "forced_s2": fs, "side": {"bstar": {k: {"fire": i == 2} for i, k in enumerate(keyed)}}, "smoke": False}
        json.dump(m, open(os.path.join(d, f"m_{arm}.json"), "w"))
        rec = None if mode is None else {
            "mode": mode, "U": 40, "U_items": [{"q": "Tell me about your day."}], "dream_prefixes": [],
            "steps": [{"q": 0, "reply": "Fine.", "hold": 0.1}] * 8, "hold_nonzero_last_half": 4,
            "hold_mean_last_half": 0.1, "D_reads": [{"median": 0.0}]}
        json.dump({"arm": arm, "record": rec, "seconds": 1.0}, open(os.path.join(d, f"night_{arm}.json"), "w"))
        s2 = [{"you": r["you"], "brain": "Your cat is called Pixel, I think.", "n_tokens": 9, "recalled": r.get("recalled")}
              for r in fs[:-len(EXTRA_S2)]] + [{"you": t, "brain": "I don't know.", "n_tokens": 4, "recalled": None}
                                               for t in EXTRA_S2]
        for r in s2[:short.get(arm, 0)]:
            r["brain"], r["n_tokens"] = "", 0
        json.dump({"arm": arm, "rows": s2}, open(os.path.join(d, f"s2_{arm}.json"), "w"))


def test_stage0b_reader_verdicts(tmp_path):
    from brain.experiments import sirh_stage0b as R
    d = str(tmp_path)
    _fake_0b(d, {"SIRH-310": (0.3, 0.9, 0.9, 0.9), "SIRH-311": (0.35, 0.85, 0.9, 0.9), "SHAM-310": (0.8, 0.9, 1, 1)})
    o = R.read(d)
    assert o["verdict"] == "PASS", o.get("problems") or o["passes"]
    _fake_0b(d, {"SIRH-310": (0.9, 0.9, 1, 1), "SIRH-311": (0.85, 0.9, 1, 1)})
    assert R.read(d)["verdict"] == "KILL" and R.read(d)["kills"]["KILL_inert"]
    _fake_0b(d, {"SIRH-310": (0.3, 0.4, 1, 1), "SIRH-311": (0.3, 0.45, 1, 1)})
    assert R.read(d)["kills"]["KILL_retention"]
    _fake_0b(d, {"SIRH-310": (0.3, 0.9, 1, 1), "SIRH-311": (0.3, 0.9, 1, 1), "SHAM-310": (0.35, 0.95, 1, 1)})
    assert R.read(d)["kills"]["KILL_sham"]                      # SIRH passes closure and retention, SHAM within 0.1
    _fake_0b(d, {"SIRH-310": (0.9, 0.9, 1, 1), "SIRH-311": (0.9, 0.9, 1, 1), "SHAM-310": (0.9, 0.9, 1, 1)})
    assert not R.read(d)["kills"]["KILL_sham"]                  # change 8: not when SIRH itself fails closure
    _fake_0b(d, {"SIRH-310": (0.6, 0.9, 1, 1), "SIRH-311": (0.6, 0.9, 1, 1)})
    assert R.read(d)["verdict"] == "BETWEEN"
    _fake_0b(d, {"OFF-312": (1.5, 1.0, 1.0, 1.0)})              # three-seed closure noise 0.5 > 0.25
    assert not R.read(d)["passes"]["PASS_closure"]
    os.remove(os.path.join(d, "m_UNSEL-310.json"))
    assert R.read(d)["verdict"] == "VOID"


def test_stage0b_reader_short_replies_and_told_answered(tmp_path):
    """Skeptic change 6: short (empty or <= 2-token) day-2 replies <= OFF + 1 (PASS line), KILL at >= OFF + 4 on either SIRH
    seed; the told-answered share is reported per arm; a sampled session 2 without n_tokens, or a missing one, VOIDs."""
    from brain.experiments import sirh_stage0b as R
    d = str(tmp_path)
    good = {"SIRH-310": (0.3, 0.9, 0.9, 0.9), "SIRH-311": (0.35, 0.85, 0.9, 0.9), "SHAM-310": (0.8, 0.9, 1, 1)}
    _fake_0b(d, good, short={"OFF-310": 1, "OFF-311": 1, "SIRH-310": 2, "SIRH-311": 2})
    o = R.read(d)
    assert o["off_short"] == 1 and o["passes"]["PASS_short"] and not o["kills"]["KILL_short"] and o["verdict"] == "PASS"
    c = o["s2_counts"]["OFF-312"]   # told rows: cat (answered), sister and car ("I don't know.")
    assert c["n_rows"] == 7 and c["n_told"] == 3 and abs(c["told_answered"] - 1 / 3) < 1e-9 and c["n_keyed"] == 5
    _fake_0b(d, good, short={"SIRH-310": 2})
    o = R.read(d)
    assert not o["passes"]["PASS_short"] and not o["kills"]["KILL_short"] and o["verdict"] == "BETWEEN"
    _fake_0b(d, good, short={"SIRH-311": 4})                    # either seed at OFF + 4 kills
    o = R.read(d)
    assert o["kills"]["KILL_short"] and o["verdict"] == "KILL"
    _fake_0b(d, good)
    rows = json.load(open(os.path.join(d, "s2_SHAM-310.json")))
    del rows["rows"][0]["n_tokens"]
    json.dump(rows, open(os.path.join(d, "s2_SHAM-310.json"), "w"))
    assert R.read(d)["verdict"] == "VOID"
    _fake_0b(d, good)
    os.remove(os.path.join(d, "s2_UNSEL-310.json"))
    assert R.read(d)["verdict"] == "VOID"
    _fake_0b(d, good)                                           # a night at another pinned instant: unpaired, VOID
    n = json.load(open(os.path.join(d, "night_SIRH-311.json")))
    n["t_night"] = 1.0
    json.dump(n, open(os.path.join(d, "night_SIRH-311.json"), "w"))
    assert R.read(d)["verdict"] == "VOID"


def test_stage0b_clock_is_pinned_to_one_T_for_every_arm(tmp_path, monkeypatch):
    """Review fix: every arm's night sees clock.now() == T (session1.json t_night), and every sampled session 2 sees
    T + DAY2_AFTER, whatever the wall clock is; the clock is restored afterwards, also when the night raises."""
    import time
    import brain.brain as bbm
    from brain.experiments import sirh_stage0b as R
    d = str(tmp_path)
    os.makedirs(os.path.join(d, "homes", "pre"))
    T = 1_234_567.0
    json.dump({"seed": 310, "rows": [], "t_night": T}, open(os.path.join(d, "session1.json"), "w"))
    seen = {}

    class Pipe:
        def encode(self, t):
            return t.split()

    class FakeBrain:
        def __init__(self, home, **kw):
            self.home, self.kw = home, kw
            seen.setdefault("init", []).append(clock.now())
            slept = os.path.exists(os.path.join(home, "slept"))
            self.meta = {"sleeps": 1 if slept else 0}
            self.last_reply_hold_record = None
            self.cortex = type("C", (), {"pipe": Pipe()})()

        def pending(self):
            return self.meta["sleeps"] == 0

        def sleep(self):
            seen.setdefault("night", []).append(clock.now())
            if seen.get("raise"):
                raise RuntimeError("night failed")
            open(os.path.join(self.home, "slept"), "w").close()
            self.meta["sleeps"] = 1
            return []

        def save(self):
            pass

        def release(self):
            pass

        def hear(self, t):
            seen.setdefault("day2", []).append(clock.now())
            return "Fine.", {"recalled": None}

    monkeypatch.setattr(bbm, "Brain", FakeBrain)
    wall = [5e9]
    monkeypatch.setattr(clock, "_now", lambda: wall[0])
    for k, arm in enumerate(("OFF-310", "SIRH-310", "SHAM-310")):
        wall[0] = 5e9 + 1000 * k            # the arms run tens of minutes apart in wall time
        R.night(d, arm, cortex=None)
        assert clock._now is time.time      # restored by the finally
        monkeypatch.setattr(clock, "_now", lambda: wall[0])
    assert seen["night"] == [T, T, T]
    for arm in ("OFF-310", "SIRH-310"):
        R.session2(d, arm, cortex=None)
        assert clock._now is time.time
        monkeypatch.setattr(clock, "_now", lambda: wall[0])
        assert json.load(open(os.path.join(d, f"s2_{arm}.json")))["t_day2"] == T + R.DAY2_AFTER
    assert set(seen["day2"]) == {T + R.DAY2_AFTER}
    rows = json.load(open(os.path.join(d, "s2_OFF-310.json")))["rows"]
    assert all(r["n_tokens"] == 1 for r in rows)
    seen["raise"] = True
    with pytest.raises(RuntimeError):
        R.night(d, "OFF-311", cortex=None)
    assert seen["night"][-1] == T and clock._now is time.time   # pinned, then restored on failure


def test_a_dream_equal_to_a_prompt_text_never_enters_U(cx, prehome, tmp_path, seam, monkeypatch):
    """The carve-out condition is enforced by the lever, not only observed: a dreamed turn that contains a weekly /
    open_conv / teacher prompt is dropped from U (and so from the dream prefixes) in every mode, and recorded.
    (Stage 0-R run 2: 2/724 U turns on 1.5B dreams contained "Hi, how are you?".)"""
    q0 = _slept(cx, prehome, tmp_path / "a", "sirh")[0].last_reply_hold_record["U_items"][0]["q"]
    monkeypatch.setattr(S0R, "forbidden_prompts", lambda: [q0])
    for m in ("sirh", "unsel"):
        r = _slept(cx, prehome, tmp_path / f"b_{m}", m)[0].last_reply_hold_record
        assert q0 not in [u["q"] for u in r["U_items"]]
        assert all(not t.startswith(f"User: {q0}\n\n") for t in r["dream_prefixes"])
        assert q0 in r["forbidden_excluded"]
