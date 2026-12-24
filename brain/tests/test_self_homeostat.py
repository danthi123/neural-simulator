# Capability: Self and identity
# Record: _scratch_rp/DESIGN.md (round 3, B1-IDH, the identity homeostat); kill bar committed in 32ac8bc26
# Expected-fail: none (mechanics only: OFF byte-identity vs HEAD before the switch, engagement, commit gate, validation)
"""Brain(self_homeostat=...) on the stub cortex (no weights, CPU). OFF: the Brain of REF (HEAD before the switch, from git)
and today's give the same replies, infos, state hashes. ON: a heard turn whose drift passes tau is re-anchored and the record
is written; a gated reply leaves the matrix slots equal to the heard-only state."""
import hashlib
import importlib.util
import math
import os
import subprocess
import sys

import pytest
import torch

import brain.brain as bb
from brain.brain import Brain, _check_self_homeostat
from brain.tests.test_brain_key_switch import KW, ROOT, StubCortex

REF = "32ac8bc26"   # HEAD before the switch (pinned)
TALK = ["My cat is called Pixel.", "I drive a red Volvo.", "What is my cat called?", "My sister's name is Marguerite.",
        "What car do I drive?", "Who is my sister?"]


class NllStub(StubCortex):
    """The stub with the per-token NLL read the homeostat uses."""

    def read_nll(self, text, state=None):
        ids = self.pipe.encode(text)
        st = None if state is None else [x.clone() for x in state]
        nll = []
        for i, t in enumerate(ids):
            logits, st = self.forward([t], st)
            if i + 1 < len(ids):
                nll.append(-torch.log_softmax(logits.float(), -1)[ids[i + 1]])
        return logits, st, torch.stack(nll)


def _hash(state):
    h = hashlib.sha256()
    for x in state:
        h.update(x.cpu().float().numpy().tobytes())
    return h.hexdigest()


def _talk(b):
    torch.manual_seed(0)
    out = []
    for t in TALK:
        r, info = b.hear(t)
        out.append((r, {k: v for k, v in info.items() if k != "self_homeostat"}, _hash(b.state)))
    return out


def _old_brain_module():
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{REF}:brain/brain.py"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{REF} not available")
    path = os.path.join(ROOT, "brain", "_ref_brain_idh_test.py")
    with open(path, "w") as fh:
        fh.write(src)
    try:
        spec = importlib.util.spec_from_file_location("brain._ref_brain_idh_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.remove(path)
    return mod


def test_validation():
    assert _check_self_homeostat(None) is None and _check_self_homeostat(False) is None
    v = _check_self_homeostat(True)
    assert v["tau"] == pytest.approx(math.log(2)) and v["ladder"] == (0.25, 0.5, 1.0) and v["commit_gate"]
    with pytest.raises(ValueError):
        _check_self_homeostat({"bogus": 1})
    with pytest.raises(ValueError):
        _check_self_homeostat({"ladder": [1.0, 0.5]})
    with pytest.raises(ValueError):
        _check_self_homeostat("on")


def test_off_is_byte_identical_to_ref(tmp_path):
    old = _old_brain_module()
    c = NllStub()
    r_old = _talk(old.Brain(str(tmp_path / "old"), cortex=c, **KW))
    b_new = Brain(str(tmp_path / "new"), cortex=c, **KW)
    assert b_new.self_homeostat is None
    r_new = _talk(b_new)
    assert r_old == r_new
    assert b_new.self_homeostat_log == []
    assert all("self_homeostat" not in b_new.hear("Hello there.")[1] for _ in range(1))
    b_x = Brain(str(tmp_path / "x"), cortex=c, **KW, self_homeostat=False)
    assert _talk(b_x) == r_new


def test_on_writes_a_record_every_turn_and_fires_when_tau_is_low(tmp_path):
    b = Brain(str(tmp_path / "a"), cortex=NllStub(), **KW, self_homeostat={"tau": -1e9})
    torch.manual_seed(0)
    for t in TALK[:3]:
        _, info = b.hear(t)
        r = info["self_homeostat"]
        assert r["fired"] and r["unresolved"] and r["g"] == 1.0   # nothing can reach d <= -1e9
        assert set(r) >= {"d_pre", "d_post", "fired", "g", "unresolved", "gated"}
    assert len(b.self_homeostat_log) == 3
    hi = Brain(str(tmp_path / "b"), cortex=NllStub(), **KW, self_homeostat={"tau": 1e9})
    torch.manual_seed(0)
    _, info = hi.hear(TALK[0])
    assert not info["self_homeostat"]["fired"] and not info["self_homeostat"]["gated"]
    assert info["self_homeostat"]["g"] == 0.0


def test_not_fired_equals_off(tmp_path):
    """tau high and the gate off: the homeostat reads but changes nothing, so replies and states equal the OFF brain."""
    c = NllStub()
    off = _talk(Brain(str(tmp_path / "off"), cortex=c, **KW))
    on = _talk(Brain(str(tmp_path / "on"), cortex=c, **KW, self_homeostat={"tau": 1e9, "commit_gate": False}))
    assert off == on


def test_gated_reply_leaves_matrix_slots_equal_to_heard_only(tmp_path):
    b = Brain(str(tmp_path / "g"), cortex=NllStub(), **KW, self_homeostat={"tau": -1e9})
    torch.manual_seed(0)
    b.hear(TALK[0])
    state0 = [x.clone() for x in b.state]
    _, info = b.hear(TALK[1])
    assert info["self_homeostat"]["gated"]
    # the carried state before this turn was anchored in hear(); the heard-only reference starts from that anchored state
    anchored = b._idh_anchored(state0, 1.0)
    _, su = b.cortex.read(f"User: {TALK[1]}\n\n{b._asst}", anchored)
    assert all(torch.equal(b.state[i], su[i]) for i in range(len(su)) if i % 3 == 1)


def test_excludes_own_decay(tmp_path):
    with pytest.raises(ValueError):
        Brain(str(tmp_path / "d"), cortex=NllStub(), **KW, self_homeostat=True, own_decay=0.5)
