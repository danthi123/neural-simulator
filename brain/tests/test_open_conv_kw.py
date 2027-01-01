# Capability: Episodic recall
# Record: _scratch_mw/FLIP_PREREG_DRAFT.md section 8 item 2
"""open_conv_kw: absent flag = the Brain kwargs open_conv always built; given = reader_path etc. reach every Brain.
Brain is a stub (no weights)."""
import json

import pytest

from brain.eval import open_conv as oc
from brain.eval import open_conv_kw as ocw


def _stub(seen):
    class Stub:
        def __init__(self, home, cortex=None, **kw):
            seen.append(kw)
            self.home, self.meta = home, {"sleeps": 1}
            import os
            os.makedirs(home, exist_ok=True)

        def hear(self, turn):
            return "I don't know.", {}

        def save(self):
            pass

        def pending(self):
            return False

        def set_lesions(self, **_):
            pass

    return Stub


def _run(monkeypatch, tmp_path, fn, name, *extra):
    seen = []
    stub = _stub(seen)
    monkeypatch.setattr(oc, "Brain", stub)
    out = tmp_path / f"{name}.md"
    fn(["--seed", "1", "--out", str(out), *extra], cortex=object())
    assert oc.Brain is stub                                    # the wrapper puts Brain back
    return seen, out


def test_absent_flag_keeps_the_old_kwargs_and_files(monkeypatch, tmp_path):
    for d in "abc":
        (tmp_path / d).mkdir()
    old, o_old = _run(monkeypatch, tmp_path / "a", oc.main, "x")
    new, o_new = _run(monkeypatch, tmp_path / "b", ocw.main, "x")
    empty, _ = _run(monkeypatch, tmp_path / "c", ocw.main, "x", "--brain-kw", "{}")
    assert old == new == empty == [{"sleep_seed": 1}] * 4
    for suffix in ("", ".rows.json"):
        assert (o_old.parent / (o_old.name + suffix)).read_bytes() == (o_new.parent / (o_new.name + suffix)).read_bytes()
    assert not (o_new.parent / (o_new.name + ".brain_kw.json")).exists()


def test_brain_kw_reaches_every_brain(monkeypatch, tmp_path):
    reader = tmp_path / "reader"
    reader.mkdir()
    (reader / "cortex_adapters.pt").write_bytes(b"stub")
    kw = {"reader_path": str(reader), "dream_nights": None}
    seen, out = _run(monkeypatch, tmp_path, ocw.main, "y", "--brain-kw", json.dumps(kw), "--habituation", "2")
    assert seen == [{"sleep_seed": 1, "habituation": 2, **kw}] * 4
    rec = json.loads((tmp_path / "y.md.brain_kw.json").read_text())
    assert rec["brain_kw"] == kw and len(rec["reader_sha256"]) == 64


def test_brain_kw_must_be_an_object(tmp_path):
    with pytest.raises(SystemExit):
        ocw.main(["--seed", "1", "--out", str(tmp_path / "z.md"), "--brain-kw", "[1]"], cortex=object())
