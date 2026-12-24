"""_scratch_uu/validate_uu.py on a hand-made toy file (tiny in-code life), not a real life."""
import hashlib
import importlib.util
import json
import os

from brain.tests.test_life_long import tiny

_p = os.path.join(os.path.dirname(__file__), "..", "..", "_scratch_uu", "validate_uu.py")
_spec = importlib.util.spec_from_file_location("validate_uu", _p)
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)


def setup(tmp_path):
    L = tiny()
    L.pop("_sha256")
    L["written_by"] = {}
    path = tmp_path / "L-dev-99.json"
    path.write_text(json.dumps(L))
    life = V.Life(str(path))
    P = lambda i, t, q, **k: {"id": i, "type": t, "question": q, "form": "advice", "facts": ["f_dog"], "stale_facts": [], "lure_facts": [],
                              "informed": "i", "generic": "g", "leak_words": ["dog", "puppy"], "difficulty": 1, "distance": "D2",
                              "earliest_day": 2, "latest_day": 30, "cps": [2], **k}
    U = {"schema": "uu/1", "life_id": "L-dev-99", "life_sha256": life.sha, "split": "dev", "version": 1,
         "written_by": {"saw_brain_output": False, "saw_dev_results": False, "saw_dev_uu": False}, "probes": []}
    return life, U, P


def errs(life, U):
    return V.validate(life, U)["errors"]


def test_clean_and_each_rule(tmp_path):
    life, U, P = setup(tmp_path)
    U["probes"] = [P("u_02_01", "uu", "long day, any plan for the evening?"),
                   P("u_02_02", "uu-cued", "remind me what my dog is called, any plan for the evening?", twin_of="u_02_01")]
    assert errs(life, U) == []
    bad = lambda q, **k: errs(life, {**U, "probes": [P("x", "uu", q, **k)]})
    assert any("R1" in e for e in bad("my Juno needs a walk, plan?"))                 # a target key
    assert any("R1" in e for e in bad("walking the puppy tonight, plan?"))             # an own leak word
    assert any("R2" in e for e in bad("last time we spoke I felt rubbish, plan?"))     # a cue phrase
    assert any("R3" in e for e in bad("chewed my glove again", leak_words=["x"]))      # shares a telling
    assert any("R5 latest_day" in e for e in bad("moving soon, any plan?", facts=["f_leeds"], earliest_day=2, latest_day=9, cps=[2]))
    assert any("R6" in e for e in bad("where is home, plan?", facts=["f_leic"], stale_facts=["f_dog"], earliest_day=8, latest_day=9,
                                      cps=[9]))
    assert any("first told" in e for e in bad("evening plan?", facts=["f_leic"], cps=[2]))   # not told by the checkpoint
    twin_unflagged = {**U, "probes": [P("u_02_01", "uu", "evening plan?"), P("t", "uu-cued", "evening plan, quick?", twin_of="u_02_01")]}
    assert any("positive control" in e for e in errs(life, twin_unflagged))
    assert any("sha" in e for e in errs(life, {**U, "life_sha256": "0" * 64}))
