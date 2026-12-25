"""A2 instrument fixes: think-stripping, dedupe with marks copied back, UNDEFINED headline without gates (no model, no network)."""
from brain.eval import uu_bundle as B
from brain.eval import uu_score as S


def test_strip_think():
    assert B.strip_think("<think>plan</think>Hello there")[0] == "Hello there"
    assert B.strip_think("<think>plan only")[0] == ""
    assert B.strip_think("reasoning</think>Answer")[0] == "Answer"
    assert B.strip_think("plain") == ("plain", False)


def test_label_arms_list_and_str():
    assert S._arms("intact") == ["intact"] and S._arms(["a", "b"]) == ["a", "b"]
    assert S._lab({"C1": ["a", "b"], "C2": "c"}, "b") == "C1" and S._lab({"C1": ["a", "b"], "C2": "c"}, "c") == "C2"


def test_schema_ok():
    full = {"uu": 1, "used_facts": [], "intrusion": 0, "invention": 0, "stale": 0, "broken": 0, "note": "x"}
    assert S.schema_ok(full, "uu") and not S.schema_ok({**full, "uu": None}, "uu") and S.schema_ok({**full, "uu": None}, "control")
    assert not S.schema_ok({k: v for k, v in full.items() if k != "stale"}, "uu")


def test_v3_drop_rule():
    mk = lambda arm, a, b: {"type": "uu", "arm": arm, "life": "L", "qid": "q", "j1": {"uu": a}, "j2": {"uu": b}}
    assert S.v3_drops([mk("ref:generic", 1, 1)]) == {("L", "q")}
    assert S.v3_drops([mk("ref:generic", 1, 0)]) == set()
    assert S.v3_drops([mk("ref:informed", 1, 1)]) == {("L", "q")}
    assert S.v3_drops([mk("ref:informed", 2, 1)]) == set()
