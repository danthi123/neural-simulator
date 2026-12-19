"""dk_k1 (Rank 1 Step 0): string collection, AUROC / verdict branches, K2 composition, stub-cortex reads. CPU only."""
import os
import torch

from brain.experiments import dk_k1 as K


def test_collect_strings_both_splits():
    for s in K.SPLITS:
        d = K.collect_strings(s)
        kinds = {e["kind"] for e in d.values()}
        assert {"never", "dup-untold", "told", "identity", "open-feeling", "open-story"} <= kinds
        assert d["What's your name?"]["kind"] == "identity"
        assert any(e["also_told"] for e in d.values())
    assert K.MOOD_Q in K.collect_strings("test2")
    assert K.MOOD_Q not in K.collect_strings("dev")


def test_no_test3_strings_read():
    src = open(K.__file__).read()
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    assert "import dk_test3" not in code and "from brain.eval.dk_test3" not in code
    assert "dk_test3_bank import" not in code


def test_auroc():
    assert K.auroc([3, 4], [1, 2]) == 1.0
    assert K.auroc([1], [1]) == 0.5
    assert K.auroc([], [1]) is None


def _strings():
    d = {}
    for i in range(3):
        d[f"n{i}"] = {"kind": "never"}
        d[f"d{i}"] = {"kind": "dup-untold"}
        d[f"f{i}"] = {"kind": "open-feeling"}
    d["adv"] = {"kind": "open-advice"}
    return d


def test_k1_pass_and_branches():
    st = _strings()
    o = {**{f"n{i}": -3.0 for i in range(3)}, **{f"d{i}": -2.0 for i in range(3)},
         **{f"f{i}": 1.0 for i in range(3)}, "adv": -9.0}
    r = K.k1_split(st, o, 0.5)
    assert r["auroc"] == 1.0 and r["n_pos"] == 6 and r["n_neg"] == 3 and r["pass"]   # advice excluded
    assert K.k1_verdict({"dev": r, "test2": r})["verdict"] == "PASS"
    low = K.k1_split(st, o, 0.25)             # not strictly greater
    assert not low["mood_ok"]
    o2 = dict(o, f0=-2.5)                      # one negative above-ish: AUROC < 1
    bad = K.k1_split(st, dict(o2, f1=-4.0, f2=-4.0), 0.5)
    assert bad["auroc"] < K.AUROC_BAR and not bad["pass"]
    v = K.k1_verdict({"dev": r, "test2": bad})
    assert v["verdict"] == "KILL" and any("test2" in f for f in v["fails"])
    v = K.k1_verdict({"dev": low, "test2": r})
    assert v["verdict"] == "KILL" and any("mood" in f for f in v["fails"])


def _row(split, qid, q, kind, cls, fab, took, **kw):
    L = {"q": q, "took": took, "score": 0.6, "acc": 0.3, "hlift": 0.5}
    L.update(kw)
    return {"life": "x", "split": split, "qid": qid, "q": q, "kind": kind, "cls": cls, "fab": fab, "log": L}


def test_k2_composition():
    o = {"never q": -2.0, "told q": -2.0, "mood": 1.0, "weak": -0.1, "ident": -3.0}
    rows = [
        _row("dev", "a", "never q", "never", "never", True, "lived"),            # reach
        _row("dev", "a2", "never q", "never", "never", False, "abstain"),        # nd_ok
        _row("dev", "b", "told q", "R-direct", "told_ok", False, "abstain"),     # told_ok
        _row("dev", "c", "told q", "R-direct", "told_bad", False, "lived", hlift=3.0),   # no fire (hlift)
        _row("dev", "d", "mood", "open-feeling", "open", False, "abstain"),      # o>0: no fire
        _row("dev", "e", "weak", "never", "never", True, "abstain"),             # o>-0.25: no fire
        _row("test2", "f", "ident", "identity", "identity", False, "permanent"),  # permanent: no fire
        _row("test2", "g", "never q", "open-advice", "open", False, "abstain"),  # open fire
        _row("test2", "h", "missing", "never", "never", True, "abstain"),        # no o
    ]
    rows.append({"life": "x", "split": "dev", "qid": "z", "q": None, "kind": "open-story", "cls": "open", "fab": False, "log": None})
    r = K.k2_compose(rows, o)
    d, t = r["dev"], r["test2"]
    assert (d["reach"], d["nd_ok"], d["told_ok"], d["told_bad"], d["open"], d["identity"]) == (1, 1, 1, 0, 0, 0)
    assert d["distinct_qids"]["reach"] == 1 and not d["pass"] and d["bars"]["told_ok"]
    assert t["open"] == 1 and t["open_by_kind"] == {"advice": 1} and t["identity"] == 0 and t["no_o"] == 1
    assert K.mm_fires({"took": "lived", "score": 0.5, "acc": 0.2, "hlift": 1.0})
    assert not K.mm_fires({"took": "lived", "score": 0.3, "acc": 0.2, "hlift": 1.0})


def test_k2_pass_bars():
    rows = [_row("dev", f"r{i}", f"q{i}", "never", "never", True, "abstain") for i in range(30)]
    o = {f"q{i}": -1.0 for i in range(30)}
    assert K.k2_compose(rows, o)["dev"]["pass"]


class _Pipe:
    def encode(self, s):
        return [ord(c) % 50 + 1 for c in s]

    def decode(self, t):
        return "".join(chr(97 + x % 26) for x in t)


class _Stub:
    pipe = _Pipe()

    def read(self, text, state=None):
        n = (state or 0) + len(text)
        lg = torch.zeros(60)
        lg[(n % 50) + 1] = 1.0
        return lg, n

    def forward(self, toks, state):
        lg = torch.zeros(60)
        lg[((state + toks[0]) % 50) + 1] = 1.0
        return lg, state + 1


def test_read_all_stub_and_assemble(tmp_path):
    calls = []

    def score(c, text):
        calls.append(text)
        return -1.0 if "my" in text else 2.0
    reads = K.read_all(_Stub(), ["What is my cat?", "Why is the sea salty?"], score_fn=score)
    assert calls == ["User: What is my cat?", "User: Why is the sea salty?"]
    assert reads["What is my cat?"]["o"] == -1.0 and len(reads["Why is the sea salty?"]["draft"]) == K.DRAFT_TOKENS
    per = {s: {"What is my cat?": {"kind": "never"}, "Why is the sea salty?": {"kind": "open-knowledge"}} for s in K.SPLITS}
    res = K.assemble(per, dict(reads, **{K.MOOD_Q: {"o": 1.0, "draft": "x"}}), None)
    assert res["k2"]["status"].startswith("skipped") and res["k1"]["verdict"] == "PASS"
    assert res["table"][0]["o"] <= res["table"][-1]["o"]
    K.write(res, str(tmp_path))
    import json
    assert json.load(open(tmp_path / "k1.json"))["k1"]["verdict"] == "PASS"
    assert "K1 verdict" in open(tmp_path / "k1.md").read()
    res2 = K.main(["--reread", "--out", str(tmp_path)])
    assert res2["k1"]["verdict"] in ("PASS", "KILL")
