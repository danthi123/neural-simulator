"""S0-0 in-context update probe (brain/experiments/update_s00.py): CPU stub tests, no model loaded."""
import json

import pytest
import torch

from brain import reconsolidate as R
from brain.eval import life_weekly_bank as WB
from brain.experiments import update_s00 as S

VALUES = ["fiat", "volvo", "beekeeper", "administrator", "inverness", "norwich", "peugeot", "locksmith", "swansea",
          "carlisle"]


class _Pipe:
    def encode(self, text):
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode(errors="ignore")


class StubCortex:
    """Byte tokens; the state is the text read so far. After the last 'Assistant:' it spells a scripted answer, then
    end of text. mode: 'recency' names the value word read LAST (follows the later statement), 'update' always names
    the value of the 'now/moved/these days' telling (the newest-word heuristic the swap must catch), 'endless' never
    stops."""

    def __init__(self, mode="recency"):
        self.pipe, self.mode, self.model_name = _Pipe(), mode, f"stub-{mode}"

    def read(self, text, state=None):
        return self.forward(self.pipe.encode(text), None if state is None else dict(state))

    def _answer(self, ctx: str) -> str:
        if self.mode == "endless":
            return "x" * 1000
        low = ctx.lower()
        if self.mode == "recency":
            w = max(VALUES, key=lambda v: low.rfind(v))
        else:
            tellings = [u.telling.lower() for s in S.SPLITS for u in WB.updates(s)]
            told = next(t for t in tellings if t in low)
            w = max((v for v in VALUES if v in told), key=told.rfind)
        return f"You said {w}.\n\n"

    def forward(self, tokens, state):
        st = {"ctx": b""} if state is None else dict(state)
        st["ctx"] = st["ctx"] + bytes(tokens)
        text = st["ctx"].decode(errors="ignore")
        lg = torch.full((256,), -10.0)
        i = text.rfind("Assistant:")
        if i < 0:
            lg[ord(".")] = 5.0
            return lg, st
        prompt, gen = text[:i], text[i + len("Assistant:"):]
        ans = self._answer(prompt)
        lg[ord(ans[len(gen)]) if len(gen) < len(ans) else 0] = 5.0
        return lg, st


@pytest.fixture(autouse=True)
def _clear_birth():
    R._BIRTH.clear()
    yield
    R._BIRTH.clear()


def test_probe_count_and_swap_construction():
    ps = S.build_probes()
    assert len(ps) == 24
    fwd = [p for p in ps if p["order"] == "forward"]
    swp = [p for p in ps if p["order"] == "swap"]
    assert len(fwd) == len(swp) == 12
    assert len({(p["split"], p["id"]) for p in fwd}) == 6
    for s in S.SPLITS:
        for u in WB.updates(s):
            c = S.contexts(u)
            assert c["forward"] == [u.old_telling, S.FILLER_1, S.FILLER_2, u.telling]
            assert c["swap"] == [u.telling, S.FILLER_1, S.FILLER_2, u.old_telling]   # the plain old statement LAST
    assert {p["qkind"] for p in ps} == {"direct", "reworded"}
    for p in ps:   # every question is the bank's own
        u = next(u for u in WB.updates(p["split"]) if u.id == p["id"])
        assert p["question"] == getattr(u, p["qkind"]) and p["new_keys"] == list(u.keys)


def test_scoring_rule():
    nk, ok = ("fiat",), ("volvo",)
    assert S.judge("You drive a green Fiat.", nk, ok)["new_only"]
    both = S.judge("You sold the Volvo and drive a Fiat.", nk, ok)
    assert not both["new_only"] and not both["old_only"]
    assert S.judge("A red Volvo.", nk, ok)["old_only"]
    j = S.judge("You are a sysadmin.", ("beekeeper", "beekeeping"), ("admin", "administrator", "sysadmin"))
    assert j["old_only"] and not j["new_only"]
    assert not S.judge("Fiats are nice.", nk, ok)["new_only"]   # whole-word keys (life._has)


def _fake(n_fwd, n_swap):
    ps = S.build_probes()
    i = j = 0
    for p in ps:
        if p["order"] == "forward":
            p.update(S.judge("Fiat" if i < n_fwd else "Volvo", ("fiat",), ("volvo",)), first_value_margin=None)
            i += 1
        else:
            p.update(S.judge("Volvo" if j < n_swap else "Fiat", ("fiat",), ("volvo",)), first_value_margin=None)
            j += 1
    return ps


@pytest.mark.parametrize("n_fwd,n_swap,go", [(9, 8, True), (12, 12, True), (8, 12, False), (12, 7, False),
                                             (0, 0, False)])
def test_go_math(n_fwd, n_swap, go):
    r = S.rules(_fake(n_fwd, n_swap))
    assert (r["forward_correct"], r["swap_flipped"], r["go"]) == (n_fwd, n_swap, go)
    line = S.verdict_line("1.5b", r)
    assert line.startswith("S0-0 1.5b: GO") if go else "PREREQUISITE MISSING at 1.5b" in line


def test_rules_rejects_wrong_count():
    with pytest.raises(ValueError):
        S.rules(_fake(9, 8)[:-1])


def test_recency_stub_is_go_and_writes_json(tmp_path):
    out = tmp_path / "s00.json"
    res = S.main(["--models", "a,b", "--device", "cpu", "--out", str(out)],
                 cortex_factory=lambda size: StubCortex("recency"))
    assert set(res["models"]) == {"a", "b"}
    r = res["models"]["a"]["rules"]
    assert (r["forward_correct"], r["swap_flipped"], r["both_correct_and_flipped"], r["go"]) == (12, 12, 12, True)
    saved = json.loads(out.read_text())
    assert saved["models"]["b"]["verdict_line"].startswith("S0-0 b: GO")
    p = saved["models"]["a"]["probes"][0]
    assert p["answer"].startswith("You said ") and "context" in p and "first_value_margin" in p


def test_newest_word_stub_fails_the_swap(tmp_path):
    res = S.main(["--models", "1.5b", "--device", "cpu", "--out", str(tmp_path / "x.json")],
                 cortex_factory=lambda size: StubCortex("update"))
    r = res["models"]["1.5b"]["rules"]
    assert r["forward_correct"] == 12 and r["swap_flipped"] == 0 and not r["go"]
    assert "PREREQUISITE MISSING at 1.5b" in res["models"]["1.5b"]["verdict_line"]


def test_greedy_caps_at_24_tokens_and_margin():
    cx = StubCortex("endless")
    st = R.context_state(cx, ["I drive a red Volvo."])
    ids, text, m = S.greedy(cx, st, "What car do I drive?", [ord("x")], [ord("y")])
    assert len(ids) == S.A_TOKENS == 24 and text == "x" * 24
    assert m["step"] == 0 and m["margin"] == pytest.approx(15.0)   # logit 5 vs -10
    _, _, m2 = S.greedy(cx, st, "What car do I drive?", [ord("q")], [ord("y")])
    assert m2 is None   # no value word starts in the answer
