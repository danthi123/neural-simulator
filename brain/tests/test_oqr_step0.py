"""OQR Step 0 (brain/reconsolidate.py, brain/experiments/oqr_step0.py): CPU stub tests, no model loaded."""
import json

import pytest
import torch

from brain import reconsolidate as R
from brain.eval import life, life_bank_test2, life_weekly_bank as WB
from brain.experiments import oqr_step0 as S


class _Pipe:
    def encode(self, text):
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode(errors="ignore")


class StubCortex:
    """Byte tokens. The state is one flag: set once a 'Z' has been read. Before it the greedy answer is 'a' (logit 5 vs
    3), after it 'b' (logit 1 vs 3). blind=True: the flag is never set (the context cannot change the answer)."""

    def __init__(self, blind=False):
        self.pipe, self.blind, self.model_name = _Pipe(), blind, "stub"

    def read(self, text, state=None):
        return self.forward(self.pipe.encode(text), None if state is None else state.clone())

    def forward(self, tokens, state):
        st = torch.zeros(1) if state is None else state.clone()
        if not self.blind and ord("Z") in tokens:
            st[0] = 1.0
        lg = torch.full((256,), -10.0)
        lg[ord("a")] = 5.0 - 4.0 * float(st[0])
        lg[ord("b")] = 3.0
        return lg, st

    def speak(self, logits, state, max_tokens=24, temperature=1.0, top_p=0.3, **kw):
        return "Who is it? more", state


O, N_SAME, N_NEW = "I drive a red Volvo.", "It is a nice car.", "Zoe sold it; I drive a Fiat now."


def test_own_question_and_greedy_answer():
    cx = StubCortex()
    assert R.own_question(cx, O) == "Who is it?"
    ids, a = R.greedy_answer(cx, [O], "Who is it?")
    assert a == "a" * R.A_TOKENS and len(ids) == R.A_TOKENS == 12
    _, a_n = R.greedy_answer(cx, [O, N_NEW], "Who is it?")
    assert a_n == "b" * 12


def test_K_zero_on_identical_contexts_and_blind_cortex():
    cx = StubCortex()
    ids, _ = R.greedy_answer(cx, [O], "Who is it?")
    assert R.answer_logp(cx, [O], "Who is it?", ids) == R.answer_logp(cx, [O], "Who is it?", ids)
    assert R.mismatch(cx, O, N_SAME, "Who is it?", ids)["K"] == pytest.approx(0.0, abs=1e-9)   # n leaves the answer
    blind = StubCortex(blind=True)
    assert R.mismatch(blind, O, N_NEW, "Who is it?", ids)["K"] == pytest.approx(0.0, abs=1e-9)
    assert R.mismatch(cx, O, N_NEW, "Who is it?", [])["K"] == 0.0


def test_K_sign_and_terms():
    cx = StubCortex()
    ids, _ = R.greedy_answer(cx, [O], "Who is it?")
    m = R.mismatch(cx, O, N_NEW, "Who is it?", ids)
    assert m["K"] > 1.0 and m["n_tokens"] == 12
    assert m["K"] == pytest.approx(m["lp_o"] - m["lp_on"])
    lsm0, lsm1 = torch.log_softmax(torch.tensor([5.0, 3.0] + [-10.0] * 254), 0)[0], \
        torch.log_softmax(torch.tensor([1.0, 3.0] + [-10.0] * 254), 0)[0]
    assert m["K"] == pytest.approx(12 * float(lsm0 - lsm1), rel=1e-5)
    # a context that already holds the change: a further telling cannot lower its answer again
    ids_n, _ = R.greedy_answer(cx, [N_NEW], "Who is it?")
    assert R.mismatch(cx, N_NEW, O, "Who is it?", ids_n)["K"] == pytest.approx(0.0, abs=1e-9)


def test_pair_set_counts_and_flags():
    p42, p43, both = S.build_pairs([42]), S.build_pairs([43]), S.build_pairs([42, 43])
    for p in (p42, p43):                    # 6 day-2 tellings x 5 day-1 tellings + 3 + 3 + 1
        assert len(p) == 37 and sum(x["update"] for x in p) == 6 and sum(x["dh"] for x in p) == 3
    assert len(both) == 47                  # 15 update-telling pairs and d01's 5 are shared by s42 and s43
    upd = [x for x in both if x["update"]]
    assert len(upd) == 6 and all(x["new_keys"] for x in upd)
    assert {(x["o_item"], x["n_item"]) for x in upd if x["source"] == "bank"} == \
        {("volvo", "u_car"), ("admin", "u_job"), ("u_city:old", "u_city")}
    assert all(x["seeds"] == [42, 43] for x in upd if x["source"] == "bank")
    assert sum(x["dh"] for x in both) == 5 and not any(x["dh"] and x["update"] for x in both)
    verb = [x for x in both if x["source"] == "verbatim"]
    assert len(verb) == 1 and verb[0]["o"] == verb[0]["n"] == "I drive a red Volvo." and not verb[0]["update"]
    assert len({(x["o"], x["n"]) for x in both}) == len(both)
    # scratch: fixed here, not from TEST2 or any bank telling, and each compatible pair shares its update's o
    tellings = {u.telling for u in WB.TEST2 + WB.DEV} | {u.old_telling for u in WB.TEST2 + WB.DEV}
    tellings |= {getattr(i, "telling", None) for i in life_bank_test2.ALL.values()} if hasattr(life_bank_test2, "ALL") else set()
    tellings |= {getattr(i, "telling", None) for i in life.use_split("dev").ALL.values()}
    for o, n, _ in S.SCRATCH_UPDATES:
        assert o not in tellings and n not in tellings
    assert [o for o, _ in S.SCRATCH_COMPATIBLE] == [o for o, _, _ in S.SCRATCH_UPDATES]
    assert S.build_pairs([42, 43]) == both   # deterministic


def _p(K, update=False, source="bank", dh=False, new=None):
    return {"o": f"o{K}", "n": f"n{K}", "K": K, "update": update, "source": source, "dh": dh, "a_n_new": new}


def test_rules_pass_and_bar():
    pairs = [_p(3.0 + i, True, new=i > 0) for i in range(6)] + [_p(1.5), _p(1.9, dh=True), _p(0.1, source="verbatim")]
    r = S.rules(pairs)
    assert r["S1"]["gap"] == pytest.approx(1.1) and not r["S1"]["stop"] and r["S1"]["max_nonupdate_dh"]
    assert not r["S2"]["stop"] and r["S3"]["named"] == 5 and not r["S3"]["build_without_teach"]
    assert r["verdict"] == "PASS" and r["bar"] == pytest.approx(2.45) and r["teach"] is True
    assert "VERDICT PASS" in S.verdict_line(r) and "suggested bar 2.450" in S.verdict_line(r)


def test_rules_stops():
    ups = [_p(3.0 + i, True, new=True) for i in range(6)]
    r = S.rules(ups + [_p(2.01), _p(0.0, source="verbatim")])            # gap 0.99 < 1.0
    assert r["S1"]["stop"] and r["verdict"] == "STOP S1: method" and r["bar"] is None
    r = S.rules(ups + [_p(2.0), _p(0.0, source="verbatim")])             # gap exactly 1.0: passes
    assert not r["S1"]["stop"] and r["verdict"] == "PASS"
    r = S.rules(ups + [_p(0.0), _p(-0.31, source="verbatim")])           # |K| > 0.3 on the verbatim
    assert r["S2"]["stop"] and r["verdict"] == "STOP S2: instrument broken" and r["bar"] is None
    assert not S.rules(ups + [_p(0.0), _p(0.3, source="verbatim")])["S2"]["stop"]
    # the verbatim re-telling is a non-update pair in S1
    r = S.rules(ups + [_p(0.0), _p(2.5, source="verbatim")])
    assert r["S1"]["max_nonupdate_K"] == 2.5 and r["S1"]["stop"]
    ups4 = [_p(3.0 + i, True, new=i < 4) for i in range(6)]
    r = S.rules(ups4 + [_p(0.0), _p(0.0, source="verbatim")])
    assert r["S3"]["named"] == 4 and r["S3"]["build_without_teach"] and r["teach"] is False and r["verdict"] == "PASS"
    with pytest.raises(ValueError):
        S.rules(ups[:5] + [_p(0.0), _p(0.0, source="verbatim")])


def test_main_with_stub_is_deterministic(tmp_path):
    outs = []
    for k in range(2):
        f = tmp_path / f"o{k}.json"
        S.main(["--seeds", "42,43", "--device", "cpu", "--out", str(f)], cortex=StubCortex())
        d = json.loads(f.read_text())
        outs.append((d["pairs"], d["rules"], d["verdict_line"]))
    assert outs[0] == outs[1]
    pairs, r, _ = outs[0]
    assert len(pairs) == 47 and all("K" in p and "a_n" in p and "q_o" in p for p in pairs)
    assert r["S2"]["K"] == 0.0   # the stub reads no 'Z' in the verbatim re-telling
