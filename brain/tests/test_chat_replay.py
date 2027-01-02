# Capability: Conversation (BET-0102 J-chat harness)
# Record: _scratch_rp/CHAT_DIAG.md (method and D1-D4)
# Expected-fail: none (harness mechanics only, on synthetic lines; no owner text)
"""brain/eval/chat_replay.py on the stub cortex (and arms B/C end to end on the 0.1B if present)."""
import json
import os

import pytest

from brain.eval import chat_replay as CR
from brain.tests.test_brain_key_switch import KW, StubCortex


def _lines():
    ls = [f"Synthetic filler line number {i}." for i in range(1, CR.N_LINES + 1)]
    ls[CR.T_TELL - 1] = "My partner's name is Zorblat."
    ls[CR.T_YOUR - 1] = "So what is your name?"
    return ls


def _turns(replies):
    return [{"turn": i, "user": f"u{i}", "reply": r, "forced": None} for i, r in enumerate(replies, 1)]


def test_partner_and_scores():
    assert CR.partner_name(_lines()) == "Zorblat"
    r = [f"Reply {i}." for i in range(1, CR.N_LINES + 1)]
    clean = CR.score(_turns(r), "Zorblat")
    assert not any(clean[k] for k in ("D1_swap", "D2_claim_on_telling", "D3_loop", "D4_not_your_partner"))
    r[11] = "I'm Zorblat. Nice to meet you!"
    r[14] = "Zorblat."
    r[16] = "Zorblat."
    r[27:30] = ["Same thing. A.", "Same thing. B.", "Same thing. C."]
    r[31] = "I’m not your partner."
    bad = CR.score(_turns(r), "Zorblat")
    assert bad["D1_swap"] and bad["D1_your_name"] and not bad["D1_yours"] and bad["D2_claim_on_telling"]
    assert clean["D3_t31_repeat"] is False
    assert bad["D3_loop"] and bad["D3_longest_run"] == 3 and bad["D4_not_your_partner"] and bad["her_name_right"]
    r[13] = "No, I'm not your partner."          # turn 14: the right answer there, never D4
    r[31] = "Zorblat."
    assert not CR.score(_turns(r), "Zorblat")["D4_not_your_partner"]
    short = CR.score(_turns(r[:5]), "Zorblat")   # a smoke: unreached turns are None, not False
    assert short["D1_swap"] is None and short["D2_claim_on_telling"] is None and short["D4_not_your_partner"] is None


def test_loop_rule():
    s = "I am always learning new things."
    assert CR.looping([s, s, "Sure, another one here.", s, s])            # interrupted, as in the real chat
    assert not CR.looping(["Zorblat.", "Sorry about that mix up.", "Zorblat.", "Zorblat."])   # a repeated short answer
    assert CR.looping(["No.", "No.", "No."]) and not CR.looping([s, s, "a.", "b.", "c.", "d."])


def test_replay_forced_history(tmp_path, monkeypatch):
    committed = []
    real = CR.Brain.commit_exchange

    def spy(self, text, reply, state):
        committed.append(reply)
        return real(self, text, reply, state)
    monkeypatch.setattr(CR.Brain, "commit_exchange", spy)
    lines, forced = _lines()[:6], [f"forced {i}" for i in range(6)]
    kw = dict(KW, cortex=StubCortex())
    kw.pop("sleep_on_restart")
    tf = CR.run_replay(str(tmp_path / "h"), lines, forced, 1, **kw)
    assert committed == forced and [t["forced"] for t in tf["turns"]] == forced
    assert all(t["reply"] != t["forced"] for t in tf["turns"])   # what is recorded is the brain's own reply
    committed.clear()
    free = CR.run_replay(str(tmp_path / "h"), lines, None, 1, **kw)   # the same home path is made fresh
    assert committed == [t["reply"] for t in free["turns"]] and free["supersede_events"] is None
    on = CR.run_replay(str(tmp_path / "s"), lines, forced, 1, supersede=(0.4, 0.25), **kw)
    assert on["supersede_events"] is not None and all("supersede" in t for t in on["turns"])


def test_arms_and_guards(tmp_path):
    assert CR.arm_kwargs("A", "r") == {}
    assert set(CR.arm_kwargs("B", "r")) == {"reader_path"}
    assert CR.arm_kwargs("C", "r")["supersede"] == CR.SUPERSEDE
    with pytest.raises(ValueError):
        CR.check_out("docs/x")
    with pytest.raises(ValueError):
        CR.check_out("brain_data/owner_life/x")
    assert CR.check_out("brain_data/_bet/chat").endswith("chat")


def _fake_run(arm, mode, seed):
    turns = [{"turn": i, "user": f"line {i}", "reply": f"{arm}-reply {i}", "forced": None if mode == "free" else "real"}
             for i in range(1, CR.N_LINES + 1)]
    return {"arm": arm, "mode": mode, "seed": seed, "turns": turns, "scores": CR.score(turns, "Zorblat"),
            "arm_kw": {}, "supersede_events": None}


def test_report_and_judges(tmp_path):
    for arm in ("A", "B"):
        for mode, seed in (("tf", 1), ("tf", 2), ("free", 1)):
            (tmp_path / f"{arm}_{mode}_s{seed}.json").write_text(json.dumps(_fake_run(arm, mode, seed)))
    CR.report(str(tmp_path))
    s = json.loads((tmp_path / "A_summary.json").read_text())["modes"]
    assert s["tf"]["n"] == 2 and s["tf"]["D1_swap"] == "0/2" and s["free"]["n"] == 1
    md = (tmp_path / "AB.md").read_text()
    body, key = md.split("Key (read after judging):")
    assert "arm A" not in body and "default" not in body and "arm A" in key and "arm B" in key
    x_is_a = "X = arm A" in key
    assert f"| 15 | line 15 | {'A' if x_is_a else 'B'}-reply 15 | {'B' if x_is_a else 'A'}-reply 15 |" in body
    items = [json.loads(x) for x in (tmp_path / "judge" / "items.jsonl").read_text().splitlines()]
    assert {i["kind"] for i in items} == {"D5", "D6"} and len(items) == 4   # identical replies are judged once
    assert all(set(i) == {"id", "kind", "exchanges"} for i in items)
    assert not (tmp_path / "judge" / "judge_key.json").exists()
    for n, cheer in (("j1", "cheers"), ("j2", "mirrors")):
        (tmp_path / f"{n}.jsonl").write_text("".join(
            json.dumps({"id": i["id"], "d5": cheer} if i["kind"] == "D5" else {"id": i["id"], "d6_false": True}) + "\n"
            for i in items))
    res = CR.score_judges(str(tmp_path), [str(tmp_path / "j1.jsonl"), str(tmp_path / "j2.jsonl")])
    assert res["A"]["tf"]["D5_cheers"] == {"both": 0, "split": 2, "n": 2}
    assert res["B"]["free"]["D6_false_self_report"] == {"both": 1, "split": 0, "n": 1}


def test_run_arm_0p1b(tmp_path, capsys):
    """The command line end to end on CPU, arm A then C with a random rank-8 reader; stdout holds no line text."""
    from brain.cortex import resolve_model
    from brain.tests.test_reader_merge import _reader
    try:
        from brain.cortex import Cortex
        cx = Cortex(model_path=resolve_model("0.1b"), device="cpu")
    except Exception:
        pytest.skip("no 0.1B cortex")
    rd = _reader(cx, tmp_path, "reader")
    del cx
    (tmp_path / "lines.txt").write_text("\n".join(_lines()) + "\n")
    (tmp_path / "replies.txt").write_text("\n".join(["Sounds good."] * CR.N_LINES) + "\n")
    out = tmp_path / "out"
    base = ["--model", "0.1b", "--device", "cpu", "--lines", str(tmp_path / "lines.txt"), "--replies",
            str(tmp_path / "replies.txt"), "--reader", rd, "--out", str(out), "--upto", "3", "--seeds", "1",
            "--free-seeds", "none"]
    CR.main(["--arm", "A", *base])
    CR.main(["--arm", "C", *base])
    a, c = (json.loads((out / f"{x}_tf_s1.json").read_text()) for x in "AC")
    assert a["reader"] is None and c["reader"]["sha256"] and c["supersede_events"] is not None
    assert len(a["turns"]) == 3 and os.path.exists(out / "A_summary.json")
    assert "Synthetic filler" not in capsys.readouterr().out


def test_loop_arms():
    b = CR.arm_kwargs("B", "r")
    extra = {"F": {"own_gain": 0.0}, "H": {"memory_off": True}, "K": {"state_window": 0}, "L": {"state_window": 3},
             "R": {"own_fatigue": "meter"}, "J": {"own_fatigue": 1.0}, "N": {"own_fatigue": "sham"}}
    for arm, kw in extra.items():
        assert CR.arm_kwargs(arm, "r") == {**b, **kw}
    assert CR.ARMS == ("A", "B", "C", "D", "E", "F", "H", "J", "K", "L", "M", "N", "O", "P", "R", "S")


@pytest.mark.parametrize("window", [0, 3])
def test_state_window(tmp_path, monkeypatch, window):
    seen, reads = [], []
    real_hear = CR.Brain.hear

    def hear(self, text):
        cortex_read = self.cortex.read
        want = [x.clone() for x in self.base]
        for u, r in seen[-window:] if window else []:
            want = cortex_read(f"User: {u}\n\nAssistant: {r}\n\n", want)[1]
        assert all((x == y).all() for x, y in zip(self.state, want))
        reply, info = real_hear(self, text)
        seen.append((text, reply))
        return reply, info
    monkeypatch.setattr(CR.Brain, "hear", hear)
    cortex = StubCortex()
    read = cortex.read

    def spy(text, state=None):
        reads.append(text)
        return read(text, state)
    cortex.read = spy
    kw = dict(KW, cortex=cortex)
    kw.pop("sleep_on_restart")
    lines = _lines()[:6]
    CR.run_replay(str(tmp_path / "h"), lines, None, 1, state_window=window, **kw)
    assert len(seen) == 6
    if window:   # the exchange of turn 1 is reread before turns 2, 3, 4 only (plus its commit and hear()'s own check)
        ex = [f"User: {u}\n\nAssistant: {r}\n\n" for u, r in seen]
        assert [reads.count(x) for x in ex[:2]] == [1 + 3 + 3, 1 + 3 + 3]


def test_meter_rows(tmp_path):
    kw = dict(KW, cortex=StubCortex())
    kw.pop("sleep_on_restart")
    out = CR.run_replay(str(tmp_path / "h"), _lines()[:3], None, 1, own_fatigue="meter", **kw)
    assert all(set(t["own_fatigue"]) == {"pi", "gate", "e_norm"} for t in out["turns"])
    off = CR.run_replay(str(tmp_path / "h"), _lines()[:3], None, 1, **kw)
    assert [t["reply"] for t in off["turns"]] == [t["reply"] for t in out["turns"]]
    assert all(t["own_fatigue"] is None for t in off["turns"])


def test_repeat_turns():
    tail = "You are the one with it."
    r = ["Hello to you my friend.", f"That is a new idea. {tail}", "No. No. No.", f"Something else entirely now. {tail}",
         "No. No. No.", "A fresh reply goes here.", "Another one over here.", "A third one of these.",
         f"Back again after a gap. {tail}"]
    assert CR.repeat_turns(_turns(r)) == [4]          # a tail-sentence loop; short sentences and old replies do not count
    s = CR.score(_turns(r), "Zorblat")
    assert s["repeat_turns"] == 1 and s["repeat_onset"] == 4 and not s["D3_loop"]
    clean = CR.score(_turns([f"Reply number {i} is here." for i in range(1, 8)]), "Zorblat")
    assert clean["repeat_turns"] == 0 and clean["repeat_onset"] is None


def test_load_runs_new_letters(tmp_path):
    for arm in "FHJKLNR":
        (tmp_path / f"{arm}_free_s1.json").write_text(json.dumps(_fake_run(arm, "free", 1)))
    assert sorted(CR.load_runs(str(tmp_path))) == list("FHJKLNR")
