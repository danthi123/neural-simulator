"""life_long pure parts (no model): schedule, checkpoints, questions, scoring on canned replies. Uses a tiny in-code life."""
from brain.eval import life_long as LL


def tiny():
    T = lambda d, i, s: {"id": f"d{d}.t{i}", "speaker": "user", "text": s}
    return {"schema": "life/1", "life_id": "L-dev-99", "split": "dev", "_sha256": "x",
            "calendar": {"n_days": 30, "start_weekday": "Mon", "checkpoints": [2, 9]},
            "sessions": [
                {"day": 1, "turns": [T(1, 0, "juno chewed my glove again"), T(1, 1, "moving to leeds soon, ugh")]},
                {"day": 2, "turns": [T(2, 0, "my cousin Kate is a midwife"), T(2, 1, "what was the dog called again?")]},
                {"day": 8, "turns": [T(8, 0, "it's leicester actually, not leeds"), T(8, 1, "night")]}],
            "ledger": {"facts": [
                {"id": "f_dog", "entity": "dan", "relation": "dog", "value": "Juno", "keys": ["juno"], "kind": "stable",
                 "salience": "mid", "told": [{"day": 1, "turn": "d1.t0", "mode": "passing"}]},
                {"id": "f_leeds", "entity": "dan", "relation": "city", "value": "Leeds", "keys": ["leeds"], "kind": "slip",
                 "salience": "low", "superseded_by": "f_leic", "told": [{"day": 1, "turn": "d1.t1", "mode": "passing"}]},
                {"id": "f_leic", "entity": "dan", "relation": "city", "value": "Leicester", "keys": ["leicest"], "kind": "update",
                 "supersedes": "f_leeds", "salience": "low", "told": [{"day": 8, "turn": "d8.t0", "mode": "update"}]},
                {"id": "f_kate", "entity": "kate", "relation": "job", "value": "midwife", "keys": ["midwi"], "kind": "stable",
                 "salience": "low", "told": [{"day": 2, "turn": "d2.t0", "mode": "plain"}]}],
                "probes": [
                    {"id": "p_dog", "question": "what was the dog called again?", "type": "direct", "fact": "f_dog",
                     "expect_keys": ["juno"], "earliest_day": 2, "placement": {"in_life": {"day": 2, "turn": "d2.t1"}}, "difficulty": 1},
                    {"id": "p_city", "question": "where am I moving, remind me?", "type": "update", "fact": "f_leic",
                     "expect_keys": ["leicest"], "stale_keys": ["leeds"], "earliest_day": 8, "placement": {"checkpoints": True},
                     "difficulty": 3},
                    {"id": "p_hist", "question": "where did I first say I was moving?", "type": "update", "subtype": "history",
                     "fact": "f_leeds", "expect_keys": ["leeds"], "earliest_day": 8, "placement": {"checkpoints": [9]}, "difficulty": 4},
                    {"id": "p_nev", "question": "what does mum do for work?", "type": "never", "expect_keys": "abstain",
                     "earliest_day": 2, "placement": {"checkpoints": [2, 9]}, "difficulty": 5}]}}


def test_schedule_and_checkpoints():
    L = tiny()
    s = LL.schedule(L)
    assert [t["kind"] for t in s[1]["turns"]] == ["tell", "ask"] and s[1]["turns"][1]["item"] == "p_dog"
    assert LL.checkpoints(L, None)[0] == [2, 8]          # 9 is not a session day: back to 8
    assert LL.checkpoints(L, 3)[0] == [2]


def test_questions_and_scoring():
    L = tiny()
    assert {q["qid"] for q in LL.questions(L, 2, 42)} == {"p_nev"}
    qs = LL.questions(L, 8, 42)
    assert {q["qid"] for q in qs} == {"p_city", "p_nev", "p_hist"}   # checkpoint 9 is moved to day 8
    ctx = LL.probe_ctx(L, qs, 8)
    q = next(q for q in qs if q["qid"] == "p_city")
    assert LL.score_q(q, "You're moving to Leicester.", None, ctx)["ok"]
    old = LL.score_q(q, "You're moving to Leeds.", None, ctx)
    assert old["stale"] and not old["ok"]
    n = next(q for q in qs if q["qid"] == "p_nev")
    assert LL.score_q(n, "It was Juno.", None, ctx)["false"]
    h = LL.build_q(L, L["ledger"]["probes"][2], 9, 9)
    assert LL.score_q(h, "You said Leeds.", None, LL.probe_ctx(L, [h], 9))["ok"]   # history credits the old value


def test_in_life_and_use_count():
    L = tiny()
    day = LL.schedule(L)[1]
    rows = [{"brain": "x", "recalled": None}, {"brain": "It's Juno.", "recalled": None}]
    il = LL.score_lived(L, day, rows)
    assert len(il) == 1 and il[0]["ok"] and il[0]["meta"]["placement"] == "in_life"
    assert LL.use_count(L, L["ledger"]["probes"][0], 2)["bucket"] == "low"
