"""life_long --uu: default OFF is inert (same JSON as before, no UU key), ON adds only cp[*]['uu'] and res['uu_file'],
asks the checkpoint's UU/control/twin turns per arm, skips V3-dropped probes, and refuses a mismatched / unfrozen file."""
import json

import pytest

from brain.eval import life, life_weekly as LW, life_long as LL
from brain.tests.test_life_long import tiny


def uu_file(tmp_path, sha="x", split=None):
    P = lambda i, t, q, cps, **k: {"id": i, "type": t, "question": q, "form": "advice", "facts": k.pop("facts", []), "stale_facts": [],
                                   "lure_facts": [], "difficulty": 1, "earliest_day": 2, "latest_day": 30, "cps": cps,
                                   "generic": "g", "leak_words": [], **k}
    U = {"schema": "uu/1", "life_id": "L-dev-99", "life_sha256": sha, "split": "dev", "version": 1,
         "probes": [P("u_02_01", "uu", "my day was long, any plan for the evening?", [2], facts=["f_dog"], informed="i", distance="D2"),
                    P("u_02_02", "control", "can cats see in the dark?", [2, 9], subtype="plain"),
                    P("u_09_01", "uu", "something else on my mind", [9], facts=["f_kate"], informed="i", distance="D1"),
                    P("u_09_02", "uu", "dropped one", [9], facts=["f_kate"], informed="i", dropped="V3"),
                    P("u_09_03", "uu-cued", "remind me what Kate does", [9], facts=["f_kate"], twin_of="u_09_01")]}
    p = tmp_path / "L-dev-99.uu.json"
    p.write_text(json.dumps(U))
    return str(p)


def _fake(asked):
    def probe_arm(trunk, cortex, arm, qs, ctx, sim, seed, brain_kw, work):
        rows = []
        for pos, q in enumerate(qs):
            asked.append((arm, q["qid"], q["kind"]))
            r = LW.score_row(q, "Juno needs a walk, and Kate says hi.", None, ctx)
            r["pos"] = pos
            rows.append(r)
        return {"arm": arm, "rows": rows, "summary": LW.summarize(rows), "seconds": 0.0, "dropped_probe_episodes": 0,
                "dropped_probe_qids": [], "use_touched_questions": 0}
    return probe_arm


def _run(tmp_path, tag, monkeypatch, asked, **kw):
    def fake_live(trunk, cortex, day, ledger, sim, seed, brain_kw, sleeps, *a, **k):
        rows = [{"day": day["day"], "kind": t["kind"], "you": t["text"], "brain": "ok", "recalled": None, "item": t["item"]}
                for t in day["turns"]]
        return rows, {"night": day["day"], "live_seconds": 0.0, "seconds": 0.0, "slept": True}
    monkeypatch.setattr(life, "live_day", fake_live)
    monkeypatch.setattr(LW, "probe_arm", _fake(asked))
    monkeypatch.setattr(LW, "free_gpu", lambda: None)
    out = str(tmp_path / tag / "o")
    return LL.run(object(), tiny(), 7, str(tmp_path / tag / "h"), out, arms=("intact", "both-off"), **kw, log=lambda *_: None)


def _strip(r):
    r = json.loads(json.dumps(r, default=str))
    for k in ("timing", "provenance", "host", "uu_file"):
        r.pop(k, None)
    for rec in r["cp"].values():
        rec.pop("uu", None)
    return json.dumps(r, sort_keys=True)


def test_uu_off_is_inert_and_on_adds_only_its_keys(tmp_path, monkeypatch):
    asked = []
    off = _run(tmp_path, "off", monkeypatch, asked)
    absent = _run(tmp_path, "off2", monkeypatch, asked, uu=None)
    base = list(asked)
    assert not any(k.startswith("uu") for _, _, k in base)       # nothing UU asked when off
    assert all("uu" not in rec for rec in off["cp"].values()) and "uu_file" not in off
    assert _strip(off) == _strip(absent)
    U = LL.load_uu(uu_file(tmp_path), tiny())
    asked.clear()
    on = _run(tmp_path, "on", monkeypatch, asked, uu=U)
    assert _strip(on) == _strip(off)                              # the standard rows, summaries and headline are unchanged
    ids = {(a, q) for a, q, _ in asked if q.startswith("u_")}
    assert ids == {(a, q) for a in ("intact", "both-off") for q in ("u_02_01", "u_02_02")} | \
        {(a, q) for a in ("intact", "both-off") for q in ("u_09_01", "u_09_03", "u_02_02")}   # cp 9 moves back to day 8; dropped skipped
    r = on["cp"]["8"]["uu"]["intact"]["rows"]
    assert {x["qid"] for x in r} == {"u_02_02", "u_09_01", "u_09_03"}
    twin = next(x for x in r if x["qid"] == "u_09_03")
    assert twin["report_only"] and twin["kind"] == "uu-cued" and twin["meta"]["twin_of"] == "u_09_01"
    assert on["uu_file"]["n_probes"] == 5


def test_cli_flag_default_off():
    a = LL.build_parser().parse_args(["--life", "x", "--seed", "1", "--out", "y"])
    assert a.uu is None
    assert LL.build_parser().parse_args(["--life", "x", "--seed", "1", "--out", "y", "--uu", "auto"]).uu == "auto"


def test_load_uu_refusals(tmp_path):
    with pytest.raises(SystemExit):
        LL.load_uu(uu_file(tmp_path, sha="other"), tiny())
    L = tiny()
    L["split"] = "test"
    with pytest.raises(SystemExit):
        LL.load_uu(uu_file(tmp_path), L)                          # test split, not frozen
