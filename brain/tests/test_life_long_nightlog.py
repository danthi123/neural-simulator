"""life_long --night-log: default OFF is inert (same JSON, no read), ON adds only nights[*].night_log and res['night_log']."""
import json

from brain.eval import life, life_langguard, life_long as LL
from brain.tests.test_life_long import tiny


def _run(tmp_path, tag, monkeypatch, calls, **kw):
    def fake_live(trunk, cortex, day, ledger, sim, seed, brain_kw, sleeps, *a, **k):
        rows = [{"day": day["day"], "kind": t["kind"], "you": t["text"], "brain": "ok", "recalled": None, "item": t["item"]}
                for t in day["turns"]]
        return rows, {"night": day["day"], "live_seconds": 0.0, "seconds": 0.0, "slept": True}

    def fake_read(home, cortex, night, sim, brain_kw, work, weekend=False, with_norm=False):
        calls.append((night, with_norm))
        return {"kl": 0.1, "nll_on": 3.0, "nll_off": 2.0, "n_texts": 24, "adapter_norm": 5.0 if with_norm else None}
    monkeypatch.setattr(life, "live_day", fake_live)
    monkeypatch.setattr(life_langguard, "night_read", fake_read)
    out = str(tmp_path / tag / "o")
    return LL.run(object(), tiny(), 7, str(tmp_path / tag / "h"), out, arms=(), **kw, log=lambda *_: None)


def _strip(r):
    r = json.loads(json.dumps(r, default=str))
    for k in ("night_log", "timing", "provenance", "host"):
        r.pop(k, None)
    for n in r["nights"]:
        n.pop("night_log", None)
    return json.dumps(r, sort_keys=True)


def test_night_log_off_is_inert_and_on_adds_only_its_keys(tmp_path, monkeypatch):
    calls = []
    off = _run(tmp_path, "off", monkeypatch, calls)
    absent = _run(tmp_path, "off2", monkeypatch, calls, night_log=False)
    assert calls == []                                         # nothing read when off
    assert "night_log" not in json.dumps(off, default=str)
    assert _strip(off) == _strip(absent)
    on = _run(tmp_path, "on", monkeypatch, calls, night_log=True)
    assert calls == [(1, True), (2, True), (8, True)]          # one read per night, with the norm
    assert on["night_log"] is True
    assert all(n["night_log"]["adapter_norm"] == 5.0 and n["night_log"]["kl"] == 0.1 for n in on["nights"])
    assert _strip(on) == _strip(off)


def test_cli_flag_default_off():
    a = LL.build_parser().parse_args(["--life", "x", "--seed", "1", "--out", "y"])
    assert a.night_log is False
    assert LL.build_parser().parse_args(["--life", "x", "--seed", "1", "--out", "y", "--night-log"]).night_log is True
