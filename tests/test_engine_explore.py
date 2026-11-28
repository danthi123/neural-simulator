"""tools/engine status EXPLORE: grid x seeds on the local fake nodes, no prereg / pick / verdict, a table from the
module's summarize(), one digest line labelled EXPLORE that never carries a result word and never chains; the real
smoke still measures the memcap. Plus the real explore_store_form_01b spec renders and every variant parses through
the harness's own `run` CLI (the switches reach the code, none is refused)."""
import json
import shlex
from pathlib import Path

import pytest
import yaml

from tests.test_engine import TIMESHIM, _state, _yaml, env  # noqa: F401  (env is a fixture)
from tools.engine import core
from tools.engine.core import Engine, make_nodes

MOD = '''
import json
from pathlib import Path
def _log(ctx, s):
    Path(ctx["res"]).mkdir(parents=True, exist_ok=True); open(Path(ctx["res"]) / "calls.txt", "a").write(s + "\\n")
def summarize(b, ctx):
    _log(ctx, "summarize " + ctx["variant"] + " " + str(ctx["seed"]))
    if b["v"] == 13: return {"note": "GO"}           # a result word: refused, never in the table
    return {"v": b["v"], "seed_seen": b["seed"], "half": b["v"] / 2}
def pick(dev, ctx): _log(ctx, "pick"); return None
def verdict(six, pick, ctx): _log(ctx, "verdict"); return {"verdict": "GO"}
'''
EXP = ("name: {n}\nquestion: why x\nstatus: EXPLORE\nmodule: mx.py\n"
       "cmd: '\"$PY\" brain/fake.py --seed {{seed}} {{params}} --out {{out}}'\nmemory_gb: 1\nseeds: [7, 8]\n")


def _exp(env, name, grid, extra=""):
    (env.repo / "tools/engine/specs/mx.py").write_text(MOD)
    g = "".join(f'  {k}: "{v}"\n' for k, v in grid.items())
    _yaml(env, name, EXP.format(n=name) + f"grid:\n{g}" + extra)
    env.commit()


def test_explore_runs_grid_x_seeds_writes_table_and_one_explore_digest_line(env):
    _exp(env, "x", {"lo": "--v 1", "hi": "--v 5", "bad": "--fail-always", "word": "--v 13"})
    e = env.engine("x", nodes=3)
    assert e.run() == core.EXPLORE
    assert sorted(env.calls()) == sorted(["7 1.0", "8 1.0", "7 5.0", "8 5.0", "7 13.0", "8 13.0"] + ["7 0", "8 0"] * 2)
    res = env.repo / core.RES / "x"
    calls = (res / "calls.txt").read_text().split()
    assert "pick" not in calls and "verdict" not in calls                     # no pick rule, no verdict
    assert not (res / "verdict.json").exists() and not (res / "pick.json").exists()
    tab = (res / "explore_table.md").read_text()
    assert "| variant | seed | v | seed_seen | half | job | params |" in tab
    assert "| hi | 8 | 5 | 8 | 2.5 | done | `--v 5` |" in tab and "| lo | 7 | 1 | 7 | 0.5 | done |" in tab
    assert "| bad | 7 |" in tab and "failed: rc=3" in tab                    # a failed job is a row, not a stop
    assert "summarize error" in tab and "| GO" not in tab                    # the result word never reaches the table
    rec = json.loads((res / "explore.json").read_text())
    assert rec["label"] == "EXPLORE" and not {"verdict", "status", "go"} & set(rec)   # not a verdict artifact
    assert len(rec["rows"]) == 8 and len(rec["failed_jobs"]) == 2
    line = (env.repo / core.RES / "ENGINE_DIGEST.md").read_text().splitlines()[-1]
    assert "| EXPLORE (x) | 6/8 jobs done, 2 failed |" in line and "next: none (EXPLORE never chains)" in line
    assert not core.VERDICT_WORDS.search(line)
    st = _state(env)
    assert st["current"] is None and st["finished"] == "EXPLORE" and st["specs"]["x"]["phase"] == "done"
    assert {j["attempts"] for k, j in st["specs"]["x"]["jobs"].items() if k.startswith("explore/bad")} == {2}
    assert len({j["node"] for j in st["specs"]["x"]["jobs"].values() if j["status"] == "done"}) == 3   # spread
    before = env.calls()
    assert env.engine("x", nodes=3).run() == "EXPLORE" and env.calls() == before   # resume of a finished map: no-op


def test_explore_needs_no_prereg_and_refuses_pick_ladder_or_empty_grid(env):
    _exp(env, "ok", {"a": "--v 1"})
    assert env.engine("ok").root.prereg.startswith("none: EXPLORE")
    for name, extra in (("p", "pick: pick\n"), ("l", "ladder: {max_len: 2, next: {GO: ok}}\n"),
                        ("d", "dev_grid: {a: '--v 1'}\n")):
        _exp(env, name, {"a": "--v 1"}, extra)
        with pytest.raises(ValueError, match="EXPLORE takes grid"):
            env.engine(name)
    _yaml(env, "e", EXP.format(n="e"))
    with pytest.raises(ValueError, match="missing \\['grid'\\]"):
        env.engine("e")


def test_explore_keeps_the_real_smoke_and_its_measured_memcap(env, monkeypatch):
    shim = env.tmp / "timeshim"
    shim.write_text(TIMESHIM)
    shim.chmod(0o755)
    monkeypatch.setenv("ENGINE_TIME", str(shim))
    monkeypatch.setenv("FAKE_RSS_KB", str(int(3.5 * 1048576)))
    for n in ("n0", "n1"):
        (env.tmp / "nodes" / n / "brain-lane/models").mkdir(parents=True)
        (env.tmp / "nodes" / n / "brain-lane/models/m.pth").write_text("w")
    (env.repo / "tools/engine/specs/mx.py").write_text(MOD)
    _yaml(env, "s", EXP.format(n="s").replace("cmd: '", "model: m.pth\ncmd: 'test -f {model} && ")
          + "grid:\n  a: '--v 2'\nsmoke: {seed: 7, params: '--v 9'}\n")
    env.commit()
    e = env.engine("s", launch_checks=True)
    e.imports = ("json",)
    assert e.run() == "EXPLORE"
    assert env.calls()[0] == "7 9.0" and sorted(env.calls()[1:]) == ["7 2.0", "8 2.0"]   # smoke first
    ss = _state(env)["specs"]["s"]
    assert ss["smoke"]["memcap_gb"] == 6 and e.mem(e.root, "explore", 7) == 6            # ceil(1.3 x 3.5 + 1)
    assert "smoke memcap 6 GB" in (env.repo / core.RES / "s/explore_table.md").read_text()
    _yaml(env, "t", EXP.format(n="t").replace("cmd: '", "model: m.pth\ncmd: 'test -f {model} && ") + "grid:\n  a: '--v 2'\n")
    env.commit()
    with pytest.raises(SystemExit, match="no `smoke"):
        env.engine("t", launch_checks=True).run()


def test_explore_dry_run_plans_jobs_and_wall(env):
    _exp(env, "x", {"lo": "--v 1", "hi": "--v 5"}, "minutes_per_job: 4\n")
    out = []
    Engine("x", make_nodes("local", ["n0", "n1"], env.tmp / "nodes"), repo=env.repo, dry=True, log=out.append).run()
    text = "\n".join(out)
    assert "explore lo_s7:" in text and "explore hi_s8:" in text and "--seed 8 --v 5" in text
    assert "2 variants x 2 seeds = 4 jobs on 2 node(s)" in text and "about 8 min wall" in text
    assert not (env.repo / core.RES / "x").exists()


# ---------------------------------------------------------------- the real study spec
REPO = Path(__file__).resolve().parents[1]


def test_store_form_spec_renders_and_every_variant_reaches_the_harness_cli(monkeypatch):
    from brain.experiments import three_factor_sleep as T
    s = core.Spec.find("explore_store_form_01b", REPO)
    assert s.explore and s.seeds == [7, 8] and len(s.grid) <= 16 and s.todo() is None
    assert len(s.explore_items()) == 2 * len(s.grid) and s.model and "{model}" in s.cmd and s.smoke["params"]
    got = {}
    monkeypatch.setattr(T, "cmd_run", lambda a: got.__setitem__("a", a))
    for name, seed, params in s.explore_items() + [("smoke", 7, s.smoke["params"])]:
        cmd = s.render(seed, params, "/o.json", job=name)
        argv = shlex.split(cmd.split(" -m brain.experiments.three_factor_sleep ", 1)[1].split(" > ", 1)[0])
        T.main(argv)
        a = got.pop("a")
        a.arm_list = a.arms.split(",")
        assert len(a.arm_list) == 1 and a.seed == seed and a.dev_only and a.tag == "explore", name
        on = T.explore_switches(a)                                          # refused if a switch missed its arm
        flags = set(params.split())
        assert ("grad_freeze" in on) == ("--grad-freeze" in flags) and ("rank_learn_b" in on) == ("--rank-learn-b" in flags)
        assert ("rank_b_init" in on) == ("--rank-b-init" in flags), name
    raw = yaml.safe_load((REPO / "tools/engine/specs/explore_store_form_01b.yaml").read_text())
    assert "prereg" not in raw and "pick" not in raw and "ladder" not in raw
