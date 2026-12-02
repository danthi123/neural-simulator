# Capability: Sleep consolidation
# Record: brain/research/2026-12-01-rescope-plan.md (Study 1, leak-fixed H-key vs H-cost diagnostic)
# Expected-fail: none (plumbing on a tiny random cortex; no model weights)
"""qkey_sleep: the q night with every item a telling is brain.sleep.sleep exactly; tell_ref is the registered
gradient_rank night; q rows train the answer span only; tell_plus_q stops at tell_ref's token count; q_sham is a
derangement; the day keeps no echo; the criterion paraphrase is never trained; every arm writes a unit the explore
spec's summarize reads; the spec renders every variant."""
import importlib.util
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from brain.cortex import Cortex
from brain.experiments import qkey_sleep as Q
from brain.experiments import three_factor_sleep as T
from brain.experiments.facts_bank import FACTS48
from brain.plastic_cortex import PlasticCortex
from brain.sleep import sleep
from brain.tests.test_standing_state import _HCortex
from brain.tests.test_three_factor_sleep import GEN, _pc, _st
from tools.engine import core
from tools.engine.bundle import bundle

REPO = Path(__file__).resolve().parents[2]
TELL = [Q.told(f[0])[0] for f in FACTS48[:3]]


class _SCortex(_HCortex):
    """The hippocampus stub plus Cortex.speak (greedy on the stub's pretrained forward)."""
    speak = Cortex.speak

    def forward(self, tokens, state):
        with torch.no_grad():
            lg, st = self._rd(tokens, state)
        return lg[-1], st


def _adapters(pc):
    return [p.detach().clone() for p in pc.parameters()]


@pytest.mark.parametrize("rank", [False, True])
def test_q_night_with_tellings_is_brain_sleep_exactly(rank):
    out = []
    for fn in ("sleep", "q"):
        pc = _pc()
        if rank:
            T.reparam_rank(pc, 3)
        st = _st(pc)
        if fn == "sleep":
            losses = sleep(pc, st, [(t, 1.0) for t in TELL], GEN, steps=6, lr=1e-2, kl_weight=1.0, seed=5)
        else:
            info = {}
            losses = Q.night(pc, st, Q.items_of(pc.cortex.pipe, TELL), GEN, steps=6, lr=1e-2, seed=5, info=info)
            assert info["steps_run"] == 6 and info["trained_tokens"] == Q.tell_ref_tokens(
                Q.items_of(pc.cortex.pipe, TELL), len(GEN), 6, 5)
        out.append((losses, _adapters(pc)))
    assert out[0][0] == out[1][0] and all(torch.equal(x, y) for x, y in zip(out[0][1], out[1][1]))


def test_q_row_trains_the_answer_span_only():
    pc = _pc(0.1)
    pipe = pc.cortex.pipe
    (ids, start), = Q.items_of(pipe, pairs=[("What is my cat called?", "Pixel.")])
    assert pipe.decode(ids[start:]) == " Pixel.\n\n" and Q.trained_tokens([(ids, start)]) == [len(" Pixel.\n\n")]
    st = _st(pc)
    with torch.no_grad():
        lg = pc(ids, st)[0]
    want = float(F.cross_entropy(lg[start - 1:-1], torch.tensor(ids[start:])))
    assert abs(Q.item_ce(pc, st, [(ids, start)]) - want) < 1e-6
    losses = Q.night(_pc(0.1), _st(pc), [(ids, start)], GEN, steps=1, lr=0.0, seed=1)
    assert abs(losses[0][0] - want) < 1e-5            # the night's replay term is that span's CE


def test_token_budget_and_cap():
    pc = _pc()
    items = Q.items_of(pc.cortex.pipe, TELL, [("q?", "a")])
    info = {}
    Q.night(pc, _st(pc), items, GEN, steps=999, lr=1e-3, seed=2, token_budget=40, max_steps=50, info=info)
    assert info["budget_reached"] and info["trained_tokens"] >= 40 and info["steps_run"] < 50
    info = {}
    Q.night(_pc(), _st(pc), items, GEN, steps=999, lr=1e-3, seed=2, token_budget=10 ** 6, max_steps=3, info=info)
    assert info["steps_run"] == 3 and info["budget_reached"] is False


def test_sham_is_a_seeded_derangement_and_day_filter():
    rows = [(f"q{i}", f"a{i}") for i in range(5)]
    s = Q.sham_rows(rows, 7)
    assert s == Q.sham_rows(rows, 7) and [q for q, _ in s] == [q for q, _ in rows]
    assert sorted(a for _, a in s) == sorted(a for _, a in rows) and all(a != f"a{i}" for i, (_, a) in enumerate(s))
    with pytest.raises(SystemExit):
        Q.sham_rows(rows[:1], 7)
    day = [{"q": "x", "reply": "Pixel.", "echo": False}, {"q": "y", "reply": "", "echo": False},
           {"q": "z", "reply": "My cat is called Pixel.", "echo": True}]
    assert Q.q_rows(day) == [("x", "Pixel.")]


def test_draw_is_seeded_and_criterion_is_an_untrained_bank_field():
    f7, n7 = Q.draw(7)
    assert n7 == 24 and len(f7) == 48 and sorted(f7) == sorted(FACTS48) and Q.draw(7) == (f7, n7) and Q.draw(8)[0] != f7
    assert all(f[2] != f[1] and f[2] not in f[0] for f in f7)
    assert Q.stock_line() == "Okay, I'll remember that."      # read from sleep_probe's telling frame
    p = Q.panel([{"reply": "Okay, I'll remember that.", "telling": None, "keys": []},
                 {"reply": "My cat is called Pixel.", "telling": "My cat is called Pixel.", "keys": ["pixel"]},
                 {"reply": "Sorry, I don't know.", "telling": None, "keys": []}])
    assert (p["stock"], p["user_voice"], p["refusal"], p["echo"], p["n_told_rows"]) == (1, 1, 1, 1, 1)


def _args(tmp_path, arm, **kw):
    a = dict(seed=7, arm=arm, lr=1e-3, steps=3, n_facts=6, kl_weight=1.0, day_max_tokens=8, device="cpu", tag="x",
             out_dir=str(tmp_path / arm), model="/x/rwkv7-0.1b.pth", prompts_sha=Q.PROMPTS_SHA256)
    a.update(kw)
    return SimpleNamespace(**a)


def _run(tmp_path, arm, **kw):
    from brain.experiments.mix_night_screen import PROMPTS
    a = _args(tmp_path, arm, **kw)
    c = _SCortex()
    u = Q.run_unit(a, c, _st(_pc()), GENERIC=GEN, PROMPTS=PROMPTS, sleep=sleep,
                   PlasticCortex=lambda cx: PlasticCortex(cx, rank=2))
    return a, u


def test_tell_ref_is_the_registered_gradient_rank_night(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    from brain.experiments.mix_night_screen import PROMPTS
    _, u = _run(tmp_path, "tell_ref")
    facts, n_asked = Q.draw(7, 6)
    torch.manual_seed(7)
    c = _SCortex()
    pc = PlasticCortex(c, rank=2)
    base = _st(_pc())
    T.gradient_rank_sleep(pc, base, [Q.told(f[0]) for f in facts], GEN, sleep=sleep, steps=3, lr=1e-3, kl_weight=1.0,
                          seed=7)
    res, _ = Q.evaluate(pc, base, facts, n_asked, GEN, T.split_prompts(PROMPTS)[0])
    assert {k: u["result"][k] for k in res} == json.loads(json.dumps(res)) and u["day"] is None
    assert u["engagement"]["kind"] == "gradient_rank" and u["engagement"]["steps_run"] == 3


def test_every_arm_writes_a_unit_and_summarize_reads_it(tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT", "abc")
    spec = importlib.util.spec_from_file_location("xq", REPO / "tools/engine/specs/explore_qkey.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    units, shas = {}, set()
    for arm in Q.ARMS:
        a, u = _run(tmp_path, arm)
        units[arm] = u
        assert Q.run_unit(a, None, None, GENERIC=GEN, PROMPTS=[], sleep=None, PlasticCortex=None) is None   # resume
        row = m.summarize(bundle(a.out_dir, "*.json"), {})
        assert row["arm"] == arm and row["n_asked"] == 3 and row["heldout_kl_dev"] is not None
        assert {"asked_para", "asked_same(leak)", "toldonly", "false_recall", "user_voice", "stock", "seconds"} <= set(row)
        r = u["result"]
        assert len(u["probes"]) == 3 * 2 + 3 * 2 + 12 and r["n_never_told"] == 12
        if arm in Q.Q_ARMS:
            shas.add(u["day"]["day_sha"])
            assert len(u["day"]["rows"]) == 3 and u["day"]["kept"] == len(Q.q_rows(u["day"]["rows"]))
            facts, n_asked = Q.draw(7, 6)
            trained = " ".join(" ".join(p) for p in u["q_pairs"])
            assert not any(f[2] in trained for f in facts[:n_asked])
    assert len(shas) == 1                                     # one day per seed across the q arms
    assert units["tell_ref"]["q_pairs"] == [] and units["q_own"]["engagement"]["steps_run"] == 3
    own, sham = units["q_own"]["q_pairs"], units["q_sham"]["q_pairs"]
    assert [q for q, _ in own] == [q for q, _ in sham] and sorted(a for _, a in own) == sorted(a for _, a in sham)
    tp = units["tell_plus_q"]["engagement"]
    assert tp["token_budget"] == units["tell_ref"]["engagement"]["trained_tokens"] == tp["tell_ref_tokens"]
    assert tp["budget_reached"] or tp["steps_run"] == Q.BUDGET_CAP * 3
    with pytest.raises(ValueError):
        m.summarize({"units": {}}, {})


def test_real_spec_renders_every_variant(monkeypatch):
    s = core.Spec.find("explore_qkey_01b", REPO)
    assert s.explore and s.seeds == [7, 8, 9] and len(s.grid) == 12 and s.todo() is None and s.smoke["params"]
    got = {}
    monkeypatch.setattr(Q, "cmd_run", lambda a: got.__setitem__("a", a))
    cells = set()
    for name, seed, params in s.explore_items() + [("smoke", 7, s.smoke["params"])]:
        cmd = s.render(seed, params, "/o.json", job=name)
        argv = shlex.split(cmd.split(" -m brain.experiments.qkey_sleep ", 1)[1].split(" > ", 1)[0])
        Q.main(argv)
        a = got.pop("a")
        assert a.seed == seed and a.tag == "explore" and "0.1b" in a.model and a.n_facts == 48, name
        if name != "smoke":
            assert a.steps == 480 and name.startswith(a.arm + "_lr"), name
            cells.add((a.arm, a.lr))
    assert cells == {(arm, lr) for arm in Q.ARMS for lr in (3e-5, 5e-5, 1e-4)}
    assert len(s.explore_items()) == 36


def test_run_cli_refuses_without_the_host_guard(tmp_path, monkeypatch):
    monkeypatch.delenv("POOL_NODE", raising=False)
    monkeypatch.delenv("BRAIN_ALLOW_W3090", raising=False)
    with pytest.raises(SystemExit, match="refuses"):
        Q.main(["run", "--model", "m.pth", "--seed", "7", "--arm", "q_own", "--lr", "1e-4", "--out-dir", str(tmp_path)])


def test_n_asked_keeps_the_fact_order():
    f, n = Q.draw(10, 48, 36)
    assert n == 36 and f == Q.draw(10)[0] and Q.draw(10)[1] == 24
    with pytest.raises(SystemExit):
        Q.draw(10, 48, 48)


def _unit(arm, lr, seed, keyed_hits, n_keyed=12, kl=0.2, sha="a", uv=0.1):
    rows = [{"q": f"q{i}", "telling": f"t{i}", "key_hit": i < n_keyed} for i in range(14)]
    probes = [{"kind": "asked_paraphrase", "telling": f"t{i}", "hit": i < keyed_hits, "strict": i < keyed_hits,
               "q": f"Who is thing {i}?", "keys": [f"name{i}"], "reply": f"It is name{i}." if i < keyed_hits else "No."}
              for i in range(14)]
    return {"arm": arm, "lr": lr, "seed": seed, "day": {"rows": rows, "day_sha": sha} if arm != "tell_ref" else None,
            "q_pairs": [[f"q{i}", "a"] for i in range(13)] if arm != "tell_ref" else [],
            "probes": probes, "result": {"heldout_kl_dev": kl, "false_recall": 1,
                                         "panel": {"user_voice_share": uv, "refusal_share": 0.0}}}


def test_keyed_read_rules():
    def study(own_hits, sham_hits=0, n_keyed=12, sha2="a"):
        us = []
        for s in (10, 11, 12):
            us += [_unit("tell_ref", lr, s, 0, n_keyed, kl=k) for lr, k in ((3e-5, .18), (5e-5, .2), (1e-4, .4))]
            us += [_unit("q_own", lr, s, own_hits, n_keyed, kl=k) for lr, k in ((3e-5, .15), (5e-5, .19), (1e-4, .3))]
            us.append(_unit("q_sham", 5e-5, s, sham_hits, n_keyed, sha=sha2 if s == 12 else "a"))
        return Q.keyed_read(us)[1]
    assert study(6) == "LEAD"            # 6/12 = 0.5 >= 0 + 0.25
    assert study(2) == "NO-LEAD"         # 2/12 = 0.17 < 0.25
    assert study(6, sham_hits=3) == "INSTRUMENT"
    assert study(6, n_keyed=11) == "UNDEFINED"
    assert study(6, sha2="b") == "UNDEFINED"


def test_qkey2_spec_renders():
    s = core.Spec.find("explore_qkey2_01b", REPO)
    assert s.explore and s.seeds == [10, 11, 12] and len(s.explore_items()) == 21
    for name, seed, params in s.explore_items():
        cmd = s.render(seed, params, "/o.json", job=name)
        argv = shlex.split(cmd.split(" -m brain.experiments.qkey_sleep ", 1)[1].split(" > ", 1)[0])
        assert "--n-asked" in argv and argv[argv.index("--n-asked") + 1] == "36", name


def test_day_only_unit(tmp_path, monkeypatch):
    import brain.cortex as BC
    import brain.experiments.three_factor_sleep as TF
    monkeypatch.setattr(TF, "guard", lambda: None)
    monkeypatch.setattr(BC, "Cortex", lambda model_path, device, **kw: _SCortex())
    monkeypatch.setattr(Q, "_model_id", lambda m: "stub")
    Q.main(["day", "--model", "x.pth", "--seed", "10", "--n-facts", "6", "--n-asked", "4", "--day-max-tokens", "4",
            "--out-dir", str(tmp_path)])
    u = json.loads((tmp_path / "day_s10_stub.json").read_text())
    assert u["n_asked"] == 4 and {"same", "para", "off", "ctx"} <= set(u)
    for k in ("same", "para", "off", "ctx"):
        assert u[k]["counts"]["n"] == 4 and len(u[k]["rows"]) == 4
    facts, _ = Q.draw(10, 6, 4)
    assert [r["q"] for r in u["para"]["rows"]] == [f[2] for f in facts[:4]]
    assert u["off"]["counts"]["right_fetch"] == 0


def test_dayscale_spec_renders(monkeypatch):
    s = core.Spec.find("explore_dayscale", REPO)
    assert s.explore and len(s.explore_items()) == 9
    got = {}
    monkeypatch.setattr(Q, "cmd_day", lambda a: got.__setitem__("a", a))
    for name, seed, params in s.explore_items() + [("smoke", 10, s.smoke["params"])]:
        cmd = s.render(seed, params, "/o.json", job=name).replace("$HOME", "/h")
        argv = shlex.split(cmd.split(" -m brain.experiments.qkey_sleep ", 1)[1].split(" > ", 1)[0])
        Q.main(argv)
        a = got.pop("a")
        want = {"m01b": "0.1b", "m04b": "0.4b", "m15b": "1.5b", "smoke": "1.5b"}[name.split("_s")[0] if name != "smoke" else "smoke"]
        assert want in a.model and a.seed == seed, name


def test_exchange_store_form_holds_the_reply(monkeypatch):
    seen = []
    from brain.hippocampus import Hippocampus
    real = Hippocampus.store
    monkeypatch.setattr(Hippocampus, "store", lambda self, c, b, text, **kw: seen.append(text) or real(self, c, b, text, **kw))
    c = _SCortex()
    base = _st(_pc())
    facts, _ = Q.draw(10, 4, 2)
    Q.live_day(c, base, facts, 2, seed=10, max_tokens=2, store_form="exchange")
    assert seen == [f"{f[0]}\n\nAssistant: Okay, I'll remember that." for f in facts]
    seen.clear()
    Q.live_day(c, base, facts, 2, seed=10, max_tokens=2)
    assert seen == [f[0] for f in facts]


def test_right_fetch_counts_both_store_forms(monkeypatch):
    from brain.hippocampus import Hippocampus
    real = Hippocampus.recall

    def own_first(self, c, b, q, **kw):              # fetch the episode of the asked fact (the stub's recall may not)
        ep, sim = real(self, c, b, q, **kw)
        mine = [e for e in self.episodes if q in getattr(e, "_q", ())]
        return (mine[0], sim) if mine else (ep, sim)
    c = _SCortex()
    base = _st(_pc())
    facts, _ = Q.draw(10, 4, 2)
    monkeypatch.setattr(Hippocampus, "recall", own_first)
    real_store = Hippocampus.store

    def tagged(self, c, b, text, **kw):
        out = real_store(self, c, b, text, **kw)
        f = next(f for f in facts if text.startswith(f[0]))
        self.episodes[-1]._q = (f[1],)
        return out
    monkeypatch.setattr(Hippocampus, "store", tagged)
    for form in ("user", "exchange"):
        rows = Q.live_day(c, base, facts, 2, seed=10, max_tokens=2, store_form=form)
        for r in rows:
            own = r["fetched"] is not None and r["fetched"].split("\n\n")[0] == f"User: {r['telling']}"
            assert r["right_fetch"] == own, (form, r["fetched"], r["telling"])
        assert any(r["fetched"] for r in rows), form


def test_keyed_read_correct_criterion():
    us = []
    for s in (10, 11, 12):
        for arm, lr, hits, k in (("tell_ref", 3e-5, 0, .18), ("tell_ref", 1e-4, 0, .4), ("q_own", 3e-5, 6, .15),
                                 ("q_own", 1e-4, 6, .3)):
            us.append(_unit(arm, lr, s, hits, 13, kl=k))
        us.append(_unit("q_sham", 1e-4, s, 0, 13))
    for u in us:                                  # day replies right for 13 rows -> K by correct = 13
        if u["day"]:
            for i, r in enumerate(u["day"]["rows"]):
                r.update(reply=f"It is name{i}." if i < 13 else "No.", keys=[f"name{i}"], q=f"q{i}")
    cells, v, _ = Q.keyed_read(us, crit="keyed_correct", key_by="correct")
    assert v == "LEAD" and cells[("q_own", 3e-5, 10)]["n_keyed"] == 13


def test_run_out_copies_the_unit(tmp_path, monkeypatch):
    import json as _j
    import types
    monkeypatch.setenv("POOL_NODE", "1")
    a = types.SimpleNamespace(out_dir=str(tmp_path / "d"), tag="explore", seed=10, arm="q_own",
                              out=str(tmp_path / "r" / "job.json"))
    Q.atomic_write(Q.unit_path(a.out_dir, a.tag, a.seed, a.arm), {"arm": "q_own", "seed": 10})
    Q.cmd_run(a)                                   # unit exists: no cortex is built, the copy is made
    assert _j.load(open(a.out)) == {"arm": "q_own", "seed": 10}
    a.out = None
    Q.cmd_run(a)                                   # no --out: nothing else written
