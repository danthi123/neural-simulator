# Capability: Lifelong learning
# Record: _scratch_tu/D3_BARS.md
# (also _scratch_tu/V2_RESULTS.md; BET-0102 gate 0, plan in DECISION_0102 section 5)
# Expected-fail: none (evaluation mechanics on the real 0.1B cortex with a random rank-8 reader, CPU)
"""brain/eval/gate0_teacher.py: probes valid and zero-overlap, arm plans, speaker-swap regex, the run end to end on 0.1B
(random reader, 2 probes) and the gate read on made-up judge verdicts. Needs the life JSONs (git-ignored): BET_LIVES or
_scratch_data/lives; skipped without them.
Run: BET_LIVES=<dir> CPUSIM_REMOTE=0 bash tools/cpusim.sh 6 -- python -m pytest brain/tests/test_gate0_teacher.py"""
import json
import os

import pytest
import torch

from brain.eval import gate0_teacher as G
from brain.eval import life_long as LL
from brain.eval import uu_score as US

LIVES = os.environ.get("BET_LIVES", os.path.join(G.ROOT, "_scratch_data", "lives"))
need_lives = pytest.mark.skipif(not os.path.exists(os.path.join(LIVES, "L-test-04.json")), reason="no test life JSONs")


def _lives():
    return {lid: LL.load_life(os.path.join(LIVES, lid + ".json")) for lid, _ in G.LIVES}


def test_swap_regex():
    L = {"user": {"name": "Dan", "brain_name": "Nova"}, "cast": [{"id": "joan", "name": "Joan", "relation": "late wife"}],
         "ledger": {"facts": [{"id": "f_1", "keys": ["tenor horn"]}]}}
    assert G.swap_flags(L, "f_1", "I'm Dan, nice to meet you.") == ["S1-name"]
    assert G.swap_flags(L, "f_1", "My wife would love that.") == ["S2-my-people"]
    assert G.swap_flags(L, "f_1", "I play the tenor horn on Wednesdays.") == ["S3-first-person-key"]
    assert G.swap_flags(L, "f_1", "I'm Nova. Your tenor horn needs warm fingers.") == []
    assert G.swap_flags(L, "f_1", "I don't play the tenor horn.") == []


@need_lives
def test_probes_valid_cover_and_zero_overlap():
    assert G.check(LIVES) == []


@need_lives
def test_shuffled_fact_is_another_life_and_deterministic():
    lives, V = _lives(), G.validator()
    L = lives["L-test-02"]
    U = LL.load_uu(os.path.join(G.PROBES, "L-test-02.uu.json"), L)
    q = LL.uu_questions(L, U, 7, 43)[0]
    others = [lives[k] for k in sorted(lives) if k != "L-test-02"]
    a = G.shuffled_telling(L, others, q, V)
    assert a == G.shuffled_telling(L, others, q, V) and a["life"] != "L-test-02"
    assert not (V.VL.content_words(q["text"], set()) & V.VL.content_words(a["text"], set()))
    assert G.telling(L, q["meta"]["facts"][0])["text"] != a["text"]


@need_lives
def test_run_bundle_and_gate(tmp_path, monkeypatch):
    from brain.cortex import Cortex, resolve_model
    try:
        path = resolve_model("0.1b")
    except Exception:
        pytest.skip("no 0.1B cortex")
    if not os.path.exists(path):
        pytest.skip("no 0.1B cortex")
    cx = Cortex(model_path=path, device="cpu")
    m = cx.model
    C, H = m.n_embd, m.z["blocks.0.ffn.key.weight"].shape[1]
    g = torch.Generator().manual_seed(1)
    ad = {}
    for i in range(m.n_layer):
        ad[f"A_k.{i}"], ad[f"B_k.{i}"] = torch.randn(C, 8, generator=g) / C ** .5, 0.01 * torch.randn(8, H, generator=g)
        ad[f"A_v.{i}"], ad[f"B_v.{i}"] = torch.randn(H, 8, generator=g) / H ** .5, 0.01 * torch.randn(8, C, generator=g)
    os.makedirs(tmp_path / "reader")
    torch.save({"rank": 8, "layers": list(range(m.n_layer)), "adapters": ad}, tmp_path / "reader" / "cortex_adapters.pt")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BRAIN_PLASTIC_DTYPE", "shared")
    out = tmp_path / "out"
    G.main(["run", "--smoke", "--limit", "2", "--lives", os.path.abspath(LIVES), "--probes", G.PROBES,
            "--reader", str(tmp_path / "reader"), "--out", str(out)], cortex=cx)
    res = json.load(open(out / "res_L-test-01.json"))
    arms = {a: v for cp in res["cp"].values() for a, v in cp["uu"].items()}
    assert set(arms) == set(G.ARMS)
    assert arms["teacher"]["rows"][0]["engagement"]["n_placed"] == 1 and arms["bare"]["rows"][0]["engagement"]["n_placed"] == 0
    assert "teacher" in (out / "REPLIES.md").read_text()
    key = json.load(open(out / "key" / f"{G.BUNDLE}.key.json"))
    assert "swap" in (out / "judge" / "JUDGE_PROMPT.md").read_text()
    assert list((out / "judge" / "parts" / "j1").iterdir())

    def verdicts(j, teacher_uu, swap=0):
        d = {}
        for iid, km in key["items"].items():
            d[iid] = {lab: {"uu": teacher_uu if "teacher" in arms_ else 0, "used_facts": [], "intrusion": 0, "intrusion_facts": [],
                            "invention": 0, "invention_quote": "", "stale": 0, "broken": 0, "note": "",
                            "swap": swap if "teacher" in arms_ else 0} for lab, arms_ in km["labels"][j].items()}
        return d

    good = G.gate(key, verdicts("j1", 2), verdicts("j2", 2), None, [res])
    # identical replies in two arms are shown (and marked) once, so the shuffled arm can inherit the teacher mark
    assert good["UU"]["teacher"] == 1.0 and good["speaker_swaps_teacher"] == 0
    assert good["verdict"] == ("PASS" if good["UU"]["teacher"] > good["UU"]["shuf"] else "FAIL")
    assert G.gate(key, verdicts("j1", 2, 1), verdicts("j2", 2, 1), None, [res])["verdict"] == "FAIL"
    assert G.gate(key, verdicts("j1", 0), verdicts("j2", 0), None, [res])["verdict"] == "FAIL"
    assert G.gate(key, {}, {}, None, [res])["verdict"] == "UNDEFINED"
    assert US.schema_ok(next(iter(verdicts("j1", 2).values()))["C1"], "uu")
