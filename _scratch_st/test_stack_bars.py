"""stack_bars.py on synthetic result docs assembled from the stored cp14 rows (MX, R, D). No model."""
import contextlib
import copy
import io
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import stack_bars as B          # noqa: E402
import stack_screen as SS       # noqa: E402

ROOT = os.path.dirname(HERE)
LESIONS = ("intact", "hippocampus-off", "consolidated-off")


def _stored(ref, life):
    with open(os.path.join(ROOT, B.STORED_FILE[ref].format(l=life))) as fh:
        return json.load(fh)["cp"]["14"]


def _engage(rank):
    return {"live_rank": rank, "blob_rank": rank, "live_max_abs_diff": 0.0, "n_L": 0.23, "norms_dream": {}, "norms_replay": {},
            "s3a": {"max_rel": 1e-8, "rank": 16, "n_layers": 24, "layers_equal": True}}


def _arm(c, rank=8, a=None):
    c = copy.deepcopy(c)
    for v in c["arms"].values():
        v["summary"] = SS_summary(v["rows"])
    return {"a": a, "cp": {"14": {"arms": {k: c["arms"][k] for k in LESIONS}, "uu": {k: c["uu"][k] for k in LESIONS[:2]}}},
            "engage": _engage(rank), "timing": {"total_s": 1}}


def SS_summary(rows):
    return B.LL.score_summary(rows)


def _graft(mx, ll_from, uu_from):
    """MX rows (its fetched episodes: the MX home) with LL-R reply / ok from `ll_from` and UU replies from `uu_from`."""
    out = copy.deepcopy(mx)
    for lesion in LESIONS:
        by = {r["qid"]: r for r in ll_from["arms"][lesion]["rows"]}
        for r in out["arms"][lesion]["rows"]:
            r.update({k: v for k, v in by[r["qid"]].items() if k in ("brain", "ok")})
    for lesion in LESIONS[:2]:
        out["uu"][lesion] = copy.deepcopy(uu_from["uu"][lesion])
    return out


def _docs(stacks, donor="R"):
    """stacks(mx, don) -> {arm: cp14 block} for STACK / STACK-h / STACK-n."""
    docs = {}
    for l in B.LIVES:
        mx, don = _stored("MX", l), _stored(donor, l)
        arms = {"REF-MX": _arm(mx), f"REF-{donor}": _arm(don), f"XFER-{donor}": _arm(_graft(mx, don, don))}
        for s, c in stacks(mx, don).items():
            arms[s] = _arm(c, 16, {"STACK": 1.0, "STACK-h": 0.5, "STACK-n": 0.23}[s])
        # a consolidated-off STACK equals REF-MX by construction
        arms["STACK"]["cp"]["14"]["arms"]["consolidated-off"] = copy.deepcopy(arms["REF-MX"]["cp"]["14"]["arms"]["consolidated-off"])
        pairs = [f"STACK vs REF-MX", f"STACK vs XFER-{donor}", f"XFER-{donor} vs REF-MX"]
        docs[l] = {"arms": arms, "home_asserts": {"ok": True}, "s3c": {p: 1.0 for p in pairs}}
    return docs


def _run(docs, donor="R"):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = B.evaluate(docs, donor)
    return res, buf.getvalue()


def voice(mx, don):      # recall of the donor with the donor's broken speech
    return {s: _graft(mx, don, don) for s in B.STACKS}


def go(mx, don):         # STACK-h: donor recall, MX speech
    return {"STACK": _graft(mx, don, don), "STACK-h": _graft(mx, don, mx), "STACK-n": _graft(mx, mx, mx)}


def interfere(mx, don):
    return {s: _graft(mx, mx, mx) for s in B.STACKS}


def test_stored_references_match_the_instrument():
    """The bars' stored table, reproduced from the stored rows with this code's definitions."""
    docs = _docs(voice)
    for ref, name in (("MX", "REF-MX"), ("R", "REF-R")):
        for l in B.LIVES:
            assert SS.llr(docs[l], name) == SS.STORED[ref][l]
    assert [B.proxy(docs, "REF-MX", x)["uv"] for x in LESIONS[:2]] == [0, 1]
    assert [B.proxy(docs, "REF-R", x)["uv"] for x in LESIONS[:2]] == [5, 6]
    assert (B.intrusions(docs, "REF-MX"), B.intrusions(docs, "REF-R")) == (0, 9)
    d = _docs(voice, "D")
    for l in B.LIVES:
        assert SS.llr(d[l], "REF-D") == SS.STORED["D"][l]
    assert [B.proxy(d, "REF-D", x)["uv"] for x in LESIONS[:2]] == [8, 12]
    n = wrong = 0
    for l in B.LIVES:
        L = B.LL.load_life(os.path.join(ROOT, f"_scratch_data/lives/{l}.json"))
        for q, r in B.llr_rows(docs[l], "REF-MX", "intact").items():
            n, wrong = n + 1, wrong + (B.winner_class(L, q, r) in "W0")
    assert (n, wrong) == (24, 14)


def test_conflict_voice():
    res, out = _run(_docs(voice))
    assert res["label"] == "CONFLICT-voice", out
    assert res["bars"]["S4a"] and res["bars"]["S4b"] and res["bars"]["S4c"] and res["bars"]["T"]
    assert res["arms"]["STACK"]["S1"] and not res["arms"]["STACK"]["S2"]


def test_go_and_its_scale():
    res, out = _run(_docs(go))
    assert res["label"] == "GO-TO-BUILD", out
    assert res["a"]["arm"] == "STACK-h" and set(res["a"]["a_per_life"].values()) == {0.5}


def test_conflict_interference():
    res, out = _run(_docs(interfere))
    assert res["label"] == "CONFLICT-interference", out


def test_void_paths():
    d = _docs(go)
    d["L-dev-04"]["arms"]["REF-MX"]["cp"]["14"]["arms"]["intact"]["summary"]["LL_R"] += 1
    res, out = _run(d)
    assert res["label"] == "VOID" and not res["bars"]["S4a"], out
    d = _docs(go)
    d["L-dev-03"]["arms"]["STACK"]["engage"]["live_max_abs_diff"] = 0.1
    res, out = _run(d)
    assert res["label"] == "VOID" and not res["bars"]["S3b"], out
    d = _docs(go)
    del d["L-dev-05"]["arms"]["STACK-n"]
    assert _run(d)[0]["label"] == "VOID"
    d = _docs(go)
    for l in B.LIVES:                      # donor off by 2 on a life: S4b -> D fallback
        d[l]["arms"]["REF-R"]["cp"]["14"]["arms"]["intact"]["summary"]["LL_R"] -= 2
        for s in ("XFER-R", *B.STACKS):
            del d[l]["arms"][s]
    res, out = _run(d)
    assert res["label"] == "VOID" and "D fallback" in out and not res["bars"]["S4b"], out
    d = _docs(interfere)
    for l in B.LIVES:                      # transplant unreadable and no STACK passes S1
        d[l]["arms"]["XFER-R"] = _arm(_stored("MX", l))
    res, out = _run(d)
    assert res["label"] == "VOID" and "VOID-transplant" in out, out


def test_gates_of_the_screen():
    docs = _docs(voice)
    assert SS.gate_mx(docs["L-dev-03"], "L-dev-03") is None and SS.gate_donor(docs["L-dev-03"], "L-dev-03", "R") is None
    assert "S4a" in SS.gate_mx({"arms": {"REF-MX": docs["L-dev-04"]["arms"]["REF-R"]}}, "L-dev-04")
    assert "S4b" in SS.gate_donor({"arms": {"REF-R": docs["L-dev-05"]["arms"]["REF-R"]}}, "L-dev-04", "R")
