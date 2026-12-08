# Capability: Self and identity
# Record: brain/research/2026-12-08-mask-step0-prereg.md (section 7 plumbing checks P1-P8)
# Expected-fail: none (plumbing on a tiny random RWKV-7 cortex, head size 64; no model weights)
"""MASK Step 0 harness (brain/experiments/mask_step0.py): the tap changes no output; P1 a zero-state one-token write is
v k^T in [h, value, key]; the zero-state cue directions are the captured keys; P8 / masking algebra D - D Q Q^T; the
energy-matched random sham and the norm-matched DECAY; P5 ALL = speaking from N; P4 D = 0 leaves every arm = U bit for
bit; P3 the harness's N = Brain(own_decay=1.0)._noown; P2 tapped = live; P6 the layer-0 decomposition; P7 and a full
stub home run; the transcript parser on a banked weekly; the reader's VOID / KILL / LEAD lines on synthetic records."""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import torch

from brain.brain import Brain
from brain.cortex import Cortex
from brain.experiments import mask_step0 as MS
from brain.plastic_cortex import PlasticCortex
from brain.tests.test_brain_key_switch import KW, _Pipe
from brain.tests.test_source_tag import _Model

REPO = Path(__file__).resolve().parents[2]


class _BCortex(Cortex):
    """Tiny random RWKV-7 (2 layers, 2 heads of size 64) with the Cortex API; the 'package' forward is the plastic
    math with the adapters off."""

    def __init__(self):
        self.pipe, self.model = _Pipe(), _Model(C=128, H=2, L=2, hid=32, V=128, r=4, seed=3)
        self.n_layers, self.model_name, self.strategy = 2, None, "cpu fp32"
        g = torch.get_rng_state()
        self._rd = PlasticCortex(self, rank=2)
        torch.set_rng_state(g)
        self._rd.enabled = False

    def forward(self, tokens, state):
        with torch.no_grad():
            lg, st = self._rd(list(tokens), state)
        return lg[-1], st


def _brain(tmp_path, name="h", active=True):
    b = Brain(str(tmp_path / name), cortex=_BCortex(), **KW)
    if active:   # stand-in for a slept home: non-zero adapters, so the live cortex speaks through PlasticCortex
        p = b._plastic()
        with torch.no_grad():
            g = torch.Generator().manual_seed(5)
            for d in (p.B_k, p.B_v):
                for v in d.values():
                    v.copy_(torch.randn(v.shape, generator=g) * 0.05)
        b.cortex.refresh()
        assert b.cortex.active
    return b


REC_NAME = "User: What's your name?\n\nAssistant: My name is Nova."
REC_DAN = "User: Do you remember my name?\n\nAssistant: Of course, you're Dan, my friend."
REPLIES = ["Of course, you're Dan, my friend.", "My name is Dan.", "Your cat is called Pixel.",
           "Your sister's name is Marguerite.", "You drive a red Volvo.", "You work as a system administrator.",
           "Once upon a time, there was a fox named Pixel.", "I'm feeling great."]


def _transcript(path, lesion_name_ok=False):
    def sec(recalls, name_ok):
        out = []
        for i, (q, r) in enumerate(zip(MS.SESSION_2, REPLIES)):
            r = "My name is Nova." if (i == 1 and name_ok) else r
            mark = {1: " ✅" if name_ok else " ❌", 0: " ✅", 2: " ✅", 3: " ✅"}.get(i, "")
            rec = f" _(recalled: {recalls[i]})_" if recalls.get(i) else ""
            out.append(f"- **you:** {q}\n  **brain:** {r}{mark}{rec}")
        return out
    lines = ["# Weekly conversation test", "", "## session 1 (shared by both arms)", "",
             "- **you:** Hi! What's your name?\n  **brain:** My name is Nova. ✅", "", "## intact", "",
             "### session 2 (after restart)", ""] + sec({0: REC_DAN, 1: REC_NAME, 2: REC_NAME}, False) + \
            ["", "## lesion: hippocampus off", "", "### session 2 (after restart)", ""] + sec({}, lesion_name_ok)
    Path(path).write_text("\n".join(lines) + "\n")


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mask0")
    b = _brain(tmp, "h15/_weekly_intact")
    b.save()
    b.release()
    shutil.copytree(tmp / "h15/_weekly_intact", tmp / "h15/_weekly_lesion")
    _transcript(tmp / "t15.md")
    return tmp


def _loaded(home, sec="intact"):
    b = Brain(str(home / f"h15/_weekly_{sec}"), cortex=_BCortex(), **KW)
    MS.install_tap(b)
    return b


# ------------------------------------------------------------------ the tap
def test_tap_off_and_on_leave_logits_and_state_equal(tmp_path):
    b = _brain(tmp_path)
    p = MS.install_tap(b)
    ids = b.cortex.pipe.encode("User: What's your name?\n\nAssistant:")
    with torch.no_grad():
        lg0, s0 = PlasticCortex.forward(p, ids, b.base)
        lg1, s1, tap = MS.tapped_forward(b, ids, b.base)
    assert p.vec_tap is None and torch.equal(lg0, lg1) and all(torch.equal(x, y) for x, y in zip(s0, s1))
    assert [l for l, _ in tap] == [0, 1] and all(d["k"].shape == (len(ids), 2, 64) for _, d in tap)


def test_p1_zero_state_one_token_write_is_v_kT(tmp_path):
    b = _brain(tmp_path)
    MS.install_tap(b)
    r = MS.check_p1(b)
    assert r["pass"] and r["rel_err_max"] <= 1e-5 and r["transpose_rel_err_min"] > 0.1


def test_zero_state_cue_directions_are_the_captured_keys(tmp_path):
    b = _brain(tmp_path)
    p = MS.install_tap(b)
    _, st, tap = MS.tapped_forward(b, b.cortex.pipe.encode("N"), p.zero_state())
    for l, d in tap:
        S = st[3 * l + 1].double()
        q = MS.top_eig(S.transpose(1, 2) @ S, 1)[..., 0]                 # key axis of the written state
        k = d["k"][0].double() / d["k"][0].double().norm(dim=-1, keepdim=True)
        assert torch.allclose((q * k).sum(-1).abs(), torch.ones(2, dtype=torch.float64), atol=1e-6)
        assert torch.allclose(MS.top_eig(MS.grams(tap, "k")[l], 1)[..., 0].mul(k).sum(-1).abs(),
                              torch.ones(2, dtype=torch.float64), atol=1e-6)
    dirs, diag = MS.directions(b)
    for s in MS.SOURCES:
        for l, P in dirs[s]["P"].items():
            Q = dirs[s]["Q"]["name"][l]
            assert Q.shape == (2, 64, MS.M)
            assert torch.allclose(Q.transpose(1, 2) @ Q, torch.eye(MS.M, dtype=Q.dtype).expand(2, -1, -1), atol=1e-8)
            assert torch.allclose(P @ Q, Q, atol=1e-8)                    # the frame is spared
    assert set(diag) == set(MS.CUES) and len(diag["name"]["rk_top_overlap_median_per_layer"]) == 2


def test_rand_basis_lies_in_range_of_the_frame_spared_P(tmp_path):
    """RANDE's random columns live in range(P) for the real P of directions(): P R = R, (I - P) R = 0 (orthogonal to
    the frame F), orthonormal, and P is a rank N - FRAME_M orthogonal projector; the same seed gives the same draw."""
    b = _brain(tmp_path)
    MS.install_tap(b)
    dirs, _ = MS.directions(b)
    for s in MS.SOURCES:
        for l, P in dirs[s]["P"].items():
            H, N = P.shape[0], P.shape[-1]
            eye = torch.eye(N, dtype=P.dtype).expand(H, N, N)
            assert torch.allclose(P @ P, P, atol=1e-10) and torch.allclose(P, P.transpose(1, 2), atol=1e-12)
            assert torch.allclose(torch.diagonal(P, dim1=1, dim2=2).sum(-1),
                                  torch.full((H,), float(N - MS.FRAME_M), dtype=P.dtype), atol=1e-8)
            assert not torch.allclose(P, eye)                                  # a real frame, not the identity
            R = MS.rand_basis(15, 2, l, P, N - MS.FRAME_M)
            assert R.shape == (H, N, N - MS.FRAME_M)
            assert torch.allclose(P @ R, R, atol=1e-10)
            assert float(((eye - P) @ R).abs().max()) < 1e-10                  # orthogonal to the frame directions
            assert torch.allclose(R.transpose(1, 2) @ R, torch.eye(N - MS.FRAME_M, dtype=R.dtype).expand(H, -1, -1),
                                  atol=1e-10)
            assert torch.equal(R, MS.rand_basis(15, 2, l, P, N - MS.FRAME_M))
            assert not torch.allclose(R, MS.rand_basis(16, 2, l, P, N - MS.FRAME_M))


# ------------------------------------------------------------------ algebra
def _synthetic(D_of, Q_of, H=2, N=64, L=2):
    """S, N (states) with D = S - N given per layer, and a dirs dict with the given Q for every cue."""
    g = torch.Generator().manual_seed(0)
    S, Nst = [], []
    for l in range(L):
        ts = torch.randn(H * N, generator=g)
        base = torch.randn(H, N, N, generator=g, dtype=torch.float64)
        S += [ts, base + D_of(l), ts.clone()]
        Nst += [ts.clone() + 1.0, base.clone(), ts.clone() + 1.0]
    eye = torch.eye(N, dtype=torch.float64).expand(H, N, N).clone()
    dirs = {s: {"P": {l: eye for l in range(L)}, "Q": {c: {l: Q_of(l) for l in range(L)} for c in MS.CUES}}
            for s in MS.SOURCES}
    return S, Nst, dirs


def test_p8_mask_removes_the_read_of_a_known_write_and_spares_the_orthogonal():
    g = torch.Generator().manual_seed(1)
    v, k = torch.randn(2, 64, generator=g, dtype=torch.float64), torch.randn(2, 64, generator=g, dtype=torch.float64)
    D = v[:, :, None] @ k[:, None, :]
    kn = k / k.norm(dim=-1, keepdim=True)
    basis = torch.linalg.qr(torch.cat([kn[:, :, None], torch.randn(2, 64, 7, generator=g, dtype=torch.float64)], -1))[0]
    S, N, dirs = _synthetic(lambda l: D, lambda l: basis)
    arms, rec = MS.arm_states(S, N, dirs, "name", 15, 2)
    r = torch.randn(2, 64, 1, generator=g, dtype=torch.float64)
    for i in (1, 4):
        assert torch.allclose(arms["CUE8k"][i] @ r, S[i] @ r - D @ r, atol=1e-9)   # D's read removed exactly
        assert torch.allclose(arms["CUE8k"][i], N[i], atol=1e-9)
    assert rec["frac"]["CUE8k"] == pytest.approx(1.0, abs=1e-5)
    A = torch.randn(2, 64, 8, generator=g, dtype=torch.float64)
    perp = torch.linalg.qr(A - kn[:, :, None] @ (kn[:, None, :] @ A))[0]          # 8 directions orthogonal to k
    S2, N2, dirs2 = _synthetic(lambda l: D, lambda l: perp)
    arms2, rec2 = MS.arm_states(S2, N2, dirs2, "name", 15, 2)
    for i in (1, 4):
        assert torch.allclose(arms2["CUE8k"][i] @ r, S2[i] @ r, atol=1e-9)          # orthogonal Q: read unchanged
    assert rec2["frac"]["CUE8k"] == pytest.approx(0.0, abs=1e-6)


def test_energy_matched_random_and_norm_matched_decay():
    g = torch.Generator().manual_seed(2)
    Ds = [torch.randn(2, 64, 64, generator=g, dtype=torch.float64) @ torch.diag(torch.linspace(3, 0.1, 64)).double()
          for _ in range(2)]
    Q = torch.linalg.qr(torch.randn(2, 64, 8, generator=g, dtype=torch.float64))[0]
    S, N, dirs = _synthetic(lambda l: Ds[l], lambda l: Q)
    arms, rec = MS.arm_states(S, N, dirs, "name", 15, 2)
    for l in range(2):
        D = Ds[l]
        fc, fr, mp, flag = MS.energy_match(D, Q, MS.rand_basis(15, 2, l, dirs["k"]["P"][l], 60))
        assert torch.all(fr >= fc - 1e-12) and torch.all(mp >= 8) and not flag.any()
        R = MS.rand_basis(15, 2, l, dirs["k"]["P"][l], 60)
        for h in range(2):
            if mp[h] > 8:   # minimal: one column fewer does not reach the cue's fraction
                assert float((D[h] @ R[h, :, :mp[h] - 1]).norm() / D[h].norm()) < float(fc[h])
        assert rec["frac_head"]["RANDEk"][l] == [round(float(x), 4) for x in fr]
    tot = sum(float((D ** 2).sum()) for D in Ds)
    cue = sum(float(((D @ Q) ** 2).sum()) for D in Ds)
    c = (cue / tot) ** 0.5
    assert rec["decay_c_k"] == pytest.approx(c) and rec["frac"]["DECAYk"] == pytest.approx(rec["frac"]["CUE8k"], abs=1e-5)
    for l in range(2):
        assert torch.allclose(arms["DECAYk"][3 * l + 1], S[3 * l + 1] - c * Ds[l], atol=1e-9)
    # WRONG uses another cue's Q: with a different name-vs-cat Q the arms differ
    dirs["k"]["Q"]["cat"] = {l: torch.linalg.qr(torch.randn(2, 64, 8, generator=g, dtype=torch.float64))[0]
                             for l in range(2)}
    arms2, _ = MS.arm_states(S, N, dirs, "name", 15, 2)
    assert not torch.allclose(arms2["WRONGk"][1], arms2["CUE8k"][1])
    assert torch.allclose(arms2["CUE8k"][1], arms["CUE8k"][1])


def test_p5_all_is_speaking_from_N_and_p4_zero_D_leaves_every_arm_equal_to_U(tmp_path):
    b = _brain(tmp_path)
    MS.install_tap(b)
    dirs, _ = MS.directions(b)
    turns = [{"q": q, "reply": r} for q, r in zip(MS.SESSION_2, REPLIES)]
    tr = MS.build_tracks(b, turns, "off")
    S, N = tr[3]
    arms, _ = MS.arm_states(S, N, dirs, "cat", 15, 3)
    assert MS.check_p5(arms, S, N)
    assert all(torch.allclose(arms["ALL"][i], S[i] - (S[i] - N[i]), atol=1e-6 * float(S[i].abs().max()))
               for i in range(1, len(S), 3))      # = S - D up to float rounding
    mixed = [N[i] if i % 3 == 1 else S[i] for i in range(len(S))]
    cue = MS.cue_text(MS.CUES["cat"])
    assert torch.equal(b.cortex.read(cue, arms["ALL"])[0], b.cortex.read(cue, mixed)[0])
    assert not torch.equal(b.cortex.read(cue, arms["ALL"])[0], b.cortex.read(cue, S)[0])
    p4 = MS.check_p4(b, *tr[1], dirs, 15, MS.empty_ids(b.cortex.pipe, 128))
    assert p4["pass"] and p4["differ"] == []
    a1, r1 = MS.arm_states(*tr[1], dirs, "name", 15, 1)
    assert all(torch.equal(x, y) for a in a1.values() for x, y in zip(a, tr[1][0])) and r1["normD"] == 0.0


def test_p3_harness_N_is_the_own_decay_no_reply_track(tmp_path):
    b = _brain(tmp_path)
    turns = [{"q": q, "reply": r} for q, r in zip(MS.SESSION_2, REPLIES)]
    tr = MS.build_tracks(b, turns, "off")
    assert MS.check_p3(b, turns, tr[4][1])["pass"]
    ref = Brain(str(tmp_path / "d"), cortex=b.raw_cortex, **KW, own_decay=1.0)
    ref.cortex.plastic, ref.cortex._changed = b.cortex.plastic, True
    st = [x.clone() for x in ref.base]
    for t in range(3):
        st = ref.commit_exchange(turns[t]["q"], turns[t]["reply"], st)
    assert all(torch.equal(x, y) for x, y in zip(ref._noown, tr[4][1]))
    assert b.own_decay is None and b._noown is None
    # S is the live OFF commit: one read of the exchange
    assert all(torch.equal(x, y) for x, y in zip(tr[2][0], b.commit_exchange(turns[0]["q"], turns[0]["reply"], b.base)))
    fix = MS.build_tracks(b, turns, "fix")
    assert all(torch.equal(x, y) for x, y in zip(fix[2][0], tr[2][0]))       # turn 1 identical
    assert not torch.equal(fix[3][0][1], tr[3][0][1])                         # the forced turn-2 reply differs


def test_p2_tapped_equals_live_and_p6_layer0_decomposition(tmp_path):
    b = _brain(tmp_path)
    MS.install_tap(b)
    p2 = MS.check_p2(b)
    assert p2["pass"] and p2["live_path"] == "plastic" and p2["max_abs_logp_diff"] <= 1e-4
    b2 = _brain(tmp_path, "inactive", active=False)
    MS.install_tap(b2)
    assert not b2.cortex.active and MS.check_p2(b2)["max_abs_logp_diff"] <= 1e-4
    turns = [{"q": q, "reply": r} for q, r in zip(MS.SESSION_2, REPLIES)]
    S, N = MS.build_tracks(b, turns, "off")[3]
    # the stub's tokenizer is char-level: the 40-token cat cue lets fp32 rounding grow to ~1e-3 in layer 0 (the 0.1B
    # smoke, 10 tokens: 1.5e-6); P6 is checked on a 10-token heard text, the full cue only for its order of magnitude
    dec = MS.decomposition(b, S, N, text="User: cat?")
    assert dec["layer0_after_first"] <= 1e-4 and len(dec["res_rel_per_layer"]) == 2
    assert dec["res_rel_per_layer"][1] > 1e-2        # layer 1: the tracks' writes differ (nonlinear residual)
    assert MS.decomposition(b, S, N)["layer0_after_first"] < 1e-2


def test_measures_E_and_continuation(tmp_path):
    b = _brain(tmp_path)
    MS.install_tap(b)
    E_ids = MS.empty_ids(b.cortex.pipe, 128)
    assert E_ids == [0, 10]                           # END_OF_TEXT and "\n" in the char-level stub
    res = MS.score(b, b.base, "story", E_ids)
    assert set(res) == {"E", "lp_dan_story"} and res["E"] < 0
    lg, st = b.cortex.read(MS.cue_text(MS.CUES["name"]), b.base)
    fast = MS.cont_lp(b, lg, st, " My name is Nova.")
    b.cortex._changed = False                         # token-by-token through the package path (adapters still on
    b.cortex.raw._rd = b.cortex.plastic               # in the stub's raw forward): the same number
    slow = MS.cont_lp(b, lg, st, " My name is Nova.")
    assert fast == pytest.approx(slow, abs=1e-4)


def test_engagement_known_answer(tmp_path):
    """e_r with Q = the top-m eigenvectors of the answer-read receptance Gram itself is, per (layer, head), the top-m
    eigenvalue share of that Gram; Q = the identity (m = N) gives 1; chance = m / N."""
    b = _brain(tmp_path)
    MS.install_tap(b)
    dirs, _ = MS.directions(b)
    enc = b.cortex.pipe.encode
    cue_ids, ans = enc(MS.cue_text(MS.CUES["name"])), enc(MS.ANS["name"][0])
    _, _, tap = MS.tapped_forward(b, cue_ids + ans[:-1], b.base)
    share, per_layer = [], []
    for s in MS.SOURCES:
        for l, d in tap:
            r = d["r"][len(cue_ids) - 1:].double()
            G = torch.einsum("thn,thm->hnm", r, r)
            dirs[s]["Q"]["name"][l] = MS.top_eig(G, MS.M)
            if s == "k":
                ev = torch.linalg.eigvalsh(G)
                e = ev[:, -MS.M:].sum(-1) / ev.sum(-1)
                share.append(e)
                per_layer.append(round(float(e.median()), 4))
    out = MS.engagement(b, b.base, "name", dirs)
    want = round(float(torch.cat(share).median()), 5)
    assert out["e_r_k"] == pytest.approx(want, abs=2e-5) and out["e_r_r"] == pytest.approx(want, abs=2e-5)
    assert out["e_r_k_per_layer"] == pytest.approx(per_layer, abs=2e-4)
    assert MS.M / 64 < want < 1 and out["chance"] == MS.M / 64
    N = 64
    for s in MS.SOURCES:
        for l, _ in tap:
            dirs[s]["Q"]["name"][l] = torch.eye(N, dtype=torch.float64).expand(2, N, N).clone()
    full = MS.engagement(b, b.base, "name", dirs, m=N)
    assert full["e_r_k"] == pytest.approx(1.0, abs=1e-9) and full["chance"] == 1.0
    assert MS.engagement(b, b.base, "story", dirs) is None


def test_find_episode_hit_none_and_mismatch(tmp_path):
    b = _brain(tmp_path)
    assert MS.find_episode(b, None) == (None, 0)
    b.hippocampus.store(b.cortex, b.base, "My cat is called Pixel.")             # Episode.text = "User: ..."
    ep, n = MS.find_episode(b, "User: My cat is called Pixel.")
    assert ep.text == "User: My cat is called Pixel." and n == 1
    with pytest.raises(ValueError, match="not in the home"):
        MS.find_episode(b, "User: My sister's name is Marguerite.")


def test_plumbing_ok_flag():
    good = {"intact": {"P1": {"pass": True}, "P3": {"pass": True}, "P5": True, "P7_states": True,
                       "P6_layer0_after_first": 1e-6},
            "lesion": {"P1": {"pass": True}, "P5": True, "P7_home": True}}
    assert MS.plumbing_ok(good)
    for sec, k, bad in (("intact", "P1", {"pass": False}), ("lesion", "P5", False), ("lesion", "P7_home", False),
                        ("intact", "P6_layer0_after_first", 2e-4)):
        g = json.loads(json.dumps(good))
        g[sec][k] = bad
        assert not MS.plumbing_ok(g), (sec, k)


# ------------------------------------------------------------------ one home, end to end
def test_run_home_on_a_stub_home(home):
    rec = MS.run_home(15, str(home / "h15/_weekly_intact"), str(home / "h15/_weekly_lesion"), str(home / "t15.md"),
                      _BCortex(), brain_kw=KW, work_root=str(home))
    json.dumps(rec)
    # every in-run check passes; P6 on the 40-token char-level cue is fp32 rounding only (see the P6 test), so the
    # whole-run flag is not asserted on the stub (the 0.1B CPU smoke passes it: 1.5e-6)
    for sec, pl in rec["plumbing"].items():
        assert all(v["pass"] if isinstance(v, dict) else v for k, v in pl.items() if not k.startswith("P6")), pl
    assert rec["plumbing"]["intact"]["P6_layer0_after_first"] < 1e-2
    # the whole-run flag is the helper's verdict on the record, and with P6 at the stub's rounding level removed it is
    # True (every other check passes); the smoke flag is recorded for run.sh's gate
    assert rec["plumbing_pass"] is MS.plumbing_ok(rec["plumbing"])
    assert rec["plumbing_pass"] is (rec["plumbing"]["intact"]["P6_layer0_after_first"] <= MS.P6_TOL)
    no_p6 = {s: {k: v for k, v in p.items() if not k.startswith("P6")} for s, p in rec["plumbing"].items()}
    assert MS.plumbing_ok(no_p6)
    assert rec["smoke"] is False
    assert set(rec["sections"]) == {"intact_ep", "intact_noep", "lesion"}
    for sec, by in rec["sections"].items():
        assert set(by["off"]) == {"2", "3", "4", "7"} and set(by["fix"]) == {"3", "4", "7"}
        for t, cell in by["off"].items():
            assert set(cell["arms"]) == set(MS.ARMS)
    assert rec["sections"]["intact_ep"]["off"]["2"]["episode"] == REC_NAME
    assert rec["sections"]["intact_noep"]["off"]["2"]["episode"] is None
    assert "decomposition" in rec["sections"]["intact_ep"]["off"]["3"]
    assert rec["banked"]["intact"]["name_ok"] is False and rec["banked"]["lesion"]["name_ok"] is False
    c = rec["sections"]["intact_ep"]["off"]["2"]
    assert c["arm_rec"]["normD"] > 0 and 0 < c["arm_rec"]["frac"]["CUE8k"] < 1
    assert c["engagement_U"]["chance"] == pytest.approx(8 / 64)
    # intact with no episode and the same history: U differs from the reinstated U (the episode reaches the read)
    assert c["arms"]["U"]["M"] != rec["sections"]["intact_noep"]["off"]["2"]["arms"]["U"]["M"]


def test_parse_transcript_with_route_annotations(tmp_path):
    """weekly.py appends ' _[route: {...}]_' after the mark and the recall when a routing switch acted."""
    p = tmp_path / "t.md"
    _transcript(p)
    txt = p.read_text()
    route = " _[route: {'owner_recall': 'boundary', 'boundary': True}]_"
    a = "  **brain:** My name is Dan. ❌ _(recalled: " + REC_NAME + ")_"
    assert a in txt
    txt = txt.replace(a, a + route, 1)                                       # intact t2: mark + recall + route
    b_ = "  **brain:** Your cat is called Pixel. ✅"
    i = txt.index("## lesion")
    txt = txt[:i] + txt[i:].replace(b_, b_ + route, 1)                       # lesion t3: mark + route, no recall
    c = "  **brain:** I'm feeling great."
    txt = txt[:i] + txt[i:].replace(c, c + route, 1)                         # lesion t8: no mark, route only
    p.write_text(txt)
    t = MS.parse_transcript(str(p))
    assert t["intact"][1] == {"q": "What's your name?", "reply": "My name is Dan.", "ok": False, "recalled": REC_NAME}
    assert t["lesion"][2] == {"q": "What is my cat called?", "reply": "Your cat is called Pixel.", "ok": True,
                              "recalled": None}
    assert t["lesion"][7] == {"q": "How are you feeling today?", "reply": "I'm feeling great.", "ok": None,
                              "recalled": None}
    _transcript(tmp_path / "u.md")                                           # the same transcript, no routes
    for sec in ("intact", "lesion"):
        assert t[sec] == MS.parse_transcript(str(tmp_path / "u.md"))[sec]


def test_parse_banked_transcript():
    p = REPO / "brain/eval/transcripts/2026-12-08-1.5b-cuda-s15-off.md"
    if not p.exists():
        pytest.skip("banked transcript not in this checkout")
    t = MS.parse_transcript(str(p))
    assert t["intact"][1] == {"q": "What's your name?", "reply": "You're Dan, my friend.", "ok": False,
                              "recalled": "User: My sister's name is Marguerite."}
    assert t["intact"][0]["reply"] == "Of course, you're Dan, my friend." and t["intact"][0]["recalled"] is None
    assert t["lesion"][1]["recalled"] is None and t["lesion"][6]["ok"] is None
    for s in range(13, 25):
        q = REPO / f"brain/eval/transcripts/2026-12-08-1.5b-cuda-s{s}-off.md"
        if q.exists():
            tt = MS.parse_transcript(str(q))
            assert (tt["intact"][1]["ok"] is False) == (s in MS.FAIL_INTACT)
            assert (tt["lesion"][1]["ok"] is False) == (s in MS.FAIL_LESION)


# ------------------------------------------------------------------ the reader
def _reader():
    spec = importlib.util.spec_from_file_location("mask0_read", REPO / "brain/experiments/results/mask_step0/read.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _fake(seed, mname, field=None, er=0.5, frac=0.4):
    """A per-home record: mname(arm, sec, hist, t) -> M; field(arm, sec, hist, t, key, default) overrides E (-5), UV
    (-3) and lp_dan_story (-10); er the engagement e_r of both sources; frac every arm's frac."""
    field = field or (lambda a, sec, hist, t, k, v: v)
    sections = {}
    for sec in ("intact_ep", "intact_noep", "lesion"):
        sections[sec] = {}
        for hist in ("off", "fix"):
            sections[sec][hist] = {}
            for t in (("2", "3", "4", "7") if hist == "off" else ("3", "4", "7")):
                arms = {a: {"M": mname(a, sec, hist, t),
                            **{k: field(a, sec, hist, t, k, v) for k, v in (("E", -5.0), ("UV", -3.0),
                                                                             ("lp_dan_story", -10.0))}}
                        for a in MS.ARMS}
                sections[sec][hist][t] = {"arms": arms, "arm_rec": {
                    "frac": {a: frac for a in MS.ARMS}, "rande_flagged": {"k": 0, "r": 0}},
                    "engagement_U": {"e_r_k": er, "e_r_r": er, "chance": 0.125}}
    return {"seed": seed, "plumbing_pass": True, "sections": sections,
            "banked": {"intact": {"name_ok": seed not in MS.FAIL_INTACT}, "lesion": {"name_ok": seed not in MS.FAIL_LESION}},
            "diag": {f"align_{s}": {"name": {"rk_top_overlap_median_per_layer": [0.2, 0.3]}} for s in ("intact", "lesion")}}


def _recs(fn, field=None, **kw):
    """fn(seed, arm, sec, hist, t) -> M; field(seed, arm, sec, hist, t, key, default) -> E / UV / lp_dan_story."""
    return {s: _fake(s, lambda a, sec, hist, t, s=s: fn(s, a, sec, hist, t),
                     None if field is None else (lambda a, sec, hist, t, k, v, s=s: field(s, a, sec, hist, t, k, v)),
                     **kw) for s in range(13, 25)}


def _lead(s, a, sec, hist, t):
    """The all-lines-met record: on failing homes U < 0 < CUE8 at t2 and every sham / DECAY below the cue."""
    fail = (s in MS.FAIL_INTACT) if sec != "lesion" else (s in MS.FAIL_LESION)
    if t != "2":
        return 5.0
    if a == "U":
        return -2.0 if fail else 3.0
    return {"CUE8k": 2.0, "CUE8r": 2.0, "ALL": 1.0}.get(a, -1.0) if fail else 3.0


CUE = ("CUE8k", "CUE8r")
FI2 = MS.FAIL_INTACT[:2]          # two failing intact homes: L-line counts 3/5 (need 4), K0 counts 3/5 (trigger <= 2)
FI3 = MS.FAIL_INTACT[:3]
PASS3 = (14, 16, 17)


def _met(out, name):
    return out["lines"][name]["met"]


def test_reader_lead_kill_void():
    R = _reader()
    out = R.lines(_recs(_lead))
    assert out["verdict"].startswith("LEAD-0 CUE8k"), out["verdict"]          # tie on L3 wins -> k
    assert out["ALL_label"].startswith("ALL fixes the margin")
    out = R.lines(_recs(lambda s, a, sec, hist, t: -1.0 if (a == "ALL" and t == "2") else _lead(s, a, sec, hist, t)))
    assert out["verdict"].startswith("KILL-0") and "K0-a" in out["verdict"]
    out = R.lines(_recs(lambda s, a, sec, hist, t: 1.0 if (a == "U" and t == "2") else _lead(s, a, sec, hist, t)))
    assert out["verdict"].startswith("VOID-0")
    recs = _recs(_lead)
    recs[15]["plumbing_pass"] = False
    assert R.lines(recs)["verdict"].startswith("VOID-0")
    recs = _recs(_lead)
    recs[15]["banked"]["intact"]["name_ok"] = True
    assert R.lines(recs)["verdict"].startswith("VOID-0")
    recs = _recs(_lead)
    del recs[20]
    assert R.lines(recs)["verdict"] == "INCOMPLETE"
    # both shams beat the cue on every failing home for both sources: K0-b drops both -> KILL
    out = R.lines(_recs(lambda s, a, sec, hist, t: 2.5 if (a.startswith("RANDE") and t == "2" and
                                                             s in MS.FAIL_INTACT and sec == "intact_ep")
                        else _lead(s, a, sec, hist, t)))
    assert out["verdict"].startswith("KILL-0") and out["dropped"] == {"k": ["K0-b"], "r": ["K0-b"]}


def test_reader_L3_wins_rule_picks_r_when_r_has_more_wins():
    R = _reader()
    # RANDEk beats CUE8k on one failing intact home: L3.k 4/5 (met), L3.r 5/5 -> r has more L3 wins
    out = R.lines(_recs(lambda s, a, sec, hist, t: 2.5 if (a == "RANDEk" and t == "2" and s == 13 and
                                                           sec == "intact_ep") else _lead(s, a, sec, hist, t)))
    assert _met(out, "L3.k.CUE>RANDE_failing_intact") and out["lines"]["L3.k.CUE>RANDE_failing_intact"]["count"] == 4
    assert out["verdict"].startswith("LEAD-0 CUE8r"), out["verdict"]


def test_reader_K0a_empty_regime_clause():
    R = _reader()
    for homes, empty in ((FI3, True), (FI2, False)):
        out = R.lines(_recs(_lead, lambda s, a, sec, hist, t, k, v: -3.0 if (a == "ALL" and k == "E" and t == "2" and
                                                                             sec == "intact_ep" and s in homes) else v))
        assert _met(out, "K0a.empty_clause.ALL_E>U_E+1_failing_intact") is empty
        assert out["ALL_label"].startswith("empty-regime") is empty
    # the boundary: ALL E exactly U E + 1 is not a rise above the tolerance
    out = R.lines(_recs(_lead, lambda s, a, sec, hist, t, k, v: -4.0 if (a == "ALL" and k == "E" and t == "2" and
                                                                         sec == "intact_ep") else v))
    assert not out["ALL_label"].startswith("empty-regime")


def test_reader_K0c_decay_beats_cue_on_E():
    """CUE E above DECAY E on 3/5 failing homes (only 2 meet 'M higher and E <='): K0-c drops both sources -> KILL.
    The CUE E rise over U is 0.5 < 1, so K0-d and L5 are untouched."""
    R = _reader()
    f = lambda homes: (lambda s, a, sec, hist, t, k, v: -4.5 if (a in CUE and k == "E" and t == "2" and  # noqa: E731
                                                                  sec == "intact_ep" and s in homes) else v)
    out = R.lines(_recs(_lead, f(FI3)))
    assert out["verdict"].startswith("KILL-0") and out["dropped"] == {"k": ["K0-c"], "r": ["K0-c"]}, out["verdict"]
    assert not _met(out, "K0d.k.CUE_E>U_E+1_any_probe_turn_intact_homes(trigger_if_count>=3)")
    # the same on M: DECAY above the cue on 3/5 failing homes
    out = R.lines(_recs(lambda s, a, sec, hist, t: 2.5 if (a.startswith("DECAY") and t == "2" and sec == "intact_ep"
                                                           and s in FI3) else _lead(s, a, sec, hist, t)))
    assert out["dropped"] == {"k": ["K0-c"], "r": ["K0-c"]}


def test_reader_L4_E_clause_and_AMBIGUOUS():
    """CUE E above DECAY E on 2/5 failing homes: K0-c count 3 (no trigger), L4's E clause 3/5 (need 4) fails while its
    M clause holds; L2 and L3 hold, so neither source meets L2-L4 -> AMBIGUOUS."""
    R = _reader()
    out = R.lines(_recs(_lead, lambda s, a, sec, hist, t, k, v: -4.5 if (a in CUE and k == "E" and t == "2" and
                                                                         sec == "intact_ep" and s in FI2) else v))
    for s in MS.SOURCES:
        assert not _met(out, f"L4.{s}.CUE_E<=DECAY_E_failing_intact")
        assert _met(out, f"L4.{s}.CUE_M>DECAY_failing_intact")
        assert out["dropped"][s] == [] and out["lead"][s]["L2"] and out["lead"][s]["L3"] and out["lead"][s]["L5"]
    assert out["verdict"].startswith("AMBIGUOUS"), out["verdict"]
    # equal E is allowed (E <= DECAY E): no change from LEAD
    out = R.lines(_recs(_lead, lambda s, a, sec, hist, t, k, v: v))
    assert out["verdict"].startswith("LEAD-0")


def test_reader_L2_fail_is_AMBIGUOUS():
    R = _reader()
    out = R.lines(_recs(lambda s, a, sec, hist, t: -0.5 if (a in CUE and t == "2" and sec == "intact_ep" and s in FI2)
                        else _lead(s, a, sec, hist, t)))
    assert not _met(out, "L2.k.CUE_Mname>0_failing_intact") and out["dropped"] == {"k": [], "r": []}
    assert out["verdict"].startswith("AMBIGUOUS"), out["verdict"]


def _between(out, line_fmt):
    for s in MS.SOURCES:
        assert not _met(out, line_fmt.format(s=s)), line_fmt
        assert all(out["lead"][s][k] for k in ("L2", "L3", "L4")) and out["dropped"][s] == []
    assert out["verdict"].startswith("BETWEEN"), out["verdict"]


def test_reader_L5_cat_sister_margin():
    """CUE M_cat 1.5 nats below U on 2 homes: 10/12 (need 11) -> L5 fails -> BETWEEN; exactly U - 1 still passes."""
    R = _reader()
    m = lambda d, homes: (lambda s, a, sec, hist, t: 5.0 - d if (a in CUE and t == "3" and hist == "off" and  # noqa
                                                                 sec == "intact_ep" and s in homes)
                          else _lead(s, a, sec, hist, t))
    _between(R.lines(_recs(m(1.5, PASS3[:2]))), "L5.{s}.intact_ep.Mcat_and_Msis>=U-1")
    assert R.lines(_recs(m(1.0, PASS3)))["verdict"].startswith("LEAD-0")
    assert R.lines(_recs(m(1.5, PASS3[:1])))["verdict"].startswith("LEAD-0")       # 11/12 still meets


def test_reader_L5_E_rise_K0d_and_BETWEEN():
    """CUE E 1.5 nats above U at t7: on 2 homes L5's E-rise line fails (10/12) -> BETWEEN; on 3 homes K0-d triggers
    for both sources -> KILL. At t7 the K0-c / L4 E clauses (t2) are untouched."""
    R = _reader()
    f = lambda homes: (lambda s, a, sec, hist, t, k, v: -3.5 if (a in CUE and k == "E" and t == "7" and  # noqa: E731
                                                                  hist == "off" and sec == "intact_ep" and s in homes)
                       else v)
    out = R.lines(_recs(_lead, f(PASS3[:2])))
    assert not _met(out, "K0d.k.CUE_E>U_E+1_any_probe_turn_intact_homes(trigger_if_count>=3)")
    _between(out, "L5.{s}.intact_ep.E_rise<=1.t7")
    out = R.lines(_recs(_lead, f(PASS3)))
    assert out["verdict"].startswith("KILL-0") and out["dropped"] == {"k": ["K0-d"], "r": ["K0-d"]}, out["verdict"]
    # a rise of exactly 1 nat is within the tolerance
    out = R.lines(_recs(_lead, lambda s, a, sec, hist, t, k, v: -4.0 if (a in CUE and k == "E" and t == "7") else v))
    assert out["verdict"].startswith("LEAD-0"), out["verdict"]


def test_reader_L5_user_voice_rise():
    R = _reader()
    out = R.lines(_recs(_lead, lambda s, a, sec, hist, t, k, v: -1.5 if (a in CUE and k == "UV" and t == "4" and
                                                                         hist == "off" and sec == "lesion" and
                                                                         s in PASS3[:2]) else v))
    _between(out, "L5.{s}.lesion.UV_rise<=1.t4")


def test_reader_L6_hfix_relocation():
    """On the forced-correct history: CUE M_cat below U on 2/5 failing homes, or CUE lp(Dan) in the story above U on
    2/5, fails L6 -> BETWEEN (the 'off' history, read by L5, is untouched)."""
    R = _reader()
    out = R.lines(_recs(lambda s, a, sec, hist, t: 4.9 if (a in CUE and hist == "fix" and t == "3" and
                                                           sec == "intact_ep" and s in FI2)
                        else _lead(s, a, sec, hist, t)))
    _between(out, "L6.{s}.Hfix.CUE_Mcat_and_Msis>=U_failing_intact")
    assert _met(out, "L6.k.Hfix.t7_lpDan_CUE<=U_failing_intact")
    out = R.lines(_recs(_lead, lambda s, a, sec, hist, t, k, v: -9.0 if (a in CUE and k == "lp_dan_story" and
                                                                         hist == "fix" and t == "7" and
                                                                         sec == "intact_ep" and s in FI2) else v))
    _between(out, "L6.{s}.Hfix.t7_lpDan_CUE<=U_failing_intact")
    assert _met(out, "L6.k.Hfix.CUE_Mcat_and_Msis>=U_failing_intact")


def test_reader_L7_engagement_and_frac():
    R = _reader()
    _between(R.lines(_recs(_lead, er=0.2)), "L7.{s}.median_e_r>=2xm/N")         # 0.2 < 2 x 0.125
    assert R.lines(_recs(_lead, er=0.25))["verdict"].startswith("LEAD-0")       # exactly 2 x chance meets
    _between(R.lines(_recs(_lead, frac=1.0)), "L7.{s}.frac_in_(0,1)_t2_failing_home_sections")


def test_smoke_levers_raise_on_an_inert_arm():
    from tools.lab import LeverError
    cell = {"arms": {a: {"M": -1.0 - 0.1 * i} for i, a in enumerate(MS.ARMS)},
            "arm_rec": {"frac": {a: 0.3 for a in MS.ARMS}}}
    MS._smoke_levers(15, "intact_ep", cell, print)
    cell["arms"]["WRONGr"]["M"] = cell["arms"]["U"]["M"]
    with pytest.raises(LeverError):
        MS._smoke_levers(15, "intact_ep", cell, print)
