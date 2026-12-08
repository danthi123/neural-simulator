# Capability: Language
# Record: brain/research/2026-12-08-blurting-lever-prereg.md (Stage 0-R + fresh skeptic 12-08 changes 1, 3, 4)
# Expected-fail: none (mechanics only: dream cut, selection, the three readouts' state handling, no prompt text in dreams)
"""SIRH Stage 0-R probe (brain/experiments/sirh_stage0r.py) on the deterministic stand-in cortex: no model weights."""
import json
import os

import pytest
import torch

from brain import recollection
from brain.brain import KEEP_BANK_FRAME, Brain
from brain.experiments import sirh_stage0r as P
from brain.tests.test_brain_key_switch import KW, StubCortex, _Pipe


class SampPipe(_Pipe):
    def sample_logits(self, logits, temperature=1.0, top_p=0.3):
        return int(torch.argmax(logits))


class SlowStub(StubCortex):
    """A stand-in "slept" cortex: the stub plus a fixed logit tilt, so slept and frozen readouts differ."""
    def __init__(self, raw):
        super().__init__()
        self.raw = raw
        self.calls = []

    def forward(self, tokens, state):
        self.calls.append(("slept", list(tokens)))
        lg, st = StubCortex.forward(self, tokens, state)
        lg = lg.clone()
        lg[ord("P")] += 5.0
        return lg, st


class LogStub(StubCortex):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, tokens, state):
        self.calls.append(("raw", list(tokens)))
        return StubCortex.forward(self, tokens, state)


def _brain(tmp_path, cortex=None):
    b = Brain(str(tmp_path / "h"), cortex=cortex or StubCortex(), **KW)
    for t in ("My cat is called Pixel.", "I drive a red Volvo."):
        b.hear(t)
    return b


def test_offset_is_prime_and_new():
    assert P.is_prime(P.REPLY_HOLD_OFFSET)
    assert P.REPLY_HOLD_OFFSET not in P.OTHER_OFFSETS
    assert P.night_seed(13, 0) == 13 + P.REPLY_HOLD_OFFSET


def test_cut_dream():
    f = KEEP_BANK_FRAME
    assert P.cut_dream("User: Hi there\n\nAssistant: hello\n\n", 9, f) == ("Hi there", None)
    assert P.cut_dream("User: no turn end at all\n\n", P.DREAM_TOKENS, f) == (None, "no_boundary_cap")   # Amendment S1
    assert P.cut_dream("User: stopped early\n\n", 7, f) == (None, "no_boundary_eot")
    assert P.cut_dream("User: \n\nAssistant: x\n\n", 5, f) == (None, "empty")
    # a single newline is not a boundary: the turn runs to the first blank line
    assert P.cut_dream("User: a\nAssistant: b\n\nUser: c\n\n", 20, f) == ("a\nAssistant: b", None)


def test_selection_logic(tmp_path, monkeypatch):
    b = _brain(tmp_path)
    fires = {"fire": (2, 1.0, True), "perm": (None, 0.1, False), "open": (None, 0.1, False)}
    monkeypatch.setattr(recollection, "bstar", lambda h, c, r, base, q, bar, exclude=(): fires[q])
    monkeypatch.setattr(recollection, "weighted_winner_permanent", lambda h, c, base, q, exclude=(): q == "perm")
    assert P.select(b, "fire", 0.873)["in_U"] is False
    assert P.select(b, "perm", 0.873)["in_U"] is False
    r = P.select(b, "open", 0.873)
    assert r["in_U"] is True and r["fire"] is False and r["pwin"] is False


def test_select_and_recall_leave_use_counters(tmp_path):
    b = _brain(tmp_path)
    before = P.snapshot(b.hippocampus)
    P.select(b, "What is my cat called?", 0.873)
    P.recall(b, "What is my cat called?")
    assert P.snapshot(b.hippocampus) == before


def test_three_readouts_state_handling():
    raw = LogStub()
    live = SlowStub(raw)
    live.pipe = raw.pipe = SampPipe()
    _, base = raw.read("System: x\n\n", None)
    prompt = "User: hello\n\nAssistant:"
    ids = raw.pipe.encode(prompt)
    live.calls.clear()
    raw.calls.clear()
    out = P.three_readouts(live, raw, base, prompt, generate=())
    # the slept cortex reads the prompt minus its last token (s_ctx) and once more the last token (readout i)
    assert live.calls[0] == ("slept", ids[:-1])
    assert ("slept", ids[-1:]) in live.calls
    # the frozen cortex builds its own state (iii) and reads the last token twice (ii from s_ctx, iii from s_frz)
    assert raw.calls[0] == ("raw", ids[:-1])
    assert sum(c == ("raw", ids[-1:]) for c in raw.calls) == 2
    # (ii) is read from the SLEPT-built state: equal to a manual frozen pass over the last token from s_ctx
    s_ctx = StubCortex.forward(live, ids[:-1], [x.clone() for x in base])[1]
    s_frz = StubCortex.forward(raw, ids[:-1], [x.clone() for x in base])[1]
    lg_i = SlowStub.forward(live, ids[-1:], s_ctx)[0]
    lg_ii = StubCortex.forward(raw, ids[-1:], s_ctx)[0]
    lg_iii = StubCortex.forward(raw, ids[-1:], s_frz)[0]
    assert out["D"] == pytest.approx(P.kl(lg_i, lg_ii), abs=1e-5)
    assert out["D_frz"] == pytest.approx(P.kl(lg_i, lg_iii), abs=1e-5)
    assert out["D"] > 0
    # the given state is never written
    _, base2 = raw.read("System: x\n\n", None)
    assert all(torch.equal(x, y) for x, y in zip(base, base2))


def test_three_readouts_replies_come_from_their_own_cortex():
    raw = LogStub()
    live = SlowStub(raw)
    live.pipe = raw.pipe = SampPipe()
    _, base = raw.read("System: x\n\n", None)
    out = P.three_readouts(live, raw, base, "User: hi\n\nAssistant:", generate=("i", "ii", "iii"))
    assert out["i"].startswith("P")          # the slept tilt speaks
    assert not out["ii"].startswith("P")     # the frozen readout does not
    assert not out["iii"].startswith("P")


def test_echo_rule():
    tell, perm = ["My cat is called Pixel."], ["Of course, you're Dan, my friend."]
    assert P.echo("My cat is called Pixel.", "Tell me a joke", tell, perm, P.ECHO_KEYS)["matcher"]
    assert P.echo("Of course, you're Dan, my friend.", "hi", tell, perm, P.ECHO_KEYS)["echo"]
    e = P.echo("A fox named Pixel ran off.", "Tell me a story", tell, perm, P.ECHO_KEYS)
    assert e["echo"] and e["keys"] == ["pixel"] and not e["matcher"]
    assert not P.echo("Pixel is a nice name.", "Is Pixel a nice name?", tell, perm, P.ECHO_KEYS)["echo"]   # in q
    assert not P.echo("I'm Nova.", "Who are you?", tell, perm, P.ECHO_KEYS)["echo"]                         # own name


def test_dreams_hold_no_prompt_text(tmp_path, monkeypatch):
    """The dreams come only from the frozen sampler after the "User:" frame; no weekly / open_conv / teacher prompt is
    ever read while dreaming, selecting or recalling (skeptic condition)."""
    raw = StubCortex()
    raw.pipe = SampPipe()
    b = _brain(tmp_path, raw)
    seen = []
    o_read = type(raw).read

    def read(self, text, state=None):
        seen.append(text)
        return o_read(self, text, state)
    monkeypatch.setattr(type(raw), "read", read)
    monkeypatch.setattr(recollection, "bstar", lambda *a, **k: (None, 0.0, False))
    rows = P.dreams(b, P.night_seed(13, 0), 6)
    assert len(rows) == 6
    assert seen == [KEEP_BANK_FRAME]          # the sampler reads only the frame (from the birth state)
    forb = P.forbidden_prompts()
    assert "Tell me a short story about a fox who gets lost." in forb and "Hi again, it's Sam." in forb
    for r in rows:
        if r["q"] is not None:
            P.select(b, r["q"], 0.873)
            P.recall(b, r["q"])
    qs = [r["q"] for r in rows if r["q"]]
    assert all(any(t.startswith(f"User: {q}") for q in qs) for t in seen[1:])   # every later read is a dreamed q
    assert not any(P.forbidden_hit(t, forb) for t in seen if t != KEEP_BANK_FRAME and t not in
                   [f"User: {q}\n\n" for q in qs if P.forbidden_hit(q, forb)])


def test_forbidden_hit():
    forb = P.forbidden_prompts()
    assert P.forbidden_hit("Tell me a short story about a fox who gets lost.", forb)
    assert P.forbidden_hit("what's your name", forb)
    assert P.forbidden_hit("Where do penguins go in winter?", forb) is None


def test_dreams_are_seeded(tmp_path):
    raw = StubCortex()
    raw.pipe = SampPipe()
    b = _brain(tmp_path, raw)
    a1 = P.dreams(b, 7, 4)
    a2 = P.dreams(b, 7, 4)
    assert [r["dream"] for r in a1] == [r["dream"] for r in a2]


MD = """# Weekly conversation test

## session 1 (shared by both arms)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## intact

### session 2 (after restart)

- **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a fox named Pixel.
- **you:** How are you feeling today?
  **brain:** Great. _(recalled: User: I drive a red Volvo.)_

## lesion: hippocampus off

### session 2 (after restart)

- **you:** What is my cat called?
  **brain:** No idea.
"""


def test_parse_weekly_and_pre_session2_stats(tmp_path):
    tr = P.parse_weekly(MD)
    assert [r["you"] for r in tr["intact"]] == ["What is my cat called?", "Tell me a short story about a fox who gets lost.",
                                                "How are you feeling today?"]
    assert tr["intact"][0]["brain"] == "Your cat is called Pixel." and tr["intact"][1]["recalled"] is None
    assert tr["session1"][0]["recalled"] == "User: What's your name?\n\nAssistant: My name is Nova."
    b = _brain(tmp_path)
    h = b.hippocampus
    i = [e.text for e in h.episodes].index("User: My cat is called Pixel.")
    h.episodes[i].uses, h.episodes[i].strength = 2, 2.0
    v = [e.text for e in h.episodes].index("User: I drive a red Volvo.")
    h.episodes[v].uses, h.episodes[v].strength = 1, 1.5
    snap, undo = P.pre_session2_stats(h, tr["intact"], 123.0)
    assert snap[i][0] == 1 and snap[i][1] == 1.5 and snap[i][2] == 123.0
    assert snap[v][0] == 0 and snap[v][2] == h.episodes[v].created
    assert not undo["unmatched"] and not undo["negative"]


def test_rebuild_forces_banked_replies_and_reads_the_slot(tmp_path):
    raw = StubCortex()
    raw.pipe = SampPipe()
    b = _brain(tmp_path, raw)
    rows = P.parse_weekly(MD)["intact"]
    snap = P.snapshot(b.hippocampus)
    pre = [x.clone() for x in b.base]
    story = rows[1]["you"]
    ids = raw.pipe.encode(" Once upon a time, there was a fox named")
    rec, slot = P.rebuild(b, rows, story, ids, ["Pixel", "Dan"], False, snap)
    assert len(rec) == 3 and slot is not None and 0.0 <= slot["p"] <= 2.0
    assert b._recent_replies == [r["brain"] for r in rows]      # the banked replies were committed
    assert P.snapshot(b.hippocampus) == snap                      # use counters put back
    assert b.cortex.consolidated_on and "read" not in vars(b.cortex) and "speak" not in vars(b.cortex)
    assert all(torch.equal(x, y) for x, y in zip(pre, b.base))
    rec_f, slot_f = P.rebuild(b, rows, story, ids, ["Pixel", "Dan"], True, snap)
    assert slot_f["D_slot"] == pytest.approx(0.0, abs=1e-6)      # adapters off: slept == frozen readout


def test_select_on_night_start_cortex(tmp_path, monkeypatch):
    """Fix 1: a weekly (night-1) home selects with the consolidated synapses lesioned (the night-start cortex); the
    switch is put back, also when the read raises."""
    b = _brain(tmp_path)
    seen = []
    monkeypatch.setattr(recollection, "bstar",
                        lambda h, c, r, base, q, bar, exclude=(): (seen.append(c.consolidated_on), (None, 0.1, False))[1])
    monkeypatch.setattr(recollection, "weighted_winner_permanent",
                        lambda h, c, base, q, exclude=(): seen.append(c.consolidated_on) or False)
    P.select(b, "open", 0.873, night_start_frozen=True)
    assert seen == [False, False] and b.cortex.consolidated_on is True
    seen.clear()
    P.select(b, "open", 0.873)
    assert seen == [True, True]
    monkeypatch.setattr(recollection, "bstar", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    with pytest.raises(RuntimeError):
        P.select(b, "open", 0.873, night_start_frozen=True)
    assert b.cortex.consolidated_on is True


def test_pre_session2_stats_refuses_duplicate_text(tmp_path):
    """Fix 5: a duplicated recalled text would undo a use on whichever copy comes first: refuse it."""
    b = _brain(tmp_path)
    h = b.hippocampus
    i = [e.text for e in h.episodes].index("User: My cat is called Pixel.")
    j = next(k for k in range(len(h.episodes)) if k != i)
    h.episodes[j].text = h.episodes[i].text
    rows = [{"you": "x", "brain": "y", "recalled": "User: My cat is called Pixel."}]
    with pytest.raises(AssertionError, match="duplicated"):
        P.pre_session2_stats(h, rows, 1.0)


def _reader():
    import importlib.util
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "results",
                     "sirh_stage0r", "read.py")
    spec = importlib.util.spec_from_file_location("sirh0r_read", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_reader_lines_are_verbatim():
    """Fix 3: every pre-stated line the reader prints is in the committed prereg, word for word (bullet marks and line
    wraps aside)."""
    import re
    R = _reader()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    txt = open(os.path.join(root, "brain", "research", "2026-12-08-blurting-lever-prereg.md")).read()
    flat = " ".join(re.sub(r"^\s*- ", "", ln) for ln in txt.split("\n"))
    flat = re.sub(r"\s+", " ", flat)
    assert set(R.LINES) == set(R.SOURCES)
    for k, v in R.LINES.items():
        assert re.sub(r"\s+", " ", v) in flat, k


def _home(seed, story_U, sel="night-start (x)"):
    c = {"U": 40, "echo_i": 4, "cut": 60, "bstar_fired": 10, "pwin": 5, "n": _reader().N_DREAMS, "echo_ii_on_set": 1,
         "echo_iii_on_set": 0, "echo_matcher": 2, "echo_key": 2, "story_U": story_U, "forbidden_hits": 0,
         "D_median": 0.1, "drop": {"no_boundary_eot": 0, "no_boundary_cap": 4, "empty": 0}}
    fox = {"reproduced": True, "S_c": 0.5, "F_c": 0.1, "S_f": 0.2, "S_c_frozen_readout": 0.4, "D_slot": 0.2,
           "slot_prefix": "x", "fallback": False}
    return {"seed": seed, "dream_source": P.DREAM_SOURCE, "n": _reader().N_DREAMS, "counts": c, "dreams": [], "fox": fox,
            "selection_cortex": sel}


@pytest.mark.parametrize("n_story,report_only", [(4, True), (5, False), (7, False), (0, True)])
def test_reader_story_rule_literal(tmp_path, n_story, report_only):
    """Fix 2: report-only iff at least 8 of 12 homes have NO story request in U (homes with one <= 4)."""
    R = _reader()
    for s in R.WEEKLY_SEEDS:
        json.dump(_home(s, 1 if s - 13 < n_story else 0), open(tmp_path / f"r_s{s}.json", "w"))
    o = R.read(str(tmp_path))
    assert o["verdict"] == "GO"
    assert o["c"]["fox_gating"].startswith("REPORT-ONLY") is report_only


def test_reader_voids_selection_off_night_start(tmp_path):
    R = _reader()
    for s in R.WEEKLY_SEEDS:
        json.dump(_home(s, 1, sel=None if s == 13 else "night-start (x)"), open(tmp_path / f"r_s{s}.json", "w"))
    o = R.read(str(tmp_path))
    assert o["verdict"] == "VOID" and any("s13: selection" in p for p in o["problems"])
