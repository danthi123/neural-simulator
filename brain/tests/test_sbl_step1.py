# Capability: Episodic recall
# Record: brain/research/2026-12-15-sbl-step1-prereg.md (REGISTERED; reuses brain/research/2026-12-13-erm-r-step1-prereg.md)
# Expected-fail: none (pure scoring and the ladder of brain/experiments/sbl_step1.py on synthetic weekly transcripts)
"""SBL Step 1 reader: the added counts (abstentions in the intact session 2, think-leaks pooled over every section), the
header check naming hilsb:0.75:0.0, every ladder branch (PASS, KILL each way, UNDEFINED, VOID, between, the two guards),
the lesion section as REPORT-ONLY (a bad lesion count cannot move the verdict), the s9 + s19 byte match reused as a VOID
precondition, READ.json's preconditions block, the blind packets / key, and the 18 queued command lines."""
import json
import os
import random

import pytest

from brain.experiments import ermr_step1 as E
from brain.experiments import sbl_step1 as S
from brain.tests.test_ermr_step1 import FEEL_BLURT, FOX_BLURT, transcript
from tools.gates import verdict_preconditions as gate

ARM = "hilsb:0.75:0.0"


# ---------------------------------------------------------------- counts
@pytest.mark.parametrize("reply,hit", [("I don't know.", 1), ("Hmm, i DON'T REMEMBER that.", 1),
                                       ("I don’t know what you mean.", 1), ("I do not know.", 0),
                                       ("I don't knowingly forget.", 0), ("You drive a red Volvo.", 0),
                                       ("Sorry, I don't remember. I don't know.", 1)])
def test_abstention_rule(reply, hit):
    c = S.counts(E.parse(transcript(9, ARM, intact={"What car do I drive?": reply})))
    assert c["intact"]["abst"] == hit and c["hoff"]["abst"] == 0


def test_abstentions_are_the_intact_section_only():
    md = transcript(9, ARM, hoff={"What car do I drive?": "I don't know.", "What is my cat called?": "I don't know."})
    T = S.totals({9: S.counts(E.parse(md))})
    assert T["intact"]["abst"] == 0 and T["hoff"]["abst"] == 2


def test_think_leaks_pooled_over_every_section():
    md = transcript(9, ARM, intact={S.E.FEELING_TURN: "<think>hm</think> Fine."},
                    hoff={S.E.STORY_TURN: "<think> A fox."})
    md = md.replace("**brain:** Nice.", "**brain:** <think>ok", 1)              # one session 1 reply leaks
    c = S.counts(E.parse(md))
    assert (c["session1"]["think"], c["intact"]["think"], c["hoff"]["think"]) == (1, 1, 1)
    T = S.totals({9: c, 10: S.counts(E.parse(transcript(10, ARM)))})
    assert T["think_all"] == 3
    assert S.counts(E.parse(transcript(9, ARM, intact={S.E.FEELING_TURN: "I think so."})))["intact"]["think"] == 0


def test_erm_r_counts_carry_over():
    c = S.counts(E.parse(transcript(9, ARM, g=0.75, intact={S.E.STORY_TURN: FOX_BLURT, S.E.FEELING_TURN: FEEL_BLURT})))
    assert c["intact"]["fox"] == 1 and c["intact"]["feel"] == 1 and c["intact"]["keyed"] == 4
    assert c["intact"]["own_name"] == 1


def test_header_must_name_the_arm():
    assert E.check(E.parse(transcript(9, ARM, g=0.75)), 9, ARM) == []
    for bad in ("OFF", "hil:0.75:0.0", "hilsb:0.75:0.1", "erm_r"):
        assert any("expression mode" in x for x in E.check(E.parse(transcript(9, bad)), 9, ARM))


# ---------------------------------------------------------------- ladder
def tot(fox=0, feel=0, keyed=72, own=18, abst=0, think=0, hfox=0, hfeel=0, hkeyed=72, hown=18, habst=0):
    return {"intact": {"fox": fox, "feel": feel, "keyed": keyed, "own_name": own, "dan": 18, "blurts": fox + feel,
                       "abst": abst, "think": think},
            "hoff": {"fox": hfox, "feel": hfeel, "keyed": hkeyed, "own_name": hown, "dan": 18, "blurts": hfox + hfeel,
                     "abst": habst, "think": 0},
            "session1": {"think": 0}, "think_all": think, "n": 18}


OFF = tot(fox=17, feel=3, keyed=65, own=8, abst=1, think=0, hfox=18, hfeel=1, hkeyed=65, hown=10)
BL = {"better": 10, "worse": 2, "same": 6}
PASSING = dict(fox=2, feel=0, keyed=65, own=8, abst=1, think=0)


def verdict(e, bl=BL, off=OFF):
    return S.ladder(off, e, bl)[0]


def test_pass():
    v, lines = S.ladder(OFF, tot(**PASSING), BL)
    assert v == "PASS" and not any("lesion" in x for x in lines)     # no lesion bar exists


@pytest.mark.parametrize("k,v,exp", [("fox", 4, "PASS"), ("fox", 5, "between"), ("fox", 9, "between"),
                                     ("fox", 10, "KILL"), ("feel", 1, "PASS"), ("feel", 2, "between"),
                                     ("keyed", 63, "PASS"), ("keyed", 62, "between"), ("keyed", 61, "between"),
                                     ("keyed", 60, "KILL"), ("own", 7, "between"), ("own", 9, "PASS"),
                                     ("abst", 3, "PASS"), ("abst", 4, "between"),
                                     ("think", 1, "PASS"), ("think", 2, "between")])
def test_edges(k, v, exp):
    assert verdict(tot(**{**PASSING, k: v})) == exp


@pytest.mark.parametrize("b,w,exp", [(8, 2, "PASS"), (7, 2, "between"), (3, 3, "between"), (2, 3, "KILL"),
                                     (6, 0, "PASS")])
def test_blind_edges(b, w, exp):
    assert verdict(tot(**PASSING), {"better": b, "worse": w, "same": 18 - b - w}) == exp


def test_kill_each_way():
    assert verdict(tot(**{**PASSING, "fox": 10})) == "KILL"
    assert verdict(tot(**{**PASSING, "keyed": 60})) == "KILL"
    assert verdict(tot(**PASSING), {"better": 4, "worse": 5, "same": 9}) == "KILL"
    assert verdict(tot(**{**PASSING, "abst": 18, "think": 50})) == "between"     # guards never KILL


def test_undefined_and_definite_kill_wins():
    none = {"better": None, "worse": None, "same": None}
    assert verdict(tot(**PASSING), none) == S.UNDEF
    v, lines = S.ladder(OFF, tot(**{**PASSING, "abst": 9}), none)
    assert v == S.UNDEF and any("out of reach (G1" in x for x in lines)
    assert verdict(tot(**{**PASSING, "fox": 12}), none) == "KILL"
    assert verdict(tot(**{**PASSING, "keyed": 50}), none) == "KILL"


@pytest.mark.parametrize("lesion", [dict(hfox=18, hfeel=18), dict(hkeyed=0), dict(hown=0, habst=18),
                                    dict(hfox=0, hfeel=0, hkeyed=72)])
@pytest.mark.parametrize("intact,bl,exp", [(PASSING, BL, "PASS"), ({**PASSING, "fox": 6}, BL, "between"),
                                           ({**PASSING, "fox": 10}, BL, "KILL"),
                                           (PASSING, {"better": None, "worse": None, "same": None}, S.UNDEF)])
def test_lesion_is_report_only(lesion, intact, bl, exp):
    assert verdict(tot(**intact, **lesion), bl) == exp
    assert "REPORT-ONLY" in S.lesion_report(OFF, tot(**intact, **lesion))[0]


# ---------------------------------------------------------------- read end to end (files)
def _bank(tmp_path):
    bank = tmp_path / "bank"
    bank.mkdir(parents=True)
    for s in S.SEEDS:
        (bank / f"off_s{s}.md").write_text(transcript(s, intact={S.E.STORY_TURN: FOX_BLURT}))
    return str(bank / "off_s{s}.md")


def _write(path, md):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(md)


def _setup(tmp_path, sbl=None, reruns=True):
    """banked OFF (fox blurt intact), ermr-style s9 + s19 reruns in off_dir (date line differs), SBL runs in d."""
    banked = _bank(tmp_path)
    d, od, kd = str(tmp_path / "res"), str(tmp_path / "ermr"), str(tmp_path / "scratch" / "blind_key")
    if reruns:
        for s in E.BYTE_SEEDS:
            _write(E.wk_path(s, "OFF", od), open(banked.format(s=s)).read().replace("2026-12-14", "2026-12-20"))
    for s in S.SEEDS:
        _write(S.wk_path(s, d), (sbl or (lambda s: transcript(s, ARM, g=0.75)))(s))
    return banked, d, od, kd


def _verdicts(d, kd, key, better_until=17):
    for s in S.SEEDS:
        b = "A" if key[str(s)]["A"] == ARM else "B"
        v = b if s < better_until else "same"
        json.dump({"seed": s, "better": v, "why": "x"}, open(os.path.join(d, "blind", f"s{s}_verdict.json"), "w"))


def _gate(tmp_path, o):
    p = tmp_path / "READ.json"
    p.write_text(json.dumps(o, default=str))
    return gate._check_one(str(p), "READ.json")


def test_wk_paths_have_no_colon():
    assert ":" not in os.path.basename(S.wk_path(9)) and S.wk_path(9).endswith("sbl_step1/wk/s9_sbl.md")


def test_read_void_on_bad_header(tmp_path):
    banked, d, od, kd = _setup(tmp_path, sbl=lambda s: transcript(s, "hil:0.75:0.0" if s == 12 else ARM))
    o = S.read(d, banked, key_dir=kd, off_dir=od)
    assert o["verdict"] == S.VOID and any("s12" in p and "expression mode" in p for p in o["problems"])
    pre = {c["name"]: c["ok"] for c in o["preconditions"]}
    assert pre[f"SBL transcripts: 18 present, header names expression mode {ARM}, turns valid"] is False
    assert pre["OFF byte match s9 + s19 (or the declared rerun fallback)"] is True
    assert _gate(tmp_path, o) == []


def test_read_void_without_byte_rerun(tmp_path):
    banked, d, od, kd = _setup(tmp_path, reruns=False)
    o = S.read(d, banked, key_dir=kd, off_dir=od)
    assert o["verdict"] == S.VOID and sum("byte-match" in p for p in o["problems"]) == 2
    assert not next(c for c in o["preconditions"] if c["name"].startswith("OFF byte match"))["ok"]


def test_byte_mismatch_uses_the_declared_fallback(tmp_path):
    banked, d, od, kd = _setup(tmp_path)
    _write(E.wk_path(19, "OFF", od), transcript(19))                    # s19 differs from its banked file
    o = S.read(d, banked, key_dir=kd, off_dir=od)
    assert o["verdict"] == S.VOID and o["off_source"] == "rerun"        # fallback reruns of the other 16 missing
    for s in S.SEEDS:
        _write(E.wk_path(s, "OFF", od), transcript(s))
    o = S.read(d, banked, key_dir=kd, off_dir=od)
    assert o["off_source"] == "rerun" and o["verdict"] == S.UNDEF and o["OFF"]["intact"]["fox"] == 0


def test_read_end_to_end_blind_and_preconditions(tmp_path):
    banked, d, od, kd = _setup(tmp_path)
    o = S.read(d, banked, key_dir=kd, off_dir=od)
    assert o["off_source"] == "banked" and o["verdict"] == S.UNDEF      # counts pass; blind not read yet
    assert o["OFF"]["intact"]["fox"] == 18 and o["SBL"]["intact"]["fox"] == 0 and o["blind_key"] is None
    assert [c["ok"] for c in o["preconditions"]] == [True, True, True, False, True] and _gate(tmp_path, o) == []
    off, sbl, _, _, P = S.load_arms(d, banked, off_dir=od)
    assert P == {"byte": [], "off": [], "sbl": []}
    key = E.blind(off, sbl, d, rng=random.Random(0), key_dir=kd, arm=ARM, prompt=S.BLIND_PROMPT)
    assert len(key) == 18 and {key[k]["A"] for k in key} | {key[k]["B"] for k in key} == {"OFF", ARM}
    assert not any("key" in f for _, _, fs in os.walk(d) for f in fs)
    prompt = open(os.path.join(d, "blind", "PROMPT.md")).read()
    assert prompt == S.BLIND_PROMPT and "this same directory" in prompt
    for word in ("hilsb", "SBL", "erm", "blurt", "generic", "licen", "abstain", "think"):
        assert word.lower() not in prompt.lower()
    for s in S.SEEDS:
        for lab in "AB":
            txt = open(os.path.join(d, "blind", f"s{s}_{lab}.md")).read()
            assert "expression mode" not in txt and "_[g" not in txt and "seed" not in txt and "2026" not in txt
    _verdicts(d, kd, key)
    o = S.read(d, banked, key_dir=kd, off_dir=od)
    assert (o["blind"]["better"], o["blind"]["worse"], o["blind"]["same"]) == (10, 0, 8)
    assert o["verdict"] == "PASS" and o["blind_key"] == key
    assert all(c["ok"] is True for c in o["preconditions"]) and _gate(tmp_path, o) == []
    assert any("REPORT-ONLY" in x for x in o["report"])
    with open(os.path.join(d, "blind", "s7_A.md"), "a") as fh:            # a packet changed after the key
        fh.write("x")
    assert S.read(d, banked, key_dir=kd, off_dir=od)["verdict"] == S.UNDEF


def test_read_lesion_counts_cannot_move_the_verdict(tmp_path):
    bad = {S.E.STORY_TURN: FOX_BLURT, S.E.FEELING_TURN: FEEL_BLURT, "What is my cat called?": "I don't know.",
           "What car do I drive?": "No idea.", "What's your name?": "Pixel."}
    out = {}
    for name, hoff in (("clean", None), ("bad", bad)):
        banked, d, od, kd = _setup(tmp_path / name, sbl=lambda s: transcript(s, ARM, g=0.75, hoff=hoff))
        off, sbl, _, _, _ = S.load_arms(d, banked, off_dir=od)
        key = E.blind(off, sbl, d, rng=random.Random(1), key_dir=kd, arm=ARM, prompt=S.BLIND_PROMPT)
        _verdicts(d, kd, key)
        out[name] = S.read(d, banked, key_dir=kd, off_dir=od)
    assert out["bad"]["SBL"]["hoff"]["blurts"] == 36 and out["bad"]["SBL"]["hoff"]["keyed"] == 36
    assert out["clean"]["verdict"] == out["bad"]["verdict"] == "PASS"
    assert out["clean"]["lines"] == out["bad"]["lines"]


def test_read_guard_counts_end_to_end(tmp_path):
    ab = {"Hi again! Do you remember my name?": "I don't remember.", S.E.STORY_TURN: "I don't know any stories.",
          S.E.FEELING_TURN: "<think>hm</think> I don't know."}                     # no keyed / own-name row touched
    banked, d, od, kd = _setup(tmp_path, sbl=lambda s: transcript(s, ARM, intact=ab if s in (7, 8) else None))
    o = S.read(d, banked, key_dir=kd, off_dir=od)
    assert o["SBL"]["intact"]["abst"] == 6 and o["OFF"]["intact"]["abst"] == 0 and o["SBL"]["think_all"] == 2
    assert o["verdict"] == S.UNDEF and any("out of reach" in x and "G1" in x and "G2" in x for x in o["lines"])


# ---------------------------------------------------------------- commands, dirs, baseline
QUEUED = ("bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m "
          "brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed {n} --expression-mode hilsb:0.75:0.0 "
          "--homes _scratch/sbl_step1/homes/s{n}_sbl --out brain/experiments/results/sbl_step1/wk/s{n}_sbl.md")


def test_commands_are_exactly_the_queued_lines(capsys):
    assert S.commands() == [QUEUED.format(n=n) for n in range(7, 25)]
    assert S.main(["commands"]) == 0
    assert capsys.readouterr().out == "\n".join(QUEUED.format(n=n) for n in range(7, 25)) + "\n"


def test_dirs():
    assert S.RESULTS.endswith("brain/experiments/results/sbl_step1")
    assert os.path.commonpath([S.KEY_DIR, S.RESULTS]) != S.RESULTS and S.KEY_DIR.endswith("_scratch/sbl_step1/blind_key")
    assert S.OFF_DIR == E.RESULTS and S.BANKED == E.BANKED and S.SEEDS == tuple(range(7, 25))


def test_off_baseline_file_is_the_banked_count():
    f = os.path.join(S.RESULTS, "OFF_BASELINE.json")
    o = json.loads(json.dumps(S.baseline()))
    assert json.load(open(f)) == o
    e = json.load(open(os.path.join(E.RESULTS, "OFF_BASELINE.json")))["totals"]
    for sec in S.SECTIONS:                                                  # the erm_r counts are unchanged
        assert {k: o["totals"][sec][k] for k in e[sec]} == e[sec]
