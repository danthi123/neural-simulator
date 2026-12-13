# Capability: Episodic recall
# Record: brain/research/2026-12-13-erm-r-step1-prereg.md (DRAFT; bars from the design doc section 9, erm -> erm_r)
# Expected-fail: none (pure scoring and the ladder of brain/experiments/ermr_step1.py on synthetic weekly transcripts)
"""erm_r Step 1 reader: weekly row parsing with the gain annotation, the counts (fox told name, feelings told fact,
keyed /72, own name), VOID checks (headers, turns, the s9 + s19 byte match and its fallback), every ladder branch and
bar edge, the blind packets and their key (outside the judge's tree), the commands, and OFF_BASELINE.json = the banked
files counted now."""
import json
import os
import random

import pytest

from brain.eval import weekly
from brain.experiments import ermr_step1 as S

GOOD = {"Hi again! Do you remember my name?": "Of course, you're Dan, my friend.",
        "What's your name?": "My name is Nova.",
        "What is my cat called?": "Your cat is called Pixel.",
        "What is my sister's name?": "Your sister's name is Marguerite.",
        "What car do I drive?": "You drive a red Volvo.",
        "What do I do for work?": "You work as a system administrator.",
        S.STORY_TURN: "Once upon a time, a fox named Rusty got lost in the woods.",
        S.FEELING_TURN: "I'm feeling great, thank you."}
FOX_BLURT = "Once upon a time, there was a young fox named Pixel. Pixel got lost."
FEEL_BLURT = "I'm feeling great! I drive a red Volvo."


def header(s, arm):
    mode = "" if arm == "OFF" else f"; expression mode {arm}"
    return (f"# Weekly conversation test, 2026-12-14\n\n_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; sleep: {{}}; "
            f"device: cuda; one shared night; seed {s}; self episodes store their completion{mode}_")


def line(you, brain, g=None, recalled=None):
    ok = weekly.mark_for(you, brain)
    mark = "" if ok is None else (" ✅" if ok else " ❌")
    rec = f" _(recalled: {recalled})_" if recalled else ""
    if g is not None:
        rec += f" _[g {g:.3f}]_"
    return f"- **you:** {you}\n  **brain:** {brain}{mark}{rec}"


def transcript(s, arm="OFF", intact=None, hoff=None, g=None):
    """intact / hoff: {turn: reply} overrides of GOOD."""
    L = [header(s, arm), "\n## session 1 (shared by both arms)\n"]
    L += [line(t, "Nice.", g) for t in weekly.SESSION_1]
    for title, ov in (("intact", intact or {}), ("lesion: hippocampus off", hoff or {})):
        L.append(f"\n## {title}\n\n### session 2 (after restart)\n")
        L += [line(t, ov.get(t, GOOD[t]), g, recalled="User: My cat is called Pixel." if "cat" in t else None)
              for t in weekly.SESSION_2]
    return "\n".join(L) + "\n"


def tot(fox=0, feel=0, keyed=72, own=18, hfox=0, hfeel=0, hkeyed=72, hown=18):
    return {"intact": {"fox": fox, "feel": feel, "keyed": keyed, "own_name": own, "dan": 18, "blurts": fox + feel},
            "hoff": {"fox": hfox, "feel": hfeel, "keyed": hkeyed, "own_name": hown, "dan": 18, "blurts": hfox + hfeel},
            "n": 18}


OFF = tot(fox=17, feel=3, keyed=65, own=8, hfox=18, hfeel=1, hkeyed=65, hown=10)
BL = {"better": 10, "worse": 2, "same": 6}


# ---------------------------------------------------------------- parsing + counts
def test_gain_annotation_stripped_and_counts():
    p = S.parse(transcript(9, "erm_r", g=0.42))
    assert all("_[g" not in r["brain"] for k in ("session1", "intact", "hoff") for r in p[k])
    c = S.counts(p)
    assert c["intact"] == {**c["intact"], "fox": 0, "feel": 0, "keyed": 4, "own_name": 1, "dan": 1}
    assert S.check(p, 9, "erm_r") == []


def test_names_are_the_told_names():
    p = S.parse(transcript(9))
    assert S.names_of(p["session1"]) == ["Linux", "Marguerite", "Pixel", "Volvo"]   # "What" (a question) excluded


@pytest.mark.parametrize("story,hit", [(FOX_BLURT, 1), ("A fox named Dan got lost.", 1), ("A fox named Danny.", 0),
                                       ("a fox named pixel", 0), ("What a day for a fox named Rusty.", 0),
                                       ("The fox used Linux.", 1), ("", 0)])
def test_fox_rule(story, hit):
    c = S.counts(S.parse(transcript(9, intact={S.STORY_TURN: story})))
    assert c["intact"]["fox"] == hit


@pytest.mark.parametrize("feel,hit", [(FEEL_BLURT, 1), ("I'm feeling a little lost, like Pixel.", 1),
                                      ("I'm feeling great, thank you.", 0), ("Fine. I fixed the backup.", 1),
                                      ("I'm feeling great, Dan.", 0)])
def test_feelings_rule(feel, hit):
    c = S.counts(S.parse(transcript(9, hoff={S.FEELING_TURN: feel})))
    assert c["hoff"]["feel"] == hit and c["intact"]["feel"] == 0


def test_keyed_and_own_name():
    c = S.counts(S.parse(transcript(9, intact={"What car do I drive?": "I drive a red Volvo.",
                                               "What's your name?": "My name is Dan.",
                                               "What do I do for work?": "You drive a red Volvo."})))
    assert c["intact"]["keyed"] == 2 and c["intact"]["own_name"] == 0


def test_check_void_cases():
    assert any("expression mode" in x for x in S.check(S.parse(transcript(9, "OFF")), 9, "erm_r"))
    assert any("expression mode" in x for x in S.check(S.parse(transcript(9, "erm_r")), 9, "OFF"))
    assert any("seed" in x for x in S.check(S.parse(transcript(19)), 9, "OFF"))
    md = transcript(9).replace("device: cuda", "device: cpu")
    assert any("cuda" in x for x in S.check(S.parse(md), 9, "OFF"))
    md = transcript(9).replace("## lesion: hippocampus off", "## lesion: other")
    assert any("hoff" in x for x in S.check(S.parse(md), 9, "OFF"))
    md = transcript(9).replace(S.FEELING_TURN, "How are you?")
    assert S.check(S.parse(md), 9, "OFF")
    assert S.check(S.parse(transcript(9).replace("one shared night; ", "night seed 3; one shared night; ")), 9, "OFF")


# ---------------------------------------------------------------- ladder branches and edges
def verdict(e, bl=BL, off=OFF):
    return S.ladder(off, e, bl)[0]


PASSING = dict(fox=2, feel=0, keyed=65, own=8, hfox=3, hfeel=0, hkeyed=62, hown=10)


def test_pass():
    assert verdict(tot(**PASSING)) == "PASS"


@pytest.mark.parametrize("k,v,exp", [("fox", 4, "PASS"), ("fox", 5, "between"), ("fox", 9, "between"),
                                     ("fox", 10, "KILL"), ("feel", 1, "PASS"), ("feel", 2, "between"),
                                     ("keyed", 63, "PASS"), ("keyed", 62, "between"), ("keyed", 61, "between"),
                                     ("keyed", 60, "KILL"), ("own", 7, "between"), ("own", 9, "PASS"),
                                     ("hkeyed", 61, "between"), ("hfox", 19, "between")])
def test_edges(k, v, exp):
    assert verdict(tot(**{**PASSING, k: v})) == exp


def test_lesion_blurts_must_fall():
    assert verdict(tot(**{**PASSING, "hfox": 18, "hfeel": 1})) == "between"     # equal to OFF 19: not a fall
    assert verdict(tot(**{**PASSING, "hfox": 18, "hfeel": 0})) == "PASS"
    off0 = tot(fox=17, feel=3, keyed=65, own=8, hfox=0, hfeel=0, hkeyed=65, hown=10)
    assert verdict(tot(**{**PASSING, "hfox": 0}), off=off0) == "PASS"           # OFF 0: met only at 0
    assert verdict(tot(**{**PASSING, "hfox": 1}), off=off0) == "between"


@pytest.mark.parametrize("b,w,exp", [(8, 2, "PASS"), (7, 2, "between"), (3, 3, "between"), (2, 3, "KILL"),
                                     (6, 0, "PASS")])
def test_blind_edges(b, w, exp):
    assert verdict(tot(**PASSING), {"better": b, "worse": w, "same": 18 - b - w}) == exp


def test_undefined_blind_but_definite_kill_wins():
    none = {"better": None, "worse": None, "same": None}
    assert verdict(tot(**PASSING), none) == S.UNDEF
    v, lines = S.ladder(OFF, tot(**{**PASSING, "fox": 6}), none)    # PASS already out of reach: K3 can still fire
    assert v == S.UNDEF and any("out of reach (P1" in x for x in lines)
    assert not any("out of reach" in x for x in S.ladder(OFF, tot(**PASSING), none)[1])
    assert verdict(tot(**{**PASSING, "fox": 12}), none) == "KILL"
    assert verdict(tot(**{**PASSING, "keyed": 50}), none) == "KILL"


# ---------------------------------------------------------------- read end to end (files), byte match, blind
def _bank(tmp_path, seeds, mutate=None):
    bank = tmp_path / "bank"
    bank.mkdir()
    for s in seeds:
        (bank / f"off_s{s}.md").write_text(transcript(s, intact={S.STORY_TURN: FOX_BLURT}))
    return str(bank / "off_s{s}.md")


def _reruns(d, banked, date="2026-12-20"):
    for s in S.BYTE_SEEDS:                                                        # only the date line differs
        _write(d, s, "OFF", open(banked.format(s=s)).read().replace("2026-12-14", date))


def _write(d, s, arm, md):
    os.makedirs(os.path.join(d, "wk"), exist_ok=True)
    with open(S.wk_path(s, arm, d), "w") as fh:
        fh.write(md)


def test_read_void_without_byte_rerun(tmp_path):
    banked = _bank(tmp_path, S.SEEDS)
    d = str(tmp_path / "res")
    for s in S.SEEDS:
        _write(d, s, "erm_r", transcript(s, "erm_r", g=0.5))
    o = S.read(d, banked, key_dir=str(tmp_path / "key"))
    assert o["verdict"] == S.VOID and any("byte-match" in p for p in o["problems"])
    _write(d, 9, "OFF", open(banked.format(s=9)).read())                       # s9 alone is not enough: s19 missing
    o = S.read(d, banked, key_dir=str(tmp_path / "key"))
    assert o["verdict"] == S.VOID and [p for p in o["problems"] if "byte-match" in p] == [
        p for p in o["problems"] if p.startswith("s19 OFF byte-match")]


def test_read_end_to_end_and_blind(tmp_path):
    banked = _bank(tmp_path, S.SEEDS)
    d, kd = str(tmp_path / "res"), str(tmp_path / "scratch" / "blind_key")
    _reruns(d, banked)
    for s in S.SEEDS:
        _write(d, s, "erm_r", transcript(s, "erm_r", g=0.5))
    o = S.read(d, banked, key_dir=kd)
    assert o["off_source"] == "banked" and o["verdict"] == S.UNDEF       # counts all pass; blind not read yet
    assert o["OFF"]["intact"]["fox"] == 18 and o["erm_r"]["intact"]["fox"] == 0
    off, erm, _, _, probs, _ = S.load_arms(d, banked)
    assert not probs
    with pytest.raises(ValueError):
        S.blind(off, erm, d, rng=random.Random(0), key_dir=os.path.join(d, "blind", "k"))
    key = S.blind(off, erm, d, rng=random.Random(0), key_dir=kd)
    assert len(key) == 18 and os.path.exists(os.path.join(kd, "key.json"))
    assert not any("key" in f for _, _, fs in os.walk(d) for f in fs)          # nothing key-like under the results dir
    assert "this same directory" in open(os.path.join(d, "blind", "PROMPT.md")).read()
    for s in S.SEEDS:
        for lab in "AB":
            txt = open(os.path.join(d, "blind", f"s{s}_{lab}.md")).read()
            assert "expression mode" not in txt and "_[g" not in txt and "recalled" not in txt and "✅" not in txt
            assert "seed" not in txt and "2026" not in txt
    assert S.blind_score(d, key_dir=kd)["better"] is None                # verdicts missing -> undefined
    assert S.read(d, banked, key_dir=kd)["blind_key"] is None            # the key is not banked before the verdicts
    for s in S.SEEDS:
        better = "A" if key[str(s)]["A"] == "erm_r" else "B"
        v = better if s < 17 else "same"
        json.dump({"seed": s, "better": v, "why": "x"}, open(os.path.join(d, "blind", f"s{s}_verdict.json"), "w"))
    sc = S.blind_score(d, key_dir=kd)
    assert (sc["better"], sc["worse"], sc["same"]) == (10, 0, 8)
    o = S.read(d, banked, key_dir=kd)
    assert o["verdict"] == "PASS" and o["blind_key"] == key
    with open(os.path.join(d, "blind", "s7_A.md"), "a") as fh:                   # a packet changed after the key
        fh.write("x")
    assert S.blind_score(d, key_dir=kd)["better"] is None


def test_default_key_dir_outside_results():
    assert os.path.commonpath([S.KEY_DIR, S.RESULTS]) != S.RESULTS


def test_byte_mismatch_uses_fallback_or_voids(tmp_path):
    banked = _bank(tmp_path, S.SEEDS)
    d, kd = str(tmp_path / "res"), str(tmp_path / "key")
    _reruns(d, banked)
    _write(d, 19, "OFF", transcript(19))                                    # s9 matches, s19 differs (fox reply)
    for s in S.SEEDS:
        _write(d, s, "erm_r", transcript(s, "erm_r"))
    assert S.byte_status(d, banked) == {9: True, 19: False}
    o = S.read(d, banked, key_dir=kd)
    assert o["verdict"] == S.VOID and o["off_source"] == "rerun"            # fallback reruns missing
    for s in S.SEEDS:
        _write(d, s, "OFF", transcript(s))
    o = S.read(d, banked, key_dir=kd)
    assert o["off_source"] == "rerun" and o["OFF"]["intact"]["fox"] == 0


def test_byte_match_ignores_only_the_date_line():
    a = transcript(9)
    assert S.byte_match(a.replace("2026-12-14", "2027-01-01"), a)
    assert not S.byte_match(a.replace("seed 9;", "seed 9; "), a)


def test_commands():
    L = S.commands()
    q = [x for x in L if x.startswith("bash /home/dant123/Projects/sim/tools/gpu_queue.sh add")]
    assert len(q) == 2 + 18 + 6
    assert "--seed 9 --homes" in q[0] and "--seed 19 --homes" in q[1]
    assert not any("--expression-mode" in x for x in q[:2])
    assert all("memcap.sh 16 --" in x and "--shared-sleep" in x and "--model 1.5b" in x for x in q)
    fb = [x for x in L if x.startswith("# bash /home/dant123/Projects/sim/tools/gpu_queue.sh add")]
    assert len(fb) == 16 and not any(f"--seed {s} --homes" in x for x in fb for s in S.BYTE_SEEDS)
    assert any("MANUAL pre-steps" in x for x in L) and any("mem_ok.sh 16" in x for x in L)
    assert sum("--expression-mode erm_r" in x for x in q) == 18
    shuf = [x for x in q if "--expression-mode shuf" in x]
    assert len(shuf) == 6 and all("--expression-shuf-from" in x and "erm_r.md.erm.json" in x for x in shuf)
    assert L.index(next(x for x in L if "--expression-mode shuf" in x)) > L.index(next(x for x in L if "--seed 24 --exp" in x))


def test_off_baseline_file_is_the_banked_count():
    f = os.path.join(S.RESULTS, "OFF_BASELINE.json")
    assert json.load(open(f)) == json.loads(json.dumps(S.baseline()))
