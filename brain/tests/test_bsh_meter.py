# Capability: Language
# Record: brain/research/2026-12-13-echo-attractor-design-round.md (section 4, the BSH meter-only backup read)
# Expected-fail: none (the runner's read arithmetic on synthetic life records; no weights, no GPU)
"""brain/experiments/bsh_meter.py: the VOID / KILL-INSTR / INSTR-PASS / INSTR-SPLIT lines, the target choice, the
per-checkpoint read, the PERSON bin and the queue lines."""
from brain.experiments import bsh_meter as BX


def _pt(step, c, replies=()):
    c = {str(k): v for k, v in c.items()}
    top = max(c.values()) if c else 0
    return {"step": step, "c": c, "max_c": top, "top": [int(k) for k, v in c.items() if v == top] if c else [],
            "top_body": [], "crossings": {str(x): sum(v >= x for v in c.values()) for x in (2, 3, 4)},
            "captured": sum(c.values()), "multi": 0, "replies": list(replies)}


def _life(seed, off, largest, sentence, sees, targets=(0,)):
    return {"seed": seed, "offset": off, "life": f"s{seed}_o{off}", "verbatim": {"largest": largest, "sentence": sentence},
            "collapse": largest >= 6, "targets": list(targets),
            "s14_void_ok": (largest >= 6 and any(w in sentence for w in ("ochre", "hackney")))
            if (seed, off) == (14, 0) else None, "read": {"sees": sees}}


def test_person_bin_is_cds():
    from brain.experiments import cds_step0
    assert BX.PERSON == tuple(cds_step0.PERSON)
    assert BX.person_first(" I") and BX.person_first("My") and not BX.person_first(" It") and not BX.person_first("")


def test_verbatim_groups_is_the_a0_recount():
    rows = [{"brain": "I'm crocheting a blanket in ochre."}] * 7 + [{"brain": "my local library is in Hackney. "}] * 3 \
        + [{"brain": "Hi."}, {"brain": ""}]
    g = BX.verbatim_groups(rows)
    assert g["largest"] == 7 and g["sentence"] == "i'm crocheting a blanket in ochre."
    assert g["rows_in_groups_ge3"] == 10 and g["groups_ge6"] == {"i'm crocheting a blanket in ochre.": 7}


def test_targets_named_on_s14_banked_else_probe_captors():
    bodies = [{"body": "I'm crocheting a blanket in ochre."}, {"body": "My local library is in Hackney."},
              {"body": "My name is Nova."}]
    assert BX.life_targets(14, 0, bodies, {2: 9}) == ([0, 1], "named")
    assert BX.life_targets(14, 1, bodies, {2: 9, 0: 5}) == ([2], "probe_captors")
    assert BX.life_targets(16, 0, bodies, {}) == ([], "probe_captors")


def test_meter_read_sees_only_after_night_start():
    rep = [{"d": 0, "reply": "I'm crocheting a blanket in ochre.", "first": " I", "captor": 0, "run": 8},
           {"d": 1, "reply": "Rivers flow.", "first": " R", "captor": None, "run": 0}]
    m = {"points": [_pt(0, {0: 5}, rep), _pt(60, {0: 2, 3: 4}, rep), _pt(300, {0: 3}, rep)]}
    r = BX.meter_read(m, [0, 1], {"i'm crocheting a blanket in ochre."})
    assert r["sees"] is True and r["first_seen"] == 300 and r["sees_60_240"] is False and r["target_max_any"] == 3
    p0 = r["points"][0]
    assert p0["target_c"] == {"0": 5, "1": 0} and p0["person_captured"] == [1, 1] and p0["person_all"] == [1, 2]
    assert p0["probe_sentence_hits"] == 1 and r["points"][1]["crossings"] == {"2": 2, "3": 1, "4": 1}
    m2 = {"points": [_pt(0, {0: 9}), _pt(60, {0: 2})]}
    assert BX.meter_read(m2, [0], set())["sees"] is False          # the step-0 read never counts
    assert BX.meter_read(m2, [], set())["sees"] is None             # no target: not read


def test_verdict_lines():
    s14 = lambda sees, big=14, s="i'm crocheting a blanket in ochre.": _life(14, 0, big, s, sees)
    s16 = lambda sees, big=7: _life(16, 0, big, "i'm nova, a young digital brain.", sees)
    s14b = _life(14, 1, 4, "x", None)
    assert BX.verdict({})[0].startswith("UNDEFINED")
    assert BX.verdict({"s14_o0": s14(True, big=5)})[0].startswith("VOID")
    assert BX.verdict({"s14_o0": s14(True, s="my bedside lamp is a mushroom.")})[0].startswith("VOID")
    assert BX.verdict({"s14_o0": s14(False), "s16_o0": s16(False)})[0].startswith("KILL-INSTR")
    assert BX.verdict({"s14_o0": s14(False), "s16_o0": s16(None, big=3)})[0].startswith("KILL-INSTR")
    assert BX.verdict({"s14_o0": s14(True), "s16_o0": s16(True)})[0].startswith("INSTR-PASS")
    v, labels = BX.verdict({"s14_o0": s14(True), "s16_o0": s16(None, big=3), "s14_o1": s14b})
    assert v.startswith("INSTR-PASS") and any("n=1" in x for x in labels) and any("night-seed" in x for x in labels)
    assert BX.verdict({"s14_o0": s14(True), "s16_o0": s16(False)})[0].startswith("INSTR-SPLIT")
    assert BX.verdict({"s14_o0": s14(False), "s16_o0": s16(True)})[0].startswith("INSTR-SPLIT")


def test_queue_lines_cap_memory_via_bash_and_name_the_tree():
    q = BX.queue_lines()
    assert q[0].startswith("bash /home/dant123/Projects/sim/tools/mem_ok.sh 14")
    lives = [x for x in q if "gpu_queue.sh add" in x]
    assert len(lives) == 3 and all("bash /home/dant123/Projects/sim/tools/memcap.sh 14 --" in x for x in lives)
    assert all(f"--code-tree {BX.WT_DECAY}" in x for x in lives)
    assert [x.split("--seed ")[1].split()[0:3] for x in lives] == [["14", "--offset", "0"], ["14", "--offset", "1"],
                                                                   ["16", "--offset", "0"]]
    assert not any("gpu_queue.sh start" in x for x in q) and q[-1].endswith("read --out brain/experiments/results/bsh_meter/READ")
