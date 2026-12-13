# Capability: Language
# Record: brain/research/2026-12-13-echo-attractor-design-round.md (section 4, the BSH meter-only backup read)
# Expected-fail: none (the runner's read arithmetic on synthetic life records; no weights, no GPU)
"""brain/experiments/bsh_meter.py: the VOID / KILL-INSTR / INSTR-PASS / INSTR-SPLIT lines, the target choice, the
per-checkpoint read, the PERSON bin and the queue lines."""
from brain.experiments import bsh_meter as BX


def _pt(step, c, replies=(), ca=None):
    c = {str(k): v for k, v in c.items()}
    ca = c if ca is None else {str(k): v for k, v in ca.items()}
    top = max(c.values()) if c else 0
    return {"step": step, "c": c, "max_c": top, "top": [int(k) for k, v in c.items() if v == top] if c else [],
            "top_body": [], "crossings": {str(x): sum(v >= x for v in c.values()) for x in (2, 3, 4)},
            "c_assigned": ca, "captured": sum(ca.values()), "multi": 0, "replies": list(replies)}


def _life(seed, off, largest, sentence, sees, targets=(0,), meter="on", draw="h"):
    return {"seed": seed, "offset": off, "life": f"s{seed}_o{off}" + ("_off" if meter == "off" else ""),
            "verbatim": {"largest": largest, "sentence": sentence}, "draw_hash": draw, "night": {"loss_last": 1.0},
            "probe_replies": [sentence] * largest, "home_sha": {},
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
    # the literal c_j decides (review 12-13): dream captured by body 0 AND body 5 counts for both; assigned is printed
    m3 = {"points": [_pt(0, {}), _pt(60, {0: 3, 5: 3}, ca={0: 1, 5: 2})]}
    r3 = BX.meter_read(m3, [0], set())
    assert r3["sees"] is True and r3["points"][1]["target_c"] == {"0": 3} and r3["points"][1]["target_c_assigned"] == {"0": 1}
    m2 = {"points": [_pt(0, {0: 9}), _pt(60, {0: 2})]}
    assert BX.meter_read(m2, [0], set())["sees"] is False          # the step-0 read never counts
    assert BX.meter_read(m2, [], set())["sees"] is None             # no target: not read


def test_verdict_lines():
    s14 = lambda sees, big=14, s="i'm crocheting a blanket in ochre.", **k: _life(14, 0, big, s, sees, **k)
    off = lambda big=14, s="i'm crocheting a blanket in ochre.", **k: _life(14, 0, big, s, None, meter="off", **k)
    s16 = lambda sees, big=7, **k: _life(16, 0, big, "i'm nova, a young digital brain.", sees, **k)
    s14b = _life(14, 1, 4, "x", None)
    V = lambda **lv: BX.verdict({k: v for k, v in lv.items()})[0]
    assert BX.verdict({})[0].startswith("UNDEFINED")
    assert V(s14_o0=s14(True, big=5), s14_o0_off=off(big=5)).startswith("VOID")
    assert V(s14_o0=s14(True, s="my bedside lamp is a mushroom."),
             s14_o0_off=off(s="my bedside lamp is a mushroom.")).startswith("VOID")
    assert V(s14_o0=s14(False), s14_o0_off=off(), s16_o0=s16(False)).startswith("KILL-INSTR")
    assert V(s14_o0=s14(False), s14_o0_off=off(), s16_o0=s16(None, big=3)).startswith("KILL-INSTR")
    assert V(s14_o0=s14(True), s14_o0_off=off(), s16_o0=s16(True)).startswith("INSTR-PASS")
    v, labels = BX.verdict({"s14_o0": s14(True), "s14_o0_off": off(), "s16_o0": s16(None, big=3), "s14_o1": s14b})
    assert v.startswith("INSTR-PASS") and any("n=1" in x for x in labels) and any("night-seed" in x for x in labels)
    assert V(s14_o0=s14(True), s14_o0_off=off(), s16_o0=s16(False)).startswith("INSTR-SPLIT")
    assert V(s14_o0=s14(False), s14_o0_off=off(), s16_o0=s16(True)).startswith("INSTR-SPLIT")


def test_verdict_undefined_without_the_evidence():
    """Review 12-13: a missing life, a meter that is not inert on the GPU, or an unreadable target is UNDEFINED."""
    s14 = lambda sees=False, **k: _life(14, 0, 14, "i'm crocheting a blanket in ochre.", sees, **k)
    off = lambda **k: _life(14, 0, 14, "i'm crocheting a blanket in ochre.", None, meter="off", **k)
    s16 = lambda sees=False, **k: _life(16, 0, 7, "i'm nova, a young digital brain.", sees, **k)
    V = lambda **lv: BX.verdict(lv)[0]
    assert V(s14_o0=s14(), s14_o0_off=off()).startswith("UNDEFINED (s16")              # s16 absent: never KILL
    assert V(s14_o0=s14(True), s14_o0_off=off()).startswith("UNDEFINED (s16")          # ... and never PASS
    assert V(s14_o0=s14(), s16_o0=s16()).startswith("UNDEFINED (s14_o0_off")           # GPU inertness unread
    assert V(s14_o0=s14(), s14_o0_off=off(draw="other"), s16_o0=s16()).startswith("UNDEFINED (meter on and off")
    o2 = off()
    o2["verbatim"] = {"largest": 13, "sentence": "i'm crocheting a blanket in ochre."}
    assert V(s14_o0=s14(), s14_o0_off=o2, s16_o0=s16()).startswith("UNDEFINED (meter on and off")
    assert V(s14_o0=s14(None, targets=()), s14_o0_off=off(), s16_o0=s16()).startswith("UNDEFINED (s14 offset 0")
    assert V(s14_o0=s14(), s14_o0_off=off(), s16_o0=s16(None, targets=())).startswith("UNDEFINED (s16 collapsed")
    assert V(s14_o0=s14(), s14_o0_off=off(), s16_o0=s16(None)).startswith("UNDEFINED (s16 collapsed but has no meter")
    ine = BX.inertness(s14(), off())
    assert ine["ok"] and ine["probe_rows_identical"] == ine["probe_rows"] == 14


def test_queue_lines_cap_memory_via_bash_and_name_the_tree():
    q = BX.queue_lines()
    assert q[0].startswith("bash /home/dant123/Projects/sim/tools/mem_ok.sh 14")
    lives = [x for x in q if "gpu_queue.sh add" in x]
    assert len(lives) == 4 and all("bash /home/dant123/Projects/sim/tools/memcap.sh 14 --" in x for x in lives)
    assert all(f"--code-tree {BX.WT_DECAY}" in x for x in lives)
    assert [x.split("--seed ")[1].split()[0:3] for x in lives] == [["14", "--offset", "0"], ["14", "--offset", "1"],
                                                                   ["16", "--offset", "0"], ["14", "--offset", "0"]]
    assert [("--meter off" in x, x.split("--out ")[1].rstrip("'")) for x in lives][3] == \
        (True, "brain/experiments/results/bsh_meter/s14_o0_off.json") and not any("--meter off" in x for x in lives[:3])
    assert not any("gpu_queue.sh start" in x for x in q) and q[-1].endswith("read --out brain/experiments/results/bsh_meter/READ")
