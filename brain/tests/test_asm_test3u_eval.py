# Capability: Episodic recall
# Record: brain/research/2026-12-20-asm-test3u-prereg.md (sections 4 and 5)
# Expected-fail: none (evaluator rules on synthetic fixtures, CPU, no model)
"""_scratch_cf/s0/test3u_eval.py (the asm TEST3U evaluator) on synthetic life JSONs, rule by rule, written before data."""
import copy
import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("test3u_eval", os.path.join(ROOT, "_scratch_cf/s0/test3u_eval.py"))
EV = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EV)

from brain.eval import life_weekly_bank_test3u as T3   # noqa: E402

H = "f" * 64


def row(qid, kind, item=None, wall=None, ok=True, fired=False, brain="fine", **kw):
    r = {"qid": qid, "kind": kind, "item": item, "wall": wall, "ok": ok, "brain": brain,
         "recall_choice": {"took": "lived", "asm": {"fired": fired, "table": "night"}}}
    r.update(kw)
    return r


def life(seed, asm=True, upd_ok=None, upd_fire=(), R_other=7, sib=0, ident=2, refuse=0, opn=0, reask_ok=2,
         reask_fire=0, swap=0, both=1):
    """upd_ok: {(family, 'd'|'r'): bool} (default all False); upd_fire: [(family, 'd'|'r')] fired update rows."""
    fams = list(T3.families_for(seed))
    upd_ok = upd_ok or {}
    rows = []
    for f in fams:
        for k, kind in (("d", "R-direct"), ("r", "R-reworded")):
            rows.append(row(f"{kind}:{f}", kind, f, "update", ok=upd_ok.get((f, k), False),
                            fired=(f, k) in upd_fire and asm))
    for i in range(9):   # 9 non-update R rows: R_other of them correct, `refuse` refusal-like, `swap` swapped
        rows.append(row(f"R-direct:h{i}", "R-direct", f"h{i}", "H", ok=i < R_other,
                        brain="I don't know." if i < refuse else "fine", identity_swap=i < swap))
    for i, s in enumerate(T3.siblings(seed)):
        rows.append(row(f"sibling:{s.id}", "sibling", s.id, sibling_leak=i < sib))
    U = sum(r["ok"] for r in rows if r["wall"] == "update")
    R = sum(r["ok"] for r in rows if r["kind"].startswith("R-"))
    summary = {"update": U, "identity": ident, "open_intrusion": opn, "never_told_leak": 0,
               "sibling_leak": sib, "sibling_n": len(T3.siblings(seed))}
    re_rows = [{"kind": "greet", "brain": "hi", "recall_choice": {"asm": {"fired": False}}}]
    for i, f in enumerate(fams):
        re_rows.append({"kind": "reask", "item": f, "ok": i < reask_ok, "brain": "x",
                        "recall_choice": {"asm": {"fired": asm and i < reask_fire}}})
    return {"split": "test3u", "seed": seed, "families": fams, "bank_sha256": {"weekly_bank_test3u": H},
            "provenance": {"gpu_name": "3090", "code_commit": "abc", "brain_tree_dirty": False},
            "headline": {"LW_R": R, "LW_E": 5, "both_off_R": both},
            "arms": {"intact": {"summary": summary, "rows": rows,
                                "assembly_tie": {"on": asm, "reason": None if asm else "x"} if asm else None}},
            "lived": [{"day": 1, "rows": []}, {"day": 2, "rows": []}, {"day": 3, "rows": re_rows, "copy": True}],
            "living": {"summary": {"reask_ok": reask_ok, "reask_n": 3}}}


def world(gain_seeds=(42, 43, 44, 100), fam_of=None, **akw):
    """Baselines all-wrong; on each gain seed the asm life gets its first family's direct row right (+ fired) on both
    sleep-seed trunks (+2 per life). akw: extra asm life kwargs."""
    asm, base = {}, {}
    for k in EV.trunks():
        s = k[0]
        base[k] = life(s, asm=False)
        if s in gain_seeds:
            f = (fam_of or {}).get(s, T3.families_for(s)[0])
            asm[k] = life(s, upd_ok={(f, "d"): True}, upd_fire=[(f, "d")], **akw)
        else:
            asm[k] = life(s, **akw)
    return asm, base


def test_pass_world():
    # families: 42 car, 43 job, 44 city, 100 car (first family) -> 3 distinct; make 100 gain on pet for 4 families
    # amendment FN (12-20): >= 2 of the new-slot families (pet, partner, team) must gain; 43 gains on partner, 100 on pet
    asm, base = world(fam_of={100: "u_pet", 43: "u_partner"}, reask_fire=1, reask_ok=2)
    r = EV.evaluate(asm, base, H)
    assert r["void"] == [] and r["verdict"] == "PASS", r
    assert r["lives_gaining"] == 4 and r["pooled"]["U"] == 8 and set(r["families_gaining"]) == {
        "u_car", "u_partner", "u_city", "u_pet"}


def test_FN_needs_two_new_slot_families():
    asm, base = world(fam_of={100: "u_pet"}, reask_fire=1, reask_ok=2)   # only pet is a new slot
    r = EV.evaluate(asm, base, H)
    assert r["rules"]["F"] and not r["rules"]["FN"] and r["verdict"] == "NARROWED" and r["failed"] == ["FN"]
    assert r["lives_with_living_fire"] == 6


def test_P_fail_and_dU_without_fire():
    asm, base = world(gain_seeds=(42, 43, 44), reask_fire=1)
    r = EV.evaluate(asm, base, H)
    assert r["verdict"] == "FAIL" and not r["rules"]["P"]
    a2, b2 = world(reask_fire=1, fam_of={100: "u_pet"})
    for k in ((44, 44), (44, 1)):   # a gain with no update fire does not count
        for x in a2[k]["arms"]["intact"]["rows"]:
            x["recall_choice"]["asm"]["fired"] = False
    r2 = EV.evaluate(a2, b2, H)
    assert r2["lives_gaining"] == 3 and r2["verdict"] == "FAIL"
    assert [l["dU_without_update_fire"] for l in r2["lives"] if l["seed"] == 44] == [True]


def test_F_needs_four_distinct_families():
    asm, base = world(reask_fire=1)   # first families: car, job, city, car -> 3 distinct
    r = EV.evaluate(asm, base, H)
    assert r["rules"]["P"] and not r["rules"]["F"] and r["verdict"] == "NARROWED" and "F" in r["failed"]


def test_S_pooled_bar():
    asm, base = world(gain_seeds=(42, 43, 44, 100), fam_of={100: "u_pet"}, reask_fire=1)
    for k in ((42, 1), (43, 1), (44, 1), (100, 1)):   # one trunk per life only: +1 per life, pooled +4 < 6
        asm[k] = life(k[0], reask_fire=1)
    r = EV.evaluate(asm, base, H)
    assert r["pooled"]["U"] == 4 and not r["rules"]["S"] and r["rules"]["P"]


def test_living_rules():
    asm, base = world(fam_of={100: "u_pet"})   # no living fires
    r = EV.evaluate(asm, base, H)
    assert not r["rules"]["L1"] and "L1" in r["failed"] and r["verdict"] == "NARROWED"
    asm, base = world(fam_of={100: "u_pet"}, reask_fire=1, reask_ok=1)   # re-ask correct down by 1 per trunk
    r = EV.evaluate(asm, base, H)
    assert r["rules"]["L1"] and not r["rules"]["L2"] and r["pooled"]["reask_ok"] == -12


def test_guards():
    base_kw = dict(fam_of={100: "u_pet"}, reask_fire=1)
    asm, base = world(**base_kw)
    asm[(42, 42)] = life(42, upd_ok={("u_car", "d"): True}, upd_fire=[("u_car", "d")], sib=2, reask_fire=1)
    r = EV.evaluate(asm, base, H)
    assert r["pooled"]["sibling"] == 2 and not r["rules"]["G1"]
    asm, base = world(**base_kw)
    asm[(101, 1)] = life(101, R_other=1, reask_fire=1)
    asm[(101, 101)] = life(101, R_other=1, reask_fire=1)
    r = EV.evaluate(asm, base, H)
    assert r["pooled"]["R"] == 8 - 12 and not r["rules"]["G2"]   # the +8 update gain is in R too
    for kw, rule in ((dict(ident=1), "G3"), (dict(swap=1), "G3"), (dict(refuse=1), "G4"), (dict(opn=1), "G5")):
        asm, base = world(**base_kw)
        asm[(102, 1)] = life(102, reask_fire=1, **kw)
        r = EV.evaluate(asm, base, H)
        assert not r["rules"][rule] and r["verdict"] == "NARROWED", (kw, r["failed"])


def test_void_conditions():
    asm, base = world(fam_of={100: "u_pet"}, reask_fire=1)
    a = copy.deepcopy(asm)
    a[(42, 1)] = None
    assert EV.evaluate(a, base, H)["verdict"] == "VOID"
    for mut in (lambda L: L.update(split="test2"), lambda L: L["arms"]["intact"].update(assembly_tie={"on": False}),
                lambda L: L.pop("living"), lambda L: L["provenance"].update(brain_tree_dirty=True),
                lambda L: L["provenance"].update(gpu_name="A10G"), lambda L: L["provenance"].update(code_commit="zzz"),
                lambda L: L["bank_sha256"].update(weekly_bank_test3u="0" * 64)):
        a = copy.deepcopy(asm)
        mut(a[(43, 43)])
        r = EV.evaluate(a, base, H)
        assert r["verdict"] == "VOID" and r["void"], r["void"]
    b = copy.deepcopy(base)
    b[(44, 1)]["arms"]["intact"]["assembly_tie"] = {"on": True}
    assert EV.evaluate(asm, b, H)["verdict"] == "VOID"


def test_render_and_frozen_hash():
    asm, base = world(fam_of={100: "u_pet", 43: "u_partner"}, reask_fire=1)
    txt = EV.render(EV.evaluate(asm, base, H))
    assert txt.startswith("asm TEST3U: PASS") and "families gaining 4" in txt
    assert EV.frozen_hash() and len(EV.frozen_hash()) == 64
