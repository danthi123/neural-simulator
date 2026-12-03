# Capability: Lifelong learning
# Record: brain/research/2026-12-03-heard-frame-consolidation.md (pre-stated read + amendment A1)
# Expected-fail: none (a reader)
"""HFC Step 1 read: the pre-stated INSTRUMENT / ENGAGEMENT / LEAD / LEAD-FRAME / KILL lines over the per-seed
frame_bind_probe JSONs (amendment A1: engagement over eligible-episode steps; onset gate on frame_onset_share). Host-only.

Usage: python brain/experiments/results/hfc/read.py <hfc_s10.json> <hfc_s11.json> <hfc_s12.json>
"""
import json
import sys


def main(paths):
    S = [json.load(open(p)) for p in paths]
    n = len(S)
    need = 2 if n == 3 else (2 * n + 2) // 3
    print("| seed | arm | open_intr | content | listener | direct | never_false | collapse | lang KL | rows=banked | engagement / onsets / cos |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in S:
        for arm, a in s["arms"].items():
            sm, fb = a["summary"], a.get("frame_bind") or {}
            eng = (f"{fb.get('share_pos_ge64_of_hinge_steps')} (all {fb.get('share_pos_ge64')}) / {fb.get('frame_onset_share')} / "
                   f"{fb.get('median_cos')}" if "share_pos_ge64" in fb else (f"- / {fb.get('frame_onset_share')} / -" if fb else "-"))
            print(f"| s{s['seed']} | {arm} | {sm['open_intrusions']}/{sm['open_n']} | {a['content']['content']}/{a['content']['n']} | "
                  f"{a['content']['listener']} | {sm['direct_right']}/{sm['direct_n']} | {sm['never_false']} | {sm['collapse']} | "
                  f"{(a.get('lang_guard') or {}).get('kl')} | {a.get('rows_equal_banked')} | {eng} |")
    A = lambda s, arm: s["arms"][arm]
    inst = all(A(s, "RSB").get("rows_equal_banked", [0])[0] >= 18 for s in S)
    eng = all((A(s, "HFC")["frame_bind"].get("share_pos_ge64_of_hinge_steps") or 0) >= 0.20 for s in S)
    onset_ok = all((A(s, "HFC")["frame_bind"].get("frame_onset_share") or 0) <= 1 / 3 for s in S)
    def lead_seed(s):
        h, r = A(s, "HFC"), A(s, "RSB")
        hs, rs = h["summary"], r["summary"]
        lk = lambda a: (a.get("lang_guard") or {}).get("kl")
        return (hs["open_intrusions"] <= 1 and h["content"]["content"] >= r["content"]["content"] - 1
                and hs["never_false"] <= rs["never_false"] and hs["collapse"] <= rs["collapse"] + 0.05 + 1e-9
                and (lk(h) is None or lk(r) is None or lk(h) <= lk(r) + 1e-9))
    leads = [s["seed"] for s in S if lead_seed(s)]
    kill_content = sum(A(s, "HFC")["content"]["content"] <= A(s, "RSB")["content"]["content"] - 3 for s in S) >= need
    kill_intr = sum(not (A(s, "HFC")["summary"]["open_intrusions"] <= A(s, "RSB")["summary"]["open_intrusions"] - 2) for s in S) >= need
    cos = [A(s, "HFC")["frame_bind"].get("median_cos") for s in S]
    kill_cos = any(c is not None and c < -0.9 for c in cos)
    frame = None
    if "HUSER" in S[0]["arms"]:
        frame = sum((A(s, "HUSER")["content"]["content"] <= A(s, "RSB")["content"]["content"] - 3)
                    or A(s, "HUSER")["summary"]["open_intrusions"] >= 2 for s in S) >= need
    lis = [A(s, "HFC")["content"]["listener"] - A(s, "RSB")["content"]["listener"] for s in S]
    print(f"\nINSTRUMENT (RSB rows == banked >= 18/20 every seed): {inst}")
    print(f"ENGAGEMENT (A1: HFC hinge > 0 on >= 20% of eligible-episode steps after 64, every seed): {eng}; onset gate (frame_onset_share <= 1/3): {onset_ok}")
    print(f"KILL: content -3 on >= {need} seeds {kill_content}; intrusions not <= RSB-2 on >= {need} seeds {kill_intr}; median cos < -0.9 {kill_cos} ({cos})")
    print(f"LEAD seeds (intr <= 1, content >= RSB-1, never_false <= RSB, collapse <= RSB+0.05, lang KL <= RSB): {leads}")
    print(f"LEAD-FRAME (HUSER loses content or keeps intrusions >= 2 on >= {need} seeds): {frame}")
    print(f"listener-voice content HFC - RSB per seed (report only; +2 on 2/3 = self/other signal): {lis}")
    if not inst:
        out = "UNDEFINED (instrument)"
    elif not eng or not onset_ok:
        out = "NO-ENGAGEMENT" if not eng else "UNDEFINED (onset rule)"
    elif kill_content or kill_intr or kill_cos:
        out = "KILL"
    elif len(leads) >= need:
        out = "LEAD" + ("" if frame else " (frame swap not needed: rename to self-trace depression)")
    else:
        out = "ANYTHING ELSE (report only, stop)"
    print(f"OUTCOME: {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
