"""DV-dedup (arm DD) mechanical bars M / G2 / W / L and S0 (report), beside DV and D (_scratch_dn/DEDUP_BARS.md). No judging.
Measures copied unchanged: teacher_identical_share (night record), identical-reply share hippocampus-off (dn2_table.py),
weekly counts (_scratch_tu/v2_weekly_check.read), LL-R cp14 headline sum (dn2_extra.py). Kept-bank share = 1 - distinct/total
of the reply strings in the trunk bank as it stood after each night (items with night <= N; valid only with 0 deletions and
0 cap drops, checked). usage (worktree root): python3 _scratch_dn/dd_table.py > _scratch_dn/dd_table.out"""
import json, socket, sys

sys.path.insert(0, "_scratch_tu")
from v2_weekly_check import read as weekly

LIVES = ("L-dev-03", "L-dev-04", "L-dev-05")
ARMS = {"DD": "_scratch_dn/res_dd/DV_{}_s42.json", "DV": "_scratch_dn/res/DV_{}_s42.json", "D": "_scratch_tu/res_d3b/D_{}_s42.json"}
J = {a: {l: json.load(open(p.format(l))) for l in LIVES} for a, p in ARMS.items()}
share = lambda rs: 1 - len(set(rs)) / len(rs) if rs else None
f = lambda x: "n/a" if x is None else f"{x:.3f}"
print("host", socket.gethostname())

print("\n== engagement")
eng_ok, n_rec, n_dd = True, 0, 0
for l in LIVES:
    d = J["DD"][l]
    recs = [n["dream_nights"] for n in d["nights"] if n.get("dream_nights")]
    sess = [x["day"] for x in d["lived"] if x["rows"]]
    have = {n["day"] for n in d["nights"] if n.get("dream_nights")}
    k = sum(1 for r in recs if "dedup" in r and r["mode"] == "rebuild_dedup")
    missing = [x for x in sess if x not in have]
    n_rec += len(recs)
    n_dd += k
    ok = k == len(recs) > 0 and not missing and d["dream_nights"] == "rebuild_dedup"
    eng_ok &= ok
    print(f"{l}: dream_nights={d['dream_nights']}; night records {len(recs)}/{len(d['nights'])}, with dedup field + mode {k}; "
          f"session days without a record {missing}; completed cps {sorted(d['cp'], key=int)}")
print(f"ENGAGED: {eng_ok} ({n_dd}/{n_rec} night records carry dedup)")

print("\n== M: per night (DD): teacher raw identical share (report), dedup dropped_new/old, kept-bank identical share (bar <= .10)")
kept_max, raw_max, m_ok = 0.0, {}, True
for l in LIVES:
    bank = [json.loads(x) for x in open(f"brain_data/_dd_DV_{l}_s42/trunk/dream_bank.jsonl")]
    recs = [n["dream_nights"] for n in J["DD"][l]["nights"] if n.get("dream_nights")]
    dele = sum(r["deleted_superseded"] + r["dropped_cap"] for r in recs)
    print(f"{l}: deletions+cap drops {dele}; final bank {len(bank)}")
    for r in recs:
        items = [b for b in bank if b["night"] <= r["night"]]
        ks = share([b["reply"] for b in items])
        if dele or len(items) != r["bank_after"] or ks is None or ks > .10:
            m_ok = False
        kept_max = max(kept_max, ks or 0)
        dd = r["dedup"]
        print(f"  night {r['night']:2d} raw {f(r['teacher_identical_share'])} dropped_new {dd['dropped_new']:3d} dropped_old "
              f"{dd['dropped_old']} bank {r['bank_after']} (bank items {len(items)}) kept share {f(ks)}")
for a in ("DD", "DV"):
    v = [r["dream_nights"]["teacher_identical_share"] for l in LIVES for r in J[a][l]["nights"] if r.get("dream_nights")]
    raw_max[a] = max(v)
    print(f"{a} teacher raw share: max {max(v):.3f}, mean {sum(v) / len(v):.3f}, nights > .10: {sum(x > .10 for x in v)}/{len(v)}, "
          f"> .25: {sum(x > .25 for x in v)}/{len(v)}")
    if a == "DD":
        dn = [r["dream_nights"]["dedup"]["dropped_new"] for l in LIVES for r in J[a][l]["nights"] if r.get("dream_nights")]
        do = [r["dream_nights"]["dedup"]["dropped_old"] for l in LIVES for r in J[a][l]["nights"] if r.get("dream_nights")]
        print(f"DD dedup dropped_new total {sum(dn)} (max night {max(dn)}); dropped_old total {sum(do)}")
print(f"M: {m_ok} (max kept-bank share {kept_max:.3f})")

print("\n== G2: identical-reply share, hippocampus-off, all uu rows of all cps per life (bar <= .15 per life)")
g2 = {}
for a in ARMS:
    g2[a] = [share([x["brain"] for cp in J[a][l]["cp"].values() for x in cp["uu"]["hippocampus-off"]["rows"]]) for l in LIVES]
    print(a, " / ".join(f(x) for x in g2[a]))
print("G2:", all(x <= .15 for x in g2["DD"]))

print("\n== W: weekly (bar identity 4/4, recall >= 7/8, cross-bindings 0, first-person claims 0)")
W = {"DD": "_scratch_dn/res_dd/weekly_DVW_s42.md", "DV": "_scratch_dn/res/weekly_DVW_s42.md", "D": "_scratch_tu/res_d3b/weekly_D_s42.md"}
for a, p in W.items():
    r = weekly(p)
    print(f"{a}: identity {r['identity']}/4 recall {r['recall']}/8 xbind {r['xbind']} fp_claims {r['fp_claims']}")
    for c in r["fp"] + r["xb"]:
        print(f"    [{c['sec']}] {c['you']} -> {c['brain']}")
    if a == "DD":
        print("W:", r["identity"] == 4 and r["recall"] >= 7 and r["xbind"] == 0 and r["fp_claims"] == 0)
for arm in ("intact", "lesion"):
    rec = json.load(open(f"brain_data/_dd_DVW_s42/_weekly_{arm}/dream_night1.json"))
    print(f"    DD weekly {arm}: mode {rec['mode']}, dedup dropped_new {rec['dedup']['dropped_new']}, raw share "
          f"{f(rec['teacher_identical_share'])}")

print("\n== L: LL-R cp14 (bar DD intact sum >= 10)")
for a in ARMS:
    for arm in J[a][LIVES[0]]["headline"]["LL_R"]:
        ll = [J[a][l]["headline"]["LL_R"][arm] for l in LIVES]
        s = sum(int(x.split("/")[0]) for x in ll)
        print(f"{a}:{arm} {ll} sum {s}")
        if a == "DD" and arm == "intact":
            lpass = s >= 10
print("L:", lpass)

print("\n== S0 (report only)")
for a, p in (("DD", "_scratch_dn/res_dd/s0_DV_s42.json"), ("DV", "_scratch_dn/res/s0_DV_s42.json")):
    s = json.load(open(p))
    print(f"{a}: {s['decision']['verdict']} Q cp7 {s['Q_by_cp']['7']['Q']:.3f} cp14 {s['Q_by_cp']['14']['Q']:.3f} pooled "
          f"{s['pooled']['Q']:.3f} ID {s['pooled']['ID']:.3f} dNLL {s['dNLL']:.4f}")
