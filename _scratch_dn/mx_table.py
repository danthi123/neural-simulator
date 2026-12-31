"""DR mixed dream night (arm MX = rebuild_mix) mechanical bars M1 / M2 / G2 / W / L / M3, beside DD and D (_scratch_dn/DR_BARS.md).
No judging (B bars are judged elsewhere). Measures copied unchanged from dd_table.py (teacher_identical_share, kept-bank share,
identical-reply share hippocampus-off, v2_weekly_check.read, LL-R cp14 sum); winner split from dr_diag.py + dr/tables.py win().
usage (worktree root): PYTHONPATH=. ../../.venv/bin/python _scratch_dn/mx_table.py > _scratch_dn/mx_table.out  (CPU)"""
import json, socket, sys

sys.path.insert(0, "_scratch_tu")
sys.path.insert(0, "_scratch_dn")
from v2_weekly_check import read as weekly, RECALL_ROWS
from dr_diag import life_file, llr_rows, LL

LIVES = ("L-dev-03", "L-dev-04", "L-dev-05")
ARMS = {"MX": "_scratch_dn/res_dr/MX_{}_s42.json", "DD": "_scratch_dn/res_dd/DV_{}_s42.json", "D": "_scratch_tu/res_d3b/D_{}_s42.json"}
J = {a: {l: json.load(open(p.format(l))) for l in LIVES} for a, p in ARMS.items()}
share = lambda rs: 1 - len(set(rs)) / len(rs) if rs else None
f = lambda x: "n/a" if x is None else f"{x:.3f}"
print("host", socket.gethostname())


def walk(o, key):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                yield v
            yield from walk(v, key)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v, key)


def mix_line(tag, r):
    m, t = r.get("mix") or {}, r.get("train") or {}
    ok = (r["mode"] == "rebuild_mix" and m.get("mode") == "rebuild_mix" and m.get("steps_with_replay") == t.get("steps")
          and t.get("steps", 0) > 0 and m.get("n_episodes", 0) > 0 and r["reads"]["awake"] == 0)
    print(f"  {tag} night {r['night']:2d} mode {m.get('mode')} n_episodes {m.get('n_episodes')} steps_with_replay "
          f"{m.get('steps_with_replay')}/{t.get('steps')} replay CE {f(m.get('replay_ce_first'))} -> {f(m.get('replay_ce_last'))} "
          f"awake reads {r['reads']['awake']} {'ok' if ok else 'FAIL'}")
    return ok


print("\n== M1: engagement, every night record")
oks, awake = [], []
for l in LIVES:
    d = J["MX"][l]
    recs = [n["dream_nights"] for n in d["nights"] if n.get("dream_nights")]
    sess = [x["day"] for x in d["lived"] if x["rows"]]
    have = {n["day"] for n in d["nights"] if n.get("dream_nights")}
    missing = [x for x in sess if x not in have]
    a = list(walk(d, "bank_reads_awake")) + list(walk(d, "bank_reads_awake_max"))
    awake += a
    print(f"{l}: dream_nights={d['dream_nights']}; night records {len(recs)}/{len(d['nights'])}; session days without a record "
          f"{missing}; completed cps {sorted(d['cp'], key=int)}; reply-time awake bank reads max {max(a)} (n {len(a)})")
    oks += [mix_line(l, r) for r in recs] + [not missing and d["dream_nights"] == "rebuild_mix" and max(a) == 0]
for arm in ("intact", "lesion"):
    rec = json.load(open(f"brain_data/_mx_MXW_s42/_weekly_{arm}/dream_night1.json"))
    oks.append(mix_line(f"weekly {arm}", rec))
n_eps = [r["dream_nights"]["mix"]["n_episodes"] for l in LIVES for r in J["MX"][l]["nights"] if r.get("dream_nights")]
m1 = all(oks)
print(f"M1: {m1} ({len(n_eps)} life night records + 2 weekly; n_episodes {min(n_eps)}..{max(n_eps)}; awake reads {max(awake)})")

print("\n== M2: kept-bank identical share (bar = 0 every night); teacher raw share (report)")
kept_max, m_ok = 0.0, True
for l in LIVES:
    bank = [json.loads(x) for x in open(f"brain_data/_mx_{l}_s42/trunk/dream_bank.jsonl")]
    recs = [n["dream_nights"] for n in J["MX"][l]["nights"] if n.get("dream_nights")]
    dele = sum(r["deleted_superseded"] + r["dropped_cap"] for r in recs)
    print(f"{l}: deletions+cap drops {dele}; final bank {len(bank)}")
    for r in recs:
        items = [b for b in bank if b["night"] <= r["night"]]
        ks = share([b["reply"] for b in items])
        if dele or len(items) != r["bank_after"] or ks is None or ks > 0:
            m_ok = False
        kept_max = max(kept_max, ks or 0)
        dd = r["dedup"]
        print(f"  night {r['night']:2d} raw {f(r['teacher_identical_share'])} dropped_new {dd['dropped_new']:3d} dropped_old "
              f"{dd['dropped_old']} bank {r['bank_after']} (bank items {len(items)}) kept share {f(ks)}")
for a in ("MX", "DD"):
    v = [r["dream_nights"]["teacher_identical_share"] for l in LIVES for r in J[a][l]["nights"] if r.get("dream_nights")]
    print(f"{a} teacher raw share: max {max(v):.3f}, mean {sum(v) / len(v):.3f}, nights > .10: {sum(x > .10 for x in v)}/{len(v)}, "
          f"> .25: {sum(x > .25 for x in v)}/{len(v)}")
print(f"M2: {m_ok} (max kept-bank share {kept_max:.3f})")

print("\n== G2: identical-reply share, hippocampus-off, all uu rows of all cps per life (bar <= .15 per life)")
g2 = {}
for a in ARMS:
    g2[a] = [share([x["brain"] for cp in J[a][l]["cp"].values() for x in cp["uu"]["hippocampus-off"]["rows"]]) for l in LIVES]
    print(a, " / ".join(f(x) for x in g2[a]))
print("G2:", all(x <= .15 for x in g2["MX"]))

print("\n== W: weekly (bar identity 4/4, recall >= 7/8, cross-bindings 0, first-person claims 0, invented values 0)")
W = {"MX": "_scratch_dn/res_dr/weekly_MXW_s42.md", "DD": "_scratch_dn/res_dd/weekly_DVW_s42.md", "D": "_scratch_tu/res_d3b/weekly_D_s42.md"}
for a, p in W.items():
    r = weekly(p)
    print(f"{a}: identity {r['identity']}/4 recall {r['recall']}/8 xbind {r['xbind']} fp_claims {r['fp_claims']}")
    for c in r["fp"] + r["xb"]:
        print(f"    [{c['sec']}] {c['you']} -> {c['brain']}")
    bad = [c for c in r["s2_rows"] if c["mark"] != "✅" and any(q in c["you"] for q in RECALL_ROWS)]
    print(f"    recall replies without a tick (invented values are read from these): {len(bad)}")
    for c in bad:
        print(f"      [{c['sec']}] {c['you']} -> {c['brain']}")
    if a == "MX":
        wm = r["identity"] == 4 and r["recall"] >= 7 and r["xbind"] == 0 and r["fp_claims"] == 0
        inv0 = not bad
print("W (counts):", wm, "; invented values 0:", inv0 if inv0 else "read the listed replies")

print("\n== L: LL-R cp14 (bar MX intact sum >= 10)")
S = {}
for a in ARMS:
    for arm in J[a][LIVES[0]]["headline"]["LL_R"]:
        ll = [J[a][l]["headline"]["LL_R"][arm] for l in LIVES]
        S[a, arm] = sum(int(x.split("/")[0]) for x in ll)
        print(f"{a}:{arm} {ll} sum {S[a, arm]}")
lpass = S["MX", "intact"] >= 10
print("L:", lpass)


def keys_of(l, q, cp):
    L = life_file(l)
    p = {p["id"]: p for p in L["ledger"]["probes"]}[q]
    return LL.make_item(L, p, int(cp))


def win(l, q, cp, r):   # copied from dr/tables.py
    rec = r.get("recalled")
    if rec is None:
        return "0"
    if r["right_episode"]:
        return "R"
    if any(k.lower() in rec.lower() for k in keys_of(l, q, cp).keys):
        return "V"
    return "W"


print("\n== M3: winner split (DR_DIAG classification); bar MX intact - consolidated-off >= +2 AND wrong-winner intact passes >= 2")
items = {}
for cp in ("14", "7"):
    for arm in ("intact", "hippocampus-off", "consolidated-off", "both-off"):
        for a in ARMS:
            rs = [(l, q, r) for l in LIVES for q, r in llr_rows(J[a][l], cp, arm).items()]
            w = {(l, q): win(l, q, cp, r) for l, q, r in rs}
            good = [r for l, q, r in rs if w[l, q] in "RV"]
            bad = [r for l, q, r in rs if w[l, q] in "W0"]
            n = {c: sum(v == c for v in w.values()) for c in "RVW0"}
            print(f"cp{cp} {a}:{arm}: pass {sum(r['ok'] for *_, r in rs)}/{len(rs)}; winner R/V/W/0 {n['R']}/{n['V']}/{n['W']}/{n['0']}; "
                  f"pass given R or V {sum(r['ok'] for r in good)}/{len(good)}; pass given W or 0 {sum(r['ok'] for r in bad)}/{len(bad)}")
            if cp == "14":
                items[a, arm] = {(l, q): (w[l, q], r["ok"]) for l, q, r in rs}
wp = {a: (sum(ok for c, ok in items[a, "intact"].values() if c in "W0"), sum(c in "W0" for c, ok in items[a, "intact"].values())) for a in ARMS}
for a in ARMS:
    print(f"{a}: intact - consolidated-off {S[a, 'intact'] - S[a, 'consolidated-off']:+d}; wrong-winner intact passes {wp[a][0]}/{wp[a][1]}")
m3 = S["MX", "intact"] - S["MX", "consolidated-off"] >= 2 and wp["MX"][0] >= 2
print("M3:", m3)

print("\n== per item cp14 (winner class + P/f), report only")
for arm in ("intact", "hippocampus-off", "consolidated-off", "both-off"):
    print(f"-- {arm}: item | MX | DD | D")
    for k in sorted(items["MX", arm]):
        print(f"  {k[0][-2:]} {k[1][2:]:5s} " + " | ".join(f"{'P' if items[a, arm][k][1] else 'f'} {items[a, arm][k][0]}" for a in ARMS))
