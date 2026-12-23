"""Numbers for _scratch_gs/REPLAY_FAIRNESS.md, read from the result jsons only (reuses flops.py accounting).
Usage: python3 _scratch_gs/replay_fairness.py"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import flops as F

CONST = {"tfm_small": "fill/tfm_small_full_s42.json", "tfm_replay": "ctrl/tfm_replay_s42.json",
         "g3c3_norep": "ctrl/g3c3_norep_s42.json", "g4c4": "fill/g4c4_full_s42.json", "g1c3": "fill/g1c3_full_s42.json",
         "tfm_replay_s43": "ctrl/tfm_replay_s43.json", "g4c4_s43": "ctrl/g4c4_s43.json"}
COOL16 = {"tfm_small": "cool/tfm_small_cool16M_s42.json", "tfm_replay": "cool/tfm_replay_cool16M_s42.json",
          "g4c4": "cool/g4c4_cool16M_s42.json"}
COOLF = {"tfm_small": "cool/tfm_small_cool_full_s42.json", "tfm_replay": "cool/tfm_replay_cool_full_s42.json",
         "g4c4": "cool/g4c4_cool_full_s42.json"}
NM = {"tfm_replay": "TfmReplay", "tfm_replay_s43": "TfmReplay"}


def ld(p):
    d = json.load(open(os.path.join(HERE, p)))
    assert not d.get("nan"), p
    return d


def pts(name, p):
    d = ld(p); s = F.spec_for(NM.get(name, name), d); return d, F.points(d, s)["checkpoints"]


def at(ck, tok):
    m = [c for c in ck if abs(c["tokens"] - tok) < 1e5]; return m[0] if m else None


def host(d):
    w = d.get("meta", {}).get("where_ran") or {}
    return w.get("instance_type") or d.get("meta", {}).get("host")


def chord(x0, y0, x1, y1, x):        # linear in log x between two budget-matched (cooled) endpoints
    return y0 + (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0)) * (y1 - y0)


R = {}
for k, p in CONST.items():
    d, ck = pts(k.replace("_s43", ""), p)
    c16, cl = at(ck, 16e6), ck[-1]
    R[k] = dict(file=p, host=host(d), spm=d["secs_per_Mtok"], tpt=cl["tfm_passes_per_tok"],
                ept=cl["eprop_windows"] / cl["windows"], opt=cl["opt_steps_per_Mtok"],
                gf_tok=cl["flops"] / cl["tokens"] / 1e9, pf16=c16["flops"] / 1e15, pfl=cl["flops"] / 1e15,
                h16=c16["nll"], hl=cl["nll"], ltok=cl["tokens"])
for k in COOL16:
    d16, ck16 = pts(k, COOL16[k]); df, ckf = pts(k, COOLF[k])
    R[k].update(c16=ck16[-1]["nll"], cf=ckf[-1]["nll"], cf_u16=at(ckf, 16e6)["nll"], cf_u64=at(ckf, 64e6)["nll"],
                aws_spm=df["secs_per_Mtok"], aws_host=host(df), ts16=ck16[-1]["train_secs"], tsf=ckf[-1]["train_secs"],
                pf16c=ck16[-1]["flops"] / 1e15, pffc=ckf[-1]["flops"] / 1e15, ckf=ckf)
L2 = math.log2(81805312 / 16e6)

print("## main table")
print("| arm | file | host | tfm passes/tok | e-prop/tok | opt steps/Mtok | GFLOPs/stream tok | PFLOPs@16M | PFLOPs@81.8M | 16M const | 16M cool | 81.8M const | 81.8M cool | slope const (nats/doubling) | slope cool | s/Mtok |")
print("|" + "---|" * 16)
for k in ["tfm_small", "tfm_replay", "g3c3_norep", "g4c4", "g1c3", "tfm_replay_s43", "g4c4_s43"]:
    r = R[k]; c16 = r.get("c16"); cf = r.get("cf")
    sc = (cf - c16) / L2 if c16 is not None else None
    f = lambda x, n=4: "n/a" if x is None else f"{x:.{n}f}"
    print(f"| {k} | {r['file']} | {r['host']} | {r['tpt']:.2f} | {r['ept']:.2f} | {r['opt']:.0f} | {r['gf_tok']:.3f} | {r['pf16']:.2f} | {r['pfl']:.2f} | "
          f"{f(r['h16'])} | {f(c16)} | {f(r['hl'])} | {f(cf)} | {(r['hl'] - r['h16']) / L2:+.4f} | {f(sc) if sc is None else f'{sc:+.4f}'} | {r['spm']:.1f} |")

print("\n## same-host (AWS g5.2xlarge, cool-1223s11) const points inside the cooldown-full runs, + cooldown gain")
for k in COOL16:
    r = R[k]
    print(k, "const16M", f"{r['cf_u16']:.4f}", "const64M", f"{r['cf_u64']:.4f}", "cool16M", f"{r['c16']:.4f}", "coolfull", f"{r['cf']:.4f}",
          "gain16 (vs same-host const)", f"{r['c16'] - r['cf_u16']:+.4f}", "gain81.8 (vs const file)", f"{r['cf'] - r['hl']:+.4f}",
          "s/Mtok", f"{r['aws_spm']:.2f}", "train_s16", f"{r['ts16']:.0f}", "train_sfull", f"{r['tsf']:.0f}")

print("\n## matched-token deltas (A-B)")
def dl(a, b, ka, kb): return R[a][ka] - R[b][kb]
for a, b in [("g4c4", "tfm_small"), ("g4c4", "tfm_replay"), ("tfm_replay", "tfm_small"), ("g3c3_norep", "tfm_small"), ("g4c4", "g3c3_norep"),
             ("g4c4_s43", "tfm_replay_s43")]:
    print(f"{a} - {b}: 16M const {dl(a, b, 'h16', 'h16'):+.4f}  81.8M const {dl(a, b, 'hl', 'hl'):+.4f}")
for a, b in [("g4c4", "tfm_small"), ("g4c4", "tfm_replay"), ("tfm_replay", "tfm_small")]:
    print(f"{a} - {b}: 16M cool {dl(a, b, 'c16', 'c16'):+.4f}  81.8M cool {dl(a, b, 'cf', 'cf'):+.4f}  same-host const16 {dl(a, b, 'cf_u16', 'cf_u16'):+.4f} const64 {dl(a, b, 'cf_u64', 'cf_u64'):+.4f}")

print("\n## cooled, matched FLOPs / wall-clock via chord between the two cooled endpoints (16M, 81.8M) of the interpolated arm")
print("(NLL is convex in log budget, so the chord over-states the interpolated arm's NLL: a lead of the real-point arm is an UPPER")
print(" bound, a lead of the interpolated arm a LOWER bound)")
for key, x0k, x1k, unit in (("flops", "pf16c", "pffc", "PFLOPs"), ("secs", "ts16", "tsf", "train s")):
    for a, b in [("g4c4", "tfm_small"), ("g4c4", "tfm_replay"), ("tfm_replay", "tfm_small")]:
        for real, intp in ((a, b), (b, a)):
            for xk, yk in ((x0k, "c16"), (x1k, "cf")):
                x = R[real][xk]; ri = R[intp]
                if not (ri[x0k] <= x <= ri[x1k]): continue
                yi = chord(ri[x0k], ri["c16"], ri[x1k], ri["cf"], x)
                ya, yb = (R[real][yk], yi) if real == a else (yi, R[real][yk])
                print(f"{unit}: {a}-{b} at {x:.2f} {unit} ({real} real {yk}, {intp} chord): {ya:.4f} vs {yb:.4f} delta {ya - yb:+.4f}")

print("\n## same-host wall-clock, constant lr (cool_full runs, checkpoints <=64M, before the cooldown starts at 65.4M)")
def ckc(k): return [c for c in R[k]["ckf"] if c["tokens"] <= 64.1e6]
for a, b in [("g4c4", "tfm_small"), ("g4c4", "tfm_replay"), ("tfm_replay", "tfm_small")]:
    rows = F.matched(ckc(a), ckc(b), "train_secs")
    for x, ya, yb, ta, tb in rows[-3:]:
        print(f"{a}-{b} at {x:.0f}s: {ya:.4f} vs {yb:.4f} delta {ya - yb:+.4f} tok {ta / 1e6:.1f}M/{tb / 1e6:.1f}M")

print("\n## same-instance-type (g5.2xlarge) wall-clock, constant lr, full rows")
def ckp(name, p): return pts(name, p)[1]
G = {"g4c4_cf<=64M": [c for c in R["g4c4"]["ckf"] if c["tokens"] <= 64.1e6],
     "tfm_replay_cf<=64M": [c for c in R["tfm_replay"]["ckf"] if c["tokens"] <= 64.1e6],
     "tfm_small_cf<=64M": [c for c in R["tfm_small"]["ckf"] if c["tokens"] <= 64.1e6],
     "tfm_replay_s42": ckp("tfm_replay", CONST["tfm_replay"]), "g4c4_s43": ckp("g4c4", CONST["g4c4_s43"]),
     "tfm_replay_s43": ckp("tfm_replay", CONST["tfm_replay_s43"]), "g3c3_norep": ckp("g3c3_norep", CONST["g3c3_norep"])}
for a, b in [("g4c4_cf<=64M", "tfm_replay_cf<=64M"), ("g4c4_cf<=64M", "tfm_replay_s42"), ("g4c4_s43", "tfm_replay_s43"),
             ("g4c4_cf<=64M", "g3c3_norep"), ("g3c3_norep", "tfm_small_cf<=64M"), ("g3c3_norep", "tfm_replay_s42")]:
    print(f"**{a} vs {b}**")
    for x, ya, yb, ta, tb in F.matched(G[a], G[b], "train_secs"):
        print(f"  {x:7.0f}s  {ya:.4f} vs {yb:.4f}  delta {ya - yb:+.4f}  tok {ta / 1e6:5.1f}M/{tb / 1e6:5.1f}M")
