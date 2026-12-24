"""A1-SRC Step 0 read: the bar of R2_DESIGN.md / R2_SRC.md applied mechanically to r2_src_step0.json. Written BEFORE the job ran."""
import json, sys
P = sys.argv[1] if len(sys.argv) > 1 else "_scratch_mn/r2_src_step0.json"
d = json.load(open(P))
out = {"host": d["host"], "gpu": d["gpu"], "git": d["git"], "life_sha256": d.get("life_sha256"), "parity": d.get("parity")}


def Rrows(T, D):
    return [r for r in T["D"][D]["rows"] if r["kind"].startswith("R")]


def top1(rows, key):
    return sum(1 for r in rows if r[key] is not None and r[key] in r["gold"])


for name, T in d["trunks"].items():
    o = {}
    for D, X in T["D"].items():
        R = Rrows(T, D)
        inS = [r for r in R if r["gold"]]           # R rows whose gold is in this truncation's store
        allr = [r for r in X["rows"] if r["qid"] != "IDENT"]
        o[D] = {"n_ep": X["n_ep"], "n_lived": X["n_lived"], "n_with_link": X["night"].get("n_with_link"),
                "link_frac": round(X["night"].get("n_with_link", 0) / max(X["n_lived"], 1), 3), "size_dist": X["night"].get("size_dist"),
                "R_rows": len(R), "R_gold_in_store": len(inS),
                "top1_R_default": top1(R, "def"), "top1_R_src": top1(R, "src"),
                "top1_inS_default": top1(inS, "def"), "top1_inS_src": top1(inS, "src"),
                "engaged": sum(r["engaged"] for r in allr), "moved_all50": sum(r["moved"] for r in allr),
                "near_default_mean": round(sum(len(r["G"]) for r in allr) / max(len(allr), 1), 2),
                "src_near_mean": round(sum((r["src_near"] or 0) for r in allr if r["engaged"]) / max(sum(r["engaged"] for r in allr), 1), 2),
                "ceiling_gold_in_S_or_G": sum(1 for r in R if any(g in set(r["G"]) | set(r["S_idx"]) for g in r["gold"])),
                "gained": [r["qid"] for r in R if r["src"] in r["gold"] and r["def"] not in r["gold"]],
                "lost": [r["qid"] for r in R if r["def"] in r["gold"] and r["src"] not in r["gold"]]}
        I = [r for r in X["rows"] if r["qid"] == "IDENT"][0]
        o[D]["identity"] = {"def": I["def"], "src": I["src"], "def_perm": I["def_perm"], "src_perm": I["src_perm"], "engaged": I["engaged"]}
    out[name] = o

v = {}
a, b = out["d1"], out.get("d1b")
parity_ok = d.get("parity", {}).get("match") == 50
stop = a["D40"]["link_frac"] < 0.20 or a["D40"]["moved_all50"] < 3
gain1 = a["D40"]["top1_R_src"] - a["D40"]["top1_R_default"]
d7reg = a["D7"]["top1_inS_default"] - a["D7"]["top1_inS_src"]
ident_ok = all((not X["D40"]["identity"]["def_perm"]) or X["D40"]["identity"]["src_perm"] for X in (a, b) if X)
gain2 = None if b is None else b["D40"]["top1_R_src"] - b["D40"]["top1_R_default"]
v.update(parity_ok=parity_ok, stop_not_engaged=stop, d1_gain=gain1, d7_regression_rows=d7reg, identity_kept=ident_ok, d1b_gain=gain2)
kill = gain1 <= 2 or d7reg >= 2 or (not ident_ok) or (gain2 is not None and gain2 < 0)
pas = gain1 >= 5 and a["D7"]["top1_inS_src"] >= a["D7"]["top1_inS_default"] - 1 and ident_ok and gain2 is not None and gain2 >= 2
v["verdict"] = "VOID (parity)" if not parity_ok else ("STOP did-not-engage" if stop else ("KILL" if kill else ("PASS" if pas else "INCONCLUSIVE")))
v["kill_clauses_hit"] = [n for n, h in (("d1 gain <= +2", gain1 <= 2), ("D7 regression >= 2", d7reg >= 2), ("identity lost", not ident_ok),
                                        ("d1b gain < 0", gain2 is not None and gain2 < 0)) if h]
out["verdict"] = v
json.dump(out, open(P.replace(".json", "_read.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
