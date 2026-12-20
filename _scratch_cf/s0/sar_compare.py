"""SAR EXPLORE compare (Brain(sleep_assembly_replay=K), no prereg): each SAR life against its BANKED test3u baseline.
CPU only, no model.

    python _scratch_cf/s0/sar_compare.py [--sar _scratch_cf/test3u_sar/lives] [--base _scratch_cf/test3u/lives]

Pairs <sar>/_lw7_t3sar_ss{ss}_s{s}.json with <base>/_lw6_t3base_ss{ss}_s{s}.json for seeds 42, 102 x sleep seeds {s, 1}.
Counts are test3u_eval.counts (the intact arm): U = update correct (of 6), R (of 15), E, sibling leaks, refusals on R
rows, identity correct, identity swaps, open intrusions, living re-ask correct, and U per update family. Then the
per-night boost record (life_weekly night info 'assembly_replay': pairs, assemblies, the boosted newer members' first
60 chars, extra replay draws). Nothing here is a verdict: EXPLORE reads the size of the effect.
"""
import argparse
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SEEDS = (42, 102)
SAR, BASE = "_lw7_t3sar_ss{ss}_s{s}", "_lw6_t3base_ss{ss}_s{s}"
COLS = ("U", "R", "E", "sibling", "refusals", "identity", "swaps", "open", "reask_ok")


def _t3():
    spec = importlib.util.spec_from_file_location("_test3u_eval_for_sar", os.path.join(HERE, "test3u_eval.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def boost_lines(life: dict) -> list:
    out = []
    for n in life.get("nights") or []:
        r = n.get("assembly_replay")
        if r is None:
            out.append(f"    night {n.get('night')}: no record (slept={n.get('slept')})")
            continue
        if not r.get("on"):
            out.append(f"    night {r.get('night')}: OFF ({r.get('reason')})")
            continue
        out.append(f"    night {r['night']}: K {r['K']}, episodes {r['n_episodes']}, pairs {r['pairs']}, assemblies "
                   f"{r['assemblies']}, boosted {len(r['boosted'])}, extra replay {r.get('extra_replay')} of "
                   f"{r.get('steps')} steps")
        for b in r["boosted"]:
            out.append(f"      + {b['text']!r}  (z {b['z']}, draws {b.get('draws_off')}->{b.get('draws_on')}"
                       f"{'' if b.get('replayed') else ', silent: not replayed'})")
            out.append(f"        older: {b['partner_text']!r}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sar", default=os.path.join(ROOT, "_scratch_cf/test3u_sar/lives"))
    ap.add_argument("--base", default=os.path.join(ROOT, "_scratch_cf/test3u/lives"))
    a = ap.parse_args()
    T = _t3()
    pool = {c: 0 for c in COLS}
    fam_pool = {}
    n = 0
    for s in SEEDS:
        for ss in (s, 1):
            nm_s, nm_b = SAR.format(s=s, ss=ss), BASE.format(s=s, ss=ss)
            L_s, L_b = _load(os.path.join(a.sar, nm_s + ".json")), _load(os.path.join(a.base, nm_b + ".json"))
            print(f"== s{s} ss{ss}: {nm_s} vs {nm_b}")
            if L_s is None or L_b is None:
                print(f"   missing: {'SAR' if L_s is None else ''} {'baseline' if L_b is None else ''}".rstrip())
                continue
            if L_s.get("split") != "test3u" or L_b.get("split") != "test3u":
                print(f"   WARNING split: sar {L_s.get('split')!r}, base {L_b.get('split')!r}")
            if (L_s.get("brain_kw") or {}).get("sleep_assembly_replay") is None:
                print("   WARNING: sleep_assembly_replay not in the SAR life's brain_kw")
            cs, cb = T.counts(L_s), T.counts(L_b)
            n += 1
            print("   " + " ".join(f"{c:>9}" for c in ("", *COLS)))
            print("   " + " ".join(f"{x:>9}" for x in ("base", *(cb[c] for c in COLS))))
            print("   " + " ".join(f"{x:>9}" for x in ("sar", *(cs[c] for c in COLS))))
            print("   " + " ".join(f"{x:>9}" for x in ("delta", *(f"{cs[c] - cb[c]:+}" for c in COLS))))
            for c in COLS:
                pool[c] += cs[c] - cb[c]
            fams = sorted(set(cb["U_f"]) | set(cs["U_f"]))
            print("   update per family (base -> sar): " + ", ".join(
                f"{f} {cb['U_f'].get(f, 0)}->{cs['U_f'].get(f, 0)}" for f in fams))
            for f in fams:
                fam_pool[f] = fam_pool.get(f, 0) + cs["U_f"].get(f, 0) - cb["U_f"].get(f, 0)
            pa, pb = L_s.get("provenance") or {}, L_b.get("provenance") or {}
            if pa.get("gpu_name") != pb.get("gpu_name"):
                print(f"   NOTE device: sar {pa.get('gpu_name')!r} vs base {pb.get('gpu_name')!r}")
            print("   boost record:")
            print("\n".join(boost_lines(L_s)))
    print(f"\n== pooled delta over {n} paired trunk(s) (sar - base): "
          + ", ".join(f"{c} {pool[c]:+}" for c in COLS))
    print("   update per family: " + ", ".join(f"{f} {v:+}" for f, v in sorted(fam_pool.items())))


if __name__ == "__main__":
    main()
