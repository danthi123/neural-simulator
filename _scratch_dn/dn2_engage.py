"""Dream nights v2 mechanical engagement (design section 8 VALID E1-E7, report-only E2/E3, the hand-read pointer), read BEFORE any
reply is judged. Reads the DV run JSONs (_scratch_dn/res/DV_*.json) and the trunks' dream_night<N>.json records.
usage (worktree root): python3 _scratch_dn/dn2_engage.py [--pattern '_scratch_dn/res/DV_L-dev-0[345]_s42.json'] > _scratch_dn/engage.out"""
import argparse, glob, json, os, socket


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="_scratch_dn/res/DV_L-dev-0[345]_s42.json")
    a = ap.parse_args()
    print("host", socket.gethostname())
    ok_all = True
    for f in sorted(glob.glob(a.pattern)):
        d = json.load(open(f))
        nights = [n for n in d["nights"] if n.get("dream_nights")]
        sess = {x["day"] for x in d["lived"] if x["rows"]}
        print(f"\n== {os.path.basename(f)}  dream_nights={d.get('dream_nights')}  nights with a record {len(nights)}/{len(d['nights'])}")
        e1 = e4 = True
        n1 = None
        prev = 0
        fires = 0
        for n in d["nights"]:
            r = n.get("dream_nights")
            if r is None:
                if n["day"] in sess:
                    e1 = False
                    print(f"  day {n['day']}: NO dream record on a session night")
                continue
            per = r.get("g1", {}).get("per_telling", [])
            grow = r["bank_after"] > prev
            if n["day"] in sess and (not grow or any(p["made"] == 0 for p in per)):
                e1 = False
            prev = r["bank_after"]
            n1 = r["night1_norm"]
            ratio = r["norm"] / n1 if n1 else None
            kl = (n.get("night_log") or {}).get("heldout_kl")
            fires = r["cap_fires"]
            if ratio is not None and not (0.67 <= ratio <= 1.5):
                e4 = False
            if kl is not None and kl > 0.60:
                e4 = False
            print(f"  night {r['night']:2d} day {n['day']:2d}: tellings {r.get('context', {}).get('n_new_tellings')} "
                  f"added {r['added']} bank {r['bank_after']} del_sup {r['deleted_superseded']} capdrop {r['dropped_cap']} "
                  f"uncued {r.get('g1', {}).get('uncued_share')} klTF {r['kl_tf_mean']} norm {r['norm']:.1f} "
                  f"(x{ratio if ratio is None else round(ratio, 3)}) cap {r['cap_fired']} heldoutKL {kl} roles {r['role_scan']} "
                  f"s {r['seconds'].get('total')}")
        if fires > 2:
            e4 = False
        e5 = [(cp, rec.get("e5")) for cp, rec in d["cp"].items()]
        e5_ok = all(x is not None and x["identical"] and not x["bank_reads_awake_max"] for _, x in e5)
        awake = [r.get("dream_nights", {}).get("bank_reads_awake") for rec in d["cp"].values()
                 for arm in rec.get("uu", {}).values() for r in arm["rows"]]
        e5_ok = e5_ok and all(x == 0 for x in awake if x is not None)
        e6 = d.get("dream_nights") == "rebuild" and "reader_path" in d["brain_kw"]
        print(f"  E1 {e1}  E4 {e4} (cap fires {fires})  E5 {e5_ok} {e5}  E6 {e6} (reader merge line: check the log)")
        ok_all = ok_all and e1 and e4 and e5_ok and e6
    print("\nVALID (E1, E4, E5, E6 mechanical; E7 needs the update-probe read):", ok_all)


if __name__ == "__main__":
    main()
