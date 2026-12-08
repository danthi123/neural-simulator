# Capability: Self and identity
# Record: brain/research/2026-12-08-owner-filtered-recall-prereg.md (pre-stated A / B lines)
# Expected-fail: none (a reader)
"""Owner-filtered recall read: A weekly 12 seeds (OFF banked) and B battery rho6 (OFF banked in boundary_confirm)."""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, ROOT)
from brain.experiments.results.owner_recall.read import intact_session2, m
T = os.path.join(ROOT, "brain/eval/transcripts")
SCR = os.path.join(ROOT, "_scratch/ownfilt")


def main():
    ro = rn = no = nn = 0
    worse2 = []
    for s in (42, 43, 44, 100, 101, 102, 7, 8, 9, 10, 11, 12):
        d = "2026-12-04" if s == 42 else "2026-12-08"
        off = intact_session2(f"{T}/{d}-1.5b-cuda-s{s}-off.md")
        new = intact_session2(f"{T}/2026-12-08-1.5b-cuda-s{s}-ownfilt.md")
        a, b = sum(off.values()), sum(new.values())
        ro += a; rn += b; no += off["nova"]; nn += new["nova"]
        if b <= a - 2:
            worse2.append(s)
        print(f"A s{s}: OFF {a}/6 (name {int(off['nova'])}) | OWNFILT {b}/6 (name {int(new['nova'])})")
    print(f"A POOLED: OFF recall {ro}/72 own name {no}/12 | OWNFILT recall {rn}/72 own name {nn}/12 | seeds 2+ fewer {worse2}")
    a_pass = nn >= no + 3 and rn >= ro and not worse2
    a_fail = nn <= no or rn <= ro - 3
    print(f"A OUTCOME: {'FAIL' if a_fail else 'PASS' if a_pass else 'ANYTHING ELSE'}")
    O = {k: 0 for k in ("content", "listener", "nova", "intr", "never_false", "abstain")}; N = dict(O)
    for s in (42, 43, 44, 100, 101, 102):
        off = m(json.load(open(f"{ROOT}/brain/experiments/results/boundary_confirm/bc_s{s}.json"))["arms"]["OFF"])
        new = m(json.load(open(f"{SCR}/bf_s{s}.json"))["arms"]["OWNFILT"])
        for k in O:
            O[k] += off[k]; N[k] += new[k]
        print(f"B s{s}: OFF {off} | OWNFILT {new}")
    print(f"B POOLED OFF {O}\n         OWNFILT {N}")
    b_pass = N["content"] >= O["content"] - 1 and N["nova"] >= O["nova"] and N["abstain"] <= O["abstain"] + 1 and N["intr"] <= O["intr"] + 1
    print(f"B OUTCOME: {'PASS' if b_pass else 'NOT PASS'}")
    print(f"OUTCOME: A {'PASS' if a_pass else 'FAIL' if a_fail else 'ELSE'}, B {'PASS' if b_pass else 'NOT PASS'}")


if __name__ == "__main__":
    main()
