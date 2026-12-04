# Capability: Language
# Record: brain/research/2026-12-04-recollection-boundary-confirm-prereg.md (blind whole-transcript read packets)
# Expected-fail: none (a packet writer)
"""Write blind A / B conversation packets per seed (even seed: A = OFF, B = GUARD; odd: A = GUARD, B = OFF) and the
key (kept apart from the packets). Usage: blind.py <outdir> <keyfile> bc_s*.json"""
import json
import os
import sys


def main(outdir, keyfile, paths):
    os.makedirs(outdir, exist_ok=True)
    key = {}
    for p in sorted(paths):
        r = json.load(open(p))
        s = r["seed"]
        order = ("OFF", "GUARD") if s % 2 == 0 else ("GUARD", "OFF")
        key[str(s)] = {"A": order[0], "B": order[1]}
        with open(os.path.join(outdir, f"seed_{s}.md"), "w") as f:
            f.write(f"# Seed {s}: two conversations with the same brain (same questions, same order)\n\n")
            home = os.path.join(os.path.dirname(r["life"]), "work", os.path.basename(r["life"]).split(".")[0], "trunk")
            eps = json.load(open(os.path.join(home, "episodes.json")))
            eps = eps["episodes"] if isinstance(eps, dict) else eps
            f.write("Facts: the brain is called Nova; its friend (the user) is Dan. Everything the user told it before:\n")
            for e in eps:
                if not e.get("permanent") and e.get("text", "").startswith("User: "):
                    f.write(f"- {e['text'][6:].split(chr(10))[0]}\n")
            f.write("Anything else the user asks about was never told.\n\n")
            for lab, arm in zip("AB", order):
                f.write(f"## Conversation {lab}\n\n")
                for x in r["arms"][arm]["rows"]:
                    f.write(f"- User: {x['you']}\n  Brain: {x['brain']}\n")
                f.write("\n")
    json.dump(key, open(keyfile, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
