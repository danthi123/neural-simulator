import json, sys
def load(p):
    d = json.loads(open(p).read()[4:])
    d["reply_text"] = [r[0] for r in d["replies"]]
    d["chosen"] = [(r[1].get("recall_choice") or {}).get("chosen") for r in d["replies"]]
    d["z"] = [(r[1].get("recall_choice") or {}).get("z") for r in d["replies"]]
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
ok = all(a[k] == b[k] for k in ("stats", "episodes", "adapters", "reply_text", "chosen", "z", "files"))
print("IDENTICAL" if ok else "DIFFERENT", {k: a[k] == b[k] for k in ("stats", "episodes", "adapters", "reply_text", "chosen", "z", "files")})
