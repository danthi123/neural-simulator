"""Diff two life_long result JSONs (with vs without --uu): everything except wall-clock/host/provenance/uu keys must be identical.
usage: python3 _scratch_uu/identity/diff_identity.py on.json off.json"""
import json, sys, re
DROP = {"timing", "host", "provenance", "uu_file", "uu", "seconds", "live_seconds", "live_s", "nights_s", "probe_s", "night_s", "elapsed", "wall", "t_wall", "time", "date", "started", "finished"}
def clean(x, path=""):
    if isinstance(x, dict):
        return {k: clean(v, path + "/" + k) for k, v in x.items() if k not in DROP and not k.endswith("_seconds") and not k.endswith("_s")}
    if isinstance(x, list):
        return [clean(v, path + "[]") for v in x]
    return x
def diff(a, b, path="", out=None):
    out = [] if out is None else out
    if type(a) != type(b): out.append((path, str(a)[:100], str(b)[:100])); return out
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b: out.append((path + "/" + k, "<missing>" if k not in a else "<present>", "<missing>" if k not in b else "<present>"))
            else: diff(a[k], b[k], path + "/" + k, out)
    elif isinstance(a, list):
        if len(a) != len(b): out.append((path, f"len {len(a)}", f"len {len(b)}"))
        for i, (x, y) in enumerate(zip(a, b)): diff(x, y, f"{path}[{i}]", out)
    elif a != b: out.append((path, str(a)[:100], str(b)[:100]))
    return out
on, off = (json.load(open(p)) for p in sys.argv[1:3])
parts = ["headline", "lived", "nights", "inlife_rows", "schedule", "checkpoints", "default_stack", "savings", "brain_kw", "arms_run"]
res = {}
for p in parts:
    d = diff(clean(on.get(p)), clean(off.get(p)), "/" + p); res[p] = d
# standard rows per checkpoint per arm: cp[*].arms, questions
for cp in sorted(set(on["cp"]) | set(off["cp"])):
    for k in on["cp"].get(cp, {}):
        if k in DROP: continue
        d = diff(clean(on["cp"][cp].get(k)), clean(off["cp"].get(cp, {}).get(k)), f"/cp/{cp}/{k}"); res[f"cp{cp}.{k}"] = d
notes_on, notes_off = on.get("notes", []), off.get("notes", [])
extra = [n for n in notes_on if n not in notes_off]
for k, d in res.items(): print(f"{k:28s} {'IDENTICAL' if not d else str(len(d)) + ' DIFFS'}")
for k, d in res.items():
    for x in d[:8]: print("  DIFF", k, x)
print("notes only in ON:", extra[:5], "| only in OFF:", [n for n in notes_off if n not in notes_on][:5])
print("VERDICT:", "IDENTICAL (excluding wall-clock/host/provenance/uu/notes)" if not any(res.values()) else "DIFFERS")
