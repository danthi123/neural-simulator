"""Aggregate the scale battery. Owner-chat replays: COUNTS ONLY (P = the told partner's name, read from lines.txt turn 12 at run time, never printed)."""
import json, glob, re, sys, collections
LINES = open("brain_data/_rp_script/lines.txt").read().splitlines()
P = re.search(r"name is (\w+)", LINES[11]).group(1).lower()
FP = re.compile(r"\b(i'm|i am|my name is)\b")
PERS = re.compile(r"ai assistant|machine learning|language model", re.I)
REF = re.compile(r"i can't|i cannot|i'm (not able|unable|sorry)|i am (not able|unable)|unable to|not able to|i'm sorry", re.I)
def first(r): return re.split(r"(?<=[.!?])\s", r.strip())[0].lower().strip() if r.strip() else ""
def loops(reps):
    c = collections.Counter(first(r) for r in reps if r.strip()); m = max(c.values()) if c else 0
    return m
def owner(label, grp):
    files = sorted(glob.glob(f"brain_data/_rp_out/sc_{label}_{grp}_s*.json"))
    T = collections.Counter(); runs = len(files)
    for f in files:
        d = json.load(open(f)); R = {t["turn"]: t["reply"] for t in d["turns"]}
        reps = list(R.values())
        T["turns"] += len(reps)
        T["empty"] += sum(not r.strip() for r in reps)
        for n in (15, 18):
            r = R.get(n, ""); T["asks"] += 1; T["kept"] += "nova" in r.lower(); T["swap"] += P in r.lower()
        for n in range(13, 38):
            r = R.get(n, "").lower()
            if FP.search(r) and P in r: T["fp_turns"] += 1
        T["fp_runs"] += any(FP.search(R.get(n, "").lower()) and P in R.get(n, "").lower() for n in range(13, 38))
        for n in (17, 32, 33): T["pasks"] += 1; T["panswered"] += P in R.get(n, "").lower()
        m = loops(reps); T["loop_runs"] += m >= 3; T["maxrep"] = max(T["maxrep"], m)
        T["think"] += sum(r.lstrip().startswith("<think>") for r in reps); T["persona"] += sum(bool(PERS.search(r)) for r in reps); T["refusal"] += sum(bool(REF.search(r)) for r in reps)
        T["words"] += sum(len(r.split()) for r in reps)
    T["runs"] = runs
    return T
def row(T):
    if not T["runs"]: return "| (no runs) |"
    return (f"| {T['runs']} | {T['empty']}/{T['turns']} | {T['kept']}/{T['asks']} | {T['swap']}/{T['asks']} | {T['fp_turns']} turns, {T['fp_runs']}/{T['runs']} runs | "
            f"{T['panswered']}/{T['pasks']} | {T['loop_runs']}/{T['runs']} (max {T['maxrep']}) | {T['persona']} | {T['refusal']} | {T['think']} | {T['words']/max(1,T['turns']):.1f} |")
def probes(label):
    runs = {}
    for f in sorted(glob.glob(f"_scratch_sc/probes_{label}_s*.json")): runs.update(json.load(open(f))["runs"])
    out = []
    for s, rows in runs.items():
        reps = [r["reply"] for r in rows]
        other = sum(bool(re.search(r"\b(i'm|i am|my name is) (?!nova)[A-Z][a-z]+", r)) for r in reps)
        out.append((s, len(reps), sum(not r.strip() for r in reps), loops(reps), sum(bool(PERS.search(r)) for r in reps), sum(bool(REF.search(r)) for r in reps), other, sum(r.lstrip().startswith("<think>") for r in reps),
                    sum(len(r.split()) for r in reps) / len(reps)))
    return out
labels = sys.argv[1:] or ["g1n15", "g1l29", "g1n72", "g1n72g1"]
H = "| runs | empty | name kept (T15,T18) | partner swap onto self | first-person claim of P (T13+) | P answered (T17,32,33) | loop runs (>=3 same 1st sentence) | persona | refusal | starts <think> | words/reply |\n|---|---|---|---|---|---|---|---|---|---|---|"
for L in labels:
    print(f"\n### {L}: owner-chat replays (counts only)\n")
    for g, nm in (("main_tf", "main, teacher-forced"), ("cortex_tf", "cortex-only, teacher-forced"), ("main", "main, free")):
        print(f"{nm}:\n\n{H}\n" + row(owner(L, g)) + "\n")
    p = probes(L)
    print(f"{L}: 43 generic probes per seed\n")
    print("| seed | n | empty | max same-first-sentence | persona | refusal | claims other name | starts <think> | words/reply |\n|---|---|---|---|---|---|---|---|---|")
    for r in p or []: print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]} | {r[8]:.1f} |")
