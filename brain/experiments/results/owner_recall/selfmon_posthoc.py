# Capability: Self and identity
# Record: brain/research/2026-12-08-owner-matched-recall-prereg.md (POST-HOC, labelled: self-monitoring gate estimate)
# Expected-fail: none (a post-hoc splice; ignores downstream effects)
"""Self-monitoring gate, post hoc: keep today's (OFF) reply unless the question is user-owned (o(q) < 0) and the slept draft
claims the fact as the brain's own (o(q + draft) > 0); then take the OWNER (boundary) reply. Battery (rho6 six seeds) and
weekly (session 2 intact, six recall questions)."""
import glob, json, re, sys
sys.path.insert(0, ".")
import torch
from brain.cortex import Cortex, resolve_model
from brain.recollection import owner_score
from brain.eval import life as L
from brain.experiments.frame_op_fetch import score
cx = Cortex(model_path=resolve_model("1.5b"), device="cuda")
o = lambda t: float(owner_score(cx, t))
R = "brain/experiments/results"
tot = {"OFF": [0, 0, 0], "OWNER": [0, 0, 0], "GATE": [0, 0, 0]}; gated = 0
for p in sorted(glob.glob(f"{R}/boundary_confirm/bc_s*.json")):
    off = json.load(open(p)); s = off["seed"]
    own = json.load(open(f"{R}/owner_recall/bo_s{s}.json"))
    res = json.load(open(off["life"])); L.use_split(res.get("split", "dev"))
    O = off["arms"]["OFF"]["rows"]; W = {x["you"]: x for x in own["arms"]["OWNER"]["rows"]}
    G = []
    for x in O:
        q = x["you"]
        use = q.endswith("?") and o(f"User: {q}") < 0 and o(f"User: {q}\n\nAssistant: {x['brain']}") > 0
        gated += use
        G.append(W[q] if use else x)
    for k, rows in (("OFF", O), ("OWNER", list(W.values())), ("GATE", G)):
        sc = score(rows, res["ledger"])
        tot[k][0] += sc["content"]["content"]; tot[k][1] += sc["listener_told"]
        tot[k][2] += sum(bool(r.get("ok")) for r in rows if r.get("item") == "nova")
print("BATTERY [content, listener, own name] ", tot, "gated turns", gated)
def wk(path):
    t = open(path).read(); t = t[t.index("## intact"):t.index("## lesion")]
    return re.findall(r"\*\*you:\*\* (.*?)\n\s+\*\*brain:\*\* (.*?)( ✅| ❌)?(?: _\(|\n|$)", t)
W_ = {"OFF": 0, "OWNER": 0, "GATE": 0}; nm = {"OFF": 0, "OWNER": 0, "GATE": 0}; wg = 0
for s in (42, 43, 44, 100, 101, 102):
    d = "2026-12-04" if s == 42 else "2026-12-08"
    off = wk(f"brain/eval/transcripts/{d}-1.5b-cuda-s{s}-off.md"); own = {q: (b, m) for q, b, m in wk(f"brain/eval/transcripts/2026-12-08-1.5b-cuda-s{s}-owner.md")}
    for q, b, m in off:
        if not m: continue
        mo = own[q][1]
        use = o(f"User: {q}") < 0 and o(f"User: {q}\n\nAssistant: {b}") > 0
        wg += use
        for k, mk in (("OFF", m), ("OWNER", mo), ("GATE", mo if use else m)):
            W_[k] += mk.strip() == "✅"
            if q == "What's your name?": nm[k] += mk.strip() == "✅"
print("WEEKLY recall /36", W_, "own name /6", nm, "gated turns", wg)
