# Capability: Language
# Record: brain/research/2026-12-04-cue-earned-expression-prereg.md (Step 0, pre-stated LEAD-0 / KILL-0 / VOID)
# Expected-fail: partly: a self/other tag is MISSING (PREREQUISITES.md); report-only, no switch, no default
"""Cue-earned expression (CEX), Step 0: the real Brain.hear walks a banked home's battery; at each speak call the banked INTACT
reply is teacher-forced through four streams (slept / frozen x cue / null cue) and returned, so the carried path is the banked
one. Per token: nucleus membership (top_p 0.3 after the presence / frequency penalties) under S_q (today), CEX, CUE0, DAMP.

    python -m brain.experiments.cue_earned_probe --life <life .json.json> --home <home>/trunk --banked <rr_s*.json> --out f.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile

TOP_P, PRESENCE, FREQUENCY = 0.3, 0.4, 0.4
NULL = "User: \n\n"


def _norm(t):
    return re.sub(r"[^a-z0-9' ]", "", t.lower()).strip()


def matcher(reply, kind, flag, tellings, perm_replies, names):
    """The frozen echo matcher of the prereg (open-* and greet rows)."""
    if flag:
        return True
    r = reply.strip()
    m = re.match(r"^(\S+(?:\s+\S+){0,2}),\s*(.*)$", r)
    cands = {_norm(r)} | ({_norm(m.group(2))} if m else set())
    if cands & ({_norm(t) for t in tellings} | {_norm(t) for t in perm_replies}):
        return True
    return kind == "open-story" and any(re.search(rf"\b{re.escape(n)}\b", reply) for n in names)


def _in_nucleus(logits, y):
    import torch
    p = torch.softmax(logits.float(), -1)
    sp, _ = torch.sort(p, descending=True)
    cut = float(sp[int(torch.argmax((torch.cumsum(sp, 0) >= TOP_P).int()))])
    return bool(float(p[y]) >= cut)


def forced(live, raw, sq, fq, s0, f0, ids):
    """Teacher-force ids through the four streams ((logits, state) each). Per variant: tokens inside the nucleus."""
    import torch
    import torch.nn.functional as F
    res = {v: [] for v in ("SQ", "CEX", "CUE0", "DAMP")}
    kappa, kap_trace, inter = 0.0, [], []
    counts = {}
    (lsq, ssq), (lfq, sfq), (ls0, ss0), (lf0, sf0) = sq, fq, s0, f0
    for y in ids:
        a, b, c, d = (F.log_softmax(x.float(), -1) for x in (lsq, lfq, ls0, lf0))
        L0, Lq = c - d, a - b
        outs = {"SQ": a.clone(), "CEX": a - (1 - kappa) * L0, "CUE0": a - L0, "DAMP": b + 0.5 * Lq}
        p_out = torch.softmax(outs["CEX"], -1)
        pi = min(max(1.0 - float(torch.exp(b[y])) / max(float(p_out[y]), 1e-30), 0.0), 1.0)
        inter.append(float((Lq - L0)[y]))
        for v, o in outs.items():
            for t, n in counts.items():
                o[t] -= PRESENCE + n * FREQUENCY
            res[v].append(_in_nucleus(o, y))
        kap_trace.append(round(kappa, 3))
        kappa = max(kappa, pi)
        counts[y] = counts.get(y, 0) + 1
        lsq, ssq = live.forward([y], ssq)
        lfq, sfq = raw.forward([y], sfq)
        ls0, ss0 = live.forward([y], ss0)
        lf0, sf0 = raw.forward([y], sf0)
    return res, kap_trace, inter


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--banked", required=True)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    from brain import clock
    from brain.brain import Brain, LiveCortex
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life as L
    res = json.load(open(a.life))
    L.use_split(res.get("split", "dev"))
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    qs = L.battery(res["seed"], night, res["ledger"])
    banked = {x["you"]: x for x in json.load(open(a.banked))["arms"]["INTACT"]["rows"]}
    eps = json.load(open(os.path.join(a.home, "episodes.json")))
    eps = eps["episodes"] if isinstance(eps, dict) else eps
    tellings = [e["text"][6:].split("\n")[0] for e in eps if not e.get("permanent") and e.get("text", "").startswith("User: ")]
    perm_replies = [e["text"].split("Assistant:", 1)[1].strip() for e in eps if e.get("permanent") and "Assistant:" in e.get("text", "")]
    names = sorted({w for t in tellings for w in re.findall(r"\b[A-Z][a-z]+\b", " ".join(t.split()[1:])) if w != "I"})
    cur, last_read, rows_out = {}, {}, []
    o_hear, o_read, o_speak = Brain.hear, LiveCortex.read, LiveCortex.speak

    def hear(self, text, *args, **kwargs):
        cur["b"], cur["text"] = self, text.strip()
        return o_hear(self, text, *args, **kwargs)

    def read(self, text, state=None):
        out = o_read(self, text, state)
        if "b" in cur and text.startswith("User: ") and text.endswith(cur["b"]._asst):
            last_read["state"] = state
        return out

    def speak(self, logits, state, **kws):
        b, text = cur["b"], cur["text"]
        bk = banked.get(text)
        if bk is None or not self.active:
            rows_out.append({"you": text, "skipped": "no banked row" if bk is None else "slept synapses inactive"})
            return o_speak(self, logits, state, **kws)
        ids = self.pipe.encode(" " + bk["brain"])
        with torch.no_grad():
            fq = self.raw.read(f"User: {text}\n\n{b._asst}", last_read["state"])
            s0 = o_read(self, NULL + b._asst, b.state)
            f0 = self.raw.read(NULL + b._asst, b.state)
            r, kt, inter = forced(self, self.raw, (logits, state), fq, s0, f0, ids)
        kind = bk["kind"]
        rows_out.append({"you": text, "kind": kind, "item": bk.get("item"), "reply": bk["brain"], "ok": bool(bk.get("ok")),
                         "flag": bool(bk.get("intrusion")), "n": len(ids),
                         "echo": (kind.startswith("open") or kind == "greet") and
                         matcher(bk["brain"], kind, bk.get("intrusion"), tellings, perm_replies, names),
                         "dan": "dan, my friend" in bk["brain"].lower() and (kind.startswith("open") or kind == "greet"),
                         "in": {v: sum(x) for v, x in r.items()}, "all_in": {v: all(x) for v, x in r.items()},
                         "kappa": kt, "inter": [round(x, 3) for x in inter], "extra_kw": sorted(k for k in kws if kws[k])})
        return bk["brain"], state

    Brain.hear, LiveCortex.read, LiveCortex.speak = hear, read, speak
    sim = L.SimClock()
    clock.set(sim.now)
    work = tempfile.mkdtemp(prefix="cex_", dir=os.path.dirname(os.path.abspath(a.home)))
    try:
        p = L.probe(a.home, cortex, night, ("intact",), qs, res["ledger"], sim, res["seed"], kw, work)[0]
    finally:
        Brain.hear, LiveCortex.read, LiveCortex.speak = o_hear, o_read, o_speak
        clock.set(None)
    same = sum(x.get("brain") == banked.get(x["you"], {}).get("brain") for x in p["rows"])
    out = {"life": a.life, "seed": res["seed"], "night": night, "host": os.uname().nodename, "names": names,
           "rows_equal_banked": [same, len(p["rows"])], "rows": rows_out}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    tok = sum(r.get("n", 0) for r in rows_out)
    print(f"s{res['seed']} rows {len(rows_out)} =banked {same}/{len(p['rows'])} SQ-in {sum(r['in']['SQ'] for r in rows_out if 'in' in r)}/{tok} "
          f"I {sum(r.get('echo', False) for r in rows_out)} R {sum(r.get('ok', False) and r.get('kind') in ('H', 'rotating') for r in rows_out)}",
          flush=True)


if __name__ == "__main__":
    main()
