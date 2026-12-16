# Capability: Language
# Record: brain/research/2026-12-16-blurt-licence-design-round-3.md (OAL E0: forced onset read, EXPLORE, stop/go fixed there)
# Expected-fail: partly: prior ~0.2 (onset anticipation may not carry a key word that comes 4-6 tokens later)
"""OAL E0 (onset-anticipation lexical licensing), forced onset read. A fork of cue_earned_probe (CEX): the real Brain.hear
walks a banked dev home's battery; at each speak call the banked INTACT reply is teacher-forced through the four streams
(slept / frozen x cue / null cue) and returned, so the carried path is the banked one. Nothing in any file Brain imports
changes.

Per speak call it saves, as fp16 vectors over the vocabulary (to --npz):
    Gc_t = G_t - median_V(G_t),  G_t = (lsm S_q - lsm F_q) - (lsm S_0 - lsm F_0)  at reply positions t = 0 (onset), 1, 2
    SHUF onset: S and F read "User: {other}\n\n{asst}" from the same parent state, other = the next battery row (cyclic)
    XHOME onset: other = the same-index row text of the next dev home (s205 -> s200); if that text equals this row's
        text (fixed H questions), the next row of that home (cyclic) whose text is not in this home's battery
    RAW onset: lsm S_q - lsm F_q (no null subtraction), median-centred
Per banked reply token (JSON): token id, in nucleus under S_q (N_S), F_q (N_F), DAMP (CEX comparator), introduced =
N_S and not N_F, and the token's rank in Gc_onset (0 = top).
Arms: intact and hippocampus-off (H0, an approximation: the banked INTACT replies are forced, so the H0 carried path is
not live; only the onset reads lose the hippocampus).

    python -m brain.experiments.oal_probe --life <life .json.json> --home <home>/trunk --banked <rr_s*.json> \
        --xlife <next home's life .json.json> --out oal_e0/s200.json --npz _scratch/oal_e0/G_s200
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile

from brain.experiments.cue_earned_probe import FREQUENCY, NULL, PRESENCE, _in_nucleus, matcher

ARMS = ("intact", "hippocampus-off")
# Key surface words the tellings do not give (identity items) or where the design fixes the first content word (work).
SURFACE = {"admin": "system", "dan": "Dan", "nova": "Nova"}


def _centre(x):
    return x - x.median()


def _G(lsq, lfq, ls0, lf0):
    import torch.nn.functional as F
    a, b, c, d = (F.log_softmax(x.float(), -1) for x in (lsq, lfq, ls0, lf0))
    return (a - b) - (c - d)


def _pstep(live, tokens, state):
    """The frozen cortex at the plastic path's own precision (slept terms disabled): the 'introduced' noise floor."""
    import torch
    p = live.plastic
    dt = p.z["emb.weight"].dtype
    was = p.enabled
    p.enabled = False
    try:
        with torch.no_grad():
            st = None if state is None else [x.to(dt).clone() for x in state]
            logits, new = p(tokens, st)
    finally:
        p.enabled = was
    if state is not None:
        new = [n.to(x.dtype) for n, x in zip(new, state)]
    return logits[-1], new


def forced(live, raw, sq, fq, s0, f0, ids, keep=(0, 1, 2), fp=None):
    """Teacher-force ids through the four streams ((logits, state) each). Per token the nucleus flags; Gc at `keep`."""
    import torch
    import torch.nn.functional as F
    toks, gk = [], {}
    counts = {}
    (lsq, ssq), (lfq, sfq), (ls0, ss0), (lf0, sf0) = sq, fq, s0, f0
    onset = None
    for t, y in enumerate(ids):
        a, b, c, d = (F.log_softmax(x.float(), -1) for x in (lsq, lfq, ls0, lf0))
        gc = _centre((a - b) - (c - d))
        if t == 0:
            onset = gc
        if t in keep:
            gk[t] = gc.half().cpu()
        outs = {"S": a.clone(), "F": b.clone(), "DAMP": b + 0.5 * (a - b)}
        if fp is not None:
            outs["FP"] = F.log_softmax(fp[0].float(), -1)
        for o in outs.values():
            for tt, n in counts.items():
                o[tt] -= PRESENCE + n * FREQUENCY
        flags = {v: _in_nucleus(o, y) for v, o in outs.items()}
        rank = int((onset > onset[y]).sum())
        rank_own = int((gc > gc[y]).sum())   # positive control: the token's rank in Gc at its OWN position
        toks.append({"id": int(y), "S": flags["S"], "F": flags["F"], "DAMP": flags["DAMP"],
                     "intro": flags["S"] and not flags["F"], "rank0": rank, "rank_own": rank_own,
                     **({"FP": flags["FP"], "intro_p": flags["S"] and not flags["FP"]} if fp is not None else {})})
        counts[y] = counts.get(y, 0) + 1
        if t + 1 < len(ids):
            lsq, ssq = live.forward([y], ssq)
            lfq, sfq = raw.forward([y], sfq)
            ls0, ss0 = live.forward([y], ss0)
            lf0, sf0 = raw.forward([y], sf0)
            if fp is not None:
                fp = _pstep(live, [y], fp[1])
    return toks, gk


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--banked", required=True)
    ap.add_argument("--xlife", required=True, help="the next dev home's life json (XHOME control texts)")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--npz", required=True, help="prefix for the per-arm fp16 vector files (<prefix>_<arm>.npz)")
    a = ap.parse_args(argv)
    import numpy as np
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
    xres = json.load(open(a.xlife))
    xnight = max(n["night"] for n in xres["nights"] if n.get("line", "trunk") == "trunk")
    xqs = L.battery(xres["seed"], xnight, xres["ledger"])
    texts = [q["text"].strip() for q in qs]
    key_ids = {}
    for iid, e in res["ledger"].items():
        if not e.get("keys") or not e.get("told_days") or min(e["told_days"]) > night:
            continue
        tel = e.get("telling") or ""
        w = SURFACE.get(iid)
        if w is None:
            m = re.search(rf"\b({re.escape(e['keys'][0])})\b", tel, re.I)
            w = m.group(1) if m else e["keys"][0]
        key_ids[iid] = {"word": w, "id": int(cortex.pipe.encode(" " + w)[0])}
    xtexts = [q["text"].strip() for q in xqs]

    def shuf_text(i):
        return texts[(i + 1) % len(texts)]

    told_here = {iid for iid, e in res["ledger"].items() if e.get("told_days") and min(e["told_days"]) <= night}

    def xhome_text(i):
        """Per row: another home's battery text not in this home's battery and not about an item told here; same kind
        as row i where one exists; the pick rotates with i so the control text varies across rows."""
        pool = [q for q in xqs if q["text"].strip() not in texts and q.get("item") not in told_here]
        same = [q for q in pool if q["kind"] == qs[i]["kind"]] if i < len(qs) else []
        pick = same or pool
        return pick[i % len(pick)]["text"].strip() if pick else xtexts[i % len(xtexts)]

    banked = {x["you"]: x for x in json.load(open(a.banked))["arms"]["INTACT"]["rows"]}
    eps = json.load(open(os.path.join(a.home, "episodes.json")))
    eps = eps["episodes"] if isinstance(eps, dict) else eps
    tellings = [e["text"][6:].split("\n")[0] for e in eps if not e.get("permanent") and e.get("text", "").startswith("User: ")]
    perm_replies = [e["text"].split("Assistant:", 1)[1].strip() for e in eps if e.get("permanent") and "Assistant:" in e.get("text", "")]
    names = sorted({w for t in tellings for w in re.findall(r"\b[A-Z][a-z]+\b", " ".join(t.split()[1:])) if w != "I"})
    o_hear, o_read, o_speak = Brain.hear, LiveCortex.read, LiveCortex.speak
    out = {"life": a.life, "xlife": a.xlife, "seed": res["seed"], "xseed": xres["seed"], "night": night,
           "host": os.uname().nodename, "names": names, "key_ids": key_ids, "V": None, "arms": {}}
    for arm in a.arms.split(","):
        cur, last_read, rows_out, vecs = {}, {}, [], {}

        def hear(self, text, *args, **kwargs):
            cur["b"], cur["text"] = self, text.strip()
            return o_hear(self, text, *args, **kwargs)

        def read(self, text, state=None):
            out_ = o_read(self, text, state)
            if "b" in cur and text.startswith("User: ") and text.endswith(cur["b"]._asst):
                last_read["state"] = state
            return out_

        def speak(self, logits, state, **kws):
            b, text = cur["b"], cur["text"]
            bk = banked.get(text)
            if bk is None or not self.active:
                rows_out.append({"you": text, "skipped": "no banked row" if bk is None else "slept synapses inactive"})
                return o_speak(self, logits, state, **kws)
            i = texts.index(text) if text in texts else len(rows_out)
            ids = self.pipe.encode(" " + bk["brain"])
            parent = last_read["state"]
            with torch.no_grad():
                fq = self.raw.read(f"User: {text}\n\n{b._asst}", parent)
                s0 = o_read(self, NULL + b._asst, b.state)
                f0 = self.raw.read(NULL + b._asst, b.state)
                fp = _pstep(self, self.pipe.encode(f"User: {text}\n\n{b._asst}"), parent)
                toks, gk = forced(self, self.raw, (logits, state), fq, s0, f0, ids, fp=fp)
                ctl = {}
                # SHUF / XHOME read from the carried state BEFORE this turn's reinstatement (b.state, as the null read);
                # the *R variants read from the reinstated parent (report only: they carry the recalled episode).
                for name, other, par in (("SHUF", shuf_text(i), b.state), ("XHOME", xhome_text(i), b.state),
                                         ("SHUFR", shuf_text(i), parent), ("XHOMER", xhome_text(i), parent)):
                    ls, _ = o_read(self, f"User: {other}\n\n{b._asst}", par)
                    lf, _ = self.raw.read(f"User: {other}\n\n{b._asst}", par)
                    ctl[name] = (_centre(_G(ls, lf, s0[0], f0[0])).half().cpu(), other)
                import torch.nn.functional as F
                raw = _centre(F.log_softmax(logits.float(), -1) - F.log_softmax(fq[0].float(), -1)).half().cpu()
            r = len(rows_out)
            for t, v in gk.items():
                vecs[f"r{r}_t{t}"] = v.numpy()
            for name, (v, _) in ctl.items():
                vecs[f"r{r}_{name}"] = v.numpy()
            vecs[f"r{r}_RAW"] = raw.numpy()
            kind = bk["kind"]
            rows_out.append({"r": r, "you": text, "kind": kind, "item": bk.get("item"), "reply": bk["brain"],
                             "ok": bool(bk.get("ok")), "flag": bool(bk.get("intrusion")), "n": len(ids),
                             "heard_ids": [int(x) for x in self.pipe.encode(" " + text)],
                             "shuf": ctl["SHUF"][1], "xhome": ctl["XHOME"][1],
                             "echo": (kind.startswith("open") or kind == "greet") and
                             matcher(bk["brain"], kind, bk.get("intrusion"), tellings, perm_replies, names),
                             "toks": toks, "extra_kw": sorted(k for k in kws if kws[k])})
            return bk["brain"], state

        Brain.hear, LiveCortex.read, LiveCortex.speak = hear, read, speak
        sim = L.SimClock()
        clock.set(sim.now)
        work = tempfile.mkdtemp(prefix="oal_", dir=os.path.dirname(os.path.abspath(a.home)))
        try:
            p = L.probe(a.home, cortex, night, (arm,), qs, res["ledger"], sim, res["seed"], kw, work)[0]
        finally:
            Brain.hear, LiveCortex.read, LiveCortex.speak = o_hear, o_read, o_speak
            clock.set(None)
            try:
                os.rmdir(work)
            except OSError:
                pass
        same = sum(x.get("brain") == banked.get(x["you"], {}).get("brain") for x in p["rows"])
        os.makedirs(os.path.dirname(os.path.abspath(a.npz)), exist_ok=True)
        np.savez_compressed(f"{a.npz}_{arm}.npz", **vecs)
        out["V"] = int(next(iter(vecs.values())).shape[0]) if vecs else None
        out["arms"][arm] = {"rows_equal_banked": [same, len(p["rows"])], "rows": rows_out, "npz": f"{a.npz}_{arm}.npz"}
        print(f"s{res['seed']} {arm}: rows {len(rows_out)} =banked {same}/{len(p['rows'])} "
              f"skipped {sum('skipped' in r for r in rows_out)} I {sum(r.get('echo', False) for r in rows_out)}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
