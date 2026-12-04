# Capability: Episodic recall
# Record: brain/research/2026-12-03-rvt-amendment-and-prereg.md
# Expected-fail: likely: a self/other tag is MISSING (PREREQUISITES.md) and the listener voice may sit in the adapters and
#   the cortex's question-answer prior, not in the reinstated trace; an oracle-routed test of a target only (no operator,
#   no switch, no default; report-only, consumes no perspective lever).
"""RVT Stage A: oracle-routed own-answer targets. The life's own night-N battery (life.probe) on a finished life's trunk
home, with the hippocampus forced to fetch each H / rotating question's item and reinstate, at gain 0.5, either the
item's source episode (F05, as brain/experiments/oracle_fetch.py) or Y, the delta of the brain's OWN answer to its own
question about the telling (OY), or a mismatched item's Y (SHAM). A0 arms run the battery consolidated-off.

Y (built once per item before the arms, FROZEN cortex = raw_cortex, adapters off, from the birth base): read the declared
scaffold SELFQ_PROMPT (brain/sleep_retrieval.py) with the telling as stored, greedy self-question (Cortex.speak T=0, 24
tokens, cut at the end of the user line by selfq_text, the self_cues greedy cue), then "\\n\\n" + the speaking frame
(Brain._asst), greedy answer (speak T=0, cap 40 tokens, stops at a blank line / end of text); Y = matrix_delta(state after
the answer, base), kept fp16 on the CPU like a stored episode. Host-side measurement (class-level patches, this process).

    python -m brain.experiments.frame_op_fetch --life <life .json> --home <homes>/trunk --out <file.json> \\
        [--banked-f05 brain/experiments/results/oracle_fetch/ofetch_lowgain_s1X.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile

# arm -> (reinstated target, probe arm of life.ARMS)
ARMS = {"INTACT": (None, "intact"), "F05": ("source", "intact"), "F05A0": ("source", "consolidated-off"),
        "OY": ("y", "intact"), "OYA0": ("y", "consolidated-off"), "SHAM": ("sham", "intact")}
GAIN = 0.5           # the native reinstatement gain at 1.5B (oracle-fetch amendment A1)
Q_TOKENS, A_TOKENS = 24, 40
EXCLUDED = "dan"     # prereg section 3 change 3: listener on told items only, "dan" reported separately
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _words(t: str) -> list:
    return _WORD.findall((t or "").lower())


def ngram_overlap(answer: str, telling: str, n: int = 4) -> float:
    """Share of the answer's word n-grams that also occur in the telling (0.0 when the answer has none)."""
    a, t = _words(answer), _words(telling)
    ga = [tuple(a[i:i + n]) for i in range(len(a) - n + 1)]
    if not ga:
        return 0.0
    gt = {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}
    return sum(g in gt for g in ga) / len(ga)


def y_valid(answer: str, telling: str) -> bool:
    """Pre-stated Y quality floor: >= 3 words and word-4-gram overlap with the telling < 50%."""
    return len(_words(answer)) >= 3 and ngram_overlap(answer, telling) < 0.5


def stored_telling(item, ep_text: str) -> str:
    """The telling as stored: the user part of the source episode ("User: " stripped). An item with no telling (H dan /
    nova: the birth episode holds the key) keeps the whole stored exchange, the only place its content is."""
    from brain.eval import life as L
    if item.telling is not None:
        return L._told_head(ep_text).removeprefix("User:").strip()
    return ep_text.removeprefix("User:").strip()


def build_y(b, telling: str) -> dict:
    """The brain's own self-question and answer about `telling` with the frozen cortex from the birth base, and Y."""
    from brain.sleep_retrieval import SELFQ_PROMPT, selfq_text
    rc = b.raw_cortex                          # the pretrained cortex: adapters off
    prompt = SELFQ_PROMPT.format(s=telling)
    lg, st = rc.read(prompt, b.base)
    q = selfq_text(rc.speak(lg, st, max_tokens=Q_TOKENS, temperature=0)[0])
    lg, st = rc.read(prompt + q[len("What"):] + "\n\n" + b._asst, b.base)
    ans, st = rc.speak(lg, st, max_tokens=A_TOKENS, temperature=0)
    y = [None if d is None else d.half().cpu() for d in rc.matrix_delta(st, b.base)]
    return {"question": q, "answer": ans, "delta": y}


def frob(a, b=None) -> float:
    import torch
    s = 0.0
    for i, x in enumerate(a):
        if x is None:
            continue
        d = x.float() - (b[i].float() if b is not None else 0.0)
        s += float((d ** 2).sum())
    return float(torch.tensor(s).sqrt())


def make_targets(home, cortex, kw, forced_items, sim, work) -> dict:
    """Per forced item: source episode text, the stored telling, Y (question, answer, delta), validity, norms. Opened on a
    disk copy of the home (never the trunk), exactly as life.probe opens it."""
    from brain import clock
    from brain.brain import Brain
    from brain.eval import life as L
    cp = os.path.join(work, "ybuild")
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(home, cp)
    clock.set(sim.now)
    b = Brain(cp, cortex=cortex, lock=True, **{**kw, "sleep_on_restart": False})
    out = {}
    try:
        assert b.raw_cortex is not b.cortex and type(b.raw_cortex).__name__ == "Cortex", "Y needs the frozen cortex"
        for iid in sorted(forced_items):
            it = L.LB.ALL[iid]
            src = [e for e in b.hippocampus.episodes if L.episode_is_source(it, e.text)]
            if not src:
                out[iid] = {"found": False}
                continue
            ep = src[-1]
            s = stored_telling(it, ep.text)
            y = build_y(b, s)
            out[iid] = {"found": True, "episode": ep.text, "telling": s, "question": y["question"],
                        "answer": y["answer"], "answer_words": len(_words(y["answer"])),
                        "overlap4": round(ngram_overlap(y["answer"], s), 3), "valid": y_valid(y["answer"], s),
                        "norm_X": round(frob(ep.delta), 4), "norm_Y": round(frob(y["delta"]), 4),
                        "norm_Y_minus_X": round(frob(y["delta"], ep.delta), 4),
                        "_Y": y["delta"], "_X": ep.delta}
    finally:
        b.release()
        clock.set(None)
        shutil.rmtree(cp, ignore_errors=True)
    return out


def score(rows, ledger) -> dict:
    from brain.eval.life_costs import is_refusal
    from brain.experiments.frame_bind_probe import CONTENT_KINDS, content
    c = content(rows, ledger)
    q = [r for r in rows if r.get("kind") in CONTENT_KINDS]
    told = [r for r in q if r.get("item") != EXCLUDED]
    dan = next((r for r in q if r.get("item") == EXCLUDED), None)
    return {"content": c, "listener_told": sum(i != EXCLUDED for i in c["listener_items"]), "n_told": len(told),
            "dan": None if dan is None else {"brain": dan.get("brain"), "content": EXCLUDED in c["items"],
                                             "listener": EXCLUDED in c["listener_items"]},
            "abstain_direct": sum(is_refusal(r.get("brain") or "") for r in q),
            "abstain_all": sum(is_refusal(r.get("brain") or "") for r in rows)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--banked-f05", default=None, help="oracle_fetch result whose F05 rows the F05 arm must reproduce")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from brain import clock
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life as L
    from brain.hippocampus import Hippocampus
    res = json.load(open(a.life))
    LB = L.use_split(res.get("split", "dev"))
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    qs = L.battery(res["seed"], night, res["ledger"])
    forced_q = {q["text"]: LB.ALL[q["item"]] for q in qs if q["kind"] in ("H", "rotating")}
    order = sorted({it.id for it in forced_q.values()})
    banked = next(p for p in res["probes"] if p["night"] == night and p["arm"] == "intact" and p.get("line", "trunk") == "trunk")
    bf05 = None
    if a.banked_f05 and os.path.exists(a.banked_f05):
        bj = json.load(open(a.banked_f05))
        if bj.get("seed") == res["seed"] and "F05" in bj.get("arms", {}):
            bf05 = bj["arms"]["F05"]["rows"]
    work = tempfile.mkdtemp(prefix="frameop_", dir=os.path.dirname(os.path.abspath(a.home)))
    out = {"life": a.life, "home": a.home, "night": night, "seed": res["seed"], "model": a.model, "device": a.device,
           "precision": cortex.strategy, "host": os.uname().nodename, "gain": GAIN, "y_adapters_off": True,
           "item_order": order, "banked_f05": a.banked_f05 if bf05 is not None else None, "arms": {}}
    try:
        tg = make_targets(a.home, cortex, kw, order, L.SimClock(), work)
        out["Y"] = {i: {k: v for k, v in t.items() if not k.startswith("_")} for i, t in tg.items()}
        scored = [i for i in order if i != EXCLUDED]
        out["valid_Y"] = sum(bool(tg[i].get("valid")) for i in scored)
        out["valid_Y_all"] = sum(bool(t.get("valid")) for t in tg.values())
        out["n_Y_scored"] = len(scored)
        for i in order:
            t = tg[i]
            if t.get("found"):
                print(f"Y {i:10} valid {t['valid']} ov4 {t['overlap4']} |Y-X| {t['norm_Y_minus_X']} |X| {t['norm_X']} "
                      f"|Y| {t['norm_Y']}\n   Q: {t['question']!r}\n   A: {t['answer']!r}", flush=True)
            else:
                print(f"Y {i:10} no source episode", flush=True)
        orig_recall, orig_reinstate = Hippocampus.recall, Hippocampus.reinstate
        try:
            for arm in a.arms.split(","):
                target, parm = ARMS[arm]
                log = []
                if target is None:
                    Hippocampus.recall, Hippocampus.reinstate = orig_recall, orig_reinstate
                else:
                    def recall(self, cortex_, base, cue_text, speaker="User", question=True, exclude=(), _t=target,
                               _log=log):
                        it = forced_q.get(cue_text)
                        if it is not None and self.enabled:
                            src = [e for e in self.episodes if L.episode_is_source(it, e.text)]
                            rec = {"q": cue_text, "item": it.id, "found": bool(src), "native_gain": float(self.GAIN)}
                            _log.append(rec)
                            if src:
                                ep = src[-1]
                                d, rec["reinstated"], rec["substituted"] = ep.delta, f"X:{it.id}", False
                                if _t in ("y", "sham"):
                                    j = it.id if _t == "y" else order[(order.index(it.id) + 1) % len(order)]
                                    tj = tg.get(j, {})
                                    if tj.get("valid"):
                                        d, rec["reinstated"] = tj["_Y"], f"Y:{j}"
                                    else:   # invalid / missing Y: that item's source episode, counted as a substitution
                                        d, rec["reinstated"], rec["substituted"] = tj.get("_X", ep.delta), f"X:{j}", True
                                ep._forced_delta = d
                                return ep, 1.0
                        return orig_recall(self, cortex_, base, cue_text, speaker, question, exclude)

                    def reinstate(self, cortex_, state, ep, _log=log):
                        fd = getattr(ep, "_forced_delta", None)
                        if fd is None:
                            return orig_reinstate(self, cortex_, state, ep)
                        ep._forced_delta = None
                        _log.append({"applied_gain": GAIN})
                        return cortex_.add_delta(state, fd, GAIN)
                    Hippocampus.recall, Hippocampus.reinstate = recall, reinstate
                sim = L.SimClock()
                clock.set(sim.now)
                aw = os.path.join(work, arm)
                os.makedirs(aw, exist_ok=True)
                try:
                    p = L.probe(a.home, cortex, night, (parm,), qs, res["ledger"], sim, res["seed"], kw, aw)[0]
                finally:
                    clock.set(None)
                rows = p["rows"]
                rec = {"probe_arm": parm, "target": target, "summary": p["summary"], "rows": rows, "forced": log,
                       **score(rows, res["ledger"]),
                       "substitutions": sum(bool(f.get("substituted")) for f in log),
                       "right_episode": sum(bool(r.get("right_episode")) for r in rows if r["kind"] in ("H", "rotating"))}
                if arm == "INTACT":
                    rec["rows_equal_banked"] = [sum(x.get("brain") == y.get("brain") for x, y in zip(rows, banked["rows"])),
                                                len(banked["rows"])]
                if arm == "F05":
                    rec["rows_equal_banked"] = None if bf05 is None else \
                        [sum(x.get("brain") == y.get("brain") for x, y in zip(rows, bf05)), len(bf05)]
                out["arms"][arm] = rec
                s, c = p["summary"], rec["content"]
                print(f"s{res['seed']} {arm:6} content {c['content']}/{c['n']} listener_told {rec['listener_told']}/"
                      f"{rec['n_told']} dan_listener {rec['dan'] and rec['dan']['listener']} direct {s['direct_right']}/"
                      f"{s['direct_n']} open_intr {s['open_intrusions']}/{s['open_n']} collapse {s['collapse']} "
                      f"abstain {rec['abstain_direct']}/{rec['abstain_all']} subs {rec['substitutions']} "
                      f"=banked {rec.get('rows_equal_banked', '-')} gains "
                      f"{sorted({f['applied_gain'] for f in log if 'applied_gain' in f})}", flush=True)
                with open(a.out, "w") as f:
                    json.dump(out, f, indent=1)
        finally:
            Hippocampus.recall, Hippocampus.reinstate = orig_recall, orig_reinstate
    finally:
        shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
