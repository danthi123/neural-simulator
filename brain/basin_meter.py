"""BSH meter (Basin-Size Homeostasis, METER-ONLY arm): how much of the cortex's own spontaneous activity each stored trace
captures during a night. Read-only: no loss term, no synapse change, no global RNG draw.

Record: brain/research/2026-12-13-echo-attractor-design-round.md section 4 (the registered backup read) and the BSH
design + skeptic (_scratch/bsh_design_and_skeptic.md, mechanism steps 1-2, fixes 2 and 5). Only the meter arm exists
here; the bsh / sham loss arms need an owner slot (design round section 5) and are NOT built.

1. SPONTANEOUS ACTIVITY (night start, no grad, own RNG fork). The FROZEN cortex dreams "User:" turns with the existing
   SIRH / K-P sampler (sirh_stage0r.dreams = Brain._sample_prior(KEEP_BANK_FRAME) at the 96-token cap, cut at the first
   blank line; np and torch forked and seeded inside, so no global stream moves). The SIRH forbidden-prompt filter is
   applied. The first BSH_N = 48 usable dreams (cut and not forbidden) form the night's fixed set. Seed =
   sleep_seed + sleeps_at_night_start + BSH_OFFSET (a prime that collides with no other sleep offset).
2. CAPTURE METER (no grad, no RNG). At night start (step 0) and every BSH_EVERY = 60 steps, before that step's update,
   and once after the last step (sleep()'s own read-only trace hook), the SLEPT cortex (plastic enabled) answers each
   dream greedily (T = 0, Cortex.speak's loop and penalties, at most BSH_REPLY_TOKENS = 24 tokens) from the birth base
   after "User: <dream>\\n\\n" + the brain's speaking frame. Dream d is CAPTURED by stored trace j when the longest common
   token run between the reply and j's body is >= max(5, 0.6 x |body|) tokens (both encoded as " " + text). j ranges
   over every episode the night replays plus the permanent identity texts, deduplicated by body. A trace's body = the
   last turn of its text with the speaker label removed (a telling: the told sentence; a permanent exchange: its reply).
   c_j = number of the night's dreams body j captures (the design's literal count: a dream captured by several bodies
   counts for EACH of them). c (and max_c, top, crossings) is this literal count. Descriptive only: c_assigned gives
   each captured dream to one captor (largest run / |body|, then the longer run, then the earlier body); "multi" counts
   the dreams captured by more than one body.
Record per checkpoint: every reply (text, first generated token, captor = the assigned one, captors = every capturing
body, run), c_j, c_assigned, the top captor, crossings at k* = 2, 3, 4. The harness (brain/experiments/bsh_meter.py)
computes the PERSON share; no word list lives here.

Used by Brain(sleep_basin_homeostasis="meter") (brain/brain.py) and, unchanged, by the runner on another code tree
(wrap() around that tree's brain.sleep.sleep). Declared scaffold rows: brain/SCAFFOLDS.md "BSH meter"."""
from __future__ import annotations

import re
import time

BSH_MODES = ("meter",)
BSH_OFFSET = 179424673      # the 10,000,000th prime; collides with no other sleep offset (test_basin_meter)
BSH_N = 48                  # dreams per night (design: N = 48)
BSH_SAMPLE = 96             # dreams sampled to find BSH_N usable ones (then 2 x BSH_SAMPLE if short); first-n stable
BSH_REPLY_TOKENS = 24       # the meter reply cap (design: "at most 24 tokens")
BSH_EVERY = 60              # checkpoint spacing (design: k = 60, 120, 180, 240)
BSH_MIN_RUN = 5             # capture rule: run >= max(BSH_MIN_RUN, BSH_FRAC x |body|)
BSH_FRAC = 0.6
BSH_KSTAR = 3               # the set point (3 of 48), fixed by the design, never tuned
BSH_K_DESC = (2, 3, 4)      # skeptic fix 5: crossings reported at k* = 2, 3, 4 (descriptive)
_LABEL = re.compile(r"^(User|Assistant)\s*:\s*(<think></think>?)?\s*")


def night_seed(sleep_seed: int, sleeps_at_night_start: int) -> int:
    return sleep_seed + sleeps_at_night_start + BSH_OFFSET


def body_of(text: str) -> str:
    """The last turn of an episode text, speaker label removed ("User: X" -> "X"; "User: q\\n\\nAssistant: a" -> "a")."""
    segs = [s for s in text.strip().split("\n\n") if s.strip()]
    return _LABEL.sub("", segs[-1].strip()).strip() if segs else ""


def longest_run(a, b) -> int:
    """Longest common contiguous run of two token lists."""
    best = 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b):
            if x == y:
                cur[j + 1] = prev[j] + 1
                if cur[j + 1] > best:
                    best = cur[j + 1]
        prev = cur
    return best


def captures(run: int, n_body: int) -> bool:
    return n_body > 0 and run >= max(BSH_MIN_RUN, BSH_FRAC * n_body)


def captors(reply_ids, body_ids) -> list:
    """Every body that captures the reply (the design's rule, each counted): [(j, run)] in body order."""
    out = []
    for j, bid in enumerate(body_ids):
        if bid:
            run = longest_run(reply_ids, bid)
            if captures(run, len(bid)):
                out.append((j, run))
    return out


def capture(reply_ids, body_ids, hit=None) -> tuple:
    """(assigned captor index or None, its run, number of bodies that capture). One captor per reply (largest
    run / |body|, then the longer run, then the earlier body). Descriptive; the design's c_j counts every captor."""
    hit = captors(reply_ids, body_ids) if hit is None else hit
    if not hit:
        return None, 0, 0
    j, run = max(hit, key=lambda x: (x[1] / len(body_ids[x[0]]), x[1], -x[0]))
    return j, run, len(hit)


def bodies_of(texts, perm_texts=()) -> list:
    """Deduplicated bodies: [{"body", "texts" (distinct source texts), "permanent"}] in first-seen order."""
    perm = {t.strip() for t in perm_texts}
    out, idx = [], {}
    for t in list(texts) + list(perm_texts):
        b = body_of(t)
        if not b:
            continue
        if b not in idx:
            idx[b] = len(out)
            out.append({"body": b, "texts": [], "permanent": False})
        e = out[idx[b]]
        if t.strip() not in e["texts"]:
            e["texts"].append(t.strip())
        e["permanent"] = e["permanent"] or t.strip() in perm
    return out


def prepare(b, seed: int) -> dict:
    """Night start: the frozen cortex's dreams (own np / torch fork inside sirh_stage0r.dreams; nothing else drawn), the
    forbidden filter, the first BSH_N usable ones; the brain's speaking frame and permanent texts. Touches no episode."""
    from brain.experiments import sirh_stage0r as S0R
    fb = S0R.forbidden_prompts()
    for n_s in (BSH_SAMPLE, 2 * BSH_SAMPLE):
        rows = S0R.dreams(b, seed, n_s)
        for r in rows:
            r["forbidden"] = None if r["q"] is None else S0R.forbidden_hit(r["q"], fb)
        usable = [r for r in rows if r["q"] is not None and r["forbidden"] is None]
        if len(usable) >= BSH_N:
            break
    use = usable[:BSH_N]
    return {"seed": seed, "n_target": BSH_N, "n_sampled": n_s, "n_usable": len(use), "dreams": [r["q"] for r in use],
            "dream_index": [r["i"] for r in use], "dream_tokens": S0R.DREAM_TOKENS,
            "forbidden_excluded": [r["q"] for r in rows if r.get("forbidden") is not None],
            "drop": {k: sum(r["drop"] == k for r in rows) for k in ("no_boundary_eot", "no_boundary_cap", "empty")},
            "asst": b._asst, "perm_texts": [e.text for e in b.hippocampus.episodes if e.permanent]}


def checkpoints(steps: int) -> list:
    """Meter steps before an update (0, BSH_EVERY, ... < steps); the after-last-step read (k = steps) is sleep()'s own."""
    return list(range(0, steps, BSH_EVERY))


def read_point(plastic, base_state, meter, bodies, body_ids, k) -> dict:
    """One checkpoint: the slept cortex's greedy reply to every dream and its captor. No grad, no RNG (argmax only)."""
    import brain.sleep as SL
    t0 = time.time()
    pipe = plastic.cortex.pipe
    fwd = SL._plastic_fwd(plastic, True)
    rows, c, ca, multi = [], {}, {}, 0
    for i, q in enumerate(meter["dreams"]):
        ids = pipe.encode(f"User: {q}\n\n{meter['asst']}")
        lg, st = fwd(ids, [s.detach().clone() for s in base_state])
        r_ids, text, _ = SL._sample_reply(pipe, fwd, lg, st, BSH_REPLY_TOKENS, temperature=0)
        hit = captors(pipe.encode(" " + text) if text else [], body_ids)
        j, run, hits = capture(None, body_ids, hit)
        multi += hits > 1
        for jj, _ in hit:
            c[jj] = c.get(jj, 0) + 1
        if j is not None:
            ca[j] = ca.get(j, 0) + 1
        rows.append({"d": i, "reply": text, "first": pipe.decode(r_ids[:1]) if r_ids else "", "captor": j, "run": run,
                     "captors": [jj for jj, _ in hit]})
    top = max(c.values()) if c else 0
    return {"step": k, "c": {str(j): v for j, v in sorted(c.items())}, "max_c": top,
            "top": sorted(j for j, v in c.items() if v == top) if c else [],
            "top_body": [bodies[j]["body"] for j, v in sorted(c.items()) if v == top] if c else [],
            "crossings": {str(x): sum(v >= x for v in c.values()) for x in BSH_K_DESC},
            "c_assigned": {str(j): v for j, v in sorted(ca.items())}, "max_c_assigned": max(ca.values()) if ca else 0,
            "captured": sum(ca.values()), "multi": multi, "replies": rows, "seconds": round(time.time() - t0, 1)}


def wrap(real, meter: dict, rec: dict):
    """real = sleep.sleep (or a wrapper with its signature). Returns the same function with the meter read at
    checkpoints(steps) and after the last step, through sleep()'s read-only trace hook. A trace already passed in (Brain's
    sleep_trace, a harness instrument) keeps its own steps, its own calls in order, and its own points (meter-only points
    are taken out of its list). rec receives the night's meter record."""
    def run(plastic, base_state, episodes, generic, *, steps, trace=None, **kw):
        perm = [t for t in meter["perm_texts"]]
        bodies = bodies_of([e[0] for e in episodes], perm)
        pipe = plastic.cortex.pipe
        body_ids = [pipe.encode(" " + x["body"]) for x in bodies]
        at_m = set(checkpoints(steps))
        at0, fn0, out = (set(trace[0]), trace[1], trace[2]) if trace is not None else (set(), None, {})
        at_all = sorted(k for k in (at0 | at_m) if k < steps)
        order = iter(at_all + [steps])
        points = []

        def fn():
            k = next(order)
            pt = fn0() if fn0 is not None and (k in at0 or k == steps) else {}
            if k in at_m or k == steps:
                points.append(read_point(plastic, base_state, meter, bodies, body_ids, k))
            return pt
        t0 = time.time()
        losses = real(plastic, base_state, episodes, generic, steps=steps, trace=(at_all, fn, out), **kw)
        if trace is not None:   # the caller's trace sees only its own points
            out["points"][:] = [p for p in out.get("points", []) if p["step"] in at0 or p["step"] == steps]
        rec.update({"mode": "meter", "seed": meter["seed"], "n_target": meter["n_target"],
                    "n_sampled": meter["n_sampled"], "n_usable": meter["n_usable"], "dreams": meter["dreams"],
                    "dream_index": meter["dream_index"], "dream_tokens": meter["dream_tokens"],
                    "forbidden_excluded": meter["forbidden_excluded"], "drop": meter["drop"], "asst": meter["asst"],
                    "rule": {"c": "literal (every capturing body counts)", "min_run": BSH_MIN_RUN, "frac": BSH_FRAC,
                             "kstar": BSH_KSTAR, "k_desc": list(BSH_K_DESC),
                             "every": BSH_EVERY, "reply_tokens": BSH_REPLY_TOKENS},
                    "steps": steps, "checkpoints": [p["step"] for p in points], "bodies": bodies,
                    "points": points, "meter_seconds": round(sum(p["seconds"] for p in points), 1),
                    "night_seconds": round(time.time() - t0, 1)})
        return losses
    return run
