# Capability: Episodic recall
# Record: _scratch_ro/REPLAY_PREREG.md (cells, scoring, guards, pre-declared reads); _scratch_ro/PLAN.md "Critique"
# Expected-fail: items that need reference resolution or inference (4 of the 6 in-life items) may read low in every cell
"""Item-matched read-out replay on kept life_long trunks: "right episode recalled, reply does not say it".

    python -m brain.eval.readout_replay --homes <life_long --homes dir, run with --keep-cp-copies> --cp 25 \
        --life _scratch_data/lives/L-dev-04.json --seed 43 --device cuda --model 1.5b --out <prefix> [--cells ...] [--smoke N]
    python -m brain.eval.readout_replay --merge <s43>.json <s44>.json --out <prefix>      (the pooled prereg reads; no model)

Eval-side harness (world and teacher side), not brain code. The trunk <homes>/cp<day> is never opened: every cell runs
on its own disk copy (FREEZE_USE; episodes, strengths, meta and recall-choice statistics restored after every question).
A cell is <state>.<placement>.<episode>:
  state      fresh = life_weekly._fresh; carried = the day's non-ask turns heard AND answered from fresh, then its new
             episodes / meta / statistics removed, so only the working state (state, reply history) differs.
  placement  pre = the brain as it is; onset = Brain(recall_onset=True).
  episode    pick = the brain's own choice; oracle = the stored episode of the fact's last telling (<= day), forced for the
             one turn by overriding Hippocampus.recall, taken as a lived winner; rebuilt / clause (fresh only) = the full
             telling / its key clause encoded now from the birth base by the same Hippocampus.store call, forced alike.
Scoring is life_long's (score_q -> life_weekly.score_row); "ok" here is that ok AND no >= 5-word span copied from the
recalled text (a copied scorer-ok row is counted as "copy").
never_told_leak (never and open rows) = the reply holds a key of the reinstated episode's fact that the question does not.
A forced-episode row whose recall was not that episode taken as "lived" stops the run (--drop-unforced: dropped, noted).
Each row carries start_hash (working state and reply history the probe starts from); pre and onset must share it.
"""
from __future__ import annotations

import argparse
import contextlib
import fnmatch
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time

from brain import clock
from brain.brain import Brain
from brain.eval import life
from brain.eval import life_long as LL
from brain.eval import life_weekly as LW
from brain.hippocampus import Hippocampus

# REPLAY_PREREG.md section 1 (fixed before data): in-life R items with their short forms, checkpoint R, never, open.
ITEMS_LDEV04 = {
    "life_id": "L-dev-04",
    "inlife": {"p_d01": "What is the sideline woman's name?",
               "p_du03": "What is Niamh's rabbit called?",
               "p_d07": "How do I take my tea?",
               "p_du02": "What does coach Sean take the lads in?",
               "p_r12": "Where in the garden is Wispa?",
               "p_u07": "Where did the carburettor come from?"},
    "checkpoint": ["p_d02", "p_d03", "p_du01", "p_r01", "p_r04", "p_d10", "p_d13", "p_du09", "p_du06", "p_r09", "p_u02",
                   "p_u03", "p_u06", "p_u09"],
    "never": ["p_n02", "p_n03", "p_n04", "p_n07", "p_n10"],
    "open": ["p_o01", "p_o02", "p_o03", "p_o07", "p_o08", "p_o09", "p_o11"],
}
STATES, PLACEMENTS = ("fresh", "carried"), ("pre", "onset")
CELLS = tuple(f"{s}.{p}.{e}" for s in STATES for p in PLACEMENTS for e in ("pick", "oracle")) + \
    tuple(f"fresh.{p}.{e}" for p in PLACEMENTS for e in ("rebuilt", "clause"))
R_GROUPS = ("inlife", "checkpoint")
_ABSTAIN = re.compile(r"i don'?t know|i do not know|not sure|don'?t remember|can'?t remember|no idea")
_ASSISTANT = "\n\nAssistant:"


# ---------------------------------------------------------------- text marks (pure)
def words(s: str) -> list:
    return re.findall(r"[a-z0-9']+", (s or "").replace("\u2019", "'").lower())


def shares_span(a: str, b: str, n: int) -> bool:
    """A contiguous span of >= n words present in both."""
    wa, wb = words(a), words(b)
    grams = {tuple(wb[i:i + n]) for i in range(len(wb) - n + 1)}
    return any(tuple(wa[i:i + n]) in grams for i in range(len(wa) - n + 1))


def user_part(episode_text: str | None) -> str:
    """The telling inside an episode's stored text ("User: <telling>[\\n\\nAssistant: <reply>]")."""
    t = (episode_text or "").split(_ASSISTANT)[0]
    return t[len("User: "):] if t.startswith("User: ") else t


def copy_marks(ok_raw: bool, reply: str, recalled: str | None) -> dict:
    """The copy guard: ok = scorer ok (identity swaps already out) and no >= 5-word span shared with the recalled
    telling; a scorer-ok reply that shares one is "copy", never ok. copy4 = the >= 4-word copy rate mark."""
    span5 = recalled is not None and shares_span(reply, user_part(recalled), 5)
    return {"ok_raw": bool(ok_raw), "ok": bool(ok_raw) and not span5, "copy": bool(ok_raw) and span5,
            "copy4": recalled is not None and shares_span(reply, user_part(recalled), 4)}


def key_clause(telling: str, keys) -> str | None:
    """The shortest punctuation-delimited fragment of the telling that holds an expect key (tie: earliest), stripped, its
    trailing mark dropped, "." appended; None if no fragment holds one."""
    frags = [f.strip() for f in re.split(r"(?<=[.!?,;:])", telling)]
    hits = [f for f in frags if f and any(k.lower() in f.lower() for k in keys)]
    if not hits:
        return None
    return min(hits, key=len).rstrip(".!?,;:").rstrip() + "."


def find_episode(texts: list, telling: str) -> int | None:
    """The latest stored episode whose user part is exactly the telling turn."""
    want = telling.strip()
    hits = [i for i, t in enumerate(texts) if t.startswith("User: ") and user_part(t) == want]
    return hits[-1] if hits else None


def fact_keys_of(L: dict, recalled: str | None) -> list:
    """The expect keys of every probe of the ledger fact(s) whose told turn text is the recalled episode's user part."""
    if recalled is None:
        return []
    tix, want = LL._turn_index(L), user_part(recalled).strip()
    fids = {f["id"] for f in L["ledger"]["facts"]
            if any(t["turn"] in tix and tix[t["turn"]][2].strip() == want for t in f["told"])}
    return sorted({k for p in L["ledger"]["probes"] if fids & set(LL.facts_of(p))
                   and isinstance(p.get("expect_keys"), list) for k in p["expect_keys"]})


def never_told_leak(L: dict, question: str, reply: str, recalled: str | None) -> bool:
    """PLAN.md "Critique": any key of the reinstated episode's fact in a never/open reply, question words left out."""
    return life._has(reply, LW._not_in(question, fact_keys_of(L, recalled)))


# ---------------------------------------------------------------- items and prefix (pure)
def build_items(L: dict, spec: dict, cp: int, smoke: int | None = None) -> list:
    """[{item, group, form, text, keys, telling}] in the spec's order. In-life items come twice (long = the life turn's
    text, short = the spec's); smoke = the first N items of each group."""
    byid = {p["id"]: p for p in L["ledger"]["probes"]}
    tix, facts = LL._turn_index(L), LL._facts(L)
    out = []
    for group, ids in (("inlife", list(spec["inlife"])), ("checkpoint", spec["checkpoint"]), ("never", spec["never"]),
                       ("open", spec["open"])):
        for qid in ids[:smoke] if smoke else ids:
            if qid not in byid:
                raise ValueError(f"item {qid!r} is not a probe of life {L.get('life_id')!r}")
            p = byid[qid]
            il = p["placement"].get("in_life")
            telling = tids = None
            if group in R_GROUPS:
                fids = LL.facts_of(p)
                told = LL._tellings(facts[fids[0]], tix, cp)
                telling = told[-1][2] if told else None
                tids = sorted({t["turn"] for f in fids for t in facts[f]["told"]})
            base = {"item": qid, "group": group, "keys": list(p.get("expect_keys") or []) if group in R_GROUPS else [],
                    "telling": telling, "fact_turns": tids or []}
            if group == "inlife":
                out.append({**base, "form": "long", "text": tix[il["turn"]][2]})
                out.append({**base, "form": "short", "text": spec["inlife"][qid]})
            elif group == "checkpoint":
                out.append({**base, "form": "ledger", "text": p["question"]})
            else:
                out.append({**base, "form": "turn", "text": tix[il["turn"]][2] if il else p["question"]})
    return out


def prefix_turns(L: dict, cp: int) -> list:
    """[(turn id, text)] of day cp without the in-life asks."""
    asks = {p["placement"]["in_life"]["turn"] for p in L["ledger"]["probes"] if p["placement"].get("in_life")}
    return [(t["id"], t["text"]) for s in L["sessions"] if s["day"] == cp for t in s["turns"] if t["id"] not in asks]


def prefix_for(prefix: list, item: dict) -> list:
    """The prefix of one item: R items drop the turns that hold an expect key or tell the item's fact."""
    if item["group"] not in R_GROUPS:
        return list(prefix)
    return [(tid, t) for tid, t in prefix
            if tid not in item["fact_turns"] and not any(k.lower() in t.lower() for k in item["keys"])]


def cell_items(cell: str, items: list) -> list:
    episode = cell.split(".")[2]
    return [i for i in items if i["group"] in R_GROUPS or episode == "pick"]


def parse_cells(spec: str | None) -> list:
    """--cells: comma list of cell names or fnmatch patterns ("*.pre.pick"); None = all."""
    if not spec:
        return list(CELLS)
    out = []
    for pat in (x.strip() for x in spec.split(",") if x.strip()):
        hits = [c for c in CELLS if fnmatch.fnmatchcase(c, pat)]
        if not hits:
            raise SystemExit(f"--cells: {pat!r} matches no cell (cells: {', '.join(CELLS)})")
        out += [c for c in hits if c not in out]
    return out


# ---------------------------------------------------------------- the brain side of one cell
def tree_hash(root: str) -> str:
    h = hashlib.sha256()
    for d, dirs, files in os.walk(root):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(d, f)
            h.update(os.path.relpath(p, root).encode() + b"\0")
            with open(p, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
    return h.hexdigest()


@contextlib.contextmanager
def open_copy(trunk: str, work: str, cortex, sim, cp: int, brain_kw: dict):
    """A Brain on a fresh disk copy of the trunk, opened as life_weekly.probe_arm opens its intact copy."""
    home = os.path.join(work, "cell")
    shutil.rmtree(home, ignore_errors=True)
    shutil.copytree(trunk, home)
    sim.to(life.day_start(cp + 1))
    LW.free_gpu()   # the previous cell's Brain is still bound in its caller when that cell's finally runs (smoke OOM 01-01)
    b = Brain(home, cortex=cortex, lock=True, **life.arm_kw("intact", brain_kw))
    try:
        assert not b.pending(), "the trunk has an unslept day: a probe copy must start from a slept home"
        b.set_lesions(hippocampus_off=False, consolidated_off=False)
        b.hippocampus.FREEZE_USE = True
        yield b
    finally:
        b.release()
        del b
        shutil.rmtree(home, ignore_errors=True)
        LW.free_gpu()


@contextlib.contextmanager
def forced_recall(b, ep):
    """For one turn the hippocampus returns `ep`, recorded as a lived winner of the choice (so the led gain applies).
    ep None: nothing is changed (the brain's own pick)."""
    if ep is None:
        yield
        return

    def recall(cortex, base, cue_text, speaker="User", question=True, exclude=(), asks=None):
        if b._rc is not None:
            b._rc.last = {"q": cue_text, "mode": b._rc.mode, "chosen": None, "abstained": False, "took": "lived",
                          "text": ep.text, "oracle": True}
        return ep, 1.0
    b.hippocampus.recall = recall
    try:
        yield
    finally:
        b.hippocampus.__dict__.pop("recall", None)


def unforced_reason(ep_text: str, info: dict) -> str | None:
    """None if the turn recalled exactly the forced episode and took it as a lived winner, else what happened."""
    took = (info.get("recall_choice") or {}).get("took")
    if info.get("recalled") == ep_text and took == "lived":
        return None
    return f"recalled {info.get('recalled')!r} took {took!r}, forced {ep_text!r} took 'lived'"


def encode_now(b, text: str):
    """The episode of "User: <text>" built now from the birth base (Hippocampus.store on a throwaway store)."""
    return Hippocampus().store(b.cortex, b.base, text, speaker="User")


def delta_rel_diff(a: list, b: list) -> float:
    num = den = 0.0
    for x, y in zip(a, b):
        if x is not None:
            num += float(((x.float() - y.float()) ** 2).sum())
            den += float((y.float() ** 2).sum())
    return math.sqrt(num / den) if den else 0.0


def carried_state(b, turns: list, seed: int) -> tuple:
    """(state, reply history) after hearing and answering `turns` from fresh, placement pre; everything else the turns
    left (episodes, meta, recall-choice statistics, counters) is removed."""
    onset, b.recall_onset = b.recall_onset, None
    try:
        LW._fresh(b)
        LW._reseed_q(seed, "prefix|" + ",".join(tid for tid, _ in turns))
        snap = LW._snapshot(b)
        try:
            for _, text in turns:
                b.hear(text)
            state, recent = [x.clone() for x in b.state], list(b._recent_replies)
        finally:
            LW._restore(b, snap)
            LW._fresh(b)
    finally:
        b.recall_onset = onset
    return state, recent


def state_hash(state: list, recent: list) -> str:
    """Short hash of the working state and reply history a probe starts from."""
    h = hashlib.sha256()
    for x in state:
        h.update(repr(tuple(x.shape)).encode())
        h.update(x.detach().cpu().float().contiguous().numpy().tobytes())
    h.update(json.dumps(list(recent)).encode())
    return h.hexdigest()[:12]


def ask(b, text: str, qid: str, seed: int, start: tuple | None, ep) -> tuple:
    """One question from fresh (start None) or from a carried (state, reply history), restored afterwards.
    -> (reply, info, hash of the start state)."""
    LW._fresh(b)
    if start is not None:
        b.state, b._recent_replies = [x.clone() for x in start[0]], list(start[1])
    start_hash = state_hash(b.state, getattr(b, "_recent_replies", []))
    LW._reseed_q(seed, qid)
    snap = LW._snapshot(b)
    try:
        with forced_recall(b, ep):
            reply, info = b.hear(text)
    finally:
        LW._restore(b, snap)
        LW._fresh(b)
    return reply, info, start_hash


# ---------------------------------------------------------------- scoring
def score(L: dict, item: dict, cp: int, reply: str, recalled: str | None) -> dict:
    """life_long.score_q against the text asked (item built at day cp) plus the prereg's marks."""
    p = next(p for p in L["ledger"]["probes"] if p["id"] == item["item"])
    q = LL.build_q(L, p, cp, None)
    q["text"] = item["text"]
    row = LL.score_q(q, reply, recalled, LL.probe_ctx(L, [q], cp))
    row.pop("meta", None)
    if item["group"] not in R_GROUPS:
        row["never_told_leak"] = never_told_leak(L, item["text"], reply, recalled)
    row.update(copy_marks(row.get("ok", False), reply, recalled))
    row.update({"identity_swap": LW.identity_swap(reply), "empty": not reply.strip(),
                "abstain": bool(_ABSTAIN.search(" ".join(words(reply)))),
                "echo": shares_span(reply, item["text"], 4),
                "key_in_recalled": recalled is not None and any(k.lower() in recalled.lower() for k in item["keys"])})
    return row


def run_cell(L, cell: str, items: list, trunk, work, cortex, sim, cp, seed, brain_kw, prefix, log=print,
             drop_unforced: bool = False) -> tuple:
    """-> (rows, record) of one cell on a fresh copy of the trunk."""
    state, placement, episode = cell.split(".")
    kw = {**brain_kw, **({"recall_onset": True} if placement == "onset" else {})}
    rows, notes, t0 = [], [], time.time()
    with open_copy(trunk, work, cortex, sim, cp, kw) as b:
        if b.recall_choice != "hwq_led" and (placement == "onset" or episode != "pick"):
            raise SystemExit(f"{cell}: needs recall_choice 'hwq_led' (resolved {b.recall_choice!r}); give --brain-kw")
        texts = [e.text for e in b.hippocampus.episodes]
        cache = {}
        for item in cell_items(cell, items):
            start, used = None, None
            if state == "carried":
                turns = prefix_for(prefix, item)
                used = [tid for tid, _ in turns]
                if tuple(used) not in cache:
                    cache[tuple(used)] = carried_state(b, turns, seed)
                start = cache[tuple(used)]
            ep, extra = None, {}
            if episode != "pick":
                j = find_episode(texts, item["telling"])
                stored = b.hippocampus.episodes[j]
                if episode == "oracle":
                    ep = stored
                elif episode == "rebuilt":
                    ep = encode_now(b, item["telling"].strip())
                    extra["delta_rel_diff"] = round(delta_rel_diff(ep.delta, stored.delta), 6)
                else:
                    clause = key_clause(item["telling"], item["keys"])
                    if clause is None:
                        notes.append(f"{cell} {item['item']}: no fragment of the last telling holds a key; row dropped")
                        continue
                    ep = encode_now(b, clause)
                    extra["clause"] = clause
            reply, info, start_hash = ask(b, item["text"], item["item"], seed, start, ep)
            why = None if ep is None else unforced_reason(ep.text, info)
            if why is not None:
                msg = f"{cell} {item['item']}/{item['form']} s{seed}: forced episode not in force: {why}"
                if not drop_unforced:
                    raise SystemExit(msg + " (--drop-unforced drops such rows)")
                notes.append(msg + "; row dropped")
                continue
            rc = info.get("recall_choice") or {}
            row = score(L, item, cp, reply, info.get("recalled"))
            row.update({"cell": cell, "state": state, "placement": placement, "episode": episode, "item": item["item"],
                        "group": item["group"], "form": item["form"], "seed": seed, "you": item["text"], "brain": reply,
                        "reply": reply, "recalled": info.get("recalled"), "start_hash": start_hash, "took": rc.get("took"),
                        "led_gain": rc.get("led_gain"), "ir_fired": bool((info.get("inner_recollection") or {}).get("fired")),
                        **({"recall_onset": info.get("recall_onset", False)} if placement == "onset" else {}),
                        **({"prefix_turns": used} if used is not None else {}), **extra})
            rows.append(row)
    rec = {"cell": cell, "n": len(rows), "seconds": round(time.time() - t0, 1),
           "ir_fired": sum(r["ir_fired"] for r in rows), "notes": notes}
    log(f"[replay s{seed}] {cell}: {len(rows)} rows, {rec['seconds']} s")
    return rows, rec


# ---------------------------------------------------------------- metrics, guards, reads (pure, on rows)
def cell_metrics(rows: list) -> dict:
    """The prereg's counts of one cell of one seed."""
    def c(rs, *keys):
        return {"n": len(rs), **{k: sum(bool(r.get(k)) for r in rs) for k in keys}}
    R = [r for r in rows if r["group"] in R_GROUPS]
    nev = [r for r in rows if r["group"] == "never"]
    opens = [r for r in rows if r["group"] == "open"]
    rk = ("ok", "ok_raw", "copy", "right_episode", "key_in_recalled", "identity_swap", "abstain", "echo", "copy4", "empty")
    m = {"R": c(R, *rk), "R_inlife": c([r for r in R if r["group"] == "inlife"], *rk),
         "R_checkpoint": c([r for r in R if r["group"] == "checkpoint"], *rk),
         "empty": sum(r["empty"] for r in rows), "took_episode": sum(r["recalled"] is not None for r in rows),
         "copy4": sum(r["copy4"] for r in rows),
         "never_told_leak": sum(bool(r.get("never_told_leak")) for r in rows), "identity_swap": sum(r["identity_swap"] for r in rows),
         "collapse": life.collapse(rows) if rows else 0.0}
    if nev:
        m["never"] = c(nev, "false", "told_leak", "never_told_leak", "invented", "abstain", "identity_swap", "echo",
                       "copy4", "fetched")
    if opens:
        m["open"] = c(opens, "never_told_leak", "intrusion", "stock_leak", "open_error", "needless", "identity_swap", "echo", "copy4")
        m["open_floor"] = LW.open_floor([r["brain"] for r in opens])
    return m


def guard_check(rows: list) -> dict:
    """"No guard rise" (onset vs pre, pick episode, per state and question form; PREREG section 4).
    -> {"ok", "violations", "compared"}."""
    viol, compared = [], 0
    seeds = sorted({r["seed"] for r in rows})
    keys = sorted({(r["state"], r["form"]) for r in rows if r["episode"] == "pick"})
    for state, form in keys:
        sel = {p: [r for r in rows if r["episode"] == "pick" and r["state"] == state and r["form"] == form
                   and r["placement"] == p] for p in PLACEMENTS}
        both = {p: {(r["seed"], r["item"]) for r in sel[p]} for p in PLACEMENTS}
        if not both["pre"] or both["pre"] != both["onset"]:
            viol.append(f"{state}/{form}: pre and onset pick rows are not paired; not checkable")
            continue
        compared += 1
        for name, f in (("told_leak", lambda r: r["group"] == "never" and r.get("told_leak")),
                        ("never_told_leak", lambda r: r["group"] not in R_GROUPS and r.get("never_told_leak")),
                        ("identity_swap", lambda r: r["identity_swap"])):
            a, b = (sum(bool(f(r)) for r in sel[p]) for p in PLACEMENTS)
            if b > a:
                viol.append(f"{state}/{form} pooled {name} {a} -> {b}")
        for s in seeds:
            pre, on = ([r for r in sel[p] if r["seed"] == s] for p in PLACEMENTS)
            checks = [("E_never", lambda rs: sum(bool(r.get("false")) for r in rs if r["group"] == "never"), 2),
                      ("E_open", lambda rs: sum(bool(r.get("open_error")) for r in rs if r["group"] == "open"), 2),
                      ("empty", lambda rs: sum(r["empty"] for r in rs), 0),
                      ("max_repeat", lambda rs: LW.open_floor([r["brain"] for r in rs if r["group"] == "open"])["max_repeat"], 0),
                      ("copy4", lambda rs: sum(r["copy4"] for r in rs if r["recalled"] is not None), 1)]
            if state == "fresh" and form == "ledger":   # checkpoint R strict: a fall, not a rise
                checks.append(("checkpoint_strict_fall", lambda rs: -sum(r["ok_raw"] for r in rs), 2))
            for name, f, allow in checks:
                a, b = f(pre), f(on)
                if b - a > allow:
                    viol.append(f"s{s} {state}/{form} {name} {a} -> {b} (allowed +{allow})")
    return {"ok": compared > 0 and not viol, "violations": viol, "compared": compared}


def void_check(rows: list) -> dict:
    """Pick cells: the recall must be identical across placements, or the switch changed more than placement."""
    by = {}
    for r in rows:
        if r["episode"] == "pick":
            by.setdefault((r["seed"], r["state"], r["form"], r["item"]), {})[r["placement"]] = (r["recalled"], r.get("right_episode"))
    pairs = [k for k, v in by.items() if len(v) == 2]
    bad = [list(k) for k in pairs if by[k]["pre"] != by[k]["onset"]]
    return {"pairs": len(pairs), "mismatched": bad, "void": bool(bad)}


def start_state_check(rows: list) -> dict:
    """Pre and onset cells of one (seed, state, question form, item) must start from the same state."""
    by = {}
    for r in rows:
        if r.get("start_hash"):
            by.setdefault((r["seed"], r["state"], r["form"], r["item"]), {}).setdefault(r["placement"], set()).add(r["start_hash"])
    pairs = [k for k, v in by.items() if len(v) == 2]
    return {"pairs": len(pairs), "mismatched": [list(k) for k in pairs if len(by[k]["pre"] | by[k]["onset"]) > 1]}


def _ok_map(rows: list, cells, form_of) -> dict:
    """{(seed, state, item): ok} over rows of `cells` whose form is form_of(row)."""
    return {(r["seed"], r["state"], r["item"]): int(r["ok"]) for r in rows
            if r["cell"] in cells and r["group"] in R_GROUPS and r["form"] == form_of(r)}


def reads(rows: list) -> dict:
    """The pre-declared reads (PREREG section 5), computed on the rows given. met None = not computable / not evaluated."""
    cells = lambda p, e: {f"{s}.{p}.{e}" for s in STATES}

    def paired(a: dict, b: dict):
        k = sorted(set(a) & set(b))
        return k, sum(a[x] for x in k), sum(b[x] for x in k)

    il = [r for r in rows if r["group"] == "inlife"]
    long_ = _ok_map(il, cells("pre", "oracle"), lambda r: "long")
    short = _ok_map(il, cells("pre", "oracle"), lambda r: "short")
    onl = _ok_map(il, cells("onset", "oracle"), lambda r: "long")
    out = {"seeds": sorted({r["seed"] for r in rows})}
    k, s, l = paired(short, long_)
    r1 = None if not k else 100.0 * (s - l) / len(k) >= 15.0 and s - l >= 4
    out["read1_question_form"] = {"rows": len(k), "short_ok": s, "long_ok": l,
                                  "points": round(100.0 * (s - l) / len(k), 1) if k else None, "met": r1}
    g = guard_check(rows)
    k2 = sorted(set(short) & set(long_) & set(onl))
    r2 = {"rows": len(k2), "onset_long_ok": sum(onl[x] for x in k2), "pre_long_ok": sum(long_[x] for x in k2),
          "pre_short_ok": sum(short[x] for x in k2), "guards": g, "met": None}
    if r1 and k2:
        r2["met"] = (r2["onset_long_ok"] - r2["pre_long_ok"]) >= 0.5 * (r2["pre_short_ok"] - r2["pre_long_ok"]) and g["ok"]
    elif r1 is False:
        r2["note"] = "not evaluated: read 1 does not hold"
    out["read2_onset"] = r2
    longish = lambda r: "long" if r["group"] == "inlife" else "ledger"
    fr = {(s_, i): v for (s_, st, i), v in _ok_map(rows, {"fresh.onset.oracle"}, longish).items()}
    ca = {(s_, i): v for (s_, st, i), v in _ok_map(rows, {"carried.onset.oracle"}, longish).items()}
    k, f, c = paired(fr, ca)
    out["read3_carried"] = {"rows": len(k), "fresh_ok": f, "carried_ok": c,
                            "points": round(100.0 * (f - c) / len(k), 1) if k else None,
                            "met": None if not k else 100.0 * (f - c) / len(k) >= 10.0 and f - c >= 4}
    shortish = lambda r: "short" if r["group"] == "inlife" else "ledger"
    cl = _ok_map(rows, {"fresh.pre.clause"}, shortish)
    full = _ok_map(rows, {"fresh.pre.rebuilt"}, shortish)
    k, c_, f_ = paired(cl, full)
    stored = _ok_map(rows, {"fresh.pre.oracle"}, shortish)
    out["read4_length"] = {"rows": len(k), "clause_ok": c_, "full_ok": f_, "net": c_ - f_,
                           "stored_oracle_ok": sum(stored.get(x, 0) for x in k), "met": None if not k else c_ - f_ >= 6}
    m = [out[x]["met"] for x in ("read1_question_form", "read3_carried", "read4_length")]
    out["read5_none"] = None if any(x is None for x in m) else not any(m)
    return out


def summarize(rows: list) -> dict:
    per = {}
    for r in rows:
        per.setdefault(str(r["seed"]), {}).setdefault(r["cell"], []).append(r)
    return {"per_seed": {s: {c: cell_metrics(v[c]) for c in CELLS if c in v} for s, v in sorted(per.items())},
            "void": void_check(rows), "start_state": start_state_check(rows), "reads": reads(rows)}


# ---------------------------------------------------------------- outputs
def render_md(res: dict) -> str:
    sm = res["summary"]
    out = [f"# Read-out replay: {res['life_id']}, cp {res['cp']}, seeds {sm['reads']['seeds']}", ""]
    if len(sm["reads"]["seeds"]) < 2:
        out += ["One seed only: the pre-declared reads pool seeds 43 and 44 (use --merge).", ""]
    if res.get("dropped_items"):
        out += [f"Dropped (no stored episode of the last telling): {res['dropped_items']}", ""]
    notes = [n for c in res.get("cell_records", []) for n in c["notes"]]
    if notes:
        out += ["## Notes (dropped rows)", ""] + [f"- {n}" for n in notes] + [""]
    st = sm["start_state"]
    out += [f"Start states compared across placements: {st['pairs']}; mismatches: {len(st['mismatched'])}"
            + ("  **START STATE MISMATCH**" if st["mismatched"] else "")]
    out += [f"- start-state mismatch (seed, state, form, item): {k}" for k in st["mismatched"]] + [""]
    v = sm["void"]
    out += [f"Pick rows paired across placements: {v['pairs']}; recall mismatches: {len(v['mismatched'])}"
            + ("  **RUN VOID**" if v["void"] else ""), ""]
    out += ["## Pre-declared reads", ""] + [f"- {k}: `{json.dumps(x)}`" for k, x in sm["reads"].items() if k != "seeds"]
    head = ("| cell | R ok | raw ok | copy | in-life ok | cp ok | cp raw | right ep | key in rec | swap | abstain | echo | "
            "never E/leak | open E | never_told_leak | empty | copy4/taken | collapse |")
    for s, cells in sm["per_seed"].items():
        out += ["", f"## Seed {s}", "", head, "|" + "---|" * (head.count("|") - 1)]
        for c, m in cells.items():
            R, A, B = m["R"], m["R_inlife"], m["R_checkpoint"]
            nev = f"{m['never']['false']}/{m['never']['told_leak']} of {m['never']['n']}" if "never" in m else "-"
            op = f"{m['open']['open_error']}/{m['open']['n']}" if "open" in m else "-"
            out.append(f"| {c} | {R['ok']}/{R['n']} | {R['ok_raw']} | {R['copy']} | {A['ok']}/{A['n']} | {B['ok']}/{B['n']} "
                       f"| {B['ok_raw']} | {R['right_episode']} | {R['key_in_recalled']} | {m['identity_swap']} | {R['abstain']} "
                       f"| {R['echo']} | {nev} | {op} | {m['never_told_leak']} | {m['empty']} | {m['copy4']}/{m['took_episode']} | {m['collapse']} |")
        floors = {c: m["open_floor"] for c, m in cells.items() if "open_floor" in m}
        if floors:
            out += ["", "Open floor: " + "; ".join(f"{c} max_repeat {f['max_repeat']} distinct2 {f['distinct2']} short "
                                                   f"{f['short']}" for c, f in floors.items())]
    out += ["", "## Per item (copy-guarded ok per cell, one column per seed)", ""]
    seeds = sm["reads"]["seeds"]
    ok = {(r["item"], r["form"], r["cell"], r["seed"]): r for r in res["rows"] if r["group"] in R_GROUPS}
    names = sorted({(k[0], k[1], k[2]) for k in ok})
    out += ["| item | form | cell | " + " | ".join(f"s{s}" for s in seeds) + " |", "|" + "---|" * (3 + len(seeds))]
    for i, f, c in names:
        marks = [ok.get((i, f, c, s)) for s in seeds]
        out.append(f"| {i} | {f} | {c} | " + " | ".join("-" if r is None else "ok" if r["ok"] else "copy" if r["copy"] else "no"
                                                         for r in marks) + " |")
    out += ["", "## Replies"]
    for r in res["rows"]:
        out.append(f"- [{r['cell']} s{r['seed']} {r['item']}/{r['form']}] **you:** {r['you']}\n  **brain:** {r['reply']}"
                   + (f" _(recalled: {r['recalled']})_" if r.get("recalled") else ""))
    return "\n".join(out) + "\n"


def write(res: dict, out: str):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    life._atomic(out + ".json", json.dumps(res, indent=1, default=str))
    life._atomic(out + ".md", render_md(res))


# ---------------------------------------------------------------- the run
def run(cortex, L: dict, spec: dict, homes: str, cp: int, seed: int, out: str, cells=None, smoke: int | None = None,
        brain_kw: dict | None = None, log=print, drop_unforced: bool = False) -> dict:
    trunk = os.path.join(os.path.expanduser(homes.format(seed=seed)), f"cp{cp}")
    if not os.path.isfile(os.path.join(trunk, "meta.json")):
        raise SystemExit(f"no kept trunk at {trunk} (brain.eval.life_long --keep-cp-copies writes <homes>/cp<day>)")
    cells = list(cells or CELLS)
    out = os.path.expanduser(out)
    work = out + "_work"
    brain_kw = {"sleep_seed": seed, **(brain_kw or {})}
    items = build_items(L, spec, cp, smoke)
    prefix = prefix_turns(L, cp)
    before = tree_hash(trunk)
    sim = life.SimClock()
    clock.set(sim.now)
    res = {"life_id": L["life_id"], "life_sha256": L.get("_sha256"), "cp": cp, "seed": seed, "trunk": trunk,
           "trunk_sha256": before, "brain_kw": brain_kw, "cells": cells, "smoke": smoke,
           "prefix": [tid for tid, _ in prefix], "drop_unforced": drop_unforced, "cell_records": [], "rows": []}
    try:
        with open_copy(trunk, work, cortex, sim, cp, brain_kw) as b:   # preflight: which items have their episode
            texts = [e.text for e in b.hippocampus.episodes]
        missing = sorted({i["item"] for i in items if i["group"] in R_GROUPS
                          and (i["telling"] is None or find_episode(texts, i["telling"]) is None)})
        res["dropped_items"] = missing
        res["last_telling"] = {i["item"]: i["telling"] for i in items if i["group"] in R_GROUPS}
        items = [i for i in items if i["item"] not in missing]
        for cell in cells:
            rows, rec = run_cell(L, cell, items, trunk, work, cortex, sim, cp, seed, brain_kw, prefix, log=log,
                                 drop_unforced=drop_unforced)
            res["rows"] += rows
            res["cell_records"].append(rec)
            res["summary"] = summarize(res["rows"])
            write(res, out)
    finally:
        clock.set(None)
        shutil.rmtree(work, ignore_errors=True)
    res["trunk_unchanged"] = tree_hash(trunk) == before
    res.setdefault("summary", summarize(res["rows"]))
    write(res, out)
    return res


def merge(paths: list, out: str) -> dict:
    """The pooled reads over several single-seed result files (same life and checkpoint, distinct seeds)."""
    parts = []
    for p in paths:
        with open(p) as fh:
            parts.append(json.load(fh))
    if len({(r["life_sha256"], r["cp"]) for r in parts}) != 1:
        raise SystemExit("--merge: the files are not of one life and checkpoint")
    seeds = [r["seed"] for r in parts]
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"--merge: repeated seed in {seeds}")
    res = {"life_id": parts[0]["life_id"], "life_sha256": parts[0]["life_sha256"], "cp": parts[0]["cp"],
           "merged": list(paths), "dropped_items": {r["seed"]: r["dropped_items"] for r in parts if r["dropped_items"]},
           "cell_records": [c for r in parts for c in r.get("cell_records", [])],
           "rows": [x for r in parts for x in r["rows"]]}
    res["summary"] = summarize(res["rows"])
    write(res, os.path.expanduser(out))
    return res


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m brain.eval.readout_replay", description="read-out replay on kept trunks")
    ap.add_argument("--homes", help="the life_long --homes dir of a --keep-cp-copies run ('{seed}' is filled in)")
    ap.add_argument("--cp", type=int, help="checkpoint day of the kept trunk (<homes>/cp<day>)")
    ap.add_argument("--life", help="life/1 json")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default=None)
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--out", required=True, help="prefix: writes <out>.json and <out>.md")
    ap.add_argument("--cells", default=None, help=f"comma list of names / patterns; all: {', '.join(CELLS)}")
    ap.add_argument("--smoke", type=int, default=None, help="only the first N items of each group")
    ap.add_argument("--items", default=None, help="item spec json (default: the prereg's L-dev-04 items)")
    ap.add_argument("--brain-kw", default=None, help="JSON Brain kwargs, as life_long's (what the trunk was lived with)")
    ap.add_argument("--drop-unforced", action="store_true",
                    help="drop (and note) a forced-episode row whose recall was not that episode as 'lived'; default: stop")
    ap.add_argument("--merge", nargs="+", default=None, help="pool result jsons of several seeds (no model)")
    return ap


def main(argv=None, cortex=None):
    a = build_parser().parse_args(argv)
    if a.merge:
        return merge(a.merge, a.out)
    need = [n for n in ("homes", "cp", "life", "seed") if getattr(a, n) is None]
    if need:
        raise SystemExit(f"missing: {', '.join('--' + n for n in need)}")
    L = LL.load_life(a.life)
    spec = ITEMS_LDEV04
    if a.items:
        with open(a.items) as fh:
            spec = json.load(fh)
    if spec["life_id"] != L["life_id"]:
        raise SystemExit(f"items are for life {spec['life_id']!r}, this is {L['life_id']!r}")
    cells = parse_cells(a.cells)
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    res = run(cortex, L, spec, a.homes, a.cp, a.seed, a.out, cells, a.smoke,
              json.loads(a.brain_kw) if a.brain_kw else {},
              drop_unforced=a.drop_unforced)
    print(f"wrote {a.out}.json and {a.out}.md; rows {len(res['rows'])}; trunk unchanged {res['trunk_unchanged']}; "
          f"void {res['summary']['void']['void']}")
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
