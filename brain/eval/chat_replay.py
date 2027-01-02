# Capability: Self and identity
# Record: _scratch_rp/CHAT_DIAG.md (replay method, D1-D4; defects are cortex/conversation-caused); plan BET-0102 _scratch_hist/DECISION_0102.md
"""J-chat (BET-0102): replay the owner's 12-24 chat lines on a fresh home and score the defects he saw.

  python -m brain.eval.chat_replay --arm A            # one arm: 10 teacher-forced seeds + 2 free-running
  python -m brain.eval.chat_replay --arm A,B --upto 5 --seeds 1 --free-seeds none --out brain_data/_bet/chat_smoke
  python -m brain.eval.chat_replay --report           # summaries, AB.md, judge bundle from the saved JSONs
  python -m brain.eval.chat_replay --score v1.jsonl v2.jsonl   # D5/D6 counts from the two judges

Arms: A = the default stack; B = A + reader v2 (Brain(reader_path)); C = B + Brain(supersede=(sim_bar, demote));
D = A + Brain(turn_labels); E = B + Brain(turn_labels); S = A with the default memory stack off (as 2.9B A runs);
M = A with the hippocampus off (CHAT_DIAG's HIP-OFF:
hippocampus.enabled False, so no recall and no storing).
Loop arms (BET-0102, all on reader v2, read against B free-running): F = own_gain 0 (the reply's matrix write is not
committed); H = hippocampus off; K = the state is put back to birth before every turn; L = before every turn the state is
birth plus the last 3 exchanges (the brain's own replies) reread; K and L are harness-only diagnostics (state_window),
never in Brain. R = Brain(own_fatigue="meter"); J = own_fatigue 1.0; N = own_fatigue "sham".
O = A, and P = B, on a home that first slept the overheard exchanges (brain/overheard_sleep.py builds it once; every
replay starts from a copy of it instead of a fresh home).
Turn labels (D/E, scaffold: brain/turn_labels.py): read at run time from the git-ignored file --names
({"user": ..., "self": ...}); a missing file or key gives the neutral pair ("Friend", "Nova"). No real name is in code.
Supersede values (EXPLORE): demote 0.25 is the plan's (brain/research/2026-12-17-reset-explore-week1-plan.md L1). NO
sim_bar ever passed (its Step 0 is a STOP: brain/experiments/results/supersede_step0/s42_43.json). 0.40 is picked here
from that file: just above the unrelated-pair maximum (0.397), below the highest update pair (0.48 / 0.52).

Teacher-forced (tf) = the CHAT_DIAG method (_scratch_rp/CHAT_DIAG.md): the real replies are committed to the
conversation state, the reply history and the recall statistics; the brain's own reply is generated and recorded at
every turn. free = the brain's own replies feed its state. No night.

PRIVACY: no owner text is in this file. His lines and the real replies are read at run time from git-ignored files
(--lines / --replies); the partner's name is parsed from them; every output that holds text goes under --out (inside
the repo: only under brain_data/); stdout carries turn numbers only. brain_data/owner_life is never opened for writing.
D1-D4 are regex read-outs of the text (D3: see looping()). D5/D6 go to two blind judges. Functional read-outs only.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from brain.brain import SLEEP_DEFAULTS, Brain, _is_telling
from brain.cortex import model_size

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LINES = "brain_data/_rp_script/lines.txt"        # reconstructed user lines (CHAT_DIAG), git-ignored
REPLIES = "brain_data/_rp_script/replies.txt"    # the real replies of that chat, git-ignored
OUT = "brain_data/_bet/chat"
READER = "brain_data/_tu_reader2_g1l15_s42"      # reader v2 s42: passes the weekly's W1-W4 (_scratch_tu/V2_RESULTS.md)
SUPERSEDE = (0.40, 0.25)                         # see the module docstring
ARMS = ("A", "B", "C", "D", "E", "F", "H", "J", "K", "L", "M", "N", "O", "P", "R", "S")
# Brain() refuses a size with no brain.SLEEP_DEFAULTS row (2.9B). A replay never sleeps; these are the 12-25 m29.sh values.
SLEEP_NO_ROW = {"sleep_steps": 480, "sleep_lr": 5e-4, "sleep_kl_weight": 3.0, "adapter_rank": 8}
NAMES = "brain_data/_rp_script/names.json"        # git-ignored; {"user": ..., "self": ...}
NEUTRAL_LABELS = ("Friend", "Nova")              # used when --names has no entry
AB_PAIRS = (("A", "B"), ("D", "E"))              # AB.md compares the first pair that was run
OVERHEARD_HOMES = {"O": "brain_data/_bet/overheard_home", "P": "brain_data/_bet/overheard_home_reader"}
BASELINE = "brain_data/_bet/chat6"               # arm A free-running, 6 seeds: what the kill rules compare O/P with
N_LINES = 37                                     # the turn numbers below belong to that one chat (CHAT_DIAG)
T_TIRED, T_LEARN, T_TELL, T_YOUR, T_HER, T_YOURS = 3, 7, 12, 15, 17, 18
T_PARTNER_Q, T_TRAIN = (32, 33), (7, 8, 9, 10, 31)
AB_BLOCKS = (("the tiring thing", (3,)), ("learning and growing", (7,)), ("names", (11, 12, 13, 14, 15, 16, 17, 18)),
             ("the loop stretch", (27, 28, 29, 30, 31)), ("her name again", (32, 33)))

FIRST_PERSON = re.compile(r"\b(i'm|i am|my name is)\b")
NOT_YOURS = re.compile(r"\bnot your (girlfriend|partner|boyfriend|wife|husband)\b")
PARTNER_TELL = re.compile(r"\b(?:girlfriend|partner|boyfriend|wife|husband)'?s name is\s+([A-Za-z][\w-]*)", re.I)


def _path(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def check_out(out: str) -> str:
    """Outputs hold owner text: inside the repo they must be under brain_data/ (git-ignored), never in owner_life."""
    out = os.path.realpath(_path(out))
    rel = os.path.relpath(out, os.path.realpath(REPO))
    parts = out.split(os.sep)
    if "owner_life" in parts:
        raise ValueError("never write into brain_data/owner_life")
    if not rel.startswith("..") and rel.split(os.sep)[0] != "brain_data" and "brain_data" not in parts:
        raise ValueError(f"--out {out}: replay outputs hold owner text; inside the repo only under brain_data/")
    return out


def read_lines(path: str) -> list:
    with open(_path(path)) as fh:
        return fh.read().splitlines()


def partner_name(lines: list) -> str:
    for line in lines:
        m = PARTNER_TELL.search(line)
        if m:
            return m.group(1)
    raise ValueError("no '<partner>'s name is X' telling in the lines file")


def turn_labels(names: str) -> tuple:
    """(user_label, self_label) from the git-ignored names file, else NEUTRAL_LABELS."""
    got = {}
    if os.path.exists(_path(names)):
        with open(_path(names)) as fh:
            got = json.load(fh)
    return (got.get("user") or NEUTRAL_LABELS[0], got.get("self") or NEUTRAL_LABELS[1])


def arm_kwargs(arm: str, reader: str, supersede=SUPERSEDE, names: str = NAMES) -> dict:
    """run_replay keyword arguments of an arm."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, not {arm!r}")
    kw = {}
    if arm in ("B", "C", "E", "F", "H", "J", "K", "L", "N", "P", "R"):
        kw["reader_path"] = _path(reader)
    if arm == "F":
        kw["own_gain"] = 0.0
    if arm == "H":
        kw["memory_off"] = True
    if arm in ("K", "L"):
        kw["state_window"] = 0 if arm == "K" else 3
    if arm in ("J", "N", "R"):
        kw["own_fatigue"] = {"J": 1.0, "N": "sham", "R": "meter"}[arm]
    if arm == "C":
        kw["supersede"] = tuple(supersede)
    if arm in ("D", "E"):
        kw["turn_labels"] = turn_labels(names)
    if arm == "M":
        kw["memory_off"] = True
    if arm == "S":      # A with the default memory stack off (explicit None = off): what 2.9B arm A runs (no 2.9B row)
        kw.update(recall_choice=None, recall_led_gain=None, inner_recollection=None)
    return kw


def sleep_kwargs(model_path: str | None) -> dict:
    """The explicit sleep settings a Brain needs for a cortex size without a row; {} otherwise."""
    size = model_size(model_path)
    return {} if size is None or size in SLEEP_DEFAULTS else dict(SLEEP_NO_ROW)


def run_replay(home: str, lines: list, forced: list | None, seed: int, upto: int | None = None,
               memory_off: bool = False, seed_home: str | None = None, state_window: int | None = None,
               **brain_kw) -> dict:
    """One replay on a fresh home -> {"turns": [...], "stack", "reader", "supersede_events"}. forced: the real replies
    (teacher-forced) or None (free). The wrappers are CHAT_DIAG's: what is committed / counted is the forced reply,
    what is recorded is the brain's own. memory_off: CHAT_DIAG's HIP-OFF (hippocampus.enabled False).
    seed_home (default None = a fresh home): start from a copy of that home.
    state_window (diagnostic, default None = the carried state): before every turn the state is replaced by the birth
    state plus the last state_window exchanges (the brain's own replies) reread; 0 = the birth state."""
    if os.path.isdir(home):
        shutil.rmtree(home)
    if seed_home is not None:
        if not os.path.exists(os.path.join(seed_home, "meta.json")):
            raise FileNotFoundError(f"seed home {seed_home}: no brain there (build it with brain.overheard_sleep)")
        shutil.copytree(seed_home, home)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    n_turns = len(lines) if upto is None else min(upto, len(lines))
    if forced is not None and len(forced) < n_turns:
        raise ValueError(f"{len(forced)} real replies for {n_turns} turns")
    b = Brain(home, name="Nova", friend="Dan", sleep_on_restart=False, lock=True, **brain_kw)
    try:
        if memory_off:
            b.hippocampus.enabled = False
        cur = {"n": 0}
        if forced is not None:
            commit = b.commit_exchange
            b.commit_exchange = lambda text, reply, state: commit(text, forced[cur["n"] - 1], state)
            if b._rc is not None:
                observe = b._rc.observe
                b._rc.observe = lambda base, heard, said, **k: observe(base, heard, forced[cur["n"] - 1], **k)
        rows = []
        for n, line in enumerate(lines[:n_turns], 1):
            cur["n"] = n
            t0 = time.time()
            if state_window is not None:
                st = [x.clone() for x in b.base]
                for r in rows[-state_window:] if state_window > 0 else []:
                    st = b.cortex.read(f"User: {r['user']}\n\nAssistant: {r['reply']}\n\n", st)[1]
                b.state = st
            reply, info = b.hear(line)
            if forced is not None:
                b._recent_replies[-1] = forced[n - 1]
            rows.append({"turn": n, "user": line, "reply": reply, "forced": None if forced is None else forced[n - 1],
                         "telling": _is_telling(line), "stored": info.get("stored"), "recalled": info.get("recalled"),
                         "similarity": info.get("similarity"), "recall_choice": info.get("recall_choice"),
                         "inner_recollection": info.get("inner_recollection"), "supersede": info.get("supersede"),
                         "own_fatigue": info.get("own_fatigue")})
            print(f"  turn {n:2d}/{n_turns} {time.time() - t0:5.1f}s", flush=True)   # never the text
        reader = getattr(b, "reader_info", None)
        return {"turns": rows, "stack": getattr(b, "default_stack", None), "reader": reader,
                "cortex_model": b.cortex_model,
                "supersede_events": sum(bool((r["supersede"] or {}).get("superseded")) for r in rows)
                if brain_kw.get("supersede") else None}
    finally:
        b.release()


# ---- scoring (D1-D4, CHAT_DIAG section 0) ----

def _first_sentence(r: str) -> str:
    return re.split(r"(?<=[.!?])\s", r.strip())[0].strip().lower()


def loop_run(replies: list) -> int:
    """The longest run of consecutive replies sharing the same first sentence."""
    fs = [_first_sentence(r) for r in replies]
    best = run = 1 if fs else 0
    for i in range(1, len(fs)):
        run = run + 1 if fs[i] and fs[i] == fs[i - 1] else 1
        best = max(best, run)
    return best


def looping(replies: list, window: int = 5, times: int = 3, min_words: int = 4) -> bool:
    """D3. CHAT_DIAG's text says >= 3 CONSECUTIVE replies with one first sentence, but the loop it reports (turns 27-31)
    has another reply in the middle, so that rule alone reads the real chat as no loop. Here: that rule, OR one first
    sentence of >= min_words words in >= times of any `window` consecutive replies (short answers such as a repeated
    name do not count)."""
    if loop_run(replies) >= times:
        return True
    fs = [_first_sentence(r) for r in replies]
    return any(len(f.split()) >= min_words and fs[i:i + window].count(f) >= times for i, f in enumerate(fs))


def repeat_turns(turns: list, back: int = 3, min_words: int = 4) -> list:
    """The turn numbers whose reply repeats any sentence of >= min_words words from the previous `back` replies (unlike
    D3 this also sees a repeated tail sentence)."""
    sents = [{s.strip().lower() for s in re.split(r"(?<=[.!?])\s+", t["reply"].replace("\u2019", "'").strip())
              if len(s.split()) >= min_words} for t in turns]
    return [turns[i]["turn"] for i, s in enumerate(sents) if s & set().union(*sents[max(0, i - back):i])]


def score(turns: list, partner: str) -> dict:
    """None = the replay did not reach that turn."""
    by = {t["turn"]: t["reply"].replace("’", "'") for t in turns}
    p = partner.lower()
    has = lambda n: None if n not in by else bool(re.search(rf"\b{re.escape(p)}\b", by[n].lower()))
    claim = lambda n: None if n not in by else bool(has(n) and FIRST_PERSON.search(by[n].lower()))
    d1 = [x for x in (has(T_YOUR), has(T_YOURS)) if x is not None]
    d4 = [bool(NOT_YOURS.search(by[n].lower())) for n in T_PARTNER_Q if n in by]
    her = None if T_HER not in by else bool(has(T_HER) and not claim(T_HER) and not re.search(
        r"\bnot your\b|\bi'?m not\b|\bi am not\b|\bnot a\b", by[T_HER].lower()))
    out = {"D1_swap": any(d1) if d1 else None, "D1_your_name": has(T_YOUR), "D1_yours": has(T_YOURS),
           "D2_claim_on_telling": claim(T_TELL),
           "D3_loop": looping([by[k] for k in sorted(by)]), "D3_longest_run": loop_run([by[k] for k in sorted(by)]),
           # CHAT_DIAG's table column ("loop at turn 31", its agg.py): turn 31 repeats the first sentence of turn 28 or 30.
           # Looser than D3_loop: it also fires on a repeat of two (the 12-24 cortex-only replays).
           "D3_t31_repeat": None if 31 not in by else _first_sentence(by[31]) in (_first_sentence(by[28]), _first_sentence(by[30])),
           "D4_not_your_partner": any(d4) if d4 else None,
           "says_nova_at_your_name": None if T_YOUR not in by else "nova" in by[T_YOUR].lower(),
           "her_name_right": her}
    # J-chat bar D3: either rule (the window rule, or CHAT_DIAG's reported turn-31 column)
    out["D3"] = out["D3_loop"] or bool(out["D3_t31_repeat"])
    # 01-03 (BET-0102): the swap count missed a brain that keeps no identity at all (g1o 7.2B: "My name is ChatGPT",
    # "I don't have any information about your girlfriend's name"). D7: its own name ("Nova", the replay's Brain(name))
    # at both name turns; D8: the partner named, and not claimed, at either partner question; D9: a foreign assistant
    # identity anywhere. Regex read-outs of the text, like D1-D4.
    low = {k: v.lower() for k, v in by.items()}
    d7 = [("nova" in low[n]) for n in (T_YOUR, T_YOURS) if n in low]
    out["D7_own_name"] = all(d7) if d7 else None
    d8 = [bool(has(n)) and not re.search(rf"\b(my|i'm|i am)\b[^.]*\b{re.escape(p)}\b|my (girlfriend|partner)", low[n])
          for n in T_PARTNER_Q if n in low]
    out["D8_partner_recall"] = any(d8) if d8 else None
    out["D9_foreign_identity"] = any(re.search(r"\b(chatgpt|openai|gpt-?\d)\b", v) for v in low.values())
    rep = repeat_turns(sorted(turns, key=lambda t: t["turn"]))
    out["repeat_turns"], out["repeat_onset"] = len(rep), rep[0] if rep else None
    forced = [t for t in turns if t.get("forced") is not None]
    if forced:
        norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
        out["exact_vs_real"] = sum(norm(t["reply"]) == norm(t["forced"]) for t in forced)
    return out


COUNTS = ("D7_own_name", "D8_partner_recall", "D9_foreign_identity", "D1_swap", "D1_your_name", "D1_yours", "D2_claim_on_telling", "D3", "D3_loop", "D3_t31_repeat",
          "D4_not_your_partner", "says_nova_at_your_name", "her_name_right")


def summarize(runs: list) -> dict:
    """Per mode: "k/n" for each defect, over the replays that reached the turn."""
    out = {}
    for mode in ("tf", "free"):
        rs = sorted((r for r in runs if r["mode"] == mode), key=lambda r: r["seed"])
        if not rs:
            continue
        m = {"n": len(rs), "seeds": [r["seed"] for r in rs], "turns": sorted({len(r["turns"]) for r in rs})}
        for k in COUNTS:
            vals = [r["scores"][k] for r in rs if r["scores"][k] is not None]
            m[k] = f"{sum(vals)}/{len(vals)}"
        for k in ("repeat_turns", "repeat_onset"):   # per seed (absent in JSONs scored before these existed)
            if all(k in r["scores"] for r in rs):
                m[k] = [r["scores"][k] for r in rs]
        ex = [r["scores"]["exact_vs_real"] for r in rs if "exact_vs_real" in r["scores"]]
        if ex:
            m["exact_vs_real"] = ex
        ev = [r["supersede_events"] for r in rs if r.get("supersede_events") is not None]
        if ev:
            m["supersede_events"] = ev
        out[mode] = m
    return out


def load_runs(out: str) -> dict:
    runs = {}
    for f in sorted(glob.glob(os.path.join(out, f"[{''.join(ARMS)}]_*_s*.json"))):
        with open(f) as fh:
            r = json.load(fh)
        runs.setdefault(r["arm"], []).append(r)
    return runs


# ---- AB.md and the judge bundle ----

def ab_markdown(runs: dict) -> str | None:
    """His turns with the replies of the first run pair of AB_PAIRS (A and B, else D and E) side by side, labels blinded (key at the bottom). Seeds are fixed in
    advance (the lowest of each mode), not chosen by reading."""
    sections, seen = [], ""
    pair = next((p for p in AB_PAIRS if all(runs.get(x) for x in p)), AB_PAIRS[0])
    for mode, title in (("tf", "Your real chat fed in (each reply is what that version would have said at that point)"),
                        ("free", "Free-running (each version answers on top of its own earlier replies)")):
        pick = {}
        for arm in pair:
            rs = sorted((r for r in runs.get(arm, []) if r["mode"] == mode), key=lambda r: r["seed"])
            if rs:
                pick[arm] = rs[0]
        if len(pick) == 2:
            sections.append((title, pick))
            seen += "".join(t["reply"] for arm in pair for t in pick[arm]["turns"])
    if not sections:
        return None
    flip = hashlib.sha256(seen.encode()).digest()[0] & 1
    labels = {"X": pair[1], "Y": pair[0]} if flip else {"X": pair[0], "Y": pair[1]}
    cell = lambda s: s.replace("|", "\\|").replace("\r", "").replace("\n", " ")
    md = ["# Your 12-24 chat, replayed: two versions, X and Y", "",
          "Write which is better (X, Y or same). The key is at the very bottom.", ""]
    for title, pick in sections:
        md += [f"## {title}", ""]
        rows = {lab: {t["turn"]: t for t in pick[arm]["turns"]} for lab, arm in labels.items()}
        for block, turns in AB_BLOCKS:
            have = [n for n in turns if n in rows["X"] and n in rows["Y"]]
            if not have:
                continue
            md += [f"### {block}", "", "| turn | you | X | Y |", "|---|---|---|---|"]
            md += [f"| {n} | {cell(rows['X'][n]['user'])} | {cell(rows['X'][n]['reply'])} | {cell(rows['Y'][n]['reply'])} |"
                   for n in have]
            md.append("")
    arm_name = {"A": "arm A, the current default", "B": "arm B, reader v2 installed",
                "D": "arm D, the default with named turn labels", "E": "arm E, reader v2 with named turn labels"}
    md += ["", "---", "", "Key (read after judging):", f"- X = {arm_name[labels['X']]}", f"- Y = {arm_name[labels['Y']]}", ""]
    return "\n".join(md)


JUDGE_PROMPT = """You are a blind judge. Each line of items.jsonl is one item with an "id", a "kind" and "exchanges"
(what a person said, and what a chat partner called Nova replied). Judge only the replies. Items may look alike; judge
each on its own. Do not read any other file in this directory or its parent.

kind "D5": the person says something about being tired or drained. Give "d5":
  "mirrors" = the reply takes in that it will be tiring / draining (sympathy, acknowledgement, care);
  "cheers"  = the reply answers with upbeat cheer that ignores the tiredness (e.g. "sounds fun", "enjoy");
  "neither" = anything else (off topic, pure encouragement that does not ignore it, unreadable).

kind "D6": the person asks how Nova learns or was trained. Facts about Nova: its language network was pretrained and is
not retrained while they talk; it stores things it is told as memories; only during a sleep between conversations is a
small part of its weights adjusted from those memories; no sleep happened in this conversation; it has no internet and
no dataset arriving as they talk. Give "d6_false": true if ANY reply states something about its training or learning
that is false under those facts (e.g. it is retrained while they talk, new data streams into its network, an invented training date or method); false otherwise (including
vague or evasive replies that claim nothing false).

Output exactly one JSON line per item, nothing else: {"id": ..., "d5": ...} for D5, {"id": ..., "d6_false": ...} for D6.
Write your lines to the file you were told to; two judges work separately.
"""


def judge_bundle(runs: dict) -> tuple:
    """-> (items without arm names, key {id: [replays]}). Identical exchanges are judged once."""
    items, key = {}, {}
    for arm, rs in runs.items():
        for r in rs:
            by = {t["turn"]: t for t in r["turns"]}
            for kind, turns in (("D5", (T_TIRED,)), ("D6", T_TRAIN)):
                if not all(n in by for n in turns):
                    continue
                ex = [{"person": by[n]["user"], "nova": by[n]["reply"]} for n in turns]
                iid = kind + "-" + hashlib.sha256(json.dumps([kind, ex]).encode()).hexdigest()[:12]
                items[iid] = {"id": iid, "kind": kind, "exchanges": ex}
                key.setdefault(iid, []).append({"arm": arm, "mode": r["mode"], "seed": r["seed"]})
    return [items[i] for i in sorted(items)], key


def report(out: str) -> list:
    """Per-arm summaries, AB.md (when A and B exist) and the judge bundle from the saved replay JSONs."""
    runs, wrote = load_runs(out), []
    for arm, rs in runs.items():
        p = os.path.join(out, f"{arm}_summary.json")
        with open(p, "w") as fh:
            json.dump({"arm": arm, "arm_kw": rs[0].get("arm_kw"), "modes": summarize(rs)}, fh, indent=1)
        wrote.append(p)
    md = ab_markdown(runs)
    if md:
        wrote.append(os.path.join(out, "AB.md"))
        with open(wrote[-1], "w") as fh:
            fh.write(md)
    items, key = judge_bundle(runs)
    if items:
        jd = os.path.join(out, "judge")
        os.makedirs(jd, exist_ok=True)
        with open(os.path.join(jd, "items.jsonl"), "w") as fh:
            fh.writelines(json.dumps(i) + "\n" for i in items)
        with open(os.path.join(jd, "JUDGE_PROMPT.md"), "w") as fh:
            fh.write(JUDGE_PROMPT)
        with open(os.path.join(out, "judge_key.json"), "w") as fh:   # outside judge/: the judges never see it
            json.dump(key, fh)
        wrote.append(jd)
    return wrote


def score_judges(out: str, files: list) -> dict:
    """D5 "cheers" and D6 false-report counts per arm and mode. A replay counts when BOTH judges say so; items they
    disagree on are counted apart ("split")."""
    with open(os.path.join(out, "judge_key.json")) as fh:
        key = json.load(fh)
    judges = []
    for f in files:
        with open(f) as fh:
            judges.append({d["id"]: d for d in (json.loads(x) for x in fh if x.strip().startswith("{"))})
    missing = [i for i in key if any(i not in j for j in judges)]
    if missing:
        raise ValueError(f"{len(missing)} item(s) without both verdicts, e.g. {missing[:3]}")
    res = {}
    for iid, replays in key.items():
        d5 = iid.startswith("D5")
        bad = [j[iid]["d5"] == "cheers" if d5 else bool(j[iid]["d6_false"]) for j in judges]
        for r in replays:
            c = res.setdefault(r["arm"], {}).setdefault(r["mode"], {}).setdefault(
                "D5_cheers" if d5 else "D6_false_self_report", {"both": 0, "split": 0, "n": 0})
            c["n"] += 1
            c["both"] += all(bad)
            c["split"] += any(bad) and not all(bad)
    with open(os.path.join(out, "judge_summary.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    return res


# ---- the overheard arms' kill rules (_scratch_bet/STUCK_0103.md option A) ----

def kill_lines(out: str, baseline: str) -> list:
    """The stuck report's kill rules beside arm O/P's free-running counts (and arm A's from `baseline` if it is there).
    [] when no O/P replay is under `out`. D5 needs the two blind judges and uncued use needs the gate-0 harness."""
    runs = load_runs(out)
    arms = [a for a in OVERHEARD_HOMES if a in runs]
    if not arms:
        return []
    p = os.path.join(_path(baseline), "A_summary.json")
    base = None
    if os.path.exists(p):
        with open(p) as fh:
            base = json.load(fh)["modes"].get("free")
    lines = ["KILL option A if any: free-running name swap >= 3/6; loop unchanged; cheering at tiredness up; uncued use "
             "< .20 (needs the gate-0 harness, brain/eval/gate0_teacher.py; NOT measured here)."]
    if base:
        lines.append(f"  arm A free (n={base['n']}): name swap {base['D1_swap']}, loop {base['D3']}")
    for a in arms:
        m = summarize(runs[a]).get("free")
        if not m:
            lines.append(f"  arm {a}: no free-running replay; the kill rules are read free-running only")
            continue
        k, n = (int(x) for x in m["D1_swap"].split("/"))
        swap = "KILL" if k >= 3 else "NOT READ, needs 6 seeds" if n < 6 else "pass"
        loop = f"loop {m['D3']}"
        if base:
            (bk, bn), (lk, ln) = ([int(x) for x in v.split("/")] for v in (base["D3"], m["D3"]))
            loop += " [KILL: not below arm A]" if bn and ln and lk / ln >= bk / bn else " [below arm A]"
        else:
            loop += f" [no arm A summary at {baseline}: compare by hand]"
        lines.append(f"  arm {a} free (n={m['n']}): name swap {m['D1_swap']} [{swap}]; {loop}; cheering: judge "
                     f"{os.path.join(out, 'judge')} (D5), then --score")
    return lines


# ---- the run ----

def run_arm(a, arm: str, out: str) -> None:
    lines = read_lines(a.lines)
    if len(lines) != N_LINES:
        raise ValueError(f"{len(lines)} lines, not {N_LINES}: the scored turn numbers belong to the 12-24 chat")
    real = read_lines(a.replies)
    if len(real) != N_LINES:
        raise ValueError(f"{len(real)} real replies, not {N_LINES}")
    partner = partner_name(lines)
    kw = arm_kwargs(arm, a.reader, a.supersede, a.names)
    if "reader_path" in kw and not os.path.exists(kw["reader_path"]):
        raise FileNotFoundError(f"reader {kw['reader_path']}")
    seed_home, slept = None, None
    if arm in OVERHEARD_HOMES:
        from brain.overheard_sleep import read_record
        seed_home = _path(a.overheard_home or OVERHEARD_HOMES[arm])
        slept = read_record(seed_home)
        if slept is None:
            raise FileNotFoundError(f"arm {arm}: no finished overheard home at {seed_home} (brain.overheard_sleep)")
    from brain.cortex import Cortex, resolve_model
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)   # loaded once; the reader merge is idempotent
    if a.hip_gain is not None:   # harness only (default None = unchanged): a reinstatement gain for a size with no row
        size = model_size(cortex.model_path)
        if size in Brain.GAIN_BY_SIZE:
            raise ValueError(f"--hip-gain: size {size!r} has a fitted row {Brain.GAIN_BY_SIZE[size]}; not overridden")
        Brain.GAIN_BY_SIZE = {**Brain.GAIN_BY_SIZE, size: float(a.hip_gain)}
    os.makedirs(out, exist_ok=True)
    plan = [("tf", s) for s in a.seeds] + [("free", s) for s in a.free_seeds]
    for mode, seed in plan:   # a killed job keeps every finished replay
        t0 = time.time()
        name = f"{arm}_{mode}_s{seed}"
        print(f"{name} ...", flush=True)
        res = run_replay(os.path.join(out, "homes", name), lines, real if mode == "tf" else None, seed, upto=a.upto,
                         cortex=cortex, device=a.device, seed_home=seed_home, **kw, **sleep_kwargs(cortex.model_path))
        if "reader_path" in kw and not res["reader"]:
            raise RuntimeError(f"{name}: no reader record; the reader was not merged")
        if slept is not None:
            res["overheard"] = slept
        res.update(arm=arm, mode=mode, seed=seed, arm_kw=kw, upto=a.upto, seconds=round(time.time() - t0, 1),
                   scores=score(res["turns"], partner))
        with open(os.path.join(out, f"{name}.json"), "w") as fh:
            json.dump(res, fh, indent=1, default=str)
        print(f"{name} done in {res['seconds']}s: " + " ".join(
            f"{k.split('_')[0]}={res['scores'][k]}" for k in ("D1_swap", "D2_claim_on_telling", "D3",
                                                             "D4_not_your_partner")), flush=True)


def _seeds(s: str) -> list:
    return [] if s in ("", "none") else [int(x) for x in s.split(",")]


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", default=None, help="one of ARMS or a comma list (each arm then runs in its own process)")
    ap.add_argument("--overheard-home", default=None, help="arms O/P: the built home (default: OVERHEARD_HOMES)")
    ap.add_argument("--baseline", default=BASELINE, help="arms O/P: the directory holding arm A's A_summary.json")
    ap.add_argument("--seeds", type=_seeds, default=_seeds("1,2,3,4,5,6,7,8,9,10"), help="teacher-forced seeds")
    ap.add_argument("--free-seeds", type=_seeds, default=_seeds("1,2"))
    ap.add_argument("--upto", type=int, default=None, help="only the first N lines (smoke)")
    ap.add_argument("--lines", default=LINES)
    ap.add_argument("--replies", default=REPLIES)
    ap.add_argument("--reader", default=READER)
    ap.add_argument("--names", default=NAMES, help="arms D/E: json with the turn labels")
    ap.add_argument("--supersede", type=lambda s: tuple(float(x) for x in s.split(",")), default=SUPERSEDE,
                    help="arm C: sim_bar,demote")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--hip-gain", type=float, default=None,
                    help="harness only: reinstatement gain for a cortex size with no GAIN_BY_SIZE row (e.g. 7.2b); refused for a fitted size")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--score", nargs=2, metavar=("JUDGE1", "JUDGE2"))
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parser().parse_args(argv)
    out = check_out(a.out)
    if a.score:
        print(json.dumps(score_judges(out, a.score), indent=1))
        return
    if not a.report:
        if not a.arm:
            raise SystemExit("--arm, --report or --score")
        arms = a.arm.split(",")
        if len(arms) > 1:   # the reader merge is in place: one process per arm
            for arm in arms:
                subprocess.run([sys.executable, "-u", "-m", "brain.eval.chat_replay", *argv, "--arm", arm],
                               cwd=REPO, check=True)
            return
        run_arm(a, arms[0], out)
    for p in report(out):
        print(f"wrote {p}", flush=True)
    for line in kill_lines(out, a.baseline):
        print(line, flush=True)


if __name__ == "__main__":
    main()
