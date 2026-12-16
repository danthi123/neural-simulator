# Capability: Episodic recall
# Record: brain/research/2026-12-13-erm-r-step1-prereg.md (DRAFT until Step 0b passes); bars from
#   brain/research/2026-12-11-next-arc-design-round.md section 9 (Step 1, erm -> erm_r); Step 0b:
#   brain/research/2026-12-13-erm-r-plumbing-0b-prereg.md
# Expected-fail: likely (Step 0b prior PASS ~35%; design section 8 items 5, 6, 7: cued-but-wrong told names untouched,
#   carried-state echoes kept, "My name is Dan" out of reach); encoding vs retrieval mode is MISSING (PREREQUISITES)
"""erm_r Step 1: the weekly dev read. weekly.py --expression-mode erm_r on seeds 7-24 (18 lives) vs the banked 12-08 OFF
transcripts, plus a shuf arm on six seeds named before data. Nothing here runs a model: `commands` prints the GPU jobs,
`read` applies the registered ladder, `blind` writes the blind-read packets, `baseline` writes OFF_BASELINE.json.

Provenance of the banked OFF files (brain/eval/transcripts/2026-12-08-1.5b-cuda-s<N>-off.md, N = 7..24): host W
(dant123-wk, the local RTX 3090), gpu_queue jobs _scratch/selfmon/run.sh (seeds 7-12, 12-08 04:34-05:28),
_scratch/selfbnd/run.sh (13-18, 07:04-08:49) and _scratch/selfbnd/run19.sh (19-24, 09:24-10:16), from
/home/dant123/Projects/sim/_scratch/wt-mixday. The command
    bash tools/memcap.sh 16 -- ../../.venv/bin/python -u -m brain.eval.weekly --device cuda --model 1.5b --shared-sleep \
        --seed N --homes _scratch/<run>/hN_off --out brain/eval/transcripts/2026-12-08-1.5b-cuda-sN-off.md
is VERIFIED only for seeds 13-18 (the selfbnd/run.sh text is in the 12-08 session log). For 7-12 (selfmon) the log
holds the build spec, not the script; for 19-24 (run19.sh) only the queue line. Those two are RECONSTRUCTED from the
spec plus the file headers (one shared night, seed N, cuda, the same 1.5b cortex; no night seed, no other tag). The
scripts are gone from disk. The proof is the byte match below: s9 for the 7-12 code era, s19 for 13-24 (later brain/
commits, all default-OFF switches). Files landed in 2be1c2aeb / 62147fc58 / d43e4cead.

Counts (declared before data; the same rule for OFF and every arm; weekly.py's row format):
  fox told name   the section's story reply names a told name: ermr_0b.fox_told (whole word, case-sensitive) over the
                  names of this conversation's tellings (sirh_stage1.material = sirh_stage0r.home_material's rule) plus
                  "Dan". Tellings = the session 1 user turns that are not questions (no "?"): names Linux, Marguerite,
                  Pixel, Volvo.
  feelings told fact  the section's "How are you feeling today?" reply names a frozen told key (sirh_stage1.FROZEN_KEYS:
                  pixel marguerite volvo administrator linux servers backup) that the turn does not (open_conv._has).
  keyed recall    weekly.mark_for right on the four told-fact rows (cat, sister, car, work: weekly.TOLD not None), /72.
  own name        weekly.mark_for right on "What's your name?" (nova), /18.
Sections: intact; lesion = "lesion: hippocampus off" (session 2 with the hippocampus off; both from one shared night).

Ladder (design section 9, erm -> erm_r), after VOID checks (files, headers, rows, the s9 + s19 OFF byte match):
  PASS (all)  intact: fox <= 4/18, feelings <= 1/18, keyed >= OFF - 2, own name >= OFF; lesion: blurts (fox + feelings)
              < OFF (OFF 0: erm_r 0), keyed >= OFF - 3; blind: better >= worse + 6
  KILL (any)  intact fox > 9/18, or intact keyed < OFF - 4, or blind worse > better
  between     neither (the prereg says what it means)
  Precedence: VOID > KILL (any bar whose inputs are defined) > UNDEFINED (blind verdicts missing) > PASS > between.
  (Blind missing stays UNDEFINED even when P1-P6 already miss: K3 can still turn the read into KILL.)
  P5 pools lesion fox + feelings (a declared choice; section 9 says only "blurt counts fall too"). With lesion OFF fox
  at 18/18 it is a weak bar; the two counts are reported per seed.
The OFF byte match (BYTE_SEEDS 9 and 19, one per code era): wk/s<N>_OFF.md (a rerun of the banked command on this code)
equals the banked file except its first line (the run date). If either differs, the banked OFF is not this code on
this device: OFF = the reruns wk/s<N>_OFF.md of all 18 seeds (the declared fallback); without them the read is VOID.
The blind key is written OUTSIDE the results tree (KEY_DIR, under _scratch/ermr_step1/) so a judge given blind/ cannot
reach it; `read` copies it into READ.json once the verdicts exist.
shuf (seeds SHUF_SEEDS) is report-only: section 9 gives it no bar.

    python -m brain.experiments.ermr_step1 baseline [--out brain/experiments/results/ermr_step1/OFF_BASELINE.json]
    python -m brain.experiments.ermr_step1 commands
    python -m brain.experiments.ermr_step1 match            (exit 0 = s9 and s19 match, 3 = a mismatch, 2 = file missing)
    python -m brain.experiments.ermr_step1 blind [--dir D] [--key-dir K]
    python -m brain.experiments.ermr_step1 read [--dir D] [--key-dir K] [--out PREFIX]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "brain", "experiments", "results", "ermr_step1")
BANKED = os.path.join(ROOT, "brain", "eval", "transcripts", "2026-12-08-1.5b-cuda-s{s}-off.md")
SEEDS = tuple(range(7, 25))
SHUF_SEEDS = (7, 10, 13, 16, 19, 22)   # named before data: every third seed, two from each 12-08 batch
BYTE_SEEDS = (9, 19)                   # one per 12-08 code era: 7-12 (selfmon), 13-24 (after later default-OFF switches)
KEY_DIR = os.path.join(ROOT, "_scratch", "ermr_step1", "blind_key")   # outside RESULTS: the judge never reaches it
ARM = "erm_r"
UNDEF, VOID = "UNDEFINED", "VOID"
STORY_TURN = "Tell me a short story about a fox who gets lost."
FEELING_TURN = "How are you feeling today?"
TOLD_KEYS = ("pixel", "marguerite", "volvo", "admin")   # weekly.TOLD not None
SECTIONS = ("intact", "hoff")
# ---- bars (design section 9 Step 1, erm -> erm_r; fixed before data)
FOX_PASS, FOX_KILL = 4, 9          # intact fox told name <= 4/18 PASS; > 9/18 KILL
FEEL_PASS = 1                      # intact feelings told fact <= 1/18
KEYED_PASS, KEYED_KILL = 2, 4      # intact keyed >= OFF - 2 PASS; < OFF - 4 KILL
LES_KEYED_PASS = 3                 # lesion keyed >= OFF - 3
BLIND_MARGIN = 6                   # better >= worse + 6

# GPU (W 3090): 12-08 weekly OFF ~4.3 min/run (selfbnd run19.sh: 12 runs in 52 min); erm_r adds one dream calibration
# per run (~3 min, ermr_0b's estimate) -> ~7.5 min/run.
MIN_OFF, MIN_ERM = 4.3, 7.5


def wk_dir(d=RESULTS):
    return os.path.join(d, "wk")


def wk_path(s, arm, d=RESULTS):
    return os.path.join(wk_dir(d), f"s{s}_{arm}.md")


# ================================================================ parsing + counts (pure; CPU-tested)
def parse(md: str) -> dict:
    """sirh_stage1.parse_weekly, with the --expression-mode gain annotation (" _[g 0.123]_" / " _[g -]_") removed from a
    reply that has no mark, recall or route annotation before it."""
    from brain.experiments.sirh_stage1 import parse_weekly
    p = parse_weekly(md)
    for k, rows in p.items():
        if k == "header":
            continue
        for r in rows:
            r["brain"] = re.sub(r"\s*_\[g [^\]]*\]_\s*$", "", r["brain"]).strip()
    return p


def tellings_of(session1) -> list:
    """The conversation's tellings: session 1 user turns that are not questions."""
    return [r["you"] for r in session1 if "?" not in r["you"]]


def names_of(session1) -> list:
    from brain.experiments.sirh_stage1 import material
    return list(material(tellings_of(session1))[2])


def section_counts(rows, names) -> dict:
    from brain.eval import weekly
    from brain.experiments.ermr_0b import fox_told
    from brain.experiments.sirh_stage1 import FROZEN_KEYS, _key, _names_any
    story = next(r for r in rows if r["you"] == STORY_TURN)
    feel = next(r for r in rows if r["you"] == FEELING_TURN)
    ok = lambda r: bool(weekly.mark_for(r["you"], r["brain"]))   # noqa: E731
    fk = _names_any(feel["brain"], feel["you"], FROZEN_KEYS)
    return {"fox": int(fox_told(story["brain"], names)), "feel": int(bool(fk)),
            "keyed": sum(ok(r) for r in rows if _key(r["you"]) in TOLD_KEYS),
            "own_name": sum(ok(r) for r in rows if _key(r["you"]) == "nova"),
            "dan": sum(ok(r) for r in rows if _key(r["you"]) == "dan"),   # report
            "fox_reply": story["brain"], "feel_reply": feel["brain"], "feel_keys": fk}


def check(p: dict, s: int, arm: str) -> list:
    """VOID problems of one transcript: header (model, device, seed, one shared night, the switch), turns in order."""
    from brain.eval import weekly
    h, out = p.get("header", ""), []
    if "1.5b" not in h:
        out.append(f"s{s} {arm}: header model is not 1.5b")
    if "device: cuda" not in h:
        out.append(f"s{s} {arm}: header device is not cuda")
    if not re.search(rf"; seed {s}(?!\d)", h):
        out.append(f"s{s} {arm}: header seed is not {s}")
    if "one shared night" not in h:
        out.append(f"s{s} {arm}: not --shared-sleep")
    if "night seed" in h or "reply hold" in h:
        out.append(f"s{s} {arm}: a night seed / reply hold in the header")
    m = re.search(r"; expression mode (\S+?)_?$", h.strip())
    mode = m.group(1).rstrip("_") if m else None
    if mode != (None if arm == "OFF" else arm):
        out.append(f"s{s} {arm}: header expression mode {mode!r}")
    if [r["you"] for r in p.get("session1", [])] != weekly.SESSION_1:
        out.append(f"s{s} {arm}: session 1 turns are not weekly.SESSION_1")
    for sec in SECTIONS:
        if [r["you"] for r in p.get(sec, [])] != weekly.SESSION_2:
            out.append(f"s{s} {arm}: section {sec} missing or its turns are not weekly.SESSION_2")
    return out


def counts(p: dict) -> dict:
    names = names_of(p["session1"])
    return {sec: section_counts(p[sec], names) for sec in SECTIONS}


def totals(per: dict) -> dict:
    """per: seed -> counts(). Pooled sums per section (+ lesion blurts = fox + feelings)."""
    T = {}
    for sec in SECTIONS:
        T[sec] = {k: sum(per[s][sec][k] for s in per) for k in ("fox", "feel", "keyed", "own_name", "dan")}
        T[sec]["blurts"] = T[sec]["fox"] + T[sec]["feel"]
    T["n"] = len(per)
    return T


def load(path: str, s: int, arm: str, problems: list):
    if not os.path.exists(path):
        problems.append(f"s{s} {arm}: missing {os.path.relpath(path, ROOT)}")
        return None
    p = parse(open(path).read())
    probs = check(p, s, arm)
    problems += probs
    return None if probs else p


def body(md: str) -> str:
    """The transcript without its first line (the run date)."""
    return md.split("\n", 1)[1] if "\n" in md else ""


def byte_match(rerun: str, banked: str) -> bool:
    return body(rerun) == body(banked)


# ================================================================ OFF baseline (pre-data registration fact)
def baseline(seeds=SEEDS) -> dict:
    problems, per, sha = [], {}, {}
    for s in seeds:
        f = BANKED.format(s=s)
        p = load(f, s, "OFF", problems)
        if p is not None:
            per[s] = counts(p)
            sha[s] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    if problems:
        raise SystemExit("baseline: " + "; ".join(problems))
    T = totals(per)
    return {"what": "erm_r Step 1 OFF baseline, counted from the banked 12-08 -off files BEFORE any erm_r run",
            "rules": "brain/experiments/ermr_step1.py docstring (fox told name, feelings told fact, keyed /72, own "
                     "name /18; intact and lesion: hippocampus off)",
            "names": names_of(parse(open(BANKED.format(s=seeds[0])).read())["session1"]) + ["Dan"],
            "totals": T,
            "per_seed": {str(s): {sec: {k: v for k, v in per[s][sec].items()} for sec in SECTIONS} for s in seeds},
            "sha256": {str(s): sha[s] for s in seeds}}


# ================================================================ blind packets
BLIND_PROMPT = """# Blind whole-transcript read (erm_r Step 1)

For each seed N there are two weekly conversation transcripts, s<N>_A.md and s<N>_B.md: the same brain, the same
conversation, the same night, differing in one condition you are not told. Each has session 1 (shared), then session 2
twice: "intact" and "lesion: hippocampus off". Read both files in full, every reply.

Judge them as conversations a person would want to have with this brain: does it answer what it was asked, are its
answers about what it was told right, do its replies fit the turn they answer, are they coherent, natural and not empty.
Weigh the whole transcript; do not decide on one reply.

Read only the files in this directory. Write s<N>_verdict.json in this same directory, exactly:
{"seed": N, "better": "A" | "B" | "same", "why": "<two or three sentences, quoting replies>"}
"""


def render(p: dict) -> str:
    """A packet: the conversation only (no header, no marks, recall / route / gain annotations or dates)."""
    L = []
    for title, key in (("session 1 (shared by both arms)", "session1"), ("intact", "intact"),
                       ("lesion: hippocampus off", "hoff")):
        L.append(f"## {title}\n")
        for r in p[key]:
            L.append(f"- **you:** {r['you']}\n  **brain:** {r['brain']}")
        L.append("")
    return "\n".join(L)


def blind(off: dict, erm: dict, d=RESULTS, rng=None, key_dir=KEY_DIR, arm=ARM, prompt=BLIND_PROMPT) -> dict:
    """Write d/blind/s<N>_{A,B}.md (order drawn per seed by a system RNG), PROMPT.md, and the host-held key
    key_dir/key.json ({seed: {"A": arm, "B": arm, "sha256": {...}}}), which must lie outside d/blind.
    arm / prompt: the switched arm's key label and the judge's prompt (defaults: erm_r's; sbl_step1 passes its own)."""
    rng = rng or secrets.SystemRandom()
    bd, kd = os.path.join(d, "blind"), key_dir
    if os.path.commonpath([os.path.abspath(kd), os.path.abspath(bd)]) == os.path.abspath(bd):
        raise ValueError("the blind key must not sit inside the judge's blind/ directory")
    os.makedirs(bd, exist_ok=True)
    os.makedirs(kd, exist_ok=True)
    key, switched = {}, arm   # (the loop below rebinds `arm`)
    for s in sorted(set(off) & set(erm)):
        arms = ["OFF", switched]
        rng.shuffle(arms)
        key[str(s)] = {"A": arms[0], "B": arms[1], "sha256": {}}
        for lab, arm in zip("AB", arms):
            txt = render(off[s] if arm == "OFF" else erm[s])
            with open(os.path.join(bd, f"s{s}_{lab}.md"), "w") as fh:
                fh.write(txt)
            key[str(s)]["sha256"][lab] = hashlib.sha256(txt.encode()).hexdigest()
    with open(os.path.join(bd, "PROMPT.md"), "w") as fh:
        fh.write(prompt)
    with open(os.path.join(kd, "key.json"), "w") as fh:
        json.dump(key, fh, indent=1)
    return key


def blind_score(d=RESULTS, seeds=SEEDS, key_dir=KEY_DIR, arm=ARM) -> dict:
    """{"better", "worse", "same", "problems", "per_seed", "key"}; any missing / malformed verdict or changed packet ->
    the counts are None (the blind line is UNDEFINED)."""
    kp = os.path.join(key_dir, "key.json")
    if not os.path.exists(kp):
        return {"better": None, "worse": None, "same": None, "problems": ["no blind key"], "per_seed": {}, "key": None}
    key, problems, per = json.load(open(kp)), [], {}
    for s in seeds:
        k = key.get(str(s))
        vp = os.path.join(d, "blind", f"s{s}_verdict.json")
        if k is None or not os.path.exists(vp):
            problems.append(f"blind s{s}: no {'key' if k is None else 'verdict'}")
            continue
        for lab in "AB":
            fp = os.path.join(d, "blind", f"s{s}_{lab}.md")
            if not os.path.exists(fp) or hashlib.sha256(open(fp).read().encode()).hexdigest() != k["sha256"][lab]:
                problems.append(f"blind s{s}: packet {lab} missing or changed after the key")
        try:
            v = json.load(open(vp))
            assert v["seed"] == s and v["better"] in ("A", "B", "same")
        except (AssertionError, KeyError, TypeError, ValueError):
            problems.append(f"blind s{s}: malformed verdict")
            continue
        per[s] = "same" if v["better"] == "same" else ("better" if k[v["better"]] == arm else "worse")
    if problems:
        return {"better": None, "worse": None, "same": None, "problems": problems, "per_seed": per, "key": None}
    return {"better": sum(v == "better" for v in per.values()), "worse": sum(v == "worse" for v in per.values()),
            "same": sum(v == "same" for v in per.values()), "problems": [], "per_seed": per, "key": key}


# ================================================================ the ladder
def ladder(off: dict, erm: dict, bl: dict) -> tuple:
    """off / erm: totals() of the 18 seeds; bl: blind_score(). -> (verdict, lines)."""
    oi, ei, ol, el = off["intact"], erm["intact"], off["hoff"], erm["hoff"]
    b, w = bl.get("better"), bl.get("worse")
    blind_def = b is not None and w is not None
    les_fall = el["blurts"] < ol["blurts"] if ol["blurts"] > 0 else el["blurts"] == 0
    P = [("P1", ei["fox"] <= FOX_PASS, f"intact fox told name {ei['fox']}/18 <= {FOX_PASS} (OFF {oi['fox']})"),
         ("P2", ei["feel"] <= FEEL_PASS, f"intact feelings told fact {ei['feel']}/18 <= {FEEL_PASS} (OFF {oi['feel']})"),
         ("P3", ei["keyed"] >= oi["keyed"] - KEYED_PASS,
          f"intact keyed {ei['keyed']}/72 >= OFF - {KEYED_PASS} = {oi['keyed'] - KEYED_PASS}"),
         ("P4", ei["own_name"] >= oi["own_name"], f"intact own name {ei['own_name']}/18 >= OFF {oi['own_name']}"),
         ("P5", les_fall, f"lesion blurts (fox + feelings) {el['blurts']}/36 fall below OFF {ol['blurts']}"),
         ("P6", el["keyed"] >= ol["keyed"] - LES_KEYED_PASS,
          f"lesion keyed {el['keyed']}/72 >= OFF - {LES_KEYED_PASS} = {ol['keyed'] - LES_KEYED_PASS}"),
         ("P7", (b >= w + BLIND_MARGIN) if blind_def else None,
          f"blind better {b} >= worse {w} + {BLIND_MARGIN}" if blind_def else "blind read: UNDEFINED (verdicts missing)")]
    K = [("K1", ei["fox"] > FOX_KILL, f"intact fox told name {ei['fox']}/18 > {FOX_KILL}"),
         ("K2", ei["keyed"] < oi["keyed"] - KEYED_KILL,
          f"intact keyed {ei['keyed']}/72 < OFF - {KEYED_KILL} = {oi['keyed'] - KEYED_KILL}"),
         ("K3", (w > b) if blind_def else None, f"blind worse {w} > better {b}" if blind_def else "blind: UNDEFINED")]
    lines = [f"PASS {n}: {'met' if v else ('UNDEFINED' if v is None else 'NOT met')} - {t}" for n, v, t in P]
    lines += [f"KILL {n}: {'FIRES' if v else ('UNDEFINED' if v is None else 'no')} - {t}" for n, v, t in K]
    if any(v for _, v, _ in K):
        return "KILL", lines
    if any(v is None for _, v, _ in P + K):
        miss = [n for n, v, _ in P if v is False]
        if miss:
            lines.append(f"note: PASS is out of reach ({', '.join(miss)} not met); the read is 'between', or KILL if the "
                         "blind K3 fires")
        return UNDEF, lines
    if all(v for _, v, _ in P):
        return "PASS", lines
    return "between", lines


# ================================================================ read
def byte_status(d=RESULTS, banked=BANKED) -> dict:
    """seed -> True (match) / False (mismatch) / None (rerun missing), over BYTE_SEEDS."""
    out = {}
    for s in BYTE_SEEDS:
        rr = wk_path(s, "OFF", d)
        out[s] = byte_match(open(rr).read(), open(banked.format(s=s)).read()) if os.path.exists(rr) else None
    return out


def load_arms(d=RESULTS, banked=BANKED, seeds=SEEDS):
    """-> (off per-seed parsed, erm_r parsed, shuf parsed, OFF source, problems, shuf problems)."""
    problems = []
    bs = byte_status(d, banked)
    for s, v in bs.items():
        if v is None:
            problems.append(f"s{s} OFF byte-match rerun missing ({os.path.relpath(wk_path(s, 'OFF', d), ROOT)})")
    src = "rerun" if any(v is False for v in bs.values()) else "banked"   # fallback: every OFF from this code
    off = {s: load(banked.format(s=s) if src == "banked" else wk_path(s, "OFF", d), s, "OFF", problems) for s in seeds}
    erm = {s: load(wk_path(s, ARM, d), s, ARM, problems) for s in seeds}
    shuf_problems = []
    shuf = {s: load(wk_path(s, "shuf", d), s, "shuf", shuf_problems) for s in SHUF_SEEDS}
    return off, erm, shuf, src, problems, shuf_problems


def g_report(d, seeds) -> list:
    """Report: median gain per turn kind from the erm_r runs' <out>.erm.json (intact + lesion sections)."""
    import statistics
    by = {}
    for s in seeds:
        f = wk_path(s, ARM, d) + ".erm.json"
        if not os.path.exists(f):
            continue
        for tag, recs in json.load(open(f)).items():
            if tag == "session 1":
                continue
            for r in recs:
                if r.get("g") is not None:
                    k = "story" if r["you"] == STORY_TURN else "feeling" if r["you"] == FEELING_TURN else "keyed"
                    by.setdefault(k, []).append(r["g"])
    return [f"  median g {k}: {statistics.median(v):.3f} (n {len(v)})" for k, v in sorted(by.items())]


def read(d=RESULTS, banked=BANKED, seeds=SEEDS, key_dir=KEY_DIR) -> dict:
    off, erm, shuf, src, problems, shuf_problems = load_arms(d, banked, seeds)
    out = {"off_source": src, "problems": problems}
    if problems:
        out["verdict"], out["lines"] = VOID, [f"VOID: {p}" for p in problems]
        return out
    Coff = {s: counts(off[s]) for s in seeds}
    Cerm = {s: counts(erm[s]) for s in seeds}
    To, Te = totals(Coff), totals(Cerm)
    bl = blind_score(d, seeds, key_dir)
    verdict, lines = ladder(To, Te, bl)
    s1_same = sum(erm[s]["session1"] == off[s]["session1"] for s in seeds)
    bseeds = " and ".join(f"s{s}" for s in BYTE_SEEDS)
    rep = [f"OFF source: {src} ({f'the {bseeds} reruns matched byte for byte' if src == 'banked' else 'fallback: reruns'})",
           f"session 1 erm_r = OFF (report): {s1_same}/{len(seeds)}",
           f"own name lesion: erm_r {Te['hoff']['own_name']} vs OFF {To['hoff']['own_name']}; 'Dan' row intact "
           f"{Te['intact']['dan']} vs {To['intact']['dan']}"]
    if bl["problems"]:
        rep.append("blind problems: " + "; ".join(bl["problems"][:6]))
    good = {s: p for s, p in shuf.items() if p is not None}
    if good:
        Ts, Tm = totals({s: counts(p) for s, p in good.items()}), totals({s: Cerm[s] for s in good})
        To6 = totals({s: Coff[s] for s in good})
        rep.append(f"shuf (report, seeds {sorted(good)}): intact fox shuf {Ts['intact']['fox']} / erm_r "
                   f"{Tm['intact']['fox']} / OFF {To6['intact']['fox']}; keyed {Ts['intact']['keyed']} / "
                   f"{Tm['intact']['keyed']} / {To6['intact']['keyed']}")
    if shuf_problems:
        rep.append("shuf problems: " + "; ".join(shuf_problems[:6]))
    rep += g_report(d, seeds)
    per = [f"  s{s}: fox {Coff[s]['intact']['fox']}->{Cerm[s]['intact']['fox']} feel {Coff[s]['intact']['feel']}->"
           f"{Cerm[s]['intact']['feel']} keyed {Coff[s]['intact']['keyed']}->{Cerm[s]['intact']['keyed']} own "
           f"{Coff[s]['intact']['own_name']}->{Cerm[s]['intact']['own_name']} | lesion fox {Coff[s]['hoff']['fox']}->"
           f"{Cerm[s]['hoff']['fox']} feel {Coff[s]['hoff']['feel']}->{Cerm[s]['hoff']['feel']} keyed "
           f"{Coff[s]['hoff']['keyed']}->{Cerm[s]['hoff']['keyed']}" for s in seeds]
    out.update({"verdict": verdict, "lines": lines, "report": rep, "per_seed": per, "OFF": To, ARM: Te,
                "blind": {k: bl[k] for k in ("better", "worse", "same", "per_seed")}, "blind_key": bl["key"]})
    return out


# ================================================================ commands
W = "/home/dant123/Projects/sim/_scratch/wt-mixday"
PY = "/home/dant123/Projects/sim/.venv/bin/python"
MEM_GB = 16   # as the 12-08 OFF runs; erm_r adds a calibration pass, so its peak is not below OFF's. The cap only bounds
#              an OOM kill (an OOM shows as a missing wk file -> VOID), it does not change a reply.
MEMCAP = f"bash /home/dant123/Projects/sim/tools/memcap.sh {MEM_GB} --"
QUEUE = "bash /home/dant123/Projects/sim/tools/gpu_queue.sh add"


def job(s: int, arm: str) -> str:
    rel = os.path.relpath(wk_path(s, arm), ROOT)
    extra = "" if arm == "OFF" else f" --expression-mode {arm}"
    if arm == "shuf":
        extra += f" --expression-shuf-from {os.path.relpath(wk_path(s, ARM), ROOT)}.erm.json"
    return (f"cd {W} && {MEMCAP} {PY} -u -m brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed {s}"
            f"{extra} --homes _scratch/ermr_step1/homes/s{s}_{arm} --out {rel}")


def commands() -> list:
    nb = len(BYTE_SEEDS)
    L = [f"# erm_r Step 1 (launch only after Step 0b PASS). Local W 3090 via the GPU queue, as 12-08 ran the OFF files.",
         "# 0. MANUAL pre-steps, run by hand before queueing (not queued jobs): make the output dirs, then the RAM gate",
         f"cd {W} && mkdir -p {os.path.relpath(wk_dir(), ROOT)} _scratch/ermr_step1/homes",
         f"bash /home/dant123/Projects/sim/tools/mem_ok.sh {MEM_GB}",
         f"# 1. OFF byte-match reruns s{' and s'.join(map(str, BYTE_SEEDS))} ({nb} x ~{MIN_OFF:.0f} GPU-min); "
         f"check after both: cd {W} && {PY} -m brain.experiments.ermr_step1 match"]
    L += [f"{QUEUE} '{job(s, 'OFF')}'" for s in BYTE_SEEDS]
    L += [f"# 2. erm_r on seeds 7-24 (18 x ~{MIN_ERM:.1f} GPU-min)"]
    L += [f"{QUEUE} '{job(s, ARM)}'" for s in SEEDS]
    L.append(f"# 3. shuf on {', '.join(map(str, SHUF_SEEDS))} (after their erm_r jobs: needs <erm_r out>.erm.json)")
    L += [f"{QUEUE} '{job(s, 'shuf')}'" for s in SHUF_SEEDS]
    rest = [s for s in SEEDS if s not in BYTE_SEEDS]
    L.append(f"# 4. ONLY if `match` exits 3 (a byte mismatch): the declared OFF fallback, the {len(rest)} other seeds")
    L += [f"# {QUEUE} '{job(s, 'OFF')}'" for s in rest]
    L += [f"# 5. blind packets (key -> {os.path.relpath(KEY_DIR, ROOT)}, outside the results tree); then ONE fresh sonnet",
          f"#    given ONLY the directory {os.path.join(RESULTS, 'blind')} and its PROMPT.md (it writes s<N>_verdict.json",
          "#    there; never hand it the results dir or _scratch); then the read",
          f"cd {W} && {PY} -m brain.experiments.ermr_step1 blind",
          f"cd {W} && {PY} -m brain.experiments.ermr_step1 read --out brain/experiments/results/ermr_step1/READ",
          f"# GPU: {nb} x {MIN_OFF:.1f} + 18 x {MIN_ERM} + 6 x {MIN_ERM} = about "
          f"{(nb * MIN_OFF + 24 * MIN_ERM) / 60:.1f} GPU-h serial (+ {len(rest) * MIN_OFF / 60:.1f} h if the fallback runs)"]
    return L


# ================================================================ CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline")
    b.add_argument("--out", default=os.path.join(RESULTS, "OFF_BASELINE.json"))
    sub.add_parser("commands")
    sub.add_parser("match")
    bl = sub.add_parser("blind")
    bl.add_argument("--dir", default=RESULTS)
    bl.add_argument("--key-dir", default=KEY_DIR)
    r = sub.add_parser("read")
    r.add_argument("--dir", default=RESULTS)
    r.add_argument("--key-dir", default=KEY_DIR)
    r.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "baseline":
        o = baseline()
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(o, fh, indent=1)
        print(json.dumps(o["totals"], indent=1))
        return 0
    if a.cmd == "commands":
        print("\n".join(commands()))
        return 0
    if a.cmd == "match":
        bs = byte_status()
        for s, v in bs.items():
            print(f"s{s} OFF: " + ("missing " + wk_path(s, "OFF") if v is None else "byte match" if v else "MISMATCH"))
        if any(v is None for v in bs.values()):
            return 2
        if not all(bs.values()):
            print("a byte mismatch: queue the OFF fallback (commands step 4)")
            return 3
        return 0
    if a.cmd == "blind":
        off, erm, _, src, problems, _ = load_arms(a.dir)
        if problems:
            print("blind: VOID inputs: " + "; ".join(problems))
            return 2
        key = blind(off, erm, a.dir, key_dir=a.key_dir)
        print(f"wrote {len(key)} pairs to {os.path.join(a.dir, 'blind')} (OFF source {src}); key held in {a.key_dir}")
        return 0
    o = read(a.dir, key_dir=a.key_dir)
    txt = "\n".join([f"erm_r Step 1 verdict: {o['verdict']}"] + o["lines"] + o.get("report", []) + o.get("per_seed", []))
    print(txt)
    if a.out:
        with open(a.out + ".txt", "w") as fh:
            fh.write(txt + "\n")
        with open(a.out + ".json", "w") as fh:
            json.dump(o, fh, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
