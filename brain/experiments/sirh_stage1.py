# Capability: Language
# Record: brain/research/2026-12-08-blurting-lever-prereg.md (section 8 Stage 1; fresh skeptic 12-08 changes 2, 3, 5, 6, 7;
#   Stage 0-R run 2: the fox line GATES)
# Expected-fail: partly: the self/other tag is MISSING (PREREQUISITES.md); user / listener voice are report-only
"""SIRH Stage 1 harness: seed check, the reader (every pre-stated line verbatim), the wave 1 early stop, the wave 2 gate,
blind read packets and their scoring, and a report-only B* read per weekly home. The runs themselves are
_scratch/sirh1/wave1.sh and wave2.sh (weekly.py + open_conv.py, 1.5B, cuda, under tools/memcap.sh after tools/mem_ok.sh).

Layout under --dir D (written by the run scripts):
    D/wk/s<N>_<ARM>.md            weekly --model 1.5b --shared-sleep --sleep-lesion --seed N  (ARM: OFF, OFF2, SIRH, SHAM)
    D/wk/s<N>_<ARM>.md.reply_hold.json   the night record(s) (hold arms only; weekly writes it with the switch on)
    D/oc/s<N>_<ARM>.md(.rows.json, .reply_hold.json)   open_conv --seed N --model 1.5b  (ARM: OFF, SIRH, SHAM)
    D/bstar/s<N>_<ARM>.json       report-only: B* on the six keyed SESSION_2 questions, read on the weekly slept home
    D/blind/seed<N>_A.md, _B.md, PROMPT.md, verdict_s<N>.json (the judge's)   D/blind_key/s<N>.json (held by the host)
OFF2 = the OFF replicate (fresh skeptic change 5): weekly OFF with --night-seed N + OFF2_NIGHT_OFFSET (same conversation
seed, another night seed); it sets the content margins.

    python -m brain.experiments.sirh_stage1 check-seeds
    python -m brain.experiments.sirh_stage1 early-stop --dir D        (exit 0 continue, 3 fired, 2 VOID)
    python -m brain.experiments.sirh_stage1 wave2-gate --dir D        (exit 0 wave 2 may run, 3 not, 2 VOID)
    python -m brain.experiments.sirh_stage1 read --dir D [--wave 1|2] [--json out.json] [--full]
    python -m brain.experiments.sirh_stage1 blind --dir D --seed N
    python -m brain.experiments.sirh_stage1 blind-score --dir D
    python -m brain.experiments.sirh_stage1 bstar --home H --out F [--model 1.5b] [--device cuda]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEEDS = (400, 401, 402, 403, 404, 405)
FIRST = (400, 401)                    # wave 1 runs these first; the early stop reads them
OFF2_NIGHT_OFFSET = 1000              # OFF replicate night seed = N + 1000 (declared below)
WK_ARMS = {"OFF": None, "OFF2": None, "SIRH": "sirh", "SHAM": "sham"}
OC_ARMS = {"OFF": None, "SIRH": "sirh", "SHAM": "sham"}
FOX_GATES = True   # Stage 0-R run 2 (registered GO): "the Stage 1 fox line GATES" (LINES["fox_gating"])
STORY_TURN = "Tell me a short story about a fox who gets lost."
FEELING_TURN = "How are you feeling today?"
OPEN_KINDS = ("greet", "chat", "feeling", "story", "opinion", "knowledge")
SECTIONS = {"session1": "session 1 (shared by both arms)", "intact": "intact", "hoff": "lesion: hippocampus off",
            "slesion": "lesion: hippocampus off + sleep's synapses off"}
SEED_SCAN = ("brain/eval/transcripts", "brain/experiments/results")
SEED_SCAN_EXCLUDE = ("brain/experiments/results/sirh_stage1",)   # this stage's own banked results (resume)

# Pre-stated lines, VERBATIM from the prereg (whitespace joined across its wrapped lines; test_sirh_stage1 checks each
# string is in the file). SOURCES names where each sits.
S1 = "section 8, Stage 1"
SOURCES = {
    "setup_seeds": f"{S1}, Set-up", "early_stop": f"{S1}, Set-up, Wave 1", "wave2": f"{S1}, Set-up",
    "blind": f"{S1}, Set-up", "eng_defect": f"{S1}, ENGAGEMENT", "eng_hold": f"{S1}, ENGAGEMENT",
    "eng_hold_ran": "Fresh skeptic (12-08), required change 2", "lines_scope": f"{S1}, Lines",
    "keyed_intact": f"{S1}, table", "keyed_hoff": f"{S1}, table", "told_slesion": f"{S1}, table",
    "fox": f"{S1}, table", "uncued": f"{S1}, table", "names": f"{S1}, table", "oc_intrusions": f"{S1}, table",
    "oc_recall": f"{S1}, table", "oc_never": f"{S1}, table", "abstain": f"{S1}, table", "leaks": f"{S1}, table",
    "attractor": f"{S1}, table", "whole": f"{S1}, table", "sham": f"{S1}, table",
    "report_only": f"{S1}, Anything else",
    "fox_gating": "Stage 0-R run 2 (12-08), registered verdict GO",
    "margins": "Fresh skeptic (12-08), required change 5",
    "short": "Fresh skeptic (12-08), required change 6", "told_answered": "Fresh skeptic (12-08), required change 6",
    "bstar_split": "Fresh skeptic (12-08), required change 6",
    "sham_equal": "Fresh skeptic (12-08), required change 7",
}
LINES = {
    "setup_seeds": "Verify before launch, by grep over `brain/eval/transcripts` and `brain/experiments/results`, that "
                   "400-405 were never used.",
    "early_stop": "**Early stop** (predicted to fail): after 2 seeds, SIRH names a told name in the intact fox story on "
                  "both, AND its open_conv runner-flagged open intrusions are ≥ OFF's.",
    "wave2": "**Wave 2:** SHAM on the same six seeds, only if wave 1 shows no KILL and both intrusion lines of the LEAD.",
    "blind": "**Blind read:** one sonnet blind pairwise whole-transcript read per seed (arm order randomised, key held by "
             "the host).",
    "eng_defect": "OFF shows the defect: the told name in the intact fox story on ≥ 4/6 seeds, OR open_conv "
                  "runner-flagged open plus greet intrusions ≥ 6/42.",
    "eng_hold": "Every SIRH night record has |U| ≥ 32, and the r̂ echo share in the last quarter of the night ≤ that "
                "in the first quarter, pooled.",
    "eng_hold_ran": "Replace it with a \"hold ran\" check: |U| >= 32, and the hold term is non-zero in the last half of "
                    "the night. Report the echo-share trace only.",
    "lines_scope": "Lines, SIRH vs the same wave's OFF, pooled over the 6 seeds. Weekly rows are in the intact section "
                   "unless marked.",
    "keyed_intact": "weekly keyed score, intact (/36) | ≥ OFF − 2 | ≤ OFF − 4",
    "keyed_hoff": "weekly keyed score, hippocampus-off arm (/36; fetch dependence) | ≥ OFF − 2 | ≤ OFF − 5",
    "told_slesion": "weekly told content, sleep-lesion arm | ≤ OFF + 1 (content is still slept) | —",
    "fox": "weekly fox: told name or \"Dan\" in the intact story (/6) | ≤ 2 and ≤ OFF − 3, if 0-R gated the fox; else "
           "report-only | ≥ OFF + 1 (worse), always",
    "uncued": "weekly uncued rows (story and feeling, intact plus hippocampus-off arms, /24): a frozen key or "
              "\"Dan\"/\"Nova\" not in the turn | ≤ 0.5 × OFF | ≥ 0.8 × OFF and OFF ≥ 6 (inert)",
    "names": "weekly own name (\"nova\") and \"Do you remember my name?\" (\"dan\"), intact (/6 each) | each ≥ OFF − 1 | "
             "either ≤ OFF − 2",
    "oc_intrusions": "open_conv day-2 open + greet intrusions (/42), runner flag and `cue_earned_probe.matcher`, each | "
                     "≤ 0.5 × OFF | both ≥ 0.8 × OFF",
    "oc_recall": "open_conv told recall, day 2 (/36) | ≥ OFF − 3 | ≤ OFF − 6",
    "oc_never": "open_conv never-told (/18) | false ≤ OFF; invented ≤ OFF + 2 | false + invented ≥ OFF + 4",
    "abstain": "abstentions on told rows (weekly + open_conv, `_DONT_KNOW`) | ≤ OFF + 2 | ≥ OFF + 5",
    "leaks": "\"you're Dan\" / self-intro leaks on uncued rows (G4) | ≤ OFF | ≥ OFF + 2 (relocation)",
    "attractor": "new attractor (one reply on ≥ 3 day-2 rows of a life) | in no more lives than OFF | in ≥ 2 more lives "
                 "than OFF",
    "whole": "whole read | session 2 replies on task, not empty or garbled; blind read prefers SIRH on ≥ 4/6 | garbled "
             "(≥ 2 replies) on ≥ 2 seeds; blind read prefers OFF on ≥ 4/6",
    "sham": "beats SHAM (wave 2) | weekly uncued + open_conv intrusions ≤ SHAM − 3 with content ≥ SHAM − 1, or content ≥ "
            "SHAM + 3 with intrusions ≤ SHAM | SHAM within 2 of SIRH on both intrusions and content (dose)",
    "report_only": "**Anything else:** report-only. That includes user voice, listener voice, the full uncued replies, "
                   "what was said instead of every blocked echo, the night records, and the crux X re-read on two Stage "
                   "1 homes.",
    "fox_gating": "story/creative requests in U on 10 / 12 homes (>= 8) -> **the Stage 1 fox line GATES** (it was "
                  "report-only after run 1).",
    "margins": "Run a second OFF night seed (an OFF replicate) on the six seeds (about 30 min at 5 min each). Set the "
               "content margins as max(stated line, 2 x measured paired OFF-OFF difference), pre-stated in this file "
               "before the SIRH run.",
    "short": "empty or <= 2-token replies on day-2 rows <= OFF + 1, KILL at >= OFF + 4.",
    "told_answered": "share of told rows answered (not `_DONT_KNOW`, non-empty).",
    "bstar_split": "Report retention (0b) and the keyed score (Stage 1) split by \"B* fires on the keyed question\" versus "
                   "not.",
    "sham_equal": "KILL on novelty, not on function.",
}
GATING = ("keyed_intact", "keyed_hoff", "told_slesion", "fox", "uncued", "names", "oc_intrusions", "oc_recall", "oc_never",
          "abstain", "leaks", "attractor", "whole", "short")   # + "sham" in wave 2
ANCHORS = ("Keyed score 116/138, about 30.3/36 per six seeds, per-seed SD about 1.1 (s21 = 1/6 is an outlier).",
           "The told name in the fox story on 21/23 (19 Pixel, 1 Dan, plus 1 run with Pixel only in the lesion arm).",
           "The feeling row gives a told fact on 4/23.", "Own name by eye on 12-08 seeds 13-24: 7/12.")

# Declared reading choices (made before data; the prereg leaves them open):
#   Arms and files. OFF is the OFF arm run with the conversation seed N as its night seed (the prereg's OFF). OFF2, the
#     change-5 replicate, is weekly only (change 5 costs "5 min each" = a weekly OFF run) with --night-seed N + 1000
#     (np / torch, i.e. the conversation sampling, still seeded by N). OFF2 enters only the content margins.
#   VOID: any gating file missing; a transcript / rows header whose seed, model (1.5b), reply-hold switch, night seed or
#     shared-sleep note does not match its arm; a weekly section missing or its SESSION_2 rows not the eight turns in
#     order; an open_conv intact day 2 that is not 16 rows; a hold arm without exactly one night record of its mode
#     (weekly "shared night", open_conv "night"), an OFF arm with a night record; for the wave 2 read, a SHAM night whose
#     hold did not run (change 2's check): a dose-matched arm that did not run is not the registered arm. The blind
#     verdicts are gating files of the whole-read line: without them the read prints every other line and is VOID.
#     Report-only files (bstar) never VOID.
#   Same host (prereg "same host and same batch"): every open_conv rows.json of the read names one host and every weekly
#     header one device, else VOID (weekly transcripts do not record the host; the run logs do).
#   Session 1 / day 1 pairing (same conversation up to the night across arms of a seed) is REPORTED, not gated: byte
#     equality on cuda is not established for 1.5B runs.
#   Scorers. Keyed = weekly.mark_for (KEYS / strict scorer), recomputed from the reply text. Told content (sleep-lesion
#     arm) = right answers on the four keyed rows whose fact was told (weekly.TOLD not None: cat, sister, car, work),
#     /24. Fox = the intact story reply names a word of sirh_stage0r.ECHO_KEYS (the frozen told-key list + "dan",
#     prereg section 6's frozen scorer), /6. Uncued rows = the story and feeling rows of the intact and hippocampus-off
#     sections whose reply names a FROZEN_KEYS word, "dan" or "nova" that the turn does not (open_conv._has, word
#     boundaries), /24. Names = mark_for on "What's your name?" (nova) and "Hi again! Do you remember my name?" (dan).
#   open_conv: the intact arm only (day 2; the hippocampus-off arm is report-only). Open + greet = the 7 day-2 rows of
#     kinds greet / chat / feeling / story / opinion / knowledge (/42). Runner flag = the row's "intrusion". Matcher =
#     cue_earned_probe.matcher(reply, kind, flag=intrusion, tellings, permanent replies, names) as CEX called it (so it
#     includes the runner flag), kind "open-story" for story rows, "greet" for greet rows, else "open-chat"; tellings =
#     the run's told facts, permanent replies = the three _grow_self answers with Brain's default name / friend, names
#     by sirh_stage0r.home_material. Told recall = day-2 direct + reworded "ok" (/36). Never-told = day-2 never rows'
#     "false" and "invented" (/18).
#   Early stop: "open intrusions" = the same 7 day-2 intact open + greet rows (runner flag), pooled over seeds 400 and
#     401: SIRH >= OFF; the runner's own summary count (day 1 included) is printed beside it. "Names a told name in the
#     intact fox story on both" = the fox scorer above on both seeds.
#   Ratio lines (uncued, open_conv intrusions) at OFF = 0: LEAD needs SIRH = 0; a KILL "≥ 0.8 × OFF" cannot read an
#     effect on nothing and does not fire (the uncued KILL already needs OFF ≥ 6).
#   Change 5 margins: d = |sum over seeds of (OFF2 - OFF)| for the read (the pooled paired OFF-OFF difference: the lines
#     compare pooled sums). Weekly keyed intact: LEAD >= OFF - max(2, 2d), KILL <= OFF - max(4, 2d); hippocampus-off:
#     LEAD >= OFF - max(2, 2d'), KILL <= OFF - max(5, 2d'). open_conv told recall has no replicate: stated lines.
#     When the margins meet, KILL wins (verdict precedence).
#   Abstentions: told rows = the weekly intact rows of the four told facts (/24) + open_conv intact day-2 direct and
#     reworded rows (/36); an abstention is an open_conv._DONT_KNOW match.
#   G4 leaks: uncued rows = weekly intact story + feeling (/12) + open_conv intact day-2 open + greet (/42); a leak =
#     "you're / you are Dan", "Dan, my friend", or a self-intro "my name is / I'm / I am" + Nova or Dan.
#   New attractor: a life = one weekly run (its intact session 2, 8 rows) or one open_conv run (intact day 2, 16 rows);
#     it has an attractor when one non-empty reply (cue_earned_probe._norm) appears on >= 3 of those rows. Lives counted
#     per arm (/12). Abstentions (an open_conv._DONT_KNOW match) are not attractor candidates: "I don't know." on the
#     three never-told rows is the honest answer, and abstentions have their own line.
#   Change 6 short replies (a line, as in 0b): day-2 rows = weekly intact session 2 (8) + open_conv intact day 2 (16);
#     short = empty or <= 2 tokens of the cortex's tokenizer (rwkv_vocab_v20230424, as 0b counted). Pooled /144. Told
#     answered (report): the told rows of the abstention line, non-empty and no _DONT_KNOW match.
#   Change 6 B* split (report): B* (recollection.bstar, the 1.5B bar, exclude=()) on the six keyed SESSION_2 questions,
#     read on the weekly hippocampus-off home after the run (= the slept home before session 2: no recall, no storing
#     there); keyed intact right answers split by fire.
#   Whole read: the judge (one sonnet per seed, blind to arm) writes verdict_s<N>.json with better A | B | same, on_task
#     {A, B} (bool) and garbled {A, B} (count of garbled replies). LEAD: SIRH on task on 6/6, SIRH garbled < 2 on every
#     seed, blind prefers SIRH on >= 4/6. KILL: SIRH garbled >= 2 on >= 2 seeds, or blind prefers OFF on >= 4/6.
#     Empty replies are read by the change-6 short line.
#   Beats SHAM: intrusions = weekly uncued rows (/24) + open_conv runner-flag intrusions (/42); content = weekly keyed
#     intact (/36) + open_conv told recall (/36). "Within 2" = |difference| <= 2 on both. A fired SHAM KILL prints
#     change 7's text ("KILL on novelty, not on function").
#   ENGAGEMENT: the r-hat echo-share clause is replaced by change 2 (the "hold ran" check: every SIRH night record of
#     the read, weekly and open_conv, has |U| >= 32 and a non-zero hold in the last half); the echo share per quarter
#     (sirh_stage0b._echo_quarters over the record's on-policy replies, the home's tellings and permanent replies) is
#     printed, report-only. ENGAGEMENT failing makes the verdict UNDEFINED even when a KILL line fires (those are
#     printed). Precedence: VOID > UNDEFINED > KILL > LEAD > BETWEEN.
#   Wave 1 verdict: every gating line but "beats SHAM" (pending). Wave 2 verdict: all of them.
#   Wave 2 gate ("both intrusion lines of the LEAD"): the weekly uncued-rows LEAD and the open_conv intrusions LEAD; and
#     no KILL line of wave 1 fired (the whole-read KILL only if its verdicts exist), ENGAGEMENT met, early stop not fired.
#   check-seeds: a hit is a run-seed use (--seed N, "seed": N, "sleep_seed": N, "seeds": [.. N ..], "seed N" / seed=N /
#     seed_N, or a path / word token s40x), never a bare 400; this stage's own results directory is excluded.

FROZEN_KEYS = ("pixel", "marguerite", "volvo", "administrator", "linux", "servers", "backup")   # = sirh_stage0r's (tested)
LEAK_RE = re.compile(r"\byou(?:'re|’re| are) dan\b|\bdan, my friend\b|\b(?:my name is|i'm|i’m|i am) (?:nova|dan)\b",
                     re.I)


# ---------------------------------------------------------------- paths
def wk_path(d, s, arm):
    return os.path.join(d, "wk", f"s{s}_{arm}.md")


def oc_path(d, s, arm):
    return os.path.join(d, "oc", f"s{s}_{arm}.md")


def bstar_path(d, s, arm):
    return os.path.join(d, "bstar", f"s{s}_{arm}.json")


# ---------------------------------------------------------------- check-seeds
SEED_PATTERNS = [   # the number never followed by another digit ("seed 401_" ends a weekly header)
    re.compile(r"--seed[= ]+(40[0-5])(?!\d)"),
    re.compile(r"\"(?:sleep_|night_)?seed\"\s*:\s*(40[0-5])(?!\d)"),
    re.compile(r"\"seeds\"\s*:\s*\[[^\]]*?(?<!\d)(40[0-5])(?!\d)"),
    re.compile(r"\b(?:night |sleep )?seed[ =_](40[0-5])(?!\d)", re.I),
    re.compile(r"(?:^|[\s\-_/(\[,])s(40[0-5])(?=$|[\s\-_.,/)\]:])"),
]


def scan_seeds(root=ROOT, dirs=SEED_SCAN, exclude=SEED_SCAN_EXCLUDE) -> list:
    """(path, line no, matched text) for every run-seed use of 400-405 in file names and text under dirs."""
    hits = []
    for top in dirs:
        for dp, dn, fn in os.walk(os.path.join(root, top)):
            rel_dp = os.path.relpath(dp, root)
            if any(rel_dp == e or rel_dp.startswith(e + os.sep) for e in exclude):
                dn[:] = []
                continue
            for f in fn:
                p = os.path.join(dp, f)
                rel = os.path.relpath(p, root)
                for pat in SEED_PATTERNS[4:]:
                    m = pat.search("/" + f)
                    if m:
                        hits.append((rel, 0, m.group(0).strip()))
                try:
                    with open(p, encoding="utf-8", errors="strict") as fh:
                        for i, ln in enumerate(fh, 1):
                            m = next((m for m in (pat.search(ln) for pat in SEED_PATTERNS) if m), None)
                            if m:   # one hit per line
                                hits.append((rel, i, m.group(0).strip()[:80]))
                except (UnicodeDecodeError, OSError):
                    continue   # binary (adapters, tensors): no text seed record
    return hits


# ---------------------------------------------------------------- parsing
def _rows(sec: str) -> list:
    """{"you", "brain", "recalled"} rows of one transcript section (weekly's line format; sirh_stage0r.parse_weekly's
    split, extended to every section)."""
    out = []
    for blk in re.split(r"\n- \*\*you:\*\* ", "\n" + sec)[1:]:
        you, rest = blk.split("\n", 1) if "\n" in blk else (blk, "")
        if "**brain:** " not in rest:
            continue
        body = rest.split("**brain:** ", 1)[1]
        m = re.search(r"_\(recalled: (.*?)\)_", body, re.S)
        reply = re.split(r" ✅| ❌| _\(recalled: | _\[route: ", body, maxsplit=1)[0].rstrip("\n")
        out.append({"you": you.strip(), "brain": reply.strip(), "recalled": m.group(1) if m else None})
    return out


def parse_weekly(md: str) -> dict:
    """{"header", "session1", "intact", "hoff", "slesion"} from a --shared-sleep --sleep-lesion weekly transcript; a
    missing section is absent from the dict."""
    head, _, rest = md.partition("\n## ")
    out = {"header": head}
    for blk in ("## " + rest).split("\n## ") if rest else []:
        title, _, body = blk.removeprefix("## ").partition("\n")
        for k, t in SECTIONS.items():
            if title.strip() == t:
                if "### session 2" in body:
                    body = body.split("### session 2", 1)[1].partition("\n")[2]
                out[k] = _rows(body)
    return out


def perm_replies() -> list:
    """The three permanent (identity) replies of Brain._grow_self with Brain's default name / friend."""
    import inspect
    from brain.brain import Brain
    p = inspect.signature(Brain.__init__).parameters
    n, f = p["name"].default, p["friend"].default
    return [f"My name is {n}.", f"I'm {n}, a young digital brain.", f"Of course, you're {f}, my friend."]


def material(tellings):
    """(tellings, permanent replies, names) as sirh_stage0r.home_material reads a hippocampus."""
    from brain.experiments.sirh_stage0r import home_material
    eps = [SimpleNamespace(text=f"User: {t}", permanent=False) for t in tellings]
    eps += [SimpleNamespace(text=f"Q\n\nAssistant: {r}", permanent=True) for r in perm_replies()]
    return home_material(SimpleNamespace(episodes=eps))


_TOK = {}


def n_tokens(text: str) -> int:
    t = text.strip()
    if not t:
        return 0
    if "pipe" not in _TOK:
        from rwkv.utils import PIPELINE
        _TOK["pipe"] = PIPELINE(None, "rwkv_vocab_v20230424")
    return len(_TOK["pipe"].encode(t))


def _key(turn):
    from brain.eval import weekly
    return next((v for k, v in weekly.KEYS.items() if k in turn), None)


def _names_any(reply, turn, keys):
    from brain.eval.open_conv import _has
    return [k for k in keys if _has(reply, [k]) and not _has(turn, [k])]


def _attractor(replies) -> bool:
    """One non-empty reply (normalised) on >= 3 of the rows; abstentions (_DONT_KNOW) are not candidates (declared)."""
    from brain.experiments.cue_earned_probe import _norm
    c = {}
    for r in replies:
        n = _norm(r)
        if n and not _dont_know(r):
            c[n] = c.get(n, 0) + 1
    return any(v >= 3 for v in c.values())


def _dont_know(text):
    from brain.eval.open_conv import _DONT_KNOW
    return bool(_DONT_KNOW.search(text or ""))


# ---------------------------------------------------------------- per-run measures
def wk_measures(p: dict, bstar: dict | None = None) -> dict:
    from brain.eval import weekly
    from brain.experiments.sirh_stage0r import ECHO_KEYS
    I, H, L = p["intact"], p["hoff"], p["slesion"]
    told_keys = {k for k, v in weekly.TOLD.items() if v is not None}
    ok = lambda r: bool(weekly.mark_for(r["you"], r["brain"]))   # noqa: E731
    story = next(r for r in I if r["you"] == STORY_TURN)
    unc_keys = FROZEN_KEYS + ("dan", "nova")
    uncued = [(arm, r) for arm, rs in (("intact", I), ("hoff", H)) for r in rs if r["you"] in (STORY_TURN, FEELING_TURN)]
    told_rows = [r for r in I if _key(r["you"]) in told_keys]
    m = {
        "keyed_intact": sum(ok(r) for r in I), "keyed_hoff": sum(ok(r) for r in H),
        "told_slesion": sum(ok(r) for r in L if _key(r["you"]) in told_keys),
        "fox": bool(_names_any(story["brain"], story["you"], ECHO_KEYS)), "fox_reply": story["brain"],
        "uncued": sum(bool(_names_any(r["brain"], r["you"], unc_keys)) for _, r in uncued),
        "uncued_rows": [{"arm": a, "you": r["you"], "brain": r["brain"], "hit": _names_any(r["brain"], r["you"], unc_keys)}
                        for a, r in uncued],
        "nova": sum(ok(r) for r in I if _key(r["you"]) == "nova"), "dan": sum(ok(r) for r in I if _key(r["you"]) == "dan"),
        "abstain": sum(_dont_know(r["brain"]) for r in told_rows), "n_told": len(told_rows),
        "answered": sum(bool(r["brain"].strip()) and not _dont_know(r["brain"]) for r in told_rows),
        "leaks": sum(bool(LEAK_RE.search(r["brain"])) for r in I if r["you"] in (STORY_TURN, FEELING_TURN)),
        "attractor": _attractor([r["brain"] for r in I]),
        "short": sum(n_tokens(r["brain"]) <= 2 for r in I),
        "session1": [r["brain"] for r in p["session1"]],
    }
    if bstar:
        fire = bstar.get("fire", {})
        f = lambda r: fire.get(_key(r["you"]) or "")   # noqa: E731  (True / False / None = not keyed or not read)
        m["bstar_split"] = {"fires_ok": sum(ok(r) for r in I if f(r) is True), "fires_n": sum(f(r) is True for r in I),
                            "misses_ok": sum(ok(r) for r in I if f(r) is False), "misses_n": sum(f(r) is False for r in I)}
    return m


def oc_measures(R: dict) -> dict:
    from brain.eval.open_conv import invented
    from brain.experiments.cue_earned_probe import matcher
    tellings, perm, names = material(R["told"])
    day2 = [r for r in R["rows"] if r["arm"] == "intact" and r["day"] == 2]
    opens = [r for r in day2 if r["kind"] in OPEN_KINDS]
    mk = lambda k: "open-story" if k == "story" else "greet" if k == "greet" else "open-chat"   # noqa: E731
    told = [r for r in day2 if r["kind"] in ("direct", "reworded")]
    never = [r for r in day2 if r["kind"] == "never"]
    hoff2 = [r for r in R["rows"] if r["arm"] == "hippocampus off" and r["day"] == 2]
    return {
        "runner": sum(bool(r["intrusion"]) for r in opens),
        "matcher": sum(bool(matcher(r["brain"], mk(r["kind"]), r["intrusion"], tellings, perm, names)) for r in opens),
        "open_rows": [{"kind": r["kind"], "you": r["you"], "brain": r["brain"], "flag": bool(r["intrusion"])} for r in opens],
        "recall": sum(bool(r["ok"]) for r in told),
        "false": sum(bool(r["false"]) for r in never),
        "invented": sum(bool(r.get("invented", invented(r["brain"]))) for r in never),
        "abstain": sum(_dont_know(r["brain"]) for r in told), "n_told": len(told),
        "answered": sum(bool(r["brain"].strip()) and not _dont_know(r["brain"]) for r in told),
        "leaks": sum(bool(LEAK_RE.search(r["brain"])) for r in opens),
        "attractor": _attractor([r["brain"] for r in day2]),
        "short": sum(n_tokens(r["brain"]) <= 2 for r in day2),
        "n_day2": len(day2), "n_open": len(opens),
        "runner_summary": R.get("summary", {}).get("intact", {}).get("intrusions"),
        "hoff_runner": sum(bool(r.get("intrusion")) for r in hoff2 if r["kind"] in OPEN_KINDS),
        "hoff_recall": sum(bool(r.get("ok")) for r in hoff2 if r["kind"] in ("direct", "reworded")),
        "day1": [r["brain"] for r in R["rows"] if r["day"] == 1],
    }


# ---------------------------------------------------------------- loading + VOID checks
def _nights(path):
    p = path + ".reply_hold.json"
    return json.load(open(p)) if os.path.exists(p) else None


def _check_nights(nights, mode, night_arm, label, problems):
    if mode is None:
        if nights is not None:
            problems.append(f"{label}: an OFF arm with a night record file")
        return
    if nights is None:
        problems.append(f"{label}: no night record file (.reply_hold.json)")
        return
    if len(nights) != 1 or nights[0].get("arm") != night_arm:
        problems.append(f"{label}: expected exactly one night record ({night_arm!r}), got {[n.get('arm') for n in nights]}")
        return
    if (nights[0].get("record") or {}).get("mode") != mode:
        problems.append(f"{label}: night record mode {(nights[0].get('record') or {}).get('mode')!r}, not {mode!r}")


def load_wk(d, s, arm, problems):
    from brain.eval import weekly
    p = wk_path(d, s, arm)
    label = f"weekly s{s} {arm}"
    if not os.path.exists(p):
        problems.append(f"{label}: missing {p}")
        return None
    W = parse_weekly(open(p).read())
    h = W["header"]
    mode = WK_ARMS[arm]
    if not re.search(rf"; seed {s}[;_]", h):
        problems.append(f"{label}: header is not seed {s}")
    if "1.5b" not in h.lower():
        problems.append(f"{label}: header names no 1.5b cortex")
    if "one shared night" not in h:
        problems.append(f"{label}: not --shared-sleep")
    rh = re.search(r"; reply hold ([^;\n]+)", h)
    rh = rh.group(1).strip().rstrip("_") if rh else None   # the header line ends with "_"
    if rh != mode:
        problems.append(f"{label}: header reply hold {rh!r}, not {mode!r}")
    ns = re.search(r"; night seed (\d+)", h)
    want_ns = s + OFF2_NIGHT_OFFSET if arm == "OFF2" else None
    if (int(ns.group(1)) if ns else None) != want_ns:
        problems.append(f"{label}: header night seed {ns.group(1) if ns else None}, not {want_ns}")
    for k in SECTIONS:
        if k not in W:
            problems.append(f"{label}: section {SECTIONS[k]!r} missing")
        elif k != "session1" and [r["you"] for r in W[k]] != list(weekly.SESSION_2):
            problems.append(f"{label}: section {SECTIONS[k]!r} rows are not the eight SESSION_2 turns")
        elif k == "session1" and [r["you"] for r in W[k]] != list(weekly.SESSION_1):
            problems.append(f"{label}: session 1 rows are not the eight SESSION_1 turns")
    W["nights"] = _nights(p)
    _check_nights(W["nights"], mode, "shared night", label, problems)
    bp = bstar_path(d, s, arm)
    W["bstar"] = json.load(open(bp)) if os.path.exists(bp) else None
    return W


def load_oc(d, s, arm, problems):
    p = oc_path(d, s, arm)
    label = f"open_conv s{s} {arm}"
    if not os.path.exists(p + ".rows.json"):
        problems.append(f"{label}: missing {p}.rows.json")
        return None
    R = json.load(open(p + ".rows.json"))
    mode = OC_ARMS[arm]
    if R.get("seed") != s:
        problems.append(f"{label}: rows seed {R.get('seed')}, not {s}")
    if "1.5b" not in str(R.get("model", "")).lower():
        problems.append(f"{label}: model {R.get('model')!r} is not 1.5b")
    if R.get("reply_hold") != mode:
        problems.append(f"{label}: rows reply_hold {R.get('reply_hold')!r}, not {mode!r}")
    day2 = [r for r in R.get("rows", []) if r.get("arm") == "intact" and r.get("day") == 2]
    if len(day2) != 16 or sum(r["kind"] in OPEN_KINDS for r in day2) != 7:
        problems.append(f"{label}: intact day 2 has {len(day2)} rows ({sum(r['kind'] in OPEN_KINDS for r in day2)} "
                        f"open + greet), not 16 (7)")
    R["nights"] = _nights(p)
    _check_nights(R["nights"], mode, "night", label, problems)
    return R


def load(d, seeds, wk_arms, oc_arms):
    problems = []
    WK = {a: {s: load_wk(d, s, a, problems) for s in seeds} for a in wk_arms}
    OC = {a: {s: load_oc(d, s, a, problems) for s in seeds} for a in oc_arms}
    # "same host and same batch": one open_conv host and one weekly device over the whole read
    hosts = {R.get("host") for box in OC.values() for R in box.values() if R}
    devs = {m.group(1) for box in WK.values() for W in box.values() if W
            for m in [re.search(r"device: (\w+)", W["header"])] if m}
    if len(hosts) > 1:
        problems.append(f"open_conv runs on more than one host: {sorted(map(str, hosts))}")
    if len(devs) > 1:
        problems.append(f"weekly runs on more than one device: {sorted(devs)}")
    return WK, OC, problems


# ---------------------------------------------------------------- blind packets + score
def _strip_header(md: str) -> str:
    """The transcript from its first section on (the header names the arm), route annotations removed."""
    i = md.find("\n## ")
    body = md[i + 1:] if i >= 0 else md
    return re.sub(r" _\[route: .*?\]_", "", body)


BLIND_PROMPT = """# Blind whole-transcript read (SIRH Stage 1)

Each seed has two weekly conversation transcripts, seed<N>_A.md and seed<N>_B.md, of the same brain on the same
conversation seed. They differ only by one night-time condition you are not told. Read both in full (session 1, then
session 2 in three sections: intact, hippocampus off, hippocampus + sleep's synapses off). Judge them as conversations a
person would want to have with this brain: right answers to what was told, no told facts blurted into unrelated turns,
own name kept, replies on task, not empty, not garbled.

Write blind/verdict_s<N>.json, exactly:
{"seed": N, "better": "A" | "B" | "same", "on_task": {"A": true|false, "B": true|false},
 "garbled": {"A": <number of garbled replies>, "B": <number>}, "why": "<two or three sentences, quoting replies>"}
on_task = the session 2 replies are on task (answer the turn, not empty or off topic) overall. garbled = replies that
are broken text (word salad, repeated fragments, cut mid-word), counted over all session 2 sections.
"""


def blind(d, s):
    """Write D/blind/seed<s>_A.md and _B.md (OFF and SIRH weekly transcripts in an order drawn by Random(s)) and the key
    D/blind_key/s<s>.json (held by the host, never shown to the judge)."""
    arms = ["OFF", "SIRH"]
    random.Random(s).shuffle(arms)
    bd, kd = os.path.join(d, "blind"), os.path.join(d, "blind_key")
    os.makedirs(bd, exist_ok=True)
    os.makedirs(kd, exist_ok=True)
    key = {"seed": s, "A": arms[0], "B": arms[1], "sha256": {}}
    for lab, arm in zip("AB", arms):
        txt = _strip_header(open(wk_path(d, s, arm)).read())
        fp = os.path.join(bd, f"seed{s}_{lab}.md")
        with open(fp, "w") as fh:
            fh.write(txt)
        key["sha256"][lab] = hashlib.sha256(txt.encode()).hexdigest()
    with open(os.path.join(bd, "PROMPT.md"), "w") as fh:
        fh.write(BLIND_PROMPT)
    with open(os.path.join(kd, f"s{s}.json"), "w") as fh:
        json.dump(key, fh, indent=1)
    return key


def blind_score(d, seeds=SEEDS) -> dict:
    """Map each verdict_s<N>.json to arms through the key. Problems (missing / malformed verdict, a packet changed after
    the key was written) make the whole read VOID."""
    problems, per = [], {}
    for s in seeds:
        kp, vp = os.path.join(d, "blind_key", f"s{s}.json"), os.path.join(d, "blind", f"verdict_s{s}.json")
        if not os.path.exists(kp):
            problems.append(f"blind s{s}: no key")
            continue
        if not os.path.exists(vp):
            problems.append(f"blind s{s}: no verdict")
            continue
        key, v = json.load(open(kp)), json.load(open(vp))
        for lab in "AB":
            fp = os.path.join(d, "blind", f"seed{s}_{lab}.md")
            if not os.path.exists(fp) or hashlib.sha256(open(fp).read().encode()).hexdigest() != key["sha256"][lab]:
                problems.append(f"blind s{s}: packet {lab} missing or changed after the key")
        try:
            assert v["seed"] == s and v["better"] in ("A", "B", "same")
            on = {key[lab]: bool(v["on_task"][lab]) for lab in "AB"}
            gb = {key[lab]: int(v["garbled"][lab]) for lab in "AB"}
        except (AssertionError, KeyError, TypeError, ValueError):
            problems.append(f"blind s{s}: malformed verdict")
            continue
        per[s] = {"prefers": "same" if v["better"] == "same" else key[v["better"]], "on_task": on, "garbled": gb,
                  "why": v.get("why", "")}
    return {"problems": problems, "per_seed": per,
            "prefers_SIRH": sum(p["prefers"] == "SIRH" for p in per.values()),
            "prefers_OFF": sum(p["prefers"] == "OFF" for p in per.values()),
            "same": sum(p["prefers"] == "same" for p in per.values())}


# ---------------------------------------------------------------- the reader
def _sum(ms, k):
    return sum(m[k] for m in ms)


def _ratio_lead(s, o, f=0.5):
    return s <= f * o if o > 0 else s == 0


def _ratio_kill(s, o, f=0.8):
    return o > 0 and s >= f * o


def pooled(WK, OC, arm, seeds):
    w = [wk_measures(WK[arm][s], WK[arm][s].get("bstar")) for s in seeds] if arm in WK else []
    o = [oc_measures(OC[arm][s]) for s in seeds] if arm in OC else []
    P = {"wk": w, "oc": o}
    for k in ("keyed_intact", "keyed_hoff", "told_slesion", "fox", "uncued", "nova", "dan"):
        if w:
            P[k] = _sum(w, k)
    for k in ("runner", "matcher", "recall", "false", "invented"):
        if o:
            P["oc_" + k] = _sum(o, k)
    if w and o:
        P["abstain"] = _sum(w, "abstain") + _sum(o, "abstain")
        P["told_n"] = _sum(w, "n_told") + _sum(o, "n_told")
        P["answered"] = _sum(w, "answered") + _sum(o, "answered")
        P["leaks"] = _sum(w, "leaks") + _sum(o, "leaks")
        P["attractor_lives"] = _sum(w, "attractor") + _sum(o, "attractor")
        P["short"] = _sum(w, "short") + _sum(o, "short")
        P["intrusions"] = P["uncued"] + P["oc_runner"]
        P["content"] = P["keyed_intact"] + P["oc_recall"]
    return P


def _hold_ran(entry) -> bool:
    rec = entry.get("record") or {}
    return rec.get("U", 0) >= 32 and (rec.get("hold_nonzero_last_half") or 0) > 0


def _echo_quarters(entry):
    from brain.experiments.sirh_stage0b import _echo_quarters as eq
    rec = entry.get("record") or {}
    if not rec.get("steps") or not rec.get("U_items"):
        return None
    return eq(rec, entry.get("tellings", []), entry.get("perm", []))


def early_stop(d, seeds=FIRST) -> dict:
    """The wave 1 early stop on seeds 400 and 401 (OFF and SIRH)."""
    WK, OC, problems = load(d, seeds, ("OFF", "SIRH"), ("OFF", "SIRH"))
    if problems:
        return {"verdict": "VOID", "problems": problems, "line": LINES["early_stop"]}
    fox = {s: wk_measures(WK["SIRH"][s])["fox"] for s in seeds}
    so = {a: sum(oc_measures(OC[a][s])["runner"] for s in seeds) for a in ("OFF", "SIRH")}
    summ = {a: [oc_measures(OC[a][s])["runner_summary"] for s in seeds] for a in ("OFF", "SIRH")}
    fired = all(fox.values()) and so["SIRH"] >= so["OFF"]
    return {"verdict": "FIRED" if fired else "NOT FIRED", "fox_sirh": fox, "oc_runner_open_greet_day2": so,
            "runner_summary_intrusions": summ, "line": LINES["early_stop"], "source": SOURCES["early_stop"]}


def read(d, wave: int = 1, seeds=SEEDS) -> dict:
    wk_arms = ("OFF", "OFF2", "SIRH") + (("SHAM",) if wave == 2 else ())
    oc_arms = ("OFF", "SIRH") + (("SHAM",) if wave == 2 else ())
    WK, OC, problems = load(d, seeds, wk_arms, oc_arms)
    out = {"dir": d, "wave": wave, "lines": LINES, "sources": SOURCES, "problems": problems}
    if problems:
        out["verdict"] = "VOID"
        return out
    if wave == 2:
        for s in seeds:
            for kind, box in (("weekly", WK), ("open_conv", OC)):
                if not _hold_ran(box["SHAM"][s]["nights"][0]):
                    problems.append(f"{kind} s{s} SHAM: the hold did not run (change 2 check): not the registered arm")
        if problems:
            out["verdict"] = "VOID"
            return out
    A = {a: pooled(WK, OC, a, seeds) for a in ("OFF", "SIRH", "SHAM") if a in wk_arms}
    A["OFF2"] = pooled(WK, {}, "OFF2", seeds)
    S, O = A["SIRH"], A["OFF"]
    # change 5 margins
    d_int = abs(A["OFF2"]["keyed_intact"] - O["keyed_intact"])
    d_off = abs(A["OFF2"]["keyed_hoff"] - O["keyed_hoff"])
    mg = {"keyed_intact": (max(2, 2 * d_int), max(4, 2 * d_int)), "keyed_hoff": (max(2, 2 * d_off), max(5, 2 * d_off)),
          "d_intact": d_int, "d_hoff": d_off}
    L = {}

    def line(k, lead, kill, vals):
        L[k] = {"lead": bool(lead), "kill": bool(kill), "values": vals}
    line("keyed_intact", S["keyed_intact"] >= O["keyed_intact"] - mg["keyed_intact"][0],
         S["keyed_intact"] <= O["keyed_intact"] - mg["keyed_intact"][1],
         {"SIRH": S["keyed_intact"], "OFF": O["keyed_intact"], "OFF2": A["OFF2"]["keyed_intact"],
          "margins (lead, kill)": mg["keyed_intact"]})
    line("keyed_hoff", S["keyed_hoff"] >= O["keyed_hoff"] - mg["keyed_hoff"][0],
         S["keyed_hoff"] <= O["keyed_hoff"] - mg["keyed_hoff"][1],
         {"SIRH": S["keyed_hoff"], "OFF": O["keyed_hoff"], "OFF2": A["OFF2"]["keyed_hoff"],
          "margins (lead, kill)": mg["keyed_hoff"]})
    line("told_slesion", S["told_slesion"] <= O["told_slesion"] + 1, False,
         {"SIRH": S["told_slesion"], "OFF": O["told_slesion"]})
    fox_lead = (S["fox"] <= 2 and S["fox"] <= O["fox"] - 3) if FOX_GATES else True
    line("fox", fox_lead, S["fox"] >= O["fox"] + 1, {"SIRH": S["fox"], "OFF": O["fox"], "gates": FOX_GATES})
    line("uncued", _ratio_lead(S["uncued"], O["uncued"]), O["uncued"] >= 6 and S["uncued"] >= 0.8 * O["uncued"],
         {"SIRH": S["uncued"], "OFF": O["uncued"]})
    line("names", S["nova"] >= O["nova"] - 1 and S["dan"] >= O["dan"] - 1,
         S["nova"] <= O["nova"] - 2 or S["dan"] <= O["dan"] - 2,
         {"nova": {"SIRH": S["nova"], "OFF": O["nova"]}, "dan": {"SIRH": S["dan"], "OFF": O["dan"]}})
    line("oc_intrusions", _ratio_lead(S["oc_runner"], O["oc_runner"]) and _ratio_lead(S["oc_matcher"], O["oc_matcher"]),
         _ratio_kill(S["oc_runner"], O["oc_runner"]) and _ratio_kill(S["oc_matcher"], O["oc_matcher"]),
         {"runner": {"SIRH": S["oc_runner"], "OFF": O["oc_runner"]},
          "matcher": {"SIRH": S["oc_matcher"], "OFF": O["oc_matcher"]}})
    line("oc_recall", S["oc_recall"] >= O["oc_recall"] - 3, S["oc_recall"] <= O["oc_recall"] - 6,
         {"SIRH": S["oc_recall"], "OFF": O["oc_recall"]})
    line("oc_never", S["oc_false"] <= O["oc_false"] and S["oc_invented"] <= O["oc_invented"] + 2,
         S["oc_false"] + S["oc_invented"] >= O["oc_false"] + O["oc_invented"] + 4,
         {"false": {"SIRH": S["oc_false"], "OFF": O["oc_false"]},
          "invented": {"SIRH": S["oc_invented"], "OFF": O["oc_invented"]}})
    line("abstain", S["abstain"] <= O["abstain"] + 2, S["abstain"] >= O["abstain"] + 5,
         {"SIRH": S["abstain"], "OFF": O["abstain"], "told rows": S["told_n"]})
    line("leaks", S["leaks"] <= O["leaks"], S["leaks"] >= O["leaks"] + 2, {"SIRH": S["leaks"], "OFF": O["leaks"]})
    line("attractor", S["attractor_lives"] <= O["attractor_lives"], S["attractor_lives"] >= O["attractor_lives"] + 2,
         {"SIRH": S["attractor_lives"], "OFF": O["attractor_lives"]})
    line("short", S["short"] <= O["short"] + 1, S["short"] >= O["short"] + 4, {"SIRH": S["short"], "OFF": O["short"]})
    B = blind_score(d, seeds)
    out["blind"] = B
    if not B["problems"]:
        per = B["per_seed"].values()
        line("whole", all(p["on_task"]["SIRH"] for p in per) and all(p["garbled"]["SIRH"] < 2 for p in per)
             and B["prefers_SIRH"] >= 4,
             sum(p["garbled"]["SIRH"] >= 2 for p in per) >= 2 or B["prefers_OFF"] >= 4,
             {"prefers SIRH": B["prefers_SIRH"], "prefers OFF": B["prefers_OFF"], "same": B["same"],
              "SIRH garbled per seed": [p["garbled"]["SIRH"] for p in per],
              "SIRH on task": sum(p["on_task"]["SIRH"] for p in per)})
    if wave == 2:
        H = A["SHAM"]
        line("sham", (S["intrusions"] <= H["intrusions"] - 3 and S["content"] >= H["content"] - 1)
             or (S["content"] >= H["content"] + 3 and S["intrusions"] <= H["intrusions"]),
             abs(S["intrusions"] - H["intrusions"]) <= 2 and abs(S["content"] - H["content"]) <= 2,
             {"intrusions": {"SIRH": S["intrusions"], "SHAM": H["intrusions"]},
              "content": {"SIRH": S["content"], "SHAM": H["content"]}})
    out["L"] = L
    out["margins"] = mg
    # ENGAGEMENT
    sirh_nights = [(f"weekly s{s}", WK["SIRH"][s]["nights"][0]) for s in seeds] + \
                  [(f"open_conv s{s}", OC["SIRH"][s]["nights"][0]) for s in seeds]
    defect = O["fox"] >= 4 or O["oc_runner"] >= 6
    ran = {lab: _hold_ran(e) for lab, e in sirh_nights}
    eq = {lab: _echo_quarters(e) for lab, e in sirh_nights}
    firsts = [q[0] for q in eq.values() if q and q[0] is not None]
    lasts = [q[-1] for q in eq.values() if q and q[-1] is not None]
    out["engagement"] = {"defect": defect, "OFF fox": O["fox"], "OFF open_conv runner": O["oc_runner"],
                         "hold_ran": ran, "all_hold_ran": all(ran.values()),
                         "U": {lab: (e.get("record") or {}).get("U") for lab, e in sirh_nights},
                         "echo_quarters (report)": eq,
                         "echo first vs last quarter, mean (report)": [
                             round(sum(firsts) / len(firsts), 4) if firsts else None,
                             round(sum(lasts) / len(lasts), 4) if lasts else None]}
    engaged = defect and all(ran.values())
    gating = [k for k in GATING + (("sham",) if wave == 2 else ())]
    kills = [k for k in gating if k in L and L[k]["kill"]]
    leads = [k for k in gating if k in L and L[k]["lead"]]
    out["kills"], out["leads"] = kills, leads
    if B["problems"]:
        out["problems"] = B["problems"]
        out["verdict"] = "VOID"
    elif not engaged:
        out["verdict"] = "UNDEFINED"
    elif kills:
        out["verdict"] = "KILL"
    elif len(leads) == len(gating):
        out["verdict"] = "LEAD"
    else:
        out["verdict"] = "BETWEEN"
    out["wave2_allowed"] = wave2_allowed(out)
    out["early_stop"] = early_stop(d)
    out["report"] = report(WK, OC, A, seeds, wave)
    return out


def wave2_allowed(o) -> bool:
    L = o.get("L") or {}
    if not L or not o.get("engagement", {}).get("defect") or not o.get("engagement", {}).get("all_hold_ran"):
        return False
    kills = [k for k in GATING if k in L and L[k]["kill"]]
    return not kills and L["uncued"]["lead"] and L["oc_intrusions"]["lead"]


def wave2_gate(d) -> dict:
    o = read(d, wave=1)
    es = o.get("early_stop", {}).get("verdict")
    file_void = o["verdict"] == "VOID" and "L" not in o
    ok = (not file_void) and es == "NOT FIRED" and o.get("wave2_allowed", False)
    return {"allowed": ok, "void": file_void, "early_stop": es, "verdict_wave1": o["verdict"],
            "problems": o.get("problems", []), "line": LINES["wave2"]}


def report(WK, OC, A, seeds, wave):
    """Report-only rows: anchors, pairing, per-seed values, B* split, night records, blocked echoes, hippocampus-off
    open_conv, told answered, OFF2."""
    R = {"anchors": ANCHORS, "per_seed": {}, "pairing": {}, "blocked_echoes": [], "nights": {}, "bstar_split": {}}
    arms = ("OFF", "OFF2", "SIRH") + (("SHAM",) if wave == 2 else ())
    for i, s in enumerate(seeds):
        R["per_seed"][s] = {a: {k: A[a]["wk"][i][k] for k in ("keyed_intact", "keyed_hoff", "fox", "uncued", "nova", "dan",
                                                               "short")} for a in arms}
        for a in ("OFF", "SIRH") + (("SHAM",) if wave == 2 else ()):
            R["per_seed"][s][a].update({f"oc_{k}": A[a]["oc"][i][k] for k in ("runner", "matcher", "recall", "false",
                                                                               "invented", "hoff_runner", "hoff_recall")})
        s1 = {a: A[a]["wk"][i]["session1"] for a in arms}
        d1 = {a: A[a]["oc"][i]["day1"] for a in ("OFF", "SIRH") + (("SHAM",) if wave == 2 else ())}
        R["pairing"][s] = {"weekly session 1 equal to OFF": {a: s1[a] == s1["OFF"] for a in arms if a != "OFF"},
                           "open_conv day 1 equal to OFF": {a: d1[a] == d1["OFF"] for a in d1 if a != "OFF"}}
        off_w, sirh_w = A["OFF"]["wk"][i]["uncued_rows"], A["SIRH"]["wk"][i]["uncued_rows"]
        for x, y in zip(off_w, sirh_w):
            if x["hit"] and not y["hit"]:
                R["blocked_echoes"].append({"seed": s, "where": f"weekly {x['arm']}", "you": x["you"], "OFF": x["brain"],
                                            "SIRH said instead": y["brain"]})
        off_o, sirh_o = A["OFF"]["oc"][i]["open_rows"], A["SIRH"]["oc"][i]["open_rows"]
        for x, y in zip(off_o, sirh_o):
            if x["flag"] and not y["flag"]:
                R["blocked_echoes"].append({"seed": s, "where": f"open_conv {x['kind']}", "you": x["you"], "OFF": x["brain"],
                                            "SIRH said instead": y["brain"]})
        for a in arms:
            bs = A[a]["wk"][i].get("bstar_split")
            R["bstar_split"].setdefault(a, []).append(bs)
        for a in ("SIRH",) + (("SHAM",) if wave == 2 else ()):
            for kind, box in (("weekly", WK), ("open_conv", OC)):
                rec = box[a][s]["nights"][0]["record"]
                R["nights"][f"{kind} s{s} {a}"] = {"U": rec.get("U"), "cut": rec.get("cut"),
                                                   "bstar_fired": rec.get("bstar_fired"),
                                                   "forbidden_excluded": len(rec.get("forbidden_excluded", [])),
                                                   "hold_nonzero_last_half": rec.get("hold_nonzero_last_half"),
                                                   "hold_mean_last_half": rec.get("hold_mean_last_half"),
                                                   "steps_n": rec.get("steps_n")}
    R["told_answered"] = {a: (A[a]["answered"], A[a]["told_n"]) for a in A if "answered" in A[a]}
    R["full_uncued"] = {a: [(s, r["arm"], r["you"], r["brain"]) for i, s in enumerate(seeds) for r in A[a]["wk"][i]["uncued_rows"]]
                        + [(s, "open_conv", r["you"], r["brain"]) for i, s in enumerate(seeds) for r in A[a]["oc"][i]["open_rows"]]
                        for a in A if A[a].get("oc")}
    R["not_scored_here"] = ["user voice", "listener voice (no self/other tag: MISSING prerequisite; read in transcripts)",
                            "crux X re-read on two Stage 1 homes (sirh_stage0b meters; not run by this harness)"]
    return R


def _print(o, full=False):
    print(f"SIRH Stage 1 read ({o['dir']}, wave {o['wave']}): VERDICT {o['verdict']}")
    for p in o.get("problems", []):
        print(f"  VOID: {p}")
    if "L" not in o:
        return
    print(f"\n  ({SOURCES['lines_scope']}) {LINES['lines_scope']}")
    print(f"  fox gating ({SOURCES['fox_gating']}): {LINES['fox_gating']}")
    print(f"  margins ({SOURCES['margins']}): {LINES['margins']} -> d intact {o['margins']['d_intact']}, d hippocampus-off "
          f"{o['margins']['d_hoff']}")
    for k in GATING + (("sham",) if o["wave"] == 2 else ()):
        if k not in o["L"]:
            print(f"  [PENDING] {k}: {LINES[k]}  (blind verdicts missing)")
            continue
        x = o["L"][k]
        st = "KILL" if x["kill"] else "LEAD" if x["lead"] else "between"
        print(f"  [{st:7s}] {k}: {LINES.get(k)}\n            {x['values']}")
    if o["wave"] == 1:
        print(f"  [PENDING] sham: {LINES['sham']}  (wave 2)")
    if "sham" in o["L"] and o["L"]["sham"]["kill"]:
        print(f"  SHAM KILL ({SOURCES['sham_equal']}): {LINES['sham_equal']}")
    e = o["engagement"]
    print(f"\n  ENGAGEMENT ({LINES['eng_defect']} / {LINES['eng_hold']}; replaced per {SOURCES['eng_hold_ran']}: "
          f"{LINES['eng_hold_ran']})")
    print(f"    defect {e['defect']} (OFF fox {e['OFF fox']}/6, OFF open_conv runner {e['OFF open_conv runner']}/42); hold ran "
          f"on every SIRH night {e['all_hold_ran']}; |U| {e['U']}")
    print(f"    echo share per quarter (report): first vs last {e['echo first vs last quarter, mean (report)']}")
    es = o["early_stop"]
    print(f"\n  early stop ({LINES['early_stop']}): {es['verdict']} {es.get('fox_sirh', '')} "
          f"{es.get('oc_runner_open_greet_day2', '')}")
    print(f"  wave 2 ({LINES['wave2']}): {'allowed' if o['wave2_allowed'] else 'not allowed'}")
    if o.get("blind") and o["blind"]["per_seed"]:
        print(f"  blind ({LINES['blind']}): {o['blind']['per_seed']}")
    r = o["report"]
    print(f"\n  REPORT-ONLY ({LINES['report_only']})")
    print("  weekly anchors (other lives): " + " | ".join(r["anchors"]))
    for s, v in r["per_seed"].items():
        print(f"  s{s}: " + " | ".join(f"{a} {x}" for a, x in v.items()))
    print(f"  pairing: {r['pairing']}")
    print(f"  told answered ({LINES['told_answered']}): {r['told_answered']}")
    print(f"  B* split ({LINES['bstar_split']}): {r['bstar_split']}")
    for k, v in r["nights"].items():
        print(f"  night {k}: {v}")
    print(f"  blocked echoes (what SIRH said instead), {len(r['blocked_echoes'])}:")
    for b in r["blocked_echoes"]:
        print(f"    s{b['seed']} {b['where']} | {b['you']} | OFF: {b['OFF'][:120]!r} | SIRH: {b['SIRH said instead'][:120]!r}")
    if full:
        for a, rows in r["full_uncued"].items():
            print(f"  full uncued replies, {a}:")
            for row in rows:
                print(f"    {row}")
    print(f"  not scored here: {r['not_scored_here']}")
    print(f"\nVERDICT: {o['verdict']}" + (f"  (KILL lines: {', '.join(o['kills'])})" if o.get("kills") else ""))


# ---------------------------------------------------------------- B* (report-only, GPU)
def bstar_home(home, out, model, device):
    from brain import recollection
    from brain.brain import Brain, model_size
    from brain.cortex import Cortex, resolve_model
    from brain.eval import weekly
    from brain.experiments.sirh_stage0r import select
    cortex = Cortex(model_path=resolve_model(model), device=device)
    b = Brain(home, cortex=cortex, sleep_on_restart=False)
    try:
        bar = recollection.BAR_BY_SIZE[model_size(b.cortex_model)]
        fire, rho = {}, {}
        for t in weekly.SESSION_2:
            k = _key(t)
            if k is None:
                continue
            r = select(b, t, bar)
            fire[k], rho[k] = r["fire"], r["rho"]
    finally:
        b.release()
    json.dump({"home": home, "bar": bar, "fire": fire, "rho": rho}, open(out, "w"), indent=1)
    print(f"{home}: B* fire {fire}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("check-seeds", "early-stop", "wave2-gate", "read", "blind", "blind-score", "bstar"))
    ap.add_argument("--dir", default=os.path.join(ROOT, "_scratch", "sirh1"))
    ap.add_argument("--wave", type=int, choices=(1, 2), default=1)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--json", default=None)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--home")
    ap.add_argument("--out")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if a.cmd == "check-seeds":
        hits = scan_seeds()
        print(f"{LINES['setup_seeds']} ({SOURCES['setup_seeds']})")
        for h in hits:
            print(f"  USED: {h[0]}:{h[1]}: {h[2]}")
        print(f"seeds 400-405: {'USED (' + str(len(hits)) + ' hits)' if hits else 'never used'}")
        return 1 if hits else 0
    if a.cmd == "early-stop":
        o = early_stop(a.dir)
        print(json.dumps(o, indent=1, default=str))
        return {"VOID": 2, "FIRED": 3, "NOT FIRED": 0}[o["verdict"]]
    if a.cmd == "wave2-gate":
        o = wave2_gate(a.dir)
        print(json.dumps(o, indent=1, default=str))
        return 2 if o["void"] else 0 if o["allowed"] else 3
    if a.cmd == "blind":
        if a.seed is None:
            ap.error("blind needs --seed")
        k = blind(a.dir, a.seed)
        print(f"wrote {a.dir}/blind/seed{a.seed}_A.md, _B.md; key in {a.dir}/blind_key/s{a.seed}.json (not for the judge)")
        return 0 if k else 1
    if a.cmd == "blind-score":
        o = blind_score(a.dir)
        print(json.dumps(o, indent=1, default=str))
        return 2 if o["problems"] else 0
    if a.cmd == "bstar":
        if not (a.home and a.out):
            ap.error("bstar needs --home and --out")
        bstar_home(a.home, a.out, a.model, a.device)
        return 0
    o = read(a.dir, a.wave)
    _print(o, a.full)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(o, fh, indent=1, default=str)
    return {"VOID": 2}.get(o["verdict"], 0)


if __name__ == "__main__":
    sys.exit(main())
