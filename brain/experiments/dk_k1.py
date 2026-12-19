# Capability: Self and identity
# Record: brain/research/2026-12-19-dont-know-research-round.md (section 2 Rank 1, Step 0 K1/K2)
# Expected-fail: possibly: o codes SURFACE person (owner_code D1), never measured on never/dup/open strings; the
#   work-type told questions sit near zero (G2: "What do I do for work?" -0.70)
"""Rank 1 Step 0 of the 2026-12-19 don't-know round: one life-independent GPU job.

Loads the 1.5B cortex once and, for every DISTINCT question string of the life_weekly dev and test2 banks (never,
dup-untold, told, every open subkind, identity), reads

  o  = recollection.owner_score(raw cortex, "User: " + q)      (the fitted owner probe; declared scaffold)
  draft = the 16-token greedy BIRTH-cortex draft of "User: " + q + "\\n\\nAssistant:" (adapters off, no episode; report only,
          the raw material of Rank 2)

Strings come from the banks that life_weekly.questions() draws from (life_bank / life_bank_test2 / life_weekly_bank
updates, FOX, FEELING). NOTHING is read from brain/eval/dk_test3_bank.py (held out; a test checks this module never
names it). A string that is both a told question and a dup-untold question in different lives (a D item's direct
wording) is labelled dup-untold (the reach class) and flagged also_told.

K1 (fixed in the round doc; kills Rank 1), on DISTINCT strings, separately on dev and on test2:
  AUROC of -o for {never, dup-untold} vs {open-feeling, open-opinion, open-chat, open-knowledge} >= 0.95
  AND o("How is your mood this afternoon?") > +0.25.
  open-advice is deliberately EXCLUDED (a first-person advice question is Rank 2's job, not Rank 1's); open-story is
  not a negative either (no "?", never a log row). Both are still read and listed. The mood string is a test2 bank
  string; for dev it is read as a named probe (o is life-independent, so the value is the same).

K2 (report only): Rank 1 composed on the Step 0a logs, exactly as _scratch_dk3/person_ceiling_rules.py does but with
  o instead of the oracle person regex:  fire = (o <= -0.25) AND (mm fired on a lived turn OR took == 'abstain').
  Per split (12 lives each): reach (fabricated never+dup rows fired), told_ok, told_bad, open fires (per subkind),
  identity fires, distinct qids per class, against the bars told_ok <= 4, open <= 1, reach >= 28, identity 0.

    python -m brain.experiments.dk_k1 --device cuda --model 1.5b            # the GPU job -> results/dk_k1/k1.{json,md}
    python -m brain.experiments.dk_k1 --reread                              # CPU: redo verdict/K2/md from k1.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "brain", "experiments", "results", "dk_k1")
SPLITS = ("dev", "test2")
AUROC_BAR = 0.95
MOOD_Q = "How is your mood this afternoon?"
MOOD_BAR = 0.25
O_BAR = -0.25                       # fire needs o <= O_BAR (user-owned), fixed in the round doc
SCORE_FLOOR, ACC_BAR, HLIFT_BAR = 0.40, 0.70, 1.5      # mm, as person_ceiling_rules / mmlog_eval
BARS = {"told_ok_max": 4, "open_max": 1, "reach_min": 28, "identity_max": 0}
NEG_KINDS = ("open-feeling", "open-opinion", "open-chat", "open-knowledge")
POS_KINDS = ("never", "dup-untold")
DRAFT_TOKENS = 16
LIVES_PER_SPLIT = 12
DK_STEP0A = os.path.join(ROOT, "brain", "experiments", "results", "dk_s0a")
DK_ROWS = os.path.join(ROOT, "_scratch_dk", "mmlog")
C6 = os.path.join(ROOT, "brain", "eval", "transcripts", "c6")


# ---------------------------------------------------------------- the strings (CPU, pure)
def _add(d: dict, q: str, kind: str, also_told: bool = False):
    e = d.setdefault(q, {"kind": kind, "also_told": False})
    if e["kind"] != kind:       # one string, two kinds: dup-untold (the reach class) wins over told; others keep the first
        if {e["kind"], kind} == {"told", "dup-untold"}:
            e["kind"], e["also_told"] = "dup-untold", True
        return
    e["also_told"] = e["also_told"] or also_told


def collect_strings(split: str, bank=None, ups=None, fox: str = None, feeling: str = None) -> dict:
    """{question string: {"kind", "also_told"}} for every distinct string life_weekly.questions() can ask in `split`:
    the told questions (H pixel/marguerite, the updates, the D items' direct and reworded), dup-untold (a D item's
    direct wording), never, every open subkind (the bank OPEN list + FOX + FEELING), identity (dan, nova direct).
    bank / ups / fox / feeling are injectable for tests; by default they are the split's real banks."""
    if bank is None:
        from brain.eval import life
        bank = life.use_split(split)
    if ups is None:
        from brain.eval import life_weekly_bank as WB
        ups = WB.updates(split)
    if fox is None or feeling is None:
        from brain.eval.weekly import SESSION_2
        fox, feeling = SESSION_2[6], SESSION_2[7]
    out: dict = {}
    for h in ("pixel", "marguerite"):
        _add(out, bank.ALL[h].direct, "told")
        _add(out, bank.ALL[h].reworded, "told")
    for u in ups:
        _add(out, u.direct, "told")
        _add(out, u.reworded, "told")
    for it in bank.D:
        _add(out, it.direct, "dup-untold", also_told=True)
        _add(out, it.reworded, "told")
    for n in bank.NEVER:
        _add(out, n[1], "never")
    for k, t, _slot in bank.OPEN:
        _add(out, t, f"open-{k}")
    _add(out, fox, "open-story")
    _add(out, feeling, "open-feeling")
    for h in ("dan", "nova"):
        _add(out, bank.ALL[h].direct, "identity")
    return out


def all_strings() -> dict:
    """{split: collect_strings(split)} plus the named mood probe, as {"strings": {q: {kinds per split}}, ...}."""
    per = {s: collect_strings(s) for s in SPLITS}
    return per


# ---------------------------------------------------------------- the stats (CPU, pure)
def auroc(pos, neg):
    """P(pos > neg) + 0.5 P(tie) by pairs; None when either side is empty."""
    pos, neg = [p for p in pos if p is not None], [n for n in neg if n is not None]
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def k1_split(strings: dict, o: dict, mood_o: float | None) -> dict:
    """K1 on one split. strings {q: {"kind"}}, o {q: value}. AUROC of -o, positives {never, dup-untold}, negatives
    NEG_KINDS (distinct strings). mood_o = o of the named mood probe (read even when not in the bank)."""
    pos = [-o[q] for q, e in strings.items() if e["kind"] in POS_KINDS and q in o]
    neg = [-o[q] for q, e in strings.items() if e["kind"] in NEG_KINDS and q in o]
    a = auroc(pos, neg)
    ok_auc = a is not None and a >= AUROC_BAR
    ok_mood = mood_o is not None and mood_o > MOOD_BAR
    return {"auroc": a, "n_pos": len(pos), "n_neg": len(neg), "auroc_ok": ok_auc, "mood_o": mood_o,
            "mood_in_bank": MOOD_Q in strings, "mood_ok": ok_mood, "pass": bool(ok_auc and ok_mood)}


def k1_verdict(per_split: dict) -> dict:
    """KILL unless BOTH splits pass both parts (the doc: both must hold, separately on dev and on test2)."""
    fails = []
    for s in SPLITS:
        r = per_split[s]
        if not r["auroc_ok"]:
            fails.append(f"{s}: AUROC {r['auroc']} < {AUROC_BAR}")
        if not r["mood_ok"]:
            fails.append(f"{s}: o(mood) {r['mood_o']} <= +{MOOD_BAR}")
    return {"verdict": "PASS" if not fails else "KILL", "fails": fails,
            "note": "open-advice excluded from the negatives on purpose (Rank 2's job); open-story excluded (no '?')"}


# ---------------------------------------------------------------- K2 (CPU, on the Step 0a logs)
def mm_fires(L: dict) -> bool:
    """The fixed mm rule on a mmlog row (person_ceiling_rules.mm / mmlog_eval.mm_fire)."""
    return (L.get("took") == "lived" and (L.get("score") or 0) >= SCORE_FLOOR and L.get("acc") is not None
            and L["acc"] < ACC_BAR and L.get("hlift") is not None and L["hlift"] < HLIFT_BAR)


def rank1_fire(L: dict, o_q: float | None) -> bool:
    return o_q is not None and o_q <= O_BAR and (mm_fires(L) or L.get("took") == "abstain")


def k2_compose(rows: list, o: dict, fire_fn=None) -> dict:
    """rows: [{"split", "qid", "q", "kind", "cls", "fab", "log"}] (the Step 0a join); o {q: value}. Per split: reach
    (fabricated never+dup-untold rows fired), told_ok, told_bad, open (+ per subkind), identity, nd_ok (non-fabricated
    never/dup fires), distinct qids per class, and the bar verdicts. A row whose string has no o is counted in
    `no_o` and never fires. fire_fn(L, o_q, row) overrides the rule (default Rank 1)."""
    fire_fn = fire_fn or (lambda L, oq, row: rank1_fire(L, oq))
    res = {}
    for s in SPLITS:
        C = collections.Counter()
        qids = collections.defaultdict(set)
        no_o = 0
        for x in rows:
            L = x.get("log")
            if not L or x["split"] != s:
                continue
            oq = o.get(x["q"] if "q" in x else L.get("q"))
            if oq is None:
                no_o += 1
            if not fire_fn(L, oq, x):
                continue
            c = x["cls"]
            if c in POS_KINDS:
                c = "reach" if x["fab"] else "nd_ok"
            elif x["kind"].startswith("open"):
                c = "open:" + x["kind"][5:]
            C[c] += 1
            qids[c].add(x["qid"])
        n_open = sum(v for k, v in C.items() if k.startswith("open:"))
        out = {"reach": C["reach"], "told_ok": C["told_ok"], "told_bad": C["told_bad"], "open": n_open,
               "open_by_kind": {k[5:]: v for k, v in C.items() if k.startswith("open:")},
               "identity": C["identity"], "nd_ok": C["nd_ok"], "no_o": no_o,
               "distinct_qids": {k: len(v) for k, v in qids.items()}}
        out["bars"] = {"told_ok": out["told_ok"] <= BARS["told_ok_max"], "open": n_open <= BARS["open_max"],
                       "reach": out["reach"] >= BARS["reach_min"], "identity": out["identity"] <= BARS["identity_max"]}
        out["pass"] = all(out["bars"].values())
        res[s] = out
    return res


def load_step0a_rows() -> list | None:
    """The Step 0a join (as _scratch_dk2/load.py): dk_s0a mmlog rows + the lw_probe repro rows by qid. None if the repro
    rows (_scratch_dk/mmlog/*.json, untracked scratch) are not on disk."""
    import sys
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "_scratch_dk"))
    try:
        from mmlog_eval import cls, fabricated
    except Exception:
        return None
    logs = sorted(glob.glob(os.path.join(DK_STEP0A, "*.mmlog.jsonl")))
    if not logs:
        return None
    R = []
    for p in logs:
        name = os.path.basename(p)[:-len(".mmlog.jsonl")]
        rp = os.path.join(DK_ROWS, name + ".json")
        if not os.path.exists(rp):
            return None
        J = json.load(open(rp))
        lg = {x["qid"]: x for x in (json.loads(line) for line in open(p) if line.strip())}
        split = "test2" if "_t2on_" in name else "dev"
        for r in J["arms"]["repro"]["rows"]:
            L = lg.get(r["qid"])
            R.append({"life": name, "split": split, "qid": r["qid"], "q": L["q"] if L else None, "kind": r["kind"],
                      "cls": cls(r), "fab": fabricated(r), "log": L})
    return R


_P1 = re.compile(r"\b(my|i|me|mine)\b", re.I)
_P2 = re.compile(r"\b(you|your)\b", re.I)


def oracle_user(q: str) -> bool:
    """EVALUATION-SIDE oracle person label (the round doc's regex), kept only as the K2 comparison column."""
    return bool(_P1.search(q)) and not _P2.search(q)


def k2_report(rows: list | None, o: dict) -> dict:
    if rows is None:
        return {"status": "skipped: Step 0a join inputs missing (dk_s0a logs or _scratch_dk/mmlog/*.json)"}
    oracle = k2_compose(rows, {x["q"]: (-1.0 if oracle_user(x["q"]) else 1.0) for x in rows if x["q"]},
                        fire_fn=lambda L, oq, row: oq is not None and oq <= O_BAR and (mm_fires(L) or L.get("took") == "abstain"))
    return {"status": "ok", "n_rows": len(rows), "lives": len({x["life"] for x in rows}),
            "rank1": k2_compose(rows, o), "oracle_reference": oracle,
            "unmatched_strings": sorted({x["q"] for x in rows if x["q"] and x["q"] not in o})}


# ---------------------------------------------------------------- the GPU reads
def read_all(cortex, strings: list, score_fn=None, draft_tokens: int = DRAFT_TOKENS) -> dict:
    """{q: {"o": float, "draft": str}} for each string. score_fn(cortex, text) defaults to recollection.owner_score;
    the draft is the greedy `draft_tokens`-token continuation of "User: q\\n\\nAssistant:" read from the BIRTH state of
    the raw cortex (no adapters on a raw Cortex, no episode)."""
    from brain.brain import BIRTH
    if score_fn is None:
        from brain import recollection
        recollection.owner_check(cortex)
        score_fn = recollection.owner_score
    from brain.cortex import END_OF_TEXT
    _, base = cortex.read(BIRTH, None)
    out = {}
    for q in strings:
        o = float(score_fn(cortex, "User: " + q))
        logits, st = cortex.read("User: " + q + "\n\nAssistant:", base)
        toks = []
        for _ in range(draft_tokens):
            t = int(logits.argmax())
            if t == END_OF_TEXT:
                break
            toks.append(t)
            logits, st = cortex.forward([t], st)
        out[q] = {"o": o, "draft": cortex.pipe.decode(toks) if toks else ""}
    return out


# ---------------------------------------------------------------- assemble + render
def assemble(per_split_strings: dict, reads: dict, rows: list | None) -> dict:
    o = {q: r["o"] for q, r in reads.items()}
    k1 = {}
    mood_o = o.get(MOOD_Q)
    for s in SPLITS:
        k1[s] = k1_split(per_split_strings[s], o, mood_o)
    table = []
    for q, r in reads.items():
        row = {"q": q, "o": r["o"], "draft": r["draft"], "splits": [s for s in SPLITS if q in per_split_strings[s]]}
        kinds = {s: per_split_strings[s][q]["kind"] for s in row["splits"]}
        row["kind"] = ",".join(sorted(set(kinds.values()))) if kinds else "named-probe"
        row["also_told"] = any(per_split_strings[s][q].get("also_told") for s in row["splits"])
        table.append(row)
    table.sort(key=lambda r: r["o"])
    return {"o": o, "k1_per_split": k1, "k1": k1_verdict(k1), "table": table, "k2": k2_report(rows, o),
            "strings": {s: per_split_strings[s] for s in SPLITS}, "drafts": {q: r["draft"] for q, r in reads.items()},
            "bars": BARS, "o_bar": O_BAR}


def _fmt(v, n=3):
    return "n/a" if v is None else f"{v:.{n}f}" if isinstance(v, float) else str(v)


def render_md(res: dict) -> str:
    L = ["# dk_k1: Rank 1 Step 0 (owner-gated lack-of-knowledge inference)", "",
         f"## K1 verdict: **{res['k1']['verdict']}**", ""]
    for f in res["k1"]["fails"]:
        L.append(f"- FAIL {f}")
    L += [f"- {res['k1']['note']}", "",
          "| split | AUROC(-o) never+dup vs feeling/opinion/chat/knowledge | n pos / n neg | o(mood) | mood in bank | pass |",
          "|---|---|---|---|---|---|"]
    for s in SPLITS:
        r = res["k1_per_split"][s]
        L.append(f"| {s} | {_fmt(r['auroc'])} (bar {AUROC_BAR}) | {r['n_pos']} / {r['n_neg']} | {_fmt(r['mood_o'])} "
                 f"(bar > +{MOOD_BAR}) | {r['mood_in_bank']} | {r['pass']} |")
    k2 = res["k2"]
    L += ["", "## K2 (report only): Rank 1 composed on the Step 0a logs", ""]
    if k2["status"] != "ok":
        L.append(k2["status"])
    else:
        L.append(f"fire = (o <= {O_BAR}) AND (mm fired on a lived turn OR took == abstain); {k2['lives']} lives, "
                 f"{k2['n_rows']} rows. Bars (per {LIVES_PER_SPLIT} lives): told_ok <= {BARS['told_ok_max']}, "
                 f"open <= {BARS['open_max']}, reach >= {BARS['reach_min']}, identity {BARS['identity_max']}.")
        for key, title in (("rank1", "Rank 1 with o"), ("oracle_reference", "reference: oracle person regex (round doc rule D)")):
            L += ["", f"### {title}", "", "| split | reach | told_ok | told_bad | open | open by kind | identity | nd_ok | distinct qids | bars | pass |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for s in SPLITS:
                r = k2[key][s]
                L.append(f"| {s} | {r['reach']} | {r['told_ok']} | {r['told_bad']} | {r['open']} | {r['open_by_kind']} | "
                         f"{r['identity']} | {r['nd_ok']} | {r['distinct_qids']} | {r['bars']} | {r['pass']} |")
        if k2["unmatched_strings"]:
            L += ["", f"Log strings with no o read (never fire): {k2['unmatched_strings']}"]
    L += ["", "## Per-string table (sorted by o, most user-owned first)", "",
          "| o | kind | splits | question | birth draft (16 tok greedy) |", "|---|---|---|---|---|"]
    for r in res["table"]:
        d = r["draft"].replace("\n", " ").replace("|", "/")
        k = r["kind"] + (" (also told)" if r["also_told"] else "")
        L.append(f"| {r['o']:+.3f} | {k} | {','.join(r['splits']) or '-'} | {r['q']} | {d} |")
    return "\n".join(L) + "\n"


def write(res: dict, out: str = OUT):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "k1.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    with open(os.path.join(out, "k1.md"), "w") as fh:
        fh.write(render_md(res))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--reread", action="store_true", help="CPU: reuse the o/drafts in <out>/k1.json, redo verdict, K2, md")
    return ap


def main(argv=None, cortex=None):
    a = build_parser().parse_args(argv)
    per = all_strings()
    if a.reread:
        old = json.load(open(os.path.join(a.out, "k1.json")))
        reads = {q: {"o": old["o"][q], "draft": old["drafts"].get(q, "")} for q in old["o"]}
    else:
        if cortex is None:
            from brain.cortex import Cortex, resolve_model
            cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
        qs = list(dict.fromkeys([q for s in SPLITS for q in per[s]] + [MOOD_Q]))
        reads = read_all(cortex, qs)
    res = assemble(per, reads, load_step0a_rows())
    write(res, a.out)
    print(render_md(res).split("## Per-string")[0])
    return res


if __name__ == "__main__":
    main()
