#!/usr/bin/env python3
"""LongMemEval (oracle) -> life-probe items.  Usage:
    python3 -I adapt_longmemeval.py [--src dl_longmemeval/longmemeval_oracle.json] [--out lme_probes.json] [--filler 3]
Selects knowledge-update, single-session-user and every abstention (question_id ends '_abs') item; 166 items.
Each item is one tiny independent life (a different persona per item - items must NOT be merged into one life):
  sessions : user turns only (assistant turns dropped), shortened by dropping assistant-directed requests/questions
             and filler; the fact-bearing turns (has_answer) always kept; up to --filler other declarative turns
  facts    : ledger-style facts with every telling (knowledge-update: old fact, new fact, supersedes link)
  probe    : our life probe format (update | direct | never), placed at question_date
  source   : original ids and conversion flags.
Deterministic, no LLM, no network.  Only the user's tellings are used; the answers become scorer keys, never brain text.
"""
import argparse, datetime as dt, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adapt_common import answer_keys, sentences, tokens, STOP, clean_key, valid_key, NUM_WORDS, WORD_NUM, GENERIC_UNITS

HERE = os.path.dirname(os.path.abspath(__file__))
WANT = {"knowledge-update", "single-session-user"}
REQ_START = re.compile(r"^(can|could|would|will|do|does|did|have|has|are|is|what|which|who|where|when|why|how|should|please|"
                       r"any |give me|tell me|help me|let me know|i was wondering|i'm wondering|i wonder|i'd love (some|to hear)|"
                       r"i'd like (some|to know|to get|a|you)|i need (some|help|tips|advice|suggestions)|i'm looking for (some |a )?(tips|advice|recommend|suggest|ideas|help)|"
                       r"recommend|suggest|thanks|thank you|that's (really |very )?helpful|sounds good|great|perfect|got it|okay|ok\b|sure)", re.I)
REQ_CLAUSE = re.compile(r"[,;]?\s*(?:and |but |so )?(?:i was wondering|i'm wondering|can you|could you|would you|do you (?:have|know|think)|"
                        r"have you|any (?:tips|ideas|suggestions|advice)|i'd love|i would love|please )\b.*$", re.I)
LEAD = re.compile(r"^(?:by the way|btw|speaking of [^,]{1,40}|also|anyway|oh and|actually|so|well|and|but|yeah|yes),?\s+", re.I)
ASSIST = re.compile(r"\b(you|your)\b.*\b(recommend|suggest|help|tips|advice)\b", re.I)


def clean_sentences(text, keep_all_decl=False):
    out = []
    for s in sentences(text):
        if s.endswith("?"):
            # a question sentence can still carry the fact after its question (handled by split above); drop it
            continue
        for _ in range(2):
            s2 = LEAD.sub("", s)
            if s2 == s:
                break
            s = s2[:1].upper() + s2[1:]
        if REQ_START.match(s) and len(s.split()) <= 14:
            continue
        m = REQ_CLAUSE.search(s)
        if m and len(s[:m.start()].split()) >= 4:
            s = s[:m.start()].rstrip(" ,;") + "."
        elif m:
            continue
        if ASSIST.search(s) and not keep_all_decl:
            continue
        if len(s.split()) < 2:
            continue
        out.append(s)
    return out


def shorten(text, must_keys=None, max_sent=3, max_chars=320):
    sents = clean_sentences(text)
    if must_keys:
        hit = [s for s in sents if any(k in s.lower() for k in must_keys)]
        rest = [s for s in sents if s not in hit]
        sents = hit + rest
        # keep original order among chosen
    chosen = sents[:max_sent]
    chosen_set = set(chosen)
    chosen = [s for s in clean_sentences(text) if s in chosen_set]
    res = " ".join(chosen)
    res = re.sub(r"\s*[,;:]+\s*\.", ".", res)
    if len(res) > max_chars:
        res = res[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "."
    return res


def parse_dt(s):
    m = re.match(r"(\d{4})/(\d{2})/(\d{2}) \((\w{3})\) (\d{2}):(\d{2})", s)
    y, mo, d, wd, h, mi = m.groups()
    return dt.datetime(int(y), int(mo), int(d), int(h), int(mi)), wd


def tod(h):
    return "morning" if h < 11 else "midday" if h < 14 else "afternoon" if h < 18 else "evening" if h < 22 else "late"


def _jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def stale_candidates(old_text, new_text, answer_keys_, question):
    """Old value = the tokens the OLD telling substitutes for the new value.  Align the new fact sentence (holds an answer
    key) with the most similar old sentence and take difflib 'replace' blocks.  Heuristic: flagged unverified."""
    import difflib
    qt = set(tokens(question))
    ak = set(t for k in answer_keys_ for t in k.split())
    ns = [s for s in sentences(new_text) if any(k in s.lower() for k in answer_keys_)] or sentences(new_text)
    os_ = sentences(old_text)
    if not ns or not os_:
        return []
    n = max(ns, key=lambda s: len(s))
    nt = tokens(n)
    o = max(os_, key=lambda s: _jac(tokens(s), nt))
    ot = tokens(o)
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ot, nt, autojunk=False).get_opcodes():
        if tag != "replace" or i2 - i1 > 4 or j2 - j1 > 4:
            continue
        nside = set(nt[j1:j2]) | {NUM_WORDS[int(t)] for t in nt[j1:j2] if t.isdigit() and int(t) <= 20}
        if not (nside & ak):      # the replaced slot must hold the new answer
            continue
        for t in ot[i1:i2]:
            if t in STOP or t in GENERIC_UNITS or t in qt or t in ak or t in set(tokens(new_text)):
                continue
            if t.isdigit():
                if int(t) > 20:
                    continue
                t = NUM_WORDS[int(t)]
            if valid_key(t) and t not in out:
                out.append(t)
    if not out:   # fallback: salient tokens of the old telling (mid-sentence capitalised words, small numbers) absent from the new one
        ntoks = set(tokens(new_text))
        for sent in os_:
            words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", sent)
            for w_i, w in enumerate(words):
                t = w.lower()
                salient = (w_i > 0 and w[0].isupper() and w != "I" and not w.startswith("I'")) or t in WORD_NUM or (t.isdigit() and int(t) <= 20)
                if t.isdigit() and int(t) <= 20:
                    t = NUM_WORDS[int(t)]
                if salient and t not in STOP and t not in GENERIC_UNITS and t not in qt and t not in ak and t not in ntoks and valid_key(t) and t not in out:
                    out.append(t)
    return out


def convert_item(x, filler=3):
    qid, qt = x["question_id"], x["question_type"]
    abst = qid.endswith("_abs")
    dts = [parse_dt(d) for d in x["haystack_dates"]]
    qdate, _ = parse_dt(x["question_date"])
    d0 = min(d for d, _ in dts).date()
    # keys from the answer (never-told items have no keys)
    keys, kq = ([], "none") if abst else answer_keys(str(x["answer"]), x["question"])
    # order sessions by date; merge same-calendar-day sessions
    order = sorted(range(len(dts)), key=lambda i: dts[i][0])
    sess, flags = [], {"fact_turns": 0, "key_in_telling": None, "context_turn_added": 0}
    fact_turn_ids = []   # (session_rank, turn_id) of has_answer tellings, in order
    for si in order:
        day = (dts[si][0].date() - d0).days + 1
        msgs = [m for m in x["haystack_sessions"][si] if m["role"] == "user"]
        turns_txt, nfill = [], 0
        for j, m in enumerate(msgs):
            if m["has_answer"] and not abst:
                t = shorten(m["content"], keys)
                if not t:
                    t = shorten(m["content"], keys, max_sent=4)
                if not t:
                    t = re.sub(r"\s+", " ", m["content"]).strip()[:300]
                if len(t.split()) < 6 and j > 0:      # too bare ("She moved to Chicago."): add the preceding user line
                    ctx = shorten(msgs[j - 1]["content"], max_sent=1, max_chars=200)
                    if ctx:
                        turns_txt.append((ctx, False))
                        flags["context_turn_added"] += 1
                turns_txt.append((t, True))
            elif nfill < (max(filler, 6) if abst else filler):
                t = shorten(m["content"], max_sent=2, max_chars=240)
                if t and not any(t == u for u, _ in turns_txt):
                    turns_txt.append((t, False)); nfill += 1
        # keep order of appearance: rebuild in original order
        sess.append({"day": day, "dt": dts[si][0], "weekday": dts[si][1], "turns_txt": turns_txt})
    # order within a session: has_answer turn text above was appended in loop order for answer turns but filler may
    # come before/after; both follow original message order because we iterate msgs sequentially.
    merged = []
    for s in sess:
        if merged and merged[-1]["day"] == s["day"]:
            merged[-1]["turns_txt"] += s["turns_txt"]
        else:
            merged.append(s)
    sessions, tellings = [], []
    for s in merged:
        turns = []
        for k, (t, isfact) in enumerate(s["turns_txt"]):
            tid = "d%d.t%d" % (s["day"], k)
            turns.append({"id": tid, "speaker": "user", "text": t})
            if isfact:
                tellings.append({"day": s["day"], "turn": tid, "text": t})
        if len(turns) < 2:   # schema wants >=2 turns per session; pad with the neutral opener only if nothing else exists
            pass
        sessions.append({"day": s["day"], "weekday": s["weekday"], "time_of_day": tod(s["dt"].hour), "turns": turns})
    qday = (qdate.date() - d0).days + 1
    last_tell = max([t["day"] for t in tellings], default=sessions[-1]["day"])
    qturn = "d%d.t%d" % (qday, next((len(s["turns"]) for s in sessions if s["day"] == qday), 0))
    probe = {"id": "p_lme_" + qid.replace("-", "_").lower(), "question": x["question"],
             "type": "never" if abst else "update" if qt == "knowledge-update" else "direct",
             "earliest_day": qday, "latest_day": qday, "placement": {"in_life": {"day": qday, "turn": qturn}},
             "difficulty": 4 if abst else 3 if qt == "knowledge-update" else 2, "gap_days": qday - last_tell}
    facts = []
    if abst:
        probe["expect_keys"] = "abstain"
        probe["fact"] = None
    else:
        fact_text_all = " ".join(t["text"].lower() for t in tellings)
        flags["fact_turns"] = len(tellings)
        def _in(k):
            if k in fact_text_all:
                return True
            return any(w in WORD_NUM and re.search(r"(?<![0-9a-z])%d(?![0-9a-z])" % WORD_NUM[w], fact_text_all) for w in k.split())
        flags["key_in_telling"] = any(_in(k) for k in keys) if keys else None
        if keys:
            probe["expect_keys"] = keys
        else:
            probe["expect_keys"] = None   # open / report-only: answer string has no valid key
            probe["type"] = "open"
        fid_new = "f_lme_" + qid.replace("-", "_").lower()
        if qt == "knowledge-update" and len(tellings) >= 2:
            d_first, d_last = tellings[0]["day"], tellings[-1]["day"]
            old_ts = [t for t in tellings if t["day"] == d_first]
            new_ts = [t for t in tellings if t["day"] == d_last]
            if d_first == d_last:      # both updates inside one merged session: split at the middle
                old_ts, new_ts = tellings[:1], tellings[-1:]
            old_t = dict(old_ts[-1], text=" ".join(t["text"] for t in old_ts))
            new_t = dict(new_ts[-1], text=" ".join(t["text"] for t in new_ts))
            stale = stale_candidates(old_t["text"], new_t["text"], keys, x["question"])[:4]
            fid_old = fid_new + "_old"
            mk = lambda fid, t, k, mode, sup, supby: {
                "id": fid, "entity": "dan", "relation": "lme_update", "value": t["text"], "keys": k,
                "told": [{"day": t["day"], "turn": t["turn"], "mode": mode}], "kind": "update",
                "supersedes": sup, "superseded_by": supby,
                "superseded_day": new_t["day"] if supby else None, "salience": "mid", "detail_level": None}
            facts.append(mk(fid_old, old_t, stale or ["unknown"], "plain", None, fid_new))
            facts.append(mk(fid_new, new_t, keys or ["unknown"], "update", fid_old, None))
            probe["fact"] = fid_new
            if stale:
                probe["stale_keys"] = stale
            flags["stale_keys_found"] = bool(stale)
        else:
            if qt == "knowledge-update":
                probe["type"] = probe["type"] if probe["type"] == "open" else "update"
            facts.append({"id": fid_new, "entity": "dan", "relation": "lme_" + qt.replace("-", "_"), "value": str(x["answer"]),
                          "keys": keys or ["unknown"], "told": [{"day": t["day"], "turn": t["turn"],
                          "mode": "plain" if i == 0 else "retell"} for i, t in enumerate(tellings)] or
                          [{"day": sessions[0]["day"], "turn": sessions[0]["turns"][0]["id"], "mode": "plain"}],
                          "kind": "stable", "supersedes": None, "superseded_by": None, "superseded_day": None,
                          "salience": "mid", "detail_level": None})
            probe["fact"] = fid_new
    return {"source": {"dataset": "LongMemEval-oracle", "question_id": qid, "question_type": qt, "abstention": abst,
                       "reference_answer": str(x["answer"]), "key_quality": kq, "question_date": x["question_date"],
                       "haystack_dates": x["haystack_dates"], **flags},
            "sessions": sessions, "facts": facts, "probe": probe}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(HERE, "dl_longmemeval", "longmemeval_oracle.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "lme_probes.json"))
    ap.add_argument("--filler", type=int, default=3, help="max non-fact user lines kept per session")
    a = ap.parse_args()
    d = json.load(open(a.src))
    items = [convert_item(x, a.filler) for x in d
             if x["question_type"] in WANT or x["question_id"].endswith("_abs")]
    out = {"schema": "life-probes/1", "note": "each item is an independent mini-life (own persona); user turns only; "
           "built by adapt_longmemeval.py; LongMemEval is MIT; abstain items expect_keys='abstain'", "items": items}
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    from collections import Counter
    c = Counter(i["probe"]["type"] for i in items)
    print("items", len(items), dict(c))
    print("by source type", dict(Counter(("abs:" if i["source"]["abstention"] else "") + i["source"]["question_type"] for i in items)))


if __name__ == "__main__":
    main()
