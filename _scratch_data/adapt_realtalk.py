#!/usr/bin/env python3
"""REALTALK -> held-out probe set.  Usage:
    python3 -I adapt_realtalk.py [--src dl_realtalk] [--out realtalk_heldout.json]
Terms (recorded in ADAPTERS_README.md): Apache-2.0 repo (LICENSE); README has no separate consent or usage clause (it
points to the paper); the data are real people's chats -> kept local, git-ignored, used as a PRIVATE held-out eval only,
never trained on, never redistributed, never quoted in committed files.
Each of the 10 two-person chats gives two views (one per speaker acting as the user telling the brain); only that
speaker's messages are shown.  A QA item is kept for a view when ALL its evidence turns exist and were written by that
speaker (so the brain was told everything the answer needs).  The question's alias for that speaker (the dataset uses
pseudonyms that differ from the speaker label, e.g. Kate for Emi) is replaced by 'Dan' (the brain's seeded user name).
Type mapping (REALTALK category is LoCoMo-style): cat 1 -> direct (list answers: any-of items); cat 2 (temporal) -> direct
when the answer has no calendar date, else open; cat 3 (inference) -> open (report-only).  No update/dup/never types exist
in REALTALK: counts for those are 0 by construction.  Deterministic, no LLM.
"""
import argparse, collections, datetime as dt, glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adapt_common import answer_keys, tokens

HERE = os.path.dirname(os.path.abspath(__file__))
QWORDS = set("what when where which who whom whose why how does did do is are was were has have had will would can could should "
             "in on at for of to and or the a an his her their its both either after before during since until about with from "
             "january february march april may june july august september october november december monday tuesday wednesday "
             "thursday friday saturday sunday new year christmas dec".split())
DATE_ANS = re.compile(r"\b(\d{1,2}[./]\d{1,2}[./]\d{2,4}|\d{1,2} (jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*|"
                      r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w* \d{1,2}|(19|20)\d\d|summer|winter|spring|fall|autumn)\b", re.I)


def parse(s):
    return dt.datetime.strptime(s, "%d.%m.%Y, %H:%M:%S")


def tod(h):
    return "morning" if h < 11 else "midday" if h < 14 else "afternoon" if h < 18 else "evening" if h < 22 else "late"


def sessions_of(d):
    ks = sorted((int(k[8:]), k) for k in d if re.fullmatch(r"session_\d+", k))
    return [(n, k, d[k], parse(d[k + "_date_time"])) for n, k in ks]


def find_aliases(d, idx):
    """alias names per speaker: capitalised tokens common in questions whose evidence is solely that speaker's."""
    names = [d["name"]["speaker_1"], d["name"]["speaker_2"]]
    cnt = {n: collections.Counter() for n in names}
    for q in d["qa"]:
        sp = {idx[e]["speaker"] for e in q["evidence"] if e in idx}
        if len(sp) != 1:
            continue
        s = next(iter(sp))
        for w in re.findall(r"\b[A-Z][a-z]+\b", re.sub(r"^\s*\w+\s", "", q["question"])):  # skip the sentence-initial wh-word
            if w.lower() not in QWORDS:
                cnt[s][w] += 1
    alias = {}
    for n in names:
        other = [m for m in names if m != n][0]
        al = set()
        nq = sum(1 for q in d["qa"] if {idx[e]["speaker"] for e in q["evidence"] if e in idx} == {n})
        best = [(c, w) for w, c in cnt[n].items() if c >= 3 and c > 2 * cnt[other].get(w, 0) and c >= 0.2 * max(nq, 1)]
        if best:
            al.add(max(best)[1])      # one pseudonym per speaker (e.g. Kate for Emi); places/people recur less
        al |= {t for t in re.findall(r"[A-Za-z]+", n) if len(t) > 2}
        alias[n] = al
    return alias


def _close(w, names):
    import difflib
    return any(difflib.SequenceMatcher(None, w.lower(), n.lower()).ratio() >= 0.8 for n in names)


def rewrite(q, mine, theirs):
    """None if the question names the other speaker or has no alias of this speaker; else alias -> 'Dan'.
    Alias match is exact (case-insensitive) or a close misspelling (difflib ratio >= 0.8, e.g. Muhammad/Muhhamed)."""
    words = set(re.findall(r"\b[A-Za-z][A-Za-z']+\b", q))
    if any(_close(w, theirs) for w in words if w[0].isupper() and w.lower() not in QWORDS):
        return None
    hit = {w for w in words if w[0].isupper() and w.lower() not in QWORDS and _close(w, mine)}
    if not hit:
        return None
    out = q
    for w in sorted(hit, key=len, reverse=True):
        out = re.sub(r"\b%s\b" % re.escape(w), "Dan", out)
    return out


def build_view(d, chat, user):
    other = [n for n in (d["name"]["speaker_1"], d["name"]["speaker_2"]) if n != user][0]
    sess = sessions_of(d)
    idx = {t["dia_id"]: dict(t, _day_session=n) for n, k, ts, dtm in sess for t in ts}
    alias = find_aliases(d, idx)
    d0 = min(x[3] for x in sess).date()
    # sessions: user turns only; merge sessions that fall on the same calendar day
    byday = collections.OrderedDict()
    for n, k, ts, dtm in sess:
        day = (dtm.date() - d0).days + 1
        e = byday.setdefault(day, {"day": day, "weekday": dtm.strftime("%a"), "time_of_day": tod(dtm.hour), "turns": [], "dia": {}})
        for t in ts:
            if t["speaker"] != user:
                continue
            txt = re.sub(r"\s+", " ", (t.get("clean_text") or "").strip())
            if not txt:
                continue
            tid = "d%d.t%d" % (day, len(e["turns"]))
            e["turns"].append({"id": tid, "speaker": "user", "text": txt[:900]})
            e["dia"][t["dia_id"]] = tid
    sessions = [e for e in byday.values() if len(e["turns"]) >= 1]
    dia2turn = {}
    for e in sessions:
        for dia, tid in e["dia"].items():
            dia2turn[dia] = (e["day"], tid)
    for e in sessions:
        del e["dia"]
    probes, facts, source, drop = [], [], {}, collections.Counter()
    for qi, q in enumerate(d["qa"]):
        ev = q["evidence"]
        if not ev or any(e not in idx for e in ev):
            drop["evidence_missing"] += 1; continue
        if any(idx[e]["speaker"] != user for e in ev):
            drop["not_all_user_evidence"] += 1; continue
        if any(e not in dia2turn for e in ev):
            drop["evidence_turn_empty"] += 1; continue
        qq = rewrite(q["question"], alias[user], alias[other])
        if qq is None:
            drop["names_other_or_no_alias"] += 1; continue
        cat = q.get("category")
        ans = str(q["answer"])
        keys, kq = answer_keys(ans, qq)
        ptype = "direct"
        if cat == 3 or not keys or (cat == 2 and DATE_ANS.search(ans)) or ans.strip().lower() in ("yes", "no"):
            ptype, keys = "open", []
        told = sorted({dia2turn[e] for e in ev})
        last_day = max(t[0] for t in told)
        pid = "p_rt_%s_%s_%d" % (chat, re.sub(r"\W+", "", user.lower()), qi)
        fid = "f_rt_%s_%s_%d" % (chat, re.sub(r"\W+", "", user.lower()), qi)
        probe = {"id": pid, "question": qq, "type": ptype, "earliest_day": last_day + 1, "latest_day": None,
                 "placement": {"checkpoints": True}, "difficulty": 2 if len(told) == 1 else 4 if len(told) >= 3 else 3,
                 "fact": fid, "expect_keys": keys or None}
        probe["gap_days"] = 1
        facts.append({"id": fid, "entity": "dan", "relation": "realtalk_qa", "value": ans[:300], "keys": keys or ["unknown"],
                      "told": [{"day": dday, "turn": tid, "mode": "plain" if i == 0 else "retell"} for i, (dday, tid) in enumerate(told)],
                      "kind": "stable", "supersedes": None, "superseded_by": None, "superseded_day": None,
                      "salience": "mid", "detail_level": None})
        probes.append(probe)
        source[pid] = {"original_question": q["question"], "reference_answer": ans, "category": cat, "n_evidence": len(ev),
                       "evidence": ev, "key_quality": kq}
    return {"view_id": "rt_%s_%s" % (chat, re.sub(r"\W+", "", user.lower())), "chat": chat, "user_speaker": user,
            "aliases": sorted(alias[user]), "n_days": max((e["day"] for e in sessions), default=0),
            "sessions": sessions, "facts": facts, "probes": probes, "source": source, "dropped": dict(drop)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(HERE, "dl_realtalk"))
    ap.add_argument("--out", default=os.path.join(HERE, "realtalk_heldout.json"))
    a = ap.parse_args()
    views = []
    for f in sorted(glob.glob(os.path.join(a.src, "Chat_*.json")), key=lambda p: int(re.search(r"Chat_(\d+)_", p).group(1))):
        d = json.load(open(f))
        chat = re.search(r"Chat_(\d+)_", f).group(1)
        for user in (d["name"]["speaker_1"], d["name"]["speaker_2"]):
            views.append(build_view(d, chat, user))
    out = {"schema": "probe-set/1", "split": "heldout",
           "note": "REALTALK (Apache-2.0), real people's chats: LOCAL, git-ignored, private held-out eval only; never train on it. "
                   "Each view = one speaker as the user; a view is an independent mini-life.", "views": views}
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    c = collections.Counter(p["type"] for v in views for p in v["probes"])
    print("views", len(views), "probes", sum(c.values()), dict(c))
    print("sessions", sum(len(v["sessions"]) for v in views), "user turns", sum(len(s["turns"]) for v in views for s in v["sessions"]))


if __name__ == "__main__":
    main()
