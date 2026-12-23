#!/usr/bin/env python3
"""CPU unit tests for adapt_longmemeval.py and adapt_realtalk.py.  Run:  python3 -I -m unittest test_adapters -v
(from this directory; uses synthetic fixtures, then a real-data pass if the downloads exist).  Read-only on downloads."""
import json, os, re, sys, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import adapt_common as C, adapt_longmemeval as L, adapt_realtalk as R


def lme_item(qid, qtype, q, a, sess, dates, qdate):
    return {"question_id": qid, "question_type": qtype, "question": q, "answer": a, "question_date": qdate,
            "haystack_dates": dates, "haystack_session_ids": ["s%d" % i for i in range(len(sess))],
            "haystack_sessions": sess, "answer_session_ids": []}


def U(t, ha=False): return {"role": "user", "content": t, "has_answer": ha}
def A(t): return {"role": "assistant", "content": t, "has_answer": False}


class Common(unittest.TestCase):
    def test_keys(self):
        k, q = C.answer_keys("25 minutes and 50 seconds (or 25:50)", "What was my best time?")
        self.assertIn("25 minutes and 50 seconds", k); self.assertEqual(q, "phrase")
        self.assertEqual(C.answer_keys("4", "How many?")[0], ["four"])
        self.assertEqual(C.answer_keys("$420", "How much?")[0], [])      # not expressible as a key -> open
        self.assertEqual(C.answer_keys("6:00 pm", "When?")[0], [])
        self.assertEqual(C.answer_keys("Yes.", "Did I?")[0], [])
        k, _ = C.answer_keys("University of Melbourne in Australia", "Where did I study?")
        self.assertIn("melbourne", k)
        self.assertTrue(all(C.valid_key(x) for x in k))

    def test_question_words_not_leaked(self):
        k, _ = C.answer_keys("9 months", "How many months have I used it?")
        self.assertTrue(all(C.valid_key(x) for x in k))


class LME(unittest.TestCase):
    def setUp(self):
        self.ku = lme_item("ku1", "knowledge-update", "How many Korean restaurants have I tried?", "four",
            [[U("Plan a menu, can you help?"), A("Sure"), U("Speaking of noodles, have you tried any? I've tried three different ones recently.", True),
              U("Can you give me tips?")],
             [U("By the way, I've now tried four different Korean restaurants. Thanks for the tips, can you suggest more?", True)]],
            ["2023/08/11 (Fri) 09:00", "2023/09/30 (Sat) 18:01"], "2023/10/08 (Sun) 21:51")
        self.ssu = lme_item("ss1", "single-session-user", "What is my commute?", "45 minutes each way",
            [[U("I'm looking for audiobooks. Any ideas?"), U("I've been listening to audiobooks during my daily commute, which takes 45 minutes each way.", True)]],
            ["2023/05/23 (Tue) 18:02"], "2023/05/30 (Tue) 08:00")
        self.ab = lme_item("ab1_abs", "multi-session", "When did I book the Airbnb in Sacramento?", "not enough",
            [[U("I booked an Airbnb in San Francisco last week."), U("Thanks!")]], ["2023/05/01 (Mon) 10:00"], "2023/05/20 (Sat) 10:00")

    def test_ku(self):
        it = L.convert_item(self.ku)
        p = it["probe"]
        self.assertEqual(p["type"], "update"); self.assertEqual(p["expect_keys"], ["four"]); self.assertEqual(p.get("stale_keys"), ["three"])
        self.assertEqual([f["supersedes"] for f in it["facts"]], [None, it["facts"][0]["id"]])
        self.assertEqual(it["facts"][0]["superseded_by"], it["facts"][1]["id"])
        txt = " ".join(t["text"] for s in it["sessions"] for t in s["turns"])
        self.assertNotIn("?", txt); self.assertNotIn("Can you", txt); self.assertNotIn("Thanks", txt)
        self.assertIn("three different ones", txt); self.assertIn("four different Korean restaurants", txt)
        self.assertEqual(it["sessions"][1]["day"], 51)
        self.assertEqual(p["earliest_day"], 59)
        self.assertEqual(C.probe_schema_errors(p), [])
        for f in it["facts"]: self.assertEqual(C.fact_schema_errors(f), [])

    def test_ssu_user_only(self):
        it = L.convert_item(self.ssu)
        self.assertEqual(it["probe"]["type"], "direct")
        self.assertNotIn("Any ideas", json.dumps(it["sessions"]))
        self.assertIn("45 minutes each way", json.dumps(it["sessions"]))
        self.assertEqual(it["source"]["key_in_telling"], True)

    def test_abstention(self):
        it = L.convert_item(self.ab)
        self.assertEqual(it["probe"]["type"], "never"); self.assertEqual(it["probe"]["expect_keys"], "abstain")
        self.assertIsNone(it["probe"]["fact"]); self.assertEqual(it["facts"], [])
        self.assertEqual(C.probe_schema_errors(it["probe"]), [])

    def test_open_when_no_key(self):
        x = lme_item("o1", "single-session-user", "How much did I spend?", "$800", [[U("I spent $800 on a handbag.", True), U("ok then")]],
                     ["2023/05/23 (Tue) 18:02"], "2023/05/30 (Tue) 08:00")
        it = L.convert_item(x)
        self.assertEqual(it["probe"]["type"], "open"); self.assertIsNone(it["probe"]["expect_keys"])
        self.assertEqual(C.probe_schema_errors(it["probe"]), [])

    def test_selection_and_determinism(self):
        data = [self.ku, self.ssu, self.ab, lme_item("tr1", "temporal-reasoning", "q?", "a", [[U("hi there friend")]], ["2023/05/23 (Tue) 18:02"], "2023/05/30 (Tue) 08:00")]
        with tempfile.TemporaryDirectory() as td:
            src, o1, o2 = [os.path.join(td, n) for n in ("s.json", "a.json", "b.json")]
            json.dump(data, open(src, "w"))
            for o in (o1, o2):
                sys.argv = ["x", "--src", src, "--out", o]; L.main()
            self.assertEqual(open(o1).read(), open(o2).read())
            self.assertEqual(len(json.load(open(o1))["items"]), 3)       # temporal-reasoning non-abs item excluded


def rt_turn(dia, sp, txt, dt): return {"clean_text": txt, "speaker": sp, "date_time": dt, "img_file": [], "img_url": [], "dia_id": dia}


class RealTalk(unittest.TestCase):
    def fixture(self):
        d = {"name": {"speaker_1": "Emi", "speaker_2": "Bo"},
             "session_1": [rt_turn("D1:1", "Emi", "I work at UCLA as a TA.", "29.12.2023, 22:42:04"), rt_turn("D1:2", "Bo", "Cool, I like pizza", "29.12.2023, 22:43:04"),
                           rt_turn("D1:3", "Emi", "", "29.12.2023, 22:44:04")],
             "session_1_date_time": "29.12.2023, 22:42:04",
             "session_2": [rt_turn("D2:1", "Emi", "I started skiing in 2013.", "30.12.2023, 10:00:00"), rt_turn("D2:2", "Bo", "I live in Houston", "30.12.2023, 10:01:00")],
             "session_2_date_time": "30.12.2023, 10:00:00",
             "session_3": [rt_turn("D3:1", "Emi", "Back again, same day", "30.12.2023, 22:00:00")], "session_3_date_time": "30.12.2023, 22:00:00",
             "qa": [{"question": "Where does Kate work?", "answer": "UCLA", "evidence": ["D1:1"], "category": 1},
                    {"question": "Where does Bo live?", "answer": "Houston", "evidence": ["D2:2"], "category": 1},
                    {"question": "Where does Kate work and where does Bo live?", "answer": "UCLA", "evidence": ["D1:1", "D2:2"], "category": 1},
                    {"question": "When did Kate start skiing?", "answer": "2013", "evidence": ["D2:1"], "category": 2},
                    {"question": "Does Kate like it?", "answer": "Probably", "evidence": ["D1:1"], "category": 3},
                    {"question": "Where does Kate vacation?", "answer": "Paris", "evidence": ["D9:9"], "category": 1}]}
        # make 'Kate' the frequent alias for Emi: add repeated single-speaker questions
        for i in range(4):
            d["qa"].append({"question": "What did Kate do on day %d?" % i, "answer": "worked", "evidence": ["D1:1"], "category": 1})
        d["qa"].append({"question": "Where does Bo live?", "answer": "Houston", "evidence": ["D2:2"], "category": 1})
        return d

    def test_view(self):
        v = R.build_view(self.fixture(), "t", "Emi")
        self.assertIn("Kate", v["aliases"])
        texts = [t["text"] for s in v["sessions"] for t in s["turns"]]
        self.assertNotIn("Cool, I like pizza", texts); self.assertNotIn("", texts)
        self.assertEqual([s["day"] for s in v["sessions"]], [1, 2])          # sessions 2 and 3 are the same day -> merged
        self.assertEqual([t["id"] for t in v["sessions"][1]["turns"]], ["d2.t0", "d2.t1"])
        qs = [p["question"] for p in v["probes"]]
        self.assertIn("Where does Dan work?", qs)
        self.assertFalse(any("Bo" in q.split() or "Kate" in q for q in qs))   # other speaker's and the pseudonym never appear
        self.assertFalse(any("Houston" in p["question"] for p in v["probes"]))
        types = {p["question"]: p["type"] for p in v["probes"]}
        self.assertEqual(types["Where does Dan work?"], "direct")
        self.assertEqual(types["When did Dan start skiing?"], "open")          # a date-like answer: report only
        self.assertEqual(types["Does Dan like it?"], "open")
        self.assertEqual(v["dropped"]["evidence_missing"], 1)
        for p in v["probes"]: self.assertEqual(C.probe_schema_errors(p), [])
        for f in v["facts"]: self.assertEqual(C.fact_schema_errors(f), [])
        # evidence turn for the UCLA probe is d1.t0
        f = next(f for f in v["facts"] if f["value"] == "UCLA"); self.assertEqual(f["told"][0]["turn"], "d1.t0")

    def test_other_speaker_view_excludes_user_probes(self):
        v = R.build_view(self.fixture(), "t", "Bo")
        self.assertTrue(all("UCLA" not in p["question"] for p in v["probes"]))
        self.assertTrue(all(t["text"] != "I work at UCLA as a TA." for s in v["sessions"] for t in s["turns"]))


@unittest.skipUnless(os.path.exists(os.path.join(HERE, "lme_probes.json")), "run adapt_longmemeval.py first")
class RealLME(unittest.TestCase):
    def test_all(self):
        its = json.load(open(os.path.join(HERE, "lme_probes.json")))["items"]
        self.assertEqual(len(its), 166)
        ids = [i["probe"]["id"] for i in its]; self.assertEqual(len(ids), len(set(ids)))
        for i in its:
            self.assertEqual(C.probe_schema_errors(i["probe"]), [], i["probe"]["id"])
            for f in i["facts"]: self.assertEqual(C.fact_schema_errors(f), [])
            turns = {t["id"]: t for s in i["sessions"] for t in s["turns"]}
            self.assertTrue(all(t["speaker"] == "user" for t in turns.values()))
            days = [s["day"] for s in i["sessions"]]; self.assertEqual(days, sorted(set(days)))
            for f in i["facts"]:
                for t in f["told"]: self.assertIn(t["turn"], turns)
            self.assertTrue(all(len(t["text"]) <= 900 for t in turns.values()))
            if i["source"]["abstention"]: self.assertEqual(i["probe"]["expect_keys"], "abstain")
            elif i["probe"]["type"] != "open": self.assertTrue(all(C.valid_key(k) for k in i["probe"]["expect_keys"]))
            self.assertGreaterEqual(i["probe"]["earliest_day"], max(days))


@unittest.skipUnless(os.path.exists(os.path.join(HERE, "realtalk_heldout.json")), "run adapt_realtalk.py first")
class RealRT(unittest.TestCase):
    def test_all(self):
        vs = json.load(open(os.path.join(HERE, "realtalk_heldout.json")))["views"]
        self.assertEqual(len(vs), 20)
        for v in vs:
            turns = {t["id"] for s in v["sessions"] for t in s["turns"]}
            self.assertEqual(len(turns), sum(len(s["turns"]) for s in v["sessions"]))
            for p in v["probes"]:
                self.assertEqual(C.probe_schema_errors(p), [], p["id"])
                self.assertTrue(re.search(r"\bDan\b", p["question"]))
            for f in v["facts"]:
                self.assertEqual(C.fact_schema_errors(f), [])
                for t in f["told"]: self.assertIn(t["turn"], turns)


if __name__ == "__main__":
    unittest.main()
