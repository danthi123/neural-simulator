"""uu_bundle + uu_score on a synthetic result: arm hidden, per-judge shuffles, key round-trip, adjudication, headline."""
import json

from brain.eval import uu_bundle as B, uu_score as S
from brain.tests.test_life_long import tiny
from brain.tests.test_life_long_uu import uu_file


def make(tmp_path):
    L = tiny()
    L.pop("_sha256")
    ld = tmp_path / "lives"
    (ld / "uu").mkdir(parents=True)
    (ld / "L-dev-99.json").write_text(json.dumps(L))
    import hashlib
    sha = hashlib.sha256((ld / "L-dev-99.json").read_bytes()).hexdigest()
    U = json.load(open(uu_file(tmp_path, sha=sha)))
    U["probes"][0]["facts"] = ["f_dog"]
    (ld / "uu" / "L-dev-99.uu.json").write_text(json.dumps(U))
    rows = lambda arm: [{"qid": q, "brain": f"reply {len(arm)} to {q}", "you": "x", "recalled": None, "kind": "uu", "meta": {}}
                        for q in ("u_02_01", "u_02_02")]
    res = {"life_id": "L-dev-99", "seed": 7, "split": "dev",
           "cp": {"2": {"uu": {a: {"rows": rows(a)} for a in ("intact", "both-off", "hippocampus-off")}}}}
    rp = tmp_path / "res.json"
    rp.write_text(json.dumps(res))
    return str(rp), str(ld), str(ld / "uu")


def judge(bundle_path, key, jname, fn):
    out = {}
    for ln in open(bundle_path):
        it = json.loads(ln)
        km = key["items"][it["item_id"]]
        out[it["item_id"]] = {"scores": {lab: fn(km, km["labels"][jname][lab][0] if isinstance(km["labels"][jname][lab], list) else km["labels"][jname][lab]) for lab in it["candidates"]}}
    return out


def write_j(path, d):
    open(path, "w").write("\n".join(json.dumps({"item_id": k, **v}) for k, v in d.items()) + "\n")


def test_roundtrip(tmp_path):
    rp, ld, ud = make(tmp_path)
    salt, entries = B.build([rp], "t", ld, ud, None, None, log=lambda *_: None)
    out, kd = str(tmp_path / "judge"), str(tmp_path / "keys")
    kp = B.write(entries, "t", salt, out, kd)
    key = json.load(open(kp))
    assert len(key["items"]) == 2
    for j in B.JUDGES:
        txt = open(f"{out}/bundle_{j}.jsonl").read()
        assert "intact" not in txt and "both-off" not in txt and "hippocampus" not in txt   # arm never shown
    sc = lambda km, arm: ({"uu": 2 if arm == "intact" else 0, "used_facts": [], "intrusion": 0, "invention": 0, "stale": 0, "broken": 0}
                          if km["type"] == "uu" else
                          {"uu": None, "used_facts": [], "intrusion": 1 if arm == "intact" else 0, "invention": 0, "stale": 0, "broken": 0})
    for j in ("j1", "j2"):
        write_j(f"{out}/{j}_v.jsonl", judge(f"{out}/bundle_{j}.jsonl", key, j, sc))
    rows, need, missing, bad = S.collect(key, S.read_verdicts(f"{out}/j1_v.jsonl"), S.read_verdicts(f"{out}/j2_v.jsonl"), None)
    assert not need and not missing and len(rows) == 6
    r = S.rates([x for x in rows if x["arm"] == "intact"])
    assert r["UU"] == 1.0 and r["ctrl_intrusion"] == 1.0 and r["UU_net"] == 0.0
    assert S.rates([x for x in rows if x["arm"] == "both-off"])["UU"] == 0.0


def test_adjudication_and_kappa():
    assert S.adjudicate({"uu": 1}, {"uu": 2}, None)[0]["uu"] == 1.5
    f, st = S.adjudicate({"uu": 0, "intrusion": 1}, {"uu": 2, "intrusion": 0}, None)
    assert st == "provisional" and f["uu"] == 1 and f["intrusion"] == 0.5
    f, st = S.adjudicate({"uu": 0, "intrusion": 1}, {"uu": 2, "intrusion": 0}, {"uu": 2, "intrusion": 1})
    assert st == "adjudicated" and f["uu"] == 2 and f["intrusion"] == 1
    assert S.cohen_kappa([0, 1, 2, 2], [0, 1, 2, 2], "linear", [0, 1, 2]) == 1.0
    assert S.cohen_kappa([0, 0, 1, 1], [1, 1, 0, 0], None, [0, 1]) == -1.0


def test_report_runs(tmp_path, capsys):
    rp, ld, ud = make(tmp_path)
    salt, entries = B.build([rp], "t", ld, ud, None, None, log=lambda *_: None)
    kp = B.write(entries, "t", salt, str(tmp_path / "j"), str(tmp_path / "k"))
    key = json.load(open(kp))
    sc = lambda km, arm: {"uu": 2 if arm == "intact" else 0, "used_facts": [], "intrusion": 0, "invention": 0, "stale": 0, "broken": 0}
    for j in ("j1", "j2"):
        write_j(str(tmp_path / f"{j}.jsonl"), judge(str(tmp_path / "j" / f"bundle_{j}.jsonl"), key, j, sc))
    S.main(["--key", kp, "--j1", str(tmp_path / "j1.jsonl"), "--j2", str(tmp_path / "j2.jsonl")])
    o = capsys.readouterr().out
    assert "memory contribution" in o and "intact" in o
