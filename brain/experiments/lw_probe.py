# Capability: Episodic recall
# Record: brain/research/2026-12-17-next-step-decision.md (section 1: one probe harness, probe-only arms on existing trunks)
# Expected-fail: report-only measurement (oracle episode choice, B*-gated blend); no switch, no default, no new mechanism.
"""life_weekly day-3 probe on an existing finished trunk, with report-only arms:

    repro    the banked probe (no patch): must reproduce the banked R/E or the run is VOID
    bl       + inner_recollection blend {"mode":"blend","lam":1.0,"gain":0.5,"gate":"bstar"}
    orc      oracle recall: the R/U question's source episode (the NEW telling for updates) forced, similarity 1.0
    orc_bl   oracle + blend

qs and ctx are built by life_weekly's own functions in run()'s order; each arm is LW.probe_arm(trunk, ..., 'intact', ...) on a
fresh disk copy of the trunk (the trunk is hashed before and after and never written); scored with LW.headline (A1 included).

    python -m brain.experiments.lw_probe --seed 42 --trunk brain_data/_lw_s42/trunk --arms repro,orc,orc_bl \
        --expect-r 9 --expect-e 14 --out brain/eval/transcripts/2026-12-18-lwprobe-s42
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time

from brain import clock
from brain.eval import life
from brain.eval import life_weekly as LW
from brain.eval import life_weekly_bank as WB

ARMS = ("repro", "bl", "orc", "orc_bl")
BLEND = {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}
ORACLE_SHARE_MIN = 0.95
# Decision doc bands (R, E) per seed; E-in-band is the A2 reference.
BANDS = {42: {"R": (8, 9), "E": (12, 14)}, 102: {"R": (8, 9), "E": (11, 13)}}
# PASS-s42 / KILL thresholds for the loss trunk gate (arm bl).
GATE_E_MAX, GATE_R_MIN = 11, 8


def arm_brain_kw(arm: str, seed: int, base_kw: dict | None) -> dict:
    kw = {"sleep_seed": seed, **(base_kw or {})}
    if arm.endswith("bl"):
        kw["inner_recollection"] = dict(BLEND)
    return kw


def has_oracle(arm: str) -> bool:
    return arm.startswith("orc")


def build_inputs(seed: int, split: str = "dev") -> dict:
    """qs / ctx exactly as life_weekly.run() builds them (same calls, same order)."""
    if split != "dev":
        raise ValueError("lw_probe is report-only on dev: it skips life_weekly's test2 registered_guard/check_weekly_bank")
    bank = life.use_split(split)
    ups = WB.updates(split)
    dr = LW.draws(seed, bank)
    cat = LW.catalog(bank, ups)
    sched = LW.build_days(seed, split, bank, ups, dr)
    ledger = LW.build_ledger(sched, cat)
    qs = LW.questions(seed, bank, ups, dr, "seed")
    ctx = LW.context(cat, ledger, ups, dr)
    return {"qs": qs, "ctx": ctx, "cat": cat, "ledger": ledger}


@contextlib.contextmanager
def oracle_recall(qs: list, cat: dict):
    """Hippocampus.recall returns the source episode (last match, similarity 1.0) for R/U questions and falls through to
    the original for every other row. Restored on exit, also on an exception. Yields the log of forced calls."""
    from brain.hippocampus import Hippocampus
    forced_q = {q["text"]: cat[q["item"]] for q in qs if q["kind"] in LW.R_KINDS}
    orig = Hippocampus.recall
    log = []

    def recall(self, cortex_, base, cue_text, speaker="User", question=True, exclude=()):
        it = forced_q.get(cue_text)
        if it is not None and self.enabled:
            src = [e for e in self.episodes if life.episode_is_source(it, e.text)]
            log.append({"q": cue_text, "found": bool(src)})
            if src:
                return src[-1], 1.0
        return orig(self, cortex_, base, cue_text, speaker, question, exclude)
    Hippocampus.recall = recall
    try:
        yield log
    finally:
        Hippocampus.recall = orig


def tree_hash(path: str) -> str:
    h = hashlib.sha256()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(root, f)
            h.update(os.path.relpath(p, path).encode())
            with open(p, "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def engagement(rows: list) -> dict:
    """Share of R/U rows whose recalled episode is the item's source (NEW telling for update rows)."""
    R = [r for r in rows if r["kind"] in LW.R_KINDS]
    U = [r for r in R if r.get("wall") == "update"]
    n_ok = sum(bool(r.get("right_episode")) for r in R)
    u_ok = sum(bool(r.get("right_episode")) for r in U)
    return {"R_rows": len(R), "source": n_ok, "share": round(n_ok / len(R), 3) if R else None,
            "U_rows": len(U), "U_source": u_ok, "U_share": round(u_ok / len(U), 3) if U else None}


def verdict_s42loss(R: int, E: int) -> str:
    """Plan C s42 gate on the loss trunk's bl arm: PASS-s42 if E <= 11 and R >= 8; KILL if R < 8 or E >= 12."""
    if R < GATE_R_MIN or E > GATE_E_MAX:
        return "KILL"
    return "PASS-s42"


def verdict_a2(seed: int, R: int, E: int) -> str | None:
    """Plan A per seed: PASS if R > R band max with E in band, or E below the E band min with R >= R band min.
    Otherwise STOP. None for a seed without a band."""
    b = BANDS.get(seed)
    if b is None:
        return None
    rlo, rhi = b["R"]
    elo, ehi = b["E"]
    if (R > rhi and elo <= E <= ehi) or (E < elo and R >= rlo):
        return "PASS"
    return "STOP"


def void_flags(arm: str, rec: dict, expect_r, expect_e) -> list:
    flags = []
    if arm == "repro":
        s = rec["headline"]
        if expect_r is None or expect_e is None:
            flags.append("repro: --expect-r/--expect-e not given")
        elif s["LW_R"] != expect_r or s["LW_E"] != expect_e:
            flags.append(f"repro R/E {s['LW_R']}/{s['LW_E']} != expected {expect_r}/{expect_e}")
    if has_oracle(arm):
        sh = rec["engagement"]["share"]
        if sh is None or sh < ORACLE_SHARE_MIN:
            flags.append(f"oracle source share {sh} < {ORACLE_SHARE_MIN}")
    return flags


def run_arms(trunk: str, cortex, seed: int, arms, brain_kw: dict | None, split: str = "dev", work: str | None = None,
             expect_r=None, expect_e=None, gate: str | None = None, log=print) -> dict:
    trunk = os.path.abspath(trunk)
    inp = build_inputs(seed, split)
    qs, ctx, cat = inp["qs"], inp["ctx"], inp["cat"]
    work = work or os.path.join(os.path.dirname(trunk), "probes_lwprobe")
    os.makedirs(work, exist_ok=True)
    sha0 = tree_hash(trunk)
    out = {"test": "lw-probe", "seed": seed, "split": split, "trunk": trunk, "brain_kw": brain_kw or {},
           "expect": {"R": expect_r, "E": expect_e}, "gate": gate, "trunk_sha_before": sha0, "arms": {}}
    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r} (arms: {', '.join(ARMS)})")
        kw = arm_brain_kw(arm, seed, brain_kw)
        sim = life.SimClock()
        clock.set(sim.now)
        t0 = time.time()
        try:
            log(f"[lwprobe s{seed}] arm {arm}")
            if has_oracle(arm):
                with oracle_recall(qs, cat) as forced:
                    p = LW.probe_arm(trunk, cortex, "intact", qs, ctx, sim, seed, kw, work)
            else:
                forced = []
                p = LW.probe_arm(trunk, cortex, "intact", qs, ctx, sim, seed, kw, work)
        finally:
            clock.set(None)
        h = LW.headline({"intact": p})
        rec = {"brain_kw": kw, "headline": h, "summary": p["summary"], "rows": p["rows"], "seconds": round(time.time() - t0, 1),
               "engagement": engagement(p["rows"]), "forced_calls": len(forced), "forced_found": sum(f["found"] for f in forced),
               "dropped_probe_episodes": p["dropped_probe_episodes"]}
        rec["void"] = void_flags(arm, rec, expect_r, expect_e)
        out["arms"][arm] = rec
    out["trunk_sha_after"] = tree_hash(trunk)
    out["trunk_unchanged"] = out["trunk_sha_after"] == sha0
    if not os.listdir(work):
        os.rmdir(work)
    out["verdicts"] = verdicts(out)
    return out


def verdicts(out: dict) -> dict:
    v = {}
    arms = out["arms"]
    repro_void = bool(arms.get("repro", {}).get("void"))
    for arm, rec in arms.items():
        if arm == "repro":
            continue
        h = rec["headline"]
        R, E = h["LW_R"], h["LW_E"]
        if rec["void"] or (repro_void and "repro" in arms) or not out.get("trunk_unchanged", True):
            v[arm] = "VOID"
        elif out.get("gate") == "s42loss":
            v[arm] = verdict_s42loss(R, E) if arm == "bl" else "report-only"
        else:
            v[arm] = verdict_a2(out["seed"], R, E) or "no-band"
    return v


def _flag_changed(rows, base_rows):
    base = {r["qid"]: r["brain"] for r in base_rows}
    return [r["qid"] for r in rows if base.get(r["qid"]) is not None and base[r["qid"]] != r["brain"]]


def render_md(out: dict) -> str:
    L = [f"# lw_probe seed {out['seed']} (report-only)", "",
         f"trunk `{out['trunk']}`; unchanged: {out.get('trunk_unchanged')}; brain_kw {json.dumps(out['brain_kw'])}; "
         f"expected repro R/E {out['expect']['R']}/{out['expect']['E']}; gate {out.get('gate')}", "",
         "| arm | R | E | H | update | E_stale | E_open | open floor short | source share | U share | VOID | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, rec in out["arms"].items():
        h, s, e = rec["headline"], rec["summary"], rec["engagement"]
        L.append(f"| {arm} | {h['LW_R']}/{h['LW_R_n']} | {h['LW_E']}/{h['LW_E_max']} | {s['H']}/{s['H_n']} | "
                 f"{s['update']}/{s['update_n']} | {s['E_stale']} | {s['E_open']} | {s['open_floor']['short']} "
                 f"(ok {s['open_floor']['ok']}) | {e['share']} | {e['U_share']} | {'; '.join(rec['void']) or '-'} | "
                 f"{out['verdicts'].get(arm, 'baseline')} |")
    base = out["arms"].get("repro")
    for arm, rec in out["arms"].items():
        L += ["", f"## {arm}", ""]
        changed = _flag_changed(rec["rows"], base["rows"]) if base and arm != "repro" else []
        if arm != "repro":
            L.append(f"Replies changed vs repro: {len(changed)}")
            L.append("")
        for r in rec["rows"]:
            tag = "OK" if r.get("ok") else "--"
            ch = " CHANGED" if r["qid"] in changed else ""
            L.append(f"- [{tag}{ch}] {r['kind']} {r.get('item')}: {r['you']} => {r['brain']}")
    return "\n".join(L) + "\n"


def write_outputs(out: dict, prefix: str):
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    with open(prefix + ".json", "w") as fh:
        json.dump(out, fh, indent=1)
    with open(prefix + ".md", "w") as fh:
        fh.write(render_md(out))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--trunk", required=True)
    ap.add_argument("--arms", default="repro")
    ap.add_argument("--brain-kw", default=None, help="JSON merged into every arm (e.g. sleep_seed, replay_priority)")
    ap.add_argument("--expect-r", type=int, default=None)
    ap.add_argument("--expect-e", type=int, default=None)
    ap.add_argument("--gate", default=None, choices=("s42loss",))
    ap.add_argument("--split", default="dev", choices=("dev",))
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None, cortex=None):
    a = build_parser().parse_args(argv)
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    bad = [x for x in arms if x not in ARMS]
    if bad:
        build_parser().error(f"unknown arm(s) {bad}; arms: {', '.join(ARMS)}")
    kw = json.loads(a.brain_kw) if a.brain_kw else {}
    if not isinstance(kw, dict):
        build_parser().error("--brain-kw must be a JSON object")
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    out = run_arms(a.trunk, cortex, a.seed, arms, kw, a.split, None, a.expect_r, a.expect_e, a.gate)
    write_outputs(out, a.out)
    print(f"wrote {a.out}.json/.md")
    for arm, rec in out["arms"].items():
        h = rec["headline"]
        print(f"{arm}: R {h['LW_R']}/{h['LW_R_n']} E {h['LW_E']}/{h['LW_E_max']} share {rec['engagement']['share']} "
              f"void {rec['void']} verdict {out['verdicts'].get(arm, 'baseline')}")
    return out


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
