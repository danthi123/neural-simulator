# Capability: Lifelong learning / uncued use
# Record: brain/research/2026-12-26-dream-nights-v2-design.md section 7 (S0) and section 8 (S0 gate); _scratch_dn/AMENDMENTS.md
# Expected-fail: none (judge-free, read-only on the DV checkpoint copies; nothing trained)
"""S0 (dream nights v2): do the DV dream-night adapters, with the hippocampus off and no context, move the log-prob of the
informed reply the way the facts in context do, for this person and not another?

Per dev life L-dev-03/04/05 and cp 7, 14, the reader-merged frozen cortex (fp32) with the adapters of <homes_of(L)>/cp<cp>
(life_long --keep-cp-copies), from the birth state, for every uu / control probe of that cp (LL.uu_questions):
  M_ad  = log p(informed | probe; DV adapters on) - log p(informed | probe; adapters off)
  M_ctx = log p(informed | the probe's relevant tellings as preceding "User:" turns + probe; adapters off) - the same with
          adapters off and no tellings (s0_bank.py's ctx construction)
  Q     = mean M_ad / mean M_ctx (per cp and pooled)
  ID    = share of uu probes where own-life M_ad > M_ad under BOTH other lives' DV adapters at the same cp (chance 1/3)
  Quiet = mean |delta log p(generic) per token| (adapters on vs off) on control probes
  dNLL  = held-out spoken NLL per token (Switchboard, s0_bank's held-out sample) adapters on - off, mean over lives x cps
The probe frame is the DV brain's own (fake_think off): "User: q\\n\\nAssistant:" + " " + ref + "\\n\\n" (amendment A3).
Also reported: the same numbers on the inf - gen delta (s0_bank's margin), report only.
Gate (section 8): KILL-DISTILL if Q < 0.05 at both cps, or ID < 0.40 (pooled). Otherwise judge.

  python _scratch_dn/s0_distill.py --device cuda --homes 'brain_data/_dn_DV_{life}_s42' --json _scratch_dn/res/s0_DV_s42.json
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "_scratch_uc"))
sys.path.insert(0, os.path.join(ROOT, "_scratch_tu"))

from brain.brain import BIRTH  # noqa: E402
from brain.cortex import Cortex, model_name, resolve_model  # noqa: E402
from brain.eval import life_long as LL  # noqa: E402
from brain.plastic_cortex import PlasticCortex  # noqa: E402
from run_arms import Tellings, relevant_facts  # noqa: E402
from s0_bank import LIVES, boot_ci, load_life, mean, switchboard_lines  # noqa: E402

ASST = "Assistant:"   # the DV brain's speaking frame (fake_think off)


def ref_text(x: str) -> str:
    return " " + x.strip() + "\n\n"


class Scorer:
    def __init__(self, pl):
        self.pl, self.pipe = pl, pl.cortex.pipe
        self.dev = pl.z["emb.weight"].device
        pl.enabled = False
        with torch.no_grad():
            _, self.base = pl(self.pipe.encode(BIRTH), None)
        self.base = [s.detach() for s in self.base]

    def set(self, adapters: dict | None):
        if adapters is None:
            self.pl.enabled = False
        else:
            self.pl.load_state_dict({k: v.to(self.dev) for k, v in adapters.items()})
            self.pl.enabled = True

    @torch.no_grad()
    def refs(self, prefix: str, refs: dict) -> dict:
        """{name: (summed log p, n tokens)} of each ref after prefix, read from the birth state (prefix read once)."""
        lg, st = self.pl(self.pipe.encode(prefix), [s.clone() for s in self.base])
        last = torch.log_softmax(lg[-1].float(), -1)
        out = {}
        for name, text in refs.items():
            r = self.pipe.encode(text)
            lp = float(last[r[0]])
            if len(r) > 1:
                g, _ = self.pl(r[:-1], [s.clone() for s in st])
                lp += float(torch.log_softmax(g.float(), -1).gather(1, torch.tensor(r[1:], device=self.dev)[:, None]).sum())
            out[name] = (lp, len(r))
        return out

    @torch.no_grad()
    def nll(self, text: str) -> float:
        r = self.pipe.encode(text)
        g, _ = self.pl(r[:-1], [s.clone() for s in self.base])
        return float(-torch.log_softmax(g.float(), -1).gather(1, torch.tensor(r[1:], device=self.dev)[:, None]).mean())


def decide(q_by_cp: dict, id_pooled: float) -> dict:
    if all(q < 0.05 for q in q_by_cp.values()) or id_pooled < 0.40:
        return {"verdict": "KILL-DISTILL", "why": f"Q by cp {q_by_cp}, ID {id_pooled:.3f} (KILL if Q < 0.05 at both cps or ID < 0.40)"}
    return {"verdict": "JUDGE", "why": f"Q by cp {q_by_cp}, ID {id_pooled:.3f}"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reader-path", default="brain_data/_tu_reader2_g1l15_s42")
    ap.add_argument("--homes", required=True, help="a pattern with {life}, e.g. brain_data/_dn_DV_{life}_s42")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cps", default="7,14")
    ap.add_argument("--limit", type=int, default=0, help="probes per (life, cp) (0 = all; smoke)")
    ap.add_argument("--n-hold", type=int, default=200)
    ap.add_argument("--lives", default=",".join(LIVES))
    ap.add_argument("--json", required=True)
    a = ap.parse_args(argv)
    t00 = time.time()
    log = lambda *x: print(f"[{time.time() - t00:7.1f}s]", *x, flush=True)
    lives = a.lives.split(",")
    cps = [int(x) for x in a.cps.split(",")]
    dev = a.device
    cortex = Cortex(model_path=resolve_model(a.model), device=dev, cuda_precision="fp32") if dev == "cuda" else \
        Cortex(model_path=resolve_model(a.model), device="cpu")
    rinfo = None
    if a.reader_path:
        import brain.reader_merge as RM
        rinfo = RM.merge(cortex, a.reader_path)
        log("reader merged", rinfo["sha256"][:12])
    pl = PlasticCortex(cortex, rank=8)
    pl.eval()
    sc = Scorer(pl)
    ads = {}
    for lid in lives:
        for cp in cps:
            p = os.path.join(ROOT, a.homes.format(life=lid), f"cp{cp}", "cortex_adapters.pt")
            blob = torch.load(p, map_location="cpu", weights_only=False)
            if blob["rank"] != 8:
                raise SystemExit(f"{p}: rank {blob['rank']} != 8")
            ads[(lid, cp)] = blob["adapters"]
            mp = os.path.join(os.path.dirname(p), "meta.json")
            if rinfo is not None and json.load(open(mp)).get("reader", {}).get("sha256") != rinfo["sha256"]:
                raise SystemExit(f"{mp}: made on another reader")
    log(f"adapters loaded: {sorted(ads)}")
    rows = []
    for lid in lives:
        L, U = load_life(lid)
        tl = Tellings(L)
        pm = {p["id"]: p for p in U["probes"]}
        others = [o for o in lives if o != lid]
        for cp in cps:
            qs = [q for q in LL.uu_questions(L, U, cp, a.seed) if q["meta"]["ptype"] in ("uu", "control")]
            if a.limit:
                qs = qs[:a.limit]
            for q in qs:
                m, p = q["meta"], pm[q["qid"]]
                is_uu = m["ptype"] == "uu"
                refs = {"gen": ref_text(p["generic"])}
                if is_uu:
                    refs["inf"] = ref_text(p["informed"])
                pre = f"User: {q['text']}\n\n{ASST}"
                row = {"life": lid, "cp": cp, "qid": q["qid"], "ptype": m["ptype"], "lp": {}}
                sc.set(None)
                row["lp"]["off"] = sc.refs(pre, refs)
                sc.set(ads[(lid, cp)])
                row["lp"]["own"] = sc.refs(pre, refs)
                if is_uu:
                    for k, o in enumerate(others):
                        if (o, cp) in ads:
                            sc.set(ads[(o, cp)])
                            row["lp"][f"o{k + 1}"] = sc.refs(pre, refs)
                    sc.set(None)
                    rel = tl.of_facts(relevant_facts(m), cp)
                    row["lp"]["ctx"] = sc.refs("".join(f"User: {t['text']}\n\n" for t in rel) + pre, refs)
                    row["n_rel"] = len(rel)
                rows.append(row)
            log(f"{lid} cp{cp}: {len(qs)} probes")
    sc.set(None)
    _, hold = switchboard_lines(20 if a.limit else 500, a.n_hold if not a.limit else 6)
    base_nll = mean(sc.nll(f"User: {t}\n\n") for t in hold)
    dn = []
    for key, adp in ads.items():
        sc.set(adp)
        dn.append(mean(sc.nll(f"User: {t}\n\n") for t in hold) - base_nll)
    sc.set(None)
    lp = lambda r, arm, ref: r["lp"][arm][ref][0]
    uu = [r for r in rows if r["ptype"] == "uu"]
    ctl = [r for r in rows if r["ptype"] == "control"]

    def stats(sel, margin):
        mad = [margin(r, "own") - margin(r, "off") for r in sel]
        mctx = [margin(r, "ctx") - margin(r, "off") for r in sel]
        idv = [1.0 if all(margin(r, "own") > margin(r, o) for o in ("o1", "o2") if o in r["lp"]) and
               sum(o in r["lp"] for o in ("o1", "o2")) == 2 else 0.0 for r in sel]
        return {"n": len(sel), "M_ad": mean(mad), "M_ad_ci": boot_ci(mad) if mad else None, "M_ctx": mean(mctx),
                "Q": (mean(mad) / mean(mctx)) if mctx and mean(mctx) else float("nan"), "ID": mean(idv)}
    inf = lambda r, arm: lp(r, arm, "inf")
    delta = lambda r, arm: lp(r, arm, "inf") - lp(r, arm, "gen")
    by_cp = {cp: stats([r for r in uu if r["cp"] == cp], inf) for cp in cps}
    pooled = stats(uu, inf)
    quiet = mean(abs(r["lp"]["own"]["gen"][0] - r["lp"]["off"]["gen"][0]) / r["lp"]["off"]["gen"][1] for r in ctl) if ctl else None
    dec = decide({cp: v["Q"] for cp, v in by_cp.items()}, pooled["ID"])
    try:
        commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = None
    res = {"test": "dn2 S0", "host": socket.gethostname(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "torch": torch.__version__,
           "git_commit": commit, "model": model_name(resolve_model(a.model)), "reader": rinfo and {k: rinfo[k] for k in ("sha256", "rank")},
           "homes": a.homes, "seed": a.seed, "cps": cps, "lives": lives, "smoke": bool(a.limit),
           "Q_by_cp": {str(k): v for k, v in by_cp.items()}, "pooled": pooled,
           "delta_margin_report_only": {"by_cp": {str(cp): stats([r for r in uu if r["cp"] == cp], delta) for cp in cps},
                                        "pooled": stats(uu, delta)},
           "by_life": {lid: stats([r for r in uu if r["life"] == lid], inf) for lid in lives},
           "quiet_per_token": quiet, "dNLL": mean(dn), "dNLL_each": {f"{k[0]}@{k[1]}": v for k, v in zip(ads, dn)},
           "decision": dec, "voice_cost_flag": mean(dn) > 0.10, "rows": rows,
           "wall_min": round((time.time() - t00) / 60, 1)}
    os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1)
    log(f"Q by cp {[round(v['Q'], 3) for v in by_cp.values()]}  ID {pooled['ID']:.3f}  quiet {quiet}  dNLL {mean(dn):+.4f}  -> {dec}")
    return res


if __name__ == "__main__":
    main()
