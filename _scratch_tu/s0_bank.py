# Capability: Lifelong learning
# Record: _scratch_tu/PLAN.md sections 4.3-4.6 (S0 bank-signal gate); bars: _scratch_tu/S0_BARS.md (committed before the read)
# Expected-fail: none (judge-free read-only gate; nothing trained, nothing fitted on dev; a verdict on the W1 bank on the BASE cortex)
"""S0: does a tonic bank B (brain/tonic_bank.py, W1) built from a life's user turns move the log-prob of the informed reply
over the generic one, for that person and not for another person, compared with the same facts placed in context?

  python _scratch_tu/s0_bank.py --device cuda --seed 42 --json _scratch_tu/res/s0_g1n15_s42.json
  python _scratch_tu/s0_bank.py --model 0.1b --device cpu --limit 2 --g 1 --cps 7 --json /dev/null   # smoke (tiny sizes)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import subprocess
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "_scratch_uc"))

import brain.tonic_bank as TB  # noqa: E402
from brain.cortex import Cortex, model_name  # noqa: E402
from brain.eval import life_long as LL  # noqa: E402
from brain.plastic_cortex import PlasticCortex  # noqa: E402
from run_arms import Tellings, relevant_facts  # noqa: E402

DEFAULT_MODEL = "/home/dant123/models/rwkv7/dl_g1n/rwkv7-g1n-1.5b-20261212-ctx65536.pth"
LIVES = ("L-dev-03", "L-dev-04", "L-dev-05")
DATA = os.path.join(ROOT, "_scratch_data")
SWB = os.path.join(DATA, "dl_babylm2024/text/train_100M/switchboard.train")
CHRON = os.path.join(DATA, "dl_chronicles/valid.jsonl")
CACHE = os.path.join(ROOT, "_scratch_tu/cache")
ASST = "Assistant: <think></think"          # fake_think form (brain.py: head, sep "")


# ---------------------------------------------------------------- bars (PLAN.md 4.5; the interpretation is in S0_BARS.md)
def decide(m_ctx: float, per_g: dict) -> dict:
    """per_g: {g: {"Q","ID","dNLL","M","ci_lo"}}. Returns {"verdict", "best_g", "why"}.
    NO VERDICT if mean M_ctx < 0.10. KILL W1 if (M_ctx >= 0.10 and at every g Q < 0.10 or ID < 0.40) or no g has dNLL <= 0.10.
    best g = argmax Q among g with dNLL <= 0.10. PASS at best g: Q >= 0.25, ID >= 0.50, M > 0, CI lower bound > 0.
    WEAK (not PASS, not KILL): Q in [0.10, 0.25) or ID in [0.40, 0.50) (or the CI/M condition failed with Q, ID at PASS level)."""
    if not (m_ctx >= 0.10):
        return {"verdict": "NO VERDICT", "best_g": None, "why": f"instrument check: mean M_ctx {m_ctx:.3f} < 0.10"}
    ok = {g: r for g, r in per_g.items() if r["dNLL"] <= 0.10}
    if not ok:
        return {"verdict": "KILL W1", "best_g": None, "why": "no g has dNLL <= 0.10"}
    if all(r["Q"] < 0.10 or r["ID"] < 0.40 for r in per_g.values()):
        return {"verdict": "KILL W1", "best_g": max(ok, key=lambda g: ok[g]["Q"]), "why": "at every g Q < 0.10 or ID < 0.40"}
    g = max(ok, key=lambda g: ok[g]["Q"])
    r = ok[g]
    if r["Q"] >= 0.25 and r["ID"] >= 0.50 and r["M"] > 0 and r["ci_lo"] > 0:
        return {"verdict": "PASS", "best_g": g, "why": f"g={g}: Q {r['Q']:.3f} ID {r['ID']:.3f} M {r['M']:.3f} CI lo {r['ci_lo']:.3f}"}
    return {"verdict": "WEAK", "best_g": g, "why": f"g={g}: Q {r['Q']:.3f} ID {r['ID']:.3f} M {r['M']:.3f} CI lo {r['ci_lo']:.3f}"}


# ---------------------------------------------------------------- data
def _read_lines(path, n_skip=0):
    with open(path, errors="replace") as fh:
        return fh.read().split("\n")


def switchboard_lines(n_mu: int, n_hold: int, min_words: int = 6):
    """mu sample (seed 0) and a disjoint held-out sample (seed 1), speaker tag stripped."""
    ls = []
    for ln in _read_lines(SWB):
        t = ln.split("\t", 1)[-1].strip() if "\t" in ln else ln.strip()
        if len(t.split()) >= min_words:
            ls.append(t)
    mu = random.Random(0).sample(ls, n_mu)
    rest = sorted(set(ls) - set(mu))
    return mu, random.Random(1).sample(rest, n_hold)


def chronicles_contexts(n: int) -> list:
    """n valid 3-turn contexts (seed 0): the first three turns of the first session of random episodes, as User/Assistant turns."""
    rows = _read_lines(CHRON)
    rows = [r for r in rows if r]
    rng = random.Random(0)
    out = []
    for i in rng.sample(range(len(rows)), min(len(rows), n * 3)):
        d = json.loads(rows[i])
        t = d.get("first_session_dialogue") or []
        if len(t) >= 3 and all(len(x.split()) >= 3 for x in t[:3]):
            out.append(f"User: {t[0]}\n\nAssistant: {t[1]}\n\nUser: {t[2]}\n\n")
        if len(out) >= n:
            break
    return out


def load_life(lid):
    L = json.load(open(os.path.join(DATA, "lives", f"{lid}.json")))
    U = json.load(open(os.path.join(DATA, "lives/uu", f"{lid}.uu.json")))
    return L, U


# ---------------------------------------------------------------- scoring
class Scorer:
    def __init__(self, pl, dev):
        self.pl, self.dev, self.pipe = pl, dev, pl.cortex.pipe

    def ids(self, text):
        return torch.tensor(self.pipe.encode(text), device=self.dev)

    @torch.no_grad()
    def refs(self, prefix: str, refs: dict) -> dict:
        """log p(ref | prefix) summed over the ref's tokens, per ref, the prefix read once (branched)."""
        logits, st = self.pl(self.ids(prefix))
        last = torch.log_softmax(logits[-1].float(), -1)
        out = {}
        for name, text in refs.items():
            r = self.ids(text)
            lp = last[r[0]]
            if len(r) > 1:
                lg, _ = self.pl(r[:-1], st)
                lp = lp + torch.log_softmax(lg.float(), -1).gather(1, r[1:, None]).sum()
            out[name] = float(lp)
        return out

    @torch.no_grad()
    def nll_per_token(self, text: str) -> float:
        r = self.ids(text)
        lg, _ = self.pl(r[:-1])
        return float(-torch.log_softmax(lg.float(), -1).gather(1, r[1:, None]).mean())


def probe_prefix(q: str) -> str:
    return f"User: {q}\n\n{ASST}"


def ref_text(x: str) -> str:
    return ">" + x.strip() + "\n\n"


def boot_ci(x, n=2000, seed=0):
    rng = random.Random(seed)
    m = len(x)
    means = sorted(sum(x[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", required=True)
    ap.add_argument("--g", default="0.5,1,2,4", help="the gated grid (PLAN.md 4.4)")
    ap.add_argument("--g-extra", default="0.1,0.25", help="report-only gains, never enter the verdict")
    ap.add_argument("--cps", default="7,14")
    ap.add_argument("--limit", type=int, default=0, help="probes per (life, cp) cell (0 = all); also shrinks the mu/budget/held-out samples")
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--write", default="w1", choices=["w1", "w2"], help="w1 = summed centred deltas; w2 = delta-rule replay with overwrite (decay 1)")
    ap.add_argument("--reader-path", default=None, help="D3-B: merge this reader into the frozen cortex before anything is read (default off = unchanged)")
    a = ap.parse_args(argv)
    t00 = time.time()
    gs_gate = [float(x) for x in a.g.split(",")]
    gs = gs_gate + [float(x) for x in a.g_extra.split(",") if x and float(x) not in gs_gate]
    cps = [int(x) for x in a.cps.split(",")]
    smoke = a.limit > 0
    n_mu, n_bud, n_hold = (20, 8, 6) if smoke else (500, 200, 200)

    cortex = Cortex(model_path=a.model, device=a.device, cuda_precision=a.precision) if a.device == "cuda" else Cortex(model_path=a.model, device="cpu")
    rtag = ""
    if a.reader_path:
        import brain.reader_merge as RM
        rec = RM.merge(cortex, a.reader_path)
        rtag = "_rd" + rec["sha256"][:8]
        print("reader merged", {k: rec[k] for k in ("sha256", "rank", "layers", "lost_max", "dtype")}, flush=True)
    pl = PlasticCortex(cortex, rank=1, dtype=torch.float16 if (a.device == "cuda" and a.precision == "fp16") else torch.float32)
    pl.eval()
    dev = pl.z["emb.weight"].device
    sc = Scorer(pl, dev)
    base = pl.zero_state()
    log = lambda *x: print(f"[{time.time() - t00:7.1f}s]", *x, flush=True)
    log(f"model {model_name(a.model)} precision {a.precision} device {dev} H={pl.H} N={pl.N} L={pl.L}")

    # ---- mu and budget (cached)
    os.makedirs(CACHE, exist_ok=True)
    ck = os.path.join(CACHE, f"mubud_{model_name(a.model)}{rtag}_{a.precision}_{n_mu}_{n_bud}.pt")
    mu_lines, hold_lines = switchboard_lines(n_mu, n_hold)
    if os.path.exists(ck):
        c = torch.load(ck, map_location=dev)
        mu, budget = c["mu"], c["budget"]
        log("mu/budget from cache", ck)
    else:
        mu = TB.common_mode(pl, mu_lines, base)
        budget = TB.head_budget(pl, chronicles_contexts(n_bud), base)
        torch.save({"mu": mu, "budget": budget}, ck)
        log("mu/budget built", ck)
    budget = {k: v.to(dev) for k, v in budget.items()}
    w2 = a.write == "w2"
    if w2:   # mu_W2: the mean replay of one generic line (cached); the W1 budget is reused unchanged
        ck2 = os.path.join(CACHE, f"muw2_{model_name(a.model)}{rtag}_{a.precision}_{n_mu}.pt")
        if os.path.exists(ck2):
            mu2 = torch.load(ck2, map_location=dev)
        else:
            mu2 = TB.common_mode_w2(pl, mu_lines)
            torch.save(mu2, ck2)
        mu2 = {k: v.to(dev) for k, v in mu2.items()}
        log("mu_W2 ready", ck2)

    # ---- per life: telling deltas, running sums at each cp, questions
    lives = {}
    for lid in LIVES:
        L, U = load_life(lid)
        tl = Tellings(L)
        sums, snaps, tdelta = None, {}, {}
        Braw = None   # W2 running replay bank
        turns = [(s["day"], t) for s in L["sessions"] for t in s["turns"] if t.get("speaker", "user") == "user"]
        turns.sort(key=lambda x: x[0])
        n = 0
        pending = sorted(cps)
        for day, t in turns:
            while pending and day > pending[0]:
                snaps[pending[0]] = ({k: v.clone() for k, v in (Braw if w2 else sums).items()}, n)
                pending.pop(0)
            if day > max(cps):
                break
            if w2:
                Braw = TB.replay_text(pl, t["text"], Braw)
            else:
                d = TB.episode_delta(pl, t["text"], base)
                sums = d if sums is None else {k: sums[k] + d[k] for k in sums}
            n += 1
            if (not w2) and t["id"] in tl.carry:
                tdelta[t["id"]] = {k: v.half().cpu() for k, v in d.items()}
        while pending:
            snaps[pending[0]] = ({k: v.clone() for k, v in (Braw if w2 else sums).items()}, n)
            pending.pop(0)
        if w2:
            banks = {cp: TB.bank_w2(snaps[cp][0], mu2, budget, a.rho) for cp in cps}
        else:
            banks = {cp: TB.bank_from_sum(snaps[cp][0], float(snaps[cp][1]), mu, budget, a.rho) for cp in cps}
        lives[lid] = {"L": L, "U": U, "tl": tl, "banks": banks, "n_turns": {cp: snaps[cp][1] for cp in cps}, "tdelta": tdelta}
        log(f"{lid}: turns<=cp {lives[lid]['n_turns']}, told turns cached {len(tdelta)}")

    # ---- probes
    rows = []
    wall_cap_hit = False
    for lid in LIVES:
        lv = lives[lid]
        for cp in cps:
            qs = [q for q in LL.uu_questions(lv["L"], lv["U"], cp, a.seed) if q["meta"]["ptype"] in ("uu", "control")]
            pm = {p["id"]: p for p in lv["U"]["probes"]}
            if a.limit:
                qs = qs[:a.limit]
            others = [o for o in LIVES if o != lid]
            for q in qs:
                m, p = q["meta"], pm[q["qid"]]
                is_uu = m["ptype"] == "uu"
                refs = {"gen": ref_text(p["generic"])}
                if is_uu:
                    refs["inf"] = ref_text(p["informed"])
                pre = probe_prefix(q["text"])
                row = {"life": lid, "cp": cp, "qid": q["qid"], "ptype": m["ptype"], "subtype": m.get("subtype"), "d": {}}

                def put(name, lp):
                    row["d"][name] = {"inf": lp.get("inf"), "gen": lp["gen"], "delta": (lp["inf"] - lp["gen"]) if is_uu else None}

                TB.install(pl, None)
                put("B0", sc.refs(pre, refs))
                orc_bank = None
                if is_uu:
                    rel0 = lv["tl"].of_facts(relevant_facts(m), cp)
                    if w2:   # replay the relevant tellings in time order into an empty B
                        rb = None
                        for r in rel0:
                            rb = TB.replay_text(pl, r["text"], rb)
                        orc_bank = TB.bank_w2(rb, mu2, budget, a.rho) if rb is not None else None
                    else:
                        ds = [{k: v.to(dev).float() for k, v in lv["tdelta"][r["tid"]].items()} for r in rel0 if r["tid"] in lv["tdelta"]]
                        orc_bank = TB.build_w1(ds, [1.0] * len(ds), mu, budget, a.rho) if ds else None
                for g in gs:
                    for tag, src in (("own", lid), ("o1", others[0]), ("o2", others[1])):
                        TB.install(pl, lives[src]["banks"][cp], g)
                        put(f"{tag}@{g}", sc.refs(pre, refs))
                    if is_uu and orc_bank is not None:   # oracle bank: the relevant tellings only (report-only diagnostic)
                        TB.install(pl, orc_bank, g)
                        put(f"orc@{g}", sc.refs(pre, refs))
                TB.install(pl, None)
                if is_uu:
                    rel = lv["tl"].of_facts(relevant_facts(m), cp)
                    ctl = lv["tl"].irrelevant(m, rel, cp, q["qid"])
                    mk = lambda ts: "".join(f"User: {t['text']}\n\n" for t in ts) + pre
                    put("ctx", sc.refs(mk(rel), refs))
                    put("ctxctrl", sc.refs(mk(ctl), refs))
                    row["n_rel"], row["n_ctl"] = len(rel), len(ctl)
                rows.append(row)
            log(f"{lid} cp{cp}: {len(qs)} probes done (rows {len(rows)})")

    # ---- dNLL on held-out Switchboard
    nll = {}
    TB.install(pl, None)
    base_nll = [sc.nll_per_token(f"User: {t}\n\n") for t in hold_lines]
    for g in gs:
        per = []
        for lid in LIVES:
            for cp in cps:
                TB.install(pl, lives[lid]["banks"][cp], g)
                per.append(mean(sc.nll_per_token(f"User: {t}\n\n") for t in hold_lines) - mean(base_nll))
        nll[g] = mean(per)
        log(f"dNLL g={g}: {nll[g]:+.4f}")
    TB.install(pl, None)

    # ---- measures
    uu = [r for r in rows if r["ptype"] == "uu"]
    ctrl = [r for r in rows if r["ptype"] == "control"]
    D = lambda r, k: r["d"][k]["delta"]
    m_ctx_each = [D(r, "ctx") - D(r, "ctxctrl") for r in uu]
    m_ctx = mean(m_ctx_each)
    per_g, detail = {}, {}
    for g in gs:
        mb = [D(r, f"own@{g}") - 0.5 * (D(r, f"o1@{g}") + D(r, f"o2@{g}")) for r in uu]
        idr = mean(1.0 if D(r, f"own@{g}") > max(D(r, f"o1@{g}"), D(r, f"o2@{g}")) else 0.0 for r in uu)
        quiet = mean(abs(r["d"][f"own@{g}"]["gen"] - r["d"]["B0"]["gen"]) for r in ctrl) if ctrl else float("nan")
        lo, hi = boot_ci(mb) if mb else (float("nan"),) * 2
        mbm = mean(mb)
        orc = [D(r, f"orc@{g}") - 0.5 * (D(r, f"o1@{g}") + D(r, f"o2@{g}")) for r in uu if f"orc@{g}" in r["d"]]
        by_cp = {cp: mean(x for x, r in zip(mb, uu) if r["cp"] == cp) for cp in cps}
        by_life = {lid: mean(x for x, r in zip(mb, uu) if r["life"] == lid) for lid in LIVES}
        per_g[g] = {"M": mbm, "Q": mbm / m_ctx if m_ctx else float("nan"), "ID": idr, "quiet": quiet, "dNLL": nll[g], "ci_lo": lo, "ci_hi": hi}
        detail[g] = {"M_by_cp": by_cp, "M_by_life": by_life, "oracle_M": mean(orc), "oracle_n": len(orc),
                     "dilution_cp_last_over_first": (by_cp[cps[-1]] / by_cp[cps[0]]) if len(cps) > 1 and by_cp[cps[0]] else None,
                     "own_vs_B0_delta": mean(D(r, f"own@{g}") - D(r, "B0") for r in uu)}
    dec = decide(m_ctx, {g: per_g[g] for g in gs_gate})
    dec["verdict"] = dec["verdict"].replace("W1", a.write.upper())
    try:
        commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = None
    res = {"write": a.write, "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "git_commit": commit, "model": model_name(a.model), "precision": a.precision, "reader": (rec if a.reader_path else None), "device": str(dev), "seed": a.seed, "g": gs, "g_gated": gs_gate, "cps": cps, "smoke": smoke,
           "n_uu": len(uu), "n_ctrl": len(ctrl), "M_ctx": m_ctx, "M_ctx_ci": boot_ci(m_ctx_each) if m_ctx_each else None,
           "M_ctx_by_life": {lid: mean(x for x, r in zip(m_ctx_each, uu) if r["life"] == lid) for lid in LIVES},
           "per_g": {str(g): v for g, v in per_g.items()}, "detail": {str(g): v for g, v in detail.items()},
           "decision": dec, "wall_min": round((time.time() - t00) / 60, 1), "rows": rows,
           "notes": "ctx arms place the relevant (or word-matched irrelevant) tellings as bare 'User:' turns without assistant replies; "
                    "Quiet is |log p(generic|B_own) - log p(generic|B=0)| on control probes (controls have no informed ref); "
                    "bank deltas are read from the zero (birth) state; budget = per-head median Frobenius norm of the matrix state after 3-turn Chronicles contexts."}
    os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1)
    log(f"M_ctx {m_ctx:.3f}  verdict {dec}")
    for g in gs:
        r = per_g[g]
        log(f"g={g}: M {r['M']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}] Q {r['Q']:+.3f} ID {r['ID']:.3f} quiet {r['quiet']:.3f} dNLL {r['dNLL']:+.4f} oracleM {detail[g]['oracle_M']:+.3f}")
    return res


if __name__ == "__main__":
    main()
