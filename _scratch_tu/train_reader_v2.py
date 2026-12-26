# Capability: Lifelong learning (self/other source keeping in the reader)
# Record: _scratch_tu/V2_BARS.md (design, bars; committed before any training or read)
# Expected-fail: none (trains a developmental READER adapter once; no brain/ default changes; a negative is a verdict on this recipe:
# role items + KL anchor + role margin at 449 + 360 items, rank-8 channel-mix LoRA)
"""Reader v2 = the v1 recipe (`train_reader.py`, unchanged: pilot use/use/contrast/lure batch of 4, KL to base on spoken text) plus
  (1) 2 role-contrast items per step (`_scratch_tu/pilot/role_v2_train.jsonl`, `role_bank.py`): reply NLL on the role-keeping reply,
  (2) a KL anchor (one text per step, weight --kl-anchor) on the brain's self-episode texts and weekly-style tellings/dialogues with
      fresh values (`anchor_v2.json`),
  (3) a role margin on role items: --margin-w * relu(--margin - (NLL(neg) - NLL(reply))).
Early stop on pilot-dev use NLL (as v1). End checks: held-out spoken NLL on/off, identity lines on/off, role-dev metrics on/off
(NLL of the role-keeping reply and of the swap, greedy replies with a value/claim check).

  python _scratch_tu/train_reader_v2.py --model 1.5b --device cuda --seed 42 --out brain_data/_tu_reader2_g1l15_s42
  python _scratch_tu/train_reader_v2.py --model 0.1b --device cpu --smoke --out <scratch>/x
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import train_reader as v1  # noqa: E402
from train_reader import Fmt, Model, build, dev_metrics, generic_sets, identity_replies, load_items, sha_file, text_nll  # noqa: E402

FP = re.compile(r"\b(i|i'm|i've|my|me|mine)\b")


def role_example(it, rng, fmt: Fmt, pool, neg=False):
    pre = [fmt.user(t) if s == "User" else fmt.asst(t) for s, t in it["prefix"]]
    for _ in range(rng.choice([0, 0, 1])):   # a filler exchange between the tellings and the turn (as v1's use items)
        o = rng.choice(pool)
        pre += [fmt.user(o["lure_turn"]), fmt.asst(o["lure_reply"])]
    rep = it["neg"] if neg else it["reply"]
    return pre, [fmt.user(it["turn"]), fmt.head, fmt.reply(rep)]


def nll_from(m: Model, st, tail, grad):
    a, b, c = (m.ids(x) for x in tail)
    ids = m.tens(a + b + c)
    k = len(a) + len(b)
    with (torch.enable_grad() if grad else torch.no_grad()):
        logits, _ = m.pl(ids[:-1], st)
        lp = F.log_softmax(logits[k - 1:].float(), -1)
        nll = -lp.gather(1, ids[k:, None])[:, 0]
    return nll.mean()


def role_pair(m: Model, it, rng, fmt, pool, grad):
    """(NLL(reply), NLL(neg)) on the same prefix state (the prefix runs once, no grad; the forward clones the state)."""
    pre, tail = role_example(it, rng, fmt, pool)
    st = m.prefix_state(pre)
    neg_tail = tail[:2] + [fmt.reply(it["neg"])]
    return nll_from(m, st, tail, grad), nll_from(m, st, neg_tail, grad)


@torch.no_grad()
def role_dev(m: Model, items, fmt, pool, enabled, gen_n=24, max_tokens=24):
    was = m.pl.enabled
    m.pl.enabled = enabled
    pos, neg, ok, claim, out = [], [], 0, 0, []
    for i, it in enumerate(items):
        p, n = role_pair(m, it, random.Random(i), fmt, pool, False)
        pos.append(float(p))
        neg.append(float(n))
        if i < gen_n:
            pre, tail = role_example(it, random.Random(i), fmt, pool)
            st = m.prefix_state(pre)
            lg, st = m.pl(m.tens(m.ids(tail[0] + tail[1])), st)
            gen = []
            for _ in range(max_tokens):
                t = int(lg[-1].argmax())
                if t == 0:
                    break
                gen.append(t)
                lg, st = m.pl(m.tens([t]), st)
            txt = m.pipe.decode(gen).split("\n\n")[0].strip()
            # value check: the content word(s) of the right reply that are capitalised names or the told value
            key = [w for w in re.findall(r"[A-Za-zÀ-ÿ]+", it["reply"]) if w[0].isupper() and w not in ("Your", "You", "He", "She", "They", "In", "No", "Yes", "Of", "I", "My", "A", "An", "The")]
            hit = all(k.lower() in txt.lower() for k in key) if key else None
            fp = bool(FP.search(txt.lower())) and it["qtype"] in ("u_q", "u_ack", "p_job", "p_name") and \
                any(k.lower() in txt.lower() for k in key) and not re.search(r"\b(your|you)\b", txt.lower())
            ok += bool(hit)
            claim += fp
            out.append({"id": it["item_id"], "qtype": it["qtype"], "turn": it["turn"], "want": it["reply"], "got": txt, "hit": hit, "fp_claim": fp})
    m.pl.enabled = was
    mean = lambda x: sum(x) / len(x)
    n = min(gen_n, len(items))
    return {"pos": mean(pos), "neg": mean(neg), "margin": mean(neg) - mean(pos), "hit": ok / n if n else None, "fp_claims": claim, "gen": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--fake-think", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--kl", type=float, default=3.0)
    ap.add_argument("--kl-anchor", type=float, default=3.0)
    ap.add_argument("--role-per-step", type=int, default=2)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--margin-w", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=60)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--n-kl", type=int, default=48)
    ap.add_argument("--n-hold", type=int, default=200)
    ap.add_argument("--max-minutes", type=float, default=60.0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    a.model_path = v1.G1N if a.model == "g1n" else None if a.model == "g1l" else a.model
    t_all = time.time()
    fmt = Fmt(a.fake_think)
    train, dev = load_items("pilot_v2_train.jsonl"), load_items("pilot_v2_dev.jsonl")
    role_tr, role_dv = load_items("role_v2_train.jsonl"), load_items("role_v2_dev.jsonl")
    anchor = json.load(open(os.path.join(v1.PILOT, "anchor_v2.json")))
    pool = [d for d in train if d.get("lure_turn")]
    n_kl, n_hold = a.n_kl, a.n_hold
    if a.smoke:
        train, dev, role_tr, role_dv, anchor, n_kl, n_hold, a.eval_every = train[:12], dev[:6], role_tr[:12], role_dv[:4], anchor[:6], 4, 20, 3
    assert not ({d["persona_id"] for d in train} & {d["persona_id"] for d in dev}) or a.smoke
    kl_texts, hold = generic_sets(n_kl, n_hold)
    m = Model(a)
    pl = m.pl
    load_s = round(time.time() - t_all, 1)
    pl.enabled = False
    with torch.no_grad():
        ref = [F.log_softmax(pl(m.tens(m.ids(t)))[0].float(), -1) for t in kl_texts]
        ref_a = [F.log_softmax(pl(m.tens(m.ids(t)))[0].float(), -1) for t in anchor]
    pl.enabled = True
    base_dev = dev_metrics(m, dev, fmt, pool, enabled=False)
    base_role = role_dev(m, role_dv, fmt, pool, enabled=False)
    print(f"[reader2] {a.model} base dev {base_dev} role {({k: v for k, v in base_role.items() if k != 'gen'})}", flush=True)

    opt = torch.optim.Adam(m.params, lr=a.lr)
    rng = random.Random(a.seed)
    kinds = ["use"] * 2 + ["contrast", "lure"]
    order = []
    for _ in range(a.epochs):
        o = list(range(len(train)))
        rng.shuffle(o)
        order += o
    if a.smoke:
        order = order[:6 * a.batch]
    steps_total = len(order) // a.batch
    log, best, bad, best_sd = [], None, 0, None
    t_train = time.time()
    for step in range(steps_total):
        opt.zero_grad(set_to_none=True)
        ce_sum, kinds_used = 0.0, []
        for i in order[step * a.batch:(step + 1) * a.batch]:   # the v1 batch, unchanged
            kind = rng.choice(kinds)
            pre, tail, _ = build(train[i], kind, rng, fmt, pool)
            nll, _n = m.reply_nll(pre, tail, True)
            (nll / a.batch).backward()
            ce_sum += float(nll.detach())
            kinds_used.append(kind)
        r_ce, r_mg = 0.0, 0.0
        for _ in range(a.role_per_step):   # (1) role items + (3) role margin
            it = rng.choice(role_tr)
            p, n = role_pair(m, it, rng, fmt, pool, True)
            mg = F.relu(a.margin - (n - p))
            ((p + a.margin_w * mg) / a.batch).backward()
            r_ce, r_mg = r_ce + float(p.detach()), r_mg + float(mg.detach())
        j = rng.randrange(len(kl_texts))
        lg, _ = pl(m.tens(m.ids(kl_texts[j])))
        lq = F.log_softmax(lg.float(), -1)
        kl = (lq.exp() * (lq - ref[j])).sum(-1).mean()
        (a.kl * kl).backward()
        j = rng.randrange(len(anchor))   # (2) the anchor
        lg, _ = pl(m.tens(m.ids(anchor[j])))
        lq = F.log_softmax(lg.float(), -1)
        kla = (lq.exp() * (lq - ref_a[j])).sum(-1).mean()
        (a.kl_anchor * kla).backward()
        opt.step()
        rec = {"step": step + 1, "ce": round(ce_sum / a.batch, 4), "role_ce": round(r_ce / a.role_per_step, 4),
               "role_mg": round(r_mg / a.role_per_step, 4), "kl": round(float(kl), 5), "kl_anchor": round(float(kla), 5), "kinds": kinds_used}
        if (step + 1) % a.eval_every == 0 or step + 1 == steps_total:
            dm = dev_metrics(m, dev, fmt, pool)
            rd = role_dev(m, role_dv, fmt, pool, True, gen_n=0)
            dm["role_pos"], dm["role_margin"] = rd["pos"], rd["margin"]
            rec["dev"] = dm
            if best is None or dm["use"] < best["use"] - 1e-4:
                best, bad = dict(dm, step=step + 1), 0
                best_sd = {k: v.detach().cpu().clone() for k, v in pl.state_dict().items()}
            else:
                bad += 1
            print(f"[reader2] step {step + 1}/{steps_total} ce {rec['ce']} role {rec['role_ce']}/{rec['role_mg']} kl {rec['kl']} "
                  f"kla {rec['kl_anchor']} dev {dm} ({time.time() - t_train:.0f}s)", flush=True)
        log.append(rec)
        if bad >= a.patience or (time.time() - t_all) / 60 > a.max_minutes:
            rec["stop"] = "patience" if bad >= a.patience else "wall cap"
            break
    if best_sd is None:
        best_sd = {k: v.detach().cpu().clone() for k, v in pl.state_dict().items()}
        best = dict(dev_metrics(m, dev, fmt, pool), step=len(log))
    pl.load_state_dict({k: v.to(m.dev) for k, v in best_sd.items()})
    checks = {"nll": {tag: {"off": text_nll(m, ls, False), "on": text_nll(m, ls, True)} for tag, ls in hold.items()}}
    for v in checks["nll"].values():
        v["delta"] = v["on"] - v["off"]
    checks["anchor_kl_on"] = None
    with torch.no_grad():
        checks["anchor_kl_on"] = sum(float((lambda lq, r: (lq.exp() * (lq - r)).sum(-1).mean())(
            F.log_softmax(pl(m.tens(m.ids(t)))[0].float(), -1), ref_a[i])) for i, t in enumerate(anchor)) / len(anchor)
    checks["identity"] = {"off": identity_replies(m, fmt, False), "on": identity_replies(m, fmt, True)}
    checks["role_dev"] = {"off": base_role, "on": role_dev(m, role_dv, fmt, pool, True)}
    short = {k: {kk: vv for kk, vv in v.items() if kk != "gen"} for k, v in checks["role_dev"].items()}
    print(f"[reader2] best {best}\n[reader2] nll {checks['nll']} anchor_kl {checks['anchor_kl_on']:.5f}\n[reader2] identity {checks['identity']}\n"
          f"[reader2] role_dev {short}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "cortex_adapters.pt.tmp")
    torch.save({"rank": v1.RANK, "layers": pl.layers, "adapters": best_sd}, tmp)
    os.replace(tmp, os.path.join(a.out, "cortex_adapters.pt"))
    P = lambda n: os.path.join(v1.PILOT, n)
    meta = {"test": "tu-v2-reader-train", "host": os.uname().nodename, "device": a.device, "model": m.cortex.model_name, "fake_think": a.fake_think,
            "args": vars(a), "rank": v1.RANK, "n_train": len(train), "n_dev": len(dev), "n_role_train": len(role_tr), "n_role_dev": len(role_dv),
            "n_anchor": len(anchor), "n_kl": len(kl_texts), "steps_run": len(log), "steps_planned": steps_total, "best": best, "base_dev": base_dev,
            "checks": checks, "train_sha256": sha_file(P("pilot_v2_train.jsonl")), "dev_sha256": sha_file(P("pilot_v2_dev.jsonl")),
            "role_train_sha256": sha_file(P("role_v2_train.jsonl")), "role_dev_sha256": sha_file(P("role_v2_dev.jsonl")),
            "anchor_sha256": sha_file(P("anchor_v2.json")), "script_sha256": sha_file(os.path.abspath(__file__)),
            "v1_script_sha256": sha_file(os.path.join(HERE, "train_reader.py")),
            "adapters_sha256": sha_file(os.path.join(a.out, "cortex_adapters.pt")),
            "seconds": {"load": load_s, "train": round(time.time() - t_train, 1), "total": round(time.time() - t_all, 1)}, "log": log}
    with open(os.path.join(a.out, "train_log.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str, ensure_ascii=False)
    print(f"[reader2] wrote {a.out} total {meta['seconds']['total']} s", flush=True)
    return meta


if __name__ == "__main__":
    main(sys.argv[1:])
