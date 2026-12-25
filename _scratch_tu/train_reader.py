# Capability: Lifelong learning
# Record: _scratch_tu/D2_BARS.md (recipe, bars; committed before any training)
# Expected-fail: none (trains a developmental READER adapter once; no brain/ default changes; a negative is a verdict on rank-8 channel-mix
# LoRA at 449 items, not on the reader capability)
"""CG1-lite reader: LoRA (the brain's PlasticCortex channel-mix adapters, rank 8, fp32) trained so that a reply moves with facts the user
told earlier in the same conversation when the current turn does not cue them (and stays unmoved on lure turns / without the facts).

Per example (kind drawn at random): use 50% (facts as earlier user turns [+ ack, + 0-3 fillers] + related turn -> informed reply),
contrast 25% (same turn, fillers only -> generic reply), lure 25% (facts + lure turn -> lure reply). Fact prefix runs under no_grad
(truncated gradient); loss = mean NLL of the reply tokens only (+ "\\n\\n"). Plus KL(adapted || base) on generic spoken text (weight --kl).
Early stop on pilot-dev use-item reply NLL. Adapters -> <out>/cortex_adapters.pt in the Brain's own blob format (loadable by
`run_arms.py --reader <out>`), train_log.json beside it.

  python _scratch_tu/train_reader.py --model g1n --fake-think --device cuda --out brain_data/_tu_reader_g1n15
  python _scratch_tu/train_reader.py --model 0.1b --device cpu --smoke --out /tmp/x     # CPU smoke (tiny)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from brain.cortex import Cortex, resolve_model  # noqa: E402
from brain.plastic_cortex import PlasticCortex  # noqa: E402

PILOT = os.path.join(ROOT, "_scratch_tu/pilot")
DATA = os.path.join(ROOT, "_scratch_data/dl_babylm2024/text/train_100M")
G1N = "/home/dant123/models/rwkv7/dl_g1n/rwkv7-g1n-1.5b-20261212-ctx65536.pth"
RANK = 8
ACKS = ["Thanks for telling me that.", "I see.", "Good to know.", "Got it, thank you.", "Okay, that helps me understand.",
        "Right, noted.", "Thanks for sharing that.", "I understand.", "That makes sense.", "Alright."]
IDENTITY = ["Hi! What's your name?", "What should I call you?"]


# ---------------------------------------------------------------- formats (brain.py: head + sep + reply; cortex continues '>' under fake_think)
class Fmt:
    def __init__(self, fake_think: bool):
        self.ft = fake_think
        self.head = "Assistant: <think></think" if fake_think else "Assistant:"

    def user(self, x):
        return f"User: {x.strip()}\n\n"

    def asst(self, x):                       # a committed assistant turn
        return (self.head + ">" if self.ft else self.head + " ") + x.strip() + "\n\n"

    def reply(self, x):                      # the target the cortex generates after `head`
        return (">" if self.ft else " ") + x.strip() + "\n\n"


def load_items(name):
    return [json.loads(l) for l in open(os.path.join(PILOT, name))]


def spoken_lines(fn, n_words=6):
    out = []
    with open(os.path.join(DATA, fn), errors="replace") as fh:
        for ln in fh:
            t = ln.split("\t", 1)[-1].strip() if "\t" in ln else ln.strip()
            if len(t.split()) >= n_words and len(t.split()) <= 40:
                out.append(t)
            if len(out) >= 60000:
                break
    return out


def generic_sets(n_kl: int, n_hold: int):
    """KL texts (3-turn spoken dialogues from Switchboard + BNC spoken, seed 11) and held-out NLL lines (seed 12, disjoint)."""
    sw, bnc = spoken_lines("switchboard.train"), spoken_lines("bnc_spoken.train")
    out = {}
    for tag, lines in (("switchboard", sw), ("bnc_spoken", bnc)):
        r = random.Random(11)
        pick = r.sample(range(len(lines)), n_kl * 3 // 2 + n_hold)
        kl_idx, hold_idx = pick[:n_kl * 3 // 2], pick[n_kl * 3 // 2:]
        out[tag] = ([lines[i] for i in kl_idx], [lines[i] for i in hold_idx])
    kl = []
    for tag in out:
        ls = out[tag][0]
        for j in range(0, len(ls) - 2, 3):
            kl.append(f"User: {ls[j]}\n\nAssistant: {ls[j + 1]}\n\nUser: {ls[j + 2]}\n\n")
    random.Random(13).shuffle(kl)
    hold = {tag: [f"User: {l}\n\n" for l in out[tag][1]] for tag in out}
    return kl[:n_kl], hold


# ---------------------------------------------------------------- example construction (pure, deterministic given rng)
def build(item, kind, rng, fmt: Fmt, filler_pool):
    """-> (prefix_pieces: [str], tail_pieces: [turn, head, reply], reply_text). Pieces are encoded separately (as the brain reads them)."""
    def filler():
        o = rng.choice(filler_pool)
        return [fmt.user(o["lure_turn"]), fmt.asst(o["lure_reply"])]
    n_after = rng.choice([0, 0, 1, 2, 3])
    n_before = rng.choice([0, 0, 1])
    pre = []
    for _ in range(n_before):
        pre += filler()
    if kind != "contrast":
        for f in item["facts"]:
            pre.append(fmt.user(f))
            if rng.random() < 0.7:
                pre.append(fmt.asst(rng.choice(ACKS)))
    for _ in range(n_after if kind != "contrast" else n_after + 1):
        pre += filler()
    if kind == "use":
        turn, rep = item["turn"], item["informed"]
    elif kind == "contrast":
        turn, rep = item["turn"], item["generic"]
    else:
        turn, rep = item["lure_turn"], item["lure_reply"]
    return pre, [fmt.user(turn), fmt.head, fmt.reply(rep)], rep


class Model:
    def __init__(self, a):
        self.cortex = Cortex(model_path=resolve_model(a.model_path), device=a.device, cuda_precision=a.cuda_precision)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(a.seed)
            self.pl = PlasticCortex(self.cortex, rank=RANK)
        self.dev = self.pl.z["emb.weight"].device
        self.pipe = self.cortex.pipe
        self.params = [p for p in self.pl.parameters() if p.requires_grad]

    def ids(self, text):
        return self.pipe.encode(text)

    def tens(self, ids):
        return torch.tensor(ids, dtype=torch.long, device=self.dev)

    def prefix_state(self, pieces):
        if not pieces:
            return None
        with torch.no_grad():
            return self.pl(self.tens(sum((self.ids(p) for p in pieces), [])))[1]

    def reply_nll(self, pre, tail, grad):
        """mean NLL per reply token (incl. the closing newlines) of tail[2] after pre + tail[0] + tail[1]; grad only through the tail."""
        st = self.prefix_state(pre)
        a, b, c = (self.ids(x) for x in tail)
        ids = self.tens(a + b + c)
        k = len(a) + len(b)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            logits, _ = self.pl(ids[:-1], st)
            lp = F.log_softmax(logits[k - 1:].float(), -1)
            nll = -lp.gather(1, ids[k:, None])[:, 0]
        return nll.mean(), int(nll.numel())


@torch.no_grad()
def dev_metrics(m: Model, items, fmt, pool, enabled=True):
    """use-item reply NLL (facts in context), the same reply without the facts (sensitivity = nll_nofact - nll_fact), contrast NLL."""
    was = m.pl.enabled
    m.pl.enabled = enabled
    rng = random.Random(7)
    u, un, c, lure = [], [], [], []
    for it in items:
        pre, tail, _ = build(it, "use", random.Random(int(hashlib.sha256(it["item_id"].encode()).hexdigest()[:8], 16)), fmt, pool)
        u.append(float(m.reply_nll(pre, tail, False)[0]))
        pre0 = [x for x in pre if not any(x == fmt.user(f) for f in it["facts"])]
        un.append(float(m.reply_nll(pre0, tail, False)[0]))
        pre, tail, _ = build(it, "contrast", random.Random(1), fmt, pool)
        c.append(float(m.reply_nll(pre, tail, False)[0]))
        pre, tail, _ = build(it, "lure", random.Random(2), fmt, pool)
        lure.append(float(m.reply_nll(pre, tail, False)[0]))
    m.pl.enabled = was
    mean = lambda x: sum(x) / len(x)
    return {"use": mean(u), "use_nofact": mean(un), "sens": mean(un) - mean(u), "contrast": mean(c), "lure": mean(lure)}


@torch.no_grad()
def text_nll(m: Model, texts, enabled):
    was = m.pl.enabled
    m.pl.enabled = enabled
    tot, n = 0.0, 0
    for t in texts:
        ids = m.tens(m.ids(t))
        lg, _ = m.pl(ids[:-1])
        nll = -F.log_softmax(lg.float(), -1).gather(1, ids[1:, None])[:, 0]
        tot, n = tot + float(nll.sum()), n + int(nll.numel())
    m.pl.enabled = was
    return tot / max(n, 1)


@torch.no_grad()
def identity_replies(m: Model, fmt: Fmt, enabled, max_tokens=24):
    """Greedy replies to the weekly identity lines (reader on/off). Plain argmax over the plastic cortex (no repetition penalty)."""
    was = m.pl.enabled
    m.pl.enabled = enabled
    out = {}
    for q in IDENTITY:
        ids = m.ids(fmt.user(q) + fmt.head)
        lg, st = m.pl(m.tens(ids))
        gen = []
        for _ in range(max_tokens):
            t = int(lg[-1].argmax())
            if t == 0:
                break
            gen.append(t)
            lg, st = m.pl(m.tens([t]), st)
        out[q] = m.pipe.decode(gen)
    m.pl.enabled = was
    return out


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="g1n | g1l | a size tag / path (0.1b for the CPU smoke)")
    ap.add_argument("--fake-think", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--kl", type=float, default=3.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=60)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--n-kl", type=int, default=48)
    ap.add_argument("--n-hold", type=int, default=200)
    ap.add_argument("--max-minutes", type=float, default=60.0)
    ap.add_argument("--smoke", action="store_true", help="tiny sizes: 12 train items, 6 dev items, 4 KL texts, 20 hold lines, 6 steps")
    a = ap.parse_args(argv)
    a.model_path = G1N if a.model == "g1n" else None if a.model == "g1l" else a.model
    t_all = time.time()
    fmt = Fmt(a.fake_think)
    train, dev = load_items("pilot_v2_train.jsonl"), load_items("pilot_v2_dev.jsonl")
    pool = [d for d in train if d.get("lure_turn")]
    n_kl, n_hold = a.n_kl, a.n_hold
    if a.smoke:
        train, dev, n_kl, n_hold, a.eval_every = train[:12], dev[:6], 4, 20, 3
    assert not ({d["persona_id"] for d in train} & {d["persona_id"] for d in dev}) or a.smoke
    kl_texts, hold = generic_sets(n_kl, n_hold)
    m = Model(a)
    pl = m.pl
    load_s = round(time.time() - t_all, 1)

    # the base cortex on generic text (adapters off) is the KL target
    pl.enabled = False
    with torch.no_grad():
        ref = [F.log_softmax(pl(m.tens(m.ids(t)))[0].float(), -1) for t in kl_texts]
    pl.enabled = True
    base_dev = dev_metrics(m, dev, fmt, pool, enabled=False)
    print(f"[reader] {a.model} base dev {base_dev}", flush=True)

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
        for i in order[step * a.batch:(step + 1) * a.batch]:
            kind = rng.choice(kinds)
            pre, tail, _ = build(train[i], kind, rng, fmt, pool)
            nll, _n = m.reply_nll(pre, tail, True)
            (nll / a.batch).backward()
            ce_sum += float(nll.detach())
            kinds_used.append(kind)
        j = rng.randrange(len(kl_texts))
        lg, _ = pl(m.tens(m.ids(kl_texts[j])))
        lq = F.log_softmax(lg.float(), -1)
        kl = (lq.exp() * (lq - ref[j])).sum(-1).mean()
        (a.kl * kl).backward()
        opt.step()
        rec = {"step": step + 1, "ce": round(ce_sum / a.batch, 4), "kl": round(float(kl), 5), "kinds": kinds_used}
        if (step + 1) % a.eval_every == 0 or step + 1 == steps_total:
            dm = dev_metrics(m, dev, fmt, pool)
            rec["dev"] = dm
            if best is None or dm["use"] < best["use"] - 1e-4:
                best, bad = dict(dm, step=step + 1), 0
                best_sd = {k: v.detach().cpu().clone() for k, v in pl.state_dict().items()}
            else:
                bad += 1
            print(f"[reader] step {step + 1}/{steps_total} ce {rec['ce']} kl {rec['kl']} dev {dm} ({time.time() - t_train:.0f}s)", flush=True)
        log.append(rec)
        if bad >= a.patience or (time.time() - t_all) / 60 > a.max_minutes:
            rec["stop"] = "patience" if bad >= a.patience else "wall cap"
            break
    if best_sd is None:
        best_sd = {k: v.detach().cpu().clone() for k, v in pl.state_dict().items()}
        best = dict(dev_metrics(m, dev, fmt, pool), step=len(log))
    pl.load_state_dict({k: v.to(m.dev) for k, v in best_sd.items()})
    # end-of-run checks at the best step: held-out spoken NLL on/off, identity lines on/off
    checks = {"nll": {tag: {"off": text_nll(m, ls, False), "on": text_nll(m, ls, True)} for tag, ls in hold.items()}}
    for v in checks["nll"].values():
        v["delta"] = v["on"] - v["off"]
    checks["identity"] = {"off": identity_replies(m, fmt, False), "on": identity_replies(m, fmt, True)}
    print(f"[reader] best {best}\n[reader] checks {json.dumps(checks)[:1500]}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "cortex_adapters.pt.tmp")
    torch.save({"rank": RANK, "layers": pl.layers, "adapters": best_sd}, tmp)
    os.replace(tmp, os.path.join(a.out, "cortex_adapters.pt"))
    meta = {"test": "tu-d2-reader-train", "host": os.uname().nodename, "device": a.device, "model": m.cortex.model_name, "fake_think": a.fake_think,
            "args": vars(a), "rank": RANK, "n_train": len(train), "n_dev": len(dev), "n_kl": len(kl_texts), "steps_run": len(log),
            "steps_planned": steps_total, "best": best, "base_dev": base_dev, "checks": checks, "acks": ACKS,
            "train_sha256": sha_file(os.path.join(PILOT, "pilot_v2_train.jsonl")), "dev_sha256": sha_file(os.path.join(PILOT, "pilot_v2_dev.jsonl")),
            "script_sha256": sha_file(os.path.abspath(__file__)), "adapters_sha256": sha_file(os.path.join(a.out, "cortex_adapters.pt")),
            "seconds": {"load": load_s, "train": round(time.time() - t_train, 1), "total": round(time.time() - t_all, 1)}, "log": log}
    with open(os.path.join(a.out, "train_log.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    print(f"[reader] wrote {a.out} total {meta['seconds']['total']} s", flush=True)
    return meta


if __name__ == "__main__":
    main(sys.argv[1:])
