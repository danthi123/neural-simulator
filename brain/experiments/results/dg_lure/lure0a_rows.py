# Capability: Episodic recall
# Record: brain/research/2026-12-20-dg-separation-design.md (Design 1, Step 0a; record check there: dg-ca3-sparse-index, PREREQUISITES D.12)
# DG separation design, Design 1 Step 0a: read the layer-8 rows of the frozen lure bank's tellings (plain stored form and
# the lived-exchange form with each dev life's most common reply), exactly as read_rows.py reads stored texts.
# CPU only. -> _scratch_cf/dg/rows_lure.pt {text: (T, C) fp16}, _scratch_cf/dg/lure_replies.json
import json, os, re, sys, time, hashlib, collections
sys.path.insert(0, os.getcwd())
B = "_scratch_cf/dg/lure_bank.json"
h = hashlib.sha256(open(B, "rb").read()).hexdigest()
assert h == open("_scratch_cf/dg/lure_bank.sha256").read().split()[0], "bank changed since freeze"
bank = json.load(open(B))
SEEDS = [42, 43, 44, 100, 101, 102]


def reply_of(seed):
    """the store's most common reply prefix: lived-day brain replies of the dev life (CONFIRM asm life, same lived days);
    most common first-2-word prefix, then the most common first sentence carrying it (ties: first occurrence)."""
    t = open(f"_scratch_cf/confirm/lives/_lw5_asm_ss{seed}_s{seed}.md").read()
    assert "split dev" in t
    reps = []
    for sec in re.split(r"\n## ", t):
        if re.match(r"Day \d+ \(lived", sec):
            reps += [m.group(1).split(" _(")[0].split(" _[")[0].strip() for m in re.finditer(r"\*\*brain:\*\* (.*)", sec)]
    p2 = collections.Counter(" ".join(r.split()[:2]) for r in reps).most_common(1)[0][0]
    fs = collections.Counter(re.match(r"[^.!?]*[.!?]?", r).group(0) for r in reps if " ".join(r.split()[:2]) == p2)
    return {"n_replies": len(reps), "prefix2": p2, "reply": fs.most_common(1)[0][0]}


replies = {s: reply_of(s) for s in SEEDS}
json.dump(replies, open("_scratch_cf/dg/lure_replies.json", "w"), indent=1)
print(replies, flush=True)
texts = set()
for f in bank["families"]:
    for tx in (f["a"], f["b"]["same"], f["b"]["new"]):
        texts.add(tx)
        for s in SEEDS:
            texts.add(f"{tx}\n\nAssistant: {replies[s]['reply']}")
texts = sorted(texts)
import torch
from brain.cortex import Cortex, resolve_model
from brain.plastic_cortex import PlasticCortex
from brain.brain import BIRTH
from brain import recall_choice as RC
torch.set_num_threads(8)
raw = Cortex(model_path=resolve_model("1.5b"), device="cpu")
torch.manual_seed(0)
plastic = PlasticCortex(raw, rank=8)
_, base = raw.read(BIRTH, None)
enc = raw.pipe.encode
st = RC.Reader(plastic).cast(base)
ids = list(enc("User: I play the cello.\n\n"))
print("first tokens:", [raw.pipe.decode([i]) for i in ids[:4]], flush=True)
out, t0 = {}, time.time()
for tx in texts:
    out[tx] = RC.read_rows(plastic, base, list(enc(f"{tx}\n\n")), RC.LAYER, cast_base=st).half()
# parity: re-read 3 dev stored texts and compare with rows_dev.pt
Rd = torch.load("_scratch_cf/dg/rows_dev.pt")
par = []
for tx in sorted(Rd)[:3]:
    r = RC.read_rows(plastic, base, list(enc(f"{tx}\n\n")), RC.LAYER, cast_base=st).half()
    par.append(float((r.float() - Rd[tx].float()).abs().max()))
torch.save(out, "_scratch_cf/dg/rows_lure.pt")
print("rows", len(out), f"{time.time()-t0:.0f}s", "parity vs rows_dev max|d|", par, flush=True)
