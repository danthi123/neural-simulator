import sys, os, json, time, shutil, argparse, traceback
import torch
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--device", default="cuda"); ap.add_argument("--steps", type=int, default=480)
ap.add_argument("--rank", type=int, default=8); ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--kl", type=float, default=3.0); ap.add_argument("--sleep", type=int, default=1)
ap.add_argument("--autocast", type=int, default=0)
ap.add_argument("--plastic-fp16", type=int, default=0)   # probe: frozen copy z left in the checkpoint dtype
a = ap.parse_args()
from brain.brain import Brain
cuda = a.device == "cuda"
def sync():
    if cuda: torch.cuda.synchronize()
def mem():
    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None
R = {"tag": a.tag, "model": a.model, "steps": a.steps, "rank": a.rank}
def dump(): json.dump(R, open(f"_scratch_sc/feas_{a.tag}.json", "w"), indent=1)
home = f"brain_data/_sc_feas_{a.tag}"
shutil.rmtree(home, ignore_errors=True)
t = time.time()
b = Brain(home, name="Nova", friend="Dan", device=a.device, cortex_model=a.model, sleep_on_restart=False, lock=True,
          sleep_steps=a.steps, sleep_lr=a.lr, sleep_kl_weight=a.kl, adapter_rank=a.rank)
sync(); R["load_s"] = round(time.time() - t, 1); R["vram_after_load_GiB"] = mem()
R["hoist_tmix"] = __import__("brain.plastic_cortex", fromlist=["x"]).PlasticCortex.hoist_tmix
if cuda: R["nvsmi_note"] = "torch max_memory_allocated (GiB)"
dump()
# decode speed: 64 single-token forwards from a read state
cx = b.cortex
lg, st = cx.read("User: hello there\n\nAssistant:")
sync(); t = time.time(); n = 64
tok = int(torch.argmax(lg))
for _ in range(n):
    lg, st = cx.forward([tok], st); tok = int(torch.argmax(lg))
sync(); R["decode_ms_per_token_raw"] = round((time.time() - t) / n * 1000, 1)
turns = ["Hi, my sister is called Maya and she lives in Leeds.", "What do you like to do on a rainy day?",
         "I work as a nurse and I love long walks.", "Do you remember where my sister lives?", "Tell me something interesting about the sea."]
torch.cuda.reset_peak_memory_stats() if cuda else None
rows = []
for u in turns:
    t = time.time(); r, info = b.hear(u); sync(); dt = time.time() - t
    ntok = len(b.cortex.pipe.encode(r)) if r else 0
    rows.append({"user": u, "reply": r, "n_tok": ntok, "s": round(dt, 2)})
    print(f"{dt:6.2f}s {ntok:3d}tok | {u[:40]} => {r[:80]!r}", flush=True)
R["turns"] = rows; R["turn_s_mean"] = round(sum(x["s"] for x in rows) / len(rows), 2)
tt = sum(x["n_tok"] for x in rows); R["tok_total"] = tt
R["empty_replies"] = sum(1 for x in rows if not x["reply"].strip())
R["vram_peak_chat_GiB"] = mem(); R["episodes"] = len(b.hippocampus.episodes); dump()
if a.sleep:
    if cuda: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    if a.plastic_fp16:
        import brain.plastic_cortex as pc
        _o = pc.PlasticCortex.__init__
        def _i(self, cortex, rank=8, layers=None, dtype=torch.float32, **k):
            return _o(self, cortex, rank=rank, layers=layers, dtype=torch.float16, **k)
        pc.PlasticCortex.__init__ = _i
    t = time.time()
    try:
        with (torch.autocast('cuda', dtype=(torch.bfloat16 if a.autocast == 2 else torch.float16)) if a.autocast else __import__('contextlib').nullcontext()):
            losses = b.sleep()
        sync()
        R["sleep_s"] = round(time.time() - t, 1); R["vram_peak_sleep_GiB"] = mem(); R["sleep_steps_run"] = len(losses)
        R["loss_first"] = str(losses[0]); R["loss_last"] = str(losses[-1])
        R["sleep_ok"] = True
        r, _ = b.hear("Where does my sister live?"); R["post_sleep_reply"] = r
    except torch.cuda.OutOfMemoryError as e:
        R["sleep_ok"] = False; R["sleep_error"] = "CUDA OOM: " + str(e)[:300]; R["vram_peak_sleep_GiB"] = mem()
        R["sleep_s_to_fail"] = round(time.time() - t, 1)
    except Exception as e:
        R["sleep_ok"] = False; R["sleep_error"] = repr(e)[:400] + " " + traceback.format_exc()[-600:]; R["vram_peak_sleep_GiB"] = mem()
dump(); print(json.dumps({k: v for k, v in R.items() if k != "turns"}, indent=1))
b.release()
