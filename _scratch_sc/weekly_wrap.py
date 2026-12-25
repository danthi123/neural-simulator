"""Run brain.eval.weekly with explicit sleep kwargs added to every Brain (the weekly CLI has no sleep flags)."""
import json, os, sys
import brain.eval.weekly as W
KW = json.loads(os.environ.get("WEEKLY_SLEEP_KW", '{"sleep_steps": 480, "sleep_lr": 0.0005, "sleep_kl_weight": 3.0, "adapter_rank": 8}'))
_orig = W._kw
W._kw = lambda tag: {**_orig(tag), **KW}
W.main(sys.argv[1:])
