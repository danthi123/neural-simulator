"""Print (and verify) the 24 Step 0a GPU commands: lw_probe --arms repro,mmlog on the c6 ON trunks, via gpu_queue + memcap 16.
The --brain-kw is the c6 life's own brain_kw (json.dumps of the banked dict, so the default stack and sleep_seed are
exactly the life's); --expect-r/--expect-e are the c6 headline LW_R/LW_E. Each kw is parsed back with json.loads."""
import json, os, shlex, sys
WT = "/home/dant123/Projects/sim/_scratch/wt-mixday"
PY = "/home/dant123/Projects/sim/.venv/bin/python"
SEEDS = (42, 43, 44, 100, 101, 102)
cmds = []
for sp, split in (("on", "dev"), ("t2on", "test2")):
    for s in SEEDS:
        for ss in (1, s):
            name = f"_lw4_{sp}_ss{ss}_s{s}"
            c6 = json.load(open(os.path.join(WT, "brain/eval/transcripts/c6", name + ".json")))
            assert c6["seed"] == s and c6["split"] == split, (name, c6["seed"], c6["split"])
            kw = c6["brain_kw"]
            assert kw.get("sleep_seed") == ss and kw.get("recall_choice") == "hwq_led", (name, kw)
            h = c6["headline"]
            kws = json.dumps(kw)
            inner = (f"cd {WT} && bash tools/memcap.sh 16 -- {PY} -u -m brain.experiments.lw_probe --device cuda "
                     f"--model 1.5b --seed {s} --split {split} --trunk brain_data/{name}/trunk --arms repro,mmlog "
                     f"--brain-kw {shlex.quote(kws)} --expect-r {h['LW_R']} --expect-e {h['LW_E']} "
                     f"--out _scratch_dk/mmlog/{name}")
            cmds.append(f"bash {WT}/tools/gpu_queue.sh add {shlex.quote(inner)}")
            # verify: the kw survives both quoting layers
            outer = shlex.split(cmds[-1])
            assert outer[-1] == inner
            parts = shlex.split(inner)
            got = json.loads(parts[parts.index("--brain-kw") + 1])
            assert got == kw, (name, got, kw)
for c in cmds:
    print(c)
print(f"# {len(cmds)} commands; every --brain-kw parsed back with json.loads == the c6 brain_kw", file=sys.stderr)
