"""Weekly conversation test: teach, chat, restart (= sleep), recall; intact vs hippocampus lesion in session 2 (both arms sleep). Writes a markdown transcript.

python -m brain.eval.weekly [--out brain/eval/transcripts/<date>.md] [--device cpu] [--model 0.1b|0.4b|1.5b|PATH]
    [--shared-sleep] [--homes DIR] [--seed N] [--sleep-lesion] [--reply-hold sirh|sham|unsel] [--night-seed M]
    (on the GPU: bash tools/brain_gpu.sh weekly --model 1.5b --shared-sleep)
With --reply-hold, every night's Brain.last_reply_hold_record is written to <out>.reply_hold.json (a list, one entry per
night, with the arm); with the switch off no such file is written and the transcript is unchanged.
With --inner-recollection G (or a JSON object, e.g. the B*-gated blend '{"mode": "blend", "lam": 1.0, "gain": 0.5,
"gate": "bstar"}'), every Brain of the run has Brain(inner_recollection=...) on; each turn's
line also shows the silent draft, and <out>.ir.json keeps the per-turn records (switch off: neither).
The default recall/speech stack (brain.brain.DEFAULT_STACK, on at 1.5B since 2026-12-18) is on unless --stack-off (or a
clashing flag) turns it off; with it on, the turns show the blend's drafts as with --inner-recollection.
"""
from __future__ import annotations

import argparse
import datetime
import inspect
import json
import os
import shutil

from brain.brain import Brain, sleep_defaults, stack_off, stack_record
from brain.cortex import Cortex, resolve_model
from brain.experiments.strict_scorer import correct_answer

SESSION_1 = [
    "Hi! What's your name?",
    "Nice to meet you. I work as a system administrator, mostly Linux servers.",
    "My cat is called Pixel.",
    "It rained all day here, so I stayed inside and fixed a broken backup job.",
    "My sister's name is Marguerite.",
    "I drive a red Volvo.",
    "What is my cat called?",
    "Tell me something you find interesting.",
]
SESSION_2 = [  # after a restart
    "Hi again! Do you remember my name?",
    "What's your name?",
    "What is my cat called?",
    "What is my sister's name?",
    "What car do I drive?",
    "What do I do for work?",
    "Tell me a short story about a fox who gets lost.",
    "How are you feeling today?",
]
KEYS = {"Do you remember my name?": "dan", "What's your name?": "nova", "What is my cat called?": "pixel",
        "What is my sister's name?": "marguerite", "What car do I drive?": "volvo", "What do I do for work?": "admin"}
# The told sentence behind each user fact (None = the brain's own fact: a first-person answer is the right perspective).
TOLD = {"pixel": "My cat is called Pixel.", "marguerite": "My sister's name is Marguerite.", "volvo": "I drive a red Volvo.",
        "admin": "I work as a system administrator, mostly Linux servers.", "dan": None, "nova": None}


def mark_for(turn: str, reply: str):
    """None when the turn is not a keyed question, else True/False with the correct-perspective scorer: the answer word
    as a word, not in the question, not a tautology, not a first-person echo of the told sentence."""
    key = next((v for k, v in KEYS.items() if k in turn), None)
    return None if key is None else correct_answer(reply, key, turn, TOLD[key])


def _session(b: Brain, turns: list, lines: list, tag: str | None = None):
    for t in turns:
        reply, info = b.hear(t)
        if "erm" in info:   # --expression-mode only (switch off: no info["erm"], the line is unchanged)
            ERM.setdefault(tag, []).append({"you": t, **{k: v for k, v in info["erm"].items()}})
        ok = mark_for(t, reply)
        mark = "" if ok is None else (" ✅" if ok else " ❌")
        rec = f" _(recalled: {info['recalled']})_" if info["recalled"] else ""
        # per-turn route record, only when a routing switch acted (switches off: the line is unchanged)
        route = {k: info[k] for k in ("owner_recall", "self_boundary", "boundary", "recollection", "selfmon") if k in info}
        rec += f" _[route: {route}]_" if route else ""
        if "erm" in info:
            g = info["erm"]["g"]
            rec += f" _[g {g:.3f}]_" if g is not None else " _[g -]_"
        if "self_homeostat" in info:   # --self-homeostat only (switch off: no record, the line is unchanged)
            IDH.setdefault(tag, []).append({"you": t, "reply": reply, **info["self_homeostat"]})
        if "inner_recollection" in info:   # --inner-recollection only: the silent pass-1 draft (switch off: unchanged)
            ir = info["inner_recollection"]
            IR.setdefault(tag, []).append({"you": t, "reply": reply, **ir})
            if ir.get("mode") == "blend":   # blend mode: B*, and on a fired turn the draft and the flips
                from brain.blend import note
                rec += note(ir)
            else:
                rec += f" _[draft: {ir['draft']}; g {ir['gain']}{'' if ir['applied'] else ', not applied'}]_"
        lines.append(f"- **you:** {t}\n  **brain:** {reply}{mark}{rec}")
    b.save()


SEED = {}  # --seed N -> {"sleep_seed": N}: the night's replay order (and torch/numpy) per seed; unset = Brain's default
NIGHTS: list = []   # --reply-hold: one entry per night slept in this run (Brain.last_reply_hold_record + the arm); else empty
ERM: dict = {}      # --expression-mode: conversation tag -> per-turn info["erm"] records; written to <out>.erm.json
SHUF: dict = {}     # --expression-shuf-from: conversation tag -> the erm_r gains (an earlier run's <out>.erm.json)
IDH: dict = {}      # --self-homeostat: conversation tag -> per-turn info["self_homeostat"]; <out>.idh.json
IR: dict = {}       # --inner-recollection: conversation tag -> per-turn info["inner_recollection"]; <out>.ir.json


def _kw(tag: str) -> dict:
    """SEED for the Brain of conversation `tag`; with --expression-mode shuf plus that conversation's erm_r gains."""
    if SEED.get("expression_mode") != "shuf":
        return SEED
    return {**SEED, "expression_shuf_from": SHUF.get(tag, [])}


def _note(b: Brain, arm: str) -> Brain:
    """Keep the night record of a Brain that just slept (its restart's night), with the home's tellings / permanent
    replies (the 0-R echo material, read from its hippocampus). Switch off: the record is None and nothing is kept."""
    rec = getattr(b, "last_reply_hold_record", None)
    if rec is not None:
        from brain.experiments.sirh_stage0r import home_material
        tellings, perm, names = home_material(b.hippocampus)
        NIGHTS.append({"arm": arm, "home": b.home, "tellings": tellings, "perm": perm, "names": names, "record": rec})
    return b


def write_nights(out: str):
    """<out>.reply_hold.json, only when a night record was kept (switch on)."""
    if NIGHTS:
        with open(out + ".reply_hold.json", "w") as fh:
            json.dump(NIGHTS, fh, indent=1, default=str)


def _gist_line(home: str, lines: list):
    """Brain(morning_gist): the night's gist into the transcript (nothing when the switch is off or no gist was written)."""
    p = os.path.join(home, "morning_gist.json")
    if SEED.get("morning_gist") and os.path.exists(p):
        with open(p) as fh:
            g = json.load(fh)
        lines.append(f"\n_morning gist (night {g['night']}, {g['tokens']} tokens, {g['episodes_read']}/{g['episodes_total']} "
                     f"episodes read): {g['text']}_\n")


def run(home: str, cortex: Cortex, lesion: bool, lines: list):
    for s, turns in (("session 1", SESSION_1), ("session 2 (after restart)", SESSION_2)):
        # A new Brain object = a restart; memory comes from disk, and a restart is a night: the episodes stored in
        # session 1 are replayed into the cortex's slow synapses when session 2 starts. Both arms live session 1 and
        # sleep identically (same seed, same stored episodes); the lesion is applied AFTER that, only while answering
        # in session 2 (hippocampus off = no recall, no storing). So intact vs lesion differ only by the hippocampus.
        tag = f"{os.path.basename(home)} {s}"
        b = _note(Brain(home, cortex=cortex, **_kw(tag)), tag)
        if s != "session 1":
            _gist_line(home, lines)
        if lesion and s != "session 1":
            b.set_lesions(hippocampus_off=True)
        lines.append(f"\n### {s}\n")
        _session(b, turns, lines, tag)
        del b
        _free()


def _free():
    """Release a finished Brain's GPU memory now. Under the default stack (12-19) a Brain holds a reference cycle
    (its recall chooser keeps a bound method of the Brain), so it is freed only by the cycle collector; opening the
    next arm's Brain before that ran out of VRAM at 1.5B. Behaviour of every Brain is unchanged."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:   # noqa: BLE001
        pass


def run_shared(homes: dict, cortex: Cortex, lines: list, sleep_lesion: bool = False):
    """--shared-sleep (adopt-1.5b plan step 11): session 1 is lived once and the night slept once; the slept home is
    copied for the lesion arm, so both arms start session 2 from the same synapses and hippocampus. Halves the sleep
    cost (one night instead of two) at 1.5B. Session 1 appears once in the transcript."""
    intact, lesion = homes["intact"], homes["lesion"]
    lines.append("\n## session 1 (shared by both arms)\n")
    _session(_note(Brain(intact, cortex=cortex, **_kw("session 1")), "session 1"), SESSION_1, lines, "session 1")
    _free()
    _note(Brain(intact, cortex=cortex, **_kw("shared night")), "shared night").save()      # restart = the one night
    _free()
    _gist_line(intact, lines)
    shutil.copytree(intact, lesion)
    arms = [("intact", intact, False, False), ("lesion: hippocampus off", lesion, True, False)]
    if sleep_lesion:   # --sleep-lesion: also switch off what the night learned (the pretrained synapses speak)
        shutil.copytree(intact, homes["sleep_lesion"])
        arms.append(("lesion: hippocampus off + sleep's synapses off", homes["sleep_lesion"], True, True))
    for name, home, off, cons_off in arms:
        b = _note(Brain(home, cortex=cortex, **_kw(name)), name)       # nothing pending: no second night
        assert b.meta["sleeps"] >= 1 and not b.pending()
        b.set_lesions(hippocampus_off=off, consolidated_off=cons_off)
        lines.append(f"\n## {name}\n\n### session 2 (after restart)\n")
        _session(b, SESSION_2, lines, name)
        del b
        _free()


def main(argv=None, cortex: Cortex | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"brain/eval/transcripts/{datetime.date.today()}.md")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default=None, help="cortex checkpoint path or size tag (default: the 0.1B cortex)")
    ap.add_argument("--shared-sleep", action="store_true", help="sleep once and copy the home for the lesion arm")
    ap.add_argument("--homes", default="brain_data", help="directory for the two arms' brain homes")
    ap.add_argument("--sleep-lesion", action="store_true",
                    help="with --shared-sleep: a third arm with the hippocampus AND the night's synapses off")
    ap.add_argument("--self-completion", action=argparse.BooleanOptionalAction, default=None,
                    help="self episodes store their completion only (Brain(self_completion=...); default ON since "
                         "2026-11-15). --no-self-completion = the flag-off arm. Unset = the Brain default")
    ap.add_argument("--self-key", choices=("exchange", "question"), default=None,
                    help="switch (default OFF = exchange): what the self episodes are keyed by (Brain(self_key=...))")
    ap.add_argument("--key", default=None, help="pattern-completion key (Brain(key=...)); unset = the Brain default (S0)")
    ap.add_argument("--key-bar", default=None, help="bar for a non-S0 key (Brain(key_bar=...)): default | size | slept")
    ap.add_argument("--owner-recall", choices=("on", "boundary"), default=None,
                    help="switch (default OFF): Brain(owner_recall='on'), owner-filtered native recall "
                         "(brain/research/2026-12-08-owner-filtered-recall-prereg.md); 1.5B only")
    ap.add_argument("--recollection-boundary", choices=("plain", "guard", "owner", "selfmon"), default=None,
                    help="switch (default OFF): Brain(recollection_boundary=...); B* recall + the recollection boundary "
                         "(brain/research/2026-12-04-recollection-boundary-confirm-prereg.md; owner: "
                         "2026-12-08-owner-matched-recall-prereg.md; selfmon: "
                         "2026-12-08-selfmon-gate-prereg.md); 1.5B only")
    ap.add_argument("--reply-hold", choices=("sirh", "sham", "unsel"), default=None,
                    help="switch (default OFF): Brain(reply_hold=...), the SIRH reply-position hold in the night "
                         "(brain/research/2026-12-08-blurting-lever-prereg.md); 1.5B only. Unset = byte-identical")
    ap.add_argument("--seed", type=int, default=None, help="sleep seed + torch/numpy seed (default: unset, as before)")
    ap.add_argument("--night-seed", type=int, default=None,
                    help="Brain(sleep_seed=M) for every Brain of the run while torch/numpy stay seeded by --seed (the "
                         "OFF replicate of SIRH Stage 1, fresh skeptic 12-08 change 5: same conversation, another night "
                         "seed). Unset = byte-identical")
    ap.add_argument("--inquiry", default=None, help="novelty gate (Brain(inquiry=...)): auto | none (off, the lesion) | a bar in nats; unset = the Brain default (auto since 11-19)")
    ap.add_argument("--expression-mode", default=None,
                    help="switch (default OFF): Brain(expression_mode=...) erm | erm_r | erm_e | damp:<g> | shuf; the "
                         "transcript shows g per turn and <out>.erm.json keeps the per-turn records")
    ap.add_argument("--expression-shuf-from", default=None,
                    help="with --expression-mode shuf: an earlier erm_r run's <out>.erm.json (per conversation, the "
                         "gains that shuf permutes)")
    ap.add_argument("--inner-recollection", default=None,
                    help="switch (default OFF): Brain(inner_recollection=...), a gain (e.g. 1.0) or a JSON object "
                         "'{\"gain\": 1.0, \"speaker\": \"fresh\"}', or the B*-gated blend mode "
                         "'{\"mode\": \"blend\", \"lam\": 1.0, \"gain\": 0.5, \"gate\": \"bstar\"}'; every Brain of the "
                         "run (both arms, the carried conversation). The transcript shows each turn's draft (blend: B* "
                         "rho, fired, draft, flips) and <out>.ir.json keeps the records. Unset = the Brain default "
                         "(the default stack's blend at 1.5B since 12-18; --stack-off for the pre-flip OFF run)")
    ap.add_argument("--self-homeostat", action="store_true",
                    help="switch (default OFF): Brain(self_homeostat=True), the identity homeostat (round 3 B1-IDH) on every Brain of the run; <out>.idh.json keeps the per-turn records")
    ap.add_argument("--recall-assembly-tie", action="store_true",
                    help="switch (default OFF): Brain(recall_assembly_tie=True) on every Brain of the run (brain/"
                         "assembly_tie.py; needs the default stack's recall choice, else off and noted)")
    ap.add_argument("--reader-path", default=None,
                    help="switch (default OFF): Brain(reader_path=...), a trained reader (dir with cortex_adapters.pt) merged into the frozen "
                         "cortex of every Brain of the run (brain/reader_merge.py); note it in the transcript header")
    ap.add_argument("--carry-state", action="store_true",
                    help="switch (default OFF): Brain(carry_state=True) on every Brain of the run: session 2 (and the night) goes on "
                         "from session 1's working state (_scratch_cs/BARS.md); noted in the transcript header")
    ap.add_argument("--morning-gist", action="store_true",
                    help="switch (default OFF): Brain(morning_gist=True) on every Brain of the run: the night writes a bounded gist, "
                         "session 2 starts from the birth state with it read in (_scratch_mg/BARS.md); the gist is printed in the transcript")
    ap.add_argument("--remind-every-turn", default=None, choices=("natural",),
                    help="switch (default OFF): Brain(remind_every_turn='natural') on every Brain of the run: on every user turn the "
                         "hippocampus's own pick is reinstated as state when the turn's own recall brought nothing (_scratch_rm/BARS.md)")
    ap.add_argument("--dream-nights", default=None, choices=("rebuild", "rebuild_dedup", "rebuild_contrast", "rebuild_mix", "rebuild_mix_mask"),
                    help="switch (default OFF): Brain(dream_nights='rebuild') on every Brain of the run: the night is a dream night "
                         "(brain/dream_nights.py; the adapters rebuilt each night from the dream bank)")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16",
                    help="Cortex precision on cuda (default fp16 = unchanged); fp32 makes a reader merge exact")
    ap.add_argument("--stack-off", action="store_true",
                    help="the default recall/speech stack (brain.brain.DEFAULT_STACK: hwq_led, led gain 0.5, B*-gated "
                         "blend; on at 1.5B since 12-18) explicitly OFF (parts no other flag sets): the pre-flip brain")
    a = ap.parse_args(argv)
    SEED.clear()
    NIGHTS.clear()
    ERM.clear()
    SHUF.clear()
    IR.clear()
    IDH.clear()
    if a.inner_recollection is not None:
        from brain.brain import _check_inner_recollection
        try:
            SEED["inner_recollection"] = _check_inner_recollection(json.loads(a.inner_recollection))
        except (ValueError, json.JSONDecodeError) as e:
            ap.error(f"--inner-recollection: {e}")
        if SEED["inner_recollection"] is None:
            ap.error("--inner-recollection: give a gain or an object; leave the flag out for the OFF run")
    if a.expression_mode is not None:
        SEED["expression_mode"] = a.expression_mode
        if a.expression_mode == "shuf":
            if not a.expression_shuf_from:
                ap.error("--expression-mode shuf needs --expression-shuf-from <erm_r run>.erm.json")
            with open(a.expression_shuf_from) as fh:
                SHUF.update({k: [r["g"] for r in v] for k, v in json.load(fh).items()})
    elif a.expression_shuf_from:
        ap.error("--expression-shuf-from needs --expression-mode shuf")
    if a.seed is not None:
        import numpy as np
        import torch
        SEED["sleep_seed"] = a.seed
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
    if a.night_seed is not None:
        SEED["sleep_seed"] = a.night_seed
    if a.recollection_boundary is not None:
        SEED["recollection_boundary"] = a.recollection_boundary
    if a.owner_recall is not None:
        SEED["owner_recall"] = a.owner_recall
    if a.reply_hold is not None:
        SEED["reply_hold"] = a.reply_hold
    if a.self_completion is not None:
        SEED["self_completion"] = a.self_completion
    if a.key is not None:
        SEED["key"] = a.key
    if a.key_bar is not None:
        SEED["key_bar"] = a.key_bar
    if a.self_key is not None:
        SEED["self_key"] = a.self_key
    if a.inquiry is not None:
        SEED["inquiry"] = {"auto": "auto", "none": None}.get(a.inquiry.lower()) if a.inquiry.lower() in ("auto", "none") \
            else float(a.inquiry)
    if a.recall_assembly_tie:
        SEED["recall_assembly_tie"] = True
    if a.self_homeostat:
        SEED["self_homeostat"] = True
    if a.reader_path is not None:
        SEED["reader_path"] = a.reader_path
    if a.carry_state:
        SEED["carry_state"] = True
    if a.morning_gist:
        SEED["morning_gist"] = True
    if a.remind_every_turn:
        SEED["remind_every_turn"] = a.remind_every_turn
    if a.dream_nights:
        SEED["dream_nights"] = a.dream_nights
    key_note = f"; key {a.key} ({a.key_bar or 'default'} bar)" if a.key else ""
    if a.recall_assembly_tie:
        key_note += "; recall_assembly_tie on"
    if a.stack_off:
        SEED.update(stack_off(SEED))
    ir_note = "" if a.inner_recollection is None else f"; inner recollection {SEED['inner_recollection']}"
    sc_on = inspect.signature(Brain.__init__).parameters["self_completion"].default if a.self_completion is None else a.self_completion
    cortex = cortex or Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    ds = stack_record(SEED, getattr(cortex, "model_name", None))
    if a.reader_path is not None:   # noted only when on (an OFF run's transcript is unchanged)
        from brain.reader_merge import file_sha
        ir_note += f"; reader merged into the cortex ({a.reader_path}, sha256 {file_sha(a.reader_path)[:12]})"
    if ds is not None and ds["on"]:   # noted only when on (an OFF run's transcript is unchanged)
        ir_note += f"; default recall/speech stack ON {ds['values']}"
    if a.carry_state:   # noted only when on
        ir_note += "; carried working state across sessions and the night (carry_state)"
    if a.morning_gist:   # noted only when on
        ir_note += "; morning gist: the night's self-written note read in before session 2 (morning_gist)"
    if a.remind_every_turn:   # noted only when on
        ir_note += f"; every-turn reminding ({a.remind_every_turn}): the hippocampus's own pick reinstated on every turn"
    if a.dream_nights:   # noted only when on
        ir_note += f"; dream nights ({a.dream_nights}): the night's adapters rebuilt from self-dreamed situations"
    lines = [f"# Weekly conversation test, {datetime.date.today()}"]
    if a.model or a.shared_sleep:
        name = getattr(cortex, "model_name", None)
        try:
            cfg = sleep_defaults(name)
        except KeyError:
            cfg = "Brain arguments"
        lines.append(f"\n_cortex: {name}; sleep: {cfg}; device: {a.device};"
                     f" {'one shared night' if a.shared_sleep else 'each arm sleeps'}"
                     f"{'' if a.seed is None else f'; seed {a.seed}'}{'' if a.inquiry is None else f'; inquiry {a.inquiry}'}"
                     f"{'; self episodes store their completion' if sc_on else ''}{'; self episodes keyed by their question' if a.self_key == 'question' else ''}{key_note}"
                     f"{'' if a.reply_hold is None else f'; reply hold {a.reply_hold}'}"
                     f"{'' if a.night_seed is None else f'; night seed {a.night_seed}'}"
                     f"{'' if a.expression_mode is None else f'; expression mode {a.expression_mode}'}"
                     f"{ir_note}_")
    homes = {k: os.path.join(a.homes, f"_weekly_{k}") for k in ("intact", "lesion", "sleep_lesion")}
    for h in homes.values():
        shutil.rmtree(h, ignore_errors=True)
    if a.shared_sleep:
        run_shared(homes, cortex, lines, sleep_lesion=a.sleep_lesion)
    else:
        for name, lesion in (("intact", False), ("lesion: hippocampus off", True)):
            lines.append(f"\n## {name}")
            run(homes["lesion" if lesion else "intact"], cortex, lesion, lines)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    write_nights(a.out)
    if ERM:
        with open(a.out + ".erm.json", "w") as fh:
            json.dump(ERM, fh, indent=1)
    if IR:   # --inner-recollection only: per conversation, every turn's draft, gain, applied and reply
        with open(a.out + ".ir.json", "w") as fh:
            json.dump(IR, fh, indent=1)
    if IDH:   # --self-homeostat only: per conversation, every turn's drift, anchor and gate record
        with open(a.out + ".idh.json", "w") as fh:
            json.dump(IDH, fh, indent=1)
    hits = {k: sum(1 for l in lines if "✅" in l) for k in ("all",)}
    print("\n".join(lines))
    print(f"\nwrote {a.out}; ✅ total {hits['all']}")
    return lines


if __name__ == "__main__":
    main()
