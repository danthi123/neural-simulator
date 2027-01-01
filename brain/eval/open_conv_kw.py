# Capability: Episodic recall
# Record: _scratch_mw/FLIP_PREREG_DRAFT.md section 8 item 2 (open_conv --brain-kw / reader pass-through)
"""open_conv with life_weekly's --brain-kw: a JSON dict of extra Brain(...) arguments for every Brain of the run.

A wrapper, not an edit: brain/eval/open_conv.py is imported at module level by life_weekly, which queued GPU runs load.
Every other argument goes to open_conv.main unchanged; without --brain-kw (or with '{}') open_conv.main runs untouched.
With it, the dict is also written to <out>.brain_kw.json (plus reader_sha256 when a reader is given); the transcript and
rows files keep open_conv's format. The reader engagement record stays <homes>/intact/meta.json reader.sha256.

  python -m brain.eval.open_conv_kw --model 1.5b --device cuda --seed 42 --out <md> \
      --brain-kw '{"reader_path":"brain_data/_tu_reader2_g1l15_s42","dream_nights":null}'
"""
from __future__ import annotations

import argparse
import json
import sys

from brain import reader_merge
from brain.eval import open_conv as oc


def main(argv=None, cortex=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--brain-kw", default=None)
    a, rest = ap.parse_known_args(argv)
    extra = json.loads(a.brain_kw) if a.brain_kw else {}
    if not isinstance(extra, dict):
        ap.error("--brain-kw must be a JSON object")
    if not extra:
        return oc.main(rest, cortex=cortex)
    op = argparse.ArgumentParser(add_help=False)
    op.add_argument("--out")
    out = op.parse_known_args(rest)[0].out
    real = oc.Brain

    def brain_with_extra(home, cortex=None, **kw):
        return real(home, cortex=cortex, **{**kw, **extra})

    oc.Brain = brain_with_extra
    try:
        oc.main(rest, cortex=cortex)
    finally:
        oc.Brain = real
    rec = {"brain_kw": extra}
    if extra.get("reader_path") is not None:
        rec["reader_sha256"] = reader_merge.file_sha(extra["reader_path"])
    with open(out + ".brain_kw.json", "w") as fh:
        json.dump(rec, fh, indent=1)


if __name__ == "__main__":
    main()
