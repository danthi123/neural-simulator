"""Linear LR cooldown matched to the read point (fairness run 4: Hoffmann 2022 / Kaddour 2023: a score read at N tokens
should come from a run whose schedule ENDS at N; our arms use constant lr after warmup, so neither gets a cooldown).

Plugin kw (default OFF):
    cool_end   stream tokens at which the schedule ends (None / absent = off: every code path is byte-identical)
    cool_frac  fraction of cool_end over which every lr is scaled linearly 1 -> 0 (default 0.2)

The scale for the update on stream window k (0-based; the k-th call of the learner's own window counter) is a pure
function of the tokens already learned BEFORE that window, t = k * TOK_PER_WIN:
    s = 1                                      t <= cool_end * (1 - cool_frac)
    s = (cool_end - t) / (cool_frac * cool_end)  in between
    s = 0                                      t >= cool_end
so the last main-stream window before cool_end gets s ~ TOK_PER_WIN / (cool_frac * cool_end) (~0), and anything stepped
AFTER cool_end (the fact-injection forks at the final checkpoint, the TinyStories shift) learns at lr 0: the
uptake/shift columns of a cooled run at or past cool_end are NOT comparable to an uncooled run; read held-out NLL.

One implementation, used by _scratch_gs/plugins/tfm.py (TfmLearner._lr, hence also mixcore.TfmComp and
c4.ReplayTfm's replay steps, which reuse the lr that _lr last set), _scratch_gs/g4/c4.py (e-prop AdamW opt/optB and
the gate Adam, through CoolMix) and _scratch_gs/ctrl/tfm_replay.py (passes the kw to the transformer).
"""
TOK_PER_WIN = 64 * 64          # growth_yardstick B_STREAMS * T_WIN (asserted in the test)


def from_kw(kw):
    """-> (cool_end, cool_frac) if the cooldown is on, else None."""
    end = kw.get("cool_end")
    if end is None:
        return None
    frac = float(kw.get("cool_frac", 0.2))
    assert float(end) > 0 and 0.0 < frac <= 1.0, (end, frac)
    return float(end), frac


def scale(cfg, k):
    """lr multiplier for the update on window k (0-based); cfg from from_kw (None -> 1.0)."""
    if cfg is None:
        return 1.0
    end, frac = cfg
    t = k * TOK_PER_WIN
    start = end * (1.0 - frac)
    if t <= start:
        return 1.0
    if t >= end:
        return 0.0
    return (end - t) / (end - start)


def set_lr(opt, base, s):
    """Set every param_group lr of a torch optimizer to base * s (base = the constant lr the arm was built with)."""
    for g in opt.param_groups:
        g["lr"] = base * s


def tag(cfg):
    """name suffix for a cooled arm (leaderboard key), '' when off."""
    return "" if cfg is None else "_cool%gM_f%g" % (cfg[0] / 1e6, cfg[1])
