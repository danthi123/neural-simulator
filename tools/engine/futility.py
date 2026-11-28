"""Shared helpers for the spec modules' optional `futility(partial, pick, ctx, all_seeds)` (tools/engine/core.py).

A futility function may return a fail word only when the FINAL verdict is that word whatever the missing seeds return
(the engine concludes "<word>-EARLY"), or NOT-GO-EARLY only when no completion of the missing seeds can yield a pass
word (the engine concludes NOT-GO-EARLY itself; which fail word is left undecided). These helpers hold no rule of any harness: they read
the scored seeds the way the harness's own `score` CLI reads units (same file pattern, same unit filter, same record
shape, the harness's own instrument check against the pick), and refuse to answer (None) whenever that CLI would refuse
the scored units, because a refusal is an ERROR of the run, not a value of the rule.

The domain of "whatever the missing seeds return" is every result value a missing seed's units can carry (any number,
NaN, any engagement record) under the same instrument: units the harness's `score` accepts beside the scored ones (same
model, commit, prompts, config and pick; one unit per arm and seed; each seed's job writing only its own seed's units).
A missing seed whose units the harness refuses makes the run an ERROR, which no futility word claims to predict.
"""
import fnmatch

UNDEFINED_RULE = ("an UNDEFINED exit of the registered verdict that fires if ANY seed has it, every earlier exit being "
                  "UNDEFINED too: a missing seed can add reasons, never another word")


def scored_recs(T, partial, pick, all_seeds, tag="six", rec_of=None, one=()):
    """(recs {arm: {seed: rec}} on the scored seeds, scored seeds, missing seeds), or None (futility must not fire).

    T: the harness module (SEEDS, ARMS, check_units, _one). partial: {seed: bundle} of the finished six-seed jobs (the
    bundle's "units" are {file name: unit}, as tools/engine/bundle.py writes them). pick: the engine pick, whose
    "harness_pick" is the harness's pick.json. rec_of(unit): the record the harness's `score` builds from a unit
    (default: result + engagement). one: extra unit keys `score` requires to be single-valued (e.g. last_layer).
    None when: the spec's seeds are not the harness's SEEDS; a finished seed lacks a unit of some arm; or the scored
    units fail the harness's own instrument check (check_units against the pick, plus `one`)."""
    if sorted(all_seeds) != sorted(T.SEEDS) or not partial:
        return None
    rec_of = rec_of or (lambda u: {**dict(u["result"]), "engagement": u.get("engagement") or {}})
    units = []
    for s in sorted(partial):
        b = partial[s]
        for f, u in sorted(((b or {}).get("units") or {}).items()):
            if (fnmatch.fnmatch(f, f"{tag}_s*_*.json") and isinstance(u, dict) and u.get("seed") in T.SEEDS
                    and u.get("tag") == tag and u.get("arm") in T.ARMS):
                units.append(u)
    recs = {}
    for u in units:
        recs.setdefault(u["arm"], {})[u["seed"]] = rec_of(u)
    scored = sorted(partial)
    if any(s not in recs.get(arm, {}) for arm in T.ARMS for s in scored):
        return None
    if any(u["seed"] not in scored for u in units):          # a unit of an unscored seed: not this function's domain
        return None
    try:
        T.check_units(units, (pick or {}).get("harness_pick"))
        for k in one:
            T._one(units, k, "futility")
    except (SystemExit, KeyError, TypeError):
        return None
    missing = [s for s in T.SEEDS if s not in scored]
    return {arm: {s: by[s] for s in scored} for arm, by in recs.items()}, scored, missing


NOT_GO = "NOT-GO-EARLY"
NOT_GO_RULE = ("every pass word of the registered verdict needs each of these per-seed count clauses; a scored seed's "
               "outcome on such a clause is a comparison of its own finite values, fixed whatever any other seed returns, "
               "so with more failing scored seeds than the clause can spare no completion of the missing seeds reaches "
               "its bar (pooled and mean clauses are never used: they are unbounded in the missing values)")


def lost(recs, seeds, ok):
    """The scored seeds on which the per-seed predicate ok(recs, s) fails (a seed that fails it counts against a clause
    needing >= k of the six)."""
    return [s for s in seeds if not ok(recs, s)]


def not_go(clauses, n_seeds, scored, missing):
    """NOT-GO-EARLY when some count clause every pass word needs is out of reach, else None.
    clauses: [(name, need, failing scored seeds)], `need` of the n_seeds seeds must pass the clause's per-seed test.
    Out of reach: more failing scored seeds than n_seeds - need (the missing seeds can at best all pass it)."""
    why = [f"{name}: needs >= {need} of {n_seeds} seeds, already fails on {len(bad)} scored seeds {list(bad)} (at most "
           f"{n_seeds - need} may fail)" for name, need, bad in clauses if len(bad) > n_seeds - need]
    return early(NOT_GO, why, scored, missing, NOT_GO_RULE) if why else None


def nonfinite(T, recs, seeds, arms, keys, norm_arm=None):
    """The harness's step-1 UNDEFINED reasons on `seeds`: a key of an arm non-finite, or norm_arm's adapter_norm."""
    why = [f"{arm} s{s} {k} non-finite" for arm in arms for s in seeds for k in keys if not T._finite(recs[arm][s].get(k))]
    if norm_arm:
        why += [f"{norm_arm} s{s} adapter_norm non-finite" for s in seeds
                if not T._finite(recs[norm_arm][s].get("adapter_norm"))]
    return why


def early(word, why, scored, missing, rule):
    """The futility answer: the word, and a summary naming the scored seeds and why no missing value can change it."""
    return {"verdict": word, "why": list(why), "seeds_scored": list(scored), "seeds_missing": list(missing), "rule": rule,
            "summary": f"{word} fixed by scored seeds {list(scored)}: {'; '.join(why[:6])}{' ...' if len(why) > 6 else ''}"
                       f" | why no value of seeds {list(missing)} can change it: {rule}"}
