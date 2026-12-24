"""Hippocampus: one-shot episodic memory stored as the change an experience made to cortical fast memory.

Recall is pattern completion from the current cue (the cue's own cortical trace), centred against the average stored
trace (feedforward inhibition), and the winner is reinstated INTO the cortex state; stored text is kept only for
inspection and is never put back into the conversation. Strength grows with use and salience and decays with time
(power law), so often-used memories become near-permanent while rarely used detail fades.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from brain import clock


@dataclass
class Episode:
    text: str                      # for inspection only; never fed back to the cortex
    delta: list                    # per-layer matrix-memory deltas (fp16), None for token-shift slots
    key: torch.Tensor              # pattern-completion key (layer-0 associative delta)
    strength: float = 1.0
    created: float = field(default_factory=lambda: clock.now())
    last_used: float = field(default_factory=lambda: clock.now())
    uses: int = 0
    permanent: bool = False        # identity-level memories (own name, friends' names)
    source: str = "other"          # source tag: "self" = the episode holds the brain's own words (lived reply)
    # Silent (declared scaffold, SCAFFOLDS.md; default False = unchanged): the night's replay skips it (Brain._night_episodes);
    # key and delta stay stored and recall still sees it. brain/research/2026-12-09-silent-replay-step0-prereg.md.
    silent: bool = False


class Hippocampus:
    # Decay: effective strength = strength * (1 + age_days / TAU) ** -DECAY; recall adds USE_BOOST (spaced use counts).
    TAU_DAYS, DECAY, USE_BOOST = 1.0, 0.5, 0.5
    FAMILIARITY = 0.12             # minimum centred similarity for a cued recall (a question) to fire
    FAMILIARITY_SPONTANEOUS = 0.45  # a plain statement must be much more familiar to pull a memory back unasked
    MARGIN = 0.02                  # winner must beat the runner-up by this much
    GAIN = 4.0  # reinstatement gain (grid 11-02: 4.5 recalls 8/8 on fresh facts; identity Q/A traces loop above ~4.5)
    # M-use (switch, default OFF = None: recall and the use update are the code below, verbatim). "raw_win": a fetch
    # raises the episode's strength only if the RAW similarity (no strength weight) names the same winner and beats the
    # raw runner-up by MARGIN_USE; otherwise it is a weak retrieval (reinstated, not rewarded, decay clock not reset).
    # brain/research/2026-11-19-life-muse-mscale-prereg.md section 1.
    USE_GATE = None
    MARGIN_USE = 0.02              # host constant (SCAFFOLDS.md), the same value as MARGIN, applied to the raw sims
    FREEZE_USE = False             # instrument: no fetch updates any episode (probe copies only); last_fetch is logged
    # R-raw (switch, default OFF = False: the competition below is verbatim). True: the winner is the episode with the
    # highest RAW similarity (strength never makes a winner); strength still sets whether it fires (sims * tanh(eff) must
    # clear the bar) and the margin is taken on the raw sims. Use boost, decay and replay are unchanged.
    # brain/research/2026-11-20-hub-rank-raw-prereg.md.
    RANK_ON_RAW = False
    # Recall choice (switch, default OFF = None: recall is the code below, verbatim). Brain(recall_choice=...) sets a
    # brain.recall_choice.HwqChooser here: on a question cue ('?' ending) WHILE the chooser is active (Brain.hear sets it
    # active around its own recall only: the night's dream-question recall and any other caller get the code below),
    # its choice replaces the competition below; it returns None to let this recall run (rule-D abstention in mode
    # 'hwq', no candidate). brain/recall_choice.py.
    choice = None

    def __init__(self):
        self.episodes: list[Episode] = []
        self.enabled = True
        self.last_fetch = None         # gated / frozen recall only: the last competition's record (dict), else None
        self.last_gate = None          # surprise-gated store only: the last write's gate record (dict), else None
        self.last_supersede = None     # supersede store only: the last write's supersession record (dict), else None
        self.last_encode_over = None   # comparator write only: the last write's record (dict), else None
        self.last_corefer = None       # corefer store only: the last write's co-reference record (dict), else None

    def store(self, cortex, base, text: str, speaker: str = "User", salience: float = 1.0, permanent: bool = False,
              key_text: str | None = None, contrast: float = 0.0, contrast_speaker: str = "Assistant",
              completion_of: str | None = None, surprise_gate: tuple | None = None, supersede: tuple | None = None,
              corefer: tuple | None = None, encode_over: tuple | None = None):
        """key_text (default None = text): what the pattern-completion key is read from. The reinstated content (delta)
        is always read from text; a lived episode is indexed by what was heard and holds the whole exchange.
        contrast (default 0 = off): the stored content becomes d + contrast * (d - d_self), d_self = the change from
        reading the same text as contrast_speaker's own words (speaker contrast,
        brain/research/2026-11-14-speaker-contrast-2-1.5b.md). The key is read before the contrast, so routing is
        unchanged.
        completion_of (default None = off): the cue part of a question/answer text. The stored content becomes the
        completion only, d(text) - d(completion_of), rescaled to the norm of d(text): recall returns what the answer
        added after the cue, since the live input already holds the cue (results/2026-11-15-own-name-day1-probe-1.5b.md:
        the full self episode replays its own question at higher gain). Key and routing read the full change.
        surprise_gate (default None = off, the code below verbatim): ("pow", p) or ("top", q); the stored change (and
        the key read from it) is the surprise-gated write of surprise_gated_delta (EXPLORE explore_surprise_gate_01b).
        supersede (default None = off, the code below verbatim): (sim_bar, demote), mismatch-triggered supersession at
        write (L1, brain/research/2026-12-17-reset-explore-week1-plan.md; declared scaffold, SCAFFOLDS.md). Before the
        new episode is appended, its stored all-layer change is compared with every stored episode by the S_all
        similarity (hippocampus_keys.delta_cosines, the routing key's own centred cosine; no new definition). Every
        stored episode that is not permanent, not silent and not the brain's own words (source "self") with cosine
        >= sim_bar is superseded: silent=True (the night's replay skips it) and strength *= demote (recall favours the
        new telling). The new episode records them in ep.supersedes ([{"idx", "cos", "text"}]); the write's record is
        in last_supersede. A permanent new episode supersedes nothing.
        encode_over (default None = off, the code below verbatim): (delta_j, gain), the CA1 comparator write (r2_hip1,
        declared scaffold, SCAFFOLDS.md). The text is read from base + gain * delta_j (the reactivated neighbour
        reinstated, Cortex.add_delta, the recall reinstatement) and the stored change is matrix_delta against THAT base,
        rescaled to the norm of the plain change: the cortex's own delta rule leaves unwritten what the neighbour already
        lets it predict. Key and ep.route_delta come from the plain change (routing unchanged). last_encode_over = record.
        corefer (default None = off, the code below verbatim): (z0, q, boost, demote), co-reference supersession at write
        (r1_math2, declared scaffold, SCAFFOLDS.md; corefer_links below). The telling (the text before any
        "\n\nAssistant: " reply) is read token by token from base; a token that is a content token of the telling and
        that exactly ONE stored episode owns through layer-0 synaptic co-activation links the new episode to it: the old
        episode is made silent and its strength *= demote, the new episode's strength *= boost (the oracle REPLAY arm),
        ep.supersedes = [{"idx", "token", "z"}]. The write's record is in last_corefer. Not with supersede."""
        _, st = cortex.read(f"{speaker}: {text}\n\n", base)
        delta = cortex.matrix_delta(st, base)
        if surprise_gate is not None:
            delta, self.last_gate = surprise_gated_delta(cortex, base, f"{speaker}: {text}\n\n", *surprise_gate)
        if key_text is not None and key_text != text:
            _, kst = cortex.read(f"{speaker}: {key_text}\n\n", base)
            key = cortex.key_of(cortex.matrix_delta(kst, base)).cpu()
        else:
            key = cortex.key_of(delta).cpu()
        plain = None
        plain_eo = None
        if encode_over is not None:
            plain_eo = [d.half().cpu() if d is not None else None for d in delta]   # routing reads the plain change
            base_j = cortex.add_delta(base, encode_over[0], encode_over[1])
            _, st_j = cortex.read(f"{speaker}: {text}\n\n", base_j)
            dj = cortex.matrix_delta(st_j, base_j)
            n_pl = torch.sqrt(sum((d.float() ** 2).sum() for d in delta if d is not None))
            n_j = torch.sqrt(sum((d.float() ** 2).sum() for d in dj if d is not None)).clamp_min(1e-8)
            delta = [None if d is None else d.float() * (n_pl / n_j) for d in dj]
            self.last_encode_over = {"norm_ratio": float(n_j / n_pl.clamp_min(1e-8))}
        if completion_of is not None:
            plain = [d.half().cpu() if d is not None else None for d in delta]   # kept for keys read from deltas
            _, qst = cortex.read(f"{speaker}: {completion_of}\n\n", base)
            dq = cortex.matrix_delta(qst, base)
            comp = [None if d is None else d.float() - q.float() for d, q in zip(delta, dq)]
            n_full = torch.sqrt(sum((d.float() ** 2).sum() for d in delta if d is not None))
            n_comp = torch.sqrt(sum((d ** 2).sum() for d in comp if d is not None)).clamp_min(1e-8)
            delta = [None if d is None else d * (n_full / n_comp) for d in comp]
        if contrast:
            plain = [d.half().cpu() if d is not None else None for d in delta]   # kept for keys read from deltas
            _, sst = cortex.read(f"{contrast_speaker}: {text}\n\n", base)
            dself = cortex.matrix_delta(sst, base)
            delta = [None if d is None else d.float() + contrast * (d.float() - v.float()) for d, v in zip(delta, dself)]
        # Episodes are kept on the CPU (host RAM / disk), not on the cortex's device: 6.5 MiB each at 1.5B
        # (adopt-1.5b plan step 5). Reinstatement moves the delta to the state's device (Cortex.add_delta).
        ep = Episode(text=f"{speaker}: {text}", delta=[d.half().cpu() if d is not None else None for d in delta],
                     key=key, strength=salience, permanent=permanent)
        if plain_eo is not None:
            ep.route_delta = plain_eo
        elif plain is not None:
            ep.route_delta = plain   # routing (S_all) reads the plain change; reinstatement uses the contrasted one
        if supersede is not None:
            self._supersede(ep, supersede)
        if corefer is not None:
            self._corefer(cortex, base, ep, text, speaker, corefer)
        self.episodes.append(ep)
        return ep

    def _supersede(self, ep: Episode, supersede):
        """L1 supersession (see store): mark the stored episodes the new telling `ep` supersedes. Host constants
        sim_bar and demote (SCAFFOLDS.md); the comparison is the brain's own all-layer change, read at encoding."""
        bar, demote = float(supersede[0]), float(supersede[1])
        rec = {"text": ep.text[:120], "bar": bar, "demote": demote, "n_candidates": 0, "max_cos": None,
               "max_idx": None, "superseded": []}
        cand = [] if ep.permanent else [j for j, e in enumerate(self.episodes)
                                        if not e.permanent and not e.silent and e.source != "self"]
        if cand:
            from brain.hippocampus_keys import delta_cosines   # lazy: hippocampus_keys imports this module
            q = getattr(ep, "route_delta", None) or ep.delta
            layers = [i // 3 for i, d in enumerate(q) if i % 3 == 1 and d is not None]
            sims = delta_cosines(q, self.episodes, layers)
            jmax = max(cand, key=lambda j: float(sims[j]))
            rec.update(n_candidates=len(cand), max_cos=round(float(sims[jmax]), 6), max_idx=jmax)
            for j in cand:
                c = float(sims[j])
                if c >= bar:
                    old = self.episodes[j]
                    old.silent = True
                    old.strength *= demote
                    rec["superseded"].append({"idx": j, "cos": round(c, 6), "text": old.text[:120]})
        ep.supersedes = list(rec["superseded"])
        self.last_supersede = rec

    def _corefer(self, cortex, base, ep: Episode, text: str, speaker: str, corefer):
        """r1_math2 (see store): link the new episode `ep` to the stored episodes its telling co-refers to."""
        z0, q, boost, demote = (float(x) for x in corefer)
        telling = text.partition("\n\nAssistant: ")[0]
        if ep.permanent:   # a permanent new episode supersedes nothing
            self.last_corefer = {"text": ep.text[:120], "skipped": "permanent", "links": []}
            ep.supersedes = []
            return
        links, rec = corefer_links(cortex, base, f"{speaker}: {telling}\n\n", self.episodes, z0, q)
        rec["text"] = ep.text[:120]
        for lk in links:
            old = self.episodes[lk["idx"]]
            old.silent = True
            old.strength *= demote
            lk["text"] = old.text[:120]
        if links:
            ep.strength *= boost
        ep.supersedes = [{k: lk[k] for k in ("idx", "token", "z")} for lk in links]
        rec["links"] = links
        self.last_corefer = rec

    def effective_strength(self, ep: Episode, now: float | None = None) -> float:
        if ep.permanent:
            return max(ep.strength, 3.0)
        age_days = ((now or clock.now()) - ep.last_used) / 86400.0
        return ep.strength * (1.0 + age_days / self.TAU_DAYS) ** (-self.DECAY)

    def familiarity(self, cortex, base, cue_text: str, speaker: str = "User", exclude=()) -> float:
        """How familiar the cue is against every stored episode (the best recall score), with no side effects: the
        "have I been told about this" read-out, separate from recollection itself. 0.0 when nothing is stored.
        `exclude`: episode indices left out of the read-out (e.g. a taught self-belief, which is not about a topic)."""
        _, score = self.best(cortex, base, cue_text, speaker, exclude)
        return score

    def best(self, cortex, base, cue_text: str, speaker: str = "User", exclude=()):
        """The best-scoring episode for a cue and its score, with no bar, no margin and no side effects (forced top-1).
        Returns (None, 0.0) when nothing is stored or every episode is excluded."""
        keep = [i for i in range(len(self.episodes)) if i not in set(exclude)]
        if not self.enabled or not keep:
            return None, 0.0
        score = self.scores(cortex, base, cue_text, speaker)[keep]
        j = int(score.argmax())
        return self.episodes[keep[j]], float(score[j])

    def recall(self, cortex, base, cue_text: str, speaker: str = "User", question: bool = True, exclude=(), asks=None):
        """Pattern completion from a cue. Returns (episode, similarity) or (None, best_similarity).
        exclude: episode indices that ordinary pattern completion never returns (an episode only a gate reinstates).
        asks: None = the HWQ choice gate fires on a trailing '?' (unchanged); a bool = the caller's act read (Brain act_read)."""
        if not self.enabled or not self.episodes:
            return None, 0.0
        if self.choice is not None and self.choice.active and (cue_text.strip().endswith("?") if asks is None else asks):
            got = self.choice.recall(self, cortex, base, cue_text, speaker, exclude, question)
            if got is not None:
                return got
        now = clock.now()
        if self.USE_GATE is None and not self.FREEZE_USE and not self.RANK_ON_RAW:
            return self._recall_plain(cortex, base, cue_text, speaker, question, exclude, now)
        sims = self.similarities(cortex, base, cue_text, speaker)
        w = torch.tensor([math.tanh(self.effective_strength(e, now)) for e in self.episodes])
        score = sims * w
        if exclude:
            sims, score = sims.clone(), score.clone()
            for i in exclude:
                if 0 <= i < len(score):
                    sims[i] = score[i] = -1e9
            if all(0 <= i < len(score) for i in exclude) and len(exclude) >= len(score):
                self.last_fetch = None
                return None, 0.0
        return self._compete(score, question, now, sims=sims)

    def _recall_plain(self, cortex, base, cue_text, speaker, question, exclude, now):
        score = self.scores(cortex, base, cue_text, speaker, now)
        if exclude:
            score = score.clone()
            for i in exclude:
                if 0 <= i < len(score):
                    score[i] = -1e9
            if all(0 <= i < len(score) for i in exclude) and len(exclude) >= len(score):
                return None, 0.0
        return self._compete(score, question, now)

    def similarities(self, cortex, base, cue_text: str, speaker: str = "User"):
        """Centred cosine of the cue's key against every stored key (one value per episode)."""
        _, st = cortex.read(f"{speaker}: {cue_text}\n\n", base)
        keys = torch.stack([e.key for e in self.episodes])
        q = cortex.key_of(cortex.matrix_delta(st, base)).to(keys.device)
        if len(self.episodes) > 1:
            mu = keys.mean(0)
            keys, q = keys - mu, q - mu
        keys = keys / keys.norm(dim=1, keepdim=True).clamp_min(1e-8)
        q = q / q.norm().clamp_min(1e-8)
        return keys @ q

    def scores(self, cortex, base, cue_text: str, speaker: str = "User", now: float | None = None):
        """Strength-weighted similarities: what recall competes on. Does not change any episode."""
        sims = self.similarities(cortex, base, cue_text, speaker)
        # weaker memories are harder to bring back: weight similarity by a saturating function of strength
        now = now or clock.now()
        w = torch.tensor([math.tanh(self.effective_strength(e, now)) for e in self.episodes])
        return sims * w

    def _compete(self, score, question: bool, now: float, sims=None):
        """sims (default None = the plain path): the raw similarities, so the gated path can log last_fetch and apply
        the M-use / FREEZE_USE rules. With sims None this is the original competition, unchanged."""
        order = torch.argsort(score, descending=True)
        best = int(order[0])
        runner = float(score[order[1]]) if len(order) > 1 else -1.0
        bar = self.FAMILIARITY if question else self.FAMILIARITY_SPONTANEOUS
        fetch = not (float(score[best]) < bar or float(score[best]) - runner < self.MARGIN)
        weighted_best = best
        if sims is not None and self.RANK_ON_RAW:
            r_order = torch.argsort(sims, descending=True)
            best = int(r_order[0])
            r_runner = float(sims[r_order[1]]) if len(r_order) > 1 else -1.0
            weighted_fetch = fetch
            fetch = not (float(score[best]) < bar or float(sims[best]) - r_runner < self.MARGIN)
        if sims is None:
            if not fetch:
                return None, float(score[best])
            ep = self.episodes[best]
            ep.uses += 1
            ep.strength += self.USE_BOOST
            ep.last_used = now
            return ep, float(score[best])
        raw_best = int(torch.argmax(sims))
        others = [float(sims[j]) for j in range(len(sims)) if j != best and float(sims[j]) > -1e8]
        margin_raw = float(sims[best]) - (max(others) if others else -1.0)   # the fetched episode's raw margin
        confirmed = fetch and raw_best == best and margin_raw >= self.MARGIN_USE
        self.last_fetch = {"idx": best if fetch else None, "sim_raw": float(sims[best]), "margin_raw": margin_raw,
                           "margin_w": float(score[best]) - runner, "raw_winner": raw_best,
                           "weighted_only_winner": raw_best != best, "confirmed": confirmed}
        if self.RANK_ON_RAW:
            self.last_fetch.update(weighted_winner=weighted_best, weighted_would_fire=weighted_fetch,
                                   weighted_only_winner=raw_best != weighted_best)
        if not fetch:
            return None, float(score[best])
        ep = self.episodes[best]
        if (self.USE_GATE is None or confirmed) and not self.FREEZE_USE:
            ep.uses += 1
            ep.strength += self.USE_BOOST
            ep.last_used = now
        return ep, float(score[best])

    def reinstate(self, cortex, state, ep: Episode):
        # Strength sets how easily a memory comes back (recall), not how hard it is reinstated.
        return cortex.add_delta(state, ep.delta, self.GAIN)

    def nbytes(self) -> dict:
        """Memory accounting: bytes the stored episodes hold, by device ({"cpu": ..., "cuda:0": ...})."""
        out: dict = {}
        for ep in self.episodes:
            for t in (*ep.delta, ep.key, *(getattr(ep, "activity", None) or [])):
                if isinstance(t, torch.Tensor):
                    out[str(t.device)] = out.get(str(t.device), 0) + t.numel() * t.element_size()
        return out


GATE_MODES = ("pow", "top")


def surprise_gated_delta(cortex, base, text: str, mode: str, x: float):
    """The surprise-gated hippocampal write of `text` read from `base` (EXPLORE explore_surprise_gate_01b).
    The cortex reads the text one token at a time; token t's write is the change it makes to matrix memory,
    dS_t = S_t - S_{t-1} (so sum_t dS_t = the plain delta), and its surprise s_t = -log p(x_t | x_<t, base) is the
    cortex's own prediction error at it (s_0, which no in-text context predicts, = the mean of the rest). Weights:
    "pow": w_t = s_t^x / mean(s^x); "top": w_t = 1 on the ceil(x * T) most surprising tokens, 0 elsewhere, / mean.
    Write = sum_t w_t dS_t, rescaled to the plain delta's norm (the gate changes WHAT is written, not how much).
    Uniform weights (pow, x = 0) give the plain delta up to float rounding. Returns (delta list, record)."""
    import copy
    if mode not in GATE_MODES or not (isinstance(x, (int, float)) and math.isfinite(x) and x >= 0) or \
            (mode == "top" and not 0 < x <= 1):
        raise SystemExit(f"surprise gate: mode in {GATE_MODES}, pow x >= 0, top x in (0, 1]; got {mode!r}, {x}")
    ids = cortex.pipe.encode(text)
    slots = [i for i in range(len(base)) if i % 3 == 1]
    st = copy.deepcopy(base)
    prev = {i: st[i].float().clone() for i in slots}
    incs, nll, logits = [], [], None
    with torch.no_grad():
        for tok in ids:
            if logits is not None:
                nll.append(-float(torch.log_softmax(logits.float().reshape(-1, logits.shape[-1])[-1], -1)[tok]))
            logits, st = cortex.forward([tok], st)
            cur = {i: st[i].float().clone() for i in slots}
            incs.append({i: cur[i] - prev[i] for i in slots})
            prev = cur
    s = torch.tensor([sum(nll) / len(nll) if nll else 1.0] + nll)
    if mode == "pow":
        w = s.clamp_min(0) ** x
    else:
        k = max(1, math.ceil(x * len(s)))
        w = torch.zeros_like(s)
        w[torch.topk(s, k).indices] = 1.0
    w = torch.ones_like(s) if float(w.mean()) <= 0 else w / w.mean()
    full = {i: sum(d[i] for d in incs) for i in slots}
    gated = {i: sum(float(wt) * d[i] for wt, d in zip(w, incs)) for i in slots}
    n_full = math.sqrt(sum(float((v ** 2).sum()) for v in full.values()))
    n_g = max(math.sqrt(sum(float((v ** 2).sum()) for v in gated.values())), 1e-12)
    out = [gated[i] * (n_full / n_g) if i in slots else None for i in range(len(base))]
    top = torch.topk(w, min(3, len(w))).indices.tolist()
    rec = {"mode": mode, "x": x, "tokens": len(ids), "surprise_mean": float(s.mean()),
           "weight_max": float(w.max()), "top_tokens": [cortex.pipe.decode([ids[j]]) for j in top]}
    return out, rec


def corefer_links(cortex, base, text: str, episodes: list, z0: float, q: float):
    """Co-reference detector (r1_math2). Reads `text` from `base` one token at a time (as surprise_gated_delta) and keeps,
    per token t, the layer-0 matrix-memory increment dS_t0 (layer 0's k, v are near token identity) and the cortex's own
    surprise s_t = -log p(x_t | x_<t). Token t is a co-reference of stored episode j iff all three hold:
      (i) content: s_t >= the q-quantile of this telling's own surprise (token 0, which no context predicts, is not content);
      (ii) specific: c_tj = cos_F(dS_t0, D_j0) (D_j0 = the episode's stored layer-0 change) has a robust z (median / MAD
           over the candidate episodes) >= z0;
      (iii) unique owner: the runner-up episode's z for that token is < z0.
    Candidates = stored episodes that are not permanent, not silent, not the brain's own words (source "self"), as L1.
    No text is matched: only the brain's own synaptic change and prediction error. -> (links, record); links = one
    {"idx", "token", "z", "z2"} per linked episode (its best token); fewer than 3 candidates -> no link (no spread)."""
    ids = cortex.pipe.encode(text)
    cand = [j for j, e in enumerate(episodes) if not e.permanent and not e.silent and e.source != "self"
            and len(e.delta) > 1 and e.delta[1] is not None]
    rec = {"tokens": len(ids), "n_cand": len(cand), "n_content": 0, "thr": None, "links": [], "cands": []}
    if len(cand) < 3 or len(ids) < 2:
        return [], rec
    D = F.normalize(torch.stack([episodes[j].delta[1].flatten().float().cpu() for j in cand]), dim=1)
    import copy
    st = copy.deepcopy(base)
    prev = st[1].float().clone()
    nll, incs, logits = [], [], None
    with torch.no_grad():
        for tok in ids:
            if logits is not None:
                nll.append(-float(torch.log_softmax(logits.float().reshape(-1, logits.shape[-1])[-1], -1)[tok]))
            logits, st = cortex.forward([tok], st)
            cur = st[1].float().clone()
            incs.append((cur - prev).flatten().cpu())
            prev = cur
    s = torch.tensor([float("-inf")] + nll)   # token 0 is never content
    thr = float(torch.quantile(s[1:], q))
    rec.update(n_content=int((s >= thr).sum()), thr=thr)
    best = {}
    for t in range(1, len(ids)):
        if float(s[t]) < thr:
            continue
        dS = incs[t]
        if float(dS.norm()) <= 1e-12:
            continue
        c = D @ F.normalize(dS, dim=0)
        med = c.median()
        mad = (c - med).abs().median()
        z = (c - med) / (1.4826 * mad + 1e-6)
        top = torch.topk(z, 2)
        z1, z2 = float(top.values[0]), float(top.values[1])
        k = int(top.indices[0])
        if z1 >= z0:
            rec["cands"].append({"t": t, "tok": cortex.pipe.decode([ids[t]]), "s": round(float(s[t]), 3),
                                 "idx": cand[k], "c": round(float(c[k]), 4), "z": round(z1, 3), "z2": round(z2, 3),
                                 "unique": z2 < z0})
        if z1 >= z0 and z2 < z0:
            j = cand[k]
            if j not in best or z1 > best[j]["z"]:
                best[j] = {"idx": j, "token": cortex.pipe.decode([ids[t]]), "z": round(z1, 4), "z2": round(z2, 4)}
    return sorted(best.values(), key=lambda d: d["idx"]), rec


def episode_bytes_for(n_layers: int, n_head: int, head_size: int, key_layers: int = 1) -> int:
    """Bytes one default episode holds for a cortex of this shape: fp16 matrix-memory deltas of every layer plus the
    fp32 key (the layer-0 associative delta). 0.1B 1.3 MiB, 0.4B 3.3 MiB, 1.5B 6.5 MiB (adopt-1.5b plan table)."""
    per_layer = n_head * head_size * head_size
    return n_layers * per_layer * 2 + key_layers * per_layer * 4
