"""SEQ-k (Brain(recall_seq_k), r2_math1): boundary-sequenced multi-trace reinstatement.

The recalled lived episode and its k-1 best-scoring OTHER lived competitors (the pooled layer-8 scores HWQ's decide()
already computes) are reinstated one after another in stored order (creation, newest last): active = state, then for
each member active = Hippocampus.reinstate(active, member), and between members ONLY the frozen birth cortex (slept
adapters off, the raw pretrained forward) reads the turn separator "\n\n", one token. The cortex's own delta rule (its
end-of-turn write) then composes the traces: the shared end-of-turn component is rewritten at the boundary instead of
summed k times. Nothing is stored; no text exists in the host; which fact answers, or whether to decline, is left to the
cortex reading the question. k=1 (a single member) is exactly Hippocampus.reinstate."""
import torch

SEP = "\n\n"


def members(episodes: list, ep, ranked: list, k: int) -> list:
    """Indices (into `episodes`, ascending = stored order) of the recalled episode plus the k-1 best-ranked other
    lived (not permanent) candidates. `ranked` = candidate indices by pooled score, best first."""
    me = next(i for i, e in enumerate(episodes) if e is ep)
    out = [me]
    for i in ranked:
        if len(out) >= k:
            break
        if i != me and not episodes[i].permanent:
            out.append(i)
    return sorted(out)


def compose(raw_cortex, hippocampus, state, eps: list, sep: str = SEP):
    """The reinstated state of `eps` (already in stored order), from `state`. Never mutates `state`."""
    active = state
    for n, e in enumerate(eps):
        if n:   # a turn boundary between members: the birth cortex reads the separator (adapters off, no grad)
            with torch.no_grad():
                active = raw_cortex.read(sep, active)[1]
        active = hippocampus.reinstate(raw_cortex, active, e)
    return active
