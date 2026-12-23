"""Brain(reply_mismatch) (r1_hip2): the hippocampal comparator reads the brain's own spoken reply against the reinstated
episode. Per word w of the reply except the first (novelty.word_surprisal convention, prefix "User: "), read on the FROZEN
raw cortex: rise_w = s_w(base + GAIN * ep.delta) - s_w(base). The contradiction c = max_w rise_w: a word the trace
confidently predicted otherwise ('dog' under a cat trace). Support (max drop) is logged only. Pure read: nothing is stored,
nothing is generated, no word is substituted (the action, a re-speak with the slept synapses off, is Brain._say_checked)."""


def contradiction(raw_cortex, base, delta, gain: float, reply: str, surprisal=None):
    """-> (c, word, support). c = max rise over the reply's words after the first (0.0, None when there is none: a bare-name
    reply has no scored word); support = max drop (0.0 when none)."""
    if surprisal is None:
        from brain.novelty import word_surprisal as surprisal
    text = reply.strip()
    if not text:
        return 0.0, None, 0.0
    s0 = surprisal(raw_cortex, base, text)
    if len(s0) < 2:
        return 0.0, None, 0.0
    s1 = surprisal(raw_cortex, raw_cortex.add_delta(base, delta, gain), text)
    n = min(len(s0), len(s1))
    c, word, sup = float("-inf"), None, 0.0
    for (w, a), (_, b) in zip(s0[1:n], s1[1:n]):
        r = b - a
        if r > c:
            c, word = r, w
        sup = max(sup, -r)
    if word is None:
        return 0.0, None, 0.0
    return float(c), word, float(sup)
