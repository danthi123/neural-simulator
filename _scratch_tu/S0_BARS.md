# S0 bars (committed 2026-12-25 BEFORE the g1n 1.5B read; text = PLAN.md 4.5, plus the choices PLAN.md left open)

Bars, verbatim from PLAN.md 4.5 (decide() in s0_bank.py implements exactly this, over the gated grid g in {0.5, 1, 2, 4}):
- Instrument check: mean M_ctx < 0.10 nats per reply -> NO VERDICT.
- PASS: at the best g with dNLL <= 0.10: Q >= 0.25 AND ID >= 0.50 AND mean M_bank > 0 with probe-bootstrap CI lower bound > 0.
- WEAK: Q in [0.10, 0.25) or ID in [0.40, 0.50).
- KILL W1: M_ctx >= 0.10 and at every g Q < 0.10 or ID < 0.40, or no g has dNLL <= 0.10.
- Report-only: Quiet(g), oracle bank, per-life M, cp 7 vs 14 dilution.

Choices made where PLAN.md was silent (fixed now, before any 1.5B number; the 0.1B CPU smoke only checked mechanics):
- best g = argmax Q over gated g with dNLL <= 0.10. PASS/WEAK are read at that g; KILL over all gated g. Not PASS and not KILL
  = WEAK (this covers Q >= 0.25 with ID in [0.40, 0.50), and PASS-level Q and ID with M or CI failing).
- Extra gains 0.1 and 0.25 are computed and reported but NEVER enter decide() (they are not in the PLAN grid).
- Delta(X) = log p(informed) - log p(generic), summed over reply tokens, ref = ">" + text + "\n\n" after the fake_think head
  "Assistant: <think></think". Bootstrap: 2000 resamples of UU probes, seed 0, 95% CI.
- Bank deltas are read from the zero (birth) state, "User: <text>\n\n". Budget = per (layer, head) median Frobenius norm of the
  matrix state after reading 200 Chronicles valid 3-turn contexts (seed 0) from zero. mu = mean delta of 500 Switchboard lines (seed 0).
- ctx arms: relevant (ctxctrl: word-matched irrelevant, Tellings.irrelevant) tellings as bare "User:" turns, no assistant replies.
- Quiet(g) = mean |log p(generic | B_own) - log p(generic | B=0)| on control probes (controls have no informed ref).
- dNLL(g) = held-out Switchboard NLL/token ("User: <line>\n\n", 200 lines disjoint from mu) averaged over the 6 own banks, minus B=0.
- Precision fp32 on the 3090 as planned; if it does not fit, fp16 and recorded.
