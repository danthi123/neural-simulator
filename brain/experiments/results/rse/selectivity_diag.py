# Capability: Episodic recall
# Record: brain/research/2026-12-03-resonant-state-engrams.md (margin-free gate selectivity diagnostic, run after the smoke)
# Expected-fail: likely (word-class resonance, as silent-engram step 0)
"""RSE gate selectivity, margin-free (diagnostic before the grid; labelled post-smoke). Per told question: z of the OWN
engram (max over the turn's tokens) and its rank among 12 engrams; per never-told question: max z over all engrams.
AUROC(told own-z vs never-told max-z); top-1 own rate. Null framed as "User: <text>\n\n" (review fix)."""
import sys, torch
sys.path.insert(0, '.')
from brain.brain import BIRTH
from brain.cortex import Cortex, resolve_model
from brain.plastic_cortex import PlasticCortex
from brain.experiments import resonant_engram as R
from brain.experiments.facts import FACTS, PARA
from brain.experiments.facts_bank import DEV_NEVER_TOLD
from brain.experiments.sleep_probe import build_arm_episodes
from brain.eval.life_heldout import HELDOUT
seed = int(sys.argv[1]); p = int(sys.argv[2])
c = Cortex(model_path=resolve_model('0.1b'), device='cpu')
_, base = c.read(BIRTH, None); base = [s.float() for s in base]
pc = PlasticCortex(c)
eps = build_arm_episodes(seed)['sleep_true']
bank = R.build_bank(c, base, [R.telling_of(t) for t, _ in eps], p, R.RANK)
keys = bank['keys']
for frame in ('raw', 'framed'):
    texts = HELDOUT if frame == 'raw' else [f"User: {t}\n\n" for t in HELDOUT]
    g = R.Gate(keys, R.null_resonance(pc, base, keys, texts))
    def Z(q):
        ids = c.pipe.encode(f"User: {q}\n\n"); _, _, Rm = R.read_r(pc, ids, base)
        return g.z(R.resonance(keys, Rm))    # (T, J)
    own, rank1 = [], 0
    for i, (_, q, _) in enumerate(FACTS):
        z = Z(q).max(0).values; own.append(float(z[i])); rank1 += int(z.argmax()) == i
    para_r1 = sum(int(Z(q).max(0).values.argmax()) == i for i, q in enumerate(PARA))
    nev = [float(Z(q).max()) for q in DEV_NEVER_TOLD]
    au = sum((a > b) + 0.5 * (a == b) for a in own for b in nev) / (len(own) * len(nev))
    print(f"seed {seed} p {p} null {frame}: theta {g.theta:.2f} | own-z told {sorted(round(x,2) for x in own)} | never max-z {sorted(round(x,2) for x in nev)} | AUROC {au:.3f} | own top-1 told {rank1}/12 para {para_r1}/12")
