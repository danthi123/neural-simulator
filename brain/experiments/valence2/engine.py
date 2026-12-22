# Capability: Lifelong learning
# Record: brain/research/2026-12-22-growth-native-architecture-design.md (VALENCE-2 §9.3 + Amendment G; before_you_build.sh "VALENCE incremental link closing entity fact store language growth")
# Expected-fail: Lifelong learning is NOT-READY in brain/PREREQUISITES.md (no consolidation, no schema/transfer measures); at 0.25M-4M tokens the KN3 curve is not yet flat, so a growth-slope win was not expected to be decidable here (Amendment G.0 honest limit). Added at commit time, after the run.
"""VALENCE-2 CPU twin (Step 0): context = open role-bonds on persistent instances; closing a bond writes a binding.

Pure Python (numba is not installed on this host; the §6.4 numba twin is replaced by plain Python dict/list pools, which
is the reference semantics; a Triton port is Stage 1). Every rule below cites its section of
brain/research/2026-12-22-growth-native-architecture-design.md. Implementation choices the doc leaves open, or where the
doc as written cannot work, are marked DEVIATION and listed in the RESULT section.

State (§5.2):
  roles     law[r] {filler: count}, ltot[r], hazard closures hc[r][8] and at-risk mass he[r][8], prior pr[r][8],
            credit kappa[r], flags; union-find canon[] for merges (P4)
  lexemes   unigram count, occurrence/doc counts (burstiness), fill-set fill[w] {role: count} (top-8),
            own roles lex[w] = [R1(w), R2(w), + admitted P1 roles]
  open table ot[(w, closed-role)] = [roles] (top-4), grown by P2/P3
  bindings  bind[(host, pathkey)] = cell (current value, values, history, strength, uses, last-use)
  frontier  bonds: [role, host, path, age, omega, okey, chain, pathkey]

Read (§5.3): P(w|F) = (1-lam) sum_i a_i q_i(w) / sum_i a_i + lam u(w), a_i = omega_i h_r(age_i) sigmoid(kappa_r);
  q_i = kpath [w = binding] + (1-kpath) closure law. DEVIATION D1: the closure law is Witten-Bell-escaped to the floor,
  q = (c(r,w) + T_r u(w)) / (c(r) + T_r), T_r = distinct fillers + 1. With the raw c(r,w)/c(r) of §5.3 a filler no
  bond has seen gets responsibility 0 on every bond, so W2 (rho > 0.5) can never write a first-exposure fact.
"""
from __future__ import annotations

import math
import random

NBIN = 8
_BIN = [7] * 8192
for _a in range(8192):
    _BIN[_a] = (0 if _a <= 1 else 1 if _a == 2 else 2 if _a == 3 else 3 if _a == 4 else 4 if _a <= 6 else 5 if _a <= 8
                else 6 if _a <= 16 else 7)
R1, R2, P1, P2, P3, CONJ = 0, 1, 2, 3, 4, 5
PRIOR_R1 = (1.0, 0, 0, 0, 0, 0, 0, 0)
PRIOR_R2 = (0, 0.3, 0.3, 0.3, 0.3, 0.3, 0, 0)
LN99 = math.log(99.0)
LAMS = (0.01, 0.03, 0.1, 0.2, 0.35)


def dbin(d):
    return _BIN[min(d, 8191)]


class Config:
    def __init__(self, **kw):
        self.consume = "soft"          # soft | greedy | none          (§5.3; S0-d greedy; L4 -consumption)
        self.growth = True             # proposals, admission, yield learning (frozen-growth lesion sets False at N)
        self.merges = "js"             # js | none | shuffled          (P4; -G1; shuffled-membership control)
        self.binding = True            # W2 + binding channel
        self.beta = 0.3                # composition channel weight (§5.6.4), used only when a 2-hop proposal exists
        self.enum = False              # ENUM feature-induction arm (B3, graft 3): frontier semantics off
        self.byte_cap = None           # ENUM: callable t -> byte budget (full's measured bytes at t)
        self.freeze_growth_at = None   # frozen-growth lesion (Amendment G.1)
        self.freeze_all_at = None      # frozen-all floor
        self.merge_every = 1_000_000   # §5.7 pool sweep period
        self.js_thr = 0.2              # P4 merge threshold (bits)
        self.theta0 = 7.0              # W5 surprise threshold start; adapted to ~5% of tokens
        self.cand_slots = 65536        # §5.5 candidate pool
        self.cand_timeout = 5000       # DEVIATION D6: an undecided candidate is rejected after 5k shadow uses
        self.max_bonds = 32
        self.tau0 = 2_000_000          # binding strength time constant (§5.7), tokens
        self.bind_cap = 4_000_000
        self.seed = 0
        self.vocab_slack = 4096        # ids >= V are probe nonces / invented entities
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)


class Valence2:
    def __init__(self, V, cfg: Config):
        self.cfg, self.V = cfg, V
        self.rng = random.Random(cfg.seed * 7919 + 17)
        self.salt = cfg.seed
        n = V + cfg.vocab_slack
        # roles
        self.law, self.ltot, self.hc, self.he, self.pr = [], [], [], [], []
        self.kappa, self.sk, self.neg, self.kind, self.alive, self.canon = [], [], [], [], [], []
        self.persist, self.lastbin, self.cap, self.shadow = [], [], [], []
        # lexemes
        self.ucnt = [0] * n
        self.utot = 0
        self.occ = [0] * n
        self.docs = [0] * n
        self.ndocs = 0
        self.inst = set()
        self.fill = {}
        self.lex = [None] * n
        self.ot = {}
        self.ot_n = {}
        self.ekappa = {}                 # credit on open-table / lexeme entries (graft 1)
        # bindings
        self.bind = {}
        self.ghost = {}
        self.pstat = {}                  # pathkey-class -> [hits, uses, hosts, multi]
        self.host_idx = {}               # host -> {pathkey: filler} (composition index)
        self.comp = {}                   # (pathkey) -> {(p1, p2): [hit, use]}
        # growth
        self.cands = 0
        self.sh_lex, self.sh_ot = {}, {}
        self.cand_meta = {}              # c -> [kind, trigger, yield_key, dsum, uses]
        self.cand_seen = set()
        self.yld = {}
        self.theta = cfg.theta0
        self.n_prop = self.n_acc = self.n_rej = 0
        self.n_merge = 0
        self.n_law = 0
        self.n_prune = 0
        # stream
        self.t = 0
        self.lam_i = 2
        self.lam_loss = [0.0] * len(LAMS)
        self.reset_stream()

    # ------------------------------------------------------------------ roles
    def _new_role(self, kind, prior, cap=None, persist=False, shadow=False):
        r = len(self.law)
        self.law.append({}); self.ltot.append(0.0)
        self.hc.append([0.0] * NBIN); self.he.append([0.0] * NBIN); self.pr.append(list(prior))
        self.kappa.append(0.0); self.sk.append(0.5); self.neg.append(0); self.kind.append(kind)
        self.alive.append(True); self.canon.append(r); self.persist.append(persist)
        lb = max([b for b in range(NBIN) if prior[b] > 0] or [0])
        self.lastbin.append(7 if persist else lb); self.cap.append(cap); self.shadow.append(shadow)
        return r

    def find(self, r):
        c = self.canon
        while c[r] != r:
            c[r] = c[c[r]]
            r = c[r]
        return r

    def lexroles(self, w):
        L = self.lex[w]
        if L is None:
            if self.cfg.freeze_all_at is not None and self.t >= self.cfg.freeze_all_at:
                return ()
            # §5.5 bootstrap. DEVIATION D2: bootstrap R1/R2 closure laws are uncapped (grown roles keep the §5.2
            # space-saving top-64); a 64-cap on R1("the") would make the bigram floor not a bigram, and §6.2's own
            # budget (~1.73M closure entries at 10M) cannot be met by 64-capped bootstrap roles
            L = self.lex[w] = [self._new_role(R1, PRIOR_R1), self._new_role(R2, PRIOR_R2)]
        return L

    def h(self, r, b):
        return (self.hc[r][b] + self.pr[r][b]) / (self.he[r][b] + 1.0)

    # ------------------------------------------------------------------ stream
    def reset_stream(self):
        self.bonds = []
        self.sbonds = []
        self.win = []                    # last 64 (token, okey)
        self.doc_seen = set()
        self.prev = -1
        self.prev2 = -1

    def new_doc(self, learn=True):
        self.reset_stream()
        if learn and not self._frozen_all():
            self.ndocs += 1

    def _frozen_all(self):
        f = self.cfg.freeze_all_at
        return f is not None and self.t >= f

    def growth_on(self):
        f = self.cfg.freeze_growth_at
        return self.cfg.growth and not self._frozen_all() and (f is None or self.t < f)

    def is_inst(self, w):
        """§5.7: an instance is created when a lexeme's learned burstiness passes a threshold (no capitalisation).
        burstiness = mean occurrences given presence / its Poisson expectation at the corpus rate."""
        o, d = self.occ[w], self.docs[w]
        if o < 2 or d == 0 or self.ndocs < 50:
            return False
        lam = o / self.ndocs
        if lam >= 0.5:
            return False                      # DEVIATION D12: frequent words (>= 0.5 per document) never bear instances
        exp_ = lam / (1.0 - math.exp(-lam)) if lam > 1e-9 else 1.0
        if (o / d) / exp_ >= 1.5:
            if not self._frozen_all():
                self.inst.add(w)              # bookkeeping only (count of words that ever bore an instance)
            return True
        return False

    def u(self, w):
        return (self.ucnt[w] + 0.5) / (self.utot + 0.5 * self.V)

    # ------------------------------------------------------------------ binding cells
    def _bind_read(self, host, pk):
        cell = self.bind.get((host, pk))
        if cell is None:
            return None
        s = cell[3] * math.exp(-(self.t - cell[5]) / (self.cfg.tau0 * max(cell[4], 1) ** 1.5))
        return cell if s >= 0.1 else None         # dormant: keeps its record, no longer reads (§5.7)

    def _kpath(self, pk):
        st = self.pstat.get(pk)
        return (st[0] + 1.0) / (st[1] + 2.0) if st else 0.5

    def _functional(self, pk):
        st = self.pstat.get(pk)
        return bool(st) and st[2] >= 3 and (st[2] - st[3]) / st[2] > 0.8

    def _bind_write(self, host, pk, w):
        key = (host, pk)
        cell = self.bind.get(key)
        st = self.pstat.get(pk)
        if st is None:
            st = self.pstat[pk] = [0.0, 0.0, 0, 0]
        if cell is None:
            g = self.ghost.pop(key, None)
            s0 = 0.5 if g == w else 1.0
            # [cur, values, history, strength, uses, last, smax]
            self.bind[key] = [w, None, None, s0, 1, self.t, s0]       # micro cell: values / history made lazily
            st[2] += 1
            self.host_idx.setdefault(host, {})[pk] = w
            self._comp_learn(host, pk, w)
            return
        s = cell[3] * math.exp(-(self.t - cell[5]) / (self.cfg.tau0 * max(cell[4], 1) ** 1.5))
        s_new = 1.0 - (1.0 - cell[6]) / 2.0 if s < 0.1 else 1.0     # savings on re-exposure (§5.7)
        vals = cell[1]
        if vals is None:
            vals = cell[1] = {cell[0]: cell[4]}
        if w not in vals and len(vals) == 1:
            st[3] += 1
        if w != cell[0] and self._functional(pk):
            if cell[2] is None:
                cell[2] = []
            cell[2].append(cell[0])                                 # correction: new version, old -> history (§5.7)
            cell[0] = w
            vals[w] = vals.get(w, 0) + 1
        else:
            vals[w] = vals.get(w, 0) + 1
            if len(vals) > 4:
                del vals[min(vals, key=vals.get)]
            cell[0] = max(vals, key=lambda k: (vals[k], k == w))
        cell[3], cell[4], cell[5], cell[6] = s_new, cell[4] + 1, self.t, max(cell[6], s_new)
        self.host_idx.setdefault(host, {})[pk] = cell[0]

    def _comp_learn(self, host, pk, g):
        """§5.6.4 path composition: when host h binds g at path p, credit every 2-hop chain h -p1-> f -p2-> g."""
        hb = self.host_idx.get(host)
        if not hb or len(hb) > 64:                 # bounded cost: hosts with <= 64 bindings
            return
        for p1, f in hb.items():
            if p1 == pk:
                continue
            fb = self.host_idx.get(f)
            if not fb or len(fb) > 64:
                continue
            for p2, g2 in fb.items():
                if g2 == g:
                    d = self.comp.setdefault(pk, {})
                    if len(d) < 16 or (p1, p2) in d:
                        e = d.setdefault((p1, p2), [0.0, 0.0])
                        e[0] += 1.0

    def _comp_propose(self, host, pk):
        """Return {g: weight} from learned path pairs (p1, p2) for this path, over this host's bindings."""
        d = self.comp.get(pk)
        if not d:
            return None
        hb = self.host_idx.get(host)
        if not hb:
            return None
        out = {}
        for (p1, p2), e in d.items():
            f = hb.get(p1)
            if f is None:
                continue
            fb = self.host_idx.get(f)
            g = fb.get(p2) if fb else None
            if g is not None:
                out[g] = out.get(g, 0.0) + e[0]
        if not out:
            return None
        z = sum(out.values())
        return {g: v / z for g, v in out.items()}

    # ------------------------------------------------------------------ the read
    def _q(self, b, w, uw):
        r = b[0]
        L = self.law[r]
        T = len(L) + 1
        q = (L.get(w, 0.0) + T * uw) / (self.ltot[r] + T)
        if b[1] >= 0 and self.cfg.binding:
            pk = b[7]
            cell = self._bind_read(b[1], pk)
            comp = self._comp_propose(b[1], pk) if self.cfg.beta > 0 and self.comp else None
            if comp is not None:
                q = (1 - self.cfg.beta) * q + self.cfg.beta * comp.get(w, 0.0)
            if cell is not None:
                kp = self._kpath(pk)
                q = kp * (1.0 if cell[0] == w else 0.0) + (1 - kp) * q
        return q

    def _weights(self, bonds):
        hc, he, pr, sk = self.hc, self.he, self.pr, self.sk
        out = []
        for b in bonds:
            r = b[0]
            bi = _BIN[b[3]]
            out.append(b[4] * (hc[r][bi] + pr[r][bi]) / (he[r][bi] + 1.0) * sk[r])
        return out

    def prob(self, w):
        """P(w | current frontier), no state change."""
        uw = self.u(w)
        ws = self._weights(self.bonds)
        A = sum(ws)
        if A <= 1e-12:
            return uw
        S = sum(a * self._q(b, w, uw) for a, b in zip(ws, self.bonds))
        lam = LAMS[self.lam_i]
        return (1 - lam) * S / A + lam * uw

    # ------------------------------------------------------------------ one token
    def step(self, w, learn=True):
        """Score w under the frontier, then (if learn) write, consume, propose, age and open. Returns P(w)."""
        cfg = self.cfg
        if learn and self._frozen_all():
            learn = False
        grow = learn and self.growth_on()
        bonds = self.bonds
        uw = self.u(w)
        ws = self._weights(bonds)
        qs = [self._q(b, w, uw) for b in bonds]
        A = sum(ws)
        S = sum(a * q for a, q in zip(ws, qs))
        lam = LAMS[self.lam_i]
        P = (1 - lam) * S / A + lam * uw if A > 1e-12 else uw
        logP = math.log(P)
        nb = len(bonds)
        rhos = [0.0] * nb
        istar = -1
        if A > 1e-12:
            c = (1 - lam) / A / P
            best = 0.0
            for i in range(nb):
                rh = ws[i] * qs[i] * c
                rhos[i] = rh
                if rh > best:
                    best, istar = rh, i
        if learn:
            self._write(w, bonds, ws, qs, rhos, istar, A, S, P, logP, uw, lam)
            # λ: the floor weight, tuned online on prequential loss (§5.3)
            if A > 1e-12:
                ll = self.lam_loss
                for k, lk in enumerate(LAMS):
                    ll[k] = 0.999 * ll[k] - math.log((1 - lk) * S / A + lk * uw)
                self.lam_i = min(range(len(LAMS)), key=ll.__getitem__)
        # shadow candidates: exact counterfactual gain Δ_cand (§5.5)
        if grow and self.sbonds:
            self._shadow(w, A, S, P, logP, uw, lam)
        # consumption (§5.3 soft; greedy / none lesions)
        mode = "none" if cfg.enum else cfg.consume
        if mode == "soft":
            for i in range(nb):
                bonds[i][4] *= (1.0 - rhos[i])
        elif mode == "greedy" and istar >= 0:
            bonds[istar][4] = 0.0
        rstar_b = bonds[istar] if istar >= 0 else None
        if grow and -logP > self.theta:
            self._propose(w, rstar_b, rhos, istar)
        if grow:
            self.theta += 0.01 * ((1.0 if -logP > self.theta else 0.0) - 0.05)
        # ageing and drop (§5.3). DEVIATION D5: "hazard < 1e-3 at the current age" would drop a long-attachment bond
        # before its own distance; a non-persistent bond is dropped once its age passes the last age bin at which its
        # role has prior or observed closure mass, or age 64 (the P1 window); persistent bonds live to age 512
        nbonds = []
        lastbin, persist = self.lastbin, self.persist
        for b in bonds:
            if b[4] < 0.05:
                continue
            b[3] += 1
            r = b[0]
            if persist[r]:
                if b[3] <= 512:
                    nbonds.append(b)
            elif _BIN[b[3]] <= lastbin[r] and b[3] <= 64:
                nbonds.append(b)
        self._open(w, rstar_b, nbonds, learn)
        self.prev2, self.prev = self.prev, w
        if learn:
            self.t += 1
            if grow and self.t % 20000 == 0:
                # DEVIATION D6: an undecided candidate is rejected 200k tokens after its creation (or after 5k
                # shadow uses), so candidates on rare triggers cannot clog the 65,536-slot pool
                old = [c for c, m in self.cand_meta.items() if self.t - m[5] > 200_000]
                for c in old:
                    self._admit(c, False)
            if grow and self.cfg.merges != "none" and self.t % cfg.merge_every == 0:
                self.sweep()
        return P

    # ------------------------------------------------------------------ writes W1-W4 + credit
    def _write(self, w, bonds, ws, qs, rhos, istar, A, S, P, logP, uw, lam):
        law, ltot, hc, he, lastbin, cap = self.law, self.ltot, self.hc, self.he, self.lastbin, self.cap
        kappa, sk, neg, kind = self.kappa, self.sk, self.neg, self.kind
        for i, b in enumerate(bonds):
            r = b[0]
            bi = _BIN[b[3]]
            om = b[4]
            he[r][bi] += om
            rh = rhos[i]
            # graft 1: exact counterfactual difference credit, O(1) per bond
            rest = A - ws[i]
            Pm = (1 - lam) * (S - ws[i] * qs[i]) / rest + lam * uw if rest > 1e-12 else uw
            d = logP - math.log(max(Pm, 1e-300))
            k = kappa[r] + 0.01 * (d - kappa[r])
            kappa[r] = k
            sk[r] = 1.0 / (1.0 + math.exp(-k))
            if k < 0:
                neg[r] += 1
                if neg[r] >= 1000 and kind[r] >= P1 and self.alive[r]:
                    self.alive[r] = False                     # prune (§5.4); lazily removed from lists
                    self.n_prune += 1
            else:
                neg[r] = 0
            if rh > 0.05:
                L = law[r]
                if w in L:
                    L[w] += rh
                else:
                    cp = cap[r]
                    if cp is not None and len(L) >= cp:     # space-saving (§5.2)
                        mk = min(L, key=L.get)
                        L[w] = L.pop(mk) + rh
                    else:
                        L[w] = rh
                        self.n_law += 1
                ltot[r] += rh
                hc[r][bi] += om * rh
                if bi > lastbin[r]:
                    lastbin[r] = bi
                for ek in b[6]:                               # credit to the opener chain, 4 links back
                    e = self.ekappa.get(ek)
                    if e is None:
                        e = self.ekappa[ek] = [0.0, 0]
                    e[0] += 0.01 * (d - e[0])
                # W2 binding (§5.4). DEVIATION D10: written on every hosted bond with rho > 0.2, and on r*, not only
                # rho > 0.5: a filler new to every bond spreads its responsibility over the escapes of several bonds
                # (measured: R1(in) 0.40, skip 0.26, splits 0.14 / 0.10), so rho > 0.5 never stores a first-exposure
                # fact with a new name; and a binding held by only the r* bond is lost when that bond (often a grown
                # role) is pruned or not reopened (build trace: r*-only writes gave 3-exposure recall 0.28-0.35)
                if (rh > 0.2 or i == istar) and b[1] >= 0 and self.cfg.binding:
                    pk = b[7]
                    cell = self.bind.get((b[1], pk))
                    if cell is not None:
                        st = self.pstat.get(pk)
                        if st is not None:
                            st[1] += 1.0
                            st[0] += 1.0 if cell[0] == w else 0.0
                    self._bind_write(b[1], pk, w)
        if istar >= 0:                                        # W3 open count / W4 fill count
            rs = bonds[istar][0]
            okey = (w, rs)
            self.ot_n[okey] = self.ot_n.get(okey, 0) + 1
            F = self.fill.get(w)
            if F is None:
                F = self.fill[w] = {}
            F[rs] = F.get(rs, 0.0) + rhos[istar]
            if len(F) > 8:
                del F[min(F, key=F.get)]
        self.ucnt[w] += 1
        self.utot += 1
        self.occ[w] += 1
        if w not in self.doc_seen:
            self.doc_seen.add(w)
            self.docs[w] += 1

    # ------------------------------------------------------------------ opening (§5.3)
    def _open(self, w, rb, nbonds, learn):
        cfg = self.cfg
        if cfg.enum:
            okey = (w, ("w", self.prev))
            host, path = -1, ()
        else:
            okey = (w, rb[0] if rb is not None else -1)
            if cfg.binding and self.is_inst(w):
                host, path = w, ()
            elif rb is not None and rb[1] >= 0:
                host = rb[1]
                step_r = rb[9] if not rb[8] else -1 - min(self.kind[rb[0]], 2)        # SELF tokens for host roles
                path = (rb[2] + (step_r,))[-4:]
            elif rb is not None and cfg.binding:
                # DEVIATION D7: r* carries no host (e.g. a skip bond of a function word closed the token). The host is
                # then inherited from the most recently opened hosted bond still open, and the path continues from it.
                hb = None
                for b in nbonds:
                    if b[1] >= 0 and (hb is None or b[3] < hb[3]):
                        hb = b
                if hb is not None:
                    host, path = hb[1], (hb[2] + (rb[9],))[-4:]
                else:
                    host, path = -1, ()
            else:
                host, path = -1, ()
        chain_base = rb[6] if rb is not None else ()
        own = self.lexroles(w)
        new = []
        alive, find = self.alive, self.find
        for r in own:
            if alive[r] or self.kind[r] < P1:
                new.append((find(r), ("L", w, r), True))
        lst = self.ot.get(okey)
        if lst:
            for r in lst:
                if alive[r]:
                    new.append((find(r), ("O", okey, r), False))
        # DEVIATION D11: a path step is the bond's slot = (canonical R1 role of the word that opened it, bond kind),
        # not the raw role id, so a binding stays addressable when grown roles on its path are admitted, pruned or
        # out-competed (a build trace showed a fact bound under a grown P2 role id that was not reopened at probe
        # time). Merges (G1) still alias paths, because the slot uses the canonical role.
        base = find(own[0]) * 8 if own else -8
        for r, ek, selfrole in new:
            chain = (ek,) + chain_base[:3]
            slot = base + min(self.kind[r], 7)
            pk = (path + (slot,))[-4:] if host >= 0 else None
            nbonds.append([r, host, path if host >= 0 else None, 1, 1.0, okey, chain, pk,
                           selfrole and host == w, slot])
        if len(nbonds) > cfg.max_bonds:
            ws = self._weights(nbonds)
            keep = sorted(range(len(nbonds)), key=lambda i: -ws[i])[:cfg.max_bonds]
            nbonds = [nbonds[i] for i in sorted(keep)]
        self.bonds = nbonds
        # shadow bonds for live candidates triggered here
        if self.growth_on() and learn:
            sb = []
            for b in self.sbonds:
                if b[4] >= 0.05:
                    b[3] += 1
                    r = b[0]
                    if self.cand_meta.get(r) is not None and (self.persist[r] or (_BIN[b[3]] <= self.lastbin[r] and b[3] <= 64)):
                        sb.append(b)
            for c in self.sh_lex.get(w, ()):
                sb.append([c, -1, None, 1, 1.0, okey, (), None, False, -8])
            for c in self.sh_ot.get(okey, ()):
                sb.append([c, -1, None, 1, 1.0, okey, (), None, False, -8])
            self.sbonds = sb[-48:]
        win = self.win
        win.append((w, okey))
        if len(win) > 64:
            del win[0]

    # ------------------------------------------------------------------ admission (§5.5)
    def _shadow(self, w, A, S, P, logP, uw, lam):
        meta = self.cand_meta
        for b in self.sbonds:
            c = b[0]
            m = meta.get(c)
            if m is None:
                continue
            bi = _BIN[b[3]]
            a = b[4] * (self.hc[c][bi] + self.pr[c][bi]) / (self.he[c][bi] + 1.0) * self.sk[c]
            L = self.law[c]
            T = len(L) + 1
            q = (L.get(w, 0.0) + T * uw) / (self.ltot[c] + T)
            Pc = (1 - lam) * (S + a * q) / (A + a) + lam * uw
            m[3] += math.log(Pc) - logP
            m[4] += 1
            self.he[c][bi] += b[4]
            rh = (1 - lam) * a * q / (A + a) / Pc
            if rh > 0.05:
                L[w] = L.get(w, 0.0) + rh
                self.ltot[c] += rh
                self.hc[c][bi] += b[4] * rh
                if bi > self.lastbin[c]:
                    self.lastbin[c] = bi
            b[4] *= (1.0 - rh)
            acc_thr = LN99 + self._cand_bytes(c) * math.log(2) / 8.0     # description-length charge
            if m[3] >= acc_thr:
                self._admit(c, True)
            elif m[3] <= -LN99 or m[4] > self.cfg.cand_timeout:
                self._admit(c, False)

    def _cached_bytes(self):
        if getattr(self, "_bc_t", -10**9) + 50_000 <= self.t:
            self._bc, self._bc_t = self.bytes()["total"], self.t
        return self._bc

    def _cand_bytes(self, c):
        return 64 + 4 * len(self.law[c])

    def _admit(self, c, ok):
        m = self.cand_meta.pop(c, None)
        if m is None:
            return
        kind, trig, ykey = m[0], m[1], m[2]
        lst = (self.sh_lex if kind == P1 else self.sh_ot).get(trig)
        if lst and c in lst:
            lst.remove(c)
        self.cands -= 1
        y = self.yld.setdefault(ykey, [0, 0])
        y[1] += 1
        if ok and self.cfg.byte_cap is not None and self._cached_bytes() >= self.cfg.byte_cap(self.t):
            ok = False                                    # ENUM: same byte budget as full
        if ok:
            y[0] += 1
            self.n_acc += 1
            self.shadow[c] = False
            self.cap[c] = 64
            self.n_law += len(self.law[c])
            if kind == P1:
                L = self.lexroles(trig)
                grown = [r for r in L[2:] if self.alive[r]]
                if len(grown) >= 8:
                    worst = min(grown, key=lambda r: self.kappa[r])
                    self.alive[worst] = False
                L.append(c)
            else:
                lst = self.ot.setdefault(trig, [])
                lst[:] = [r for r in lst if self.alive[r]]
                if len(lst) >= 4:
                    worst = min(lst, key=lambda r: self.kappa[r])
                    lst.remove(worst)
                lst.append(c)
        else:
            self.n_rej += 1
            self.alive[c] = False

    def _fam(self, u):
        F = self.fill.get(u)
        if not F:
            return -1
        return self.find(max(F, key=F.get))

    def _yw(self, key):
        y = self.yld.get(key)
        return (y[0] + 1.0) / (y[1] + 2.0) if y else 0.5

    def _cand(self, kind, trig, ykey, w, prior, persist=False, dedupe=None):
        if self.cands >= self.cfg.cand_slots or dedupe in self.cand_seen:
            return
        tbl = self.sh_lex if kind == P1 else self.sh_ot
        lst = tbl.setdefault(trig, [])
        if len(lst) >= 4:
            return
        if len(self.cand_seen) > 2_000_000:
            self.cand_seen.clear()
        self.cand_seen.add(dedupe)
        c = self._new_role(kind, prior, cap=64, persist=persist, shadow=True)
        self.law[c][w] = 1.0
        self.ltot[c] = 1.0
        lst.append(c)
        self.cand_meta[c] = [kind, trig, ykey, 0.0, 0, self.t]
        self.cands += 1
        self.n_prop += 1

    def _pick(self, kind, positions, k):
        """Sample k window positions in proportion to the learned proposal yield (§5.5 S3)."""
        win = self.win
        n = len(win)
        out = []
        cand = []
        for d in positions:
            u = win[n - d][0]
            cand.append((d, u, self._yw((kind, self._fam(u), dbin(d)))))
        for _ in range(k):
            if not cand:
                break
            z = sum(x[2] for x in cand)
            x = self.rng.random() * z
            for j, it in enumerate(cand):
                x -= it[2]
                if x <= 0:
                    break
            out.append(cand.pop(j))
        return out

    def _propose(self, w, rb, rhos, istar):
        win = self.win
        n = len(win)
        rng = self.rng
        if n >= 2:
            ds = sorted({rng.randint(2, min(64, n)) for _ in range(8)})
            # P1 long attachment (in ENUM: trigger / skip feature): u opens a new role that w closes at distance d
            for d, u, _ in self._pick(P1, ds, 2):
                b = dbin(d)
                prior = [0.0005] * NBIN
                prior[b] = 0.5
                if b > 0:
                    prior[b - 1] = 0.05
                if b < 7:
                    prior[b + 1] = 0.05
                self._cand(P1, u, (P1, self._fam(u), b), w, prior, dedupe=("P1", u, w, b))
        if self.cfg.enum:
            # conjunction feature: (w_{t-2}, w_{t-1}) -> w, opened at age 1
            if self.prev >= 0 and self.prev2 >= 0:
                trig = (self.prev, ("w", self.prev2))
                self._cand(CONJ, trig, (CONJ, -1, 0), w, PRIOR_R1, dedupe=("C", trig, w))
            return
        if rb is not None:
            # P2 split: the role that took the largest rho, specialised by the role its opener had closed
            okey = rb[5]
            r = rb[0]
            prior = [min(0.5, self.h(r, b)) for b in range(NBIN)]
            self._cand(P2, okey, (P2, self.find(r), 0), w, prior, dedupe=("P2", okey, w))
        if n >= 2:
            # P3 persistence: u seen and not yet matched by w in the window
            lim = 64
            for d in range(1, min(64, n) + 1):
                if win[n - d][0] == w:
                    lim = d - 1
                    break
            lim = min(lim, n)
            if lim >= 2:
                ds = sorted({rng.randint(2, lim) for _ in range(4)})
                for d, u, _ in self._pick(P3, ds, 1):
                    okey = win[n - d][1]
                    self._cand(P3, okey, (P3, self._fam(u), dbin(d)), w, [0.05] * NBIN, persist=True,
                               dedupe=("P3", okey, w))

    # ------------------------------------------------------------------ sweep: P4 merges (§5.5, §5.7)
    def _js(self, a, b):
        ta, tb = self.ltot[a], self.ltot[b]
        La, Lb = self.law[a], self.law[b]
        s = 0.0
        for k, va in La.items():
            p = va / ta
            q = Lb.get(k, 0.0) / tb
            m = 0.5 * (p + q)
            s += 0.5 * p * math.log2(p / m)
            if q > 0:
                s += 0.5 * q * math.log2(q / m)
        for k, vb in Lb.items():
            if k not in La:
                s += 0.5 * (vb / tb)          # q log2(q / (q/2)) / 2 = q/2
        return s

    def _hprof(self, r):
        return max(range(NBIN), key=lambda b: self.h(r, b))

    def sweep(self):
        """Every 1M tokens: P4 role merges (JS < 0.2 bits, same hazard peak), cost ~ live roles."""
        roles = [r for r in range(len(self.law)) if self.alive[r] and not self.shadow[r] and self.canon[r] == r
                 and self.ltot[r] >= 20]
        top = {}
        for r in roles:
            L = self.law[r]
            t3 = sorted(L, key=L.get, reverse=True)[:8]
            top[r] = t3
        buckets = {}
        for r in roles:
            for f in top[r][:2]:
                buckets.setdefault((f, self._hprof(r)), []).append(r)
        pairs = []
        seen = set()
        for key, rs in buckets.items():
            if len(rs) < 2:
                continue
            rs = sorted(rs, key=lambda r: -self.ltot[r])[:60]
            for i in range(len(rs)):
                si = set(top[rs[i]])
                for j in range(i + 1, len(rs)):
                    a, b = rs[i], rs[j]
                    if (a, b) in seen:
                        continue
                    seen.add((a, b))
                    if len(si.intersection(top[b])) < 3:
                        continue
                    js = self._js(a, b)
                    if js < self.cfg.js_thr:
                        pairs.append((js, a, b))
        pairs.sort()
        if self.cfg.merges == "shuffled":
            # content-free control: the same number of merges as JS would make, between random roles matched on
            # hazard peak and count scale (graft 3: membership shuffled, per-role counts kept)
            used, target = set(), []
            for js, a, b in pairs:
                if a not in used and b not in used:
                    used.add(a); used.add(b); target.append((a, b))
            strata = {}
            for r in roles:
                strata.setdefault((self._hprof(r), int(math.log2(self.ltot[r]))), []).append(r)
            rnd, used = [], set()
            for a, b in target:
                pool = strata.get((self._hprof(a), int(math.log2(self.ltot[a]))), [])
                pool2 = strata.get((self._hprof(b), int(math.log2(self.ltot[b]))), [])
                for _ in range(50):
                    x, y = self.rng.choice(pool), self.rng.choice(pool2)
                    if x != y and x not in used and y not in used:
                        used.add(x); used.add(y); rnd.append((0.0, x, y))
                        break
            pairs = rnd
        used = set()
        merged = 0
        for js, a, b in pairs:
            if a in used or b in used or a == b:
                continue
            used.add(a); used.add(b)
            self._merge(a, b)
            merged += 1
        self.n_merge += merged
        if merged:
            self._recanon()
        if len(self.bind) > self.cfg.bind_cap:
            self._evict()
        return merged

    def _merge(self, a, b):
        if self.ltot[b] > self.ltot[a]:
            a, b = b, a
        La, Lb = self.law[a], self.law[b]
        for k, v in Lb.items():
            if k in La:
                La[k] += v
                self.n_law -= 1
            else:
                La[k] = v
        self.ltot[a] += self.ltot[b]
        for i in range(NBIN):
            self.hc[a][i] += self.hc[b][i]
            self.he[a][i] += self.he[b][i]
        self.lastbin[a] = max(self.lastbin[a], self.lastbin[b])
        self.canon[b] = a
        self.alive[b] = False
        self.law[b] = {}
        self.ltot[b] = 0.0

    def _recanon(self):
        f = self.find
        cs = lambda x: x if x < 0 else f(x // 8) * 8 + x % 8
        canon_pk = lambda pk: tuple(cs(x) for x in pk)
        for b in self.bonds:
            b[0] = f(b[0])
            b[9] = cs(b[9])
            if b[7] is not None:
                b[7] = canon_pk(b[7])
                b[2] = canon_pk(b[2])
        nb = {}
        for (h, pk), cell in self.bind.items():
            nb[(h, canon_pk(pk))] = cell
        self.bind = nb
        ps = {}
        for pk, st in self.pstat.items():
            k = canon_pk(pk)
            if k in ps:
                ps[k] = [x + y for x, y in zip(ps[k], st)]
            else:
                ps[k] = list(st)
        self.pstat = ps
        self.host_idx = {h: {canon_pk(pk): v for pk, v in d.items()} for h, d in self.host_idx.items()}

    def _evict(self):
        items = sorted(self.bind.items(), key=lambda kv: kv[1][3] * math.exp(-(self.t - kv[1][5]) / self.cfg.tau0))
        n = len(self.bind) - self.cfg.bind_cap
        for k, cell in items[:n]:
            self.ghost[k] = cell[0]
            del self.bind[k]

    # ------------------------------------------------------------------ bytes (§6.2 unit sizes, measured counts)
    def bytes(self):
        n_roles = sum(1 for r in range(len(self.law)) if self.alive[r] and not self.shadow[r] and self.canon[r] == r)
        n_lex = sum(1 for x in self.lex if x is not None)
        n_ot = sum(len(v) for v in self.ot.values())
        micro = sum(1 for c in self.bind.values() if (c[1] is None or len(c[1]) == 1) and not c[2])
        macro = len(self.bind) - micro
        d = {"closure_entries": self.n_law * 4, "roles": n_roles * 64, "lexemes": n_lex * 64, "open_table": n_ot * 8,
             "bindings": micro * 8 + macro * 32, "ghosts": len(self.ghost) * 4, "candidates": self.cands * 64}
        d["total"] = sum(d.values())
        d["counts"] = {"roles": n_roles, "lexemes": n_lex, "law_entries": self.n_law, "ot_entries": n_ot,
                       "bindings": len(self.bind), "macro_bindings": macro, "candidates_live": self.cands}
        return d

    def stats(self):
        kinds = {}
        for r in range(len(self.law)):
            if self.alive[r] and not self.shadow[r] and self.canon[r] == r:
                kinds[self.kind[r]] = kinds.get(self.kind[r], 0) + 1
        return {"t": self.t, "proposed": self.n_prop, "accepted": self.n_acc, "rejected": self.n_rej,
                "accept_rate": self.n_acc / max(self.n_acc + self.n_rej, 1), "merges": self.n_merge,
                "pruned": self.n_prune, "theta": self.theta, "lambda": LAMS[self.lam_i],
                "live_roles_by_kind": {["R1", "R2", "P1", "P2", "P3", "CONJ"][k]: v for k, v in kinds.items()},
                "instances": len(self.inst)}

    # ------------------------------------------------------------------ convenience
    def read_doc(self, toks, learn=True):
        """Read one article; returns list of P(w)."""
        self.new_doc(learn)
        out = []
        for w in toks:
            out.append(self.step(int(w), learn))
        return out
