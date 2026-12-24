"""XCR: cross-cycle habit contraction (Brain(sleep_habit_contract=True), default OFF; brain/research/2026-12-24-multinight-collapse.md,
_scratch_mn/R2_DESIGN.md "B2 M2-XCR").

The night runs as CYCLES of replay over DISJOINT content (permanent texts in every cycle). Per (layer, proj) of the
channel-mix adapter product W = A B, D_k is the change of W over cycle k and M = mean_k D_k. What every cycle writes whatever
the content is, is habit:
    rho  = ||M||^2 / mean_k ||D_k||^2         (1/K for unrelated changes, 1 for the same change every cycle)
    rho~ = clip((rho - 1/K) / (1 - 1/K), 0, 1)
    P_out = projector on the top-R right (output-side) singular vectors of M (R = adapter rank)
    after the night: B <- B (I - rho~ P_out).
No host coefficient: the only parameter is the measured consistency. Pure functions (no RNG, no Brain state)."""
import torch


def common_mode(deltas, rank=8):
    """deltas: list of K equally shaped matrices D_k. Returns dict(rho, rho_t, vh (<=rank x out), m_sq, d_sq)."""
    K = len(deltas)
    Ds = [d.double() for d in deltas]
    M = sum(Ds) / K
    d_sq = sum(float((d * d).sum()) for d in Ds) / K
    m_sq = float((M * M).sum())
    rho = m_sq / d_sq if d_sq > 0 else 0.0
    rho_t = min(max((rho - 1.0 / K) / (1.0 - 1.0 / K), 0.0), 1.0)
    vh = torch.linalg.svd(M, full_matrices=False)[2][:rank] if m_sq > 0 else M.new_zeros((0, M.shape[1]))
    return {"rho": rho, "rho_t": rho_t, "vh": vh, "m_sq": m_sq, "d_sq": d_sq}


def common_mode_factored(facts, rank=8):
    """Same as common_mode, with each D_k given as a factor pair (U_k n x r_k, V_k r_k x m): D_k = U_k V_k. No dense n x m
    matrix is formed (norms by the Gram trace, the SVD of M by two thin QRs and a small SVD)."""
    K = len(facts)
    F = [(u.double(), v.double()) for u, v in facts]
    d_sq = sum(float(((u.T @ u) * (v @ v.T)).sum()) for u, v in F) / K
    Uc, Vc = torch.cat([u / K for u, _ in F], 1), torch.cat([v for _, v in F], 0)
    m_sq = float(((Uc.T @ Uc) * (Vc @ Vc.T)).sum())
    rho = m_sq / d_sq if d_sq > 0 else 0.0
    rho_t = min(max((rho - 1.0 / K) / (1.0 - 1.0 / K), 0.0), 1.0)
    if m_sq > 0:
        Qa, Ra = torch.linalg.qr(Uc)
        Qb, Rb = torch.linalg.qr(Vc.T)
        vh = (torch.linalg.svd(Ra @ Rb.T, full_matrices=False)[2] @ Qb.T)[:rank]
    else:
        vh = Vc.new_zeros((0, Vc.shape[1]))
    return {"rho": rho, "rho_t": rho_t, "vh": vh, "m_sq": m_sq, "d_sq": d_sq}


def products(plastic):
    """{(layer, proj): (A, B)} cloned to the CPU (float32)."""
    out = {}
    for s in plastic.A_k:
        for pr in ("k", "v"):
            out[(s, pr)] = (getattr(plastic, f"A_{pr}")[s].detach().float().cpu().clone(),
                            getattr(plastic, f"B_{pr}")[s].detach().float().cpu().clone())
    return out


def cycle_common_modes(snaps, rank=8):
    """snaps: [products before, after cycle 1, ..., after cycle K]. Per key the common mode of the K cycle changes."""
    res = {}
    for key in snaps[0]:
        W = [s[key] for s in snaps]   # (A, B); D_i = A_{i+1} B_{i+1} - A_i B_i = [A_{i+1}, -A_i] [B_{i+1}; B_i]
        res[key] = common_mode_factored([(torch.cat([W[i + 1][0], -W[i][0]], 1), torch.cat([W[i + 1][1], W[i][1]], 0))
                                         for i in range(len(W) - 1)], rank)
    return res


@torch.no_grad()
def contract(plastic, modes, scale=None):
    """B <- B (I - c P_out) per key; c = the key's rho~ (scale=None) or the given scalar. Returns the record."""
    rec = []
    for (s, pr), m in modes.items():
        B = getattr(plastic, f"B_{pr}")[s]
        c = m["rho_t"] if scale is None else float(scale)
        if c > 0 and m["vh"].shape[0] > 0:
            V = m["vh"].to(B.device, torch.float32)
            B.copy_((B.float() - c * (B.float() @ V.T) @ V).to(B.dtype))
        rec.append({"layer": s, "proj": pr, "rho": m["rho"], "rho_t": m["rho_t"], "c": c})
    return rec


def summary(modes):
    """norm^2-weighted overall rho and rho~ plus the per-layer table."""
    tot_d = sum(m["d_sq"] for m in modes.values())
    tot_m = sum(m["m_sq"] for m in modes.values())
    K = None
    return {"rho_overall": tot_m / tot_d if tot_d > 0 else 0.0,
            "rho_t_weighted": sum(m["rho_t"] * m["d_sq"] for m in modes.values()) / tot_d if tot_d > 0 else 0.0,
            "rho_t_mean": sum(m["rho_t"] for m in modes.values()) / max(len(modes), 1),
            "per_key": {f"{s}.{pr}": {"rho": m["rho"], "rho_t": m["rho_t"], "d_sq": m["d_sq"]} for (s, pr), m in modes.items()}}
