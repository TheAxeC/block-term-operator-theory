"""Per-axis formats of a d-dimensional spectral weight: Jacobian ranks at block-term targets and one risk check.

The spectral weight of a layer with d Fourier axes is a tensor W in C^{C x C x m_1 x ... x m_d}, the
form the neuraloperator/tltorch libraries factorize (notes_library_formats.md). The per-axis formats,
each holomorphic in its complex factors (S = m_1 + ... + m_d, K = m_1 ... m_d):

  per-axis CP, rank T:           W = sum_t u_t (x) v_t (x) w_t^(1) (x) ... (x) w_t^(d)
  per-axis Tucker, (p, p, s):    W = G x_1 U x_2 V x_3 F^(1) ... x_{d+2} F^(d), core of order 2 + d
  per-axis TT, bonds b:          cores in the order (C_in, C_out, m_1, ..., m_d)
  block-term, per-axis profiles: W = sum_r (A_r G_r B_r^T) (x) a_r^(1) (x) ... (x) a_r^(d)
  block-term, joint profile:     W = sum_r (A_r G_r B_r^T) (x) c_r, c_r a free tensor over the grid

The script draws two targets per setting:
  (a) the per-axis block-term target, profiles c_r = a_r^(1) (x) ... (x) a_r^(d) (separable);
  (b) the joint-profile block-term target, c_r a random tensor over the grid.
It writes each target exactly in every format that can represent it (Tucker by HOSVD and TT by TT-SVD at
the target's own unfolding ranks), computes the complex Jacobian rank of vec(W) by autograd at the target
and at a generic point of the same format, and prints it beside the closed forms derived in
notes_per_axis_ranks.md, with the relative singular values on both sides of the cut. The flattened
formats of four_format_ordering.py at K = m_1 ... m_d are computed alongside for reference.

At one d = 2 setting it measures the least-squares excess risk n * risk / sigma^2 of the per-axis
block-term, Tucker and TT formats by the local Levenberg-Marquardt fit started at the target, in the model
of four_format_ordering.py (Assumption 1, every grid frequency an independent regression). CP gets
Jacobian ranks only: the local CP fit from the target is not a converged least-squares fit (it moves
along the GL(L)^R orbit), so its risk is not CP's risk.

Run:  python3 per_axis_ordering.py
"""
import string
import time

import numpy as np
import torch

from four_format_ordering import (REL_TOL, crandn, pack, unpack, draw_data, mean_se, paired_ratio,
                                  shapes as flat_shapes, weight as flat_weight, target_in as flat_target_in,
                                  generic_point as flat_generic_point)

torch.set_default_dtype(torch.float64)
SEED = 5151
UNFOLD_TOL = 1e-10            # relative singular-value cut for the unfolding ranks of a target
AXL = "efgh"                  # einsum letters of the frequency axes
RKL = "xyzw"                  # einsum letters of the Tucker frequency ranks
BND = "ABCDEFG"               # einsum letters of the TT bonds

# d = 2 settings (m_1, m_2, C, R, L) and d = 3 settings (m_1, m_2, m_3, C, R, L).
GRID = [((4, 3), 6, 2, 2), ((4, 4), 6, 2, 2), ((5, 3), 8, 2, 3), ((6, 4), 6, 3, 2),
        ((4, 3), 4, 2, 3),                         # RL = 6 > C = 4
        ((4, 2), 6, 3, 2),                         # m_2 = 2 < R = 3
        ((2, 2), 6, 3, 2),                         # m_1 = m_2 = 2 < R; profile condition fails
        ((2, 2), 3, 3, 2),                         # RL > C; profile and channel conditions both fail
        ((2, 2), 4, 3, 3),                         # RL > C; CP kernel count needs transversality
        ((3, 3, 2), 6, 2, 2), ((4, 3, 3), 6, 2, 2), ((3, 2, 2), 8, 2, 3),
        ((2, 2, 2), 6, 3, 2),                      # m_i = 2 < R = 3
        ((2, 2, 2), 3, 7, 2)]                      # block-term kernel count needs transversality
RISK_SETTING = ((4, 3), 6, 2, 2)
RISK_NS = [800, 3200]
RISK_SEEDS = 150
SIGMA = 0.1


# ---- closed forms (complex dimensions), derived in notes_per_axis_ranks.md ----
def tucker_dim(ns, rs):
    """Dimension of the tensors of multilinear rank exactly rs in C^{n_1 x ... x n_N}."""
    return int(np.prod(rs)) + sum(r * (n - r) for n, r in zip(ns, rs))


def tt_dim(ns, bs):
    """Dimension of the tensors of TT ranks exactly bs (bonds b_1..b_{N-1}) in C^{n_1 x ... x n_N}."""
    b = [1] + list(bs) + [1]
    return sum(b[k] * ns[k] * b[k + 1] for k in range(len(ns))) - sum(x * x for x in bs)


def conditions(ms, C, R, L):
    d, S, K = len(ms), sum(ms), int(np.prod(ms))
    return {"d": d, "S": S, "K": K,
            "c_prof": K - S + d - 1,          # codimension of the tangent space of the rank-one profiles
            "c_chan": (C - L) ** 2}           # codimension of the tangent space of the rank-L matrices


def kernel_count(N, dU, dV):
    """Extra kernel at the target: dim(U cap V) for subspaces U, V of C^N of dimensions dU, dV. It is at
    least max(0, dU + dV - N), with equality when U and V are transversal; the value is exact (no
    transversality needed) when U or V is 0 or the whole space."""
    exact = dU in (0, N) or dV in (0, N)
    return max(0, dU + dV - N), exact


def bt_formula(ms, C, R, L):
    """Block-term with per-axis profiles over the axes ms (ms = (K,) is the flattened block-term)."""
    c = conditions(ms, C, R, L)
    if R > c["K"] or R > C * C:
        return None, True
    N = R * (R - 1)
    kap, exact = kernel_count(N, R * max(0, R - 1 - c["c_prof"]), R * max(0, R - 1 - c["c_chan"]))
    return R * (L * (2 * C - L) + c["S"] - c["d"]) - kap, exact


def cp_formula(ms, C, R, L):
    """CP of rank RL with per-axis profiles over the axes ms at the block-term target (ms = (K,) flattened)."""
    c = conditions(ms, C, R, L)
    RL = R * L
    if R > c["K"] or RL > C * C:
        return None, True
    N = RL * (R - 1)
    kap, exact = kernel_count(N, RL * max(0, R - 1 - c["c_prof"]), R * max(0, (R - 1) * L - c["c_chan"]))
    return RL * (2 * C - L + c["S"] - c["d"]) - kap, exact


def pa_ranks(ms, C, R, L, joint):
    """Predicted unfolding ranks of the target: Tucker (p, p, s_1..s_d) and TT bonds (b_1..b_{d+1})."""
    K = int(np.prod(ms))
    p = min(R * L, C)
    if joint:
        s = [min(m, R * K // m) for m in ms]
    else:
        s = [min(R, m) for m in ms]
    bonds = [p, min(R, K)]
    for q in range(1, len(ms)):
        Pl, Pr = int(np.prod(ms[:q])), int(np.prod(ms[q:]))
        bonds.append(min(R * min(Pl, Pr), Pr) if joint else min(R, Pr))
    return [p, p] + s, bonds


def closed_forms(ms, C, R, L, joint=False):
    """Closed-form Jacobian ranks at the target, and at a generic point under the key '<format> generic'
    where the two differ, with the set of formats whose value assumes transversality (see kernel_count)."""
    K = int(np.prod(ms))
    RL = R * L
    p = min(RL, C)
    trk, bonds = pa_ranks(ms, C, R, L, joint)
    ns = [C, C] + list(ms)
    bt_flat, ex_bf = bt_formula((K,), C, R, L)
    cp_flat, ex_cf = cp_formula((K,), C, R, L)
    out = {
        "BT-joint": bt_flat,
        "Tucker-pa": tucker_dim(ns, trk),
        "TT-pa": tt_dim(ns, bonds),
        "flat-BT": bt_flat,
        "flat-Tucker": tucker_dim([K, C, C], [R, p, p]),
        "flat-TT": tt_dim([K, C, C], [R, p]),
        "flat-CP": cp_flat,
        "flat-CP generic": min(RL * (2 * C + K - 2), C * C * K),
    }
    transversal = set()
    if not ex_bf:
        transversal |= {"BT-joint", "flat-BT"}
    if not ex_cf:
        transversal.add("flat-CP")
    if not joint:
        out["BT-pa"], ex_b = bt_formula(ms, C, R, L)
        out["CP-pa"], ex_c = cp_formula(ms, C, R, L)
        out["CP-pa generic"] = min(RL * (2 * C + sum(ms) - len(ms) - 1), C * C * K)
        if not ex_b:
            transversal.add("BT-pa")
        if not ex_c:
            transversal.add("CP-pa")
    out["transversal"] = transversal
    return out


def gap_forms(ms, C, R, L):
    """The simplified gaps over per-axis block-term, valid for RL <= C and R <= m_i for every i."""
    d, S = len(ms), sum(ms)
    if not (R * L <= C and all(R <= m for m in ms)):
        return None
    return {"CP-pa": R * (L - 1) * (S - d),
            "TT-pa": R * (R - 1) * (L * (C - L) + S - ms[-1] - d),
            "Tucker-pa": R * L * L * (R ** (d + 1) - 2 * R + 1) - d * R * (R - 1)}


# ---- per-axis formats: factor shapes and W(factors), W of shape (C, C, m_1, ..., m_d) ----
def pa_shapes(fmt, ms, C, R, L, trk=None, bonds=None):
    RL = R * L
    if fmt == "BT-pa":
        return [(R, C, L), (R, C, L), (R, L, L)] + [(R, m) for m in ms]
    if fmt == "BT-joint":
        return [(R, C, L), (R, C, L), (R, L, L), (R, *ms)]
    if fmt == "CP-pa":
        return [(C, RL), (C, RL)] + [(m, RL) for m in ms]
    if fmt == "Tucker-pa":
        return [tuple(trk), (C, trk[0]), (C, trk[1])] + [(m, s) for m, s in zip(ms, trk[2:])]
    if fmt == "TT-pa":
        b = list(bonds)
        out = [(C, b[0]), (b[0], C, b[1])]
        for q in range(len(ms) - 1):
            out.append((b[q + 1], ms[q], b[q + 2]))
        out.append((b[-1], ms[-1]))
        return out
    raise ValueError(fmt)


def pa_weight(fmt, f, d):
    ax = AXL[:d]
    out = "ij" + ax
    if fmt in ("BT-pa", "BT-joint"):
        A, B, G = f[:3]
        E = torch.einsum("ril,rln,rjn->rij", A, G, B)
        if fmt == "BT-joint":
            return torch.einsum("rij,r" + ax + "->" + out, E, f[3])
        return torch.einsum("rij," + ",".join("r" + a for a in ax) + "->" + out, E, *f[3:])
    if fmt == "CP-pa":
        return torch.einsum("it,jt," + ",".join(a + "t" for a in ax) + "->" + out, *f)
    if fmt == "Tucker-pa":
        rk = RKL[:d]
        spec = "ab" + rk + ",ia,jb," + ",".join(a + r for a, r in zip(ax, rk)) + "->" + out
        return torch.einsum(spec, *f)
    if fmt == "TT-pa":
        b = BND[:d + 1]
        terms = ["i" + b[0], b[0] + "j" + b[1]]
        for q in range(d - 1):
            terms.append(b[q + 1] + ax[q] + b[q + 2])
        terms.append(b[d] + ax[d - 1])
        return torch.einsum(",".join(terms) + "->" + out, *f)
    raise ValueError(fmt)


def jac_rank_fn(fn, theta):
    """Complex Jacobian rank of the holomorphic map theta -> fn(theta) (packed real and imaginary parts),
    with the relative singular values on both sides of the cut."""
    def wr(th):
        W = fn(th)
        return torch.cat([W.real.reshape(-1), W.imag.reshape(-1)])
    J = torch.autograd.functional.jacobian(wr, theta, vectorize=True)
    sv = torch.linalg.svdvals(J)
    rel = sv / sv[0]
    r = int((rel > REL_TOL).sum())
    assert r % 2 == 0, r
    above = rel[r - 1].item()
    below = rel[r].item() if r < len(rel) else 0.0
    return r // 2, above, below


def numrank(M):
    sv = torch.linalg.svdvals(M)
    return int((sv / sv[0] > UNFOLD_TOL).sum())


def unfold(W, modes):
    """Matrix with rows indexed by `modes` (in order) and columns by the remaining modes (in order)."""
    rest = [m for m in range(W.dim()) if m not in modes]
    P = W.permute(*modes, *rest)
    rows = int(np.prod([W.shape[m] for m in modes]))
    return P.reshape(rows, -1)


def hosvd(W, rs):
    """Exact Tucker representation of W at multilinear rank rs: orthonormal factors, core W x_n F_n^H."""
    Fs = []
    for n, r in enumerate(rs):
        U, _, _ = torch.linalg.svd(unfold(W, [n]), full_matrices=False)
        Fs.append(U[:, :r].clone())
    core = W
    for n, F in enumerate(Fs):
        core = torch.tensordot(core, F.conj(), dims=([0], [0]))   # contracts mode n, appends rank mode last
    return [core, Fs[0], Fs[1]] + Fs[2:]


def tt_svd(W, bonds):
    """Exact TT representation of W at bonds b_1..b_{N-1} by sequential SVD, cores in mode order."""
    ns = list(W.shape)
    cores = []
    M = W.reshape(ns[0], -1)
    prev = 1
    for k, b in enumerate(bonds):
        U, s, Vh = torch.linalg.svd(M, full_matrices=False)
        U, s, Vh = U[:, :b], s[:b], Vh[:b]
        cores.append(U.reshape(prev, ns[k], b) if k > 0 else U.clone())
        M = (s[:, None].to(Vh.dtype) * Vh).reshape(b * ns[k + 1], -1)
        prev = b
    cores.append(M.reshape(prev, ns[-1]))
    return cores


# ---- targets ----
def make_target(gen, ms, C, R, L, joint):
    A, B, G = crandn(gen, R, C, L), crandn(gen, R, C, L), crandn(gen, R, L, L)
    if joint:
        return {"A": A, "B": B, "G": G, "P": crandn(gen, R, *ms), "prof": None}
    prof = [crandn(gen, R, m) for m in ms]
    P = prof[0]
    for a in prof[1:]:
        P = torch.einsum("r...,rm->r...m", P, a)
    return {"A": A, "B": B, "G": G, "P": P, "prof": prof}


def target_factors(fmt, tg, W0, ms, C, R, L, trk, bonds):
    A, B, G = tg["A"], tg["B"], tg["G"]
    if fmt == "BT-pa":
        return [A.clone(), B.clone(), G.clone()] + [a.clone() for a in tg["prof"]]
    if fmt == "BT-joint":
        return [A.clone(), B.clone(), G.clone(), tg["P"].clone()]
    if fmt == "CP-pa":                                   # the L terms of block r share the profile of block r
        AG = torch.einsum("ril,rln->rin", A, G)
        Ucat = AG.permute(1, 0, 2).reshape(C, R * L)
        Vcat = B.permute(1, 0, 2).reshape(C, R * L)
        return [Ucat, Vcat] + [a.T.repeat_interleave(L, dim=1) for a in tg["prof"]]
    if fmt == "Tucker-pa":
        return hosvd(W0, trk)
    if fmt == "TT-pa":
        return tt_svd(W0, bonds)
    raise ValueError(fmt)


def flat_kcc(W):
    """(C, C, m_1, ..., m_d) to the flattened (K, C, C) of four_format_ordering.py, k in C order over the axes."""
    d = W.dim() - 2
    C = W.shape[0]
    return W.permute(*range(2, 2 + d), 0, 1).reshape(-1, C, C)


def rank_table(ms, C, R, L, gen, joint):
    d, K = len(ms), int(np.prod(ms))
    tg = make_target(gen, ms, C, R, L, joint)
    bt = [tg["A"], tg["B"], tg["G"], tg["P"].reshape(R, K)]
    W0 = pa_weight("BT-joint", [tg["A"], tg["B"], tg["G"], tg["P"]], d)
    trk, bonds = pa_ranks(ms, C, R, L, joint)
    meas_trk = [numrank(unfold(W0, [n])) for n in range(d + 2)]
    meas_bonds = [numrank(unfold(W0, list(range(q + 1)))) for q in range(d + 1)]
    scale = W0.abs().max().item()
    res = {"trk": trk, "bonds": bonds, "meas_trk": meas_trk, "meas_bonds": meas_bonds}
    fmts = ["BT-joint", "Tucker-pa", "TT-pa"] if joint else ["BT-pa", "CP-pa", "Tucker-pa", "TT-pa", "BT-joint"]
    for fmt in fmts:
        shp = pa_shapes(fmt, ms, C, R, L, trk, bonds)
        ft = target_factors(fmt, tg, W0, ms, C, R, L, trk, bonds)
        assert [tuple(x.shape) for x in ft] == [tuple(s) for s in shp], (fmt, [x.shape for x in ft], shp)
        err = (pa_weight(fmt, ft, d) - W0).abs().max().item()
        assert err < 1e-10 * scale, (fmt, err)
        fn = lambda th, fmt=fmt, shp=shp: pa_weight(fmt, unpack(th, shp), d)
        rt, at, bt_ = jac_rank_fn(fn, pack(ft))
        rg, ag, bg = jac_rank_fn(fn, pack([crandn(gen, *s) for s in shp]))
        res[fmt] = {"target": rt, "generic": rg, "params": sum(int(np.prod(s)) for s in shp),
                    "cut_target": (at, bt_), "cut_generic": (ag, bg)}
    Wf = flat_kcc(W0)
    for fmt in ["block-term", "Tucker", "TT", "CP"]:
        shp = flat_shapes(fmt, K, C, R, L)
        ft = flat_target_in(fmt, bt, K, C, R, L)
        err = (flat_weight(fmt, ft) - Wf).abs().max().item()
        assert err < 1e-10 * scale, ("flat " + fmt, err)
        fn = lambda th, fmt=fmt, shp=shp: flat_weight(fmt, unpack(th, shp))
        rt, at, bt_ = jac_rank_fn(fn, pack(ft))
        rg, ag, bg = jac_rank_fn(fn, pack(flat_generic_point(fmt, gen, K, C, R, L)))
        name = "flat-BT" if fmt == "block-term" else "flat-" + fmt
        res[name] = {"target": rt, "generic": rg, "params": len(pack(ft)) // 2,
                     "cut_target": (at, bt_), "cut_generic": (ag, bg)}
    if joint:
        M = unfold(W0, [0, 2])                       # rows (i, k_1), columns (j, k_2, ..., k_d)
        res["cp_bound"] = numrank(M)
        m1, rest = ms[0], K // ms[0]
        res["cp_bound_formula"] = min(R * L * min(m1, rest), C * m1, C * rest)
    return res


def verdict(measured, formula):
    if formula is None:
        return "no formula (conditions fail)"
    return "agrees" if measured == formula else "DISAGREES"


def fmt_cut(c):
    return f"{c[0]:.1e} | {c[1]:.1e}"


def print_setting(ms, C, R, L, gen):
    c = conditions(ms, C, R, L)
    d, S, K = c["d"], c["S"], c["K"]
    RL = R * L
    tag = f"m={ms} C={C} R={R} L={L} (d={d}, K={K}, S={S}, RL={RL}{' <= C' if RL <= C else ' > C'})"
    print(f"\n=== {tag}")
    fb, fc = bt_formula(ms, C, R, L)[0], cp_formula(ms, C, R, L)[0]
    kern_bt = "no formula (R > K or R > C^2)" if fb is None else R * (L * (2 * C - L) + S - d) - fb
    kern_cp = "no formula (R > K or RL > C^2)" if fc is None else R * L * (2 * C - L + S - d) - fc
    print(f"  conditions: c_prof = K-S+d-1 = {c['c_prof']}, c_chan = (C-L)^2 = {c['c_chan']}, R-1 = {R-1}, "
          f"(R-1)L = {(R-1)*L}; extra kernel at the per-axis target: block-term {kern_bt}, CP {kern_cp}")
    summary = {}
    for joint in (False, True):
        res = rank_table(ms, C, R, L, gen, joint)
        cf = closed_forms(ms, C, R, L, joint)
        name = "joint-profile block-term target" if joint else "per-axis block-term target"
        print(f"  -- {name}: Tucker ranks predicted {res['trk']} measured {res['meas_trk']} "
              f"({verdict(res['meas_trk'], res['trk'])}); TT bonds predicted {res['bonds']} measured "
              f"{res['meas_bonds']} ({verdict(res['meas_bonds'], res['bonds'])})")
        print(f"     {'format':12s} {'params':>6s} {'target':>7s} {'formula':>7s} {'generic':>7s} {'formula':>7s}"
              f"  {'SV at cut (target)':>19s}  {'SV at cut (generic)':>19s}  verdict")
        fmts = (["BT-joint", "Tucker-pa", "TT-pa"] if joint else ["BT-pa", "CP-pa", "Tucker-pa", "TT-pa", "BT-joint"]) \
            + ["flat-BT", "flat-Tucker", "flat-TT", "flat-CP"]
        for fmt in fmts:
            m = res[fmt]
            ft = cf[fmt]
            fg = cf.get(fmt + " generic", ft)
            vt, vg = verdict(m["target"], ft), verdict(m["generic"], fg)
            if fmt in cf["transversal"]:
                vt += " (formula assumes transversality)"
                if fmt + " generic" not in cf:
                    vg += " (formula assumes transversality)"
            fts = "-" if ft is None else str(ft)
            fgs = "-" if fg is None else str(fg)
            print(f"     {fmt:12s} {m['params']:6d} {m['target']:7d} {fts:>7s} {m['generic']:7d} {fgs:>7s}"
                  f"  {fmt_cut(m['cut_target']):>19s}  {fmt_cut(m['cut_generic']):>19s}  target {vt}, generic {vg}")
        if joint:
            print(f"     per-axis CP of rank RL = {RL} and per-axis block-term (R, L) = ({R}, {L}) cannot represent "
                  f"this target: the (i, k_1) | (j, k_2..k_d) unfolding has rank {res['cp_bound']} (expected "
                  f"min(RL min(m_1, K/m_1), C m_1, C K/m_1) = {res['cp_bound_formula']}, "
                  f"{verdict(res['cp_bound'], res['cp_bound_formula'])}), and every per-axis CP of rank T has that "
                  f"rank <= T, every per-axis block-term (R, L) <= RL; "
                  + ("so neither represents it." if res["cp_bound"] > RL else
                     "this bound does not decide whether they represent it here, and no comparison with them is made."))
        else:
            summary = res
    res = summary
    dt = {f: res[f]["target"] for f in ["BT-pa", "CP-pa", "Tucker-pa", "TT-pa"]}
    cf = closed_forms(ms, C, R, L, False)
    order = sorted(dt, key=lambda f: (dt[f], f))
    txt = f"{order[0]} {dt[order[0]]}"
    for a, b in zip(order, order[1:]):
        txt += (" < " if dt[b] > dt[a] else " = ") + f"{b} {dt[b]}"
    print("  ordering at the per-axis target: " + txt)
    gf = gap_forms(ms, C, R, L)
    parts = []
    for f in ["CP-pa", "TT-pa", "Tucker-pa"]:
        g = dt[f] - dt["BT-pa"]
        if gf is not None:
            parts.append(f"{f} {g} (simplified gap {gf[f]}, {verdict(g, gf[f])})")
        elif cf[f] is not None and cf["BT-pa"] is not None:
            parts.append(f"{f} {g} (difference of closed forms {cf[f] - cf['BT-pa']}, {verdict(g, cf[f] - cf['BT-pa'])})")
        else:
            parts.append(f"{f} {g} (no closed form)")
    print("  gaps over BT-pa at the target: " + "; ".join(parts))
    print(f"  flattened at K={K} for reference (at the same target): block-term {res['flat-BT']['target']}, "
          f"Tucker {res['flat-Tucker']['target']}, TT {res['flat-TT']['target']}, CP {res['flat-CP']['target']}")
    return dt


# ---- local least-squares fit (Levenberg-Marquardt, the approach of four_format_ordering.lm_fit) ----
def lm_fit_fn(wfn, theta0, What, Lchol, iters=60):
    def resid(th):
        D = torch.einsum("kij,kjm->kim", wfn(th) - What, Lchol)
        return torch.cat([D.real.reshape(-1), D.imag.reshape(-1)])

    th = theta0.clone()
    r = resid(th)
    loss = float(r @ r)
    lam = 1e-6
    n_it = 0
    for n_it in range(1, iters + 1):
        J = torch.autograd.functional.jacobian(resid, th, vectorize=True)
        g = J.T @ r
        H = J.T @ J
        dmax = H.diagonal().max()
        accepted = False
        while lam < 1e8:
            step = torch.linalg.solve(H + lam * dmax * torch.eye(H.shape[0]), g)
            th_new = th - step
            r_new = resid(th_new)
            loss_new = float(r_new @ r_new)
            if loss_new <= loss:
                accepted = True
                break
            lam *= 10.0
        if not accepted:
            break
        rel_change = (loss - loss_new) / max(loss, 1e-300)
        th, r, loss = th_new, r_new, loss_new
        lam = max(lam / 10.0, 1e-12)
        if rel_change < 1e-13:
            break
    return th, n_it


def risk_check():
    ms, C, R, L = RISK_SETTING
    d, K = len(ms), int(np.prod(ms))
    gen = torch.Generator().manual_seed(SEED + 991)
    tg = make_target(gen, ms, C, R, L, joint=False)
    W0 = pa_weight("BT-joint", [tg["A"], tg["B"], tg["G"], tg["P"]], d)
    W0f = flat_kcc(W0)
    trk, bonds = pa_ranks(ms, C, R, L, False)
    fmts = ["BT-pa", "Tucker-pa", "TT-pa"]
    start, wfns, ranks = {}, {}, {}
    for fmt in fmts:
        shp = pa_shapes(fmt, ms, C, R, L, trk, bonds)
        ft = target_factors(fmt, tg, W0, ms, C, R, L, trk, bonds)
        start[fmt] = pack(ft)
        wfns[fmt] = lambda th, fmt=fmt, shp=shp: flat_kcc(pa_weight(fmt, unpack(th, shp), d))
        fn = lambda th, fmt=fmt, shp=shp: pa_weight(fmt, unpack(th, shp), d)
        ranks[fmt] = jac_rank_fn(fn, start[fmt])[0]
    t0 = time.time()
    acc = {fmt: {n: [] for n in RISK_NS} for fmt in fmts}
    its = {fmt: 0 for fmt in fmts}
    for n in RISK_NS:
        for s in range(RISK_SEEDS):
            What, Lchol = draw_data(W0f, n, s, SIGMA)
            for fmt in fmts:
                th, it = lm_fit_fn(wfns[fmt], start[fmt], What, Lchol)
                its[fmt] = max(its[fmt], it)
                D = wfns[fmt](th) - W0f
                acc[fmt][n].append(float((D.abs() ** 2).sum()))
    print(f"\nLeast-squares excess risk at the per-axis block-term target m={ms} C={C} R={R} L={L}, sigma={SIGMA}, "
          f"{RISK_SEEDS} seeds per n (local fit: Levenberg-Marquardt from the target's representation, at most "
          f"60 iterations; {time.time()-t0:.0f} s). n*risk/sigma^2 +/- s.e.:")
    print("  n     " + "  ".join(f"{f:>16s}" for f in fmts))
    for n in RISK_NS:
        row = []
        for f in fmts:
            m, se = mean_se(np.array(acc[f][n]) * n / SIGMA ** 2)
            row.append(f"{m:9.2f} +/- {se:4.2f}")
        print(f"  {n:<5d} " + "  ".join(row))
    print("  Jacobian rank at this target: " + ", ".join(f"{f} {ranks[f]}" for f in fmts)
          + f"; largest number of iterations used: " + ", ".join(f"{f} {its[f]}" for f in fmts))
    n = RISK_NS[-1]
    for f in ["Tucker-pa", "TT-pa"]:
        r, se = paired_ratio(acc[f][n], acc["BT-pa"][n])
        print(f"  risk ratio {f} / BT-pa at n={n}: {r:.3f} +/- {se:.3f} (rank ratio {ranks[f]/ranks['BT-pa']:.3f}; "
              f"paired over seeds, delta-method s.e.)")
    print("  CP: Jacobian ranks only. The local CP fit from the target is not a converged least-squares fit (in the "
          "flattened case Levenberg-Marquardt from the target keeps lowering the objective along the GL(L)^R orbit), "
          "so its risk is not reported as CP's risk.")


def main():
    t0 = time.time()
    gen = torch.Generator().manual_seed(SEED)
    print(f"Complex Jacobian ranks of the per-axis formats (relative SV cut {REL_TOL:g}; unfolding-rank cut "
          f"{UNFOLD_TOL:g}). Formats: BT-pa block-term with per-axis profiles, CP-pa per-axis CP of rank RL, "
          f"Tucker-pa per-axis Tucker at the target's multilinear rank, TT-pa per-axis TT at the target's TT ranks "
          f"(cores C_in, C_out, m_1, ..., m_d), BT-joint block-term with a joint profile; flat-* the flattened "
          f"formats of four_format_ordering.py at K = m_1 ... m_d. A '-' formula: the format's closed form is not "
          f"claimed there (its conditions fail).")
    for ms, C, R, L in GRID:
        print_setting(ms, C, R, L, gen)
    risk_check()
    print(f"\ntotal {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
