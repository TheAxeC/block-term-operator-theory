"""Four-format ordering at a block-term target: Jacobian ranks and least-squares excess risks.

The spectral weight is W in C^{K x C x C}, with W[k] the C x C channel matrix at retained frequency k.
The four parametrizations compared, each holomorphic in its complex factors:

  CP, rank RL:              W[k]     = sum_t w_t[k] u_t v_t^T
  Tucker, rank (R, RL, RL): W[k,i,j] = sum_{a,b,c} G[a,b,c] F[k,a] U[i,b] V[j,c]
  TT, ranks (R, RL):        W[k,i,j] = sum_{a,b} F[k,a] G2[a,i,b] G3[b,j]
  block-term (R, L):        W[k]     = sum_r c_r[k] A_r G_r B_r^T, profile c_r free over all K

The estimation dimension of a format at a point is the rank of the Jacobian of vec(W) with respect to
the factors, as a complex dimension (the real Jacobian over real and imaginary parts, whose rank is
twice the complex rank for a holomorphic map, is halved). The script computes it by autograd

  (a) at a block-term target, a random free-profile block-term weight written exactly in each format;
  (b) at a generic point of each format (random factors of that format).

It compares the measured ranks with the closed forms (complex dimensions)

  block-term          R (L (2C - L) + K - 1)
  CP generic          RL (2C + K - 2)
  CP at the target    RL (2C + K - 2) - RL (L - 1)
  Tucker (R,RL,RL)    R (RL)^2 + RK + 2C RL - R^2 - 2 (RL)^2
  TT (R,RL)           RK + R C RL + RL C - R^2 - (RL)^2

and then measures the least-squares excess risk of each format at the block-term target in the model
of Assumption 1: n i.i.d. input functions with complex Gaussian spectral coefficients x_i[k] in C^C
(E x x^H = I at every frequency), outputs y_i[k] = W[k] x_i[k] + noise with E|noise|^2 = sigma^2 per
coordinate. Each format is fitted by Levenberg-Marquardt started at the target (the local fit, at most
60 iterations); the excess risk is the population prediction risk sum_k ||W_hat[k] - W*[k]||_F^2,
compared with sigma^2 dim / n.

For CP the script also computes, at the main setting,
  - the sharper lower bound sigma^2 E sup_H ||Pi_{V_H} Z||^2 on the CP limit risk, the supremum over
    the Jacobian ranges V_H at the representations H in GL(L)^R of the target (multi-start L-BFGS in H);
  - the global CP least-squares fit: complex Levenberg-Marquardt from the target, from starts spread
    along the GL(L)^R orbit, from one orbit start chosen by the bound's maximizer, and from random
    starts, keeping the smallest objective; reported beside the local fit on the same data.
The global part is expensive and runs as a SLURM array; the main run reads its merged results.

Run:
  python3 four_format_ordering.py                                  ranks, local fit, figure (+ merged global)
  python3 four_format_ordering.py --reduced                        everything at reduced size, no figure
  python3 four_format_ordering.py --global-task I --num-tasks N    one array task of the global part
  python3 four_format_ordering.py --merge --num-tasks N            merge the task files
Writes figures/fig_ordering.pdf (main run only).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
SEED = 4242
REL_TOL = 1e-9
COL = {"block-term": "#009E73", "Tucker": "#E69F00", "TT": "#56B4E9", "CP": "#CC79A7"}
FORMATS = ["block-term", "Tucker", "TT", "CP"]


def crandn(gen, *shape):
    return torch.complex(torch.randn(*shape, generator=gen), torch.randn(*shape, generator=gen)) / np.sqrt(2)


# ---- closed-form complex dimensions ----
def formula_dims(K, C, R, L):
    RL = R * L
    return {
        "block-term": R * (L * (2 * C - L) + K - 1),
        "Tucker": R * RL * RL + R * K + 2 * C * RL - R * R - 2 * RL * RL,
        "TT": R * K + R * C * RL + RL * C - R * R - RL * RL,
        "CP": RL * (2 * C + K - 2),
        "CP@target": RL * (2 * C + K - 2) - RL * (L - 1),
    }


# ---- the four parametrizations: factor shapes and W(factors) ----
def shapes(fmt, K, C, R, L):
    RL = R * L
    if fmt == "CP":
        return [(C, RL), (C, RL), (K, RL)]
    if fmt == "Tucker":
        return [(R, RL, RL), (K, R), (C, RL), (C, RL)]
    if fmt == "TT":
        return [(K, R), (R, C, RL), (RL, C)]
    if fmt == "block-term":
        return [(R, C, L), (R, C, L), (R, L, L), (R, K)]
    raise ValueError(fmt)


def weight(fmt, f):
    if fmt == "CP":
        U, V, Wf = f
        return torch.einsum("it,jt,kt->kij", U, V, Wf)
    if fmt == "Tucker":
        G, F, U, V = f
        return torch.einsum("abc,ka,ib,jc->kij", G, F, U, V)
    if fmt == "TT":
        F, G2, G3 = f
        return torch.einsum("ka,aib,bj->kij", F, G2, G3)
    if fmt == "block-term":
        A, B, G, P = f
        E = torch.einsum("ril,rlm,rjm->rij", A, G, B)
        return torch.einsum("rk,rij->kij", P, E)
    raise ValueError(fmt)


def pack(f):
    return torch.cat([torch.cat([x.real.reshape(-1), x.imag.reshape(-1)]) for x in f])


def unpack(theta, shp):
    out, i = [], 0
    for s in shp:
        m = int(np.prod(s))
        re = theta[i:i + m]; i += m
        im = theta[i:i + m]; i += m
        out.append(torch.complex(re, im).reshape(s))
    return out


def w_real(fmt, theta, shp):
    W = weight(fmt, unpack(theta, shp))
    return torch.cat([W.real.reshape(-1), W.imag.reshape(-1)])


def jac_rank(fmt, theta, shp):
    """Complex Jacobian rank of vec(W) at theta, with the singular values on both sides of the cut."""
    J = torch.autograd.functional.jacobian(lambda th: w_real(fmt, th, shp), theta, vectorize=True)
    sv = torch.linalg.svdvals(J)
    rel = sv / sv[0]
    r = int((rel > REL_TOL).sum())
    above = rel[r - 1].item()
    below = rel[r].item() if r < len(rel) else 0.0
    return r, above, below


# ---- a block-term target written exactly in each format ----
def bt_target(gen, K, C, R, L):
    A, B = crandn(gen, R, C, L), crandn(gen, R, C, L)
    G, P = crandn(gen, R, L, L), crandn(gen, R, K)
    return [A, B, G, P]


def target_in(fmt, bt, K, C, R, L):
    A, B, G, P = bt
    RL = R * L
    if fmt == "block-term":
        return [x.clone() for x in bt]
    AG = torch.einsum("ril,rlm->rim", A, G)                    # A_r G_r, so E_r = (A_r G_r) B_r^T
    Ucat = AG.permute(1, 0, 2).reshape(C, RL)                   # column (r, l) is (A_r G_r)[:, l]
    Vcat = B.permute(1, 0, 2).reshape(C, RL)                    # column (r, l) is B_r[:, l]
    if fmt == "CP":                                             # the L terms of block r share c_r
        Wf = P.T.repeat_interleave(L, dim=1)                    # K x RL
        return [Ucat, Vcat, Wf]
    if fmt == "Tucker":                                         # block-diagonal core
        core = torch.zeros(R, RL, RL, dtype=torch.complex128)
        for r in range(R):
            for l in range(L):
                core[r, r * L + l, r * L + l] = 1.0
        return [core, P.T.clone(), Ucat, Vcat]
    if fmt == "TT":                                             # frequency bond R, channel bond RL
        G2 = torch.zeros(R, C, RL, dtype=torch.complex128)
        for r in range(R):
            G2[r, :, r * L:(r + 1) * L] = AG[r]
        return [P.T.clone(), G2, Vcat.T.clone()]
    raise ValueError(fmt)


def generic_point(fmt, gen, K, C, R, L):
    return [crandn(gen, *s) for s in shapes(fmt, K, C, R, L)]


def rank_table(K, C, R, L, gen):
    """Measured complex Jacobian ranks at the block-term target and at a generic point, per format."""
    bt = bt_target(gen, K, C, R, L)
    W0 = weight("block-term", bt)
    res = {}
    for fmt in FORMATS:
        shp = shapes(fmt, K, C, R, L)
        ft = target_in(fmt, bt, K, C, R, L)
        err = (weight(fmt, ft) - W0).abs().max().item()
        assert err < 1e-12, (fmt, err)
        rt, at, bt_ = jac_rank(fmt, pack(ft), shp)
        rg, ag, bg = jac_rank(fmt, pack(generic_point(fmt, gen, K, C, R, L)), shp)
        assert rt % 2 == 0 and rg % 2 == 0, (fmt, rt, rg)
        res[fmt] = {"target": rt // 2, "generic": rg // 2, "params": len(pack(ft)) // 2,
                    "cut_target": (at, bt_), "cut_generic": (ag, bg)}
    return res, bt


# ---- least-squares fit in the model of Assumption 1 ----
def lm_fit(fmt, theta0, shp, What, Lchol, iters=60):
    """Levenberg-Marquardt on sum_k ||(W(theta)[k] - What[k]) Lchol[k]||_F^2, which equals the
    least-squares loss sum_i sum_k ||y_i[k] - W(theta)[k] x_i[k]||^2 divided by n, up to a constant."""
    def resid(th):
        D = torch.einsum("kij,kjm->kim", weight(fmt, unpack(th, shp)) - What, Lchol)
        return torch.cat([D.real.reshape(-1), D.imag.reshape(-1)])

    th = theta0.clone()
    r = resid(th)
    loss = float(r @ r)
    lam = 1e-6
    for _ in range(iters):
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
    return th


def draw_seed(n, s):
    """Seed of the design and noise of seed s at sample size n, shared by the local and the global fit."""
    return SEED + 100003 * (s + 1) + 17 * n


def draw_data(W0, n, s, sigma):
    """One draw of Assumption 1 at the target W0: the per-frequency OLS estimate What and the Cholesky
    factor of the design Gram S/n, so the least-squares loss is sum_k ||(W[k] - What[k]) Lchol[k]||_F^2
    up to a constant."""
    K, C, _ = W0.shape
    gen = torch.Generator().manual_seed(draw_seed(n, s))
    X = crandn(gen, K, C, n)
    Y = torch.einsum("kij,kjn->kin", W0, X) + sigma * crandn(gen, K, C, n)
    S = torch.einsum("kin,kjn->kij", X, X.conj())                         # X X^H
    What = torch.einsum("kin,kjn->kij", Y, X.conj()) @ torch.linalg.inv(S)  # per-frequency OLS
    Lchol = torch.linalg.cholesky(S / n)                                  # S/n = Lchol Lchol^H
    return What, Lchol


def risk_experiment(K, C, R, L, sigma, ns, seeds, bt):
    """Mean least-squares excess risk of each format at the block-term target, per sample size, each
    format fitted by Levenberg-Marquardt started at the target (a local fit)."""
    W0 = weight("block-term", bt)
    start = {fmt: (pack(target_in(fmt, bt, K, C, R, L)), shapes(fmt, K, C, R, L)) for fmt in FORMATS}
    meas = {fmt: [] for fmt in FORMATS}
    sem = {fmt: [] for fmt in FORMATS}
    per_seed = {fmt: [] for fmt in FORMATS}
    for n in ns:
        acc = {fmt: [] for fmt in FORMATS}
        for s in range(seeds):
            What, Lchol = draw_data(W0, n, s, sigma)
            for fmt in FORMATS:
                th0, shp = start[fmt]
                th = lm_fit(fmt, th0, shp, What, Lchol)
                D = weight(fmt, unpack(th, shp)) - W0
                acc[fmt].append(float((D.abs() ** 2).sum()))
        for fmt in FORMATS:
            a = np.array(acc[fmt])
            meas[fmt].append(a.mean())
            sem[fmt].append(a.std(ddof=1) / np.sqrt(len(a)))
            per_seed[fmt].append(a)
    return meas, sem, per_seed


def paired_ratio(a, b):
    """Ratio of the means of two paired samples and its delta-method standard error."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    r = a.mean() / b.mean()
    d = (a - r * b) / b.mean()
    return r, d.std(ddof=1) / np.sqrt(len(d))


# ---- the global CP least-squares fit: complex Levenberg-Marquardt from many starts ----
#
# At a block-term target the CP representations of W* form the orbit (U_r H_r, V_r H_r^{-T}, c_r) with
# H_r in GL(L) for each block r. Each representation has its own Jacobian range V_H, and a local fit
# started at one representation estimates the projection onto that range only. The global fit runs
# Levenberg-Marquardt from starts spread along the orbit, from one start chosen on the orbit by the cone
# computation below, and from random starts, and keeps the fit with the smallest least-squares objective.

def np_crandn(rng, *shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def bt_numpy(bt):
    return [x.detach().numpy().astype(np.complex128) for x in bt]


def cp_on_orbit(bt_np, H):
    """CP factors (U, V, Wf) of the block-term target at the orbit point H (R x L x L): block r has
    channel vectors the columns of A_r G_r H_r and B_r H_r^{-T}, all sharing the profile c_r. Each pair
    (u_t, v_t) is rescaled to equal norms, which leaves W unchanged."""
    A, B, G, P = bt_np
    R, C, L = A.shape
    AG = np.einsum("ril,rlm->rim", A, G)
    U = np.concatenate([AG[r] @ H[r] for r in range(R)], axis=1)
    V = np.concatenate([B[r] @ np.linalg.inv(H[r]).T for r in range(R)], axis=1)
    Wf = np.repeat(P.T, L, axis=1)
    s = np.sqrt(np.linalg.norm(V, axis=0) / np.linalg.norm(U, axis=0))
    return U * s, V / s, Wf.copy()


def cp_W(U, V, Wf):
    return np.einsum("it,jt,kt->kij", U, V, Wf)


def cp_resid(U, V, Wf, What, Lc):
    return np.einsum("kij,kjm->kim", cp_W(U, V, Wf) - What, Lc).reshape(-1)


def cp_jac(U, V, Wf, Lc):
    """Complex Jacobian of cp_resid with respect to (vec U, vec V, vec Wf); the residual is holomorphic
    in the factors, so the Gauss-Newton normal matrix is J^H J."""
    K, T = Wf.shape
    C = U.shape[0]
    VL = np.einsum("jt,kjm->ktm", V, Lc)                       # (V_t^T Lc[k])[m]
    JU = np.zeros((K, C, C, C, T), dtype=np.complex128)        # axes (k, i, m, i', t)
    blk = np.einsum("kt,ktm->kmt", Wf, VL)
    for i in range(C):
        JU[:, i, :, i, :] = blk
    JV = np.einsum("kt,it,kjm->kimjt", Wf, U, Lc)               # axes (k, i, m, j, t)
    JW = np.zeros((K, C, C, K, T), dtype=np.complex128)        # axes (k, i, m, k', t)
    for k in range(K):
        JW[k, :, :, k, :] = np.einsum("it,tm->imt", U, VL[k])
    m = K * C * C
    return np.concatenate([JU.reshape(m, -1), JV.reshape(m, -1), JW.reshape(m, -1)], axis=1)


def cp_lm(U, V, Wf, What, Lc, iters):
    """Complex Levenberg-Marquardt on sum_k ||(W[k] - What[k]) Lc[k]||_F^2 over CP factors. Returns the
    fitted factors, the final objective and the number of iterations taken."""
    C, T = U.shape
    K = Wf.shape[0]
    sizes = [C * T, C * T, K * T]

    def split(x):
        a, b = sizes[0], sizes[0] + sizes[1]
        return x[:a].reshape(C, T), x[a:b].reshape(C, T), x[b:].reshape(K, T)

    x = np.concatenate([U.reshape(-1), V.reshape(-1), Wf.reshape(-1)])
    r = cp_resid(*split(x), What, Lc)
    loss = float(np.vdot(r, r).real)
    lam = 1e-6
    it = 0
    for it in range(1, iters + 1):
        J = cp_jac(*split(x), Lc)
        g = J.conj().T @ r
        Hm = J.conj().T @ J
        dmax = Hm.diagonal().real.max()
        accepted = False
        while lam < 1e8:
            step = np.linalg.solve(Hm + lam * dmax * np.eye(Hm.shape[0]), g)
            x_new = x - step
            r_new = cp_resid(*split(x_new), What, Lc)
            loss_new = float(np.vdot(r_new, r_new).real)
            if loss_new <= loss:
                accepted = True
                break
            lam *= 10.0
        if not accepted:
            break
        rel_change = (loss - loss_new) / max(loss, 1e-300)
        x, r, loss = x_new, r_new, loss_new
        lam = max(lam / 10.0, 1e-12)
        if rel_change < 1e-13:
            break
    U, V, Wf = split(x)
    return U, V, Wf, loss, it


def cp_random_start(rng, K, C, T, What, Lc):
    """Random unit-norm channel vectors, with the profiles then fitted by linear least squares."""
    U = np_crandn(rng, C, T)
    V = np_crandn(rng, C, T)
    U /= np.linalg.norm(U, axis=0)
    V /= np.linalg.norm(V, axis=0)
    M = np.einsum("it,jt->tij", U, V)
    Wf = np.zeros((K, T), dtype=np.complex128)
    for k in range(K):
        Phi = np.einsum("tij,jm->imt", M, Lc[k]).reshape(C * C, T)
        Wf[k] = np.linalg.lstsq(Phi, (What[k] @ Lc[k]).reshape(-1), rcond=None)[0]
    return U, V, Wf


# ---- the sharper CP bound: E sup_H ||Pi_{V_H} Z||^2 over the orbit ----
#
# The tangent cone of the CP class at W* contains the Jacobian range V_H at every representation H in
# GL(L)^R, so rho(Pi_cone Z)^2 >= sup_H rho(Pi_{V_H} Z)^2 pointwise, and the CP limit risk is at least
# sigma^2 E sup_H ||Pi_{V_H} z||^2 with z standard complex Gaussian (E|z_i|^2 = 1) in rho-orthonormal
# coordinates (rho_mu is the Frobenius norm at isotropic inputs). V_H splits as A + B'_H: A is the span
# of c_r (x) X with X tangent to the rank-L matrices at E_r, the same for every H; B'_H is the span of
# q (x) u_t v_t^T with q orthogonal to c_{r(t)}, the part of the profile directions outside A.

class Cone:
    def __init__(self, bt_np, Lc=None):
        A, B, G, P = bt_np
        R, C, L = A.shape
        K = P.shape[1]
        self.R, self.C, self.L, self.K = R, C, L, K
        AG = np.einsum("ril,rlm->rim", A, G)
        Lc = None if Lc is None else np.asarray(Lc)
        gens = []
        for r in range(R):
            for l in range(L):
                for i in range(C):
                    e = np.zeros(C)
                    e[i] = 1.0
                    for X in (np.outer(e, B[r][:, l]), np.outer(AG[r][:, l], e)):
                        Y = P[r][:, None, None] * X[None]
                        if Lc is not None:
                            Y = np.einsum("kij,kjm->kim", Y, Lc)
                        gens.append(Y.reshape(-1))
        Ug, sv, _ = np.linalg.svd(np.array(gens).T, full_matrices=False)
        dA = int((sv > 1e-9 * sv[0]).sum())
        assert dA == R * L * (2 * C - L), (dA, R * L * (2 * C - L))
        self.dA = dA
        perp = []
        for r in range(R):
            Q, _ = np.linalg.qr(np.concatenate([P[r][:, None], np_crandn(np.random.default_rng(r), K, K - 1)], 1))
            perp.append(Q[:, 1:])                                  # orthonormal basis of c_r^perp
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        self.QA = t(Ug[:, :dA])
        self.Pperp = t(np.stack(perp))                              # (R, K, K-1)
        self.AG, self.B = t(AG), t(B)
        self.Lc = None if Lc is None else t(Lc)
        self.nh = 2 * R * L * L

    def H_of(self, h):
        R, L = self.R, self.L
        m = R * L * L
        X = torch.complex(h[:m], h[m:]).reshape(R, L, L)
        return torch.eye(L, dtype=torch.complex128).expand(R, L, L) + X

    def value(self, h, zperp, zA2):
        H = self.H_of(h)
        U = self.AG @ H
        V = self.B @ torch.linalg.inv(H).transpose(-1, -2)
        M = torch.einsum("rcl,rdl->rlcd", U, V)                    # the RL rank-one terms
        cols = torch.einsum("rkj,rlcd->kcdrjl", self.Pperp, M)
        if self.Lc is not None:
            cols = torch.einsum("kcdrjl,kde->kcerjl", cols, self.Lc)
        Bm = cols.reshape(self.K * self.C * self.C, -1)
        Bp = Bm - self.QA @ (self.QA.conj().T @ Bm)
        b = Bm.conj().T @ zperp
        Gm = Bp.conj().T @ Bp
        return zA2 + torch.real(b.conj() @ torch.linalg.solve(Gm, b))

    def h_from_H(self, H):
        X = H - np.eye(self.L)[None]
        return np.concatenate([X.real.reshape(-1), X.imag.reshape(-1)])

    def maximize(self, z, rng, starts, max_iter=100):
        """sup over the orbit of ||Pi_{V_H} z||^2 from `starts` starts (the first at H = I, the others at
        random H with i.i.d. complex Gaussian entries). Returns the value at H = I, the best value, the
        best H and its condition numbers."""
        z = torch.from_numpy(np.ascontiguousarray(z))
        za = self.QA.conj().T @ z
        zA2 = float((za.abs() ** 2).sum())
        zperp = z - self.QA @ za
        h0 = torch.zeros(self.nh)
        with torch.no_grad():
            at_I = float(self.value(h0, zperp, zA2))
        best, best_h = at_I, h0.clone()
        for st in range(starts):
            hs = np.zeros(self.nh) if st == 0 else self.h_from_H(np_crandn(rng, self.R, self.L, self.L))
            h = torch.tensor(hs, requires_grad=True)
            opt = torch.optim.LBFGS([h], max_iter=max_iter, line_search_fn="strong_wolfe",
                                    tolerance_grad=1e-10, tolerance_change=1e-13)

            def closure():
                opt.zero_grad()
                f = -self.value(h, zperp, zA2)
                f.backward()
                return f
            try:
                opt.step(closure)
                with torch.no_grad():
                    v = float(self.value(h, zperp, zA2))
            except (RuntimeError, torch.linalg.LinAlgError):
                continue
            if np.isfinite(v) and v > best:
                best, best_h = v, h.detach().clone()
        Hb = self.H_of(best_h).detach().numpy()
        return at_I, best, Hb, [float(np.linalg.cond(Hb[r])) for r in range(self.R)]


# ---- one unit of the global computation: a fit at one (n, seed), or one cone draw ----

def global_fit_one(bt, K, C, R, L, sigma, n, s, n_orbit, n_random, cone_starts, iters):
    """Local fit (the target-start fit above) and global fit of CP at one (n, seed), on the same data."""
    T = R * L
    W0 = weight("block-term", bt)
    What, Lchol = draw_data(W0, n, s, sigma)
    W0n, Whn, Lcn = W0.numpy(), What.numpy(), Lchol.numpy()
    obj = lambda Wm: float((np.abs(np.einsum("kij,kjm->kim", Wm - Whn, Lcn)) ** 2).sum())
    risk = lambda Wm: float((np.abs(Wm - W0n) ** 2).sum())
    shp = shapes("CP", K, C, R, L)
    th = lm_fit("CP", pack(target_in("CP", bt, K, C, R, L)), shp, What, Lchol)
    Wl = weight("CP", unpack(th, shp)).detach().numpy()
    out = {"n": n, "seed": s, "local_obj": obj(Wl), "local_risk": risk(Wl)}
    bt_np = bt_numpy(bt)
    rng = np.random.default_rng(draw_seed(n, s))
    starts = [("target", cp_on_orbit(bt_np, np.stack([np.eye(L, dtype=np.complex128)] * R)))]
    cone = Cone(bt_np, Lcn)
    z = np.einsum("kij,kjm->kim", Whn - W0n, Lcn).reshape(-1)
    _, _, Hc, _ = cone.maximize(z, rng, cone_starts)
    starts.append(("cone", cp_on_orbit(bt_np, Hc)))
    for _ in range(n_orbit):
        starts.append(("orbit", cp_on_orbit(bt_np, np_crandn(rng, R, L, L))))
    for _ in range(n_random):
        starts.append(("random", cp_random_start(rng, K, C, T, Whn, Lcn)))
    fits = []
    for kind, (U, V, Wf) in starts:
        U, V, Wf, _, its = cp_lm(U, V, Wf, Whn, Lcn, iters)
        Wm = cp_W(U, V, Wf)
        fits.append((kind, obj(Wm), risk(Wm), its))
    for group, kinds in [("global", ("target", "cone", "orbit", "random")), ("orbit", ("target", "cone", "orbit")),
                         ("random", ("random",)), ("target", ("target",))]:
        sel = [f for f in fits if f[0] in kinds]
        b = min(sel, key=lambda f: f[1])
        out[group + "_obj"], out[group + "_risk"] = b[1], b[2]
        if group == "global":
            out["global_kind"] = b[0]
    out["max_iters_used"] = max(f[3] for f in fits)
    best = min(f[1] for f in fits)
    near = [f for f in fits if f[1] <= best * (1 + 1e-8)]
    out["n_at_best"] = len(near)
    out["risk_spread_at_best"] = max(f[2] for f in near) - min(f[2] for f in near)
    out["n_starts"] = len(fits)
    return out


def cone_draw_one(bt, j, starts):
    """One draw of z and sup over the orbit of ||Pi_{V_H} z||^2 at isotropic inputs."""
    bt_np = bt_numpy(bt)
    R, C, L = bt_np[0].shape
    K = bt_np[3].shape[1]
    rng = np.random.default_rng(SEED + 7 * (j + 1))
    z = np_crandn(rng, K * C * C)
    at_I, best, _, cond = Cone(bt_np).maximize(z, rng, starts)
    return {"draw": j, "at_I": at_I, "sup": best, "cond_H": cond}


def paired_one(bt, sigma, n, s, starts):
    """The orbit bound at the noise draw of fit (n, s): sup over the orbit of ||Pi_{V_H} z||^2 with z the
    whitened OLS error of that draw and V_H in the metric of its design Gram, in units of sigma^2 / n.
    Compared seed by seed with the global fit's n*risk/sigma^2 on the same draw."""
    W0 = weight("block-term", bt)
    What, Lchol = draw_data(W0, n, s, sigma)
    Lcn = Lchol.numpy()
    z = np.einsum("kij,kjm->kim", What.numpy() - W0.numpy(), Lcn).reshape(-1) * np.sqrt(n) / sigma
    at_I, sup, _, _ = Cone(bt_numpy(bt), Lcn).maximize(z, np.random.default_rng(draw_seed(n, s) + 1), starts)
    return {"n": n, "seed": s, "at_I": at_I, "sup": sup}


def run_paired(task, num_tasks):
    """The share of the paired orbit bounds that belongs to `task`: every (n, seed) of GLOBAL_FULL with
    seed % num_tasks == task."""
    bt = main_target()
    out = [paired_one(bt, GLOBAL_FULL["sigma"], n, s, PAIRED_STARTS)
           for n in GLOBAL_FULL["ns"] for s in range(task, GLOBAL_FULL["seeds"], num_tasks)]
    return {"config": GLOBAL_FULL, "starts": PAIRED_STARTS, "task": task, "num_tasks": num_tasks, "draws": out}


def merge_paired(num_tasks, path=None):
    path = RESULTS if path is None else path
    parts = []
    for t in range(num_tasks):
        f = os.path.join(path, f"paired_{t:03d}.json")
        if not os.path.exists(f):
            raise SystemExit(f"missing {f}: paired task {t} of {num_tasks} has not written its results")
        with open(f) as fh:
            parts.append(json.load(fh))
    draws = sorted([d for p in parts for d in p["draws"]], key=lambda d: (d["n"], d["seed"]))
    assert len(draws) == len(GLOBAL_FULL["ns"]) * GLOBAL_FULL["seeds"], "incomplete paired merge"
    merged = {"config": GLOBAL_FULL, "starts": PAIRED_STARTS, "draws": draws}
    out = os.path.join(path, "paired.json")
    with open(out, "w") as fh:
        json.dump(merged, fh)
    print("wrote", out)
    return merged


def summarize_paired(paired, gres):
    """Global CP n*risk/sigma^2 against the orbit bound at the same noise draw, seed by seed."""
    sig2 = GLOBAL_FULL["sigma"] ** 2
    print(f"\nGlobal CP fit against the orbit bound at the same noise draw ({paired['starts']} starts in H per "
          f"draw, z whitened by that draw's design Gram), n*risk/sigma^2 and the bound in units of sigma^2/n:")
    for n in GLOBAL_FULL["ns"]:
        b = {d["seed"]: d for d in paired["draws"] if d["n"] == n}
        fs = [f for f in gres["fits"] if f["n"] == n]
        g = np.array([n * f["global_risk"] / sig2 for f in fs])
        sup = np.array([b[f["seed"]]["sup"] for f in fs])
        at_I = np.array([b[f["seed"]]["at_I"] for f in fs])
        m, se = mean_se(g - sup)
        print(f"  n={n:<5d} global {g.mean():6.2f}  bound at the same draw {sup.mean():6.2f} (at H = I "
              f"{at_I.mean():6.2f})  global minus bound {m:+.2f} +/- {se:.2f}, global >= bound on "
              f"{int((g >= sup).sum())}/{len(g)} seeds")


GLOBAL_FULL = {"ns": [200, 800, 3200], "seeds": 150, "n_orbit": 12, "n_random": 12, "cone_starts": 4,
               "iters": 5000, "cone_draws": 400, "cone_draw_starts": 8, "sigma": 0.1}
GLOBAL_REDUCED = {"ns": [200, 800, 3200], "seeds": 6, "n_orbit": 3, "n_random": 3, "cone_starts": 3,
                  "iters": 3000, "cone_draws": 30, "cone_draw_starts": 6, "sigma": 0.1}
PAIRED_STARTS = 8   # L-BFGS starts in H for the orbit bound at each fit's own noise draw
MAIN_SETTING = (12, 6, 2, 2)
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "four_format_global")
PAIRED = os.path.join(RESULTS, "paired.json")


def main_target():
    """The block-term target of the main setting: the first draw of the script's generator."""
    gen = torch.Generator().manual_seed(SEED)
    return bt_target(gen, *MAIN_SETTING)


def run_global(cfg, task, num_tasks, verbose=True):
    """The share of the global computation that belongs to `task` of `num_tasks`: every seed s with
    s % num_tasks == task at every n, and every cone draw j with j % num_tasks == task."""
    K, C, R, L = MAIN_SETTING
    bt = main_target()
    fits, draws = [], []
    for n in cfg["ns"]:
        for s in range(task, cfg["seeds"], num_tasks):
            t0 = time.time()
            fits.append(global_fit_one(bt, K, C, R, L, cfg["sigma"], n, s, cfg["n_orbit"], cfg["n_random"],
                                       cfg["cone_starts"], cfg["iters"]))
            if verbose:
                f = fits[-1]
                print(f"  fit n={n} seed={s}: local {n*f['local_risk']/cfg['sigma']**2:7.2f}, global "
                      f"{n*f['global_risk']/cfg['sigma']**2:7.2f} ({f['global_kind']}), "
                      f"{time.time()-t0:.1f}s", flush=True)
    for j in range(task, cfg["cone_draws"], num_tasks):
        draws.append(cone_draw_one(bt, j, cfg["cone_draw_starts"]))
    return {"config": cfg, "task": task, "num_tasks": num_tasks, "fits": fits, "cone": draws}


def merge_global(num_tasks, path=RESULTS):
    parts = []
    for t in range(num_tasks):
        f = os.path.join(path, f"task_{t:03d}.json")
        if not os.path.exists(f):
            raise SystemExit(f"missing {f}: task {t} of {num_tasks} has not written its results")
        with open(f) as fh:
            parts.append(json.load(fh))
    cfg = parts[0]["config"]
    assert all(p["config"] == cfg and p["num_tasks"] == num_tasks for p in parts), "tasks ran different configs"
    fits = sorted([f for p in parts for f in p["fits"]], key=lambda f: (f["n"], f["seed"]))
    draws = sorted([d for p in parts for d in p["cone"]], key=lambda d: d["draw"])
    assert len(fits) == len(cfg["ns"]) * cfg["seeds"] and len(draws) == cfg["cone_draws"], "incomplete merge"
    merged = {"config": cfg, "fits": fits, "cone": draws}
    out = os.path.join(path, "merged.json")
    with open(out, "w") as fh:
        json.dump(merged, fh)
    print("wrote", out)
    return merged


def mean_se(a):
    a = np.asarray(a, dtype=float)
    return a.mean(), a.std(ddof=1) / np.sqrt(len(a))


def summarize_global(res, d_target, d_generic):
    """Print the cone bound and the local and global CP fits; return the per-n means for the figure."""
    cfg = res["config"]
    sig2 = cfg["sigma"] ** 2
    at_I = [d["at_I"] for d in res["cone"]]
    sup = [d["sup"] for d in res["cone"]]
    m0, s0 = mean_se(at_I)
    m1, s1 = mean_se(sup)
    gain = np.array(sup) - np.array(at_I)
    mg, sg = mean_se(gain)
    cond = np.array([max(d["cond_H"]) for d in res["cone"]])
    print(f"\nSharper CP bound at the block-term target (K, C, R, L) = {MAIN_SETTING}: E sup_H ||Pi_{{V_H}} z||^2 "
          f"over the within-block GL(L)^R orbit, {len(sup)} draws of z, {cfg['cone_draw_starts']} starts per draw "
          f"(the first at H = I), L-BFGS in H:")
    print(f"  at H = I (one representation, the bound of Proposition 1(b)): {m0:.2f} +/- {s0:.2f} "
          f"(d*_CP = {d_target})")
    print(f"  sup over the orbit (the sharper bound, in units of sigma^2):  {m1:.2f} +/- {s1:.2f}; "
          f"paired gain {mg:.2f} +/- {sg:.2f}, smallest gain {gain.min():.2f}; CP generic rank {d_generic}")
    print(f"  condition number of the maximizing H (largest over blocks): median {np.median(cond):.1f}, "
          f"90th percentile {np.percentile(cond, 90):.1f}")
    print(f"  each draw's sup is a lower estimate of the true sup (finitely many starts), so the mean is a "
          f"valid lower bound on the CP limit risk / sigma^2 up to its standard error")
    print(f"\nCP least squares at the block-term target, sigma={cfg['sigma']}, {cfg['seeds']} seeds per n, "
          f"n*risk/sigma^2 +/- s.e. Local: the fit of the four-format table, Levenberg-Marquardt from the target's "
          f"CP representation stopped at 60 iterations. Target, converged: the same start run to convergence "
          f"(complex Levenberg-Marquardt, at most {cfg['iters']} iterations). Global: the best objective over 1 "
          f"target start, 1 cone-chosen orbit start, {cfg['n_orbit']} random orbit starts and {cfg['n_random']} "
          f"random starts; the orbit and random columns are the best objective over those starts only.")
    print("  n      local            target, conv.    global           orbit starts     random starts    "
          "global<local obj  global kind (target/cone/orbit/random)")
    table = {"ns": [], "local": [], "local_se": [], "global": [], "global_se": [], "random": [], "random_se": []}
    for n in cfg["ns"]:
        fs = [f for f in res["fits"] if f["n"] == n]
        row = {}
        for key in ("local", "target", "global", "orbit", "random"):
            row[key] = mean_se([n * f[key + "_risk"] / sig2 for f in fs])
        better = sum(f["global_obj"] < f["local_obj"] * (1 - 1e-10) for f in fs)
        kinds = [sum(f["global_kind"] == k for f in fs) for k in ("target", "cone", "orbit", "random")]
        print(f"  {n:<5d}  " + "  ".join(f"{row[k][0]:7.2f} +/- {row[k][1]:4.2f}" for k in ("local", "target", "global", "orbit", "random"))
              + f"   {better:3d}/{len(fs)}          " + "/".join(str(k) for k in kinds))
        table["ns"].append(n)
        for key in ("local", "global", "random"):
            table[key].append(row[key][0])
            table[key + "_se"].append(row[key][1])
    its = max(f["max_iters_used"] for f in res["fits"])
    print(f"  largest number of Levenberg-Marquardt iterations used by any start: {its} (cap {cfg['iters']})")
    if "n_at_best" in res["fits"][0]:
        nb = np.array([f["n_at_best"] for f in res["fits"]])
        sp = np.array([f["risk_spread_at_best"] for f in res["fits"]])
        ns_ = np.array([f["n"] for f in res["fits"]])
        print(f"  starts ending within relative 1e-8 of the best objective: median {np.median(nb):.0f} of "
              f"{res['fits'][0]['n_starts']}, smallest {nb.min()}; largest spread of n*risk/sigma^2 among them "
              f"{(ns_ * sp).max() / sig2:.3f}")
    table["cone"], table["cone_se"] = m1, s1
    return table


def verdict(measured, formula):
    return "agrees" if measured == formula else "DISAGREES"


def main(reduced=False):
    gen = torch.Generator().manual_seed(SEED)
    K, C, R, L = MAIN_SETTING
    sigma = 0.1
    fd = formula_dims(K, C, R, L)
    res, bt = rank_table(K, C, R, L, gen)

    print(f"Main setting K={K} C={C} R={R} L={L} (RL={R*L}). Complex Jacobian ranks (relative SV cut {REL_TOL:g}):")
    print(f"  {'format':11s} {'params':>6s} {'at BT target':>12s} {'formula':>8s}  {'generic':>8s} {'formula':>8s}"
          f"  {'SV gap at cut (target)':>24s}")
    for fmt in FORMATS:
        ft = fd["CP@target"] if fmt == "CP" else fd[fmt]
        fg = fd[fmt]
        m = res[fmt]
        print(f"  {fmt:11s} {m['params']:6d} {m['target']:12d} {ft:8d}  {m['generic']:8d} {fg:8d}"
              f"  {m['cut_target'][0]:.1e} | {m['cut_target'][1]:.1e}"
              f"   target {verdict(m['target'], ft)}, generic {verdict(m['generic'], fg)}")
    dt = {fmt: res[fmt]["target"] for fmt in FORMATS}
    print(f"  measured gaps over block-term at the target: Tucker {dt['Tucker']-dt['block-term']} "
          f"(formula R(R-1)(L^2(R-1)-1) = {R*(R-1)*(L*L*(R-1)-1)}), "
          f"TT {dt['TT']-dt['block-term']} (formula R(R-1)(LC-L^2-1) = {R*(R-1)*(L*C-L*L-1)}), "
          f"CP {dt['CP']-dt['block-term']} (formula R(L-1)(K-1) = {R*(L-1)*(K-1)})")
    print(f"  CP generic minus block-term: {res['CP']['generic']-dt['block-term']} "
          f"(formula R(L-1)(K+L-1) = {R*(L-1)*(K+L-1)})")
    order = sorted(FORMATS, key=lambda f: dt[f])
    print("  ordering at the target: " + " < ".join(f"{f} {dt[f]}" for f in order))

    print("\nFurther settings (complex Jacobian ranks at the block-term target; generic in brackets):")
    extra = [(16, 6, 3, 2), (16, 8, 2, 3), (20, 6, 2, 3), (16, 4, 2, 3)]
    for (k2, c2, r2, l2) in extra:
        rr, _ = rank_table(k2, c2, r2, l2, gen)
        f2 = formula_dims(k2, c2, r2, l2)
        parts = []
        for fmt in FORMATS:
            ft = f2["CP@target"] if fmt == "CP" else f2[fmt]
            parts.append(f"{fmt} {rr[fmt]['target']} [{rr[fmt]['generic']}] vs {ft} [{f2[fmt]}]"
                         f"{'' if rr[fmt]['target'] == ft and rr[fmt]['generic'] == f2[fmt] else ' DISAGREES'}")
        tag = "RL<=C" if r2 * l2 <= c2 else "RL>C"
        print(f"  K={k2} C={c2} R={r2} L={l2} ({tag}): " + "; ".join(parts))

    ns = list(GLOBAL_FULL["ns"])
    seeds = GLOBAL_REDUCED["seeds"] if reduced else GLOBAL_FULL["seeds"]
    meas, sem, per_seed = risk_experiment(K, C, R, L, sigma, ns, seeds, bt)
    print(f"\nLeast-squares excess risk at the block-term target, sigma={sigma}, {seeds} seeds per n "
          f"(local fit: Levenberg-Marquardt from the target, at most 60 iterations). "
          f"Effective dimension n*risk/sigma^2 +/- s.e.:")
    print("  n     " + "  ".join(f"{fmt:>16s}" for fmt in FORMATS))
    for i, n in enumerate(ns):
        print(f"  {n:<5d} " + "  ".join(f"{n*meas[f][i]/sigma**2:9.2f} +/- {n*sem[f][i]/sigma**2:4.2f}" for f in FORMATS))
    print("  Jacobian rank at the target: " + ", ".join(f"{f} {dt[f]}" for f in FORMATS)
          + f" (CP generic {res['CP']['generic']})")
    i = len(ns) - 1
    rb = meas["block-term"][i]
    print(f"  at n={ns[i]}: measured risk vs sigma^2 rank/n: " + ", ".join(
        f"{f} {meas[f][i]:.3e} vs {sigma**2*dt[f]/ns[i]:.3e}" for f in FORMATS))
    print(f"  measured risk ratios over block-term at n={ns[i]}: " + ", ".join(
        f"{f} {meas[f][i]/rb:.3f} (rank ratio {dt[f]/dt['block-term']:.3f})" for f in ["Tucker", "TT", "CP"]))

    if reduced:
        print(f"\nReduced global CP computation (inline, one task): {GLOBAL_REDUCED}")
        table = summarize_global(run_global(GLOBAL_REDUCED, 0, 1, verbose=False), dt["CP"], res["CP"]["generic"])
        print("Reduced run: no figure written.")
        return
    merged = os.path.join(RESULTS, "merged.json")
    table = None
    if os.path.exists(merged):
        with open(merged) as fh:
            gres = json.load(fh)
        if gres["config"] == GLOBAL_FULL:
            table = summarize_global(gres, dt["CP"], res["CP"]["generic"])
            print("  (global CP fit and cone bound read from " + merged + ")")
            for i, n in enumerate(ns):
                f_ = [g for g in gres["fits"] if g["n"] == n]
                lr = np.mean([g["local_risk"] for g in f_])
                print(f"  check n={n}: local CP risk of the merged run {n*lr/sigma**2:.2f} against this run's "
                      f"{n*meas['CP'][i]/sigma**2:.2f} (same seeds, same data)")
        else:
            print(f"\n{merged} was computed with a different configuration; rerun the SLURM array.")
    else:
        print(f"\nGlobal CP fit and sharper CP bound: {merged} not found. They run as a SLURM array "
              f"(code/slurm/global_cp.slurm, see code/README.md) or in reduced form with --reduced.")
    if table is not None:
        i = len(ns) - 1
        fits = sorted((g for g in gres["fits"] if g["n"] == ns[i]), key=lambda g: g["seed"])
        r, se = paired_ratio([g["global_risk"] for g in fits], per_seed["block-term"][i])
        rl, sel = paired_ratio(per_seed["CP"][i], per_seed["block-term"][i])
        print(f"  global CP risk ratio over block-term at n={ns[i]}: {r:.3f} +/- {se:.3f} "
              f"(local {rl:.3f} +/- {sel:.3f}; paired over seeds, delta-method s.e.)")
        print(f"  orbit bound over the block-term dimension {dt['block-term']}: {table['cone']/dt['block-term']:.3f} "
              f"+/- {table['cone_se']/dt['block-term']:.3f}")
        if os.path.exists(PAIRED):
            with open(PAIRED) as fh:
                paired = json.load(fh)
            if paired["config"] == GLOBAL_FULL and paired["starts"] == PAIRED_STARTS:
                summarize_paired(paired, gres)
            else:
                print(f"\n{PAIRED} was computed with a different configuration; rerun the paired SLURM array.")
        else:
            print(f"\nPaired orbit bound: {PAIRED} not found (code/slurm/global_cp.slurm paired).")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(out, exist_ok=True)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for fmt in FORMATS:
        eff = np.array(ns) * np.array(meas[fmt]) / sigma**2
        err = np.array(ns) * np.array(sem[fmt]) / sigma**2
        axA.errorbar(ns, eff, yerr=err, fmt="o-", color=COL[fmt], ms=3, capsize=2,
                     label=fmt + (", local fit" if fmt == "CP" else ""))
        axA.axhline(dt[fmt], color=COL[fmt], ls="--", lw=0.8)
    axA.axhline(res["CP"]["generic"], color=COL["CP"], ls=":", lw=0.8)
    if table is not None:
        axA.errorbar(table["ns"], table["global"], yerr=table["global_se"], fmt="D-", color=COL["CP"], mfc="white",
                     ms=3, capsize=2, label="CP, global fit")
        axA.axhspan(table["cone"] - table["cone_se"], table["cone"] + table["cone_se"], color=COL["CP"], alpha=0.25,
                    lw=0)
    axA.set_xscale("log")
    axA.set_xlabel("$n$ (training functions)")
    axA.set_ylabel(r"$n\,\mathrm{risk}/\sigma^2$")
    axA.set_title("least-squares risk at a block-term target\n(dashed: Jacobian rank; dotted: CP generic"
                  + ("; band: orbit bound)" if table is not None else ")"), fontsize=8)
    axA.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    x = np.arange(len(FORMATS))
    w = 0.38
    tv = [dt[f] for f in FORMATS]
    gv = [res[f]["generic"] for f in FORMATS]
    axB.bar(x - w / 2, tv, w, color=[COL[f] for f in FORMATS], label="at block-term target")
    axB.bar(x + w / 2, gv, w, color=[COL[f] for f in FORMATS], alpha=0.45, label="generic point")
    for xi, (a, b) in enumerate(zip(tv, gv)):
        axB.text(xi - w / 2, a, str(a), ha="center", va="bottom", fontsize=7)
        axB.text(xi + w / 2, b, str(b), ha="center", va="bottom", fontsize=7)
    axB.set_xticks(x)
    axB.set_xticklabels(FORMATS, fontsize=7)
    axB.set_ylabel("Jacobian rank (complex)")
    axB.set_title(f"$K={K}$, $C={C}$, $R={R}$, $L={L}$", fontsize=8)
    axB.legend(frameon=False, fontsize=6.5, loc="upper left")
    axB.set_ylim(0, max(gv + tv) * 1.18)
    fig.tight_layout()
    path = os.path.join(out, "fig_ordering.pdf")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)


def cli():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reduced", action="store_true",
                    help="small local run: fewer seeds, and the global CP fit and orbit bound inline; no figure")
    ap.add_argument("--global-task", type=int, default=None,
                    help="run one SLURM array task of the global CP fit and orbit bound (the task index)")
    ap.add_argument("--num-tasks", type=int, default=None, help="number of array tasks (with --global-task or --merge)")
    ap.add_argument("--merge", action="store_true", help="merge the task files into results/four_format_global/merged.json")
    ap.add_argument("--paired-task", type=int, default=None,
                    help="run one SLURM array task of the orbit bound at each global fit's own noise draw")
    ap.add_argument("--merge-paired", action="store_true",
                    help="merge the paired task files into results/four_format_global/paired.json")
    ap.add_argument("--out", default=RESULTS, help="directory of the task files (default code/results/four_format_global)")
    a = ap.parse_args()
    if a.paired_task is not None:
        if a.num_tasks is None or not 0 <= a.paired_task < a.num_tasks:
            ap.error("--paired-task needs --num-tasks N with 0 <= task < N")
        torch.set_num_threads(1)
        res = run_paired(a.paired_task, a.num_tasks)
        os.makedirs(a.out, exist_ok=True)
        path = os.path.join(a.out, f"paired_{a.paired_task:03d}.json")
        with open(path, "w") as fh:
            json.dump(res, fh)
        print("wrote", path)
        return
    if a.merge_paired:
        if a.num_tasks is None:
            ap.error("--merge-paired needs --num-tasks N")
        merge_paired(a.num_tasks, a.out)
        return
    if a.global_task is not None:
        if a.num_tasks is None or not 0 <= a.global_task < a.num_tasks:
            ap.error("--global-task needs --num-tasks N with 0 <= task < N")
        torch.set_num_threads(1)
        t0 = time.time()
        res = run_global(GLOBAL_FULL, a.global_task, a.num_tasks)
        res["seconds"] = time.time() - t0
        os.makedirs(a.out, exist_ok=True)
        path = os.path.join(a.out, f"task_{a.global_task:03d}.json")
        with open(path, "w") as fh:
            json.dump(res, fh)
        print(f"wrote {path} ({res['seconds']:.0f} s)")
    elif a.merge:
        if a.num_tasks is None:
            ap.error("--merge needs --num-tasks N")
        merged = merge_global(a.num_tasks, a.out)
        fd = formula_dims(*MAIN_SETTING)
        summarize_global(merged, fd["CP@target"], fd["CP"])
    else:
        main(reduced=a.reduced)


if __name__ == "__main__":
    cli()
