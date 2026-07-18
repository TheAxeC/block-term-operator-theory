"""Self-contained numerical check of the depth-amplification prediction (derivation 07).

The single-layer theorem gives excess risk = sigma^2 * dim(M) / n, with dim(M) the estimation
(model-manifold) dimension = rank of the parameter Jacobian at the target. Derivation 07 predicts
that in a depth-D operator network the per-layer band savings ADD across depth, so

    dim(M_D, CP) ~ D * (RL * Kmode),   dim(M_D, block-term) ~ D * (mu_band * Kmode),

hence the estimation-dimension gap (= excess-risk gap up to sigma^2/n) grows LINEARLY in depth D,
until a saturation depth D* ~ C^2 / (RL) where the CP directions overrun the reachable-operator
dimension and the gap stops growing.

This script builds a faithful depth-D Fourier neural operator toy: each layer is a spectral
band-mixing W[k] (per-frequency C x C channel matrix) plus a full-rank pointwise-local channel map
plus a pointwise nonlinearity (which, being spatial, spreads frequency content and so tests the
general-position condition of derivation 07). The target spectral weight is band-structured, and is
expanded EXACTLY into both a CP-rank-RL parametrization and a block-term (R,L) parametrization, so
the two nets sit on the same operator with matched expressivity. We measure dim(M_D) = rank of the
parameter Jacobian at the target for each format, as a function of depth D, and check the two
predictions: linear-in-D growth of the gap in the non-saturated regime, and its saturation.

No PDEBench, no cluster: this is the theorem's own model, so the estimation dimension is computed
exactly (analytic Jacobian rank), which real data cannot do. Run: python3 depth_amplification.py
"""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

torch.set_default_dtype(torch.float64)   # float64 for a clean rank threshold
GEN = torch.Generator().manual_seed(20260708)
C_BT, C_CP = "#009E73", "#CC79A7"        # Okabe-Ito, matching the companion figures


def randn(*shape):
    return torch.randn(*shape, generator=GEN)


def make_target(C, L, R, Kmode):
    """Band-structured target: R disjoint contiguous bands over the Kmode kept frequencies, each band
    acting at channel rank L. Returns per-block channel factors (a, b in C^{C x L}, g in C^{L x L})
    and the band supports. This target lies in both the CP-rank-RL and block-term(R,L) classes."""
    edges = np.linspace(0, Kmode, R + 1).astype(int)
    bands = [list(range(edges[r], edges[r + 1])) for r in range(R)]
    blocks = []
    for r in range(R):
        a = torch.complex(randn(C, L), randn(C, L))
        b = torch.complex(randn(C, L), randn(C, L))
        g = torch.complex(randn(L, L), randn(L, L))
        prof = torch.complex(randn(len(bands[r])), randn(len(bands[r])))  # profile c_r on its band
        blocks.append((a, b, g, prof))
    return blocks, bands


def target_weight(blocks, bands, C, Kmode):
    """Assemble the target spectral weight W[k] in C^{Kmode x C x C} from the block-term target."""
    W = torch.zeros(Kmode, C, C, dtype=torch.complex128)
    for (a, b, g, prof), band in zip(blocks, bands):
        E = a @ g @ b.conj().transpose(-1, -2)          # rank-L channel matrix, C x C
        for j, k in enumerate(band):
            W[k] = prof[j] * E
    return W


# ---- CP-rank-RL parametrization: W[k] = sum_t wfreq[k,t] * u_t vbar_t^T ----
def cp_from_target(blocks, bands, C, L, R, Kmode):
    """Expand the block-term target EXACTLY into CP-rank-RL factors (each block's rank-L matrix splits
    into L rank-one channel terms sharing the block profile). Gives the CP net's target parameters."""
    rk = R * L
    U = torch.zeros(C, rk, dtype=torch.complex128)
    V = torch.zeros(C, rk, dtype=torch.complex128)
    Wf = torch.zeros(Kmode, rk, dtype=torch.complex128)
    t = 0
    for (a, b, g, prof), band in zip(blocks, bands):
        # a g b^H = sum_{l,l'} g[l,l'] a[:,l] b[:,l']^H ; fold g into a rank-L SVD-style split
        M = a @ g                                       # C x L, so E = M b^H = sum_l M[:,l] b[:,l]^H
        for l in range(L):
            U[:, t] = M[:, l]
            V[:, t] = b[:, l]
            Wf[band, t] = prof                          # shared profile on this block's band
            t += 1
    return U, V, Wf


def cp_weight(U, V, Wf, Kmode):
    # W[k] = U @ diag(Wf[k,:]) @ V^H
    return torch.einsum("ct,kt,dt->kcd", U, Wf, V.conj())


def bt_weight(A, B, G, profs, bands, C, Kmode):
    W = torch.zeros(Kmode, C, C, dtype=torch.complex128)
    for r, band in enumerate(bands):
        E = A[r] @ G[r] @ B[r].conj().transpose(-1, -2)
        for j, k in enumerate(band):
            W[k] = profs[r][j] * E
    return W


def fno_forward(W, x, Wlocal, Kmode):
    """One faithful FNO layer stack. x: (B, C, N) real. W: list of D spectral weights (Kmode,C,C).
    Wlocal: list of D full-rank real C x C local maps (fixed, shared across formats). Nonlinearity is
    tanh in the spatial domain, which spreads frequencies. Returns the depth-D output (B, C, N)."""
    for Wl, WlocL in zip(W, Wlocal):
        Xh = torch.fft.rfft(x, dim=-1)                  # (B, C, Nf)
        Yh = torch.zeros_like(Xh)
        Yh[:, :, :Kmode] = torch.einsum("kcd,bdk->bck", Wl, Xh[:, :, :Kmode])  # per-freq channel mix
        y_spec = torch.fft.irfft(Yh, n=x.shape[-1], dim=-1)
        y_loc = torch.einsum("cd,bdn->bcn", WlocL, x)   # full-rank local term (makes layer full rank)
        x = torch.tanh(y_spec + y_loc)
    return x


def jac_rank(flat_fn, theta0, tol=1e-7):
    """Rank of the Jacobian of flat_fn at theta0 (analytic, via autograd), with a relative SV cut."""
    J = torch.autograd.functional.jacobian(flat_fn, theta0, vectorize=True)
    J = J.reshape(J.shape[0], -1)
    sv = torch.linalg.svdvals(J.to(torch.float64))
    smax = sv.max().item()
    r = int((sv > tol * smax).sum().item())
    return r, sv, smax


def measure(D, C, L, R, Kmode, N, B, mode, blocks, bands, Wlocal, x):
    """Estimation dimension dim(M_D) = rank of the parameter Jacobian at the target, for the given
    format ('cp' or 'bt') at depth D. All D layers share the same target (a deep band-structured
    operator), parametrized in the chosen format; we perturb every layer's factors."""
    if mode == "cp":
        U0, V0, Wf0 = cp_from_target(blocks, bands, C, L, R, Kmode)
        packs = []
        for _ in range(D):
            packs += [U0.real, U0.imag, V0.real, V0.imag, Wf0.real, Wf0.imag]
        theta0 = torch.cat([p.reshape(-1) for p in packs]).clone().requires_grad_(True)
        szs = [U0.numel(), U0.numel(), V0.numel(), V0.numel(), Wf0.numel(), Wf0.numel()]

        def unpack(theta):
            Ws, i = [], 0
            for _ in range(D):
                parts = []
                for s in szs:
                    parts.append(theta[i:i + s]); i += s
                Ur, Ui, Vr, Vi, Wr, Wi = parts
                U = torch.complex(Ur, Ui).reshape(C, R * L)
                V = torch.complex(Vr, Vi).reshape(C, R * L)
                Wf = torch.complex(Wr, Wi).reshape(Kmode, R * L)
                Ws.append(cp_weight(U, V, Wf, Kmode))
            return Ws
    else:
        A0 = [b[0] for b in blocks]; B0 = [b[1] for b in blocks]
        G0 = [b[2] for b in blocks]; P0 = [b[3] for b in blocks]
        flat, szs = [], []
        for _ in range(D):
            for r in range(R):
                for M in (A0[r], B0[r], G0[r], P0[r]):
                    flat += [M.real.reshape(-1), M.imag.reshape(-1)]
                    szs += [M.numel(), M.numel()]
        theta0 = torch.cat(flat).clone().requires_grad_(True)
        shapes = [(A0[r].shape, B0[r].shape, G0[r].shape, P0[r].shape) for r in range(R)]

        def unpack(theta):
            Ws, i = [], 0
            for _ in range(D):
                A, Bb, G, P = [], [], [], []
                for r in range(R):
                    sa, sb, sg, sp = shapes[r]
                    def take(shape):
                        nonlocal i
                        n = int(np.prod(shape))
                        re = theta[i:i + n]; i += n
                        im = theta[i:i + n]; i += n
                        return torch.complex(re, im).reshape(shape)
                    A.append(take(sa)); Bb.append(take(sb)); G.append(take(sg)); P.append(take(sp))
                Ws.append(bt_weight(A, Bb, G, P, bands, C, Kmode))
            return Ws

    def flat_fn(theta):
        Ws = unpack(theta)
        return fno_forward(Ws, x, Wlocal, Kmode).reshape(-1)

    r, sv, smax = jac_rank(flat_fn, theta0)
    return r, theta0.numel()


def run():
    C, L, R, Kmode, N, B = 4, 2, 2, 16, 48, 24
    mu_band = 1                                   # disjoint bands
    RL = R * L
    blocks, bands = make_target(C, L, R, Kmode)
    Wlocal_all = [torch.linalg.qr(randn(C, C))[0] for _ in range(12)]   # fixed full-rank local maps
    x = randn(B, C, N)

    Ds = [1, 2, 3, 4, 5, 6, 7, 8]
    dim_cp, dim_bt, np_cp, np_bt = [], [], [], []
    for D in Ds:
        Wl = Wlocal_all[:D]
        rc, pc = measure(D, C, L, R, Kmode, N, B, "cp", blocks, bands, Wl, x)
        rb, pb = measure(D, C, L, R, Kmode, N, B, "bt", blocks, bands, Wl, x)
        dim_cp.append(rc); dim_bt.append(rb); np_cp.append(pc); np_bt.append(pb)
        print(f"D={D}: dim(M) CP={rc:4d} (params {pc}) | BT={rb:4d} (params {pb}) | "
              f"gap={rc-rb:4d} | per-D gap so far {(rc-rb)/D:.1f} "
              f"(freq theory 2*(RL-mu)*Kmode real dof = {2*(RL-mu_band)*Kmode})")

    # per-layer single-D increment (the slope), measured, and the theory frequency slope
    gap = np.array(dim_cp) - np.array(dim_bt)
    # linear fit of gap vs D over the small-D (non-saturated) portion
    k = 4
    slope = np.polyfit(Ds[:k], gap[:k], 1)[0]
    print(f"\nmeasured gap slope (D=1..{Ds[k-1]}) = {slope:.1f} real dof per layer; "
          f"frequency theory 2*(RL-mu_band)*Kmode = {2*(RL-mu_band)*Kmode} "
          f"(params are real re/im, so complex dof x2)")
    print(f"CP estimation-dim reachable ceiling ~ Kmode*C^2 = {Kmode*C*C} (real 2x); "
          f"saturation expected once D*RL ~ C^2 = {C*C}, i.e. D ~ {C*C/RL:.1f}")

    out = os.path.join(os.path.dirname(__file__), "figures"); os.makedirs(out, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    axA.plot(Ds, dim_cp, "o-", color=C_CP, label="CP-rank-$RL$")
    axA.plot(Ds, dim_bt, "s-", color=C_BT, label="block-term $(R,L)$")
    axA.set_xlabel("depth $D$"); axA.set_ylabel(r"estimation dim $\dim(\mathcal{M}_D)$")
    axA.set_title("estimation dimension grows with depth", fontsize=8)
    axA.legend(frameon=False, fontsize=7)
    axB.plot(Ds, gap, "d-", color="#0072B2", label="measured gap")
    axB.plot(Ds[:k], slope * np.array(Ds[:k]), "--", color="0.5", lw=1,
             label=f"linear fit (slope {slope:.0f}/layer)")
    axB.axhline((RL - mu_band) * Kmode * 0, color="0.8", lw=0.5)
    axB.set_xlabel("depth $D$"); axB.set_ylabel(r"$\dim_{CP}-\dim_{BT}$ (excess-risk gap $\times n/\sigma^2$)")
    axB.set_title("gap is linear in $D$, then saturates", fontsize=8)
    axB.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_depth.pdf"), bbox_inches="tight")
    print("saved", os.path.join(out, "fig_depth.pdf"))


if __name__ == "__main__":
    run()
