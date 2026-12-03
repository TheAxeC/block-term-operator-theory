"""Estimation dimension of a depth-D Fourier neural operator, CP against free-profile block-term.

The single-layer theorem gives excess risk sigma^2 * dim(M) / n, with dim(M) the rank of the
parameter Jacobian at the target. The depth proposition predicts that in a depth-D network the
per-layer dimensions add across layers, so the CP-minus-block-term gap grows linearly in D until a
saturation depth where the CP directions exhaust the reachable dimension.

Network. Each layer is a spectral mixing W[k] (a C x C channel matrix at each of the Kmode retained
frequencies), plus a fixed full-rank pointwise channel map, followed by tanh in the spatial domain.
Two parametrizations of every layer's spectral weight:

  CP, rank RL:             W[k] = sum_t Wf[k,t] U[:,t] V[:,t]^H, each profile Wf[:,t] free over Kmode
  block-term (R, L):       W[k] = sum_r P_r[k] A_r G_r B_r^H, each profile P_r free over Kmode

The target weight is a block-term weight, the same at every layer. With band=True each block profile
is supported on its own contiguous band (a band target, which lies in the free-profile class); with
band=False the profiles are generic over all Kmode frequencies. The target is written exactly in both
parametrizations (block r's rank-L matrix split into L rank-one CP terms sharing the profile P_r).

The measured quantity is the Jacobian rank: the rank of the Jacobian of the network output on a
fixed batch with respect to every layer's real and imaginary factor entries, computed by autograd in
float64. Single-layer closed forms
(complex; the real ranks measured are twice these):

  CP at a block-term target  RL (2C + Kmode - 2) - RL (L - 1)
  free-profile block-term    R (L (2C - L) + Kmode - 1)
  gap                        R (L - 1)(Kmode - 1)

Writes figures/fig_depth.pdf. Run: python3 depth_amplification.py
"""
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
SEED = 20260708
REL_TOL = 1e-7
C_BT, C_CP = "#009E73", "#CC79A7"


def randn(gen, *shape):
    return torch.randn(*shape, generator=gen)


def crandn(gen, *shape):
    return torch.complex(randn(gen, *shape), randn(gen, *shape))


def make_target(gen, C, L, R, Kmode, band):
    """Block-term target: per block (a, b, g, profile over all Kmode). With band=True the profile is
    zero outside the block's contiguous band."""
    edges = np.linspace(0, Kmode, R + 1).astype(int)
    blocks = []
    for r in range(R):
        a, b, g = crandn(gen, C, L), crandn(gen, C, L), crandn(gen, L, L)
        prof = crandn(gen, Kmode)
        if band:
            mask = torch.zeros(Kmode)
            mask[edges[r]:edges[r + 1]] = 1.0
            prof = prof * mask
        blocks.append((a, b, g, prof))
    # Scale the profiles so that max_k ||W[k]||_2 = 1: pre-activations stay O(1), tanh' stays away
    # from zero along the target trajectory, and the Jacobian rank is read at a clear singular-value gap.
    W = bt_weight(torch.stack([b[0] for b in blocks]), torch.stack([b[1] for b in blocks]),
                  torch.stack([b[2] for b in blocks]), torch.stack([b[3] for b in blocks]))
    s = torch.linalg.matrix_norm(W, ord=2).max().item()
    return [(a, b, g, prof / s) for (a, b, g, prof) in blocks]


def cp_from_target(blocks, C, L, R, Kmode):
    """CP-rank-RL factors of the block-term target: a g b^H = sum_l (a g)[:, l] b[:, l]^H."""
    rk = R * L
    U = torch.zeros(C, rk, dtype=torch.complex128)
    V = torch.zeros(C, rk, dtype=torch.complex128)
    Wf = torch.zeros(Kmode, rk, dtype=torch.complex128)
    t = 0
    for (a, b, g, prof) in blocks:
        M = a @ g
        for l in range(L):
            U[:, t] = M[:, l]
            V[:, t] = b[:, l]
            Wf[:, t] = prof
            t += 1
    return U, V, Wf


def cp_weight(U, V, Wf):
    return torch.einsum("ct,kt,dt->kcd", U, Wf, V.conj())


def bt_weight(A, B, G, P):
    """A, B: (R, C, L); G: (R, L, L); P: (R, Kmode). W[k] = sum_r P[r, k] A_r G_r B_r^H."""
    E = torch.einsum("rcl,rlm,rdm->rcd", A, G, B.conj())
    return torch.einsum("rk,rcd->kcd", P, E)


def fno_forward(W, x, Wlocal, Kmode):
    """x: (B, C, N) real. W: list of D spectral weights (Kmode, C, C). Wlocal: D fixed full-rank real
    C x C maps. Returns the depth-D output (B, C, N)."""
    for Wl, WlocL in zip(W, Wlocal):
        Xh = torch.fft.rfft(x, dim=-1)
        Yh = torch.zeros_like(Xh)
        Yh[:, :, :Kmode] = torch.einsum("kcd,bdk->bck", Wl, Xh[:, :, :Kmode])
        y_spec = torch.fft.irfft(Yh, n=x.shape[-1], dim=-1)
        y_loc = torch.einsum("cd,bdn->bcn", WlocL, x)
        x = torch.tanh(y_spec + y_loc)
    return x


def jacobian(flat_fn, theta0, chunk=512):
    """Full Jacobian by reverse mode, output rows in chunks to bound memory."""
    theta = theta0.detach().clone().requires_grad_(True)
    y = flat_fn(theta)
    rows = []
    for i in range(0, y.numel(), chunk):
        m = min(chunk, y.numel() - i)
        basis = torch.zeros(m, y.numel())
        basis[torch.arange(m), i + torch.arange(m)] = 1.0
        rows.append(torch.autograd.grad(y, theta, basis, retain_graph=True, is_grads_batched=True)[0])
    return torch.cat(rows)


def jac_rank(flat_fn, theta0):
    J = jacobian(flat_fn, theta0)
    sv = torch.linalg.svdvals(J.reshape(J.shape[0], -1))
    rel = sv / sv[0]
    r = int((rel > REL_TOL).sum())
    gap = (rel[r - 1].item(), rel[r].item() if r < len(rel) else 0.0)
    return r, gap


def pack(mats):
    return torch.cat([torch.cat([m.real.reshape(-1), m.imag.reshape(-1)]) for m in mats])


def unpack(theta, shapes, i):
    out = []
    for s in shapes:
        n = int(np.prod(s))
        out.append(torch.complex(theta[i:i + n], theta[i + n:i + 2 * n]).reshape(s))
        i += 2 * n
    return out, i


def measure(D, C, L, R, Kmode, mode, blocks, Wlocal, x):
    """Real Jacobian rank of the depth-D network output at the target, every layer's factors free."""
    if mode == "cp":
        layer = list(cp_from_target(blocks, C, L, R, Kmode))
        build = lambda f: cp_weight(*f)
    else:
        layer = [torch.stack([b[0] for b in blocks]), torch.stack([b[1] for b in blocks]),
                 torch.stack([b[2] for b in blocks]), torch.stack([b[3] for b in blocks])]
        build = lambda f: bt_weight(*f)
    shapes = [m.shape for m in layer]
    theta0 = torch.cat([pack(layer) for _ in range(D)]).clone()

    def flat_fn(theta):
        Ws, i = [], 0
        for _ in range(D):
            f, i = unpack(theta, shapes, i)
            Ws.append(build(f))
        return fno_forward(Ws, x, Wlocal, Kmode).reshape(-1)

    r, gap = jac_rank(flat_fn, theta0)
    return r, theta0.numel(), gap


def series(Ds, C, L, R, Kmode, blocks, Wlocal_all, x, label):
    dim_cp, dim_bt = [], []
    print(f"\n{label}")
    for D in Ds:
        Wl = Wlocal_all[:D]
        assert len(Wl) == D, (D, len(Wl))
        rc, pc, gc = measure(D, C, L, R, Kmode, "cp", blocks, Wl, x)
        rb, pb, gb = measure(D, C, L, R, Kmode, "bt", blocks, Wl, x)
        dim_cp.append(rc); dim_bt.append(rb)
        print(f"  D={D}: real rank CP={rc:4d} (params {pc:4d}, SV cut {gc[0]:.1e}|{gc[1]:.1e}) | "
              f"BT={rb:4d} (params {pb:4d}, SV cut {gb[0]:.1e}|{gb[1]:.1e}) | gap={rc-rb:4d} | gap/D={(rc-rb)/D:.1f}")
    return np.array(dim_cp), np.array(dim_bt)


def saturation_depth(Ds, dims):
    """First depth at which the Jacobian rank falls below D times the single-layer value."""
    for D, d in zip(Ds, dims):
        if d < D * dims[0]:
            return D
    return None


def main():
    C, L, R, Kmode, N, B = 4, 2, 2, 16, 48, 24
    RL = R * L
    gen = torch.Generator().manual_seed(SEED)
    Ds = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16]
    Wlocal_all = [torch.linalg.qr(randn(gen, C, C))[0] for _ in range(max(Ds))]
    x = randn(gen, B, C, N)
    blocks_band = make_target(gen, C, L, R, Kmode, band=True)
    blocks_free = make_target(gen, C, L, R, Kmode, band=False)

    cp_t = RL * (2 * C + Kmode - 2) - RL * (L - 1)
    cp_g = RL * (2 * C + Kmode - 2)
    bt_f = R * (L * (2 * C - L) + Kmode - 1)
    print(f"C={C} L={L} R={R} (RL={RL}) Kmode={Kmode}, batch {B} x {C} channels x {N} grid points "
          f"(output dimension {B*C*N}).")
    print(f"Single-layer closed forms, real (2x complex): CP at a block-term target {2*cp_t}, "
          f"CP generic {2*cp_g}, free-profile block-term {2*bt_f}, gap 2R(L-1)(Kmode-1) = {2*R*(L-1)*(Kmode-1)}.")

    dcp, dbt = series(Ds, C, L, R, Kmode, blocks_band, Wlocal_all, x,
                      "Band-supported target (profiles zero outside their bands), free-profile parametrizations:")
    gap = dcp - dbt
    k = 4
    slope = np.polyfit(Ds[:k], gap[:k], 1)[0]
    print(f"  per-layer gap: single layer {gap[0]}, fitted slope over D=1..{Ds[k-1]} {slope:.1f} "
          f"(closed form {2*R*(L-1)*(Kmode-1)})")
    print(f"  saturation (first D with Jacobian rank < D x single-layer; None = not within D<={Ds[-1]}): "
          f"CP D={saturation_depth(Ds, dcp)}, block-term D={saturation_depth(Ds, dbt)}; "
          f"C^2/(RL) = {C*C/RL:g}")
    print(f"  largest CP rank measured {dcp.max()} real at D={Ds[int(np.argmax(dcp))]}; Kmode*C^2 = {2*Kmode*C*C} real; "
          f"the fixed batch caps any rank at the output dimension {B*C*N}")

    Ds_f = Ds
    dcp_f, dbt_f = series(Ds_f, C, L, R, Kmode, blocks_free, Wlocal_all, x,
                          "Free-profile target (profiles generic over all Kmode):")
    gap_f = dcp_f - dbt_f
    print(f"  per-layer gap: single layer {gap_f[0]}, fitted slope over D=1..{Ds_f[k-1]} "
          f"{np.polyfit(Ds_f[:k], gap_f[:k], 1)[0]:.1f}; saturation CP D={saturation_depth(Ds_f, dcp_f)}, "
          f"block-term D={saturation_depth(Ds_f, dbt_f)}")
    print(f"  ranks equal to D x single layer at every depth measured (D={Ds_f[0]}..{Ds_f[-1]}): "
          f"CP {bool(np.all(dcp_f == np.array(Ds_f) * dcp_f[0]))}, block-term {bool(np.all(dbt_f == np.array(Ds_f) * dbt_f[0]))}")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(out, exist_ok=True)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    axA.plot(Ds, dcp, "o-", color=C_CP, label="CP-rank-$RL$")
    axA.plot(Ds, dbt, "s-", color=C_BT, label="block-term $(R,L)$, free profile")
    axA.plot(Ds, [D * 2 * cp_t for D in Ds], "--", color=C_CP, lw=0.8)
    axA.plot(Ds, [D * 2 * bt_f for D in Ds], "--", color=C_BT, lw=0.8)
    axA.set_xlabel("depth $D$")
    axA.set_ylabel("Jacobian rank (real)")
    axA.set_title("band target; dashed: $D\\times$ single layer", fontsize=8)
    axA.legend(frameon=False, fontsize=7)
    axB.plot(Ds, gap, "d-", color="#0072B2", label="measured gap")
    axB.plot(Ds, [D * 2 * R * (L - 1) * (Kmode - 1) for D in Ds], "--", color="0.5", lw=1,
             label=f"$D\\times 2R(L-1)(K-1)={2*R*(L-1)*(Kmode-1)}D$")
    axB.set_xlabel("depth $D$")
    axB.set_ylabel("rank gap CP - BT (real)")
    axB.set_title("CP minus block-term", fontsize=8)
    axB.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    path = os.path.join(out, "fig_depth.pdf")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    main()
