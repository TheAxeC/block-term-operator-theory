"""Proportional regime in the design Assumption 1 gives: where the CP and block-term risk peaks sit.

Model. n i.i.d. input functions with complex Gaussian spectral coefficients x_i[k] in C^C, covariance
Sigma at every frequency (identity unless stated), outputs y_i[k] = W*[k] x_i[k] + noise with
E|noise|^2 = sigma^2 per coordinate. Channel factors frozen generic (the fixed-channel reduction):
RL < C^2 rank-one matrices M_t (at RL = C^2 the CP class is all of C^{C x C}), grouped in R blocks of L, E_r = sum_{t in block r} M_t. The target is a
free-profile block-term weight W*[k] = sum_r c_r[k] E_r. The regression decouples across the K
frequencies; at frequency k it has nC rows (C output coordinates per sample, the C rows of one sample
correlated through the shared x_i[k]) and

  CP, rank RL:                     d = RL unknowns
  free-profile block-term (R, L):  d = R unknowns
  band-constrained block-term:     d = 1 unknown (corollary, disjoint bands)

Each per-frequency problem is fitted by least squares: ordinary least squares when nC > d, the
minimum-norm solution when nC < d (numpy lstsq returns either). The excess risk is the population
prediction risk sum_k tr((W_hat[k] - W*[k]) Sigma (W_hat[k] - W*[k])^H).

The script sweeps n, reports where each class's mean risk peaks, the CP/block-term ratio near the CP
peak and at large n, and two references for the underparametrized risk: the classical sigma^2 K d / n
and the value sigma^2 K d / (n - d/C) that nC i.i.d. rows with the same total covariance would give
(complex inverse-Wishart mean). It also measures the underparametrized risk under anisotropic input
covariances. Writes figures/fig_proportional.pdf. Run: python3 proportional_regime.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG0 = 90210
C_BT, C_CP, C_BAND = "#009E73", "#CC79A7", "#0072B2"


def crandn(rng, *shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def risks_one(K, C, R, L, n, sigma, rng, Sigma_half=None, r2=1.0):
    """One draw of channels, target, design and noise; excess risk of CP, free-profile block-term
    and band-constrained block-term (on a band-supported copy of the target)."""
    RL = R * L
    u, v = crandn(rng, RL, C), crandn(rng, RL, C)
    M = np.einsum("ti,tj->tij", u, v)
    E = M.reshape(R, L, C, C).sum(axis=1)
    edges = np.linspace(0, K, R + 1).astype(int)
    band = np.repeat(np.arange(R), np.diff(edges))
    c = crandn(rng, R, K)
    Wstar = np.einsum("rk,rij->kij", c, E)
    Wstar *= np.sqrt(r2 / np.sum(np.abs(Wstar) ** 2))           # signal energy r2 across frequencies
    cb = np.array([c[band[k], k] for k in range(K)])
    Wband = np.einsum("k,kij->kij", cb, E[band])
    Wband *= np.sqrt(r2 / np.sum(np.abs(Wband) ** 2))
    S = np.eye(C) if Sigma_half is None else Sigma_half @ Sigma_half.conj().T
    out = {"CP": 0.0, "BT": 0.0, "band": 0.0}
    for k in range(K):
        Z = crandn(rng, C, n)
        X = Z if Sigma_half is None else Sigma_half @ Z
        noise = sigma * crandn(rng, C, n)
        y = (Wstar[k] @ X + noise).T.reshape(-1)
        yb = (Wband[k] @ X + noise).T.reshape(-1)
        Phi_cp = np.einsum("tij,jn->tni", M, X).reshape(RL, -1).T
        Phi_bt = np.einsum("rij,jn->rni", E, X).reshape(R, -1).T
        w = np.linalg.lstsq(Phi_cp, y, rcond=None)[0]
        D = np.einsum("t,tij->ij", w, M) - Wstar[k]
        out["CP"] += np.real(np.trace(D @ S @ D.conj().T))
        cc = np.linalg.lstsq(Phi_bt, y, rcond=None)[0]
        D = np.einsum("r,rij->ij", cc, E) - Wstar[k]
        out["BT"] += np.real(np.trace(D @ S @ D.conj().T))
        r = band[k]
        c1 = np.linalg.lstsq(Phi_bt[:, [r]], yb, rcond=None)[0]
        D = c1[0] * E[r] - Wband[k]
        out["band"] += np.real(np.trace(D @ S @ D.conj().T))
    return out


def sweep(K, C, R, L, sigma, ns, seeds, base):
    """Mean risks per n (keys CP, BT, band), their standard errors (keys CP_se, ...) and the CP/BT and
    CP/band ratios of the means with their delta-method standard errors over the paired seeds."""
    keys = ("CP", "BT", "band")
    out = {k: [] for k in keys + tuple(k + "_se" for k in keys) + ("ratio", "ratio_se", "rband", "rband_se")}
    for n in ns:
        acc = {key: [] for key in keys}
        for s in range(seeds):
            rng = np.random.default_rng(base + 7919 * s + 13 * n)
            r = risks_one(K, C, R, L, n, sigma, rng)
            for key in acc:
                acc[key].append(r[key])
        for key in keys:
            a = np.array(acc[key])
            out[key].append(a.mean())
            out[key + "_se"].append(a.std(ddof=1) / np.sqrt(len(a)))
        for name, b in (("ratio", "BT"), ("rband", "band")):
            r, e = ratio_se(np.array(acc["CP"]), np.array(acc[b]))
            out[name].append(r)
            out[name + "_se"].append(e)
    return {key: np.array(v) for key, v in out.items()}


def ratio_se(a, b):
    """Ratio of the means of two paired per-seed arrays and its delta-method standard error."""
    ma, mb = a.mean(), b.mean()
    r = ma / mb
    cov = np.cov(a, b, ddof=1)
    var = r**2 * (cov[0, 0] / ma**2 + cov[1, 1] / mb**2 - 2 * cov[0, 1] / (ma * mb)) / len(a)
    return r, np.sqrt(max(var, 0.0))


def iid_row_ref(K, d, C, n, sigma):
    """sigma^2 K d / (n - d/C): the complex inverse-Wishart mean for nC i.i.d. rows."""
    return sigma**2 * K * d / (n - d / C) if n * C > d else np.nan


def threshold_table(sigma, seeds):
    """Measured peak location of each class across settings, against nC = d."""
    print("\nPeak locations across settings (argmax over n = 1..30 of the mean risk; nC = d marks "
          "the square per-frequency system):")
    print("  K   C  R  L | CP d=RL: nC=d at n=RL/C, peak n | BT d=R: nC=d at n=R/C, peak n | "
          "ratio CP/BT at n=400 (theory L)")
    ns = list(range(1, 31))
    for (K, C, R, L) in [(8, 3, 3, 2), (8, 6, 12, 2), (16, 6, 12, 2), (4, 6, 12, 2), (8, 4, 4, 3), (8, 6, 8, 3), (8, 8, 16, 2)]:
        m = sweep(K, C, R, L, sigma, ns, seeds, RNG0 + 101 * K + 7 * C + R + L)
        big = sweep(K, C, R, L, sigma, [400], seeds, RNG0 + 5 + 101 * K + 7 * C + R + L)
        i_cp, i_bt = int(np.argmax(m["CP"])), int(np.argmax(m["BT"]))
        pk_cp, pk_bt = ns[i_cp], ns[i_bt]
        print(f"  {K:<3d} {C:<2d} {R:<2d} {L:<2d}| {R*L/C:10.2f}                {pk_cp:<4d}  | "
              f"{R/C:8.2f}                  {pk_bt:<4d} | {big['ratio'][0]:6.3f} +/- {big['ratio_se'][0]:.3f} ({L})")
        nb = [x for x in (pk_cp - 1, pk_cp + 1) if 1 <= x <= 30]
        print(f"      CP mean risk at the peak {m['CP'][i_cp]:.3e} +/- {m['CP_se'][i_cp]:.1e}, at its neighbours "
              + ", ".join(f"n={x}: {m['CP'][x-1]:.3e} +/- {m['CP_se'][x-1]:.1e}" for x in nb)
              + f"; BT at the peak {m['BT'][i_bt]:.3e} +/- {m['BT_se'][i_bt]:.1e}")


def aniso(K, C, R, L, sigma, seeds):
    """Underparametrized excess risk in the Sigma prediction metric under anisotropic input covariance."""
    print(f"\nAnisotropic input covariance, K={K} C={C} R={R} L={L}, sigma={sigma}, {seeds} seeds. "
          "n*risk/(K sigma^2) for CP (d=RL) and free-profile block-term (d=R):")
    rng0 = np.random.default_rng(7)
    A = crandn(rng0, C, C)
    covs = [("isotropic", None),
            ("diag 1..100", np.diag(np.sqrt(np.linspace(1, 100, C)))),
            ("random ill-cond", np.linalg.cholesky(A @ A.conj().T / C + 0.01 * np.eye(C)))]
    for name, Sh in covs:
        row = []
        for n in [8, 16, 64]:
            acc = {"CP": [], "BT": []}
            for s in range(seeds):
                rng = np.random.default_rng(RNG0 + 3 + 104729 * s + n)
                r = risks_one(K, C, R, L, n, sigma, rng, Sigma_half=Sh)
                acc["CP"].append(r["CP"]); acc["BT"].append(r["BT"])
            f = n / (K * sigma**2)
            se = lambda a: np.std(a, ddof=1) / np.sqrt(len(a))
            row.append(f"n={n}: CP {f*np.mean(acc['CP']):6.2f} +/- {f*se(acc['CP']):4.2f} "
                       f"BT {f*np.mean(acc['BT']):5.2f} +/- {f*se(acc['BT']):4.2f}")
        print(f"  {name:16s} " + " | ".join(row))
    print(f"  references at n=8, 16, 64: i.i.d.-row CP "
          + ", ".join(f"{iid_row_ref(1, R*L, C, n, 1.0)*n:.2f}" for n in [8, 16, 64])
          + ", BT " + ", ".join(f"{iid_row_ref(1, R, C, n, 1.0)*n:.2f}" for n in [8, 16, 64])
          + f"; classical CP {R*L}, BT {R}")


def main(K=8, C=6, R=12, L=2, sigma=0.15, seeds=400):
    RL = R * L
    ns = list(range(1, 41)) + [60, 100, 200, 400, 1600]
    m = sweep(K, C, R, L, sigma, ns, seeds, RNG0)
    print(f"K={K} C={C} R={R} L={L} (RL={RL}), sigma={sigma}, signal energy 1, {seeds} seeds per n.")
    print(f"Per-frequency unknowns: CP RL={RL}, free-profile block-term R={R}, band-constrained 1; "
          f"rows per frequency nC.")
    print(f"Square per-frequency systems: CP at n = RL/C = {RL/C:g}, block-term at n = R/C = {R/C:g}, "
          f"band-constrained at n = 1/C = {1/C:g}.")
    print("\nMean +/- s.e. over seeds; the ratio is the ratio of the means with its delta-method s.e.")
    print(" n     CP risk               (i.i.d.-row ref)  BT risk               (i.i.d.-row ref)  "
          "band risk             CP/BT")
    for i, n in enumerate(ns):
        if n <= 12 or n in (16, 20, 30, 40, 60, 100, 200, 400, 1600):
            print(f" {n:<5d} {m['CP'][i]:.3e} +/- {m['CP_se'][i]:.1e}  ({iid_row_ref(K, RL, C, n, sigma):.3e})  "
                  f"{m['BT'][i]:.3e} +/- {m['BT_se'][i]:.1e}  ({iid_row_ref(K, R, C, n, sigma):.3e})  "
                  f"{m['band'][i]:.3e} +/- {m['band_se'][i]:.1e}  {m['ratio'][i]:8.3f} +/- {m['ratio_se'][i]:.3f}")
    small = [i for i, n in enumerate(ns) if n <= 40]
    pk_cp = ns[small[int(np.argmax(m["CP"][small]))]]
    pk_bt = ns[small[int(np.argmax(m["BT"][small]))]]
    pk_band = ns[small[int(np.argmax(m["band"][small]))]]
    ratio = m["ratio"]
    i_max = small[int(np.argmax(ratio[small]))]
    j4, j16 = ns.index(400), ns.index(1600)
    ic, ib = ns.index(pk_cp), ns.index(pk_bt)
    print(f"\nmeasured peak of the mean risk: CP at n={pk_cp}, block-term at n={pk_bt}, "
          f"band-constrained at n={pk_band}")
    print(f"  at the CP peak: CP {m['CP'][ic]:.4g} +/- {m['CP_se'][ic]:.3g}, BT {m['BT'][ic]:.4g} +/- {m['BT_se'][ic]:.3g}; "
          f"at the BT peak: BT {m['BT'][ib]:.4g} +/- {m['BT_se'][ib]:.3g}, CP {m['CP'][ib]:.4g} +/- {m['CP_se'][ib]:.3g}")
    print(f"largest CP/BT ratio over n<=40: {ratio[i_max]:.2f} +/- {m['ratio_se'][i_max]:.2f} at n={ns[i_max]}; "
          f"ratio at n=400: {ratio[j4]:.3f} +/- {m['ratio_se'][j4]:.3f}, at n=1600: {ratio[j16]:.3f} +/- "
          f"{m['ratio_se'][j16]:.3f} (free-profile classical ratio L = {L})")
    print(f"corollary: CP/band ratio at n=1600: {m['rband'][j16]:.2f} +/- {m['rband_se'][j16]:.2f} "
          f"(classical RL = {RL})")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(out, exist_ok=True)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    sel = [i for i, n in enumerate(ns) if n <= 40]
    xs = np.array([ns[i] for i in sel])
    eb = dict(ms=3, lw=0.8, capsize=1.5, elinewidth=0.6)
    axA.errorbar(xs, m["CP"][sel], yerr=m["CP_se"][sel], fmt="o-", color=C_CP, label="CP (measured)", **eb)
    axA.errorbar(xs, m["BT"][sel], yerr=m["BT_se"][sel], fmt="s-", color=C_BT, label="block-term, free profile", **eb)
    axA.errorbar(xs, m["band"][sel], yerr=m["band_se"][sel], fmt="^-", color=C_BAND,
                 label="band-constrained (corollary)", **eb)
    axA.set_yscale("log")
    xf = np.linspace(1, 40, 400)
    axA.semilogy(xf, [iid_row_ref(K, RL, C, x, sigma) for x in xf], "--", color=C_CP, lw=0.7)
    axA.semilogy(xf, [iid_row_ref(K, R, C, x, sigma) for x in xf], "--", color=C_BT, lw=0.7)
    axA.axvline(RL / C, color=C_CP, ls=":", lw=0.8)
    axA.axvline(R / C, color=C_BT, ls=":", lw=0.8)
    axA.set_xlabel("$n$ (training functions)")
    axA.set_ylabel("excess risk")
    axA.set_title(f"peaks at $nC=d$: CP $n={RL/C:g}$, block-term $n={R/C:g}$\n"
                  "(dashed: i.i.d.-row reference)", fontsize=8)
    axA.legend(frameon=False, fontsize=6)
    axB.errorbar(xs, ratio[sel], yerr=m["ratio_se"][sel], fmt="d-", color="#0072B2", ms=3, capsize=1.5, elinewidth=0.6)
    axB.axhline(L, color="0.6", ls="--", lw=1, label=f"classical ratio $L={L}$")
    axB.axvline(RL / C, color=C_CP, ls=":", lw=0.8)
    axB.set_yscale("log")
    axB.set_xlabel("$n$ (training functions)")
    axB.set_ylabel(r"$\mathrm{Risk}_{CP}/\mathrm{Risk}_{BT}$")
    axB.set_title("CP / free-profile block-term (full range shown)", fontsize=8)
    axB.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    path = os.path.join(out, "fig_proportional.pdf")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)

    threshold_table(sigma, 200)
    aniso(K, C, R, L, sigma, 400)


if __name__ == "__main__":
    main()
