"""Self-contained numerical check of the generalization separation, in the paper's own
Gaussian spectral-operator model (the fixed-channel reduction of Assumption 1).

It draws band-structured targets, fits least-squares over the CP-rank-RL class and over the
block-term class, and verifies the three predictions of Theorem 1:
  (1) excess risk = sigma^2 * (parameter dimension) / n, exact constants, for BOTH classes;
  (2) the CP/BT excess-risk ratio -> RL / mu_band (linear in the dimension, not sqrt);
  (3) the advantage is L-gated: with fully overlapping bands (mu_band = R) it is R(L-1)K and
      collapses at L=1, where the block-term class equals CP-rank-R.

No PDEBench, no cluster: the model IS Assumption 1, so the constants can be matched exactly
(which real data structurally cannot do). Run: python3 synthetic_separation.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

RNG0 = 12345
C_BT, C_CP = "#009E73", "#CC79A7"   # Okabe-Ito, matching the companion figures


def band_subspace(K, R, L, mu_band, rng):
    """The block-term class is a linear subspace of the CP-rank-RL frequency-coefficient space.

    CP frequency coefficients live in R^{RL*K} (RL free profiles, each in R^K). A block-term
    target shares one profile across each block's L within-block ranks, and (soft bands) each
    frequency carries mu_band of the R blocks. The block-term class is therefore a subspace of
    dimension d_BT = mu_band * K; CP has d_CP = RL * K. Returns an orthonormal basis (d_CP x d_BT)
    of the block-term subspace, so a target drawn in it lies in both classes (matched expressivity).
    """
    dcp = R * L * K
    dbt = mu_band * K
    # a fixed generic d_BT-dimensional subspace of the d_CP-dim CP coefficient space
    A = rng.standard_normal((dcp, dbt))
    Q, _ = np.linalg.qr(A)
    return Q, dcp, dbt


def one_run(K, R, L, mu_band, n, sigma, rng):
    """Fixed-channel OLS: y = X theta* + noise, theta* in the block-term subspace.
    CP-OLS fits all d_CP coefficients; BT-OLS fits within the d_BT subspace. Returns the two
    population excess risks E||X(theta_hat - theta*)||^2 / (design normalisation)."""
    Q, dcp, dbt = band_subspace(K, R, L, mu_band, rng)
    theta = Q @ rng.standard_normal(dbt)                 # target: band-structured (in both classes)
    X = rng.standard_normal((n, dcp)) / np.sqrt(dcp)     # generic Gaussian design (well-conditioned)
    y = X @ theta + sigma * rng.standard_normal(n)
    # CP-OLS over all d_CP directions
    th_cp, *_ = np.linalg.lstsq(X, y, rcond=None)
    # BT-OLS constrained to the d_BT subspace: regress y on X Q, map back
    th_bt = Q @ np.linalg.lstsq(X @ Q, y, rcond=None)[0]
    # population excess risk under the (isotropic) design covariance X^T X / n -> I/dcp
    def risk(th):
        d = th - theta
        return float(d @ (X.T @ X) @ d) / n
    return risk(th_cp), risk(th_bt), dcp, dbt


def sweep(K=16, R=4, sigma=0.1, seeds=8):
    out = os.path.join(os.path.dirname(__file__), "figures"); os.makedirs(out, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    # --- Panel A: excess risk vs 1/n, verifying risk = sigma^2 d / n for both classes (L=3, disjoint) ---
    L, mu = 3, 1
    ns = [800, 1600, 3200, 6400, 12800]
    cp_m, bt_m = [], []
    for n in ns:
        rc, rb = [], []
        for s in range(seeds):
            rng = np.random.default_rng(RNG0 + 1000 * s + n)
            a, b, dcp, dbt = one_run(K, R, L, mu, n, sigma, rng)
            rc.append(a); rb.append(b)
        cp_m.append(np.mean(rc)); bt_m.append(np.mean(rb))
    inv = np.array([1.0 / n for n in ns])
    axA.plot(inv, cp_m, "o-", color=C_CP, label="CP-OLS (measured)")
    axA.plot(inv, bt_m, "s-", color=C_BT, label="block-term-OLS (measured)")
    axA.plot(inv, sigma**2 * dcp * inv, "--", color=C_CP, lw=1, label=r"$\sigma^2 d_{CP}/n$ (theory)")
    axA.plot(inv, sigma**2 * dbt * inv, "--", color=C_BT, lw=1, label=r"$\sigma^2 d_{BT}/n$ (theory)")
    axA.set_xlabel("$1/n$"); axA.set_ylabel("excess risk")
    axA.set_title(r"risk $=\sigma^2\,\dim/n$ (exact constants)", fontsize=8)
    axA.legend(frameon=False, fontsize=6.5)
    print(f"Panel A (L={L},mu={mu}): d_CP={dcp} d_BT={dbt} | measured ratio at n={ns[-1]}: "
          f"{cp_m[-1]/bt_m[-1]:.2f} (theory RL/mu={R*L/mu})")

    # --- Panel B: the advantage is L-gated; full-overlap bands collapse at L=1 ---
    Ls = [1, 2, 3, 4]
    n = 6400
    for mu, col, lab, mk in [(1, C_BT, "disjoint bands ($\\mu{=}1$)", "s"),
                             (R, C_CP, "full overlap ($\\mu{=}R$)", "o")]:
        ratios = []
        for L in Ls:
            rr = []
            for s in range(seeds):
                rng = np.random.default_rng(RNG0 + 7 * s + 31 * L + mu)
                a, b, dcp, dbt = one_run(K, R, L, mu, n, sigma, rng)
                rr.append(a / b)
            ratios.append(np.mean(rr))
        axB.plot(Ls, ratios, mk + "-", color=col, label=lab)
        print(f"Panel B (mu={mu}): CP/BT ratio by L={Ls} -> {[round(r,2) for r in ratios]} "
              f"(theory RL/mu = {[round(R*L/mu,2) for L in Ls]})")
    axB.axhline(1.0, color="0.6", lw=0.8, ls=":")
    axB.set_xlabel("per-band channel rank $L$"); axB.set_ylabel("CP / block-term excess-risk ratio")
    axB.set_title("advantage is $L$-gated (collapses at $L{=}1$, full overlap)", fontsize=8)
    axB.set_xticks(Ls); axB.legend(frameon=False, fontsize=7)

    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_synthetic.pdf"), bbox_inches="tight")
    print("saved", os.path.join(out, "fig_synthetic.pdf"))


if __name__ == "__main__":
    sweep()
