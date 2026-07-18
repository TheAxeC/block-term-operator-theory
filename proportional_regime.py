"""Self-contained check of the proportional-regime (random-matrix) analysis (derivation 12).

Classical theory gives excess risk sigma^2 dim/n when n >> dim. In the proportional regime (n and dim
comparable) the exact risk is sigma^2 dim/(n - dim - 1) (inverse-Wishart, underparametrized) and, past
the interpolation threshold, the min-norm ridgeless double-descent curve. Because CP and block-term have
DIFFERENT dimensions d_CP = RL*K and d_BT = mu_band*K, their interpolation thresholds differ: CP peaks
at n = d_CP while block-term (threshold d_BT << d_CP) stays classical. This script sweeps n across both
thresholds and checks three predictions:
  (1) underparametrized risk = sigma^2 * d / (n - d - 1) exactly, for both formats;
  (2) the CP risk shows a double-descent PEAK at n = d_CP, while block-term is smooth throughout;
  (3) the separation ratio Risk_CP/Risk_BT diverges as n -> d_CP, versus the classical RL/mu_band.

Fixed-channel reduction, isotropic Gaussian design, well-specified (realizable) target in the block-term
subspace, so bias is zero underparametrized and the overparam bias is the min-norm shrinkage term.
Run: python3 proportional_regime.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

RNG0 = 90210
C_BT, C_CP = "#009E73", "#CC79A7"


def excess_risk(d_fit, d_true, n, sigma, r2, rng):
    """One draw. Target theta* in R^{d_fit}, supported on the first d_true coords (block-term subspace),
    energy ||theta*||^2 = r2. Isotropic design X (n x d_fit). OLS if n > d_fit else min-norm interpolation.
    Excess risk = ||theta_hat - theta*||^2 (isotropic test metric = population risk)."""
    theta = np.zeros(d_fit)
    sub = rng.standard_normal(d_true)
    theta[:d_true] = sub / np.linalg.norm(sub) * np.sqrt(r2)
    X = rng.standard_normal((n, d_fit))
    y = X @ theta + sigma * rng.standard_normal(n)
    if n > d_fit:
        th = np.linalg.lstsq(X, y, rcond=None)[0]                 # OLS
    else:
        th = X.T @ np.linalg.solve(X @ X.T + 1e-10 * np.eye(n), y)  # min-norm ridgeless
    d = th - theta
    return float(d @ d)


def exact_curve(d, n, sigma, r2):
    """Exact isotropic risk: inverse-Wishart underparam, Hastie et al. ridgeless overparam."""
    g = d / n
    if n > d + 1:                                                 # underparametrized
        return sigma**2 * d / (n - d - 1)
    if d > n + 1:                                                 # overparametrized (min-norm)
        return r2 * (1.0 - 1.0 / g) + sigma**2 / (g - 1.0)
    return np.nan                                                 # near the exact threshold (n ~ d)


def aniso_invariance(d=20, sigma=0.3, seeds=400):
    """Breiman-Freedman check: the underparametrized OLS excess risk in the Sigma (prediction) metric is
    sigma^2 d/(n-d-1) INDEPENDENT of the design covariance Sigma. Confirms the anisotropic case of the
    proportional-regime theorem is exact (Sigma cancels by whitening), not merely qualitative."""
    rng = np.random.default_rng(7)
    print("Anisotropic invariance (Breiman-Freedman): OLS excess risk in the Sigma-metric vs "
          "sigma^2 d/(n-d-1)")
    A = rng.standard_normal((d, d))
    covs = [("isotropic", np.eye(d)),
            ("diag 1..100 (cond 100)", np.diag(np.linspace(1, 100, d))),
            ("random ill-cond SPD", A @ A.T / d + 0.05 * np.eye(d))]
    for name, S in covs:
        Sh = np.linalg.cholesky(S)
        row = []
        for n in [40, 80]:
            acc = []
            for _ in range(seeds):
                Z = rng.standard_normal((n, d)); X = Z @ Sh.T
                theta = rng.standard_normal(d)
                y = X @ theta + sigma * rng.standard_normal(n)
                th = np.linalg.lstsq(X, y, rcond=None)[0]
                dl = th - theta
                acc.append(float(dl @ S @ dl))
            row.append((n, np.mean(acc), sigma**2 * d / (n - d - 1)))
        print(f"  {name:24s} " + " | ".join(f"n={n}: {m:.4f} (theory {t:.4f})" for n, m, t in row))


def run(K=8, R=3, L=2, sigma=0.15, r2=1.0, seeds=40):
    d_bt = K                    # disjoint bands, mu_band = 1
    d_cp = R * L * K
    print(f"K={K} R={R} L={L}: d_BT={d_bt} (=K), d_CP={d_cp} (=RL*K); classical ratio RL/mu={R*L}")
    ns = sorted(set(list(range(4, d_cp + 30, 2)) + [d_cp + 40, d_cp + 80, d_cp + 160, 8 * d_cp]))
    ns = [n for n in ns if abs(n - d_bt) > 1 and abs(n - d_cp) > 1]   # skip the exact singular points
    rb, rc = [], []
    for n in ns:
        b, c = [], []
        for s in range(seeds):
            rng = np.random.default_rng(RNG0 + 13 * s + n)
            b.append(excess_risk(d_bt, d_bt, n, sigma, r2, rng))
            c.append(excess_risk(d_cp, d_bt, n, sigma, r2, rng))
        rb.append(np.mean(b)); rc.append(np.mean(c))
    rb, rc = np.array(rb), np.array(rc)

    # report at a few n: measured vs exact, and the diverging ratio near the CP threshold
    print("\n n     Risk_BT (meas / exact)      Risk_CP (meas / exact)      ratio  vs classical RL/mu")
    for n in [d_bt + 6, d_cp - 8, d_cp + 6, d_cp + 40, 8 * d_cp]:
        i = ns.index(min(ns, key=lambda m: abs(m - n)))
        eb, ec = exact_curve(d_bt, ns[i], sigma, r2), exact_curve(d_cp, ns[i], sigma, r2)
        print(f" {ns[i]:4d}  {rb[i]:.3e} / {eb:.3e}     {rc[i]:.3e} / {ec:.3e}     "
              f"{rc[i]/rb[i]:6.2f}  ({R*L})")
    # asymptotic check
    print(f"\nlarge-n ratio -> RL/mu_band = {R*L} (classical); near n=d_CP={d_cp} the ratio diverges.")

    out = os.path.join(os.path.dirname(__file__), "figures"); os.makedirs(out, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    axA.plot(ns, rb, "s", color=C_BT, ms=3, label="block-term (measured)")
    axA.plot(ns, rc, "o", color=C_CP, ms=3, label="CP (measured)")
    xs = np.array(sorted(ns))
    axA.plot(xs, [exact_curve(d_bt, n, sigma, r2) for n in xs], "-", color=C_BT, lw=1)
    axA.plot(xs, [exact_curve(d_cp, n, sigma, r2) for n in xs], "-", color=C_CP, lw=1)
    axA.axvline(d_cp, color="0.6", ls=":", lw=0.8)
    axA.text(d_cp, axA.get_ylim()[1] * 0.9, r"$n=d_{CP}$", fontsize=6.5, ha="center")
    axA.set_xlabel("$n$"); axA.set_ylabel("excess risk"); axA.set_ylim(0, min(3.0, np.nanmax(rc) * 1.1))
    axA.set_title("CP peaks at its threshold; block-term smooth", fontsize=8)
    axA.legend(frameon=False, fontsize=6.5)
    ratio = rc / rb
    axB.plot(ns, ratio, "d-", color="#0072B2", ms=3, label="measured ratio")
    axB.axhline(R * L, color="0.6", ls="--", lw=1, label=f"classical $RL/\\mu={R*L}$")
    axB.axvline(d_cp, color="0.6", ls=":", lw=0.8)
    axB.set_xlabel("$n$"); axB.set_ylabel(r"$\mathrm{Risk}_{CP}/\mathrm{Risk}_{BT}$")
    axB.set_ylim(0, min(40, np.nanmax(ratio) * 1.1))
    axB.set_title(r"separation diverges near $n=d_{CP}$", fontsize=8)
    axB.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_proportional.pdf"), bbox_inches="tight")
    print("saved", os.path.join(out, "fig_proportional.pdf"))


if __name__ == "__main__":
    run()
    print()
    aniso_invariance()
