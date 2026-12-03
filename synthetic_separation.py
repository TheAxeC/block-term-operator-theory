"""Single-layer generalization separation (Theorem 1) in the fixed-channel reduction of Assumption 1.

Model. n i.i.d. input functions with complex Gaussian spectral coefficients x_i[k] in C^C
(E x x^H = I at each of the K retained frequencies), outputs y_i[k] = W*[k] x_i[k] + noise with
E|noise|^2 = sigma^2 per coordinate. The channel factors are frozen at generic values: RL rank-one
matrices M_t = u_t v_t^T, grouped into R blocks of L, and E_r = sum_{t in block r} M_t (rank L).
At each frequency the classes are linear in their frequency coefficients:

  CP, rank RL:                     W[k] = sum_t w_t[k] M_t                     RL unknowns per k
  free-profile block-term (R, L):  W[k] = sum_r c_r[k] E_r                     R unknowns per k
  band-constrained block-term:     W[k] = c_{r(k)}[k] E_{r(k)}, r(k) the       1 unknown per k
                                   block whose band holds k (disjoint bands)

The free-profile block-term subspace is the set of CP coefficients with w_t[k] = c_r[k] for every
term t of block r: the profile is shared within each block. Each per-frequency regression has nC
rows (the C output coordinates of each of the n samples) and is fitted by ordinary least squares.
The excess risk is the population prediction risk sum_k ||W_hat[k] - W*[k]||_F^2.

Theorem 1 (free-profile class, target a free-profile block-term weight): risk = sigma^2 d / n to
leading order with d_CP = RLK and d_BT = RK, so the CP/block-term ratio tends to L, equal to 1 at L = 1.
Band-constrained corollary (target with disjoint band supports): d_band = K, ratio RL.

Panel A: n * risk / sigma^2 against n for each class, against its dimension d.
Panel B: the CP/block-term risk ratio by L, for Theorem 1 and for the corollary.
Writes figures/fig_synthetic.pdf. Run: python3 synthetic_separation.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG0 = 12345
C_BT, C_CP, C_BAND = "#009E73", "#CC79A7", "#0072B2"


def crandn(rng, *shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def bands(K, R):
    edges = np.linspace(0, K, R + 1).astype(int)
    return np.repeat(np.arange(R), np.diff(edges))          # band index of each frequency


def channels(C, R, L, rng):
    """Frozen channel factors: M (RL, C, C) rank-one, E (R, C, C) with E_r the sum over block r."""
    u, v = crandn(rng, R * L, C), crandn(rng, R * L, C)
    M = np.einsum("ti,tj->tij", u, v)
    E = M.reshape(R, L, C, C).sum(axis=1)
    return M, E


def ols(Phi, y):
    return np.linalg.lstsq(Phi, y, rcond=None)[0]


def one_run(K, C, R, L, n, sigma, rng, target):
    """One draw of the design and noise. target 'free' (profiles over all K) or 'band' (disjoint
    band supports). Returns the excess risks of CP, free-profile block-term, and (band target only)
    band-constrained block-term."""
    M, E = channels(C, R, L, rng)
    band = bands(K, R)
    c = crandn(rng, R, K)
    if target == "band":
        c = c * (band[None, :] == np.arange(R)[:, None])
    Wstar = np.einsum("rk,rij->kij", c, E)
    X = crandn(rng, K, C, n)
    Y = np.einsum("kij,kjn->kin", Wstar, X) + sigma * crandn(rng, K, C, n)
    risks = {"CP": 0.0, "BT": 0.0, "band": 0.0}
    for k in range(K):
        y = Y[k].T.reshape(-1)                                   # rows (sample, output coordinate)
        MX = np.einsum("tij,jn->tni", M, X[k])                  # (RL, n, C)
        EX = np.einsum("rij,jn->rni", E, X[k])                  # (R, n, C)
        Phi_cp = MX.reshape(R * L, -1).T                        # (nC, RL)
        Phi_bt = EX.reshape(R, -1).T                            # (nC, R)
        w = ols(Phi_cp, y)
        risks["CP"] += np.linalg.norm(np.einsum("t,tij->ij", w, M) - Wstar[k]) ** 2
        cb = ols(Phi_bt, y)
        risks["BT"] += np.linalg.norm(np.einsum("r,rij->ij", cb, E) - Wstar[k]) ** 2
        if target == "band":
            r = band[k]
            cr = ols(Phi_bt[:, [r]], y)
            risks["band"] += np.linalg.norm(cr[0] * E[r] - Wstar[k]) ** 2
    return risks


def seed_risks(K, C, R, L, n, sigma, seeds, target, base):
    """Per-seed excess risks of each class, as arrays over the seeds."""
    acc = {"CP": [], "BT": [], "band": []}
    for s in range(seeds):
        rng = np.random.default_rng(base + 1009 * s)
        r = one_run(K, C, R, L, n, sigma, rng, target)
        for key in acc:
            acc[key].append(r[key])
    return {key: np.array(v) for key, v in acc.items()}


def mean_se(a):
    """Mean and standard error of the mean over seeds."""
    return a.mean(), a.std(ddof=1) / np.sqrt(len(a))


def ratio_se(a, b):
    """Ratio of the means of two paired per-seed arrays and its delta-method standard error."""
    ma, mb = a.mean(), b.mean()
    r = ma / mb
    cov = np.cov(a, b, ddof=1)
    var = r**2 * (cov[0, 0] / ma**2 + cov[1, 1] / mb**2 - 2 * cov[0, 1] / (ma * mb)) / len(a)
    return r, np.sqrt(max(var, 0.0))


def main(K=16, C=4, R=4, sigma=0.1, seeds=100):
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(out, exist_ok=True)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    # Panel A: risk = sigma^2 d / n for each class, L = 3
    L = 3
    ns = [100, 200, 400, 800, 1600]
    d = {"CP": R * L * K, "BT": R * K, "band": K}
    th1 = {key: [] for key in d}
    cor = {key: [] for key in d}
    th1_se = {key: [] for key in d}
    cor_se = {key: [] for key in d}
    rows = []
    for n in ns:
        a1 = seed_risks(K, C, R, L, n, sigma, seeds, "free", RNG0 + n)
        a2 = seed_risks(K, C, R, L, n, sigma, seeds, "band", RNG0 + 7 * n + 1)
        for key in d:
            m, e = mean_se(a1[key])
            th1[key].append(m); th1_se[key].append(e)
            m, e = mean_se(a2[key])
            cor[key].append(m); cor_se[key].append(e)
        rows.append((ratio_se(a1["CP"], a1["BT"]), ratio_se(a2["CP"], a2["band"])))
    print(f"Panel A: K={K} C={C} R={R} L={L}, sigma={sigma}, {seeds} seeds per n. "
          f"d_CP=RLK={d['CP']}, d_BT=RK={d['BT']} (free profile), d_band=K={d['band']} (corollary).")
    print("  Two separate runs per n: the Theorem 1 run on a free-profile target, and the corollary run on a "
          "band-supported target with its own seeds and its own CP fit. Every value is mean +/- s.e. over seeds; "
          "each ratio is the ratio of the two means, with a delta-method s.e. over the paired seeds.")
    print("  n      Theorem 1 run (free-profile target): n*risk/sigma^2 CP, BT, ratio CP/BT   |   "
          "corollary run (band target): n*risk/sigma^2 CP, band, ratio CP/band")
    for i, n in enumerate(ns):
        f = n / sigma**2
        (r1, e1), (r2, e2) = rows[i]
        print(f"  {n:<5d}  {f*th1['CP'][i]:7.1f} +/- {f*th1_se['CP'][i]:4.1f}  {f*th1['BT'][i]:6.1f} +/- "
              f"{f*th1_se['BT'][i]:3.1f}  {r1:6.3f} +/- {e1:5.3f}   |   {f*cor['CP'][i]:7.1f} +/- "
              f"{f*cor_se['CP'][i]:4.1f}  {f*cor['band'][i]:5.1f} +/- {f*cor_se['band'][i]:4.2f}  {r2:6.3f} +/- {e2:5.3f}")
    print(f"  theory: Theorem 1 ratio L = {L}; corollary ratio RL = {R*L}")
    i = len(ns) - 1
    z = (d["band"] - ns[i] * cor["band"][i] / sigma**2) / (ns[i] * cor_se["band"][i] / sigma**2)
    print(f"  band-constrained at n={ns[i]}: {ns[i]*cor['band'][i]/sigma**2:.2f} against its dimension "
          f"{d['band']}, {z:.2f} standard errors below it")
    inv = np.array(ns, dtype=float)
    eb = dict(ms=4, capsize=2)
    axA.errorbar(inv, inv * np.array(th1["CP"]) / sigma**2, yerr=inv * np.array(th1_se["CP"]) / sigma**2,
                 fmt="o-", color=C_CP, label="CP (measured)", **eb)
    axA.errorbar(inv, inv * np.array(th1["BT"]) / sigma**2, yerr=inv * np.array(th1_se["BT"]) / sigma**2,
                 fmt="s-", color=C_BT, label="block-term, free profile", **eb)
    axA.errorbar(inv, inv * np.array(cor["band"]) / sigma**2, yerr=inv * np.array(cor_se["band"]) / sigma**2,
                 fmt="^-", color=C_BAND, label="block-term, band-constrained (corollary)", **eb)
    for key, col in [("CP", C_CP), ("BT", C_BT), ("band", C_BAND)]:
        axA.axhline(d[key], color=col, ls="--", lw=0.8)
    axA.set_xscale("log")
    axA.set_xlabel("$n$ (training functions)")
    axA.set_ylabel(r"$n\,\mathrm{risk}/\sigma^2$ (dashed: $d$)")
    axA.set_title(f"risk $=\\sigma^2 d/n$; $R={R}$, $L={L}$, $K={K}$", fontsize=8)
    axA.legend(frameon=False, fontsize=6)
    axA.set_ylim(0, d["CP"] * 1.25)

    # Panel B: the ratio by L
    Ls = [1, 2, 3, 4]
    n = 800
    r1, r2, e1, e2 = [], [], [], []
    print(f"Panel B (n={n}), mean +/- s.e. over seeds of n*risk/sigma^2, and the ratio of means with its s.e.:")
    for L in Ls:
        a1 = seed_risks(K, C, R, L, n, sigma, seeds, "free", RNG0 + 31 * L)
        a2 = seed_risks(K, C, R, L, n, sigma, seeds, "band", RNG0 + 31 * L + 5)
        x1, s1 = ratio_se(a1["CP"], a1["BT"])
        x2, s2 = ratio_se(a2["CP"], a2["band"])
        r1.append(x1); e1.append(s1); r2.append(x2); e2.append(s2)
        f = n / sigma**2
        ms = {key: mean_se(a1[key]) for key in ("CP", "BT")}
        mb = {key: mean_se(a2[key]) for key in ("CP", "band")}
        print(f"  L={L}: Theorem 1 run CP {f*ms['CP'][0]:6.1f} +/- {f*ms['CP'][1]:4.1f}, BT {f*ms['BT'][0]:5.1f} +/- "
              f"{f*ms['BT'][1]:3.1f}, ratio {x1:.3f} +/- {s1:.3f} (theory {L}) | corollary run CP "
              f"{f*mb['CP'][0]:6.1f} +/- {f*mb['CP'][1]:4.1f}, band {f*mb['band'][0]:5.1f} +/- {f*mb['band'][1]:4.2f}, "
              f"ratio {x2:.3f} +/- {s2:.3f} (theory {R*L})")
    print(f"Panel B (n={n}): Theorem 1 CP/BT ratio by L={Ls}: {[round(float(x), 3) for x in r1]} (theory L = {Ls})")
    print(f"Panel B (n={n}): corollary CP/band ratio by L={Ls}: {[round(float(x), 3) for x in r2]} "
          f"(theory RL = {[R * l for l in Ls]})")
    axB.errorbar(Ls, r1, yerr=e1, fmt="s-", color=C_BT, ms=4, capsize=2, label="free profile (Theorem 1)")
    axB.plot(Ls, Ls, "--", color=C_BT, lw=0.8)
    axB.errorbar(Ls, r2, yerr=e2, fmt="^-", color=C_BAND, ms=4, capsize=2, label="band-constrained (corollary)")
    axB.plot(Ls, [R * l for l in Ls], "--", color=C_BAND, lw=0.8)
    axB.axhline(1.0, color="0.6", lw=0.8, ls=":")
    axB.set_yscale("log")
    axB.set_xlabel("within-block channel rank $L$")
    axB.set_ylabel("CP / block-term excess-risk ratio")
    axB.set_title("ratio $L$ (free profile), $RL$ (bands); dashed: theory", fontsize=8)
    axB.set_xticks(Ls)
    axB.legend(frameon=False, fontsize=6.5)

    fig.tight_layout()
    path = os.path.join(out, "fig_synthetic.pdf")
    fig.savefig(path, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    main()
