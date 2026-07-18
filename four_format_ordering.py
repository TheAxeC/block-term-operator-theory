"""Self-contained numerical check of the complete variance-ordering theorem (derivation 10).

The theorem says: on a band-structured target, least-squares over each shipped tensor format has
excess risk sigma^2 * dim(format) / n, with the frequency-dominated dimensions ordering the formats

    block-term (mu_band * K)  <=  Tucker / TT (R * K)  <=  CP (RL * K),

so Risk(CP)/Risk(BT) -> RL/mu_band, Risk(Tucker or TT)/Risk(BT) -> R/mu_band, Risk(CP)/Risk(TT) -> L.

In the fixed-channel reduction (channels frozen generic, the exact-OLS regime of Assumption 1) each
format is a LINEAR subspace of the CP frequency-coefficient space R^{RL x K}, nested as
block-term subset Tucker/TT subset CP, and OLS excess risk = sigma^2 * dim(subspace) / n exactly.
This script builds the three nested subspaces, draws a band target in the smallest, fits OLS over
each, and checks the risks match sigma^2 dim/n and realize the ordering with the predicted ratios.

Disjoint bands (mu_band = 1) for the clean ordering. No PDEBench, no cluster: the model is the
theorem's own, so the constants match exactly. Run: python3 four_format_ordering.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

RNG0 = 4242
COL = {"block-term": "#009E73", "Tucker/TT": "#E69F00", "CP": "#CC79A7"}   # Okabe-Ito


def bands(K, R):
    edges = np.linspace(0, K, R + 1).astype(int)
    return [list(range(edges[r], edges[r + 1])) for r in range(R)]


def subspaces(K, R, L):
    """Orthonormal bases of the three nested format subspaces of the CP coeff space R^{RL*K}.
    A coeff vector is indexed by (t, k), t in [RL] grouped into R blocks of L, k in [K].
    - block-term: per block b, one profile shared by its L terms and supported on band b -> dim K.
    - Tucker/TT: per block b, one profile shared by its L terms over ALL K frequencies -> dim R*K.
    - CP: every (t,k) free -> dim RL*K.
    Nested by construction: block-term subset Tucker/TT subset CP."""
    RL = R * L
    bd = bands(K, R)
    block_of = np.repeat(np.arange(R), L)              # term t -> its block
    D = RL * K

    def idx(t, k):
        return t * K + k

    # Tucker/TT: for each (b, k), the indicator over the L terms of block b at frequency k
    cols_tt = []
    for b in range(R):
        terms = np.where(block_of == b)[0]
        for k in range(K):
            v = np.zeros(D)
            for t in terms:
                v[idx(t, k)] = 1.0
            cols_tt.append(v / np.sqrt(len(terms)))
    Q_tt = np.array(cols_tt).T                          # D x (R*K), orthonormal (disjoint supports)

    # block-term: the subset of those columns with k in the block's own band
    cols_bt = []
    for b in range(R):
        terms = np.where(block_of == b)[0]
        for k in bd[b]:
            v = np.zeros(D)
            for t in terms:
                v[idx(t, k)] = 1.0
            cols_bt.append(v / np.sqrt(len(terms)))
    Q_bt = np.array(cols_bt).T                          # D x K

    Q_cp = np.eye(D)                                    # D x D
    return Q_bt, Q_tt, Q_cp, D


def ols_risk(X, y, theta, Q):
    """Excess risk of OLS constrained to range(Q): fit y on X@Q, map back, measure ||.||^2_{X^T X/n}."""
    coef = np.linalg.lstsq(X @ Q, y, rcond=None)[0]
    th = Q @ coef
    d = th - theta
    n = X.shape[0]
    return float(d @ (X.T @ X) @ d) / n


def run(K=12, R=3, L=2, sigma=0.1, seeds=12):
    RL = R * L
    Q_bt, Q_tt, Q_cp, D = subspaces(K, R, L)
    d_bt, d_tt, d_cp = Q_bt.shape[1], Q_tt.shape[1], D
    print(f"K={K} R={R} L={L} (RL={RL}) | dims: block-term={d_bt} (=K), "
          f"Tucker/TT={d_tt} (=R*K={R*K}), CP={d_cp} (=RL*K={RL*K})")
    print(f"predicted ratios vs block-term: Tucker/TT/BT={R}, CP/BT={RL}; CP/(Tucker/TT)={L}")

    ns = [400, 800, 1600, 3200, 6400]
    curves = {"block-term": (Q_bt, d_bt), "Tucker/TT": (Q_tt, d_tt), "CP": (Q_cp, d_cp)}
    meas = {name: [] for name in curves}
    for n in ns:
        acc = {name: [] for name in curves}
        for s in range(seeds):
            rng = np.random.default_rng(RNG0 + 17 * s + n)
            theta = Q_bt @ rng.standard_normal(d_bt)              # band target (in the smallest subspace)
            X = rng.standard_normal((n, D)) / np.sqrt(D)
            y = X @ theta + sigma * rng.standard_normal(n)
            for name, (Q, _) in curves.items():
                acc[name].append(ols_risk(X, y, theta, Q))
        for name in curves:
            meas[name].append(np.mean(acc[name]))

    # report at the largest n: measured risk vs theory sigma^2 d/n, and the ratios
    n = ns[-1]
    print(f"\nat n={n}:  measured risk  vs  sigma^2 d/n (theory)")
    for name, (Q, d) in curves.items():
        print(f"  {name:11s}: {meas[name][-1]:.4e}  vs  {sigma**2 * d / n:.4e}")
    rb = meas["block-term"][-1]
    print(f"measured ratios vs block-term: Tucker/TT={meas['Tucker/TT'][-1]/rb:.2f} (theory {R}), "
          f"CP={meas['CP'][-1]/rb:.2f} (theory {RL}), "
          f"CP/(Tucker/TT)={meas['CP'][-1]/meas['Tucker/TT'][-1]:.2f} (theory {L})")

    out = os.path.join(os.path.dirname(__file__), "figures"); os.makedirs(out, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    inv = np.array([1.0 / n for n in ns])
    for name, (Q, d) in curves.items():
        axA.plot(inv, meas[name], "o-", color=COL[name], label=f"{name} (measured)")
        axA.plot(inv, sigma**2 * d * inv, "--", color=COL[name], lw=1)
    axA.set_xlabel("$1/n$"); axA.set_ylabel("excess risk")
    axA.set_title(r"risk $=\sigma^2\dim/n$, all three formats", fontsize=8)
    axA.legend(frameon=False, fontsize=6.5)
    names = ["block-term", "Tucker/TT", "CP"]
    dims = [d_bt, d_tt, d_cp]
    axB.bar(names, dims, color=[COL[x] for x in names])
    for i, dd in enumerate(dims):
        axB.text(i, dd, str(dd), ha="center", va="bottom", fontsize=8)
    axB.set_ylabel("estimation dimension"); axB.set_title(r"ordering $K \leq RK \leq RLK$", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_ordering.pdf"), bbox_inches="tight")
    print("saved", os.path.join(out, "fig_ordering.pdf"))


if __name__ == "__main__":
    run()
