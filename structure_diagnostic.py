"""A data diagnostic for the format choice: does a dense least-squares spectral weight show block-term structure?

The heuristic. Fit the dense per-frequency least-squares weight What[k] in C^{C x C} from data (no
format assumed) and read two ranks off it:

  - the frequency-unfolding rank R_hat: the rank of the K x C^2 matrix whose row k is vec(What[k]).
    A free-profile block-term weight sum_r c_r[k] E_r has unfolding rank R (its slices span
    span{E_1, ..., E_R}); a CP weight with T terms and generic profiles has unfolding rank T.
  - the slice channel rank r_hat: the rank of the C x C slices What[k] (the median over k). A
    block-term weight has slices of rank RL when RL <= C; a CP weight with T terms has rank T. The
    script also reads the pooled channel rank, the rank of the C x KC matrix of all slices side by
    side, which has the same value and pools the signal over the frequencies.

The ratio L_hat = r_hat / R_hat is then the within-block channel rank: L_hat = L > 1 points to the
block-term class (R_hat, L_hat), and L_hat = 1 to CP (block-term with L = 1 is CP). It is a heuristic,
with no theorem behind it: it needs the signal singular values above the noise level, generic factors,
RL <= C (else the slice rank saturates at C) and R, T <= min(K, C^2) (else the unfolding saturates).

Ranks are read by a threshold at the noise edge. Under Assumption 1 the OLS error What[k] - W*[k] has
rows with covariance sigma^2 (X X^H)^{-1}, about sigma^2/n per entry; a complex Gaussian p x q matrix
with entry variance v has largest singular value about sqrt(v)(sqrt(p) + sqrt(q)). The script uses
sigma_hat estimated from the OLS residuals (known from data), the unfolding threshold
1.2 sigma_hat (sqrt(K) + C) / sqrt(n), and for the slices it whitens, What[k] Lchol[k] with
S/n = Lchol Lchol^H, so the slice noise is i.i.d. sigma^2/n, threshold 1.2 sigma_hat 2 sqrt(C) / sqrt(n).

Model: the paper's (Assumption 1, isotropic inputs), with targets drawn as in four_format_ordering.py
(i.i.d. complex Gaussian factors), noise sigma, at several n, over seeds. The script reports the
hit rate (R_hat, L_hat) = (R, L) for block-term targets and L_hat = 1 for CP targets, and the
outcomes when it misses.
Run: python3 structure_diagnostic.py (prints only; no figure).
"""
from collections import Counter

import numpy as np

SEED = 31337
SIGMAS = [0.1, 1.0]
NS = [12, 32, 256]
SEEDS = 100
MARGIN = 1.2


def crandn(rng, *shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def bt_target(rng, K, C, R, L):
    A, B, G, P = crandn(rng, R, C, L), crandn(rng, R, C, L), crandn(rng, R, L, L), crandn(rng, R, K)
    E = np.einsum("ril,rlm,rjm->rij", A, G, B)
    return np.einsum("rk,rij->kij", P, E)


def cp_target(rng, K, C, T):
    U, V, Wf = crandn(rng, C, T), crandn(rng, C, T), crandn(rng, K, T)
    return np.einsum("it,jt,kt->kij", U, V, Wf)


def dense_ls(W0, n, sigma, rng):
    """Per-frequency OLS What, the whitened slices What[k] Lchol[k], and sigma_hat from the residuals."""
    K, C, _ = W0.shape
    X = crandn(rng, K, C, n)
    Y = np.einsum("kij,kjn->kin", W0, X) + sigma * crandn(rng, K, C, n)
    S = np.einsum("kin,kjn->kij", X, X.conj())
    What = np.einsum("kin,kjn->kij", Y, X.conj()) @ np.linalg.inv(S)
    Lc = np.linalg.cholesky(S / n)
    resid = Y - np.einsum("kij,kjn->kin", What, X)
    sigma_hat = np.sqrt((np.abs(resid) ** 2).sum() / (K * C * (n - C)))
    return What, np.einsum("kij,kjm->kim", What, Lc), sigma_hat


def diagnose(What, Wwhite, sigma_hat, n):
    K, C, _ = What.shape
    sv_u = np.linalg.svd(What.reshape(K, C * C), compute_uv=False)
    R_hat = int((sv_u > MARGIN * sigma_hat * (np.sqrt(K) + C) / np.sqrt(n)).sum())
    tau_s = MARGIN * sigma_hat * 2 * np.sqrt(C) / np.sqrt(n)
    slice_ranks = [int((np.linalg.svd(Wwhite[k], compute_uv=False) > tau_s).sum()) for k in range(K)]
    r_hat = int(np.median(slice_ranks))
    L_hat = r_hat / R_hat if R_hat > 0 else float("nan")
    # The same channel rank pooled over frequencies: the C x KC matrix [What[1] Lc[1], ..., What[K] Lc[K]]
    # has the column space of all slices together (RL for block-term, T for CP) and i.i.d. noise.
    sv_c = np.linalg.svd(Wwhite.transpose(1, 0, 2).reshape(C, K * C), compute_uv=False)
    r_pool = int((sv_c > MARGIN * sigma_hat * (np.sqrt(C) + np.sqrt(K * C)) / np.sqrt(n)).sum())
    L_pool = r_pool / R_hat if R_hat > 0 else float("nan")
    return R_hat, r_hat, L_hat, sv_u, L_pool


def fmt_L(L_hat):
    return f"{L_hat:.0f}" if float(L_hat).is_integer() else f"{L_hat:.2f}"


def run_case(label, make, truth, K, C, rng_base, sigma):
    """truth: (R, L) for a block-term target, (T, 1) for CP. A hit for block-term is (R_hat, L_hat) = (R, L);
    for CP it is L_hat = 1 with R_hat = T."""
    print(f"\n{label}, sigma = {sigma}")
    example = None
    for n in NS:
        assert n > C, "the OLS fit and sigma_hat need n > C"
        outcomes = Counter()
        hits = hits_pool = 0
        max_L = max_L_pool = 0.0
        for s in range(SEEDS):
            rng = np.random.default_rng(rng_base + 7919 * s + n)
            W0 = make(rng)
            What, Ww, sh = dense_ls(W0, n, sigma, rng)
            R_hat, r_hat, L_hat, sv, L_pool = diagnose(What, Ww, sh, n)
            outcomes[(R_hat, fmt_L(L_hat))] += 1
            max_L, max_L_pool = max(max_L, L_hat), max(max_L_pool, L_pool)
            hits += (R_hat == truth[0] and L_hat == truth[1])
            hits_pool += (R_hat == truth[0] and L_pool == truth[1])
            if s == 0 and n == NS[-1]:
                example = (sv, sh)
        top = ", ".join(f"(R_hat={a}, L_hat={b}): {c}" for (a, b), c in outcomes.most_common(4))
        print(f"  n={n:<4d} hit rate {hits}/{SEEDS} (pooled channel rank: {hits_pool}/{SEEDS})   per-slice outcomes {top}   "
              f"largest L_hat over the {SEEDS} draws: per-slice {fmt_L(max_L)}, pooled {fmt_L(max_L_pool)}")
    sv, sh = example
    print(f"  seed 0 at n={NS[-1]}: unfolding singular values {np.array2string(sv[:8], precision=3)}, threshold "
          f"{MARGIN*sh*(np.sqrt(K)+C)/np.sqrt(NS[-1]):.3f}")


def main():
    print(f"Structure diagnostic in the model of Assumption 1: sigma in {SIGMAS}, {SEEDS} seeds per n, n in {NS}. "
          f"Reported: hit rate of (R_hat, L_hat) = (R, L) for block-term targets and of L_hat = 1, R_hat = T for "
          f"CP targets, and the most frequent outcomes.")
    cases = [
        ("block-term target (K, C, R, L) = (12, 6, 2, 2), RL <= C",
         lambda rng: bt_target(rng, 12, 6, 2, 2), (2, 2), 12, 6),
        ("block-term target (K, C, R, L) = (16, 8, 2, 3), RL <= C",
         lambda rng: bt_target(rng, 16, 8, 2, 3), (2, 3), 16, 8),
        ("block-term target (K, C, R, L) = (16, 4, 2, 3), RL = 6 > C = 4 (outside the heuristic's range)",
         lambda rng: bt_target(rng, 16, 4, 2, 3), (2, 3), 16, 4),
        ("CP target (K, C, T) = (12, 6, 4), generic profiles",
         lambda rng: cp_target(rng, 12, 6, 4), (4, 1), 12, 6),
        ("CP target (K, C, T) = (16, 8, 6), generic profiles",
         lambda rng: cp_target(rng, 16, 8, 6), (6, 1), 16, 8),
    ]
    for sigma in SIGMAS:
        for i, (label, make, truth, K, C) in enumerate(cases):
            run_case(label, make, truth, K, C, SEED + 100003 * i, sigma)
    print("\nReading: L_hat = r_hat / R_hat. L_hat > 1 integer points to block-term (R_hat, L_hat); L_hat = 1 points "
          "to CP. R_hat above the truth means noise singular values above the threshold (the OLS error at n close "
          "to C is larger than sigma^2/n per entry); R_hat or L_hat below it means signal singular values under the "
          "threshold; with RL > C the slice rank saturates at C, so L_hat is too small at every n.")


if __name__ == "__main__":
    main()
