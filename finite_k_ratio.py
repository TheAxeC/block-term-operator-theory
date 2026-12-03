"""The finite-K dimension ratio of Remark 4 at the FNO and tensorized-FNO configurations of the cited papers.

At a block-term target with RL <= C the Jacobian rank of CP-rank-RL and the dimension of the free-profile
block-term class (R, L) are (complex)

  d*_CP = RL (2C + K - L - 1)          d_BT = R (L (2C - L) + K - 1)

and their ratio, which does not depend on R,

  d*_CP / d_BT = L (2C + K - L - 1) / (L (2C - L) + K - 1),

tends to L as K grows. The parameter counts (complex) of the two parametrizations as the scripts write
them are RL (2C + K) for CP (channel vectors u_t, v_t and a profile per term) and R (2CL + L^2 + K) for
block-term (A_r, B_r, G_r and a profile per block). K is the number of retained frequencies as one
flattened index (Definition 1 of the paper), C the channel width.

Configurations (modes and width) are the settings the papers state; neither paper states a block-term
(R, L), so R and L run over the grid R in {1, 2, 4, 8}, L in {2, 4, 8}, and each row says whether RL <= C,
the range in which the closed forms hold.

  Li et al. (2021), ICLR, arXiv:2010.08895, Section 5: "We set kmax,j = 16, dv = 64 for the 1-d problem
  and kmax,j = 12, dv = 32 for the 2-d problems." Section 4: "choosing kmax,j = 12 which yields
  kmax = 12^d parameters per channel". So K = 16, C = 64 (1D Burgers) and K = 12^2 = 144, C = 32 (2D
  Darcy and 2D Navier-Stokes), K counted as the paper counts kmax.
  Kossaifi et al. (2024), TMLR, arXiv:2310.00120, Section 4.2 (Hyper-parameters): "The model width is set
  in all cases to 64", "modes of 42 and 21 for the height and width, respectively, and an operator width
  of 64", and "For the comparison between our best models, we use all the modes (64 and 32)". So C = 64
  with K = 42 x 21 = 882 and K = 64 x 32 = 2048 as one flattened index.

Run: python3 finite_k_ratio.py (prints only; no figure).
"""

CONFIGS = [
    ("FNO 1D Burgers", 16, 64, "Li et al. 2021, Sec. 5: kmax,j = 16, dv = 64"),
    ("FNO 2D Darcy / Navier-Stokes", 12 ** 2, 32, "Li et al. 2021, Sec. 4-5: kmax,j = 12, kmax = 12^2, dv = 32"),
    ("TFNO 2D Navier-Stokes, ablation", 42 * 21, 64, "Kossaifi et al. 2024, Sec. 4.2: modes 42 x 21, width 64"),
    ("TFNO 2D Navier-Stokes, best", 64 * 32, 64, "Kossaifi et al. 2024, Sec. 4.2: modes 64 x 32, width 64"),
]
R_GRID = [1, 2, 4, 8]
L_GRID = [2, 4, 8]


def ratio(K, C, L):
    return L * (2 * C + K - L - 1) / (L * (2 * C - L) + K - 1)


def dims(K, C, R, L):
    return R * L * (2 * C + K - L - 1), R * (L * (2 * C - L) + K - 1)


def params(K, C, R, L):
    return R * L * (2 * C + K), R * (2 * C * L + L * L + K)


def main():
    print("Remark 4 ratio d*_CP/d_BT = L(2C+K-L-1)/(L(2C-L)+K-1) at the cited configurations; R and L on a stated "
          f"grid (R in {R_GRID}, L in {L_GRID}). Counts are complex; the closed forms are stated for RL <= C <= K.")
    for name, K, C, src in CONFIGS:
        print(f"\n{name}: K = {K}, C = {C}, C <= K {'holds' if C <= K else 'FAILS'}  [{src}]")
        print("  ratio by L (independent of R): " + ", ".join(f"L={L}: {ratio(K, C, L):.3f}" for L in L_GRID)
              + f"   (large-K limit L; K/C = {K / C:.2f})")
        print(f"  {'R':>2s} {'L':>2s} {'RL':>3s} {'RL<=C':>6s} {'d*_CP':>7s} {'d_BT':>7s} {'ratio':>6s} "
              f"{'params CP':>10s} {'params BT':>10s} {'param ratio':>11s}")
        for R in R_GRID:
            for L in L_GRID:
                dc, db = dims(K, C, R, L)
                pc, pb = params(K, C, R, L)
                ok = R * L <= C
                print(f"  {R:2d} {L:2d} {R*L:3d} {'yes' if ok else 'no':>6s} {dc:7d} {db:7d} {dc/db:6.3f} "
                      f"{pc:10d} {pb:10d} {pc/pb:11.3f}")


if __name__ == "__main__":
    main()
