# Jacobian ranks of the per-axis formats at a block-term target

This note derives the closed forms that `per_axis_ordering.py` checks. Each closed form is the complex rank of the Jacobian of $\mathrm{vec}(W)$ with respect to the complex factors of a format, at a block-term target and at a generic point of the format. The ranks are computed by the tangent-space argument of `four_format_ordering.py`: the image of the differential is a sum of tangent spaces, and its dimension is the number of parameters less the gauge and less any extra kernel at the target.

## Setting and notation

The weight of a layer with $d$ Fourier axes is $W \in \mathbb C^{C \times C \times m_1 \times \dots \times m_d}$. Write $K = m_1 \cdots m_d$, $S = m_1 + \dots + m_d$ and identify $W$ with an element of $\mathbb C^{C \times C} \otimes \mathbb C^{K}$ (channel matrix times profile tensor). All dimensions are complex. Every map below is polynomial in the factors, so its Jacobian rank at a point equals the dimension of the image of its differential there, and every "generic" statement holds outside a proper Zariski-closed subset of the factors.

The block-term target with per-axis profiles is $W^* = \sum_{r=1}^R E_r \otimes a_r$ with $E_r = A_r G_r B_r^\top$, $A_r, B_r \in \mathbb C^{C \times L}$, $G_r \in GL(L)$, and $a_r = a_r^{(1)} \otimes \dots \otimes a_r^{(d)}$ with $a_r^{(i)} \in \mathbb C^{m_i}$. The joint-profile target replaces $a_r$ by a free tensor $c_r \in \mathbb C^{m_1 \times \dots \times m_d}$. All factors are drawn independently and generic.

Two tangent spaces recur.

- The rank-$L$ matrices near $E$ form a manifold with tangent space $T_E = \{ D B^\top + A D'^\top \}$, of dimension $L(2C - L)$ and codimension $c_{\mathrm{chan}} = (C - L)^2$ in $\mathbb C^{C \times C}$; $T_E$ is the set of $X$ with $Y^\top X Z = 0$ for $Y$, $Z$ spanning the left and right null spaces of $E$.
- The rank-one tensors near $a = a^{(1)} \otimes \dots \otimes a^{(d)}$ form a manifold with tangent space $T_a = \sum_i a^{(1)} \otimes \dots \otimes \mathbb C^{m_i} \otimes \dots \otimes a^{(d)}$, of dimension $S - d + 1$ and codimension $c_{\mathrm{prof}} = K - S + d - 1$ in $\mathbb C^K$. For $d = 1$, $T_a = \mathbb C^K$ and $c_{\mathrm{prof}} = 0$.

**Lemma A (generic points avoid a subspace).** Let $X \subset \mathbb C^n$ be an irreducible variety that spans $\mathbb C^n$, and $V$ a fixed subspace of codimension $c$. For generic $x_1, \dots, x_q \in X$ with $q \le n$, the $x_j$ are linearly independent and $\dim(V \cap \mathrm{span}(x_1, \dots, x_q)) = \max(0, q - c)$. Proof: the points of $X$ in a proper subspace $U$ form a proper closed subset of $X$, because $X$ spans; so a generic $x_{j+1}$ lies outside $V + \mathrm{span}(x_1, \dots, x_j)$ as long as that sum is proper, and $\dim(V + \mathrm{span}(x_1, \dots, x_q)) = \min(n, n - c + q)$. The same argument with $V = 0$ gives independence. Then $\dim(V \cap \mathrm{span}) = (n - c) + q - \min(n, n - c + q) = \max(0, q - c)$. $\square$

The rank-one tensors, the rank-$L$ matrices and the rank-one matrices each span their ambient space, so Lemma A applies to each.

## 1. Block-term with per-axis profiles

The parametrization is $\phi(A, B, G, a^{(1)}, \dots, a^{(d)}) = \sum_r (A_r G_r B_r^\top) \otimes a_r^{(1)} \otimes \dots \otimes a_r^{(d)}$, with $R(2CL + L^2 + S)$ parameters. Differentiating each factor, the image of $d\phi$ at the target is $\sum_r \mathcal T_r$ with $\mathcal T_r = T_{E_r} \otimes a_r + E_r \otimes T_{a_r}$, because $\{dA\, G B^\top + A\, dG\, B^\top + A G\, dB^\top\} = T_{E_r}$ when $A_r, B_r$ have full column rank and $G_r$ is invertible. The two parts of $\mathcal T_r$ meet in the line $E_r \otimes a_r$, so $\dim \mathcal T_r = L(2C - L) + (S - d + 1) - 1$.

**The kernel of the sum.** Take a relation $\sum_r (X_r \otimes a_r + E_r \otimes D_r) = 0$ with $X_r \in T_{E_r}$, $D_r \in T_{a_r}$, read as a matrix with rows indexed by the channel pair and columns by the frequency. Apply a covector $\psi \in (\mathbb C^K)^*$ that vanishes on $\mathrm{span}(a_1, \dots, a_R)$: $\sum_r \psi(D_r) E_r = 0$. The $E_r$ are independent (Lemma A, $R \le C^2$), so $\psi(D_r) = 0$ for every such $\psi$, and $D_r \in \mathrm{span}(a_1, \dots, a_R)$. The $a_s$ are independent (Lemma A, $R \le K$); write $D_r = \sum_s g_{rs} a_s$. Collecting the coefficient of $a_s$ gives $X_s + \sum_r g_{rs} E_r = 0$. Since $X_s$ and $E_s$ lie in $T_{E_s}$, the off-diagonal coefficients satisfy

- (P), for each row $r$: $\sum_{s \ne r} g_{rs} a_s \in T_{a_r}$ (because $D_r \in T_{a_r}$ and $a_r \in T_{a_r}$);
- (Q), for each column $s$: $\sum_{r \ne s} g_{rs} E_r \in T_{E_s}$.

Conversely, every off-diagonal $g$ satisfying (P) and (Q) gives a relation, with $D_r = \sum_{s \ne r} g_{rs} a_s$ and $X_s = -\sum_{r \ne s} g_{rs} E_r$. The map from relations to off-diagonal $g$ is injective: if every off-diagonal $g_{rs}$ is zero, then $D_r = g_{rr} a_r$, the relation reads $\sum_r (X_r + g_{rr} E_r) \otimes a_r = 0$, and independence of the $a_r$ makes every term zero. So the kernel of $\bigoplus_r \mathcal T_r \to \mathbb C^{C^2 K}$ is isomorphic to $U \cap V$, where $U, V \subset \mathbb C^{R(R-1)}$ are the off-diagonal $g$ satisfying (P), respectively (Q).

**Dimensions of $U$ and $V$.** Condition (P) acts row by row; row $r$ ranges over the coefficient vectors of $\mathrm{span}(a_s : s \ne r) \cap T_{a_r}$, of dimension $\max(0, R - 1 - c_{\mathrm{prof}})$ by Lemma A (the $a_s$, $s \ne r$, are generic rank-one tensors, $T_{a_r}$ is fixed by $a_r$). So $\dim U = R \max(0, R - 1 - c_{\mathrm{prof}})$. Condition (Q) acts column by column; by Lemma A on the rank-$L$ matrices, $\dim V = R \max(0, R - 1 - c_{\mathrm{chan}})$.

**Result.**

$$\operatorname{rank} J_{\mathrm{BT\text{-}pa}} = R\,\big(L(2C - L) + S - d\big) - \kappa_{\mathrm{BT}}, \qquad \kappa_{\mathrm{BT}} = \dim(U \cap V).$$

Always $\kappa_{\mathrm{BT}} \ge \max(0, \dim U + \dim V - R(R-1))$. The value is exact in four cases: $\kappa_{\mathrm{BT}} = 0$ when $R - 1 \le c_{\mathrm{prof}}$ ($U = 0$) or $R - 1 \le c_{\mathrm{chan}}$ ($V = 0$); $\kappa_{\mathrm{BT}} = \dim V$ when $c_{\mathrm{prof}} = 0$ ($U$ is everything, the case $d = 1$); $\kappa_{\mathrm{BT}} = \dim U$ when $L = C$. In the remaining case the script uses the lower bound $\max(0, \dim U + \dim V - R(R-1))$, which is exact when $U$ and $V$ are transversal; that is assumed there, not proved, and the script labels it.

Conditions: $R \le K$, $R \le C^2$, $L \le C$. Under $RL \le C$ the formula is exact with $\kappa_{\mathrm{BT}} = 0$ for every $(m_1, \dots, m_d)$, since $c_{\mathrm{chan}} = (C - L)^2 \ge ((R-1)L)^2 \ge R - 1$.

Parameter count check: $R(2CL + L^2 + S)$ parameters less the gauge per block, $GL(L) \times GL(L)$ acting on $(A_r, G_r, B_r)$ ($2L^2$) and the $d$ independent rescalings of the profile vectors against $E_r$ ($d$), gives $R(L(2C - L) + S - d)$.

The target is a generic point of this format, so the generic rank is the same.

## 2. Block-term with a joint profile, and the flattened block-term

Here $T_{c_r} = \mathbb C^K$, so this is case 1 with $d = 1$, $S = K$, $c_{\mathrm{prof}} = 0$:

$$\operatorname{rank} J_{\mathrm{BT\text{-}joint}} = R\,\big(L(2C - L) + K - 1\big) - R \max\big(0, R - 1 - (C - L)^2\big).$$

It needs only $R \le K$, $R \le C^2$ and independent profiles, so it holds at the per-axis target, at the joint-profile target and at a generic point alike. Under $RL \le C$ it is the block-term formula of `four_format_ordering.py`. The joint-profile block-term at $K = m_1 \cdots m_d$ is the flattened block-term.

## 3. Per-axis CP

**Generic point.** CP of rank $T$ has $T(2C + S)$ parameters and $d + 1$ rescalings per term, so its expected dimension is $\min(T(2C + S - d - 1), C^2 K)$. The Jacobian rank equals it exactly when the CP variety is not defective at that rank (Terracini's lemma: the tangent spaces of the $T$ terms at a generic point are independent, or fill the space). Non-defectiveness is not proved here for general $(C, m_1, \dots, m_d, T)$; the script checks the expected value at every grid setting.

**At the per-axis block-term target**, $T = RL$, term $t = (r, l)$ has $u_t = (A_r G_r)_{:,l}$, $v_t = (B_r)_{:,l}$ and the shared profile vectors $w_t^{(i)} = a_r^{(i)}$. The image of $d\phi$ is $\sum_t \mathrm{span}\{\delta u \otimes v_t \otimes a_r,\ u_t \otimes \delta v \otimes a_r,\ u_t v_t^\top \otimes T_{a_r}\}$. Within block $r$, $\sum_l (\delta u_l\, v_l^\top + u_l\, \delta v_l^\top)$ ranges over $T_{E_r}$ (the $u_l$ are the independent columns of $A_r G_r$, the $v_l$ those of $B_r$), so the image is

$$\sum_r \Big( T_{E_r} \otimes a_r + \sum_{l} u_{rl} v_{rl}^\top \otimes T_{a_r} \Big).$$

Each $u_t v_t^\top \otimes a_r$ already lies in $T_{E_r} \otimes a_r$. The relation argument of case 1 runs with the $RL$ rank-one matrices $u_t v_t^\top$ in place of the $E_r$: for a relation $\sum_r X_r \otimes a_r + \sum_t u_t v_t^\top \otimes D_t = 0$ with $D_t \in T_{a_{r(t)}}$, a covector vanishing on the $a_s$ gives $\sum_t \psi(D_t) u_t v_t^\top = 0$; the $u_t v_t^\top$ are independent (Lemma A, $RL \le C^2$), so $D_t = \sum_s g_{ts} a_s$; the coefficient of $a_s$ gives $X_s + \sum_t g_{ts} u_t v_t^\top = 0$, and the terms with $t$ in block $s$ lie in $T_{E_s}$. The kernel beyond the in-block overlaps is $U \cap V \subset \mathbb C^{RL(R-1)}$ (coefficients $g_{ts}$, $s \ne r(t)$), with

- (P), for each term $t$: $\sum_{s \ne r(t)} g_{ts} a_s \in T_{a_{r(t)}}$, so $\dim U = RL \max(0, R - 1 - c_{\mathrm{prof}})$;
- (Q), for each block $s$: $\sum_{t \notin s} g_{ts} u_t v_t^\top \in T_{E_s}$, the $(R-1)L$ rank-one matrices of the other blocks being generic, so $\dim V = R \max(0, (R-1)L - c_{\mathrm{chan}})$ by Lemma A on the rank-one matrices.

Counting: block $r$ contributes $L(2C - L) + L(S - d)$ ($T_{E_r} \otimes a_r$ plus, for each $l$, $T_{a_r}$ modulo $a_r$), so

$$\operatorname{rank} J_{\mathrm{CP\text{-}pa}}(W^*) = RL\,(2C - L + S - d) - \kappa_{\mathrm{CP}}, \qquad \kappa_{\mathrm{CP}} = \dim(U \cap V).$$

The exact cases are as in case 1: $\kappa_{\mathrm{CP}} = 0$ when $R - 1 \le c_{\mathrm{prof}}$ or $(R-1)L \le c_{\mathrm{chan}}$; $\kappa_{\mathrm{CP}} = \dim V$ when $c_{\mathrm{prof}} = 0$. Otherwise the script uses $\max(0, \dim U + \dim V - RL(R-1))$ and labels it as assuming transversality. Conditions: $R \le K$, $RL \le C^2$. Under $RL \le C$, $(C - L)^2 \ge ((R-1)L)^2 \ge (R-1)L$, so $\kappa_{\mathrm{CP}} = 0$.

The flattened case ($d = 1$, $c_{\mathrm{prof}} = 0$) gives $RL(2C + K - L - 1) - R\max(0, (R-1)L - (C-L)^2)$, which reduces to the `four_format_ordering.py` value $RL(2C + K - 2) - RL(L - 1)$ under $RL \le C$ and gives 116 at $(K, C, R, L) = (16, 4, 2, 3)$, the value measured there. For $d \ge 2$ and $R - 1 \le c_{\mathrm{prof}}$ the kernel vanishes even when $RL > C$: a shared profile vector $a_{r'}$ of another block does not lie in $T_{a_r}$, so the mixing that lowers the flattened rank at $RL > C$ cannot happen.

Generic minus target, where both are exact and the generic point is not defective: $RL(2C + S - d - 1) - RL(2C - L + S - d) = RL(L - 1)$, the same as in the flattened case.

## 4. Per-axis Tucker

**Lemma B.** Let $F_i \in \mathbb C^{n_i \times r_i}$ have full column rank and the core $\mathcal G \in \mathbb C^{r_1 \times \dots \times r_N}$ have full multilinear rank. The Jacobian of $(\mathcal G, F_1, \dots, F_N) \mapsto \mathcal G \times_1 F_1 \cdots \times_N F_N$ has rank $\prod_i r_i + \sum_i r_i (n_i - r_i)$. Proof: take a kernel element, $d\mathcal G \times_j F_j + \sum_i \mathcal G \times_i dF_i \times_{j \ne i} F_j = 0$. Multiply mode $i$ by the projector $P_i^\perp$ onto the complement of $\mathrm{col}(F_i)$; every term with $F_i$ in mode $i$ vanishes and $(P_i^\perp dF_i)\, \mathcal G_{(i)} (\bigotimes_{j \ne i} F_j)^\top = 0$ remains. The matrix $\mathcal G_{(i)} (\bigotimes_{j \ne i} F_j)^\top$ has full row rank $r_i$, so $P_i^\perp dF_i = 0$ and $dF_i = F_i X_i$ for some $X_i \in \mathbb C^{r_i \times r_i}$. Substituting, $(d\mathcal G + \sum_i \mathcal G \times_i X_i) \times_j F_j = 0$, and the $F_j$ are injective, so $d\mathcal G = -\sum_i \mathcal G \times_i X_i$. The kernel is therefore parametrized by $(X_1, \dots, X_N)$ injectively, of dimension $\sum_i r_i^2$, and the rank is $\prod r_i + \sum n_i r_i - \sum r_i^2$. $\square$

The script writes the target at its own multilinear rank (HOSVD), so Lemma B applies at the target; a generic point at the same ranks satisfies it too, so target and generic ranks agree.

**Multilinear rank of the per-axis target.** Mode 1 (and mode 2): the column space of the mode-1 unfolding is $\sum_r \mathrm{col}(A_r G_r)$, of dimension $p = \min(RL, C)$. Mode $2 + i$: the unfolding is $\sum_r a_r^{(i)} \otimes (\mathrm{vec}\,E_r \otimes \bigotimes_{j \ne i} a_r^{(j)})^\top$ with independent right factors, so its rank is $s_i = \min(R, m_i)$. Hence

$$\operatorname{rank} J_{\mathrm{Tucker\text{-}pa}} = p^2 \prod_i s_i + 2p(C - p) + \sum_i s_i (m_i - s_i).$$

Under $RL \le C$ and $R \le m_i$ for every $i$: $(RL)^2 R^d + 2RL(C - RL) + R(S - dR)$. For $d = 1$ this is the flattened Tucker formula of `four_format_ordering.py`.

**Joint-profile target.** Mode $2 + i$ has rank $s_i = \min(m_i, R K / m_i)$ (the column spaces of the $R$ generic unfoldings $c_{r,(i)} \in \mathbb C^{m_i \times K/m_i}$ add up), the channel modes $p$ as before; the same formula applies with these $s_i$.

The flattened Tucker $(R, RL, RL)$ at $RL > C$ has channel factors with more columns than rows; its image is the set of multilinear rank $(R, p, p)$, so its rank is $Rp^2 + R(K - R) + 2p(C - p)$, which is 60 at $(16, 4, 2, 3)$ as measured there.

## 5. Per-axis tensor train

**Lemma C.** For TT cores $\mathcal G_1 \in \mathbb C^{n_1 \times b_1}$, $\mathcal G_k \in \mathbb C^{b_{k-1} \times n_k \times b_k}$, $\mathcal G_N \in \mathbb C^{b_{N-1} \times n_N}$ whose left and right interface matrices have full rank $b_k$ (the TT ranks of $W$ are exactly $b$), the Jacobian of the core-to-tensor map has rank $\sum_{k=1}^N b_{k-1} n_k b_k - \sum_{k=1}^{N-1} b_k^2$ with $b_0 = b_N = 1$. This is the dimension of the manifold of tensors of TT rank exactly $b$ (Holtz, Rohwedder and Schneider, "On manifolds of tensors of fixed TT-rank", Numer. Math. 120, 2012), and the kernel of the differential is the Lie algebra of the gauge group $\prod_{k=1}^{N-1} GL(b_k)$ inserting $X_k, X_k^{-1}$ between cores $k$ and $k + 1$. The kernel argument is that of Lemma B applied bond by bond: projecting a kernel element onto the complement of the left interface at bond $k$ leaves only the variation of core $k$ modulo the gauge, and the full-rank interfaces force it to be a gauge direction. This paragraph is a sketch; the full proof is the cited one.

The script writes the target at its own TT ranks (TT-SVD), cores in the library order $(C_{\mathrm{in}}, C_{\mathrm{out}}, m_1, \dots, m_d)$.

**TT ranks of the per-axis target.** Bond 1, $(C_{\mathrm{in}}) | (\text{rest})$: $b_1 = p = \min(RL, C)$. Bond 2, $(C_{\mathrm{in}}, C_{\mathrm{out}}) | (m_1, \dots, m_d)$: $W^* = \sum_r \mathrm{vec}(E_r) \otimes a_r$, so $b_2 = \min(R, K)$. Bond $q + 2$ for $q = 1, \dots, d - 1$, $(C_{\mathrm{in}}, C_{\mathrm{out}}, m_1..m_q) | (m_{q+1}..m_d)$: the left factors $\mathrm{vec}(E_r) \otimes a_r^{(1)} \otimes \dots \otimes a_r^{(q)}$ are independent and the right ones are $R$ generic rank-one tensors in $\mathbb C^{m_{q+1} \cdots m_d}$, so $b_{q+2} = \min(R, m_{q+1} \cdots m_d)$. With $n = (C, C, m_1, \dots, m_d)$,

$$\operatorname{rank} J_{\mathrm{TT\text{-}pa}} = \sum_{k=1}^{d+2} b_{k-1} n_k b_k - \sum_{k=1}^{d+1} b_k^2.$$

Under $RL \le C$ and $R \le m_d$ (then every $b_{q+2} = R$): $CRL + CR^2L + R^2(S - m_d) + R m_d - R^2L^2 - dR^2$. The last axis enters differently from the others, so the TT rank depends on the order of the Fourier axes. For $d = 1$ this is the flattened TT formula of `four_format_ordering.py` (with the cores in the order $(K, C_{\mathrm{in}}, C_{\mathrm{out}})$ there, which gives the same count).

**Joint-profile target.** $b_1 = p$, $b_2 = \min(R, K)$ and, for the split after axis $q$ with $P_l = m_1 \cdots m_q$, $P_r = m_{q+1} \cdots m_d$, $b_{q+2} = \min(R \min(P_l, P_r), P_r)$ (block $r$ contributes the rank $\min(P_l, P_r)$ of its profile's unfolding, the channel factors keep the blocks apart, and the right side has dimension $P_r$).

The flattened TT $(R, RL)$ at $RL > C$ has image the TT rank $(R, p)$ set, rank $KR + RCp + pC - R^2 - p^2$, which is 60 at $(16, 4, 2, 3)$ as measured there.

## 6. Which formats represent the joint-profile target

The per-axis Tucker and TT formats represent it exactly at the ranks of sections 4 and 5 (full ranks on the frequency modes in general). The joint-profile block-term $(R, L)$ and every flattened format at $K = m_1 \cdots m_d$ represent it exactly (it is a flattened block-term target).

Per-axis CP of rank $RL$ and per-axis block-term $(R, L)$ do not, for $d \ge 2$, whenever the unfolding $M$ with rows $(C_{\mathrm{in}}, k_1)$ and columns $(C_{\mathrm{out}}, k_2, \dots, k_d)$ has rank above $RL$. A per-axis CP term $u \otimes v \otimes w^{(1)} \otimes \dots \otimes w^{(d)}$ has $M = (u \otimes w^{(1)})(v \otimes w^{(2)} \otimes \dots)^\top$, of rank one, so a per-axis CP of rank $T$ has $\operatorname{rank} M \le T$; a per-axis block-term block has $M = (A_r G_r \otimes a_r^{(1)})(B_r \otimes a_r^{(2)} \otimes \dots)^\top$, of rank at most $L$. At the joint target $M = \sum_r E_r \boxtimes c_{r,(1)}$ (Kronecker product with the $m_1 \times K/m_1$ unfolding of $c_r$), each term of rank $L \min(m_1, K/m_1)$, and the script measures $\operatorname{rank} M$ against the expected $\min(RL\min(m_1, K/m_1), Cm_1, CK/m_1)$. Where the measured rank exceeds $RL$, the two formats cannot represent the target, and no rank comparison with them is made. Per-axis CP represents it at rank $RL$ times the tensor rank of the $c_r$ (for $d = 2$, $RL \min(m_1, m_2)$, which the bound shows is the exact CP rank when $RL\min(m_1, m_2) \le C\min(m_1, m_2)$), and per-axis block-term with $R$ times that many blocks; the script does not measure these.

## 7. Gaps and ordering at the per-axis target

Under $RL \le C$ and $R \le m_i$ for every $i$, with $\mathrm{BT} = R(L(2C - L) + S - d)$:

- CP minus block-term: $R(L - 1)(S - d)$.
- TT minus block-term: $R(R - 1)\big(L(C - L) + S - m_d - d\big)$.
- Tucker minus block-term: $RL^2(R^{d+1} - 2R + 1) - dR(R - 1) = R(R-1)\big(L^2(R^d + R^{d-1} + \dots + R - 1) - d\big)$.

For $d = 1$ ($S = K$, $m_d = K$) these are the flattened gaps $R(L-1)(K-1)$, $R(R-1)(LC - L^2 - 1)$ and $R(R-1)(L^2(R-1) - 1)$.

All three gaps are nonnegative: $S - d \ge 0$; $S - m_d - d \ge -1$ and $L(C - L) \ge 1$; and for $R \ge 2$, $L^2(R + \dots + R^d - 1) \ge 2d - 1 \ge d$. So the per-axis block-term is the smallest per-axis format at its own target, as in the flattened case. The order of the other three changes:

- Tucker minus TT: $R(R - 1)\big(L^2 (R + R^2 + \dots + R^d) - LC - (S - m_d)\big)$. For $d = 1$ this is $R(R-1)L(RL - C) \le 0$, so Tucker $\le$ TT in the flattened case. For $d \ge 2$ the core of size $(RL)^2 R^d$ makes it positive unless $C$ is large against $RL$: Tucker exceeds TT exactly when $L^2(R + \dots + R^d) > LC + S - m_d$.
- TT minus CP: $R\big((R - 1)(L(C - L) + S - m_d - d) - (L - 1)(S - d)\big)$. The flattened CP gap grows with the product $K$ of the axis sizes, the per-axis CP gap only with their sum $S$, so CP moves below TT when $(L - 1)(S - d) < (R - 1)(L(C - L) + S - m_d - d)$; for $R = 1$ TT equals block-term and CP lies above it.

At every grid setting with $RL \le C$ the measured per-axis order at the target is block-term $<$ CP $<$ TT $<$ Tucker. The flattened formats at the same target are ordered block-term $<$ Tucker $\le$ TT $<$ CP at the seven settings with $R \le m_i$ for every $i$ (Tucker equals TT when $RL = C$), so there CP moves from last to second and Tucker from second to last. The flattened ordering itself needs more than $RL \le C$: flattened Tucker $\le$ TT holds iff $RL \le C$ (for $R \ge 2$), but flattened TT $\le$ CP holds iff $(R-1)(L(C-L)-1) \le (L-1)(K-1)$, so for small $K$ flattened CP drops below Tucker and TT; at $(m_1, m_2, C, R, L) = (4, 2, 6, 3, 2)$, $(2, 2, 6, 3, 2)$ and $(2, 2, 2, 6, 3, 2)$ ($K = 8, 4, 8$) the measured flattened order is block-term $<$ CP $<$ Tucker $=$ TT. At the $RL > C$ settings the per-axis order is block-term $<$ TT $<$ CP $<$ Tucker at $(m_1, m_2, C, R, L) = (4, 3, 4, 2, 3)$, and block-term $=$ TT $<$ CP $\le$ Tucker at the three settings with $m_i = 2$ and $RL > C$; there TT and block-term have the same rank.
