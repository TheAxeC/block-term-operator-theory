# How the neuraloperator library factorizes 2D and 3D spectral weights

Answer: per Fourier axis. In the tensorized FNO of Kossaifi et al. as implemented in `neuraloperator` (with the `tltorch` backend), the spectral weight of a $d$-dimensional layer is a tensor of shape `(in_channels, out_channels, m_1, ..., m_d)`, one tensor mode per Fourier axis, and the CP, Tucker and TT factorizations are taken over exactly those modes. No code path flattens the frequency axes into one index. So a library CP term has a frequency profile that is a rank-one outer product across the axes, $w_t[k_1, \dots, k_d] = w^{(1)}_t[k_1] \cdots w^{(d)}_t[k_d]$, a library Tucker weight has one frequency factor per axis, and a library TT weight has one core per axis. The paper's Definition 1 gives each CP term a free profile over one flattened frequency index; that matches the library only for 1D layers ($d = 1$).

Sources read: `neuraloperator/neuraloperator` at commit `a6648eeeb60fe0837f2d7d021517a945a159a0c8` (main, committed 2026-10-17) and at tag `2.0.0` (the latest release, published 2025-10-22); `tensorly/torch` (tltorch) at commit `25c915d554476d62dfc80c91de8e50fcd3d13542` (main, committed 2026-08-12; latest tag `0.5.0`). Fetched with `gh api repos/<owner>/<repo>/contents/<path>?ref=<sha>`.

## The weight tensor has one mode per Fourier axis

`neuralop/layers/spectral_convolution.py` (main, lines 353-371; the same lines are 335-337 and 347 at tag 2.0.0):

```python
            weight_shape = (in_channels, *max_n_modes)
        else:
            weight_shape = (in_channels, out_channels, *max_n_modes)
        ...
        self.weight = FactorizedTensor.new(
            weight_shape,
            rank=self.rank,
            factorization=factorization,
            fixed_rank_modes=fixed_rank_modes,
            **tensor_kwargs,
            dtype=torch.cfloat,
        )
```

`max_n_modes` is the list of retained modes per axis (lines 314-322: "n_modes is the total number of modes kept along each dimension"; `self.order = len(self.n_modes)`), with the last axis halved for real data (lines 405-416: `n_modes[-1] = n_modes[-1] // 2 + 1`). For a 2D layer the weight is therefore `(C_in, C_out, m_1, m_2 // 2 + 1)`, a fourth-order tensor, and for a 3D layer a fifth-order tensor.

## tltorch factorizes every mode of that shape

`tltorch/factorized_tensors/factorized_tensors.py`:

- CP, `CPTensor.new` (lines 96-102): `factors = [nn.Parameter(torch.empty((s, rank), device=device, dtype=dtype)) for s in shape]`, one factor matrix per mode of `weight_shape`, so one per Fourier axis.
- Tucker, `TuckerTensor.new` (lines 234-241): `core = nn.Parameter(torch.empty(rank, ...))` and `factors = [nn.Parameter(torch.empty((s, r), ...)) for (s, r) in zip(shape, rank)]`, one factor per mode and a core of order $2 + d$.
- TT, `TTTensor.new` (lines 382-386): `factors = [nn.Parameter(torch.empty((rank[i], s, rank[i+1]), ...)) for i, s in enumerate(shape)]`, one core per mode, the channel modes first and then one core per Fourier axis.

`FactorizedTensor.new` (`tltorch/factorized_tensors/core.py`, lines 195-230) dispatches on the factorization name and calls `cls.new(shape, rank, **kwargs)` with the shape unchanged.

## The forward contraction uses one factor per Fourier axis

`neuralop/layers/spectral_convolution.py` (main):

- CP, `_contract_cp`, line 68 (line 67 at 2.0.0): `factor_syms += [xs + rank_sym for xs in x_syms[2:]]  # x, y, ...`, each spatial-frequency index of the input gets its own CP factor sharing the rank index.
- Tucker, `_contract_tucker`, line 97 (line 96 at 2.0.0): `factor_syms += [xs + rs for (xs, rs) in zip(x_syms[2:], core_syms[2:])]`, one Tucker factor per frequency axis.
- TT, `_contract_tt`, lines 111 and 120-121 (line 120 at 2.0.0): `weight_syms = list(x_syms[1:])` and `tt_syms.append([rank_syms[i], s, rank_syms[i + 1]])`, one TT core per channel mode and per frequency axis.

With `implementation="reconstructed"` the factorized tensor is first rebuilt to the dense `(C_in, C_out, m_1, ..., m_d)` array (`_contract_dense`, `weight.to_tensor()`), which changes how the product is computed and leaves the parametrization per-axis.

## The tensorized-FNO model and the legacy layer

- `neuralop/models/fno.py` (main), class `TFNO` (line 516): "TFNO is an FNO with Tucker factorization enabled by default." and line 549 `kwargs.setdefault("factorization", "Tucker")`; the weights are those of the `SpectralConv` above.
- `neuralop/layers/legacy_spectral_convolution.py` (main), the older layer: `weight_shape = (in_channels, out_channels, *half_total_n_modes)` (line 334), and with `joint_factorization` the factorized tensor has shape `(self.n_weights_per_layer * n_layers, *weight_shape)` (line 341), with `self.n_weights_per_layer = 2 ** (self.order - 1)`, one extra mode stacking the layers and the frequency corners, and still one mode per Fourier axis. Its CP and Tucker contractions use the same per-axis lines (79 and 108).
- The paper itself (Kossaifi et al., arXiv:2310.00120, Section 3.5, eq. (4) and (5)) states the same structure: the Tucker factorization has "rank (R1, ..., Rd, RL, RI, RO), where ... R1, ..., Rd control the rank across the dimensions of the operator", with factor matrices "U(1), ..., U(d)" of size "(R1 x alpha), ..., (Rd x alpha)"; the CP is "a weighted sum of R rank-1 tensors" with factors "U(L), U(I), U(O), U(1), ..., U(d)".

## Consequence for the paper (OD-8)

The libraries use per-axis factors, so under the ruling OD-8 takes option (a): Lemma 5, Tables 1 and 2 and Theorem 3 are extended to per-axis formats for 2D and 3D (CP with per-axis rank-one profiles; block-term with per-axis or joint profiles), and `four_format_ordering.py` needs the per-axis rank checks. The paper's formats in `code/` are unchanged here.
