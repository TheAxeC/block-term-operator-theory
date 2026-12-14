# Code: numerical checks of the block-term operator theory

This is the public deposit root for the theory paper. The paper's results are theorems with proofs; the code is a set of self-contained scripts that check them in the paper's own Gaussian spectral-operator model. They need no external data and no GPU: each draws its own targets and designs, fits least squares or computes Jacobian ranks, and prints the measured numbers beside the closed forms. One part, the global CP fit and the orbit bound of `four_format_ordering.py`, is expensive and runs as a SLURM job array; everything else runs on a laptop.

Conventions shared by the scripts. The spectral weight is $W \in \mathbb{C}^{K \times C \times C}$ ($K$ retained frequencies, $C$ channels). The free-profile block-term class $(R, L)$ is $W[k] = \sum_r c_r[k] E_r$ with $E_r$ of rank $L$ and each profile $c_r$ free over all $K$ frequencies; the band-constrained class (the corollary) restricts each $c_r$ to its own band. The data model is Assumption 1: $n$ i.i.d. input functions with complex Gaussian spectral coefficients $x_i[k] \in \mathbb{C}^C$, outputs $y_i[k] = W[k] x_i[k] + \xi$, and the excess risk is the population prediction risk $\sum_k \lVert \widehat W[k] - W^*[k] \rVert_F^2$. Dimensions are complex unless a line says real. Every mean a script prints over seeds comes with its standard error (s.e.); a ratio of two means comes with a delta-method s.e. over the paired seeds.

## What is here

- `synthetic_separation.py`: Theorem 1 in the fixed-channel reduction (channel factors frozen generic, so each class is linear in its frequency coefficients, $nC$ rows per frequency). The free-profile block-term subspace shares one profile within each block. Panel A checks $n \cdot \mathrm{risk}/\sigma^2 = d$ for CP ($RLK$), free-profile block-term ($RK$) and the band-constrained corollary ($K$); Panel B gives the CP/block-term risk ratio by $L$, against $L$ (Theorem 1) and $RL$ (corollary). The corollary numbers come from a separate run on a band-supported target with its own seeds and its own CP fit, and the script prints that run's CP value beside the band value. Writes `figures/fig_synthetic.pdf` (error bars one s.e.).
- `four_format_ordering.py`: the four parametrizations (CP rank $RL$, Tucker $(R, RL, RL)$, TT $(R, RL)$, free-profile block-term $(R, L)$). Computes each one's Jacobian rank by autograd at a block-term target and at a generic point and compares with the closed forms. Measures each format's least-squares excess risk at the target with the local fit (Levenberg-Marquardt started at the target's representation, at most 60 iterations). For CP it adds, at the main setting, the sharper lower bound $\sigma^2\,\mathbb E \sup_H \lVert \Pi_{V_H} z \rVert^2$ over the Jacobian ranges $V_H$ of the representations $H \in GL(L)^R$ of the target (multi-start L-BFGS in $H$), and the global CP least-squares fit (complex Levenberg-Marquardt from the target, from 12 random points of the $GL(L)^R$ orbit, from one orbit point chosen by the bound's maximizer and from 12 random starts, keeping the smallest objective), on the same data as the local fit. Writes `figures/fig_ordering.pdf`; once the SLURM results are merged the figure also shows the global CP fit and the orbit bound.
- `proportional_regime.py`: the design Assumption 1 gives, with the fixed-channel per-frequency regressions ($RL$ unknowns for CP, $R$ for free-profile block-term, 1 for the band-constrained corollary, against $nC$ correlated rows). Sweeps $n$, reports where each class's risk peaks, the CP/block-term ratio near the CP peak and at large $n$, and the underparametrized risk under anisotropic input covariance. Writes `figures/fig_proportional.pdf` (error bars one s.e.).
- `depth_amplification.py`: a depth-$D$ Fourier neural operator (spectral mixing, a fixed full-rank pointwise channel map, `tanh`). Both parametrizations carry free profiles over all retained frequencies; the target is a block-term weight scaled to spectral norm 1, with band-supported profiles (main series) and with generic profiles (second series), both for $D = 1, \dots, 8, 12, 16$. Measures the Jacobian rank of the network output by autograd. Writes `figures/fig_depth.pdf`.
- `finite_k_ratio.py`: the Remark 4 ratio $L(2C+K-L-1)/(L(2C-L)+K-1)$ and the CP and block-term parameter counts at the FNO configurations of Li et al. (2021) and the tensorized-FNO configurations of Kossaifi et al. (2024), each with the sentence of the paper it is taken from, on a stated $(R, L)$ grid, with whether $RL \le C$ and $C \le K$ hold. Prints only.
- `structure_diagnostic.py`: a heuristic for choosing the format from data. It fits the dense per-frequency least-squares weight, reads the rank $\widehat R$ of its $K \times C^2$ frequency unfolding and the channel rank $\widehat r$ of its slices, and takes $\widehat L = \widehat r / \widehat R$ ($\widehat L > 1$ points to block-term $(\widehat R, \widehat L)$, $\widehat L = 1$ to CP). Reports the hit rate over 100 seeds at $n = 12, 32, 256$ and two noise levels, at block-term and generic CP targets, and the outcomes when it misses. Prints only.
- `notes_library_formats.md`: how the `neuraloperator` library and its `tltorch` backend parametrize CP, Tucker and TT spectral weights in 2D and 3D, with the source lines quoted (one factor per Fourier axis).
- `per_axis_ordering.py`: the per-axis formats of a layer with $d = 2$ or 3 Fourier axes, the weight a tensor $C \times C \times m_1 \times \dots \times m_d$ as the libraries store it: per-axis CP of rank $RL$, per-axis Tucker and TT (cores in the order $C_{\mathrm{in}}, C_{\mathrm{out}}, m_1, \dots, m_d$) at the target's own multilinear and TT ranks, block-term with per-axis profiles and with a joint profile, and the flattened formats of `four_format_ordering.py` at $K = m_1 \cdots m_d$. At a per-axis block-term target (separable profiles) and a joint-profile target it computes each format's Jacobian rank by autograd, at the target and at a generic point, against the closed forms of `notes_per_axis_ranks.md`, over 14 settings (9 with $d = 2$, 5 with $d = 3$; 10 with $RL \le C$); it prints the ordering of the per-axis formats at the target with the gaps, which formats can represent the joint-profile target, and, at $(m_1, m_2, C, R, L) = (4, 3, 6, 2, 2)$, the local-fit excess risk of the per-axis block-term, Tucker and TT formats (CP gets Jacobian ranks only). Prints only.
- `notes_per_axis_ranks.md`: the derivations of the per-axis closed forms, with their conditions.
- `requirements.txt`: the package versions of the local environment that produced the numbers; `slurm/requirements-cluster.txt` those of the cluster environment, and `slurm/requirements-lock.txt` its exact package set, which `slurm/build_env.sh` installs.
- `run_all.sh`: the one reproduction command on a SLURM cluster (below).
- `slurm/`: `global_cp.slurm` (the job array of the global CP part), `scripts.slurm` (runs the seven scripts after the global part), `cluster.sh` (the cluster settings `run_all.sh` reads), `build_env.sh` (builds the packed environment on the login node), `python.sh` (fetches the CPython the environment carries), `requirements-lock.txt` (the exact packages of the environment), `env_stage.sh` (extracts the environment on each node and sets the Python the jobs run) and `env_guard.sh` (stops a job whose Python does not match the packed environment).
- `results/four_format_global/`: the task files `task_<i>.json` and `paired_<i>.json` and the merged `merged.json` and `paired.json` the SLURM arrays write.

## Reproduce

On the login node of a SLURM cluster, once the packed environment is built (`bash code/slurm/build_env.sh`), from the project folder:

```
bash code/run_all.sh
```

It submits the global CP fit and the paired orbit bound with their merges, then `slurm/scripts.slurm`, which runs the seven scripts below on a CPU node and writes their output to `logs/btot-scripts-<script>_<jobid>.log` and the four figures to `figures/`. About 4 CPU hours in all.

### Running on another cluster

`run_all.sh` reads its cluster settings from environment variables, each with the University of Twente value as its default (`slurm/cluster.sh`), and stops before submitting anything when one of them does not exist on the cluster it runs on:

| Variable | Default | What it sets |
| --- | --- | --- |
| `CPU_PARTITION` | `main-cpu` | partition of every job; empty: the `--partition` line of each job script |
| `SLURM_QOS` | empty | quality of service; empty uses the cluster default |
| `SCRATCH_ROOT` | `/local` | node-local disk the jobs stage the environment and work on |
| `ENV_PYTHON` | empty | the Python that builds the packed environment and runs it on the nodes; empty: the CPython 3.12.3 the environment carries (`btot_env/python/bin/python3`) |

For example: `CPU_PARTITION=cpu SCRATCH_ROOT=/scratch bash code/run_all.sh`. Leave `ENV_PYTHON` empty: `slurm/build_env.sh` puts CPython 3.12.3 (`slurm/python.sh`) into the environment and installs the pinned packages of `slurm/requirements-lock.txt`, and both jobs run that Python (`slurm/env_stage.sh`), so no Python of the cluster is used. Set `ENV_PYTHON` only to build and run on another Python 3.12; `slurm/env_guard.sh` stops a job whose Python is not 3.12. Both jobs run `module purge` when `/etc/profile.d/modules.sh` exists (`slurm/global_cp.slurm` and `slurm/scripts.slurm`), so no module of the cluster is loaded; they load none. The GPU variables of `slurm/cluster.sh` are unused here, since every job runs on CPU.

Without SLURM, the scripts run one by one:

```
pip install -r requirements.txt
python3 synthetic_separation.py
python3 four_format_ordering.py
python3 per_axis_ordering.py
python3 proportional_regime.py
python3 depth_amplification.py
python3 finite_k_ratio.py
python3 structure_diagnostic.py
```

The local numbers were produced with CPython 3.13.4 and the versions pinned in `requirements.txt` (numpy 2.3.3, matplotlib 3.10.7, torch 2.11.0); no script imports any other third-party package. The Jacobian ranks of `four_format_ordering.py` and `per_axis_ordering.py` are read as the number of singular values above $10^{-9}$ times the largest one, and those of `depth_amplification.py` above $10^{-7}$ times the largest one, in each case a threshold on a float64 SVD; each script prints the relative singular values on both sides of its cut. The cluster numbers (the global CP fit and the paired orbit bound) were produced with a packed environment of CPython 3.12.3 and the versions pinned in `slurm/requirements-cluster.txt` (numpy 2.5.4, matplotlib 3.11.2, torch 2.15.0 CPU build); `slurm/build_env.sh` builds it with the CPython 3.12.3 the environment carries (`slurm/python.sh`) and the exact packages of `slurm/requirements-lock.txt`, and `slurm/env_guard.sh` stops a job whose Python is another minor version. The local CP fit computed in both environments gives the same $n \cdot \mathrm{risk}/\sigma^2$ to two decimals at every $n$ (the script prints this check).

`per_axis_ordering.py` takes 63 s and 70 s in two runs on the laptop below (measured with the shell's `time`), 47 s and 54 s of it the risk check.

Run times on a laptop CPU (Apple silicon, measured with `/usr/bin/time`): `synthetic_separation.py` 49 s, `four_format_ordering.py` 351 s (without the SLURM part), `proportional_regime.py` 279 s, `depth_amplification.py` 147 s, `finite_k_ratio.py` and `structure_diagnostic.py` a few seconds each, `four_format_ordering.py --reduced` 244 s.

The SLURM part costs, timed on the same laptop with one thread, about 19 s, 29 s and 47 s per seed at $n = 200$, 800 and 3200 (26 Levenberg-Marquardt starts each) and 0.6 s per bound draw: about 3.9 CPU hours for the 450 fits and 400 draws, about 8 min for each of the 30 tasks (the 1 h limit leaves room for slower cluster cores).

The global CP fit and the orbit bound of `four_format_ordering.py` run on the cluster. On the login node, once, from the project folder: `bash code/slurm/build_env.sh`. Then, from the project folder on the cluster:

```
mkdir -p logs
jid=$(sbatch --parsable code/slurm/global_cp.slurm)
sbatch --dependency=afterok:$jid --array=0 code/slurm/global_cp.slurm merge
```

The array has 30 tasks; task $i$ fits the seeds $s \equiv i \pmod{30}$ at every $n$ and the orbit-bound draws $j \equiv i \pmod{30}$, and writes `code/results/four_format_global/task_<i>.json`; the dependent job merges them into `merged.json` and prints the summary in its log. A later `python3 four_format_ordering.py` reads `merged.json`, prints the global numbers beside the local ones (with a check that the local CP numbers of the two runs agree, since both use the same seeds and data) and adds them to the figure. The same computation runs without SLURM as `python3 four_format_ordering.py --global-task <i> --num-tasks <N>` for each $i$, then `--merge --num-tasks <N>`. `python3 four_format_ordering.py --reduced` runs the ranks, the local fit and the global part at reduced size (6 seeds per $n$, 3 orbit and 3 random starts, 30 bound draws) in one process and writes no figure.

A second, 3-task array computes the orbit bound at each global fit's own noise draw ($z$ the whitened OLS error of that $(n, \text{seed})$ draw, $V_H$ in the metric of its design Gram), so the global CP risk is compared with the bound seed by seed:

```
jid=$(sbatch --parsable --array=0-2 --time=00:30:00 code/slurm/global_cp.slurm paired)
sbatch --dependency=afterok:$jid --array=0 code/slurm/global_cp.slurm merge-paired
```

It writes `paired_<i>.json` and `paired.json` beside `merged.json`; `python3 four_format_ordering.py` then prints, per $n$, the mean of the global CP $n \cdot \mathrm{risk}/\sigma^2$ minus the bound at the same draw with its standard error, and the number of seeds on which the global risk is at least the bound. Without SLURM: `--paired-task <i> --num-tasks 3` for each $i$, then `--merge-paired --num-tasks 3`.

Each script prints the numbers below and writes its figure into `code/figures/` (the scripts never write into `manuscript/`). The manuscript keeps its own copies in `manuscript/figures/`; to refresh them after a run, from the project root:

```
cp code/figures/*.pdf manuscript/figures/
```

`code/figures/*.pdf` are generated output (listed in `.depositignore`).

## Expected numbers

`synthetic_separation.py` ($K = 16$, $C = 4$, $R = 4$, $\sigma = 0.1$, 100 seeds; mean +/- s.e.):

- Panel A ($L = 3$), Theorem 1 run (free-profile target): $n \cdot \mathrm{risk}/\sigma^2$ at $n = 1600$ is CP 193.5 +/- 1.5 ($d = 192$) and free-profile block-term 64.4 +/- 0.9 ($d = 64$); the CP/free-profile ratio is between 3.002 +/- 0.028 and 3.073 +/- 0.032 over $n = 100$ to 1600 (theory $L = 3$).
- Panel A, corollary run (band-supported target, its own seeds and its own CP fit): at $n = 1600$, CP 192.2 +/- 1.2 and band-constrained 15.4 +/- 0.40 ($d = 16$; 1.43 s.e. below it); the CP/band ratio is between 11.677 +/- 0.248 and 12.451 +/- 0.329 over $n = 100$ to 1600 (theory $RL = 12$).
- Panel B ($n = 800$): CP/free-profile ratio by $L = 1, 2, 3, 4$ is 1.0, 2.01, 3.008, 4.083 (theory $L$; exactly 1.0 at $L = 1$, where the two classes coincide); corollary CP/band ratio 3.878, 7.915, 11.902, 16.008 (theory $RL = 4, 8, 12, 16$), each printed with its s.e.

`four_format_ordering.py` ($K = 12$, $C = 6$, $R = 2$, $L = 2$):

- Jacobian ranks at the block-term target: block-term 62, Tucker 68, TT 76, CP 84; at a generic point: 62, 68, 76, 88. All eight agree with the closed forms. Gaps over block-term at the target: Tucker 6, TT 14, CP 22; CP generic minus block-term 26.
- Further settings with $RL \le C$ ($(K, C, R, L) = (16, 6, 3, 2), (16, 8, 2, 3), (20, 6, 2, 3)$) agree with every closed form. At $(16, 4, 2, 3)$, where $RL = 6 > C = 4$, the measured ranks at the target are block-term 60, Tucker 60, TT 60, CP 116 (generic 60, 60, 60, 132) against the closed forms 60, 76, 64, 120 (generic 132 for CP): the Tucker, TT and CP-at-target formulas hold only for $RL \le C$.
- Local fit, $n \cdot \mathrm{risk}/\sigma^2$ ($\sigma = 0.1$, 150 seeds, s.e. 0.61 to 0.87): at $n = 200$, 63.05, 69.14, 77.37, 91.14; at $n = 800$, 62.27, 68.54, 76.34, 87.26; at $n = 3200$, 61.65, 67.45, 75.46, 84.47 (block-term, Tucker, TT, CP). Risk ratios over block-term at $n = 3200$: Tucker 1.094, TT 1.224, CP 1.370 (rank ratios 1.097, 1.226, 1.355).
- The local CP fit is not a converged least-squares fit: run on, Levenberg-Marquardt from the target keeps lowering the objective by moving along the $GL(L)^R$ orbit, and in the reduced and timing runs the converged fit from the target, the orbit starts and the random starts all end at the same smallest objective (18 to 25 of 26 starts within relative $10^{-8}$, risks within $10^{-9}$ of each other in the timing run), with CP risk above the local one. Reduced run (6 seeds per $n$, not the paper's numbers): global CP 101.60 +/- 1.73, 92.57 +/- 2.71, 98.07 +/- 7.02 at $n = 200$, 800, 3200 against local 95.29, 85.36, 85.02 on the same data; orbit bound (30 draws) 98.21 +/- 1.74 against 83.69 +/- 1.54 at $H = I$ ($d^*_{\mathrm{CP}} = 84$). The SLURM run (150 seeds per $n$, 26 starts per fit, at most 5000 iterations) gives global CP 98.92 +/- 0.73, 97.47 +/- 0.85, 96.85 +/- 0.81 at $n = 200$, 800, 3200 (start at the target run on: 98.91, 97.45, 96.71; random starts only: 98.92, 97.47, 96.85), the global fit below the local objective on 150/150 seeds at every $n$, and a global CP / block-term risk ratio at $n = 3200$ of 1.571 +/- 0.009 (paired, delta method). Orbit bound, 400 draws, 8 starts each: 98.08 +/- 0.46, against 84.60 +/- 0.45 at $H = I$; divided by 62 it is 1.582 +/- 0.007. Paired orbit bound at each fit's own draw: global minus bound +1.00 +/- 0.11, +0.14 +/- 0.06, +0.05 +/- 0.03 at $n = 200$, 800, 3200.

`per_axis_ordering.py` (settings $(m_1, \dots, m_d, C, R, L)$; per-axis block-term BT-pa, per-axis CP of rank $RL$, per-axis Tucker and TT at the target's ranks):

- Every measured Jacobian rank, at the per-axis target, at the joint-profile target and at the generic points, agrees with its closed form wherever one is stated, and every measured unfolding rank of the targets agrees with its prediction (no `DISAGREES` in the output). The per-axis CP at the target has no closed form at $(2, 2, 2, 3, 7, 2)$, where $RL = 14 > C^2$; the BT-pa and CP formulas at $(2, 2, 3, 3, 2)$ and $(2, 2, 4, 3, 3)$ and the BT-pa formula at $(2, 2, 2, 3, 7, 2)$ assume transversality (the script says so beside them) and agree there.
- Ranks at the per-axis target (BT-pa, CP, TT, Tucker) for $d = 2$: $(4, 3, 6, 2, 2)$ 50, 60, 70, 86; $(4, 4, 6, 2, 2)$ 52, 64, 72, 88; $(5, 3, 8, 2, 3)$ 90, 114, 126, 176; $(6, 4, 6, 3, 2)$ 84, 108, 156, 336; $(4, 3, 4, 2, 3)$ ($RL > C$) 40, 60, 46, 70; $(4, 2, 6, 3, 2)$ 72, 84, 123, 219; $(2, 2, 6, 3, 2)$ 66, 72, 111, 144; $(2, 2, 3, 3, 2)$ 30, 33, 30, 36; $(2, 2, 4, 3, 3)$ 51, 57, 51, 64. For $d = 3$: $(3, 3, 2, 6, 2, 2)$ 50, 60, 72, 148; $(4, 3, 3, 6, 2, 2)$ 54, 68, 78, 152; $(3, 2, 2, 8, 2, 3)$ 86, 102, 120, 314; $(2, 2, 2, 6, 3, 2)$ 69, 78, 120, 288; $(2, 2, 2, 3, 7, 2)$ 70, 72, 70, 72.
- Ordering at the per-axis target: at every setting with $RL \le C$, BT-pa < CP < TT < Tucker, against flattened block-term < Tucker <= TT < CP at the same target at the seven settings with $R \le m_i$ (at $(4, 3, 6, 2, 2)$ flattened 62, 68, 76, 84 for block-term, Tucker, TT, CP), and flattened block-term < CP < Tucker = TT at $(4, 2, 6, 3, 2)$, $(2, 2, 6, 3, 2)$ and $(2, 2, 2, 6, 3, 2)$, where $K$ is small (flattened TT <= CP needs $(R-1)(L(C-L)-1) \le (L-1)(K-1)$, besides $RL \le C$). At $(4, 3, 4, 2, 3)$, BT-pa < TT < CP < Tucker; at the three remaining $RL > C$ settings BT-pa = TT < CP <= Tucker. The gaps agree with $R(L-1)(S-d)$ (CP), $R(R-1)(L(C-L) + S - m_d - d)$ (TT) and $RL^2(R^{d+1} - 2R + 1) - dR(R-1)$ (Tucker) wherever $RL \le C$ and $R \le m_i$.
- Joint-profile target: per-axis CP of rank $RL$ and per-axis block-term $(R, L)$ cannot represent it at every setting except $(2, 2, 3, 3, 2)$, $(2, 2, 4, 3, 3)$ and $(2, 2, 2, 3, 7, 2)$, where the unfolding-rank bound does not decide it; the joint-profile block-term, per-axis Tucker and TT and the flattened formats represent it, and their ranks agree with the closed forms.
- Local fit at $(4, 3, 6, 2, 2)$, $\sigma = 0.1$, 150 seeds, $n \cdot \mathrm{risk}/\sigma^2$: BT-pa 49.75 +/- 0.67, Tucker 86.14 +/- 0.83, TT 69.36 +/- 0.77 at $n = 800$; 50.20 +/- 0.62, 86.56 +/- 0.85, 70.19 +/- 0.77 at $n = 3200$ (target ranks 50, 86, 70). Risk ratios over BT-pa at $n = 3200$: Tucker 1.724 +/- 0.012 (rank ratio 1.720), TT 1.398 +/- 0.009 (rank ratio 1.400).

`proportional_regime.py` ($K = 8$, $C = 6$, $R = 12$, $L = 2$, $\sigma = 0.15$, signal energy 1, 400 seeds; mean +/- s.e.):

- The square per-frequency systems ($nC = d$) are at $n = RL/C = 4$ for CP and $n = R/C = 2$ for free-profile block-term. The mean CP risk peaks at $n = 4$ (257.7 +/- 33.4, against 1.204 +/- 0.012 for block-term: ratio 214.07 +/- 27.78, the largest over $n \le 40$); the block-term risk peaks at $n = 2$ (102.8 +/- 8.85, against 2.338 +/- 0.026 for CP: ratio 0.023 +/- 0.002); the band-constrained risk is largest at $n = 1$ and has no interior peak.
- Order of the two risks near the block-term threshold (`python3 proportional_regime.py`, the table of mean risks): the CP risk is the smaller one at $n = 1$ (1.315 +/- 0.010 against 2.021 +/- 0.027, ratio 0.651 +/- 0.006) and at $n = 2 = R/C$ (2.338 +/- 0.026 against 102.8 +/- 8.8, ratio 0.023 +/- 0.002); the block-term risk is the smaller one at every $n \ge 3$ in the table ($n = 3, \dots, 12, 16, 20, 30, 40, 60, 100, 200, 400, 1600$; ratio 2.214 +/- 0.034 at $n = 3$, at least 1.999 everywhere).
- The CP/block-term ratio is 2.016 +/- 0.008 at $n = 400$ and 1.999 +/- 0.007 at $n = 1600$ (classical $L = 2$); the corollary CP/band ratio is 24.59 +/- 0.46 at $n = 1600$ (classical $RL = 24$).
- Underparametrized risks lie above $\sigma^2 K d / (n - d/C)$, the complex inverse-Wishart mean for $nC$ i.i.d. rows, and approach it as $n$ grows (CP at $n = 5$: 5.256 +/- 0.076 against 4.320; at $n = 40$: 0.1214 +/- 0.0005 against 0.1200).
- Peak locations over seven settings, $(K, C, R, L) = (8, 3, 3, 2), (8, 6, 12, 2), (16, 6, 12, 2), (4, 6, 12, 2), (8, 4, 4, 3), (8, 6, 8, 3), (8, 8, 16, 2)$: the CP peak is at $n = RL/C$ (2, 4, 4, 4, 3, 4, 4) and the block-term peak at the largest integer $n \le R/C$ (1, 2, 2, 2, 1, 1, 2, for $R/C$ = 1, 2, 2, 2, 1, 1.33, 2); the locations do not change with $K = 4, 8, 16$. The ratio at $n = 400$ differs from $L$ by at most 0.050 in every setting (s.e. 0.007 to 0.029). The script prints the CP risk at each peak and at its neighbours with s.e.
- Anisotropic input covariance (isotropic, diagonal 1 to 100, random ill-conditioned), $n \cdot \mathrm{risk}/(K\sigma^2)$, s.e. 0.06 to 0.39: CP 51.30, 50.33, 49.92 at $n = 8$; 32.29, 32.24, 32.16 at $n = 16$; 25.73, 25.66, 25.71 at $n = 64$; block-term 16.80, 16.68, 16.70; 13.96, 13.99, 13.77; 12.56, 12.48, 12.44. The i.i.d.-row reference gives CP 48.00, 32.00, 25.60 and block-term 16.00, 13.71, 12.39.

`depth_amplification.py` ($C = 4$, $L = 2$, $R = 2$, $K = 16$, batch of 24 inputs on a 48-point grid, output dimension 4608 real):

- Single-layer closed forms (real, twice the complex count): CP at a block-term target 168, CP generic 176, free-profile block-term 108, gap $2R(L-1)(K-1) = 60$.
- Band-supported target: real ranks CP $168D$ and block-term $108D$ at every depth measured ($D = 1, \dots, 8, 12, 16$; CP 2688 and block-term 1728 at $D = 16$), so the gap is exactly $60D$ (fitted slope 60.0 over $D = 1$ to 4). The rank falls below $D$ times the single-layer value at no depth up to 16, so no saturation is observed; $C^2/(RL) = 4$. At $D = 16$ the CP rank (2688) exceeds $2KC^2 = 512$.
- Free-profile target ($D = 1, \dots, 8, 12, 16$): the same ranks, CP $168D$, block-term $108D$, gap $60D$ (CP 2016 and 2688, block-term 1296 and 1728 at $D = 12$ and 16).
- Each rank is read at a singular-value gap of at least $10^{-6}$ above the cut against at most $10^{-15}$ below it (relative to the largest singular value; the smallest gap above the cut is $1.8 \times 10^{-6}$, free-profile CP at $D = 16$). The fixed batch caps every rank at 4608 real.

`finite_k_ratio.py`: the ratio $d^*_{\mathrm{CP}}/d_{\mathrm{BT}}$ for $L = 2, 4, 8$ is 1.056, 1.088, 1.108 at the FNO 1D setting ($K = 16$, $C = 64$, where $C \le K$ fails); 1.536, 2.120, 2.694 at the FNO 2D setting ($K = 144$, $C = 32$); 1.778, 2.919, 4.350 at the TFNO ablation setting ($K = 882$, $C = 64$); 1.890, 3.415, 5.765 at the TFNO best setting ($K = 2048$, $C = 64$). $RL \le C$ holds on the whole $(R, L)$ grid except $(R, L) = (8, 8)$ at $C = 32$. The flattened $K$ is the paper's model; the library weights factorize per Fourier axis (`notes_library_formats.md`).

`structure_diagnostic.py` (100 seeds, hit rate of $(\widehat R, \widehat L) = (R, L)$ per-slice / pooled channel rank): at $\sigma = 0.1$, block-term $(12, 6, 2, 2)$ 27/27, 96/100, 100/100 at $n = 12, 32, 256$; block-term $(16, 8, 2, 3)$ 0/0, 96/100, 99/100; CP targets 48/48 and 0/0 at $n = 12$ and 100/100 from $n = 32$; at $\sigma = 1$, block-term $(12, 6, 2, 2)$ 0/15, 15/82, 75/96 and $(16, 8, 2, 3)$ 0/0, 7/80, 60/98; CP $(12, 6, 4)$ 0/50, 19/99, 100/100 and $(16, 8, 6)$ 0/0, 0/100, 86/100. At $(16, 4, 2, 3)$, $RL = 6 > C = 4$, the hit rate is 0/100 at every $n$ and both noise levels, and the largest $\widehat L$ over the 100 draws is 2, per-slice and pooled, at every $n$ and both noise levels (the `largest L_hat over the 100 draws: per-slice 2, pooled 2` entry of each line for that target); at $\sigma = 0.1$ the outcome is $(\widehat R, \widehat L) = (2, 2)$ in 91, 99 and 100 of 100 draws at $n = 12, 32, 256$. At $n$ close to $C$ it reads the ranks too high; at $\sigma = 1$ the per-slice rank reads $L$ too low, which the pooled rank corrects.

## Determinism

All scripts seed their generators, so the printed numbers repeat run to run. `synthetic_separation.py`, `proportional_regime.py`, `finite_k_ratio.py` and `structure_diagnostic.py` are NumPy only; `four_format_ordering.py`, `per_axis_ordering.py` and `depth_amplification.py` use PyTorch in float64 on the CPU for clean Jacobian-rank cuts (each rank is printed with the relative singular values on both sides of the cut). In `four_format_ordering.py` every $(n, \text{seed})$ draw has its own seed, so the local fit, the global fit and every SLURM task see the same data whatever the task split.

License: MIT (`LICENSE`).
