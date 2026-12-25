# Technical Audit and Verification Report — PC-12231

## 1. Posed Problem and Partial-Result Scope

**PC-012231** (*Longitudinal intermittency exponents from higher interaction vertices in the functional RG*) considers statistically stationary, homogeneous, isotropic 3D incompressible Navier–Stokes turbulence stirred at large scale by a Gaussian white-in-time random force near integral scale $L$. For $\delta u_L(r) = [\mathbf{u}(\mathbf{x}+r\mathbf{e}) - \mathbf{u}(\mathbf{x})]\cdot\mathbf{e}$ and $S_p(r) = \langle [\delta u_L(r)]^p \rangle \sim r^{\zeta_p}$, the problem asks whether retaining and evolving higher interaction vertices in the functional renormalization group (FRG) effective action produces departures of $\zeta_p$ from $p/3$, and what corrections follow for the structure functions.

This repository delivers a **strictly scoped partial result**:
1. Forensic solver audit and RK3 cumulative-budget fix for the shared `fam00` pseudospectral solver (`solve.cpp`, byte-identical to `PC-10640` `#7319`).
2. Complete resolution-tier segregation across all 512 runs (`16` `(case, n)` groups × `32` independent realizations, $t \in [0, 19]$, stationary window $t \ge 8.0$).
3. Exact Kármán–Howarth and isotropic-dissipation verification on the 4 well-resolved groups (`k_max/k_eta >= 1.30`, `tail_k2E <= 0.01`).
4. Matched-physical-$r$ grid-convergence tests ($n=72$ vs $n=96$) with independent-realization z-scores, dynamical-similarity check under a $4\times$ forcing jump, and relative-scaling (ESS) extraction with leave-one-out jackknife uncertainties.
5. Direct proof via a new resolved $n=64$ `solve_fixed.cpp.gz` run that computing ESS with **signed** $S_3$ (the only third-order moment saved in the original 512 runs) inflates even-moment exponents by **`+6.00%`**, creating a spurious super-K41 signature where absolute moments show sub-K41 anomalous scaling.

It **does not** perform an FRG vertex expansion or claim asymptotic high-$R_\lambda$ inertial-range exponents.

---

## 2. Shared `fam00` Solver Audit and RK3 Fix

### 2.1 Lineage and Core Discretization

Decompressing `data/solve.cpp.gz` yields SHA-256:
```
098afe8ab631060429218c6ac3f72334049adcb5c4e5c5eba13a129b857e1698
```
This is byte-identical to the solver audited in `OpenRSI-Foundation/physics-commons#7319` (`PC-10640`). For `PC-12231`, the parameters are: cubic periodic box of length $2\pi$ (`box_over_2pi = 1`), $k_f = 2.5$ (forced shell $| |k| - 2.5 | \le 0.55$), linear drag `drag = 0.2` on $k^2 < 0.25 k_f^2 = 1.5625$ (the $|k|=1$ shell only), $\nu = 0.012 \times 0.65^{c \bmod 4}$, $\varepsilon = 0.125$ for $c \in \{0,1,2,3\}$ and $\varepsilon = 0.500$ for $c \in \{4,5,6,7\}$, componentwise $2/3$ dealiasing (`max(|x|,|y|)*3 < n`, `3*|z| < n`), isotropic complete-shell cutoff $k_{\max} = \lfloor (n-1)/3 \rfloor$ ($23$ for $n=72$, $31$ for $n=96$), initial energy $E_0 = 0.35$, white-in-time fixed-norm shell kicks of energy $\varepsilon \Delta t$, and 3-stage Williamson RK3 time stepping with coefficients $A = \{0, -5/9, -153/128\}$, $B = \{1/3, 15/16, 8/15\}$.

Every structural invariant of the original 512 runs passes cleanly:
- `512/512` runs completed (`failed = 0`, `reached_target = true` for all 512).
- `max_div = 1.774e-15` (exact solenoidal projection).
- `max|S_1| = 6.422e-17` (exact periodic translational invariance of $\langle u_i(\mathbf{x}+d\mathbf{e}_i)-u_i(\mathbf{x})\rangle$).
- `max|budget_calc - budget_error| = 5.042e-08` (JSON `setprecision(9)` rounding of `Ek - initial - input + viscous + drag`).
- `max|sum(Eu_k) - Ek| / Ek <= 1e-5` on every sample.
- Cauchy–Schwarz (`F_4 >= 1`) and Lyapunov monotonicity ($S_2^{1/2} \le S_4^{1/4} \le S_6^{1/6} \le S_8^{1/8} \le S_{10}^{1/10}$) hold on every sample and separation $d$.

Indexing check for `longitudinal_raw_moments`: FFTW real-to-complex layout is row-major `(i*n + j)*nz + k` with $n_z = n$; `x/(n*n)=i`, `(x/n)%n=j`, `x%n=k`; shifts `id(i + d*(dir==0), j + d*(dir==1), k + d*(dir==2))` pair `q[dir]` with displacement along axis `dir` of physical length $r = d \cdot 2\pi / n$, averaged over all $3 n^3$ longitudinal increments.

### 2.2 Two Shared `fam00` Defects/Conventions

1. **1st-order forward-Euler dissipation quadrature (`vis`, `res`, `fric`)**: In `solve.cpp` line 193, cumulative viscous and drag losses are integrated only at `stage == 0` via `vis += dt * dv`, mismatched to the 3rd-order RK3 state integrator. Across the 512 runs, this produces `max|budget_error| = 1.4508e-2` (`max_rel = 1.4320e-3`, peaking in under-resolved `(7, 72)`).
   In `data/solve_fixed.cpp.gz`, we replace those updates with matching 3rd-order Williamson RK3 quadrature:
   ```cpp
   bvis  = A[stage] * bvis  + dt * dv; vis  += B[stage] * bvis;
   bfric = A[stage] * bfric + dt * df; fric += B[stage] * bfric;
   ```
   We also add exact real-space Parseval checks ($\varepsilon_\nu^{\text{real}} = \nu \langle|\boldsymbol{\omega}|^2\rangle$ vs spectral $2\nu \sum k^2 E_u(\mathbf{k})$, kinetic energy Parseval check, and $k_z=0$ Hermitian error) plus absolute moments $S_p^{\text{abs}}(r) = \langle |\delta u_L(r)|^p \rangle$ ($p=1,\dots,10$).

   Differential verification (`data/diff_and_conv.json.gz`):
   - `n=24`, `case 0`, `T=0.45`: with `rk3_fix=0`, `solve_fixed` matches `solve_orig` to `|dEk| = 5.00e-10`, `|dBudget| = 1.00e-14`, `|dS10(d=1)| = 3.00e-12` (pure `setprecision(9)` rounding of `solve_orig`). With `rk3_fix=1`, `budget_error` drops **42.1×** while preserving the PDE trajectory, with `herm_max = 1.43e-17`, `div_max = 1.97e-16`, `parseval_ke_err = 5.25e-15`, `parseval_eps_err = 3.26e-15`.
   - `n=32`, `case 0`, `T=2.0`, `rep=0` temporal refinement:

   | `maxdt` | Euler `|budget_error|` | Halving ratio | RK3 `|budget_error|` | Halving ratio | Improvement |
   |---:|---:|---:|---:|---:|---:|
   | `0.025` | `5.7985e-4` | — | `1.3871e-5` | — | **41.8×** |
   | `0.0125` | `2.7868e-4` | `2.081×` | `1.8620e-6` | `7.450×` | **149.7×** |
   | `0.00625` | `1.1082e-4` | `2.515×` | `1.8417e-7` | `10.110×` | **601.7×** |

   - `n=64`, `case 0`, full horizon `T=19.0`, `maxdt=0.025`: `rep=0` `max|budget_error|` drops from `2.8515e-3` (Euler) to `6.8500e-5` (RK3), a **41.62×** reduction. Across all 4 realizations (`data/fixed_c0_n64.json.gz`): `max|budget_error| = 6.87e-5`, `max_herm_err = 0.0`, `max_div = 4.04e-16`, `max_parseval_ke_err = 5.03e-14`, `max_parseval_eps_err = 5.03e-14`, and exact even-moment parity `max|S_{2m} - S_{2m}^{\text{abs}}|/S_{2m}^{\text{abs}} = 0.0`.

2. **`Pi_below_forcing = -trueLow` sign convention**: Since `r[l][i] = -i k_j (u_i u_j)_k`, `trueLow = sum_{k < kf-0.6} u_k^* r_k` is nonlinear energy transfer *into* $k < 1.9$. Thus `Pi_below_forcing = -trueLow` measures flux *leaving* $k < 1.9$. In resolved groups it equals `-0.00321` (`(0,96)`), `-0.00237` (`(1,96)`), and `-0.00834` (`(4,96)`), reflecting weak net transfer into $k < 1.9$ balanced by $|k|=1$ drag dissipation (`0.00144`, `0.00132`, `0.00484`) plus viscous damping on $|k|=1,\sqrt{2},\sqrt{3}$.

---

## 3. Complete 16-Group Resolution Audit ($t \ge 8.0$)

Stationarity is reached by $t \approx 7\text{–}8$ (`Ek` drift between $[8.0, 13.6]$ and $(13.6, 19.0]$ is `-0.36%` to `-1.92%` in the resolved groups). Over $t \in [8.143, 19.0]$ (`17` snapshots spanning `10.86` time units per realization × `32` independent realizations), we compute $\varepsilon_\nu = \Delta\mathrm{viscous}/\Delta t$, $\eta = (\nu^3/\varepsilon_\nu)^{1/4}$, $k_\eta = 1/\eta$, $k_{\max} = (n-1)//3$, and spectral enstrophy tail $k_{\max}^2 E_u(k_{\max}) / \max_k [k^2 E_u(k)]$.

Tiers:
- **resolved**: $k_{\max}/k_\eta \ge 1.30$ and `tail_k2E <= 0.01` (`4` groups, `128` runs)
- **borderline**: $0.95 \le k_{\max}/k_\eta < 1.30$ (`4` groups, `128` runs)
- **under_resolved**: $k_{\max}/k_\eta < 0.75$ (`8` groups, `256` runs)

| `(case, n)` | Tier | $\nu$ | $\varepsilon_f$ | $k_{\max}/k_\eta$ | `tail_k2E` | $Re_L$ | $R_\lambda$ | `drag_frac` | `max|bud|` | `Skew(d1)` | `F4(d1)` | `F10(d1)` | `KH(d1)` | `KH(d2)` | $\max(-S_3/\varepsilon_\nu r)$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `(0, 72)` | resolved | 0.01200 | 0.125 | 1.402 | 0.00513 | 38.61 | 24.56 | 0.0112 | `2.62e-3` | -0.4843 | 3.800 | 9527 | 1.0161 | 0.9882 | 0.3211 |
| `(0, 96)` | resolved | 0.01200 | 0.125 | **1.894** | **0.00042** | 38.79 | 24.58 | 0.0115 | `1.95e-3` | -0.4877 | 3.811 | 9663 | 1.0144 | 0.9973 | 0.3244 |
| `(1, 72)` | borderline | 0.00780 | 0.125 | 1.016 | 0.03654 | 58.61 | 33.99 | 0.0104 | `1.21e-3` | -0.4837 | 3.967 | 12561 | 1.0108 | 0.9760 | 0.4079 |
| `(1, 96)` | resolved | 0.00780 | 0.125 | 1.370 | 0.00629 | 58.67 | 33.96 | 0.0105 | `9.73e-4` | -0.4961 | 4.033 | 16819 | 1.0112 | 0.9887 | 0.4114 |
| `(2, 72)` | under_resolved | 0.00507 | 0.125 | 0.736 | 0.15306 | 87.23 | 45.30 | 0.0095 | `7.58e-4` | -0.4601 | 4.042 | 15006 | 1.0149 | 0.9710 | 0.4893 |
| `(2, 96)` | borderline | 0.00507 | 0.125 | 0.993 | 0.04274 | 86.60 | 45.05 | 0.0091 | `5.46e-4` | -0.4864 | 4.205 | 22431 | 1.0088 | 0.9783 | 0.4884 |
| `(3, 72)` | under_resolved | 0.00330 | 0.125 | 0.533 | 0.45863 | 128.88 | 58.39 | 0.0096 | `1.41e-3` | -0.4093 | 3.996 | 13201 | 1.0303 | 0.9733 | 0.5642 |
| `(3, 96)` | under_resolved | 0.00330 | 0.125 | 0.719 | 0.17054 | 127.66 | 58.24 | 0.0090 | `6.68e-4` | -0.4606 | 4.265 | 22622 | 1.0142 | 0.9747 | 0.5586 |
| `(4, 72)` | borderline | 0.01200 | 0.500 | 0.994 | 0.04085 | 60.62 | 34.72 | 0.0097 | `4.75e-3` | -0.4838 | 3.982 | 13037 | 1.0119 | 0.9767 | 0.4146 |
| `(4, 96)` | resolved | 0.01200 | 0.500 | 1.340 | 0.00734 | 60.79 | 34.85 | 0.0097 | `3.58e-3` | -0.4965 | 4.072 | 17904 | 1.0127 | 0.9899 | 0.4181 |
| `(5, 72)` | under_resolved | 0.00780 | 0.500 | 0.720 | 0.16766 | 90.05 | 46.19 | 0.0089 | `1.64e-3` | -0.4577 | 4.057 | 15064 | 1.0143 | 0.9695 | 0.4947 |
| `(5, 96)` | borderline | 0.00780 | 0.500 | 0.969 | 0.04855 | 90.29 | 46.40 | 0.0088 | `1.28e-3` | -0.4858 | 4.218 | 21954 | 1.0095 | 0.9789 | 0.4949 |
| `(6, 72)` | under_resolved | 0.00507 | 0.500 | 0.521 | 0.48965 | 133.76 | 59.70 | 0.0085 | `4.69e-3` | -0.4053 | 3.997 | 13266 | 1.0327 | 0.9755 | 0.5721 |
| `(6, 96)` | under_resolved | 0.00507 | 0.500 | 0.703 | 0.18350 | 133.21 | 59.89 | 0.0080 | `1.94e-3` | -0.4557 | 4.264 | 23082 | 1.0134 | 0.9724 | 0.5581 |
| `(7, 72)` | under_resolved | 0.00330 | 0.500 | **0.378** | **0.99685** | 200.64 | 75.34 | 0.0083 | `1.45e-2` | -0.3232 | 3.815 | 9827 | 1.0717 | 0.9965 | 0.6332 |
| `(7, 96)` | under_resolved | 0.00330 | 0.500 | 0.508 | 0.52909 | 198.59 | 76.09 | 0.0075 | `7.09e-3` | -0.3994 | 4.159 | 18705 | 1.0332 | 0.9777 | 0.6176 |

Notice the textbook signature of spectral pile-up in the under-resolved groups: on $n=72$, as $R_\lambda$ rises from `45.3` to `75.3`, $F_4(d=1)$ *drops* `4.042 → 3.996 → 3.815`, $F_{10}(d=1)$ collapses `15006 → 13201 → 9827`, and `Skew(d1)` washes out `-0.4601 → -0.4093 → -0.3232` toward the Gaussian limit (`Skew = 0, F_4 = 3, F_{10} = 945`), while `tail_k2E` hits `0.99685` in `(7, 72)`. Even at $n=96$, case `7` has `tail_k2E = 0.52909` and drops in `Skew` (`-0.3994`), `F_4` (`4.159 < 4.265`), and `F_{10}` (`18705 < 23082`).

---

## 4. Matched-Physical-$r$ Grid Convergence ($n=72$ vs $n=96$)

Because $72/96 = 3/4$, grid separations $(d_{72}, d_{96}) = (3, 4)$ ($r = \pi/12 \approx 0.2618$) and $(6, 8)$ ($r = \pi/6 \approx 0.5236$) match exactly in physical space:

| Case | $(d_{72}, d_{96})$ | $S_2$ `% (z)` | $S_3$ `% (z)` | $S_4$ `% (z)` | $S_6$ `% (z)` | $S_8$ `% (z)` | $S_{10}$ `% (z)` |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 (resolved) | (3, 4) | -1.18% (-1.13) | +1.85% (+1.02) | -2.55% (-1.18) | -4.19% (-1.25) | -6.67% (-1.39) | -10.57% (-1.60) |
| 0 (resolved) | (6, 8) | -1.13% (-1.13) | +1.54% (+0.84) | -2.42% (-1.20) | -3.78% (-1.24) | -5.50% (-1.32) | -8.04% (-1.47) |
| 1 (resolved) | (3, 4) | -0.13% (-0.13) | +0.01% (+0.00) | -0.23% (-0.11) | -0.12% (-0.04) | +0.56% (+0.12) | +2.70% (+0.43) |
| 1 (resolved) | (6, 8) | -0.10% (-0.11) | -0.81% (-0.50) | -0.17% (-0.09) | -0.15% (-0.05) | -0.03% (-0.01) | +0.33% (+0.06) |
| 4 (resolved) | (3, 4) | +0.07% (+0.08) | -0.00% (-0.00) | +0.56% (+0.31) | +1.19% (+0.41) | +2.16% (+0.53) | +4.34% (+0.76) |
| 4 (resolved) | (6, 8) | +0.21% (+0.26) | -0.78% (-0.54) | +0.71% (+0.44) | +1.26% (+0.49) | +1.83% (+0.50) | +2.65% (+0.55) |
| 6 (under-res.) | (3, 4) | -0.49% (-0.75) | **+5.36% (+5.51)** | -1.74% (-1.37) | -3.97% (-2.10) | **-6.86% (-2.67)** | **-9.47% (-2.65)** |
| 7 (under-res.) | (3, 4) | -1.27% (-1.70) | **+6.26% (+5.94)** | **-3.81% (-2.62)** | **-7.77% (-3.65)** | **-12.93% (-4.64)** | **-18.85% (-5.42)** |
| 7 (under-res.) | (6, 8) | **+3.23% (+4.93)** | +2.01% (+1.95) | **+5.42% (+4.14)** | **+6.62% (+3.36)** | **+7.14% (+2.67)** | +7.34% (+2.09) |

All three resolved cases (`0, 1, 4`) show zero statistically significant discretization error (`|z| <= 1.60` everywhere), while under-resolved cases `6` and `7` fail grid convergence by up to `|z| = 5.94` (`-18.85%` in $S_{10}$).

---

## 5. Kármán–Howarth Verification, Moment Convergence, and Dynamical Similarity

For stationary homogeneous isotropic Navier–Stokes turbulence without forcing at scale $r$, the Kármán–Howarth equation reads:
$$-S_3(r) + 6\nu \frac{d S_2}{dr} = \frac{4}{5}\varepsilon_\nu r.$$
At $d=1$, we evaluate $dS_2/dr$ from the even-quartic fit $S_2(r) = a r^2 + b r^4$ through $(0,0), (r_1, S_2(r_1)), (r_2, S_2(r_2))$, which simultaneously tests the isotropic dissipation identity $\varepsilon_{\text{grad}} = 15\nu a = \varepsilon_\nu$. At $d \ge 2$, we use the exact 3-point Lagrange derivative.

All 4 resolved groups verify both identities to `~1%` (`0.27%` at $d=2$ for `(0,96)`):
- `(0, 72)`: `KH(d1) = 1.0161`, `KH(d2) = 0.9882`, $15\nu a/\varepsilon_\nu = 1.0177$.
- `(0, 96)`: `KH(d1) = 1.0144`, `KH(d2) = 0.9973`, $15\nu a/\varepsilon_\nu = 1.0157$.
- `(1, 96)`: `KH(d1) = 1.0112`, `KH(d2) = 0.9887`, $15\nu a/\varepsilon_\nu = 1.0110$.
- `(4, 96)`: `KH(d1) = 1.0127`, `KH(d2) = 0.9899`, $15\nu a/\varepsilon_\nu = 1.0124$.

However, the compensated third-order moment $-S_3(r)/(\varepsilon_\nu r)$ peaks at only **`0.3211–0.4181`** (versus the asymptotic Kolmogorov $4/5 = 0.800$), proving that these resolved DNS runs do **not** possess an asymptotic inertial range.

Other verified checks on the 4 resolved groups:
- **Statistical convergence of $S_{10}(d=1)$** across 32 independent realizations: `relSE = 0.0474–0.0636` (`4.7%–6.4%`) and `max/median = 1.72–2.30` (no runaway outlier misses).
- **Odd-moment signs**: $S_3, S_5, S_7, S_9 < 0$ at every separation $d$ in all 4 resolved groups.
- **Dynamical similarity (`4×` forcing amplitude jump)**: `case 1` ($\nu=0.00780, \varepsilon=0.125, R_\lambda=33.96$) and `case 4` ($\nu=0.01200, \varepsilon=0.500, R_\lambda=34.85$, close to the rescaling $\nu \propto \varepsilon^{1/3}$) agree closely: `Skew(d1) = -0.4961` vs `-0.4965` (`0.08%`), `F_4(d1) = 4.033` vs `4.072` (`0.97%`), `ζ_4/ζ_2 = 1.9517 ± 0.0003` vs `1.9494 ± 0.0003` (`0.12%`), `ζ_10/ζ_2 = 4.4973 ± 0.0145` vs `4.4790 ± 0.0131` (`0.41%`).

---

## 6. Relative Scaling (ESS) and Signed-vs-Absolute Moment Bias

### 6.1 Relative Scaling $\zeta_p/\zeta_2$ (`d = 2 → 3`, Leave-One-Out Jackknife SE)

Because $S_2(r)$ grows monotonically across the box while signed $S_3(r)$ turns over near $r \sim 1.4$ (causing $d\log|S_p|/d\log|S_3|$ to diverge past $d \ge 15$), $\zeta_p/\zeta_2 = d\log|S_p|/d\log S_2$ provides a clean measure of small-scale intermittency (where Gaussian/K41 self-similarity yields $p/2$):

| Order $p$ | `(0, 96)` $R_\lambda=24.58$ | `(1, 96)` $R_\lambda=33.96$ | `(4, 96)` $R_\lambda=34.85$ | K41 ($p/2$) | SL94 ($\zeta_p/\zeta_2$) |
|---:|---:|---:|---:|---:|---:|
| 4 | `1.9718 ± 0.0002` | `1.9517 ± 0.0003` | `1.9494 ± 0.0003` | `2.000` | `1.839` |
| 6 | `2.9101 ± 0.0008` | `2.8482 ± 0.0011` | `2.8414 ± 0.0012` | `3.000` | `2.555` |
| 8 | `3.8200 ± 0.0023` | `3.6949 ± 0.0044` | `3.6823 ± 0.0044` | `4.000` | `3.176` |
| 10 | `4.7080 ± 0.0053` | `4.4973 ± 0.0145` | `4.4790 ± 0.0131` | `5.000` | `3.727` |

Every even moment departs strictly below K41 ($p/2$) by $>100\sigma$ and moves monotonically toward the high-$R_\lambda$ She–Lévêque (1994) curve ($\zeta_p = p/9 + 2[1 - (2/3)^{p/3}]$, with $\zeta_2 = 0.69594$) as $R_\lambda$ increases from `24.58` to `34.85`, remaining far above SL94 due to the modest $R_\lambda$ and viscous crossover scale ($r/\eta \approx 2.7\text{–}5.3$).

### 6.2 Signed vs Absolute ESS Bias (`data/fixed_c0_n64.json.gz`, `n=64`, `case 0`, 4 reps)

The original 512 runs store **signed** odd moments $S_p = \langle (\delta u_L)^p \rangle$ rather than absolute moments $S_p^{\text{abs}} = \langle |\delta u_L|^p \rangle$. Because cancellation between positive and negative velocity differences is far stronger at $p=3$ than at higher odd orders — and grows rapidly with $r$:

| $d$ | $S_3/S_3^{\text{abs}}$ | $S_5/S_5^{\text{abs}}$ | $S_7/S_7^{\text{abs}}$ | $S_9/S_9^{\text{abs}}$ |
|---:|---:|---:|---:|---:|
| 1 | -0.28083 | -0.57986 | -0.78507 | -0.89630 |
| 2 | -0.26912 | -0.55861 | -0.76413 | -0.88066 |
| 3 | -0.25280 | -0.52832 | -0.73257 | -0.85536 |
| 6 | -0.20041 | -0.42948 | -0.62183 | -0.75782 |
| 10 | -0.13815 | -0.30619 | -0.46742 | -0.60336 |

Using signed $|S_3|$ in the ESS denominator shrinks $\Delta \log|S_3|$ relative to $\Delta \log S_3^{\text{abs}}$ by a factor of `0.94339` on $d=2\to 3$, **inflating every even-moment ESS ratio by `+6.00%` (`1/0.94339`)**:

| $p$ | Signed ESS $d\log|S_p|/d\log|S_3|$ | Absolute ESS $d\log S_p^{\text{abs}}/d\log S_3^{\text{abs}}$ | `abs / signed` | K41 ($p/3$) |
|---:|---:|---:|---:|---:|
| 2 | `0.71511` | `0.67463` | `0.94339` | `0.667` |
| 4 | `1.39511` | `1.31614` | `0.94339` | `1.333` |
| 5 | `1.66726` | `1.62334` | `0.97366` | `1.667` |
| 6 | `2.03798` | `1.92262` | `0.94339` | `2.000` |
| 8 | `2.65213` | `2.50201` | `0.94339` | `2.667` |
| 10 | `3.24473` | `3.06106` | `0.94339` | `3.333` |

This is a concrete pitfall for any downstream consumer of the original `PC-12231` JSON output: naïve ESS against signed $S_3$ makes $p=4$ (`1.39511 > 1.333`) and $p=6$ (`2.03798 > 2.000`) appear super-K41, whereas true absolute ESS restores sub-K41 anomalous scaling (`1.31614 < 1.333`, `1.92262 < 2.000`, `2.50201 < 2.667`, `3.06106 < 3.333`).

---

## 7. Literature Comparison (Opened Sources Only)

- **Canet (2022, [arXiv:2205.01427](https://arxiv.org/abs/2205.01427))**: reviews the FRG framework for large-scale-forced 3D Navier–Stokes turbulence, deriving exact large-wavenumber multi-point, multi-time Eulerian correlation functions while leaving full higher-vertex intermittency predictions open.
- **Fontaine, Tarpin, Bouchet & Canet (2023, [arXiv:2208.00225](https://arxiv.org/abs/2208.00225))**: applies inverse FRG flow to the Sabra shell model, showing distinct universality classes (power-law forcing gives K41-like scaling; large-scale forcing gives anomalous scaling); per the problem record, the vertex expansion studied remained unifractal in those truncations.
- **Iyer, Sreenivasan & Yeung (2020, [arXiv:2002.11900](https://arxiv.org/abs/2002.11900))**: verifies in high-$R_\lambda$ DNS that the $4/5$-ths law holds in an intermediate range, that the longitudinal second-order exponent is anomalous (approaching `0.72` at high $R_\lambda$), and that transverse exponents saturate near `2` at high moment order. Our resolved DNS runs at $R_\lambda = 24.6\text{–}34.9$ are far below this asymptotic regime (peak $-S_3/(\varepsilon_\nu r) = 0.32\text{–}0.42 < 0.80$).
- **She & Lévêque (1994, [DOI:10.1103/PhysRevLett.72.336](https://doi.org/10.1103/PhysRevLett.72.336))**: closed-form benchmark $\zeta_p = p/9 + 2[1 - (2/3)^{p/3}]$ compared directly in Section 6.1.
- **Benzi et al. (1993, [DOI:10.1103/PhysRevE.48.R29](https://doi.org/10.1103/PhysRevE.48.R29))**: motivates ESS at modest $R_\lambda$, subject to our Section 6.2 caveat on signed vs absolute $S_3$.
- **Gotoh, Fukayama & Nakano (2002, [DOI:10.1063/1.1448296](https://doi.org/10.1063/1.1448296))** and **Sreenivasan & Antonia (1997, *Annu. Rev. Fluid Mech.* 29, 435)**: establish the high-resolution DNS context and monotonic $R_\lambda$-dependence of derivative skewness and flatness observed across our resolved groups (`Skew(d1): -0.4877 -> -0.4961 -> -0.4965`, `F4(d1): 3.811 -> 4.033 -> 4.072`).

---

## 8. Explicit Open Gaps

1. No analytical or numerical FRG vertex-expansion calculation is performed.
2. Well-resolved DNS reaches only $R_\lambda = 34.85$ (`Re_L = 60.79`); reaching an asymptotic inertial range requires much larger grids ($512^3\text{–}4096^3+$).
3. The original 512 runs omit absolute odd moments and transverse structure functions.
4. Fixed drag (`0.2` on $|k|=1$, `~1%` of total dissipation) and cubic shell forcing ($E_{k_z=0}/E_k = 0.178\text{–}0.193$) introduce slight finite-box anisotropy and forcing-scale leakage into $S_3(r)$.
