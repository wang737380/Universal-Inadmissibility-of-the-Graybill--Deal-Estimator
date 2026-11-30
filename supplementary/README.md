# Supplementary Material: Certified Shift Tables, Verifiers, and Numerical Reproducibility

This directory contains the complete, self-contained reproduction package accompanying the paper *"Universal Inadmissibility of the Graybill--Deal Estimator, Admissibility Classification of Variance-Ratio Rules, and Finite-Sample Efficiency Bounds in Common-Mean Estimation"*.

## Contents

### 1. Certified Dyadic Shift Tables & Domination Certificates (Section 6, Theorem 6.2, Table 2)
- `rule_1_1_center.json` & `rule_1_1_center.cert.json`: Certified shift table and 118-subinterval certificate for $(n_1,n_2)=(3,3)$ ($a=1,b=1$).
- `rule_1_3_broad.json` & `rule_1_3_broad.cert.json`: Certified shift table and 399-subinterval certificate for $(n_1,n_2)=(3,7)$ ($a=1,b=3$; swap labels for $(7,3)$).
- `rule_5_5_center.json` & `rule_5_5_center.cert.json`: Certified shift table and 476-subinterval certificate for $(n_1,n_2)=(11,11)$ ($a=5,b=5$).

All breakpoints $r_j \in 512^{-1}\mathbb{Z}$, $t_k \in 32^{-1}\mathbb{Z}$ and shift coefficients $x_{jk} \in 2^{-22}\mathbb{Z}$ are exact dyadic rationals stored as integers with their denominators, represented without binary floating-point rounding error.

### 2. Executable Scripts & Data
- `estimate.py`: Direct evaluation of $\delta_* = \bar X_1 + D\{r + H(r,t)\}$ from sufficient statistics (reproduces Example 6.1; Python standard library only).
- `certify.py`: Standalone IEEE 754 binary64 outward-directed interval-arithmetic verifier (requires only `numpy`; no external solver or quadrature library). Replays existing certificates or independently re-certifies $\sup_{\rho\in[0,1]} f(\rho) < 0$ from scratch.
- `gains.py`: Directed-rounding evaluator for pointwise relative MSE reductions (Table 3) and certified uniform lower bounds on continuous intervals (Proposition 6.3: $>10.27\%$ uniformly on $\rho\in[0.98,0.999]$; requires only `numpy`).
- `beta_audit.py`: Independent verification of MSE reductions using the one-dimensional regularized incomplete Beta representation (Section 6.1; requires `numpy` and `scipy`).
- `dual_bound.py`: Directed-rounding interval-arithmetic verifier for certified one-sided finite-prior dual lower bounds $D_F^{\mathrm{lo}} \le D_F(\lambda) \le v(\rho_0)$ and strict upper bounds on maximum achievable relative MSE reduction (Section 7.2, Theorem 7.2, Table 4; default certification mode requires only `numpy`, while optional `--cross-check` and `--solve` modes require `scipy`).
- `risk.csv`: Certified 28-row MSE summary underlying Table 3 and benchmark points of Figure 2.

## Quick Verification Commands

All commands below should be run from this `supplementary/` directory (Python 3.10+; `estimate.py` uses only the Python standard library; `certify.py`, `gains.py`, and `dual_bound.py` require only `numpy`; `beta_audit.py` and the optional `--cross-check`/`--solve` modes of `dual_bound.py` also require `scipy`).

### A. Replay all three directed-rounding global domination certificates (Table 2, Theorem 6.2)
```bash
python certify.py rule_1_1_center.json --order 24 --replay
python certify.py rule_1_3_broad.json  --order 30 --replay
python certify.py rule_5_5_center.json --order 24 --replay
```
*(Omit `--replay` to re-run adaptive subdivision over $[0,1]$ from scratch; note that omitting `--replay` rewrites the matching `.cert.json` file.)*

### B. Verify uniform $>10.27\%$ MSE reduction on $\rho \in [0.98, 0.999]$ (Proposition 6.3) and pointwise gains (Table 3)
```bash
python gains.py rule_1_3_broad.json --order 30 --uniform-gain 0.98 0.999 10.27
python gains.py rule_1_1_center.json --order 24 --output risk_3_3.csv
python gains.py rule_1_3_broad.json  --order 30 --extra 0.97 0.98 0.985 0.99 0.995 0.999 --output risk_3_7.csv
python gains.py rule_5_5_center.json --order 24 --output risk_11_11.csv
```
*(The baseline 7-point grid $\{0.05,0.10,0.25,0.50,0.75,0.90,0.95\}$ and the equal-population-variance point $(2b+1)/(2a+2b+2)$ are evaluated automatically; pass additional $\rho$ points via `--extra`, and specify `--output` to avoid overwriting the bundled `risk.csv`. To regenerate all 28 rows of `risk.csv` at order 30 in a single file, run `python gains.py rule_1_1_center.json rule_1_3_broad.json rule_5_5_center.json --order 30 --extra 0.97 0.98 0.985 0.99 0.995 0.999 --output risk_reproduced.csv`.)*

### C. Independent Beta-integral cross-check (Section 6.1)
```bash
python beta_audit.py rule_1_1_center.json 0.05 0.25 0.50
python beta_audit.py rule_1_3_broad.json  0.50 0.95 0.98 0.99 0.999
python beta_audit.py rule_5_5_center.json 0.05 0.25 0.50
```

### D. Certify finite-prior dual efficiency ceilings (Section 7.2, Table 4)
```bash
python dual_bound.py
```
*(Pass `--cross-check` to compare the certified one-sided bounds against two independent floating-point coordinate transforms; pass `--solve` to re-optimize the finite-prior multipliers $\lambda \ge 0$ via L-BFGS-B before certifying.)*

### E. Direct estimator evaluation (Example 6.1)
```bash
python -c "from estimate import estimate; print(estimate(0.0, 1.0, 0.60, 0.35, 3, 7), estimate(1.0, 0.0, 0.35, 0.60, 7, 3))"
```
