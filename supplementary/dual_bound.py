r"""
Certified directed-rounding finite-prior dual lower bounds on the constrained
optimal excess risk v(rho_0) under global Graybill--Deal domination
(Section 7.2, Theorem 7.2, Table 4).

For any finite constraint grid F = {rho_1, ..., rho_m} subset (0, 1) and any
nonnegative multipliers lambda_1, ..., lambda_m >= 0, weak duality gives
    D_F(lambda) <= v_F(rho_0) <= v(rho_0),
where
    D_F(lambda) = int_Omega Phi_lambda(r,t) dr dt - sum_{j=1}^m lambda_j q_GD(rho_j),
with w_0 = 1, w_j = lambda_j (j >= 1), posterior mean m_lambda(r,t), and
pointwise nonnegative Bayes-risk integrand
    Phi_lambda(r,t) = sum_{j=0}^m w_j p_j(r,t) (rho_j - m_lambda(r,t))^2 >= 0.

Rigorous one-sided certification (default mode; requires only NumPy):
  1. Nonnegativity of Phi_lambda implies that dropping Omega \ K outside a
     finite partition of interior-disjoint rectangles K subset (0,1) x [0,inf)
     only decreases the integral.
  2. On each cell [r0, r1] x [t0, t1], Phi_lambda(r_c, t_c) at the midpoint is
     bounded below via the zero-cancellation pairwise identity
       Phi_lambda = [sum_{i<j} w_i w_j p_i p_j (rho_i - rho_j)^2] / [sum_l w_l p_l],
     and iterated 1D midpoint convexity bounds yield
       int int Phi_lambda >= max(0, dr dt (Phi_lambda(r_c, t_c) - (K_r dr^2 + K_t dt^2)/24)),
     where K_r >= sup (-d^2 Phi_lambda / dr^2)_+ on the cell and
     K_t >= sup (-d^2 Phi_lambda / dt^2)_+ on the center line r = r_c, evaluated
     via the exact envelope identity
       Phi_lambda'' = sum_j w_j p_j'' (rho_j - m_lambda)^2
                      - (2 / M) (sum_j w_j p_j' (rho_j - m_lambda))^2.
  3. Each baseline risk q_GD(rho_j) is enclosed with IEEE 754 outward-directed
     interval arithmetic via gains.baseline(), giving a certified upper bound on
     sum_{j>=1} lambda_j q_GD(rho_j), hence a certified lower bound D_F^lo <= D_F(lambda)
     and a certified conservative upper bound on the maximum relative MSE reduction:
       100 * (1 - (rho_0 (1 - rho_0) + D_F^lo) / (rho_0 (1 - rho_0) + q_GD^hi(rho_0))).

Usage:
    python dual_bound.py                 # certify all Table 4 bounds (NumPy only)
    python dual_bound.py --cross-check   # also compare against 2-transform float quadrature (needs SciPy)
    python dual_bound.py --solve         # re-optimize multipliers via L-BFGS-B first (needs SciPy)
"""

from __future__ import annotations

import argparse
from fractions import Fraction as F
import math
from time import perf_counter

import numpy as np

from certify import I, kernel_power, lower, require, sum_upper, upper
from gains import baseline, enclose, normalization


BENCHMARKS = [
    {
        "n1": 3,
        "n2": 3,
        "rho0": "0.50",
        "achieved_lo_pct": 0.7358669345114754,
        "achieved_pct": 0.7358669356676475,
        "F": ["0.001", "0.005", "0.02", "0.05", "0.12", "0.25", "0.38", "0.62", "0.75", "0.88", "0.95", "0.98", "0.995", "0.999"],
        "lam": ["4.4006", "3.8026", "1.2478", "2.6073", "0.7446", "0", "0", "0", "0", "0.7446", "2.6073", "1.2478", "3.8026", "4.4006"],
    },
    {
        "n1": 3,
        "n2": 7,
        "rho0": "0.50",
        "achieved_lo_pct": 1.3173344060861538,
        "achieved_pct": 1.3173344079981049,
        "F": ["0.001", "0.005", "0.02", "0.05", "0.12", "0.25", "0.38", "0.62", "0.75", "0.88", "0.95", "0.98", "0.995", "0.999"],
        "lam": ["44.133", "16.318", "4.0194", "2.5215", "1.0922", "0", "0", "0", "0", "0.7576", "0", "0.0433", "0.0021", "0"],
    },
    {
        "n1": 11,
        "n2": 11,
        "rho0": "0.50",
        "achieved_lo_pct": 0.5160856168246253,
        "achieved_pct": 0.516085617352953,
        "F": ["0.001", "0.005", "0.02", "0.05", "0.12", "0.25", "0.38", "0.62", "0.75", "0.88", "0.95", "0.98", "0.995", "0.999"],
        "lam": ["5.1905", "3.518", "1.7623", "1.2763", "1.0384", "0.8616", "0", "0", "0.8616", "1.0384", "1.2763", "1.7623", "3.518", "5.1905"],
    },
    {
        "n1": 3,
        "n2": 7,
        "rho0": "0.95",
        "achieved_lo_pct": 5.045719233905586,
        "achieved_pct": 5.045719242382264,
        "F": ["0.005", "0.02", "0.08", "0.20", "0.40", "0.60", "0.80", "0.90", "0.98", "0.995", "0.999"],
        "lam": ["19.9046", "4.5232", "1.4455", "0.4367", "0", "0.5287", "0.1003", "0", "0", "0", "0.0008"],
    },
    {
        "n1": 3,
        "n2": 7,
        "rho0": "0.99",
        "achieved_lo_pct": 27.663946383762283,
        "achieved_pct": 27.663946405118296,
        "F": ["0.005", "0.02", "0.10", "0.30", "0.60", "0.85", "0.95", "0.98", "0.996", "0.999", "0.9997"],
        "lam": ["5.9263", "0.6502", "0.2452", "0.0279", "0.0728", "0.0542", "0", "0", "0", "0", "0"],
    },
]


def _initial_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Graded interior-disjoint rectangular partition of [1e-7, 1-1e-7] x [0, 400]."""
    r_left = np.geomspace(1e-7, 0.1, 45)
    r_mid = np.linspace(0.1, 0.9, 33)[1:-1]
    r_right = 1.0 - r_left[::-1]
    r_pts = np.concatenate([r_left, r_mid, r_right])
    require(bool(np.all(np.diff(r_pts) > 0) and r_pts[0] > 0.0 and r_pts[-1] < 1.0), "invalid initial r grid")

    t_low = np.linspace(0.0, 0.2, 7)[:-1]
    t_geo = np.geomspace(0.2, 400.0, 55)
    t_pts = np.concatenate([t_low, t_geo])
    require(bool(np.all(np.diff(t_pts) > 0) and t_pts[0] == 0.0), "invalid initial t grid")

    r0 = np.repeat(r_pts[:-1], len(t_pts) - 1)
    r1 = np.repeat(r_pts[1:], len(t_pts) - 1)
    t0 = np.tile(t_pts[:-1], len(r_pts) - 1)
    t1 = np.tile(t_pts[1:], len(r_pts) - 1)
    return r0, r1, t0, t1


def _eval_cells(
    a: int,
    b: int,
    rho_I: list[I],
    wlam_I: list[I],
    r0: np.ndarray,
    r1: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Directed-rounding midpoint lower bound and directional remainder bounds."""
    require(bool(np.all(r0 > 0.0) and np.all(r1 < 1.0) and np.all(r0 < r1)), "invalid cell r bounds")
    require(bool(np.all(t0 >= 0.0) and np.all(t0 < t1)), "invalid cell t bounds")

    h = a + b
    p = h + 1.5
    m_cnt = len(rho_I)
    n_cells = len(r0)

    r0_I, r1_I = I(r0), I(r1)
    t0_I, t1_I = I(t0), I(t1)
    rc = (r0_I + r1_I) * 0.5
    tc = (t0_I + t1_I) * 0.5
    dr = r1_I - r0_I
    dt = t1_I - t0_I
    rr = I(r0, r1)

    # 1) Midpoint value Phi_lambda(r_c, t_c) via zero-cancellation pairwise identity
    wtilde_c = (
        I(2.0)
        .positive_product(tc.square())
        .positive_product(rc.positive_power(a - 1))
        .positive_product((1 - rc).positive_power(b - 1))
    )
    t2_c = tc.square()
    u_c = []
    for j in range(m_cnt):
        rho = rho_I[j]
        omr = 1 - rho
        B_c = (
            rc.positive_product(2 * a).positive_product(omr)
            + (1 - rc).positive_product(2 * b).positive_product(rho)
            + t2_c.positive_product(rho.positive_product(omr))
        )
        u_c.append(wlam_I[j].positive_product(kernel_power(B_c, h).reciprocal()))

    M_c = u_c[0]
    for j in range(1, m_cnt):
        M_c = M_c + u_c[j]

    num_c = I(np.zeros(n_cells))
    for i in range(m_cnt):
        for j in range(i + 1, m_cnt):
            diff_sq = (rho_I[i] - rho_I[j]).square()
            num_c = num_c + u_c[i].positive_product(u_c[j]).positive_product(diff_sq)
    phi_c = wtilde_c.positive_product(num_c.positive_product(M_c.reciprocal()))

    rmin = min(float(x.lo) for x in rho_I)
    rmax = max(float(x.hi) for x in rho_I)

    # 2) One-sided curvature bound K_r >= sup (-d^2 Phi_lambda / dr^2)_+ on cell
    t2_box = I(t0_I.square().lo, t1_I.square().hi)
    wr = rr.positive_power(a - 1).positive_product((1 - rr).positive_power(b - 1))
    if a == 1 and b == 1:
        wr1 = I(np.zeros(n_cells))
        wr2 = I(np.zeros(n_cells))
    elif a == 1 and b > 1:
        wr1 = -(b - 1) * (1 - rr).positive_power(b - 2)
        wr2 = (b - 1) * (b - 2) * (1 - rr).positive_power(b - 3) if b >= 3 else I(np.zeros(n_cells))
    elif b == 1 and a > 1:
        wr1 = (a - 1) * rr.positive_power(a - 2)
        wr2 = (a - 1) * (a - 2) * rr.positive_power(a - 3) if a >= 3 else I(np.zeros(n_cells))
    else:
        wr1 = (
            (a - 1) * rr.positive_power(a - 2).positive_product((1 - rr).positive_power(b - 1))
            - (b - 1) * rr.positive_power(a - 1).positive_product((1 - rr).positive_power(b - 2))
        )
        t_aa = (
            (a - 1) * (a - 2) * rr.positive_power(a - 3).positive_product((1 - rr).positive_power(b - 1))
            if a >= 3
            else I(np.zeros(n_cells))
        )
        t_ab = -2 * (a - 1) * (b - 1) * rr.positive_power(a - 2).positive_product((1 - rr).positive_power(b - 2))
        t_bb = (
            (b - 1) * (b - 2) * rr.positive_power(a - 1).positive_product((1 - rr).positive_power(b - 3))
            if b >= 3
            else I(np.zeros(n_cells))
        )
        wr2 = t_aa + t_ab + t_bb

    B_inv_p, B_inv, beta_list = [], [], []
    num_m = I(np.zeros(n_cells))
    den_m = I(np.zeros(n_cells))
    for j in range(m_cnt):
        rho = rho_I[j]
        omr = 1 - rho
        lin0 = r0_I.positive_product(2 * a).positive_product(omr) + (1 - r0_I).positive_product(2 * b).positive_product(rho)
        lin1 = r1_I.positive_product(2 * a).positive_product(omr) + (1 - r1_I).positive_product(2 * b).positive_product(rho)
        alpha = rho.positive_product(omr)
        B_j = I(np.minimum(lin0.lo, lin1.lo), np.maximum(lin0.hi, lin1.hi)) + alpha.positive_product(t2_box)
        bp = kernel_power(B_j, h).reciprocal()
        B_inv_p.append(bp)
        B_inv.append(B_j.reciprocal())
        beta_list.append(2 * a * omr - 2 * b * rho)
        uj = wlam_I[j].positive_product(bp)
        den_m = den_m + uj
        num_m = num_m + uj.positive_product(rho)

    m_est = num_m.positive_product(den_m.reciprocal())
    m_box = I(np.maximum(rmin, m_est.lo), np.minimum(rmax, m_est.hi))
    M_q = wr.positive_product(den_m)
    term1 = I(np.zeros(n_cells))
    S_prime = I(np.zeros(n_cells))
    for j in range(m_cnt):
        diff = rho_I[j] - m_box
        diff_sq = diff.square()
        bp, bi, bj = B_inv_p[j], B_inv[j], beta_list[j]
        qp = wr1 * bp - (I(p) * bj) * wr.positive_product(bp.positive_product(bi))
        qpp = (
            wr2 * bp
            - (I(2 * p) * bj) * wr1 * bp.positive_product(bi)
            + (I(p * (p + 1)) * bj.square()) * wr.positive_product(bp.positive_product(bi.square()))
        )
        term1 = term1 + wlam_I[j] * qpp * diff_sq
        S_prime = S_prime + wlam_I[j] * qp * diff
    Kr = np.maximum(0.0, -(I(2.0).positive_product(t2_box) * (term1 - I(2.0) * S_prime.square() * M_q.reciprocal())).lo)

    # 3) One-sided curvature bound K_t >= sup (-d^2 Phi_lambda / dt^2)_+ on r = r_c, t in [t0, t1]
    wr_c = I(2.0).positive_product(rc.positive_power(a - 1)).positive_product((1 - rc).positive_power(b - 1))
    B_inv_p, B_inv, alpha_list = [], [], []
    num_m = I(np.zeros(n_cells))
    den_m = I(np.zeros(n_cells))
    for j in range(m_cnt):
        rho = rho_I[j]
        omr = 1 - rho
        C_c = rc.positive_product(2 * a).positive_product(omr) + (1 - rc).positive_product(2 * b).positive_product(rho)
        alpha = rho.positive_product(omr)
        B_j = C_c + alpha.positive_product(t2_box)
        bp = kernel_power(B_j, h).reciprocal()
        B_inv_p.append(bp)
        B_inv.append(B_j.reciprocal())
        alpha_list.append(alpha)
        uj = wlam_I[j].positive_product(bp)
        den_m = den_m + uj
        num_m = num_m + uj.positive_product(rho)

    m_est = num_m.positive_product(den_m.reciprocal())
    m_box = I(np.maximum(rmin, m_est.lo), np.minimum(rmax, m_est.hi))
    term1 = I(np.zeros(n_cells))
    S_prime = I(np.zeros(n_cells))
    t4_box = t2_box.square()
    for j in range(m_cnt):
        diff = rho_I[j] - m_box
        diff_sq = diff.square()
        bp, bi, al = B_inv_p[j], B_inv[j], alpha_list[j]
        qp_over_t = I(2.0) * bp - (I(2.0 * p) * al).positive_product(t2_box).positive_product(bp.positive_product(bi))
        qpp = (
            I(2.0) * bp
            - (I(10.0 * p) * al).positive_product(t2_box).positive_product(bp.positive_product(bi))
            + (I(4.0 * p * (p + 1)) * al.square()).positive_product(t4_box).positive_product(bp.positive_product(bi.square()))
        )
        term1 = term1 + wlam_I[j] * qpp * diff_sq
        S_prime = S_prime + wlam_I[j] * qp_over_t * diff
    Kt = np.maximum(0.0, -(wr_c * (term1 - I(2.0) * S_prime.square() * den_m.reciprocal())).lo)

    area = dr.positive_product(dt)
    c24 = enclose(F(1, 24))
    err_r = (area.positive_product(I(Kr)).positive_product(dr.square()) * c24).hi
    err_t = (area.positive_product(I(Kt)).positive_product(dt.square()) * c24).hi
    err_hi = upper(err_r + err_t)
    cell_mid_lo = (area.positive_product(phi_c)).lo
    cell_lo = np.maximum(0.0, lower(cell_mid_lo - err_hi))
    cell_gap = np.maximum(0.0, cell_mid_lo - cell_lo)
    return cell_lo, cell_gap, err_r, err_t


def certify_dual_bound(
    n1: int,
    n2: int,
    rho0_F: F,
    F_list: list[F],
    lam_list: list[F],
    target_gap: float,
    max_cells: int = 250000,
    q_order: int = 24,
) -> dict[str, float | int]:
    """Return a directed-rounding certified lower bound on D_F(lambda) and upper bound on max MSE gain."""
    a, b = (n1 - 1) // 2, (n2 - 1) // 2
    require(2 * a + 1 == n1 and 2 * b + 1 == n2 and min(a, b) >= 1, "odd sample sizes >= 3 required")
    require(all(l >= 0 for l in lam_list), "dual multipliers must be nonnegative")

    # Retain only strictly positive weights (zero multipliers contribute identically zero)
    rhos_F = [rho0_F] + [r for r, l in zip(F_list, lam_list) if l > 0]
    ws_F = [F(1)] + [l for l in lam_list if l > 0]
    rho_I = [enclose(r) for r in rhos_F]
    wlam_I = [enclose(w).positive_product(normalization(a, b, rI)) for w, rI in zip(ws_F, rho_I)]

    r0, r1, t0, t1 = _initial_grid()
    require(max_cells >= len(r0), f"max_cells ({max_cells}) must be at least initial grid size ({len(r0)})")
    cell_lo, cell_gap, err_r, err_t = _eval_cells(a, b, rho_I, wlam_I, r0, r1, t0, t1)

    for _ in range(12):
        total_gap = float(np.sum(cell_gap))
        if total_gap <= target_gap or len(r0) >= max_cells:
            break

        order = np.argsort(cell_gap)[::-1]
        csum = np.cumsum(cell_gap[order])
        k_gap = int(np.searchsorted(csum, 0.90 * total_gap)) + 1
        cand = order[: min(k_gap, 30000, len(r0))]
        er_c, et_c = err_r[cand], err_t[cand]
        both_c = ~((er_c > 4.0 * et_c) | (et_c > 4.0 * er_c))
        net_inc = np.where(both_c, 3, 1)
        k_fit = int(np.searchsorted(np.cumsum(net_inc), max_cells - len(r0), side="right"))
        if k_fit == 0:
            break
        sel = cand[:k_fit]
        keep = np.ones(len(r0), dtype=bool)
        keep[sel] = False

        sr0, sr1, st0, st1 = r0[sel], r1[sel], t0[sel], t1[sel]
        er, et = err_r[sel], err_t[sel]
        split_r = er > 4.0 * et
        split_t = et > 4.0 * er
        split_both = ~(split_r | split_t)

        ch_r0, ch_r1, ch_t0, ch_t1 = [], [], [], []
        if np.any(split_r):
            rm = 0.5 * (sr0[split_r] + sr1[split_r])
            require(bool(np.all((sr0[split_r] < rm) & (rm < sr1[split_r]))), "underflow while bisecting r")
            ch_r0.extend([sr0[split_r], rm])
            ch_r1.extend([rm, sr1[split_r]])
            ch_t0.extend([st0[split_r], st0[split_r]])
            ch_t1.extend([st1[split_r], st1[split_r]])
        if np.any(split_t):
            tm = 0.5 * (st0[split_t] + st1[split_t])
            require(bool(np.all((st0[split_t] < tm) & (tm < st1[split_t]))), "underflow while bisecting t")
            ch_r0.extend([sr0[split_t], sr0[split_t]])
            ch_r1.extend([sr1[split_t], sr1[split_t]])
            ch_t0.extend([st0[split_t], tm])
            ch_t1.extend([tm, st1[split_t]])
        if np.any(split_both):
            rm = 0.5 * (sr0[split_both] + sr1[split_both])
            tm = 0.5 * (st0[split_both] + st1[split_both])
            require(bool(np.all((sr0[split_both] < rm) & (rm < sr1[split_both]))), "underflow while bisecting r")
            require(bool(np.all((st0[split_both] < tm) & (tm < st1[split_both]))), "underflow while bisecting t")
            ch_r0.extend([sr0[split_both], rm, sr0[split_both], rm])
            ch_r1.extend([rm, sr1[split_both], rm, sr1[split_both]])
            ch_t0.extend([st0[split_both], st0[split_both], tm, tm])
            ch_t1.extend([tm, tm, st1[split_both], st1[split_both]])

        nr0 = np.concatenate(ch_r0)
        nr1 = np.concatenate(ch_r1)
        nt0 = np.concatenate(ch_t0)
        nt1 = np.concatenate(ch_t1)
        # Evaluate only newly created child cells; reuse cached bounds for untouched cells
        n_lo, n_gap, n_er, n_et = _eval_cells(a, b, rho_I, wlam_I, nr0, nr1, nt0, nt1)

        r0 = np.concatenate([r0[keep], nr0])
        r1 = np.concatenate([r1[keep], nr1])
        t0 = np.concatenate([t0[keep], nt0])
        t1 = np.concatenate([t1[keep], nt1])
        cell_lo = np.concatenate([cell_lo[keep], n_lo])
        cell_gap = np.concatenate([cell_gap[keep], n_gap])
        err_r = np.concatenate([err_r[keep], n_er])
        err_t = np.concatenate([err_t[keep], n_et])

    require(len(cell_lo) <= max_cells and len(cell_lo) < 2**20, "cell count exceeded hard cap")
    bayes_lo = -sum_upper(-cell_lo)

    # Certified two-sided enclosures for q_GD(rho_j) via gains.baseline()
    q_all = [baseline(a, b, rI, q_order) - rI.positive_product(1 - rI) for rI in rho_I]
    q0_I = q_all[0]
    pen_terms_hi = np.array([(enclose(w) * qI).hi for w, qI in zip(ws_F[1:], q_all[1:])], dtype=np.float64)
    pen_hi = sum_upper(pen_terms_hi) if len(pen_terms_hi) > 0 else 0.0

    D_lo = lower(bayes_lo - pen_hi)
    oracle = rho_I[0].positive_product(1 - rho_I[0])
    # Monotone upper bound on 100 * (q_0 - D) / (oracle + q_0) = 100 * (1 - (oracle + D)/(oracle + q_0))
    num_I = oracle + I(D_lo)
    den_I = oracle + I(q0_I.hi)
    dual_max_hi = float((I(100.0) * (I(1.0) - num_I * den_I.reciprocal())).hi)
    oracle_max_pct = float((I(100.0) * q0_I * (oracle + q0_I).reciprocal()).hi)
    return {
        "cells": len(cell_lo),
        "q0_mid": 0.5 * (float(q0_I.lo) + float(q0_I.hi)),
        "q0_hi": float(q0_I.hi),
        "D_lo": float(D_lo),
        "oracle_pct": oracle_max_pct,
        "dual_max_hi_pct": dual_max_hi,
        "gap": float(np.sum(cell_gap)),
    }


# ---------------------------------------------------------------------------
# Optional floating-point cross-check and L-BFGS-B multiplier optimization
# (SciPy imported lazily; not used in the certified proof path above)
# ---------------------------------------------------------------------------

def _comp_gl(breaks: list[float], n: int) -> tuple[np.ndarray, np.ndarray]:
    x0, w0 = np.polynomial.legendre.leggauss(n)
    xs, ws = [], []
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        xs.append(mid + half * x0)
        ws.append(half * w0)
    return np.concatenate(xs), np.concatenate(ws)


def _build_grid_A(nr: int = 20, ns: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_br = [0.0, 0.0001, 0.0005, 0.003, 0.015, 0.08, 0.25, 0.5, 0.75, 0.92, 0.985, 0.997, 0.9995, 0.9999, 1.0]
    s_br = [0.0, 0.02, 0.08, 0.25, 0.5, 0.75, 0.92, 0.98, 0.996, 0.9992, 1.0]
    rv, wr = _comp_gl(r_br, nr)
    sv, ws = _comp_gl(s_br, ns)
    tv = sv / (1.0 - sv)
    wt = ws / (1.0 - sv) ** 2
    return rv[:, None], tv[None, :], wr[:, None] * wt[None, :]


def _build_grid_B(nt: int = 18, np_: int = 18) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hpi = 0.5 * math.pi
    th_br = [0.0, 0.02, 0.08, 0.25, 0.75, hpi - 0.25, hpi - 0.08, hpi - 0.02, hpi]
    ph_br = [0.0, 0.05, 0.25, 0.75, 1.25, hpi - 0.12, hpi - 0.03, hpi - 0.006, hpi]
    th, wth = _comp_gl(th_br, nt)
    ph, wph = _comp_gl(ph_br, np_)
    rv = np.sin(th) ** 2
    wr = 2.0 * np.sin(th) * np.cos(th) * wth
    tv = np.tan(ph)
    wt = wph / (np.cos(ph) ** 2)
    return rv[:, None], tv[None, :], wr[:, None] * wt[None, :]


def _tilted_densities_float(a: float, b: float, rhos: list[float], R: np.ndarray, T: np.ndarray) -> np.ndarray:
    from scipy.special import gammaln

    h = a + b
    p = h + 1.5
    logC = h * math.log(2.0) + a * math.log(a) + b * math.log(b) + gammaln(p) - gammaln(a) - gammaln(b) - gammaln(1.5)
    log_w = math.log(2.0) + 2.0 * np.log(T) + (a - 1.0) * np.log(R) + (b - 1.0) * np.log(1.0 - R)
    out = np.empty((len(rhos), R.shape[0], T.shape[1]), dtype=np.float64)
    for j, rho in enumerate(rhos):
        log_lam = logC + (b + 1.5) * math.log(rho) + (a + 1.5) * math.log(1.0 - rho)
        B = 2.0 * a * R * (1.0 - rho) + 2.0 * b * (1.0 - R) * rho + (T ** 2) * rho * (1.0 - rho)
        out[j] = np.exp(log_lam + log_w - p * np.log(B))
    return out


def _eval_dual_float(lam: np.ndarray, rhos: np.ndarray, P: np.ndarray, W: np.ndarray, qF: np.ndarray) -> tuple[float, np.ndarray]:
    w = np.concatenate(([1.0], lam))
    M = np.tensordot(w, P, axes=(0, 0))
    num = np.tensordot(w * rhos, P, axes=(0, 0))
    m = num / M
    num2 = np.tensordot(w * (rhos ** 2), P, axes=(0, 0))
    bayes_risk = float(np.sum(W * (num2 - M * (m ** 2))))
    val = bayes_risk - float(np.dot(lam, qF))
    grad = np.array([float(np.sum(W * P[j + 1] * ((m - rhos[j + 1]) ** 2))) - qF[j] for j in range(len(lam))])
    return val, grad


def main() -> None:
    parser = argparse.ArgumentParser(description="Certify finite-prior dual efficiency ceilings (Table 4).")
    parser.add_argument("--max-cells", type=int, default=250000, help="Maximum adaptive cells per benchmark.")
    parser.add_argument("--cross-check", action="store_true", help="Cross-check against 2-transform float quadrature (requires SciPy).")
    parser.add_argument("--solve", action="store_true", help="Re-optimize multipliers via L-BFGS-B before certifying (requires SciPy).")
    args = parser.parse_args()

    if args.cross_check or args.solve:
        from scipy.optimize import minimize

        RA, TA, WA = _build_grid_A()
        RB, TB, WB = _build_grid_B()

    t_start = perf_counter()
    header = (
        f"{'(n1,n2)':<8} {'rho0':>5} {'q_GD':>10} {'D_F^lo':>10} "
        f"{'Oracle%':>8} {'CertMax%':>10} {'Achieved%':>10} {'ShareLo%':>9} {'Cells':>8}"
    )
    if args.cross_check:
        header += f" {'FloatMax%':>10} {'|A-B|':>10}"
    print(header)
    print("-" * len(header))

    for cfg in BENCHMARKS:
        n1, n2 = cfg["n1"], cfg["n2"]
        a, b = (n1 - 1) // 2, (n2 - 1) // 2
        rho0_F = F(cfg["rho0"])
        F_list = [F(s) for s in cfg["F"]]
        lam_list = [F(s) for s in cfg["lam"]]

        if args.solve:
            rhos_f = np.array([float(rho0_F)] + [float(x) for x in F_list], dtype=np.float64)
            q_all_f = np.array(
                [0.5 * float((baseline(a, b, enclose(r), 24) - enclose(r).positive_product(1 - enclose(r))).lo
                             + (baseline(a, b, enclose(r), 24) - enclose(r).positive_product(1 - enclose(r))).hi)
                 for r in [rho0_F] + F_list],
                dtype=np.float64,
            )
            PA = _tilted_densities_float(a, b, list(rhos_f), RA, TA)
            res = minimize(
                lambda x: (-_eval_dual_float(x, rhos_f, PA, WA, q_all_f[1:])[0],
                           -_eval_dual_float(x, rhos_f, PA, WA, q_all_f[1:])[1]),
                x0=np.ones(len(F_list)),
                jac=True,
                method="L-BFGS-B",
                bounds=[(0.0, None)] * len(F_list),
                options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 500},
            )
            lam_list = [F(f"{max(0.0, float(v)):.4f}") for v in res.x]

        target_gap = 2e-8 if rho0_F >= F("0.99") else 1e-7
        res_cert = certify_dual_bound(n1, n2, rho0_F, F_list, lam_list, target_gap=target_gap, max_cells=args.max_cells)

        # Conservative lower bound on achieved share of optimal gain: achieved_lo / dual_max_hi
        share_lo_pct = float((I(100.0) * I(cfg["achieved_lo_pct"]) * I(res_cert["dual_max_hi_pct"]).reciprocal()).lo)

        # Conservative rounding: floor lower bounds (D_F^lo, ShareLo%), ceil upper bound (CertMax%)
        d_lo_6dp = math.floor(res_cert["D_lo"] * 1e6) / 1e6
        ceil_3dp = math.ceil(res_cert["dual_max_hi_pct"] * 1000.0) / 1000.0
        share_lo_1dp = math.floor(share_lo_pct * 10.0) / 10.0
        require(d_lo_6dp <= res_cert["D_lo"], "D_lo rounding violated lower-bound direction")
        require(res_cert["dual_max_hi_pct"] <= ceil_3dp, "CertMax% rounding violated upper-bound direction")
        require(share_lo_1dp <= share_lo_pct, "ShareLo% rounding violated lower-bound direction")
        line = (
            f"({n1},{n2}){'':<{4 - len(str(n1)) - len(str(n2))}} "
            f"{float(rho0_F):5.2f} {res_cert['q0_mid']:10.6f} {d_lo_6dp:10.6f} "
            f"{res_cert['oracle_pct']:7.2f}% <={ceil_3dp:7.3f}% {cfg['achieved_pct']:9.3f}% "
            f">={share_lo_1dp:6.1f}% {res_cert['cells']:8d}"
        )

        if args.cross_check:
            rhos_f = np.array([float(rho0_F)] + [float(x) for x in F_list], dtype=np.float64)
            q_all_f = np.array(
                [0.5 * float((baseline(a, b, enclose(r), 24) - enclose(r).positive_product(1 - enclose(r))).lo
                             + (baseline(a, b, enclose(r), 24) - enclose(r).positive_product(1 - enclose(r))).hi)
                 for r in [rho0_F] + F_list],
                dtype=np.float64,
            )
            PA = _tilted_densities_float(a, b, list(rhos_f), RA, TA)
            PB = _tilted_densities_float(a, b, list(rhos_f), RB, TB)
            lam_f = np.array([float(x) for x in lam_list], dtype=np.float64)
            dA, _ = _eval_dual_float(lam_f, rhos_f, PA, WA, q_all_f[1:])
            dB, _ = _eval_dual_float(lam_f, rhos_f, PB, WB, q_all_f[1:])
            diff = abs(dA - dB)
            require(diff < 1e-12 and res_cert["D_lo"] <= dA, "cross-check failed against float quadrature")
            rho0_f = float(rho0_F)
            float_max = 100.0 * (q_all_f[0] - dA) / (rho0_f * (1.0 - rho0_f) + q_all_f[0])
            require(float_max <= res_cert["dual_max_hi_pct"], "certified ceiling below float estimate")
            line += f" {float_max:9.4f}% {diff:10.2e}"

        print(line, flush=True)

    print(f"Certified all {len(BENCHMARKS)} dual ceilings in {perf_counter() - t_start:.2f}s.")


if __name__ == "__main__":
    main()
