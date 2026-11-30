"""Certified pointwise MSE reductions and uniform-interval gain verification."""

import argparse
import csv
from decimal import Context, Decimal, ROUND_FLOOR
from fractions import Fraction as F
from math import factorial
from pathlib import Path

import numpy as np

from certify import I, analytic_bounds, gauss_intervals, gauss_risk, read_rule, require, sum_upper, upper


GRID = [F(1, 20), F(1, 10), F(1, 4), F(1, 2), F(3, 4), F(9, 10), F(19, 20)]


def format_strict_lower(x, floor_target, sig=8):
    exact = Decimal.from_float(float(x))
    ctx = Context(prec=sig, rounding=ROUND_FLOOR)
    rounded = ctx.create_decimal(exact)
    if rounded >= exact:
        rounded = ctx.next_minus(rounded)
    text = f"{rounded:.{sig}g}"
    if Decimal(text) >= exact:
        text = str(rounded)
    require(Decimal(text) < exact and F(text) >= F(floor_target),
            "conservative lower-bound formatting failed")
    return text


def enclose(x):
    return I.between(x, x)


def positive_fraction(a, b):
    return enclose(F(a, b))


def baseline(a, b, rho, order):
    x, w = gauss_intervals(order)
    # Split both tails geometrically to control the positive affine denominator.
    dyadic = [0] + [2**(-j) for j in range(18, 0, -1)]
    left = [l + (r - l) * j / 8 for l, r in zip(dyadic, dyadic[1:]) for j in range(8)]
    axis = np.asarray(left + [0.5] + [1 - l for l in left[::-1]])[:, None]
    ul, ur = I(axis[:-1]), I(axis[1:])
    u = (ul + ur + (ur - ul) * x) * 0.5
    c1, c2 = rho * positive_fraction(1, a), (1 - rho) * positive_fraction(1, b)
    density_factor = positive_fraction(factorial(a + b - 1), factorial(a - 1) * factorial(b - 1))

    def scale(v):
        return c1 * v + c2 * (1 - v)

    def numer(v):
        return c1 * v - rho * scale(v)

    density = u.positive_power(a - 1).positive_product((1 - u).positive_power(b - 1)).positive_product(density_factor)
    evaluation = density * w * (ur - ul) * 0.5 * numer(u).square() * scale(u).square().reciprocal()
    gauss = I(-sum_upper(-evaluation.lo), sum_upper(evaluation.hi))
    cl, cr = scale(ul), scale(ur)
    center = (cl + cr) * 0.5
    radius = (cl - cr).absmax() * (cl + cr).reciprocal()
    radius = I(np.maximum(0, radius.lo), radius.hi)
    m = 2 * order - 1 - a - b
    # The first omitted coefficient for (1+x)^(-2) is m+2.
    ratio = positive_fraction(m + 3, m + 2)
    e = (m + 2) * radius.positive_power(m + 1) * center.square().reciprocal() * (1 - ratio * radius).reciprocal()
    nmax = I(np.maximum(numer(ul).absmax().hi, numer(ur).absmax().hi))
    cap = (2 * e * nmax.square()).hi.max()
    return rho * (1 - rho) + gauss + I(-cap, cap)


def normalization(a, b, rho):
    const = F(2**(a + b) * a**a * b**b, factorial(a - 1) * factorial(b - 1))
    for j in range(a + b):
        const *= F(2 * j + 3, 2)
    return (enclose(const) * rho.positive_power(b + 1) * rho.sqrt()
            * (1 - rho).positive_power(a + 1) * (1 - rho).sqrt())


def midpoint(x):
    return (float(x.lo) + float(x.hi)) / 2


def rows(paths, order, extra):
    for path in paths:
        a, b, h, rectangles = read_rule(path)
        gauss = gauss_risk(a, b, rectangles, h, order)
        tail, _ = analytic_bounds(a, b, rectangles, h, order)
        additional = extra if (a, b) == (1, 3) else []
        for z in sorted(set(GRID + [F(2 * b + 1, 2 * a + 2 * b + 2)] + additional)):
            rho = enclose(z)
            err = tail(rho)
            gap = (gauss(rho, two_sided=True) + I(-err, err)) * normalization(a, b, rho)
            gd = baseline(a, b, rho, order)
            new = gd + gap
            reduction = -100 * gap * gd.reciprocal()
            require(bool(0 < reduction.lo <= reduction.hi), "nonpositive certified MSE reduction")
            require(bool(reduction.hi - reduction.lo < 2e-6), "enclosure width exceeded 2e-6 percentage points")
            oracle = rho * (1 - rho)
            available = 100 * (1 - oracle * gd.reciprocal())
            fraction = 100 * (-gap) * (gd - oracle).reciprocal()
            yield [2 * a + 1, 2 * b + 1, f"{float(z):.6g}", midpoint(gd), midpoint(new),
                   midpoint(oracle), midpoint(reduction), float(reduction.lo), float(reduction.hi),
                   midpoint(available), midpoint(fraction)]


def certify_large_gain(path, order, rho_low, rho_high, percent_frac):
    """Uniform lower bound using the elementary R_GD/tau upper bound for a=1."""
    percent = float(percent_frac)
    a, b, x, rect = read_rule(path)
    require(a == 1, "elementary R_GD/tau upper bound requires n1 = 3 (a = 1)")
    scale = 2**20
    lo = float((rho_low * scale).__floor__() / scale)
    hi = float((rho_high * scale).__ceil__() / scale)
    require(0 < lo < hi < 1, "expanded rho interval must lie strictly inside (0, 1)")
    gauss = gauss_risk(a, b, rect, x, order)
    quadrature, curvature = analytic_bounds(a, b, rect, x, order)
    endpoint_bounds = {}
    interval_count = 0
    min_gain = np.inf

    def endpoint(rho):
        if rho not in endpoint_bounds:
            endpoint_bounds[rho] = upper(gauss(rho) + quadrature(rho))
        return endpoint_bounds[rho]

    def split(l, u, depth):
        nonlocal interval_count, min_gain
        cap = (I(max(endpoint(l), endpoint(u)))
               + I(curvature(l, u)) * (I(u) - l).square() * 0.125).hi
        theta = I(l)
        gd_bound = (1 - theta) * (1 + theta.reciprocal())
        lam_lower = min(normalization(a, b, I(l)).lo, normalization(a, b, I(u)).lo)
        gain = (-100 * I(cap) * I(lam_lower) * I(gd_bound.hi).reciprocal()).lo
        if gain > percent:
            interval_count += 1
            min_gain = min(min_gain, gain)
            return
        if depth == 25:
            raise RuntimeError(f"gain unresolved on {(l, u)} at {gain}")
        m = (l + u) / 2
        split(l, m, depth + 1)
        split(m, u, depth + 1)

    split(lo, hi, 0)
    gain_str = format_strict_lower(min_gain, percent_frac, sig=8)
    print(f"rho in [{rho_low},{rho_high}]: certified reduction > {gain_str}% "
          f"using {interval_count} subintervals")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rules", nargs="+")
    p.add_argument("--order", type=int, default=24)
    p.add_argument("--output", default="risk.csv")
    p.add_argument("--extra", nargs="*", type=F, default=[])
    p.add_argument("--uniform-gain", nargs=3, type=F, metavar=("RHO_LOW", "RHO_HIGH", "PERCENT"))
    args = p.parse_args()
    if args.uniform_gain:
        require(len(args.rules) == 1, "--uniform-gain expects exactly one rule file")
        lo, hi, percent_frac = args.uniform_gain
        certify_large_gain(args.rules[0], args.order, lo, hi, percent_frac)
    else:
        with Path(args.output).open("w", encoding="utf-8", newline="") as file:
            csv_out = csv.writer(file)
            csv_out.writerow(["n1", "n2", "rho", "GD_MSE_over_tau", "modified_MSE_over_tau", "oracle_MSE_over_tau",
                              "reduction_pct", "certified_lower_pct", "certified_upper_pct",
                              "oracle_max_reduction_pct", "fraction_of_oracle_gap_removed_pct"])
            csv_out.writerows(rows(args.rules, args.order, args.extra))
