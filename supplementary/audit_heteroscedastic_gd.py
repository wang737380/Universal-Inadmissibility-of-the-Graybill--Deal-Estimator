"""Replay uniform relative-MSE bounds and compute pointwise reference risks."""

import argparse
from fractions import Fraction
from math import isqrt

import numpy as np

from certify import I, format_upper, lower, require, sum_upper
from heteroscedastic_gd import DISCREPANCY_SQUARED, MINIMUM_WEIGHT, STANDARD_ERROR_MULTIPLE, WEIGHT_ODDS


LOG_UPPER = Fraction(7, 2)
CDF_CONSTANT = Fraction(4, 15)


def coefficients(min_ratio):
    """Fractions in the rigorous reduction bound, normalized by max reference v."""
    root = isqrt(min_ratio)
    require(DISCREPANCY_SQUARED == 64 and root**2 == min_ratio and min_ratio >= 7,
            "variance-ratio threshold must be a square integer of at least 7")
    require(MINIMUM_WEIGHT == Fraction(1, 32), "check logarithm bound")
    leading = 1-MINIMUM_WEIGHT
    return (leading, (LOG_UPPER-leading)/min_ratio, 2*LOG_UPPER/min_ratio,
            leading*CDF_CONSTANT*Fraction(8, root)**3)


def general_bound(reference_count, min_ratio=100):
    """Uniform lower bound when the target has n=3 and all reference n are at least 7."""
    require(reference_count >= 2, "at least two reference groups required")
    leading, second, mixed, gate = coefficients(min_ratio)
    moment_ratio = Fraction(4, 3*reference_count)
    return (leading-second*moment_ratio-mixed-gate*moment_ratio)/4


def directed_average(integrand, masses):
    """Enclose beta integrals using exact cell masses and ranges of the integrands."""
    terms = integrand*masses
    lo = [-sum_upper(-row) for row in terms.lo]
    hi = [sum_upper(row) for row in terms.hi]
    return I(lo, hi)


def box_constant(value):
    return I.between(value, value)


def beta_masses(shape, panels):
    if shape == 1:
        return I(np.full((1, panels), 1/panels))
    endpoints = [Fraction(i, panels) for i in range(panels+1)]
    cdf = [10*u**3-15*u**4+6*u**5 for u in endpoints]
    masses = [box_constant(hi-lo) for hi, lo in zip(cdf[1:], cdf)]
    return I([[cell.lo for cell in masses]], [[cell.hi for cell in masses]])


def reference_grid(reference_shape, panels):
    require(panels > 0 and panels & (panels-1) == 0, "grid must be dyadic")
    require(reference_shape in (1, 3), "supported reference shapes are 1 and 3")
    grid = np.arange(panels+1)/panels
    u = I(grid[None, :-1], grid[None, 1:])
    q = I(.5+.5*grid[:-1, None], .5+.5*grid[1:, None])
    # d increases in both u and q on these panels.
    def denominator(u_end, q_end):
        return I(q_end)+(1-I(q_end))*I(u_end)

    d = I(denominator(u.lo, q.lo).lo, denominator(u.hi, q.hi).hi)
    b = q.positive_product(.25-(u-.5).square()).positive_product(d.reciprocal())
    V = (q+q.square()*(2*u-1).square()*d.square().reciprocal())*(1+q).reciprocal()
    return b, V, beta_masses(reference_shape, panels)


def certify_three(reference_shape, panels=512, *, min_ratio=100):
    """Certify the original gain for all 0.5 <= min(v2,v3)/max(v2,v3) <= 1."""
    b, V, masses = reference_grid(reference_shape, panels)
    a = reference_shape
    eb = 2*directed_average(b, masses)
    ev = directed_average(V, masses)
    s2 = box_constant(4+Fraction(2, a))
    s3 = box_constant(2*(2+Fraction(1, a))*(2+Fraction(2, a)))
    eb2 = s2*directed_average(b.square(), masses)
    ebv = 2*directed_average(V*b, masses)
    eb5h = (s2*s3).sqrt()*directed_average(b.square()*b.sqrt(), masses)
    first, second, mixed, gate = map(box_constant, coefficients(min_ratio))
    improvement = first*eb-second*eb2-mixed*ebv-gate*eb5h
    require(np.all(improvement.lo > 0), "uniform bound is inconclusive")
    return float(np.min((100*improvement*(eb+ev).reciprocal()).lo))


def log_upper(values):
    """Return binary64 upper bounds for log(values), using a bounded series."""
    def unit_interval_log(argument):
        x = I(argument)
        z = (x-1)*(x+1).reciprocal()
        z2 = z.square()
        power, partial = z, I(0)
        for degree in range(1, 32, 2):
            partial += power*I(degree).reciprocal()
            power *= z2
        remainder = power*I(33).reciprocal()*(1-z2).reciprocal()
        return (2*(partial+remainder)).hi

    require(np.all(np.isfinite(values) & (values >= 1)), "log argument outside the certified range")
    mantissa, exponent = np.frexp(values)
    return (I(unit_interval_log(2*mantissa))+I(exponent-1)*I(unit_interval_log(2))).hi


def simplified_log_penalty(weight, sum_without_b, min_ratio):
    """Upper-bound E[(B^2+2BV) log(1+K/B)] on a parameter panel."""
    h = STANDARD_ERROR_MULTIPLE**2
    K = box_constant(Fraction(64*(min_ratio+1), 25*h))
    weight, sum_without_b = I(weight.hi), I(sum_without_b.hi)
    argument = 1+K*sum_without_b*weight.reciprocal()
    return weight*I(log_upper(argument.hi))


def certify_simple_three(reference_shape, panels=1024, *, min_ratio=100):
    """Certify the four-SE rule for all 0.5 <= min(v2,v3)/max(v2,v3) <= 1."""
    b, V, masses = reference_grid(reference_shape, panels)
    a = reference_shape
    eb = 2*directed_average(b, masses)
    ev = directed_average(V, masses)
    eb2 = box_constant(4+Fraction(2, a))*directed_average(b.square(), masses)
    s3 = box_constant(2*(2+Fraction(1, a))*(2+Fraction(2, a)))
    eb3 = s3*directed_average(b.positive_power(3), masses)
    ebv = 2*directed_average(V*b, masses)
    h = STANDARD_ERROR_MULTIPLE**2
    log_penalty = simplified_log_penalty(eb2+2*ebv, eb+2*ev, min_ratio)
    improvement = (eb-box_constant(Fraction(h-1, min_ratio))*eb2
                   -box_constant(Fraction(h, min_ratio**2))*eb3
                   -box_constant(Fraction(1, min_ratio))*log_penalty)
    require(np.all(improvement.lo > 0), "uniform bound is inconclusive")
    return float(np.min((100*improvement*(eb+ev).reciprocal()).lo))


def simple_general_bound(reference_count, min_ratio=100):
    """Uniform lower bound for a target of size 3 and all reference n >= 7."""
    require(reference_count >= 2, "at least two reference groups required")
    h = STANDARD_ERROR_MULTIPLE**2
    moment_ratio = Fraction(4, 3*reference_count)
    eb2 = box_constant(moment_ratio)
    eb3 = box_constant(moment_ratio*Fraction(5, 3*reference_count))
    log_penalty = simplified_log_penalty(eb2+2, I(7), min_ratio)
    numerator = (1-box_constant(Fraction(h-1, min_ratio))*eb2
                 -box_constant(Fraction(h, min_ratio**2))*eb3
                 -box_constant(Fraction(1, min_ratio))*log_penalty)
    return float((numerator*.25).lo)


def reference_quadrature(reference_variances, reference_shape, order):
    from scipy.special import roots_genlaguerre, roots_jacobi

    v2, v3 = reference_variances
    a = reference_shape
    u, direction_weights = roots_jacobi(order, a-1, a-1)
    u = (u+1)/2
    radial, radial_weights = roots_genlaguerre(order, 2*a-1)
    total = radial/a
    weights = (direction_weights/direction_weights.sum())[:, None]*(radial_weights/radial_weights.sum())
    d = v2*u+v3*(1-u)
    b = v2*v3*u*(1-u)/d
    B = b[:, None]*total
    V = (v2*v3*(v3*(1-u)**2+v2*u**2)/d**2)[:, None]
    return B, V, weights


def conditional_gd(B, V, M):
    from scipy.special import exp1

    scale = B/M
    require(np.max(scale) < 650, "point quadrature exponential range exceeded")
    mean_r = scale*np.exp(scale)*exp1(scale)
    mean_r2 = scale*(1-mean_r)
    return V*(1-2*mean_r+mean_r2)+M*mean_r2


def point_risks(target_variance, reference_variances, reference_shape, order):
    """Deterministic quadrature of exact conditional risks at one configuration."""
    from scipy.special import exp1, gammaincc

    M = target_variance
    B, V, weights = reference_quadrature(reference_variances, reference_shape, order)
    tau = M+V
    rho = V/tau
    scale = B/M
    baseline = conditional_gd(B, V, M)
    K = float(WEIGHT_ODDS)
    integral_r = np.exp(scale)*(exp1(scale)-exp1((1+K)*scale))
    integral_r2 = 1-float(MINIMUM_WEIGHT)*np.exp(-K*scale)-scale*integral_r
    gate = gammaincc(1.5, DISCREPANCY_SQUARED*B/(2*tau))
    gain = tau*scale*gate*(integral_r2-2*rho*integral_r)
    rgd, reduction = np.sum(weights*baseline), np.sum(weights*gain)
    v2, v3 = reference_variances
    oracle = 1/(1/M+1/v2+1/v3)
    return rgd, rgd-reduction, 100*reduction/rgd, 100*reduction/(rgd-oracle)


def simple_point_risks(target_variance, reference_variances, reference_shape, order):
    """Quadrature of the four-SE rule's conditional risk difference."""
    from scipy.special import gammaincc, roots_legendre

    M = target_variance
    B, V, weights = reference_quadrature(reference_variances, reference_shape, order)
    tau = M+V
    rho = V/tau
    baseline = np.sum(weights*conditional_gd(B, V, M))
    nodes, gauss_weights = roots_legendre(order//2)
    edges = np.r_[0, 2.0**np.arange(-20, 1, 3), 1]
    reduction = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        r = (lo+hi)/2+(hi-lo)/2*nodes
        exponent = -(B/M)[:, :, None]*(1/r-1)
        cutoff = (STANDARD_ERROR_MULTIPLE**2*B/(2*tau))[:, :, None]/r
        integrand = (1-2*rho[:, :, None]/r)*np.exp(exponent)*gammaincc(1.5, cutoff)
        integral = (hi-lo)/2*(integrand @ gauss_weights)
        reduction += np.sum(weights*(tau*B/M)*integral)
    v2, v3 = reference_variances
    oracle = 1/(1/M+1/v2+1/v3)
    return baseline, baseline-reduction, 100*reduction/baseline, 100*reduction/(baseline-oracle)


def format_lower(value):
    return format_upper(-value).removeprefix("-")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", action="store_true", help="also evaluate pointwise MSE (SciPy)")
    parser.add_argument("--simple", action="store_true", help="use the single four-standard-error rule")
    args = parser.parse_args()
    general = simple_general_bound if args.simple else general_bound
    three = certify_simple_three if args.simple else certify_three
    evaluate = simple_point_risks if args.simple else point_risks
    point_tolerance = (1e-6, 1e-6, 1e-4, 5e-4) if args.simple else 1e-6
    for min_ratio in (49, 100):
        bound = general(2, min_ratio)
        print(f"Variance ratio at least {min_ratio}, all supported reference counts, "
              f"certified relative reduction > {format_lower(lower(float(100*bound)))} %")
        for a in (1, 3):
            gain = three(a, min_ratio=min_ratio)
            print(f"(3,{2*a+1},{2*a+1}), certified relative reduction > {format_lower(gain)} %")
    if not args.points:
        return
    for a in (1, 3):
        print(f"Sample sizes (3,{2*a+1},{2*a+1})")
        print("true mean variances, GD MSE, corrected MSE, reduction (%), oracle-gap share (%)")
        cases = ((1, 1, 1), (7, 1, 1), (49, 1, 1), (100, 1, 1), (100, 1, .5),
                 (250, 1, 1), (999, 1, 1), (999, 1, .5))
        for M, v2, v3 in cases:
            result = evaluate(M, (v2, v3), a, 64)
            replay = evaluate(M, (v2, v3), a, 128)
            require(np.allclose(result, replay, rtol=2e-5, atol=point_tolerance),
                    "quadrature order-disagreement")
            print((M, v2, v3), *(f"{value:.8f}" for value in replay))


if __name__ == "__main__":
    main()
