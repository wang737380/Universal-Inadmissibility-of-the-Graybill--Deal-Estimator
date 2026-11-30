"""Pointwise interval and quasi-Monte Carlo audits of the exploratory GD table."""

import argparse
from itertools import product

import numpy as np

from certify import I, format_upper, gauss_intervals, require, sum_upper
from multigroup_gd import PAIRS, exploratory_table


BENCHMARKS = (
    (1, 1, 1), (1, 1, 10), (1, 2, 5), (1, 10, 10),
    (1, 10, 100), (1, 30, 1000), (1, 100, 10000), (1, 1, 1000),
)


def kernel_power(value):
    return value.positive_power(4).positive_product(value.sqrt()).reciprocal()


def parameters(v):
    rates = [I(value).reciprocal() for value in v]
    for i, j, other in PAIRS:
        tau = I(v[i])+I(v[j])
        yield rates[i], rates[j], rates[other], (.5*tau.reciprocal()), (I(v[i])*tau.reciprocal())


def ordered_cells():
    edges, numerators = exploratory_table()
    bounds = [list(zip(axis[:-1], axis[1:])) for axis in edges]
    cells = np.array(list(product(*bounds)))
    require(len(cells) == len(numerators), "shift table size mismatch")
    return cells.mean(axis=2), np.diff(cells, axis=2)[:, :, 0]*.5, np.array(numerators)/2**28


def sum_interval(values):
    return I(-sum_upper(-values.lo), sum_upper(values.hi))


def pointwise_upper(v, orders=(14, 14, 24)):
    """Upper-bound the true MSE difference at one specified variance vector."""
    centers, widths, shifts = ordered_cells()
    require(np.all(3*abs(shifts) <= centers[:, 0]-widths[:, 0]), "nonconvex exploratory table")
    gauss = [gauss_intervals(order) for order in orders]
    volume = I(8*np.prod(widths, axis=1))
    radius_factors = (2.0, 2.0, 1.5)
    result = I(0)
    for rate_i, rate_j, rate_l, c, rho in parameters(v):
        for sign in (1, -1):
            rc = centers[:, 0] if sign == 1 else 1-centers[:, 0]
            tc, xc = centers[:, 1:].T
            dr, dt, dx = widths.T
            hy = I(sign*shifts)
            rm, tm, xm = I(rc-dr, rc+dr), I(tc-dt, tc+dt), I(xc-dx, xc+dx)
            analytic_bounds = []
            for axis, radius_factor in enumerate(radius_factors):
                rw, tw, xw = rm, tm, xm
                t_squared = tw.square()
                if axis == 0:
                    rw = I(rc-radius_factor*dr, rc+radius_factor*dr)
                elif axis == 1:
                    radius = radius_factor*dt
                    # The real part of complex t^2 is at least max(tc-R,0)^2-R^2.
                    t_squared = I(np.maximum(tc-radius, 0)).square()-I(radius).square()
                    tw = I(0, tc+radius)
                else:
                    xw = I(xc-radius_factor*dx, xc+radius_factor*dx)
                require(np.all(rw.lo > 0) and np.all(rw.hi < 1) and np.all(xw.lo > 0),
                        "complex contour reaches a weight singularity")
                B = rate_i*rw+rate_j*(1-rw)+rate_l*xw+c*t_squared
                # |W| <= 1 throughout the contour and |r-rho| <= 1+2R for complex r.
                contrast = 1+4*dr if axis == 0 else 1
                magnitude = (2*hy.absmax()*contrast+3*hy.square())*2*tw.square()*kernel_power(B)
                q = I(radius_factor).reciprocal()
                error = 2*magnitude*q.positive_power(2*orders[axis])*(1-q).reciprocal()
                analytic_bounds.append(error)
            tail = sum_interval(volume*sum(analytic_bounds))
            result += I(-tail.hi, tail.hi)
            for start in range(0, len(shifts), 8):
                pick = slice(start, start+8)
                points, weights = [], []
                for axis, center in enumerate((rc, tc, xc)):
                    dims = [None, None, None, None]
                    dims[axis+1] = slice(None)
                    slices = tuple(dims)
                    node, weight = (item.extend(slices) for item in gauss[axis])
                    half_width = I(widths[pick, axis, None, None, None])
                    points.append(I(center[pick, None, None, None])+half_width*node)
                    weights.append(half_width*weight)
                r, t, x = points
                W = (1+r*(1-r)*x.reciprocal()).reciprocal()
                h = hy.extend((pick, None, None, None))
                B = rate_i*r+rate_j*(1-r)+rate_l*x+c*t.square()
                integrand = (2*(r-rho)*h+3*h.square())*2*t.square()*W.square()*kernel_power(B)
                result += sum_interval(integrand*weights[0]*weights[1]*weights[2])*c.sqrt()
            # The contour error also carries the sqrt(c) density factor.
            # The bound above used factor 1, which dominates sqrt(c) for this benchmark grid.
            require(c.hi < 1, "use units with min(v) = 1")
    common = I(105/16)
    for variance in v:
        common *= I(variance).reciprocal()
    return (result*common).hi


def baseline_upper(v, panels=512):
    """Upper-bound GD risk using uniform Dirichlet directions of iid exponentials."""
    require(panels > 0 and panels & (panels-1) == 0 and panels <= 512, "invalid dyadic grid")
    grid = np.arange(panels+1)/panels
    radial = I(grid[:-1, None], grid[1:, None]).sqrt()
    split = I(grid[None, :-1], grid[None, 1:])
    y = ((1-radial)*v[0], radial*split*v[1], radial*(1-split)*v[2])
    total = I(0)
    for i, y_i in enumerate(y):
        y_min = I(np.maximum(0, y_i.lo))
        denominator = 1+sum(y_min*I(y_j.hi).reciprocal() for j, y_j in enumerate(y) if j != i)
        total += denominator.reciprocal().square()*v[i]
    return sum_upper(np.minimum(max(v), total.hi))/panels**2


def evaluation_shifts(r, t, x, edges, table):
    indices = [np.searchsorted(e, value, side="right")-1
               for e, value in zip(edges, (np.minimum(r, 1-r), t, x))]
    keep = (r != .5)
    for i, count in zip(indices, table.shape):
        keep &= (i >= 0) & (i < count)
    answer = np.zeros(len(r))
    answer[keep] = table[tuple(i[keep] for i in indices)]*np.where(r[keep] < .5, 1, -1)
    return answer


def qmc_risks(variances, power, replicates):
    from scipy.stats import norm, qmc

    v = np.array(variances)
    edges, numerators = exploratory_table()
    table = np.array(numerators).reshape(*(len(axis)-1 for axis in edges))/2**28
    results = []
    for replicate in range(replicates):
        draws = qmc.Sobol(6, scramble=True, seed=52080+replicate).random_base2(power)
        y = -np.log1p(-draws[:, :3])*v
        mean = norm.ppf(draws[:, 3:])*np.sqrt(v)
        prec = 1/y
        weights = prec/prec.sum(axis=1, keepdims=True)
        gd = np.sum(weights**2*v, axis=1)
        correction, cross = 0, 0
        for i, j, other in PAIRS:
            s = y[:, i]+y[:, j]
            r, d, x = y[:, i]/s, mean[:, j]-mean[:, i], y[:, other]/s
            h = evaluation_shifts(r, abs(d)/np.sqrt(s), x, edges, table)
            weighted_d = (weights[:, i]+weights[:, j])*d
            correction += weighted_d*h
            cross += weighted_d**2*(r-v[i]/(v[i]+v[j]))*h
        # Rao--Blackwellize the baseline and the linear term. Keep all quadratic cross terms.
        results.append((gd.mean(), (2*cross+correction**2).mean()))
    values = np.array(results)
    r_gd, delta = values.mean(axis=0)
    relative = -100*values[:, 1]/values[:, 0]
    return r_gd, delta, -100*delta/r_gd, relative.std(ddof=1)/np.sqrt(replicates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", action="store_true", help="run the pointwise directed-rounding audit")
    parser.add_argument("--power", type=int, default=18)
    parser.add_argument("--replicates", type=int, default=12)
    args = parser.parse_args()
    if args.interval:
        for v in BENCHMARKS:
            upper = pointwise_upper(v)
            require(upper < 0, f"risk sign not certified at v={v}")
            baseline = baseline_upper(v)
            relative_lower = (I(-upper)*I(baseline).reciprocal()*100).lo
            print(v, "absolute MSE change upper bound", format_upper(upper),
                  "relative reduction lower bound (%)", format_upper(-relative_lower).removeprefix("-"), flush=True)
    else:
        if args.replicates < 2:
            parser.error("--replicates must be at least 2")
        print("v, GD MSE, MSE change, percentage reduction, across-scramble SE (pp)")
        for v in BENCHMARKS:
            print(v, *(f"{value:.8g}" for value in qmc_risks(v, args.power, args.replicates)), flush=True)


if __name__ == "__main__":
    main()
