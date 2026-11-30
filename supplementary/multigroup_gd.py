"""Evaluate the three-group common-mean rules from sufficient statistics."""

from bisect import bisect_right
from fractions import Fraction
from functools import lru_cache
import json
import math
from pathlib import Path


# Columns are r, t, x, and the numerator of the signed mass over 2**22.
ATOMS = (
    (0.09375, 0.3125, 0.125, 628),
    (0.15625, 0.3125, 0.125, 453),
    (0.28125, 0.3125, 0.28125, 368624),
    (0.46875, 0.3125, 0.28125, 813329),
    (0.46875, 0.3125, 9.0, 39491),
    (0.46875, 0.3125, 18.0, 3513),
    (0.46875, 1.0625, 0.28125, -4194304),
    (0.46875, 1.0625, 0.5625, -4046738),
)
HALF_WIDTHS = (2.0**-9, 2.0**-6, 2.0**-6)  # The x half-width is relative to its center.
STEP = 2.0**-33
PAIRS = ((0, 1, 2), (0, 2, 1), (1, 2, 0))


@lru_cache(maxsize=1)
def exploratory_table():
    """Return dyadic breakpoints in (r, t, x) and a flattened table of numerators."""
    path = Path(__file__).with_name("multigroup_3_3_3_exploratory.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    edges = tuple(tuple(data[key]) for key in ("r", "t", "x"))
    return edges, tuple(data["shifts_over_2pow28"])


@lru_cache(maxsize=1)
def _certified_boxes():
    dr, dt, relative_dx = map(Fraction, HALF_WIDTHS)
    boxes = []
    for r, t, x, numerator in ATOMS:
        r, t, x = map(Fraction, (r, t, x))
        dx = x * relative_dx
        volume = 8 * dr * dt * dx
        mass = Fraction(STEP) * Fraction(numerator, 2**22)
        boxes.append((r-dr, r+dr, (t-dt)**2, (t+dt)**2, x-dx, x+dx, mass/volume))
    return tuple(boxes)


@lru_cache(maxsize=1)
def _exploratory_breakpoints():
    edges, numerators = exploratory_table()
    r, t, x = (tuple(map(Fraction, axis)) for axis in edges)
    return (r, tuple(q*q for q in t), x), numerators


def _shift(r, q, x, weight, rule):
    if r == Fraction(1, 2) or q == 0:
        return 0
    sign = 1 if r < Fraction(1, 2) else -1
    r = min(r, 1-r)
    if rule == "certified":
        for rl, rh, ql, qh, xl, xh, mass_per_volume in _certified_boxes():
            if rl <= r < rh and ql <= q < qh and xl <= x < xh:
                return sign * mass_per_volume / (2 * q * weight**2)
        return 0
    (rs, qs, xs), numerators = _exploratory_breakpoints()
    j, k, l = (bisect_right(axis, val) - 1 for axis, val in zip((rs, qs, xs), (r, q, x)))
    if 0 <= j < len(rs)-1 and 0 <= k < len(qs)-1 and 0 <= l < len(xs)-1:
        index = (j*(len(qs)-1)+k)*(len(xs)-1)+l
        return sign * Fraction(numerators[index], 2**28)
    return 0


def estimate(means, sample_variances, *, rule="certified"):
    """Return the (3, 3, 3) estimate from three means and unbiased sample variances."""
    means, variances = tuple(means), tuple(sample_variances)
    if len(means) != 3 or len(variances) != 3:
        raise ValueError("three groups of size 3 are required")
    if rule not in ("certified", "exploratory"):
        raise ValueError("rule must be 'certified' or 'exploratory'")
    if not all(math.isfinite(value) for value in (*means, *variances)) or min(variances) < 0:
        raise ValueError("means must be finite and variances must be finite and nonnegative")
    means, variances = tuple(map(Fraction, means)), tuple(map(Fraction, variances))
    zero_variance = [mean for mean, var in zip(means, variances) if var == 0]
    if zero_variance:
        return float(sum(zero_variance)/len(zero_variance))

    y = tuple(var/3 for var in variances)
    precision = tuple(1/var for var in y)
    total = sum(precision)
    weights = tuple(value/total for value in precision)
    adjusted = list(weights)
    for i, j, other in PAIRS:
        s = y[i]+y[j]
        r, q, x = y[i]/s, (means[j]-means[i])**2/s, y[other]/s
        weight = weights[i]+weights[j]
        move = weight*_shift(r, q, x, weight, rule)
        adjusted[i] -= move
        adjusted[j] += move
    return float(sum(weight*mean for weight, mean in zip(adjusted, means)))
