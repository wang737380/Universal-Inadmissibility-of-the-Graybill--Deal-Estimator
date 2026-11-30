"""Evaluate the certified GD modification from six sufficient statistics."""

from bisect import bisect_right
from fractions import Fraction
from functools import lru_cache
import json
import math
from pathlib import Path


RULES = {
    (3, 3): "rule_1_1_center.json",
    (3, 7): "rule_1_3_broad.json",
    (11, 11): "rule_5_5_center.json",
}


@lru_cache
def _rule(sample_sizes):
    path = Path(__file__).with_name(RULES[sample_sizes])
    data = json.loads(path.read_text(encoding="utf-8"))
    r_breaks = tuple(Fraction(j, 512) for j in data["r_breaks_over_512"])
    q_breaks = tuple(Fraction(k * k, 1024) for k in data["t_breaks_over_32"])
    shifts = tuple(tuple(Fraction(x, 1 << 22) for x in row) for row in data["h_over_2pow22"])
    return r_breaks, q_breaks, shifts


def estimate(mean1, mean2, variance1, variance2, n1, n2):
    """Return the common-mean estimate using unbiased sample variances."""
    if (n2, n1) in RULES and (n1, n2) not in RULES:
        return estimate(mean2, mean1, variance2, variance1, n2, n1)
    if (n1, n2) not in RULES:
        raise ValueError("certified sample sizes are (3, 3), (3, 7), (7, 3), and (11, 11)")
    if not all(math.isfinite(x) for x in (mean1, mean2, variance1, variance2)):
        raise ValueError("means and sample variances must be finite")
    if min(variance1, variance2) < 0:
        raise ValueError("sample variances must be nonnegative")

    r_breaks, q_breaks, shifts = _rule((n1, n2))
    y1, y2 = Fraction(variance1) / n1, Fraction(variance2) / n2
    total = y1 + y2
    if total == 0:
        return float((Fraction(mean1) + Fraction(mean2)) / 2)

    weight = y1 / total
    diff = Fraction(mean2) - Fraction(mean1)
    q = (diff * diff) / total
    j, k = bisect_right(r_breaks, weight) - 1, bisect_right(q_breaks, q) - 1
    if 0 <= j < len(r_breaks) - 1 and 0 <= k < len(q_breaks) - 1:
        weight += shifts[j][k]
    return float(Fraction(mean1) * (1 - weight) + Fraction(mean2) * weight)
