"""GD with a data-dependent reduction of one prespecified group's weight."""

from fractions import Fraction
import math
from numbers import Integral


MINIMUM_WEIGHT = Fraction(1, 32)
DISCREPANCY_SQUARED = 64
WEIGHT_ODDS = 1/MINIMUM_WEIGHT-1
STANDARD_ERROR_MULTIPLE = 4


def estimate(means, sample_variances, sample_sizes, *, target_group=0):
    """Combine at least three groups, guarding one group chosen before seeing the data.

    Variances use the n-1 divisor. The proved gains apply with three observations
    in the target group, using true sample-mean variances in the ratio conditions.
    """
    return _estimate(means, sample_variances, sample_sizes, target_group, simple=False)


def estimate_simple(means, sample_variances, sample_sizes, *, target_group=0):
    """Use reference-only GD when the target mean is at least four plug-in SEs away."""
    return _estimate(means, sample_variances, sample_sizes, target_group, simple=True)


def _estimate(means, sample_variances, sample_sizes, target_group, *, simple):
    means = tuple(means)
    variances = tuple(sample_variances)
    sizes = tuple(sample_sizes)
    count = len(means)
    if count < 3 or len(variances) != count or len(sizes) != count:
        raise ValueError("provide means, variances, and sample sizes for at least three groups")
    if not isinstance(target_group, Integral) or not 0 <= target_group < count:
        raise ValueError("target_group must be a valid group index")
    if any(not isinstance(n, Integral) or n < 2 for n in sizes):
        raise ValueError("each sample size must be an integer of at least 2")
    if not all(math.isfinite(x) for x in (*means, *variances)) or min(variances) < 0:
        raise ValueError("means and variances must be finite and variances nonnegative")

    means = tuple(map(Fraction, means))
    y = tuple(Fraction(s2)/int(n) for s2, n in zip(variances, sizes))
    zeros = [mean for mean, variance in zip(means, y) if variance == 0]
    if zeros:
        return float(sum(zeros)/len(zeros))

    references = [i for i in range(count) if i != target_group]
    B = 1/sum(1/y[i] for i in references)
    A = B*sum(means[i]/y[i] for i in references)
    D = means[target_group]-A
    variance_of_difference = B+y[target_group]
    if simple:
        exclude = D*D >= STANDARD_ERROR_MULTIPLE**2*variance_of_difference
    else:
        exclude = y[target_group] <= WEIGHT_ODDS*B and D*D >= DISCREPANCY_SQUARED*B
    if exclude:
        return float(A)
    r = B/variance_of_difference
    return float(A+r*D)
