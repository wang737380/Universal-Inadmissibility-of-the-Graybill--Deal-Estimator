"""Replay the global MSE certificate for the explicit (3, 3, 3) rule.

Interval arithmetic and the exact-input conventions come from certify.py.
The box proof uses second derivatives and contains no numerical quadrature.
"""

import numpy as np

from certify import I, format_upper, require, upper
from multigroup_gd import ATOMS as ATOM_DATA, HALF_WIDTHS, STEP

ATOMS = np.array(ATOM_DATA)


class Jet:
    """Value, first derivatives, and pure second derivatives on an interval box."""

    def __init__(self, value, first=0, second=0):
        self.value, self.first, self.second = (
            item if isinstance(item, I) else I(item) for item in (value, first, second)
        )

    @staticmethod
    def lift(value, axis):
        gradient = np.zeros(5)
        gradient[axis] = 1
        return Jet(value, gradient)

    @staticmethod
    def box(value):
        return value if isinstance(value, Jet) else Jet(value)

    def __add__(self, other):
        q = self.box(other)
        return Jet(self.value+q.value, self.first+q.first, self.second+q.second)

    __radd__=__add__

    def __neg__(self):
        return Jet(-self.value, -self.first, -self.second)

    def __sub__(self, other):
        return self + (-self.box(other))

    def __rsub__(self, other):
        return self.box(other) + (-self)

    def __mul__(self, other):
        q = self.box(other)
        a, b = self.value.extend((..., None)), q.value.extend((..., None))
        return Jet(self.value*q.value, self.first*b+q.first*a,
                   self.second*b+2*self.first*q.first+q.second*a)

    __rmul__=__mul__

    def square(self):
        a = self.value.extend((..., None))
        return Jet(self.value.square(), 2*a*self.first, 2*(a*self.second+self.first.square()))

    def reciprocal(self):
        value = self.value.reciprocal()
        h = value.extend((..., None))
        return Jet(value, -h.square()*self.first,
                   h.square()*(2*h*self.first.square()-self.second))

    def sqrt(self):
        value = self.value.sqrt()
        h = value.extend((..., None)).reciprocal()
        return Jet(value, .5*h*self.first, .5*h*(self.second-.5*h.square()*self.first.square()))


def expression(u, z, r, t, x, twice_mass, quadratic_factor):
    """Sum over the three pairs and both reflections of one atom."""
    z2 = z.square()
    rate3 = u*z2
    d1, d2, d3 = (1+u).reciprocal(), (1+rate3).reciprocal(), (1+z2).reciprocal()
    pairs = (
        (1, u, rate3, u*d1*.5, u*d1, (d1*.5).sqrt()),
        (1, rate3, u, rate3*d2*.5, rate3*d2, z*(d2*.5).sqrt()),
        (u, rate3, 1, rate3*d3*.5, z2*d3, z*(d3*.5).sqrt()),
    )
    weight_inverse = 1+r*(1-r)*x.reciprocal()
    penalty = weight_inverse.square()*t.square().reciprocal()*quadratic_factor
    result = 0
    for rate_i, rate_j, rate_other, c, rho, gamma in pairs:
        for rr, shift in ((r, twice_mass), (1-r, -twice_mass)):
            B = rate_i*rr+rate_j*(1-rr)+rate_other*x+c*t.square()
            inverse_power = (B.square().square()*B.sqrt()).reciprocal()
            result += gamma*((rr-rho)*shift+penalty)*inverse_power
    return result


def enclosure(lo, hi):
    """Enclose averaged risk above each closed parameter panel."""
    r, t, x, numerator = ATOMS.T
    dr, dt, relative_dx = HALF_WIDTHS
    width = np.array([np.full_like(r, dr), np.full_like(t, dt), x*relative_dx])
    volume = 8*np.prod(width, axis=0)
    twice_mass = I(numerator/2**21)
    quadratic_factor = twice_mass.square()*I(volume).reciprocal()*(3*STEP/8)

    def corner(u, z):
        ans = expression(I(u[:, None]), I(z[:, None]), I(r), I(t), I(x), twice_mass, quadratic_factor)
        value = ans.hi[:, 0]
        for a in ans.hi.T[1:]:
            value = upper(value+a)
        return value

    value = np.maximum.reduce([corner(u, z) for u in (lo[:, 0], hi[:, 0]) for z in (lo[:, 1], hi[:, 1])])
    u, z = I(lo[:, 0, None], hi[:, 0, None]), I(lo[:, 1, None], hi[:, 1, None])
    obs = [I(a-h, a+h) for a, h in zip((r, t, x), width)]
    jet = expression(*(Jet.lift(arg, i) for i, arg in enumerate((u, z, *obs))),
                     Jet(twice_mass), Jet(quadratic_factor))
    second = jet.second
    # Interpolate in u,z at the observation centers, then bound the box-average error.
    panel = second.extend((slice(None), 0, slice(0, 2)))
    for j in range(1, len(r)):
        panel += second.extend((slice(None), j, slice(0, 2)))
    interpolation = panel.absmax()*I(hi-lo).square()*.125
    value = upper(upper(value+interpolation.hi[:, 0])+interpolation.hi[:, 1])
    obs_second = second.extend((slice(None), slice(None), slice(2, None))).absmax()
    average_error = obs_second*I(width.T).square()*I(6).reciprocal()
    for a in average_error.hi.reshape(len(lo), -1).T:
        value = upper(value+a)
    return value

def check_convexity():
    r, t, x, numerator = ATOMS.T
    dr, dt, dx = HALF_WIDTHS
    margins = r-dr
    require(np.all(margins > 0) and np.all(r+dr < .5), "invalid r windows")
    require(np.all(t-dt > 0) and 0 < dx < 1, "invalid scale windows")
    widths = np.column_stack((np.full_like(r, dr), np.full_like(t, dt), x*dx))
    centers = ATOMS[:, :3]
    for i, center in enumerate(centers):
        require(np.all(np.any(abs(centers[i+1:]-center) >= widths[i+1:]+widths[i], axis=1)),
                "overlapping support")
    x_min = I(x*(1-dx))
    weight_lower = (1+.25*x_min.reciprocal()).reciprocal()
    volume = I(8*dr*dt*x*dx)
    h = I(abs(numerator)/2**22*STEP)*(volume*2*I(t-dt).square()*weight_lower.square()).reciprocal()
    require(np.all((h*3).hi < margins), "pairwise weight shifts are too large")
    print(f'Uniform absolute pair shift at most {format_upper(h.hi.max())}.')


def verify():
    """Cover the ordered-rate parameter square with outward-rounded bounds."""
    check_convexity()
    target = -2.0**-11
    lo, hi = np.array([[0., 0.]]), np.array([[1., 1.]])
    worst, panels = -np.inf, 0
    for level in range(18):
        values = np.concatenate([enclosure(lo[j:j+512], hi[j:j+512]) for j in range(0, len(lo), 512)])
        bad = values >= target
        if np.any(~bad):
            worst = max(worst, np.max(values[~bad]))
        panels += len(lo)-np.count_nonzero(bad)
        if not np.any(bad):
            print(f"Covered {panels} panels. Uniform normalized risk upper bound {format_upper(worst)}.")
            point = np.ones((1, 2))
            print(f"At u=z=1, normalized risk upper bound {format_upper(enclosure(point, point)[0])}.")
            return
        lo, hi = lo[bad], hi[bad]
        mid = (lo+hi)/2
        axis = level % 2
        plus, minus = lo.copy(), hi.copy()
        plus[:, axis], minus[:, axis] = mid[:, axis], mid[:, axis]
        lo, hi = np.concatenate([lo, plus]), np.concatenate([minus, hi])
    raise RuntimeError("certificate did not close")


if __name__ == "__main__":
    verify()
