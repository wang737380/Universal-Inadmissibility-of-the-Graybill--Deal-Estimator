"""Independent numerical audit of the GD risk and a rectangular correction."""

import argparse
import json
from math import fsum
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import beta, betainc


def evaluate(rule, rho):
    a, b = rule["a"], rule["b"]
    h = a + b
    r_breaks = np.array(rule["r_breaks_over_512"]) / 512
    t_breaks = np.array(rule["t_breaks_over_32"]) / 32
    correction = np.array(rule["h_over_2pow22"]) / 2**22
    if correction.shape != (len(r_breaks) - 1, len(t_breaks) - 1):
        raise ValueError("shift table shape mismatch")
    c1, c2 = rho / a, (1 - rho) / b
    u_breaks = c2 * r_breaks / (c1 * (1 - r_breaks) + c2 * r_breaks)
    u_norm = beta(a, b)

    def conditional(u):
        scale = c1 * u + c2 * (1 - u)
        r = c1 * u / scale
        density = u ** (a - 1) * (1 - u) ** (b - 1) / u_norm
        return scale, r, density

    def gd_integrand(u):
        _, r, density = conditional(u)
        return (r - rho) ** 2 * density

    def gap_integrand(u, h_values):
        scale, r, density = conditional(u)
        v = scale * t_breaks**2 / (2 + scale * t_breaks**2)
        cell_probabilities = np.diff(betainc(1.5, h, v))
        loss_difference = 2 * (r - rho) * h_values + h_values**2
        return density * (cell_probabilities @ loss_difference)

    options = {"epsabs": 2e-15, "epsrel": 5e-14, "limit": 200}
    excess = quad(gd_integrand, 0, 1, **options)[0]
    gap = fsum(quad(gap_integrand, l, u, args=(row,), **options)[0]
               for l, u, row in zip(u_breaks[:-1], u_breaks[1:], correction))
    oracle = rho * (1 - rho)
    gd = oracle + excess
    return gd, gd + gap, oracle, -100 * gap / gd, -100 * gap / excess


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rule", type=Path)
    parser.add_argument("rho", nargs="+", type=float)
    args = parser.parse_args()
    data = json.loads(args.rule.read_text(encoding="utf-8"))
    for rho in args.rho:
        gd, new, oracle, gain, fraction = evaluate(data, rho)
        print(f"{rho=:.6g} {gd=:.14g} {new=:.14g} {oracle=:.14g} "
              f"MSE_reduction={gain:.12g}% oracle_gap_removed={fraction:.12g}%")
