"""Symbolic check that the general solution (17) satisfies the field equations (13) and that the torque invariant (20) equals -(2+Delta_m) C4.

Paper items: Eq. (13), Eq. (17), Eqs. (20)-(21), Sect. 3.1

With sympy, the general solution (psi, v) of Eq. (17) is substituted into the dimensionless field equations
(N1, N2) of Eq. (13), and the torque invariant G = r^2 T + (Delta_m/lambda_m^2) r psi' of Eq. (20) is shown to
equal -(2+Delta_m) C4 (Eq. (21)). The check is independent of the slip conditions (general solution only).
The residuals are printed (0 is expected), followed by a numerical backup check at two radii.

Run: python scripts/check_symbolic_torque_invariant.py
"""
import sympy as sp

r, Dm, lm = sp.symbols('r Delta_m lambda_m', positive=True)
C1, C2, C3, C4 = sp.symbols('C1:5')
a = Dm / (1 + Dm)
q = lm * sp.sqrt((2 + Dm) / (1 + Dm))
c0 = (1 + Dm) / (2 + Dm)

psi = c0 * C1 + C2 * sp.besseli(0, q * r) + C3 * sp.besselk(0, q * r)
v = (1 + Dm) / (2 + Dm) * C1 * r + a / q * (C2 * sp.besseli(1, q * r) - C3 * sp.besselk(1, q * r)) + C4 / r


def s(expr):
    return sp.simplify(sp.expand_func(sp.expand(expr)))


# N1: d/dr[(1/r) d(r v)/dr] - a psi' = 0
N1 = sp.diff(sp.diff(r * v, r) / r, r) - a * sp.diff(psi, r)
# N2: psi'' + psi'/r + lm^2 (1/r) d(r v)/dr - 2 lm^2 psi = 0
N2 = sp.diff(psi, r, 2) + sp.diff(psi, r) / r + lm**2 * sp.diff(r * v, r) / r - 2 * lm**2 * psi
T = (1 + Dm) * sp.diff(v, r) - v / r - Dm * psi
G = r**2 * T + Dm / lm**2 * r * sp.diff(psi, r)

res_N1 = s(N1)
res_N2 = s(N2)
res_G = s(G + (2 + Dm) * C4)
print("N1 residual      :", res_N1)
print("N2 residual      :", res_N2)
print("G + (2+Dm) C4    :", res_G)
# numerical backup check (in case the symbolic simplification does not return 0)
vals = {Dm: 0.5, lm: 2.0, C1: 0.3, C2: -0.7, C3: 1.1, C4: 0.9}
for name, e in [("N1", N1), ("N2", N2), ("G+(2+Dm)C4", G + (2 + Dm) * C4)]:
    print(name, "numerical (r=1.3, 1.8):", [float(e.subs(vals).subs(r, x).evalf(30)) for x in (1.3, 1.8)])
