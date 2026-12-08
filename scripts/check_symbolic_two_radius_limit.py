# -*- coding: utf-8 -*-
"""SymPy checks of the limit slip length b_lim (32) extracted by a two-radius analysis, the values -0.13 l and 0.10 l, and the Newtonian form of identity (30).

Paper items: Eq. (30), Eq. (31), Eq. (32), Sect. 4 (two-radius slip correction), Conclusion 4

(a) Eqs. (31)-(32): limit b_lim of the slip length extracted by a two-radius/two-gap analysis
    for l/R -> 0, derived in one line from the asymptotic torque Eqs. (25)-(26) with
    lambda_s1 = b1/R, lambda_s2 = b2/R, q = R/delta (delta = l*sqrt((1+Dm)/(2+Dm))).
    The Newtonian two-measurement form is 1/mu_app = (1/mu)(1 + c_M(kappa) b/R), so
    b_ext = (coefficient of 1/R in mu_v/mu_app) / (c_M * intercept).
    Also the quoted values -0.13 l (Dm = 0.5, b2 = 0), masking threshold 0.10 l (Dm = 0.5) and 0.14 l (Dm = 2).
(b) Newtonian form of identity (30): from Eq. (24), dG/d(ls1,i) = G^2 = T(1)^2 and
    dG/d(ls1,o) = G^2/kappa^3 = kappa*T(kappa)^2, because rbar^2 T = G for a Newtonian fluid.

Run: python scripts/check_symbolic_two_radius_limit.py
"""
import sys
import sympy as sp

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ok_all = True


def check(name, expr):
    global ok_all
    z = sp.simplify(expr)
    good = (z == 0)
    ok_all &= good
    print(f"{name:72s} {'identical (0)' if good else 'DIFFERENCE: ' + str(z)}")


Dm, kap, b1, b2, ell, eps = sp.symbols("Delta_m kappa b1 b2 ell epsilon", positive=True)  # eps = 1/R
h = 1 + Dm / 2
delta = ell * sp.sqrt((1 + Dm) / (2 + Dm))
R = 1 / eps
q = R / delta
ls1i = ls1o = b1 / R
ls2i = ls2o = b2 / R

# Eqs. (25)-(26), wall-rotation condition
Xi = sp.Rational(1, 2) + h * ls1i
Xo = kap / 2 - h * ls1o
F_W = -4 * Dm / ((2 + Dm) * (1 + Dm)) * (Xi**2 / (1 + q * ls2i) + Xo**2 / (kap**5 * (1 + q * ls2o)))
inv_G = (kap**2 - 1) / ((2 + Dm) * kap**2) + ls1i + ls1o / kap**3 + F_W / q

# mu_v/mu_app = Gbar_N0/Gbar = (2 kap^2/(kap^2-1)) / |G|
ratio = 2 * kap**2 / (kap**2 - 1) * inv_G
ser = sp.series(ratio, eps, 0, 2).removeO()
c0 = sp.simplify(ser.subs(eps, 0))
c1 = sp.simplify(sp.diff(ser, eps).subs(eps, 0))
cM = 2 * kap**2 * (1 + kap**-3) / (kap**2 - 1)
print("intercept mu_v/mu_ext =", c0)
check("intercept = 2/(2+Dm)  (mu_ext = mu_v + kappa_v/2)", c0 - 2 / (2 + Dm))
b_ext = sp.simplify(c1 / (cM * c0))
b_lim = (1 + Dm / 2) * b1 - Dm * delta / (2 * (1 + Dm) * (1 + b2 / delta))
check("b_ext(l/R -> 0) - b_lim of Eq. (32)", b_ext - b_lim)
# one-line form written in the paper
line = 2 / (2 + Dm) + cM * eps * (b1 - Dm * delta / ((2 + Dm) * (1 + Dm) * (1 + b2 / delta)))
check("mu_v/mu_app = 2/(2+Dm) + (c_M/R)[b1 - Dm delta/((2+Dm)(1+Dm)(1+b2/delta))] + O(R^-2)", ser - line)

for D, lab in ((sp.Rational(1, 2), "0.5"), (2, "2")):
    off = (D * delta / (2 * (1 + D))).subs(Dm, D) / ell
    print(f"Dm = {lab}: b_lim(b1=0, b2=0)/l = {float(-off):.4f};  masked b1 < {float(off / (1 + D / 2)):.4f} l")

# (b) Newtonian form of identity (30)
li, lo = sp.symbols("lambda_i lambda_o", nonnegative=True)
GN = -1 / ((kap**2 - 1) / (2 * kap**2) + li + lo / kap**3)
T1 = GN            # rbar^2 T = G at rbar = 1
Tk = GN / kap**2   # rbar^2 T = G at rbar = kappa
check("Newton: dG/dls1,i - T(1)^2", sp.diff(GN, li) - T1**2)
check("Newton: dG/dls1,o - kappa T(kappa)^2", sp.diff(GN, lo) - kap * Tk**2)

print("RESULT:", "all checks identical" if ok_all else "DIFFERENCE FOUND")
