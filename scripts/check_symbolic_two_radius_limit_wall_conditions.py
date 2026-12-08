"""Symbolic limit b_lim of the two-radius slip length for three microrotation wall conditions (wall rotation, zero wall microrotation, spin condition).

Paper items: Eqs. (25)-(26), Eqs. (31)-(32), Sect. 4 (other wall conditions: factor 1/(kappa^2-kappa+1) for zero wall microrotation; no negative apparent slip for the spin condition)

Derivation of the limit l/R -> 0 of the apparent slip length of a two-radius extraction for three wall
conditions, following the steps of Eqs. (31)-(32):
  W  psi_w = Omega_w  (the condition of the paper)  -> Eq. (32) is reproduced
  Z  psi_w = 0                                       -> closed form b_lim^Z
  S  psi_w = omega/2                                 -> 1/|G| = Eq. (24) exactly -> b_ext = (1 + Dm/2) b1
Input: the asymptotic correction F of Eq. (26) for W and its counterpart for Z (derived with sympy in
check_symbolic_large_lm_asymptotics, residuals 0):
  F_W = -c [X_i^2/(1+q l2i) + X_o^2/(k^5 (1+q l2o))]
  F_Z = -c X_o/k^5 [k^2 X_i/(1+q l2i) + X_o/(1+q l2o)]
  c = 4D/((2+D)(1+D)), h = 1 + D/2, X_i = 1/2 + h l1i, X_o = k/2 - h l1o
Steps: l1 = b1/R, q l2 = b2/delta, 1/q = delta/R (equal slip lengths at the two walls);
mu_v/mu_app = |G_N0| (A0 + F/q), |G_N0| = 2k^2/(k^2-1); series in 1/R, two-point
line 1/mu_app = A + B x, x = c_M/R  ->  mu_ext = 1/A, b_ext = B/A.

Run: python scripts/check_symbolic_two_radius_limit_wall_conditions.py
"""
import sympy as sp

k, D, b1, b2, d, R, eps = sp.symbols('kappa Delta_m b1 b2 delta R epsilon', positive=True)
h = 1 + D / 2
c = 4 * D / ((2 + D) * (1 + D))
s = b2 / d
q = R / d
l1 = b1 / R
Xi = sp.Rational(1, 2) + h * l1
Xo = k / 2 - h * l1
F = {
    'W': -c * (Xi**2 / (1 + s) + Xo**2 / (k**5 * (1 + s))),
    'Z': -c * Xo / k**5 * (k**2 * Xi / (1 + s) + Xo / (1 + s)),
    'S': sp.Integer(0),
}
A0 = (k**2 - 1) / ((2 + D) * k**2) + l1 + l1 / k**3
GN0 = 2 * k**2 / (k**2 - 1)
cM = 2 * k**2 * (1 + k**-3) / (k**2 - 1)

res = {}
print("b_lim for three wall conditions (symbolic; series in R -> 1/epsilon)")
print("=" * 72)
for kos in ('W', 'Z', 'S'):
    expr = GN0 * (A0 + F[kos] / q)                       # mu_v / mu_app
    ser = sp.series(expr.subs(R, 1 / eps), eps, 0, 2).removeO()
    A = sp.simplify(ser.coeff(eps, 0))
    B1 = sp.simplify(ser.coeff(eps, 1))                  # coefficient of 1/R
    Bx = sp.simplify(B1 / cM)                            # x = c_M / R
    blim = sp.simplify(Bx / A)
    res[kos] = (A, blim)
    print(f"\nCondition {kos}:")
    print(f"   A (= mu_v/mu_ext)       = {sp.factor(A)}")
    print(f"   b_lim                   = {sp.simplify(blim)}")

# Checks
blim_W_paper = (1 + D / 2) * b1 - D * d / (2 * (1 + D) * (1 + b2 / d))           # Eq. (32)
blim_Z_new = (1 + D / 2) * b1 - D * d * (k + 1) / (2 * (1 + D) * (k**3 + 1) * (1 + b2 / d))
print("\nChecks (0 = identical):")
chk = {
    'A same for (W, Z, S) = 2/(2+Dm)': [sp.simplify(res[x][0] - 2 / (2 + D)) for x in 'WZS'],
    'b_lim^W - Eq. (32)': sp.simplify(res['W'][1] - blim_W_paper),
    'b_lim^Z - closed form [(1+Dm/2)b1 - Dm delta (k+1)/(2(1+Dm)(k^3+1)(1+b2/delta))]': sp.simplify(res['Z'][1] - blim_Z_new),
    'b_lim^S - (1+Dm/2) b1': sp.simplify(res['S'][1] - (1 + D / 2) * b1),
}
for kk, v in chk.items():
    print(f"   {kk}: {v}")
off_W = sp.simplify(res['W'][1] - (1 + D / 2) * b1)
off_Z = sp.simplify(res['Z'][1] - (1 + D / 2) * b1)
ratio = sp.factor(sp.simplify(off_Z / off_W))
print(f"   negative-offset ratio (Z/W) = {ratio}  (= 1/(k^2 - k + 1): {sp.simplify(ratio - 1 / (k**2 - k + 1)) == 0})")
for kv in (sp.Rational(11, 10), 2, 4):
    print(f"      kappa = {kv}: ratio = {sp.nsimplify(ratio.subs(k, kv))} = {float(ratio.subs(k, kv)):.6f}")
# Example numbers: Dm = 0.5, b2 = 0 -> W offset -0.1291 l (paper: -0.13 l); Z offset
dl = sp.sqrt((1 + D) / (2 + D))
for Dv in (sp.Rational(1, 2), 2):
    for kv in (sp.Rational(11, 10), 2):
        oW = off_W.subs({d: dl, b2: 0}).subs({D: Dv})
        oZ = off_Z.subs({d: dl, b2: 0}).subs({D: Dv, k: kv})
        print(f"   Dm = {Dv}, b2 = 0, l = 1: offset W = {float(oW):+.6f} l ; Z (kappa = {kv}) = {float(oZ):+.6f} l")
allok = (all(v == 0 for v in chk['A same for (W, Z, S) = 2/(2+Dm)']) and chk['b_lim^W - Eq. (32)'] == 0
         and chk['b_lim^Z - closed form [(1+Dm/2)b1 - Dm delta (k+1)/(2(1+Dm)(k^3+1)(1+b2/delta))]'] == 0
         and chk['b_lim^S - (1+Dm/2) b1'] == 0)
print(f"\nRESULT: {'all checks identical (0)' if allok else 'DIFFERENCE FOUND'}")
