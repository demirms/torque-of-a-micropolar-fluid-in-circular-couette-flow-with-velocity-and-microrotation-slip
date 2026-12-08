"""Derives and checks the perfect-slip limits: torque plateau G_inf,1 with the couple resistance L_q, and the couple-stress-free limit G_inf,2 (35 SymPy checks).

Paper items: Eqs. (22)-(23), Eq. (24), Sect. 3.1, Sect. 3.3, Conclusion 2

SymPy derivation and verification of the closed-form limits with lambda_s2 as an independent parameter.
Wall condition: psi_w = angular velocity of the wall, with slip (slip conditions Eq. (15), linear system
Eq. (19)).
Bessel values are symbols: I0a=I0(q), I1a=I1(q), K0a=K0(q), K1a=K1(q) (r=1) and
I0b, I1b, K0b, K1b (x = q kappa). lambda_m^2 = q^2 (1+Dm)/(2+Dm) eliminates lambda_m.
The Wronskian I0(x)K1(x) + I1(x)K0(x) = 1/x is used to replace K1a, K1b only in Sect. 5.
  S1  Structural identities: T = -(2+Dm) Z/r^2, Z = C4 + (a r/q) B, B = C2 I1 - C3 K1,
      psi' = q B, v = c0 C1 r + (a/q) B + C4/r (Eq. (18)); g q^2 = a(2+Dm) (g = Dm/lm^2); the torque row is constant.
  S2  Limit (i)  ls1 -> oo, ls2 fixed (T(1)=T(kap)=0), Eqs. (22)-(23):
      G_i = g q kap Dl / (E - (1+kap) q ls2 Dl) = -g kap / [(1+kap) ls2 + L_q],  L_q = -E/(q Dl)
      Dl = I1a K1b - I1b K1a,  E = (kap K1b - K1a)(I0a - I0b) + (kap I1b - I1a)(K0a - K0b).
  S3  Limit (ii) ls2 -> oo, ls1 fixed (psi'(1)=psi'(kap)=0, m_rz=0): C2 = C3 = 0, psi = omega/2, Eq. (24):
      G_ii = -(2+Dm) kap^3 / {(kap+1)[kap(kap-1) + (2+Dm) ls1 (kap^2-kap+1)]}.
  S4  Limit (iii) ls1 = 1/eps, ls2 = rho/eps, eps -> 0 : G = eps G1 + O(eps^2),
      G1 = -Y1 Y2/(Y1+Y2), Y1 = 1 + g/rho, Y2 = kap^3 + g kap/rho ; c0 C1 -> c = Y1/(Y1+Y2)
      (both slip lengths large: the torque vanishes as 1/lambda_s, Conclusion 2).
  S5  Sensitivities (for all ls1, ls2), Eq. (30) - adjoint identity: M^T S C = (2+Dm) e4, rows of S
      (-T(1), kap T(kap), -g psi'(1), g kap psi'(kap)) ; hence
      dG/dls1 = T(1)^2 + kap T(kap)^2 ,  dG/dls2 = g [psi'(1)^2 + kap psi'(kap)^2].
      Polynomial form: M^T S adj(M) b - (2+Dm) det(M) e4 = 0 (with the Wronskian).
  S6  Numerical check: the symbolic formulas with real Bessel values against solver_wall_conditions
      (WallConditionSolution).

Run: python scripts/check_symbolic_perfect_slip_limits.py
"""
import time
import sympy as sp
import numpy as np
from scipy.special import iv, kv

t0 = time.time()
Dm, q, kap = sp.symbols('Delta_m q kappa', positive=True)
ls1, ls2, eps, rho = sp.symbols('lambda_s1 lambda_s2 epsilon rho', positive=True)
I0a, I1a, K0a, K1a, I0b, I1b, K0b, K1b = sp.symbols('I0a I1a K0a K1a I0b I1b K0b K1b', positive=True)
a = Dm / (1 + Dm)
c0 = (1 + Dm) / (2 + Dm)
lm2 = q**2 * (1 + Dm) / (2 + Dm)
g = Dm / lm2
WR = {K1a: (1 / q - I1a * K0a) / I0a, K1b: (1 / (q * kap) - I1b * K0b) / I0b}
nck = 0
ok_all = True


def report(name, difference):
    global nck, ok_all
    nck += 1
    z = sp.simplify(difference)
    ok = (z == 0)
    ok_all &= ok
    print(f"  [{'identical (0)' if ok else 'DIFFERENCE != 0'}] {name}" + ("" if ok else f"  -> {z}"), flush=True)
    return ok


def basis_rows(r, I0, I1, K0, K1):
    """Rows of Eq. (18): V, V', Psi, Psi', T  (at r, with symbolic Bessel values)."""
    x = q * r
    V = sp.Matrix([[c0 * r, a / q * I1, -a / q * K1, 1 / r]])
    Vp = sp.Matrix([[c0, a * (I0 - I1 / x), a * (K0 + K1 / x), -1 / r**2]])
    P = sp.Matrix([[c0, I0, K0, 0]])
    Pp = sp.Matrix([[0, q * I1, -q * K1, 0]])
    T = (1 + Dm) * Vp - V / r - Dm * P
    return V, Vp, P, Pp, T


R1 = basis_rows(sp.Integer(1), I0a, I1a, K0a, K1a)
RK = basis_rows(kap, I0b, I1b, K0b, K1b)
V1, Vp1, P1, Pp1, T1 = R1
Vk, Vpk, Pk, Ppk, Tk = RK
b = sp.Matrix([1, 0, 1, 0])

print("S1 Structural identities (row level, general r)")
rr = sp.symbols('r', positive=True)
Is0, Is1, Ks0, Ks1 = sp.symbols('I0r I1r K0r K1r', positive=True)
V, Vp, P, Pp, T = basis_rows(rr, Is0, Is1, Ks0, Ks1)
Brow = sp.Matrix([[0, Is1, -Ks1, 0]])
Zrow = sp.Matrix([[0, 0, 0, 1]]) + a * rr / q * Brow
for j in range(4):
    report(f"T row = -(2+Dm) Z/r^2, component {j + 1}", T[j] + (2 + Dm) * Zrow[j] / rr**2)
for j in range(4):
    report(f"V row = c0 r e1 + (a/q)B + e4/r, component {j + 1}", V[j] - (sp.Matrix([[c0 * rr, 0, 0, 1 / rr]]) + a / q * Brow)[j])
report("psi' row = q B", sum(abs(x) for x in (Pp - q * Brow)))
report("g q^2 = a (2+Dm)", g * q**2 - a * (2 + Dm))
Grow = rr**2 * T + g * rr * Pp
for j in range(4):
    report(f"r^2 T + g r psi' = -(2+Dm) e4, component {j + 1}", Grow[j] - [0, 0, 0, -(2 + Dm)][j])
print(f"  ({time.time() - t0:.1f} s)", flush=True)

Dl = I1a * K1b - I1b * K1a
E = (kap * K1b - K1a) * (I0a - I0b) + (kap * I1b - I1a) * (K0a - K0b)

print("\nS2 Limit (i): ls1 -> oo, ls2 fixed. The first two rows of system (19) are divided by ls1 -> T(1) = T(kap) = 0")
Mi = sp.Matrix.vstack(T1, Tk, P1 - ls2 * Pp1, Pk + ls2 * Ppk)
Ci = Mi.LUsolve(sp.Matrix([0, 0, 1, 0]))
G_i_formul = g * q * kap * Dl / (E - (1 + kap) * q * ls2 * Dl)
Lq = -E / (q * Dl)
report("limit system: G = -(2+Dm)C4 = G_i formula", sp.together(-(2 + Dm) * Ci[3] - G_i_formul))
report("torque carried entirely by the couple stress (inner wall): G_i = g psi'(1)", sp.together(g * (Pp1 * Ci)[0] - G_i_formul))
report("torque carried entirely by the couple stress (outer wall): G_i = g kap psi'(kap)", sp.together(g * kap * (Ppk * Ci)[0] - G_i_formul))
report("series form: G_i = -g kap / [(1+kap) ls2 + L_q]", sp.together(G_i_formul + g * kap / ((1 + kap) * ls2 + Lq)))
C1i = sp.together(Ci[0])
print("  L_q = -E/(q Dl),  E =", E, ",  Dl =", Dl, flush=True)
print(f"  ({time.time() - t0:.1f} s)", flush=True)

print("\nS3 Limit (ii): ls2 -> oo, ls1 fixed. The last two rows are divided by ls2 -> psi'(1) = psi'(kap) = 0")
Mii = sp.Matrix.vstack(V1 - ls1 * T1, Vk + ls1 * Tk, Pp1, Ppk)
Cii = Mii.LUsolve(sp.Matrix([1, 0, 0, 0]))   # right-hand side is 0 once the psi rows are divided by ls2
G_ii_formul = -(2 + Dm) * kap**3 / ((kap + 1) * (kap * (kap - 1) + (2 + Dm) * ls1 * (kap**2 - kap + 1)))
report("limit system: C2 = 0", Cii[1])
report("limit system: C3 = 0", Cii[2])
report("limit system: G = G_ii formula", sp.together(-(2 + Dm) * Cii[3] - G_ii_formul))
GN = lambda L: -2 * kap**3 / ((kap + 1) * (kap * (kap - 1) + 2 * L * (kap**2 - kap + 1)))
report("G_ii = (1+Dm/2) G_Newton(ls1 (1+Dm/2))", sp.together(G_ii_formul - (1 + Dm / 2) * GN(ls1 * (1 + Dm / 2))))
psi_c = c0 * Cii[0]
om = Cii[0] + a * psi_c     # first-order form of Eq. (13)
report("psi = c0 C1 = omega/2 (antisymmetric stress vanishes)", sp.together(psi_c - om / 2))
report("series form: 1/|G_ii| = (kap^2-1)/((2+Dm) kap^2) + ls1 (kap^3+1)/kap^3",
      sp.together(-1 / G_ii_formul - ((kap**2 - 1) / ((2 + Dm) * kap**2) + ls1 * (kap**3 + 1) / kap**3)))
v1_ii = sp.together((V1 * Cii)[0])
print("  v(1) (limit ii) =", sp.factor(v1_ii), flush=True)
print("  psi (limit ii, constant) =", sp.factor(psi_c), flush=True)
print(f"  ({time.time() - t0:.1f} s)", flush=True)

print("\nS4 Limit (iii): ls1 = 1/eps, ls2 = rho/eps (rows multiplied by eps and eps/rho), eps -> 0")
M3 = sp.Matrix.vstack(eps * V1 - T1, eps * Vk + Tk, (eps / rho) * P1 - Pp1, (eps / rho) * Pk + Ppk)
b3 = sp.Matrix([eps, 0, eps / rho, 0])
d3 = sp.expand(M3.det(method='berkowitz'))
M34 = M3.copy(); M34[:, 3] = b3
n4 = sp.expand(M34.det(method='berkowitz'))
M31 = M3.copy(); M31[:, 0] = b3
n1 = sp.expand(M31.det(method='berkowitz'))
cd = sp.Poly(d3, eps).all_coeffs()[::-1]
c4 = sp.Poly(n4, eps).all_coeffs()[::-1]
c1 = sp.Poly(n1, eps).all_coeffs()[::-1]
print(f"  det(M3): coefficient of the lowest power of eps: eps^0 -> {sp.simplify(cd[0])}", flush=True)
# det ~ eps d1 (rigid-rotation null space), C4 numerator ~ eps^2 -> C4 ~ eps ; C1 numerator ~ eps -> C1 = O(1)
report("det(M3)[eps^0] = 0 (null space of rigid rotation at eps=0)", cd[0])
report("C4 numerator [eps^0] = 0", c4[0])
report("C4 numerator [eps^1] = 0", c4[1])
G1 = sp.cancel(-(2 + Dm) * c4[2] / cd[1])
Y1 = 1 + g / rho; Y2 = kap**3 + g * kap / rho
report("G1 = -Y1 Y2/(Y1+Y2)", sp.together(G1 - (-Y1 * Y2 / (Y1 + Y2))))
report("C1 numerator [eps^0] = 0", c1[0])
c_lim = sp.cancel(c0 * c1[1] / cd[1])
report("c0 C1 -> c = Y1/(Y1+Y2)", sp.together(c_lim - Y1 / (Y1 + Y2)))
report("rho = Dm (line ls2 = Dm ls1 of Fig. 3): c = (1+lm^-2)/(1+kap^3+(1+kap) lm^-2)",
      sp.together((Y1 / (Y1 + Y2)).subs(rho, Dm) - (1 + 1 / lm2) / (1 + kap**3 + (1 + kap) / lm2)))
print(f"  ({time.time() - t0:.1f} s)", flush=True)

print("\nS5 Adjoint identity and sensitivities (ls1, ls2 symbolic; with the Wronskian)")
M = sp.Matrix.vstack(V1 - ls1 * T1, Vk + ls1 * Tk, P1 - ls2 * Pp1, Pk + ls2 * Ppk)
S = sp.Matrix.vstack(-T1, kap * Tk, -g * Pp1, g * kap * Ppk)
Mw, Sw = M.subs(WR), S.subs(WR)
detw = Mw.det(method='berkowitz')
adjb = []
for j in range(4):
    Mj = Mw.copy(); Mj[:, j] = b
    adjb.append(Mj.det(method='berkowitz'))
adjb = sp.Matrix(adjb)
u = Mw.T * Sw * adjb - (2 + Dm) * detw * sp.Matrix([0, 0, 0, 1])
print(f"  (set up, {time.time() - t0:.1f} s)", flush=True)
for j in range(4):
    report(f"[M^T S adj(M) b - (2+Dm) det(M) e4]_{j + 1} = 0", sp.numer(sp.together(sp.expand(u[j]))))
print("  Result: w = S C, M^T w = (2+Dm) e4 (adjoint solution). dC/dls = -M^-1 (dM/dls) C =>")
print("  dG/dls1 = w^T (dM/dls1) C = T(1)^2 + kap T(kap)^2 ;  dG/dls2 = g[psi'(1)^2 + kap psi'(kap)^2]  (all ls1, ls2)")
print("  (dM/dls1 rows: -T(1), +T(kap), 0, 0 ; dM/dls2: 0, 0, -psi'(1), +psi'(kap)) - by hand, algebraic.")
print(f"  ({time.time() - t0:.1f} s)", flush=True)

print("\nS6 Numerical check: symbolic formulas vs solver_wall_conditions (WallConditionSolution, chi=1, n=0), real Bessel values")
from solver_wall_conditions import WallConditionSolution
args = (Dm, q, kap, ls2, I0a, I1a, K0a, K1a, I0b, I1b, K0b, K1b)
fG_i = sp.lambdify(args, G_i_formul)
fLq = sp.lambdify((q, kap, I0a, I1a, K0a, K1a, I0b, I1b, K0b, K1b), Lq)
fG_ii = sp.lambdify((Dm, kap, ls1), G_ii_formul)
fG1 = sp.lambdify((Dm, q, kap, rho), -Y1 * Y2 / (Y1 + Y2))
print("  kap    Dm     lm    ls2/ls1  |  G_i(formula)      G(solver, ls1=1e8)  relative |  G_ii(formula)     G(solver, ls2=1e8) relative")
for (kp, dm, lmv, l2, l1) in [(2, 0.5, 2, 0.05, 0.1), (2, 0.5, 2, 0.0, 0.5), (2, 5, 2, 0.5, 0.1), (1.25, 1, 10, 1.0, 1.0), (4, 2, 0.5, 0.01, 0.01)]:
    qv = lmv * np.sqrt((2 + dm) / (1 + dm))
    bes = [iv(0, qv), iv(1, qv), kv(0, qv), kv(1, qv), iv(0, qv * kp), iv(1, qv * kp), kv(0, qv * kp), kv(1, qv * kp)]
    gi = fG_i(dm, qv, kp, l2, *bes); gA = WallConditionSolution(kp, dm, lmv, 1e8, l2).G_closed()
    gii = fG_ii(dm, kp, l1); gB = WallConditionSolution(kp, dm, lmv, l1, 1e8).G_closed()
    print(f"  {kp:4.2f} {dm:5.2f} {lmv:6.2f}  {l2:5.2f}/{l1:4.2f} | {gi:+.10e}  {gA:+.10e}  {abs(gi - gA) / abs(gi):.1e} | {gii:+.10e}  {gB:+.10e}  {abs(gii - gB) / abs(gii):.1e}")
    print(f"        L_q = {fLq(qv, kp, *bes):.10f}")
print("  (iii) G1 vs 1e6*G(solver) (ls1 = 1e6, ls2 = rho*1e6):")
for (kp, dm, lmv, rh) in [(2, 0.5, 2, 0.5), (2, 0.5, 2, 0.05), (2, 0.5, 2, 5.0), (1.25, 5, 10, 1.0)]:
    qv = lmv * np.sqrt((2 + dm) / (1 + dm))
    s = WallConditionSolution(kp, dm, lmv, 1e6, rh * 1e6)
    g1 = fG1(dm, qv, kp, rh)
    print(f"   kap={kp}, Dm={dm}, lm={lmv}, rho={rh}: 1e6*G(solver) = {1e6 * s.G_closed():+.8f}, G1 = {g1:+.8f}, relative {abs(1e6 * s.G_closed() - g1) / abs(g1):.1e}")
print(f"\nTotal {nck} sympy checks; all identical: {ok_all}.  Time {time.time() - t0:.1f} s")
