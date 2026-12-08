"""Linear system (19) with separate slip lengths at the two walls; limits and the adjoint-system derivation of the slip-sensitivity identity (30), symbolically.

Paper items: Eq. (19), Eqs. (22)-(24), Eq. (30), Sect. 3.1, Sect. 3.2, Sect. 3.3, Conclusion 1

Separate slip lengths for the inner and the outer wall: ls1i, ls1o (velocity), ls2i, ls2o (microrotation);
wall condition psi_w = Omega_w (Eq. (10)).
        Generalised linear system (rows of Eq. (19)):
            [V(1) - ls1i T(1)] C = 1 ,  [V(kap) + ls1o T(kap)] C = 0 ,
            [P(1) - ls2i P'(1)] C = 1 , [P(kap) + ls2o P'(kap)] C = 0 .
        sympy (Bessel values as symbols; same notation and rows as check_symbolic_perfect_slip_limits).
  S1  Equal-value special case: M_sep(ls1i=ls1o=ls1, ls2i=ls2o=ls2) - M_equal = 0 and the difference of C is 0;
      no-slip limit (all ls = 0): M = [V(1); V(kap); P(1); P(kap)], b = (1,0,1,0) ("No slip" paragraph of Sect. 3.1).
  S2  Sensitivity per wall, Eq. (30): adjoint identity M^T S C = (2+Dm) e4 (rows of S: -T(1), kap T(kap),
      -g psi'(1), g kap psi'(kap)) with four independent ls - polynomial form M^T S adj(M) b - (2+Dm) det(M) e4 = 0
      (with the Wronskian I0 K1 + I1 K0 = 1/x). From this
        dG/dls1i = T(1)^2, dG/dls1o = kap T(kap)^2, dG/dls2i = g psi'(1)^2, dG/dls2o = g kap psi'(kap)^2.
      Also a direct check: -(2+Dm) dC4/dls - formula = 0, at exact rational points (a point test, not a proof).
  S3  Closed-form limits (separate ls):
      (N) Newton + slip (v = A r + B/r): 1/|G| = (kap^2-1)/(2 kap^2) + ls1i + ls1o/kap^3.
      (ii) ls2i, ls2o -> oo: C2 = C3 = 0;  1/|G_ii| = (kap^2-1)/((2+Dm) kap^2) + ls1i + ls1o/kap^3  (Eq. (24)).
      (i)  ls1i, ls1o -> oo: G_i = -g kap / (kap ls2i + ls2o + L_q),  L_q = -E/(q Dl)  (Eqs. (22)-(23)).
      (iii) ls1i = ai/eps, ls1o = ao/eps, ls2i = ri/eps, ls2o = ro/eps: G = eps G1 + O(eps^2),
            G1 = -Y1 Y2/(Y1+Y2), Y1 = 1/ai + g/ri, Y2 = kap^3/ao + g kap/ro ; c = Y1/(Y1+Y2).

Run: python scripts/check_symbolic_slip_sensitivity.py
"""
import time
import sympy as sp

t0 = time.time()
Dm, q, kap = sp.symbols('Delta_m q kappa', positive=True)
ls1, ls2 = sp.symbols('lambda_s1 lambda_s2', positive=True)
l1i, l1o, l2i, l2o = sp.symbols('lambda_s1i lambda_s1o lambda_s2i lambda_s2o', nonnegative=True)
eps, ai, ao, ri, ro = sp.symbols('epsilon alpha_i alpha_o rho_i rho_o', positive=True)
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
    """Rows of Eq. (18): V, V', Psi, Psi', T."""
    x = q * r
    V = sp.Matrix([[c0 * r, a / q * I1, -a / q * K1, 1 / r]])
    Vp = sp.Matrix([[c0, a * (I0 - I1 / x), a * (K0 + K1 / x), -1 / r**2]])
    P = sp.Matrix([[c0, I0, K0, 0]])
    Pp = sp.Matrix([[0, q * I1, -q * K1, 0]])
    T = (1 + Dm) * Vp - V / r - Dm * P
    return V, Vp, P, Pp, T


V1, Vp1, P1, Pp1, T1 = basis_rows(sp.Integer(1), I0a, I1a, K0a, K1a)
Vk, Vpk, Pk, Ppk, Tk = basis_rows(kap, I0b, I1b, K0b, K1b)
b = sp.Matrix([1, 0, 1, 0])


def M_separate(x1i, x1o, x2i, x2o):
    return sp.Matrix.vstack(V1 - x1i * T1, Vk + x1o * Tk, P1 - x2i * Pp1, Pk + x2o * Ppk)


M_equal = sp.Matrix.vstack(V1 - ls1 * T1, Vk + ls1 * Tk, P1 - ls2 * Pp1, Pk + ls2 * Ppk)   # Eq. (19), equal slip lengths
Mg = M_separate(l1i, l1o, l2i, l2o)

print("S1 Equal-value special case and no-slip limit")
D = Mg.subs({l1i: ls1, l1o: ls1, l2i: ls2, l2o: ls2}) - M_equal
report("M_sep(equal) - M_equal (sum of |difference| over 16 elements)", sum(abs(sp.simplify(x)) for x in D))
# difference of C: C4 and C1 by Cramer (torque and rigid rotation) - the same at equal values
def cramer(M, j, rhs):
    Mj = M.copy(); Mj[:, j] = rhs
    return Mj.det(method='berkowitz') / M.det(method='berkowitz')
Meq = Mg.subs({l1i: ls1, l1o: ls1, l2i: ls2, l2o: ls2})
for j in range(4):
    report(f"C_{j + 1}(separate, equal values) - C_{j + 1}(equal-value system)", sp.cancel(cramer(Meq.subs(WR), j, b) - cramer(M_equal.subs(WR), j, b)))
M0 = Mg.subs({l1i: 0, l1o: 0, l2i: 0, l2o: 0})
report("no slip: M(0,0,0,0) = [V(1); V(kap); P(1); P(kap)]", sum(abs(x) for x in (M0 - sp.Matrix.vstack(V1, Vk, P1, Pk))))
print(f"  ({time.time() - t0:.1f} s)", flush=True)

print("\nS2 Adjoint identity, four independent slip lengths (with the Wronskian)")
S = sp.Matrix.vstack(-T1, kap * Tk, -g * Pp1, g * kap * Ppk)
Mw, Sw = Mg.subs(WR), S.subs(WR)
detw = sp.expand(Mw.det(method='berkowitz'))
adjb = []
for j in range(4):
    Mj = Mw.copy(); Mj[:, j] = b
    adjb.append(sp.expand(Mj.det(method='berkowitz')))
adjb = sp.Matrix(adjb)
u = Mw.T * Sw * adjb - (2 + Dm) * detw * sp.Matrix([0, 0, 0, 1])
print(f"  (set up, {time.time() - t0:.1f} s)", flush=True)
for j in range(4):
    report(f"[M^T S adj(M) b - (2+Dm) det(M) e4]_{j + 1} = 0", sp.numer(sp.together(sp.expand(u[j]))))
print("  => w = S C solves M^T w = (2+Dm) e4; dC/dl = -M^-1 (dM/dl) C; dG/dl = w^T (dM/dl) C:")
print("     dM/dls1i: row 1 = -T(1)  -> dG/dls1i = (-T(1))(-T(1)) = T(1)^2")
print("     dM/dls1o: row 2 = +T(kap) -> dG/dls1o = (kap T(kap))(T(kap)) = kap T(kap)^2")
print("     dM/dls2i: row 3 = -P'(1) -> dG/dls2i = g psi'(1)^2 ;  dM/dls2o: row 4 = +P'(kap) -> g kap psi'(kap)^2")
# Direct check (independent of the adjoint): Cramer derivative. The fully symbolic form (det^2 expansion) is very
# slow (> 6 min), so it is done at 3 random EXACTLY RATIONAL points: Dm, q, kap, Bessel
# values (K1 from the Wronskian) and the other three ls rational; the ls being differentiated stays symbolic. This is
# not a proof of the identity (the proof is the adjoint identity above), but a point test in exact arithmetic.
import random
random.seed(20261001)
fr = lambda: sp.Rational(random.randint(1, 97), random.randint(1, 37))
nt = 0; nt_ok = 0
for trial in range(3):
    base = {Dm: fr(), q: fr(), kap: 1 + fr(), I0a: fr(), I1a: fr(), K0a: fr(), I0b: fr(), I1b: fr(), K0b: fr()}
    lval = {l1i: fr(), l1o: fr(), l2i: fr(), l2o: fr()}
    for (lab, sym, kind) in [("ls1i", l1i, 0), ("ls1o", l1o, 1), ("ls2i", l2i, 2), ("ls2o", l2o, 3)]:
        sub = dict(base); sub.update({k: v for k, v in lval.items() if k != sym})
        cz = lambda X: X.subs(sub).applyfunc(sp.cancel)
        Mn = cz(Mw)
        dn = sp.expand(Mn.det(method='berkowitz'))          # Cramer (LUsolve + cancel is very slow)
        Cl = []
        for j in range(4):
            Mj = Mn.copy(); Mj[:, j] = b
            Cl.append(sp.expand(Mj.det(method='berkowitz')) / dn)
        Cn = sp.Matrix(Cl)
        dG = sp.cancel(sp.diff(-(2 + Dm).subs(sub) * Cn[3], sym))
        rows_n = [cz(T1.subs(WR)), cz(Tk.subs(WR)), cz(Pp1.subs(WR)), cz(Ppk.subs(WR))]
        kv_, gv_ = kap.subs(sub), sp.cancel(g.subs(sub))
        fac = [1, kv_, gv_, gv_ * kv_][kind]
        rowv = fac * sp.cancel((rows_n[kind] * Cn)[0])**2
        z = sp.cancel(dG - rowv); nt += 1; nt_ok += (z == 0)
print(f"  direct Cramer derivative (exact rational point test, 3 points x 4 ls, differentiated ls symbolic): {nt_ok}/{nt} points with difference = 0")
print(f"  ({time.time() - t0:.1f} s)", flush=True)

print("\nS3 Closed-form limits, separate slip lengths")
# (N) Newton: v = A r + B/r, T = r (v/r)' = -2B/r^2, G = r^2 T = -2B
A_, B_ = sp.symbols('A B')
vN = lambda r: A_ * r + B_ / r
TN = lambda r: -2 * B_ / r**2
solN = sp.solve([vN(1) - l1i * TN(1) - 1, vN(kap) + l1o * TN(kap)], [A_, B_], dict=True)[0]
GN = sp.simplify(-2 * solN[B_])
report("(N) Newton: 1/|G| = (kap^2-1)/(2 kap^2) + ls1i + ls1o/kap^3", sp.together(-1 / GN - ((kap**2 - 1) / (2 * kap**2) + l1i + l1o / kap**3)))
report("(N) Newton, equal values: same as G_ii(Dm=0) of check_symbolic_perfect_slip_limits",
      sp.together(GN.subs({l1i: ls1, l1o: ls1}) - (-2 * kap**3 / ((kap + 1) * (kap * (kap - 1) + 2 * ls1 * (kap**2 - kap + 1))))))
# (ii)
Mii = sp.Matrix.vstack(V1 - l1i * T1, Vk + l1o * Tk, Pp1, Ppk)
Cii = Mii.LUsolve(sp.Matrix([1, 0, 0, 0]))
report("(ii) C2 = 0", Cii[1]); report("(ii) C3 = 0", Cii[2])
Gii = -(2 + Dm) * Cii[3]
report("(ii) 1/|G_ii| = (kap^2-1)/((2+Dm) kap^2) + ls1i + ls1o/kap^3",
      sp.together(-1 / Gii - ((kap**2 - 1) / ((2 + Dm) * kap**2) + l1i + l1o / kap**3)))
report("(ii) Newton limiti: G_ii(Dm=0) = G_N", sp.together(Gii.subs(Dm, 0) - GN))
psi_c = c0 * Cii[0]; om = Cii[0] + a * psi_c
report("(ii) psi = omega/2", sp.together(psi_c - om / 2))
# (i)
Mi = sp.Matrix.vstack(T1, Tk, P1 - l2i * Pp1, Pk + l2o * Ppk)
Ci = Mi.LUsolve(sp.Matrix([0, 0, 1, 0]))
Dl = I1a * K1b - I1b * K1a
E = (kap * K1b - K1a) * (I0a - I0b) + (kap * I1b - I1a) * (K0a - K0b)
Lq = -E / (q * Dl)
Gi = -(2 + Dm) * Ci[3]
report("(i) G_i = -g kap / (kap ls2i + ls2o + L_q)", sp.together(Gi + g * kap / (kap * l2i + l2o + Lq)))
report("(i) torque carried by the couple stress: G_i = g psi'(1)", sp.together(g * (Pp1 * Ci)[0] - Gi))
report("(i) torque carried by the couple stress: G_i = g kap psi'(kap)", sp.together(g * kap * (Ppk * Ci)[0] - Gi))
report("(i) equal values: same as G_i of check_symbolic_perfect_slip_limits", sp.together(Gi.subs({l2i: ls2, l2o: ls2}) + g * kap / ((1 + kap) * ls2 + Lq)))
print(f"  ({time.time() - t0:.1f} s)", flush=True)
# (iii)
M3 = sp.Matrix.vstack((eps / ai) * V1 - T1, (eps / ao) * Vk + Tk, (eps / ri) * P1 - Pp1, (eps / ro) * Pk + Ppk)
b3 = sp.Matrix([eps / ai, 0, eps / ri, 0])
d3 = sp.expand(M3.det(method='berkowitz'))
M34 = M3.copy(); M34[:, 3] = b3; n4 = sp.expand(M34.det(method='berkowitz'))
M31 = M3.copy(); M31[:, 0] = b3; n1 = sp.expand(M31.det(method='berkowitz'))
cd = sp.Poly(d3, eps).all_coeffs()[::-1]; c4 = sp.Poly(n4, eps).all_coeffs()[::-1]; c1 = sp.Poly(n1, eps).all_coeffs()[::-1]
report("(iii) det[eps^0] = 0", cd[0]); report("(iii) C4 numerator [eps^0] = 0", c4[0]); report("(iii) C4 numerator [eps^1] = 0", c4[1])
G1 = sp.cancel(-(2 + Dm) * c4[2] / cd[1])
Y1 = 1 / ai + g / ri; Y2 = kap**3 / ao + g * kap / ro
report("(iii) G1 = -Y1 Y2/(Y1+Y2), Y1 = 1/ai + g/ri, Y2 = kap^3/ao + g kap/ro", sp.together(G1 + Y1 * Y2 / (Y1 + Y2)))
report("(iii) c0 C1 -> c = Y1/(Y1+Y2)", sp.together(sp.cancel(c0 * c1[1] / cd[1]) - Y1 / (Y1 + Y2)))
print(f"\nTotal {nck} sympy checks; all identical: {ok_all}.  Time {time.time() - t0:.1f} s")
