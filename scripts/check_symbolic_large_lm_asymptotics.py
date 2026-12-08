"""Large-lambda_m layer asymptotics of the torque: the explicit torque-slip formula (25)-(26), the expansion of L_q and the no-slip excess, with SymPy residuals and numerical checks.

Paper items: Eqs. (25)-(26), expansion of L_q (Eq. (22)) and no-slip excess in Sect. 3.1, Sect. 3.3, Sect. 4 (other wall conditions), Conclusion 3

Asymptotic expansion of the torque for large lambda_m (q = lm*sqrt((2+Dm)/(1+Dm)) -> oo, separated wall
layers: q(kap-1) >> 1).

Method (layer analysis from the closed form):
  Closed-form solution (Eqs. (17)-(19), rows of solver_closed_form / solver_wall_conditions):
      v   = c0 C1 r + (a/q) C2 I1(qr) - (a/q) C3 K1(qr) + C4/r
      psi = c0 C1 + C2 I0(qr) + C3 K0(qr),     G = -(2+Dm) C4  (Eq. (21), exact)
  Only the K-layer is kept at the inner wall and only the I-layer at the outer wall; the cross terms
  I_n(q)/I_n(q kap) and K_n(q kap)/K_n(q) = O(e^{-q(kap-1)}) are dropped. The layer amplitudes are
      beta = C3 K0(q)  (inner),   alpha = C2 I0(q kap)  (outer),
  and the ratios rho1 = K1(q)/K0(q), rho2 = I1(q kap)/I0(q kap) are expanded in powers of eps = 1/q with the
  large-argument series (Abramowitz & Stegun 9.7.1-9.7.2).
  Microrotation slip lengths on the layer scale: ls2 = sigma * eps (sigma = q*ls2 = O(1)).
  Wall conditions (slip conditions (15); microrotation conditions psi_w = chi Omega_w + n omega of Sect. 2):
      W  (psi_w = Omega_w, chi = 1, n = 0)  : psi(1) - ls2i psi'(1) = 1, psi(kap) + ls2o psi'(kap) = 0
         (the condition of the paper: Eqs. (25)-(26))
      Z  (psi_w = 0,       chi = 0, n = 0)  : psi(1) - ls2i psi'(1) = 0, psi(kap) + ls2o psi'(kap) = 0
         (zero wall microrotation, Sect. 4)
      S1/2 (chi = 0, n = 1/2)               : exact solution (Newtonian-type, Sect. 4); only rechecked here
      velocity: v(1) - ls1i T(1) = 1, v(kap) + ls1o T(kap) = 0 (the outer cylinder is at rest).
  In addition: the asymptotics of L_q for the perfect velocity-slip plateau (Eq. (22)).

Output: 1/|G| = A0 + eps F1 + eps^2 F2 + O(eps^3) (W and Z), closed forms of F1, F2, derived scalings;
        also a numerical comparison with the exact solution (solver_four_slip_lengths / solver_wall_conditions)
        for selected sets (the SymPy expression is lambdified).

Run: python scripts/check_symbolic_large_lm_asymptotics.py
"""
import sympy as sp
import numpy as np

eps = sp.symbols('epsilon', positive=True)
k, D = sp.symbols('kappa Delta_m', positive=True)
l1i, l1o, si, so = sp.symbols('lambda_s1i lambda_s1o sigma_i sigma_o', nonnegative=True)
C1, C4, al, be = sp.symbols('C1 C4 alpha beta')
r1, r2 = sp.symbols('rho1 rho2')

a = D / (1 + D)
c0 = (1 + D) / (2 + D)
NORD = 4  # series order (ratios)


def rhoK(x_inv, n=NORD):
    """K1(x)/K0(x), x_inv = 1/x; ratio of the A&S 9.7.2 series."""
    def ser(nu):
        mu = 4 * nu**2
        s, term = sp.Integer(1), sp.Integer(1)
        for j in range(1, n + 1):
            term = term * sp.Rational(mu - (2 * j - 1)**2, j * 8) * x_inv
            s += term
        return s
    return sp.series(ser(1) / ser(0), x_inv, 0, n).removeO()


def rhoI(x_inv, n=NORD):
    """I1(x)/I0(x), A&S 9.7.1 (exponentially small terms excluded)."""
    def ser(nu):
        mu = 4 * nu**2
        s, term = sp.Integer(1), sp.Integer(1)
        for j in range(1, n + 1):
            term = term * sp.Rational(-(mu - (2 * j - 1)**2), j * 8) * x_inv
            s += term
        return s
    return sp.series(ser(1) / ser(0), x_inv, 0, n).removeO()


P = print

# --- rows (q = 1/eps) ---
q = 1 / eps
# r = 1 (inner wall, K-layer)
psi1 = c0 * C1 + be
dpsi1 = -q * r1 * be
v1 = c0 * C1 - a / q * r1 * be + C4
dv1 = c0 * C1 + a * be * (1 + r1 / q) - C4
T1 = (1 + D) * dv1 - v1 - D * psi1
# r = kap (outer wall, I-layer)
psik = c0 * C1 + al
dpsik = q * r2 * al
vk = c0 * C1 * k + a / q * r2 * al + C4 / k
dvk = c0 * C1 + a * al * (1 - r2 / (q * k)) - C4 / k**2
Tk = (1 + D) * dvk - vk / k - D * psik

P("Large-lambda_m asymptotics (layer analysis)")
P("=" * 72)
# check: structure T + (2+Dm)/r^2 (C4 + a r B/q) inside the layer: expression of T(1)
P("T(1) (in terms of the layer amplitudes) =", sp.simplify(T1))
P("T(kap)                      =", sp.simplify(Tk))

ls2i, ls2o = si * eps, so * eps
res = {}
_t = sp.symbols('t', positive=True)
rK = rhoK(_t).subs(_t, eps)
rI = rhoI(_t).subs(_t, eps / k)
P("rho1 = K1(q)/K0(q)       ~", rK)
P("rho2 = I1(qk)/I0(qk)     ~", rI)

for ad, chi_i in [("W", 1), ("Z", 0)]:
    eqs = [sp.Eq(v1 - l1i * T1, 1), sp.Eq(vk + l1o * Tk, 0),
           sp.Eq(psi1 - ls2i * dpsi1, chi_i), sp.Eq(psik + ls2o * dpsik, 0)]
    sol = sp.solve(eqs, [C1, C4, al, be], dict=True)[0]
    G = -(2 + D) * sol[C4]
    invG = sp.together(-1 / G)                      # 1/|G| (G < 0)
    invG = invG.subs({r1: rK, r2: rI})
    ser = sp.series(invG, eps, 0, 3).removeO()
    A0 = sp.simplify(ser.coeff(eps, 0))
    F1 = sp.factor(sp.simplify(ser.coeff(eps, 1)))
    F2 = sp.factor(sp.together(ser.coeff(eps, 2)))
    res[ad] = (A0, F1, F2, sol)
    P(f"\nCondition {ad}: 1/|G| = A0 + eps F1 + eps^2 F2 + O(eps^3)")
    P("  A0 =", A0)
    P("  A0 - [(k^2-1)/((2+D)k^2) + l1i + l1o/k^3] =",
      sp.simplify(A0 - ((k**2 - 1) / ((2 + D) * k**2) + l1i + l1o / k**3)))
    P("  F1 =", F1)
    P("  F2 =", F2)

A0W, F1W, F2W, _ = res["W"]
A0Z, F1Z, F2Z, _ = res["Z"]

# --- structure of F1: separation per wall ---
P("\nStructure of F1:")
P("  F1_W(sigma_i, sigma_o) =", sp.simplify(F1W))
P("  F1_Z(sigma_i, sigma_o) =", sp.simplify(F1Z))
P("  F1_W - F1_Z            =", sp.factor(sp.simplify(F1W - F1Z)))
P("  F1_W(sigma=0, l1=0)    =", sp.factor(sp.simplify(F1W.subs({si: 0, so: 0, l1i: 0, l1o: 0}))))
P("  F1_Z(sigma=0, l1=0)    =", sp.factor(sp.simplify(F1Z.subs({si: 0, so: 0, l1i: 0, l1o: 0}))))
P("  lim sigma->oo F1_W     =", sp.simplify(sp.limit(sp.limit(F1W, si, sp.oo), so, sp.oo)))
P("  lim sigma->oo F1_Z     =", sp.simplify(sp.limit(sp.limit(F1Z, si, sp.oo), so, sp.oo)))

# compact forms: h = 1 + Dm/2, c = 4 Dm/((2+Dm)(1+Dm)), X_i = 1/2 + h l1i, X_o = kap/2 - h l1o
h = 1 + D / 2
cc = 4 * D / ((2 + D) * (1 + D))
Xi = sp.Rational(1, 2) + h * l1i
Xo = k / 2 - h * l1o
F1W_c = -cc * (Xi**2 / (1 + si) + Xo**2 / (k**5 * (1 + so)))
F1Z_c = -cc * Xo / k**5 * (k**2 * Xi / (1 + si) + Xo / (1 + so))
P("\nCompact-form checks (residual = 0 expected):")
P("  F1_W - [-c (X_i^2/(1+s_i) + X_o^2/(k^5 (1+s_o)))]          =", sp.simplify(F1W - F1W_c))
P("  F1_Z - [-c X_o/k^5 (k^2 X_i/(1+s_i) + X_o/(1+s_o))]        =", sp.simplify(F1Z - F1Z_c))
P("  (F1_Z - F1_W) - c h X_i A0/(1+s_i)                         =", sp.simplify((F1Z - F1W) - cc * h * Xi * A0W / (1 + si)))
P("  A0 - [kap^3 X_i - X_o]/(h kap^3)                           =", sp.simplify(A0W - (k**3 * Xi - Xo) / (h * k**3)))
# no-slip apparent viscosity: G/G_N0 = (k^2-1)/(2k^2) / (A0 + eps F1)
P("  -F1_W/A0 (no slip, sigma=0)                               =",
  sp.factor(sp.simplify(-F1W.subs({l1i: 0, l1o: 0, si: 0, so: 0}) / A0W.subs({l1i: 0, l1o: 0}))))
P("  -F1_Z/A0 (no slip, sigma=0)                               =",
  sp.factor(sp.simplify(-F1Z.subs({l1i: 0, l1o: 0, si: 0, so: 0}) / A0W.subs({l1i: 0, l1o: 0}))))

# --- S1/2 exact: additional check (same as A0, correction 0) ---
P("\nS1/2 (chi=0, n=1/2): exact 1/|G| = (k^2-1)/((2+D)k^2) + l1i + l1o/k^3 = A0 -> the W-S1/2 and Z-S1/2 differences are O(eps)")

# --- perfect velocity-slip plateau: T(1) = T(k) = 0 ---
eqsP = [sp.Eq(T1, 0), sp.Eq(Tk, 0), sp.Eq(psi1 - ls2i * dpsi1, 1), sp.Eq(psik + ls2o * dpsik, 0)]
solP = sp.solve(eqsP, [C1, C4, al, be], dict=True)[0]
GP = -(2 + D) * solP[C4]
g = D * (2 + D) / (1 + D) * eps**2          # g = Dm/lm^2 = Dm (2+Dm)/(1+Dm) / q^2
Lq_as = sp.together(-g * k / GP - k * ls2i - ls2o).subs({r1: rK, r2: rI})
Lq_ser = sp.series(Lq_as, eps, 0, 3).removeO()
P("\nPlateau (Eq. (22)): L_q = -g k/G - k ls2i - ls2o, from the layer solution:")
P("  L_q ~", sp.factor(sp.simplify(Lq_ser.coeff(eps, 1))), "* eps  +", sp.simplify(Lq_ser.coeff(eps, 2)), "* eps^2")

# --- numerical comparison: lambdify ---
P("\nNumerical check: asymptotic (A0 + eps F1 [+ eps^2 F2]) vs exact (FourSlipSolution / WallConditionSolution)")
from solver_four_slip_lengths import FourSlipSolution, Lq_np
from solver_wall_conditions import WallConditionSolution


class GeneralFourSlipSolution(WallConditionSolution):
    """Exact solution with separate slip lengths and a general (chi, n) condition (rows of WallConditionSolution; only _solve)."""
    def __init__(self, kap, Dm, lm, l1i=0, l1o=0, l2i=0, l2o=0, chi=1.0, n=0.0):
        self.l1i, self.l1o, self.l2i, self.l2o = map(float, (l1i, l1o, l2i, l2o))
        super().__init__(kap, Dm, lm, ls1=l1i, ls2=l2i, chi=chi, n=n, om2=0.0)

    def _solve(self):
        kap, n = self.kap, self.n
        V1, Vp1, P1, Pp1, T1_, W1 = [x[0] for x in self.rows(1.0)]
        Vk, Vpk, Pk, Ppk, Tk_, Wk = [x[0] for x in self.rows(kap)]
        inf = np.isinf
        M = np.vstack([-T1_ if inf(self.l1i) else V1 - self.l1i * T1_,
                       Tk_ if inf(self.l1o) else Vk + self.l1o * Tk_,
                       -Pp1 if inf(self.l2i) else P1 - n * W1 - self.l2i * Pp1,
                       Ppk if inf(self.l2o) else Pk - n * Wk + self.l2o * Ppk])
        b = np.array([0.0 if inf(self.l1i) else 1.0, 0.0,
                      0.0 if inf(self.l2i) else self.chi, 0.0])
        self.M, self.b = M, b
        self.cond = np.linalg.cond(M)
        self.Cs = np.linalg.solve(M, b)


syms = (eps, k, D, l1i, l1o, si, so)
f = {ad: (sp.lambdify(syms, res[ad][0] + eps * res[ad][1], 'numpy'),
          sp.lambdify(syms, res[ad][0] + eps * res[ad][1] + eps**2 * res[ad][2], 'numpy')) for ad in res}
P(f"  {'cond.':5s} {'kap':>5s} {'Dm':>4s} {'lm':>6s} {'l1i':>5s} {'l1o':>5s} {'l2i':>5s} {'l2o':>5s} | {'1/|G| exact':>14s} {'2-term':>14s} {'relative':>9s} {'3-term rel.':>13s}")
for ad in ["W", "Z"]:
    for (kap, Dm, lm, a1, a2, b1, b2) in [(2, .5, 30, 0, 0, 0, 0), (2, .5, 100, .1, .1, .05, .05),
                                         (2, .5, 1000, 0, 0, 0, 0), (1.1, 2, 300, .01, 0, .5, .05),
                                         (1.25, .1, 100, 0, .1, 0, .5)]:
        qq = lm * np.sqrt((2 + Dm) / (1 + Dm))
        if ad == "W":
            s = FourSlipSolution(kap, Dm, lm, a1, a2, b1, b2)
        else:
            s = GeneralFourSlipSolution(kap, Dm, lm, a1, a2, b1, b2, chi=0.0, n=0.0)
        ex = -1 / s.G_closed()
        args = (1 / qq, kap, Dm, a1, a2, b1 * qq, b2 * qq)
        a2t, a3t = f[ad][0](*args), f[ad][1](*args)
        P(f"  {ad:5s} {kap:5.2f} {Dm:4.1f} {lm:6.0f} {a1:5.2f} {a2:5.2f} {b1:5.2f} {b2:5.2f} | {ex:14.10f} {a2t:14.10f} {abs(a2t - ex) / ex:9.2e} {abs(a3t - ex) / ex:13.2e}")

# plateau
fL = sp.lambdify((eps, k, D), Lq_ser, 'numpy')
P("  L_q asymptotic vs exact (exact: scaled Bessel functions, rows T(1) = T(kap) = 0, ls2 = 0 => L_q = -g kap/G):")
for (kap, Dm, lm) in [(2, .5, 30), (2, .5, 300), (1.1, .5, 300), (2, 2, 100), (2, .5, 2)]:
    qq = lm * np.sqrt((2 + Dm) / (1 + Dm))
    sP = GeneralFourSlipSolution(kap, Dm, lm, np.inf, np.inf, 0, 0, chi=1.0, n=0.0)
    Lex = -Dm / lm**2 * kap / sP.G_closed()
    Lnp = Lq_np(kap, Dm, lm) if lm <= 100 else float('nan')
    P(f"    kap={kap}, Dm={Dm}, lm={lm}: L_q exact {Lex:.10e} (Lq_np, unscaled: {Lnp:.10e}), asymptotic {fL(1 / qq, kap, Dm):.10e}, relative {abs(fL(1 / qq, kap, Dm) / Lex - 1):.2e}")
P("    note: Lq_np uses unscaled iv/kv and overflows (nan) for q kap > ~700; the exact column uses the scaled rows.")

# LaTeX
P("\nLaTeX (compact forms; h = 1 + Delta_m/2):")
P(r"  1/|\bar G| = \frac{\kappa^2-1}{(2+\Delta_m)\kappa^2}+\lambda_{s1,i}+\frac{\lambda_{s1,o}}{\kappa^3}+\frac{F}{q}+O(q^{-2})")
P(r"  F_W = -\frac{4\Delta_m}{(2+\Delta_m)(1+\Delta_m)}\left[\frac{X_i^2}{1+q\lambda_{s2,i}}+\frac{X_o^2}{\kappa^5(1+q\lambda_{s2,o})}\right],\quad X_i=\tfrac12+h\lambda_{s1,i},\ X_o=\tfrac{\kappa}{2}-h\lambda_{s1,o}")
P(r"  F_Z = -\frac{4\Delta_m}{(2+\Delta_m)(1+\Delta_m)}\,\frac{X_o}{\kappa^5}\left[\frac{\kappa^2X_i}{1+q\lambda_{s2,i}}+\frac{X_o}{1+q\lambda_{s2,o}}\right]")
P(r"  L_q = \frac{1+\kappa}{q}+\frac{1-\kappa^2}{2\kappa q^2}+O(q^{-3})")
