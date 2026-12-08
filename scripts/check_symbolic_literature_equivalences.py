"""SymPy equivalences with the cited sources: Weng et al. (2009) parameters versus q and a, the Newtonian slip torque of Yoshimura and Prud'homme versus Eq. (24), and the geometry lambda_m = 12.7.

Paper items: Sect. 3.3 (parameter mapping of Weng et al.: Delta_m = 2 eta_v/(1-eta_v), lambda_m^2 = (2 eta_v/eta_s) zeta^2/(1-zeta)^2, kappa = 1/zeta), Eq. (24) with Delta_m = 0 (Newtonian slip torque), Eq. (16) (a = Delta_m/(1+Delta_m)), Eq. (17) (q), Sect. 4 (lambda_m = 12.7 for R = 0.9 mm, gap 0.1 mm; lambda_m about 200 and 8e6 for R = 14 mm)

Citation checks. For known items, shows with SymPy that they are equivalent to the cited source:
(1) Weng et al. (2009), Eq. (21): k R versus q of Eq. (17);
(2) 2 eta_v/(1+eta_v) versus a of Eq. (16);
(3) the mapping of Sect. 3.3: Delta_m = 2 eta_v/(1-eta_v), lambda_m^2 = (2 eta_v/eta_s) zeta^2/(1-zeta)^2,
    kappa = 1/zeta, with eta = mu_v + kappa_v/2, eta_R = kappa_v/2, eta_v = eta_R/eta, eta_s = gamma_v/(eta d^2),
    d = R (kappa - 1), zeta = 1/kappa;
(4) Yoshimura and Prud'homme (1988), Eqs. (2)-(4) (Newtonian fluid with a linear Navier slip law) versus the
    Newtonian slip torque, Eq. (24) with Delta_m = 0;
(5) the geometry of the computations of Weng et al. (R = 0.9 mm, gap 0.1 mm, kappa = 1.11) and the laboratory
    cell with R = 14 mm: lambda_m = R/ell for ell = 70.7 um and for water.

Run: python scripts/check_symbolic_literature_equivalences.py
"""
import sympy as sp

mu, kv, gam, R, kap, Om, b1i, b1o = sp.symbols('mu_v kappa_v gamma_v R kappa Omega beta1i beta1o', positive=True)
Dm = kv / mu
# Weng mapping: eta = mu_v + kv/2, etaR = kv/2, etav = etaR/eta, etas = gam/(eta d^2)
eta = mu + kv / 2
etaR = kv / 2
d = R * (kap - 1)
etav = etaR / eta
etas = gam / (eta * d**2)
k = sp.sqrt(etav / (etas * (1 + etav))) * 2 / d          # Weng Eq. (21): k = [etav/(etas(1+etav))]^{1/2} 2/d
q2 = (kv * R**2 / gam) * (2 + Dm) / (1 + Dm)             # q^2 of Eq. (17)
print('(1) k^2 R^2 - q^2 =', sp.simplify((k * R)**2 - q2))      # expected 0 (k is taken with R1, not R2)
a = Dm / (1 + Dm)
print('(2) 2etav/(1+etav) - a =', sp.simplify(2 * etav / (1 + etav) - a))
# (3) mapping of Sect. 3.3
zeta = 1 / kap
lm2 = kv * R**2 / gam                                    # lambda_m^2 of Eq. (11)
print('(3) Delta_m - 2 etav/(1-etav) =', sp.simplify(Dm - 2 * etav / (1 - etav)))
print('(3) lambda_m^2 - (2 etav/etas) zeta^2/(1-zeta)^2 =', sp.simplify(lm2 - (2 * etav / etas) * zeta**2 / (1 - zeta)**2))
print('(3) kappa - 1/zeta =', sp.simplify(kap - 1 / zeta))
# (4) Yoshimura and Prud'homme, Eqs. (2)-(4): Om = Om_s + Om_F ; Om_s = us(tauC)/(kap R) + us(tauB)/R ; us = tau/beta
G = sp.symbols('G', positive=True)   # Gamma/(2 pi L)
tauB = G / R**2
tauC = G / (kap * R)**2
Om_s = (tauC / b1o) / (kap * R) + (tauB / b1i) / R
Om_F = (tauB - tauC) / (2 * mu)      # Om_F = int gammadot/(2 tau) dtau, gammadot = tau/mu
Om_tot = Om_s + Om_F
lam_i = mu / (b1i * R)
lam_o = mu / (b1o * R)
inv = (kap**2 - 1) / (2 * kap**2) + lam_i + lam_o / kap**3
# |Gbar| = G/(mu Om R^2) with Om = Om_tot => 1/|Gbar| = mu R^2 Om_tot/G
print('(4) 1/|G| (Yoshimura and Prud\'homme, Eqs. 2-4) - Eq. (24) with Dm = 0 =', sp.simplify(mu * R**2 * Om_tot / G - inv))
# (5) Weng geometry and constants
phi = sp.Rational(222, 1000)
eta_w = sp.Float('2.15e-3')
gam_w = sp.Float('7.16e-12')
etaR_w = 1.5 * eta_w * phi
kv_w = 2 * etaR_w
ell = sp.sqrt(gam_w / kv_w)
R1 = sp.Float('0.9e-3')
lm = R1 / ell
kp = 1 / sp.Float('0.9')
print('(5) ell[um] =', float(ell * 1e6), ' lambda_m =', float(lm), ' lambda_m(kappa-1) =', float(lm * (kp - 1)),
      ' Delta_m(eta_v=1/3) =', float(2 * sp.Rational(1, 3) / (1 - sp.Rational(1, 3))), ' Delta_m(0.4) =', float(2 * 0.4 / 0.6))
print('(5) lambda_m(14 mm / 70.7 um) =', 14e-3 / 70.71e-6, '  (14 mm / 1.735 nm) =', 14e-3 / 1.735e-9, ' (14 mm / 1.7 nm) =', 14e-3 / 1.7e-9)
