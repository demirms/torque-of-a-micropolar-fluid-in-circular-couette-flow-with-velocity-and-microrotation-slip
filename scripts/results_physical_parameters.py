"""Converts published property and geometry data to the parameters of the paper: internal length 70.7 um, lambda_m of about 200 and 8e6 for a 14 mm cell, slip lengths 1e-7 to 1e-4, lambda_m = 12.7 for the geometry of Weng et al.

Paper items: Sect. 4 (internal length of the model suspension and of water, lambda_m of real devices, range of lambda_s1).

Pure conversion of literature values (typed in below as constants with their source); no network access, no PDFs.
Variables of the paper:  l = sqrt(gamma_v/kappa_v),  Dm = kappa_v/mu_v,  lm = R/l,  lm*(kappa-1) = gap/l.
Mappings (Eqs. (4)-(5), Eringen form):
  * Weng et al. (2009): eta_W = mu_v + kappa_v/2, eta_R = kappa_v/2, gamma_W = gamma_v
        -> Dm = 2 eta_v/(1 - eta_v),  l = dbar*sqrt(eta_s/(2 eta_v))   (eta_v = eta_R/eta_W, eta_s = gamma/(eta_W dbar^2))
  * Hansen et al. (2011, Eqs. (1a,b)): (eta0+etar) Lap u + 2 etar curl Omega,  2 etar (curl u - 2 Omega) + zeta Lap Omega
        -> kappa_v = 2 etar, mu_v = eta0 - etar, gamma_v = zeta

Run: python scripts/results_physical_parameters.py"""
import numpy as np

# ---------------------------------------------------------------- literature constants
# Weng et al. (2009, J. Fluid Mech. 631:343-362, p. 353): gap of the annulus dbar = 0.1 mm
DBAR = 0.1e-3  # m
# Weng et al. (2009, J. Fluid Mech. 631:343-362, pp. 353-354): control case of the model suspension
# (kerosene + iron powder, Sastry and Das 1985): eta = 2.15e-3 Pa s, gamma = 7.16e-12 kg m/s, eta_v = 1/3
WENG_ETA, WENG_GAMMA = 2.15e-3, 7.16e-12
# Weng et al. (2009, J. Fluid Mech. 631:343-362, Table 2, p. 356; Fig. 2): reference case eta_v = eta_s = 0.4
WENG_CASES = [
    ("Weng et al. (2009) control case (pp. 353-354)", 1 / 3, 1 / 3),
    ("Weng et al. (2009) reference case (Table 2, p. 356)", 0.4, 0.4),
]
# Hansen et al. (2011, Phys. Rev. E 84:036311, Table I, first row, T = 328.4 K):
# eta0 = 3.2e-4 Pa s, eta_r = 1.678e-4 Pa s, zeta = 1.01e-21 kg m/s
HANSEN_ETA0, HANSEN_ETAR, HANSEN_ZETA = 3.2e-4, 1.678e-4, 1.01e-21
# Medina-Banuelos et al. (2017, J. Rheol. 61:1007-1022): Couette cell, inner radius 14 mm, outer radius 15 mm
MEDINA_RI, MEDINA_RO = 14e-3, 15e-3  # m
# Neto et al. (2005, Rep. Prog. Phys. 68:2859-2897, p. 2871): measured slip lengths of Newtonian liquids range
# from "a few nanometres to a few micrometres"
NETO_B1_MIN, NETO_B1_MAX = 1e-9, 3e-6  # m

print("=" * 78)
print("Literature parameters -> l, Delta_m, lambda_m")
print("=" * 78)

rows = []
for name, ev, es in WENG_CASES:
    Dm = 2 * ev / (1 - ev)
    ell = DBAR * np.sqrt(es / (2 * ev))
    rows.append((name, ell, Dm))
    print(f"{name}: eta_v={ev:.4f}, eta_s={es:.4f} -> Delta_m={Dm:.4f}, l={ell*1e6:.2f} um, "
          f"dbar/l=lambda_m(kappa-1)={DBAR/ell:.4f}")

# Direct dimensional check
ev = 1 / 3
kap = 2 * ev * WENG_ETA      # kappa_v = 2 eta_R = 2 eta_v eta_W
mu = WENG_ETA - kap / 2
print(f"  dimensional check (pp. 353-354): kappa_v={kap:.4e} Pa s, mu_v={mu:.4e} Pa s, Delta_m={kap/mu:.4f}, "
      f"l=sqrt(gamma/kappa_v)={np.sqrt(WENG_GAMMA/kap)*1e6:.2f} um")

kap = 2 * HANSEN_ETAR
mu = HANSEN_ETA0 - HANSEN_ETAR
ell_h = np.sqrt(HANSEN_ZETA / kap)
rows.append(("Hansen et al. (2011) water (Table I, first row)", ell_h, kap / mu))
print(f"Hansen et al. (2011) Table I (first row): kappa_v={kap:.4e}, mu_v={mu:.4e} -> Delta_m={kap/mu:.4f}, "
      f"l=sqrt(zeta/(2 eta_r))={ell_h*1e9:.3f} nm; l_c=sqrt(zeta/eta_r)={np.sqrt(HANSEN_ZETA/HANSEN_ETAR)*1e9:.3f} nm")

# Devices
print("\nDevice scales -> lambda_m = R/l and lambda_m(kappa-1) = gap/l")
devices = [
    ("Weng et al. (2009) computation geometry zeta=0.9 (R1 = zeta*dbar/(1-zeta))", 0.9 * DBAR / 0.1, 1 / 0.9),
    ("Medina-Banuelos et al. (2017) Couette cell (R_i=14 mm, R_o=15 mm)", MEDINA_RI, MEDINA_RO / MEDINA_RI),
]
ells = [("l=70.7 um (Weng et al. model suspension)", 70.71e-6),
        (f"l={ell_h*1e9:.2f} nm (Hansen et al. water)", ell_h)]
print(f"{'device':74s} {'R [mm]':>8s} {'kappa':>7s} | " + " | ".join(f"lambda_m, lambda_m(kappa-1) [{e[0][:10]}]" for e in ells))
for name, R, k in devices:
    s = f"{name:74s} {R*1e3:8.3f} {k:7.4f} | "
    s += " | ".join(f"{R/e:10.3g}, {R*(k-1)/e:9.3g}" for _, e in ells)
    print(s)
print("Measured slip length b1 of Newtonian liquids: 'a few nanometres to a few micrometres' "
      "(Neto et al. 2005, p. 2871) -> lambda_s1 = b1/R:")
for R in (0.9e-3, 14e-3):
    print(f"  R={R*1e3:.1f} mm: b1=1 nm -> lambda_s1={NETO_B1_MIN/R:.2e};  b1=3 um -> lambda_s1={NETO_B1_MAX/R:.2e}")
