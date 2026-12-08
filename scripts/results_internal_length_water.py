"""Internal length of water from the molecular-dynamics values of Hansen et al. (2011, Table I), l = 1.7 nm at 328 K, with the mapping of their coefficients to the micropolar ones.

Paper items: Sect. 4 (internal length of water, 1.7 nm at 328 K).

Question: is l = 1.7 nm in the first row of the table, with l = sqrt(gamma_v/kappa_v) as defined in the paper,
or is it l_c/sqrt(2) = 1.77 nm? Hansen et al. define l_c = sqrt(zeta/eta_r); the l of the paper is defined differently.
Step 1 (sympy): equate the coefficients of Hansen et al. Eqs. (1a)-(1b) with Eqs. (4)-(5) of the paper.
Step 2 (numbers): from Hansen et al. Table I (eta_0, eta_r, zeta) compute l, l_c, l_c/sqrt(2) and Delta_m = kappa_v/mu_v.

Run: python scripts/results_internal_length_water.py"""
import math
import sympy as sp

eta0, etar, zeta, mu, kap, gam = sp.symbols('eta0 eta_r zeta mu_v kappa_v gamma_v', positive=True)
# Hansen et al. (2011, Phys. Rev. E 84:036311, Eqs. (1a)-(1b)):
#   (1a): (eta0+etar) lap u + 2 etar rot w ;  (1b): 2 etar (rot u - 2 w) + zeta lap w
# Paper Eq. (4): (mu_v+kappa_v) lap v + kappa_v rot w ;  Eq. (5): gamma_v lap w + kappa_v (rot v - 2 w)
sol = sp.solve([sp.Eq(mu+kap, eta0+etar), sp.Eq(kap, 2*etar), sp.Eq(gam, zeta)], [mu, kap, gam], dict=True)[0]
print("Mapping:", sol)
ell = sp.simplify(sp.sqrt(gam/kap).subs(sol)); lc = sp.sqrt(zeta/etar)
print("ell / l_c =", sp.simplify(ell/lc))
print("Newtonian limit mu_v + kappa_v/2 =", sp.simplify((mu+kap/2).subs(sol)), "(must equal eta0)")
# Hansen et al. (2011, Phys. Rev. E 84:036311, Table I): rows (T [K], eta_0 [1e-4 Pa s], zeta [1e-21 kg m/s]);
# eta_r = 1.678e-4 Pa s (same value in all rows)
etar_v = 1.678e-4
rows = [(328.4, 3.2, 1.01), (335.0, 2.5, 0.80), (331.7, 2.9, 0.93), (321.4, 4.1, 1.31), (327.6, 3.3, 1.07),
        (312.8, 5.2, 1.65), (316.4, 4.8, 1.52)]
for T, e0, z in rows:
    e0 *= 1e-4
    z *= 1e-21
    k = 2*etar_v
    m = e0 - etar_v
    print(f"T={T:6.1f} K  l=sqrt(zeta/(2 eta_r))={math.sqrt(z/k)*1e9:.3f} nm  l_c=sqrt(zeta/eta_r)={math.sqrt(z/etar_v)*1e9:.3f} nm  l_c/sqrt2={math.sqrt(z/etar_v)*1e9/math.sqrt(2):.3f} nm  Delta_m=kappa/mu={k/m:.3f}")
print("rounded l_c=2.5 nm -> 2.5/sqrt2 =", round(2.5/math.sqrt(2), 3), "nm (rounding artefact)")
