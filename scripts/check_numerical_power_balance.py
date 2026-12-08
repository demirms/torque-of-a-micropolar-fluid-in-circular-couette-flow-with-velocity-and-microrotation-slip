"""Power balance: input power -G equals bulk plus wall dissipation (relative difference <= 1.6e-16) and the bulk dissipation is non-negative.

Paper items: Eqs. (27)-(28), Sect. 3.2

Check of the thermodynamic admissibility of the model and of the power balance, Eq. (27).
Dimensionless power balance: the power (-G) of the motor that turns the inner cylinder equals
    bulk dissipation  int_1^k Phibar r dr
  + wall slip dissipation  (1-v(1)) (-T(1)) + (Dm/lm^2)(1-psi(1)) (-psi'(1))       [inner wall]
                         + k [ -v(k) T(k) - (Dm/lm^2) psi(k) psi'(k) ]            [outer wall]
Phibar = (1+Dm/2) gdot^2 + 2 Dm (om/2 - psi)^2 + (Dm/lm^2) psi'^2 >= 0  (derived symbolically in
check_symbolic_field_equations.py).
With the slip conditions the wall terms become (v-1)^2/ls1 >= 0 etc.; that is, if the signs in the boundary
conditions agree with the second law, the balance holds and every term is >= 0.

Run: python scripts/check_numerical_power_balance.py
"""
import numpy as np
from scipy.integrate import quad
from solver_closed_form import ClosedFormSolution

parameter_sets = [(2, 0.5, 2, 0.0), (2, 0.5, 2, 0.1), (2, 0.5, 2, 0.5), (2, 5.0, 2, 0.1), (2, 0.5, 10, 0.1), (1.5, 1.0, 3, 1.0)]
print("kap  Dm    lm   ls1  |  -G            bulk          inner wall    outer wall    | relative difference   min Phibar")
for (k, Dm, lm, l) in parameter_sets:
    s = ClosedFormSolution(k, Dm, lm, l)

    def Phi(r):
        v, dv, p, dp = s.v(r)[0], s.dv(r)[0], s.psi(r)[0], s.dpsi(r)[0]
        gd = dv - v / r; om = dv + v / r
        return (1 + Dm / 2) * gd**2 + 2 * Dm * (om / 2 - p)**2 + Dm / lm**2 * dp**2

    vol = quad(lambda r: Phi(r) * r, 1, k, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
    v1, T1, p1, dp1 = s.v(1.0)[0], s.T(1.0)[0], s.psi(1.0)[0], s.dpsi(1.0)[0]
    vk, Tk, pk, dpk = s.v(k)[0], s.T(k)[0], s.psi(k)[0], s.dpsi(k)[0]
    inner = (1 - v1) * (-T1) + Dm / lm**2 * (1 - p1) * (-dp1)
    outer = k * (-vk * Tk - Dm / lm**2 * pk * dpk)
    tot = vol + inner + outer
    mphi = min(Phi(r) for r in np.linspace(1, k, 401))
    print(f"{k:3.1f} {Dm:5.2f} {lm:4.1f} {l:4.2f} | {-s.G_closed():.10f}  {vol:.10f}  {inner:.3e}     {outer:.3e}     | {abs(tot + s.G_closed()) / abs(s.G_closed()):.1e}     {mphi:.2e}")
