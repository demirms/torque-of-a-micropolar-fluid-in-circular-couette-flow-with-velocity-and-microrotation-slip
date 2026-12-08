"""Pressure from the radial momentum balance: Gauss-Legendre quadrature of the closed-form field versus direct integration of dP/dr, and the Newtonian no-slip closed form.

Paper items: Sect. 2 (pressure from the radial momentum balance, below Eq. (13))

For the steady azimuthal flow without body force the radial momentum balance is dp/dr = rho v^2/r. In dimensionless form
    P(r) = [p(r) - p(1)] / (rho Omega^2 R^2) = int_1^r v(s)^2/s ds ,   dP/dr = v(r)^2/r .
Three comparisons, for three sets of the micropolar parameters (Dm, lm, ls1; ls2 = Dm ls1):
(i)   Gauss-Legendre quadrature of the closed-form velocity (solver_closed_form.pressure_integral);
(ii)  direct integration of dP/dr = v^2/r (solve_ivp, DOP853, rtol 1e-12, atol 1e-14);
(iii) in the Newtonian no-slip limit (Dm = 1e-10, ls1 = ls2 = 0) the closed form
         int_1^r (A s + B/s)^2/s ds = A^2 (r^2-1)/2 + 2AB ln r + B^2 (1 - 1/r^2)/2,  A = -1/3, B = 4/3  (kappa = 2).

Run: python scripts/check_numerical_pressure.py
"""
import numpy as np
from scipy.integrate import solve_ivp
from solver_closed_form import ClosedFormSolution, pressure_integral

K = 2.0
rr = np.linspace(1, K, 11)
for (Dm, lm, l) in [(0.5, 2, 0.1), (5.0, 10, 0.5), (0.5, 2, 0.0)]:
    s = ClosedFormSolution(K, Dm, lm, l)
    Pq = pressure_integral(s, rr)
    sol = solve_ivp(lambda r, y: [s.v(r)[0]**2 / r], (1, K), [0.0], method="DOP853", rtol=1e-12, atol=1e-14, t_eval=rr)
    print(f"Dm={Dm}, lm={lm}, ls1={l}: P(kappa) = {Pq[-1]:.10f}   max|P_quad - P_ivp| = {np.max(abs(Pq - sol.y[0])):.1e}   P monotonically increasing: {np.all(np.diff(Pq) > 0)}")

A, B = -1 / 3, 4 / 3
s = ClosedFormSolution(K, 1e-10, 2, 0.0, 0.0)
Pex = A**2 * (rr**2 - 1) / 2 + 2 * A * B * np.log(rr) + B**2 * (1 - 1 / rr**2) / 2
print(f"Newtonian, no slip (Dm=1e-10): max|P_quad - P_closed| = {np.max(abs(pressure_integral(s, rr) - Pex)):.1e},  P(kappa) = {Pex[-1]:.10f}")
