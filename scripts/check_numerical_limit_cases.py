"""Newtonian and no-slip limits of the closed form, including the classical torque -2 kappa^2/(kappa^2-1) = -8/3.

Paper items: Eq. (24), Sect. 3.1 (limiting cases)

Check of the limit statements of Sect. 3.1:
    (a) No-slip + Newtonian limit (Dm -> 0, ls1 = ls2 = 0): classical Couette flow
        v = A r + B/r, A = -1/(k^2-1), B = k^2/(k^2-1); G -> -2k^2/(k^2-1) = -8/3.
    (b) Newtonian + slip (Dm -> 0, ls1 > 0): closed form of Eq. (24) with Dm = 0.
    (c) No-slip (ls1 = ls2 = 0): v(1)=1, v(k)=0, psi(1)=1, psi(k)=0.
    (d) Large slip (ls1 -> inf, ls2 = Dm ls1): G -> 0 and v -> c r (rigid body).
        Leading order (derived in this script): v = c r, psi = c,
        c = (1 + 1/lm^2) / (1 + 1/lm^2 + k^3 + k/lm^2),  ls1*G -> -(1-c)(1+1/lm^2).

Run: python scripts/check_numerical_limit_cases.py
"""
import numpy as np
from solver_closed_form import ClosedFormSolution

K, LM = 2.0, 2.0
RG = np.linspace(1, K, 2001)
A0, B0 = -1 / (K**2 - 1), K**2 / (K**2 - 1)
vC = A0 * RG + B0 / RG

print("(a) No slip, Dm -> 0: max|v - v_Couette|, G and its difference from -8/3")
for Dm in [1e-2, 1e-4, 1e-6, 1e-8]:
    s = ClosedFormSolution(K, Dm, LM, 0.0, 0.0)
    print(f"   Dm={Dm:7.0e}: max|dv|={np.max(abs(s.v(RG) - vC)):.2e}   G={s.G_closed():.10f}   G+8/3={s.G_closed() + 8/3:.2e}   (G+8/3)/Dm={(s.G_closed() + 8/3)/Dm:.4f}")

print("\n(b) Newtonian + slip (Dm = 1e-8, ls2 = Dm ls1): Newtonian closed form with Navier slip")
for l in [0.05, 0.1, 0.2, 0.5, 1.0, 10.0]:
    M = np.array([[1, 1 + 2 * l], [K, 1 / K - 2 * l / K**2]]); A_, B_ = np.linalg.solve(M, [1, 0])
    s = ClosedFormSolution(K, 1e-8, LM, l)
    GN = -2 * K**3 / ((K + 1) * (2 * K**2 * l + K**2 - 2 * K * l - K + 2 * l))
    print(f"   ls1={l:5.2f}: max|v - (A r + B/r)|={np.max(abs(s.v(RG) - (A_*RG + B_/RG))):.2e}   G={s.G_closed():.8f}  G_Newton(closed form)={GN:.8f}")

print("\n(c) No-slip boundary values (Dm=0.5, lm=2)")
s = ClosedFormSolution(K, 0.5, LM, 0.0, 0.0)
print(f"   v(1)={s.v(1.0)[0]:.15f}  v(k)={s.v(K)[0]:.2e}  psi(1)={s.psi(1.0)[0]:.15f}  psi(k)={s.psi(K)[0]:.2e}")

print("\n(d) Large slip (Dm=0.5, lm=2, ls2 = Dm ls1)")
for Dm in [0.5, 2.0]:
    c = (1 + 1 / LM**2) / (1 + 1 / LM**2 + K**3 + K / LM**2)
    print(f"   Dm={Dm}: leading-order c = {c:.8f},  ls1*G -> {-(1 - c) * (1 + 1 / LM**2):.8f}")
    for l in [1.0, 10.0, 100.0, 1e3, 1e4]:
        s = ClosedFormSolution(K, Dm, LM, l)
        v = s.v(RG); p = s.psi(RG)
        print(f"     ls1={l:8.0f}: G={s.G_closed():.3e}  ls1*G={l * s.G_closed():.6f}  max|v - c r|={np.max(abs(v - c * RG)):.2e}  "
              f"max|psi - c|={np.max(abs(p - c)):.2e}  v(1)={v[0]:.5f} v(k)={v[-1]:.5f}")
print("   Note: c is independent of Dm (at leading order); with ls2 = Dm ls1 the ratio Dm/ls2 = 1/ls1.")
