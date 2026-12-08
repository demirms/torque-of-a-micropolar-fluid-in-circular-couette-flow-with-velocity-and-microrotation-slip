"""Vectorised closed-form solver of the linear system (19) over a grid of slip lengths (lambda_s1, lambda_s2).

Paper items: Eq. (19), Eq. (21), Eq. (27)-(28) (power shares), data of Fig. 3.

Wall condition psi_w = angular velocity of the wall (the condition of the paper), fixed outer cylinder,
equal slip lengths at the two walls. The rows of system (19) do not depend on the slip lengths, so the
4x4 systems are solved in one batch over the whole grid. Imported by fig3_torque_map_regimes,
results_small_slip_statements, check_numerical_limits_and_sensitivities and
check_numerical_power_balance_scans.

Dimensionless quantities returned by solve_grid:
  G = -(2+Dm) C4 ; v(1), v(kap), psi(1), psi(kap), T(1), T(kap), psi'(1), psi'(kap)
  power shares (P = -G):  Dv/P = ls1 [T(1)^2 + kap T(kap)^2]/P            (velocity slip, walls)
                          Dc/P = g ls2 [psi'(1)^2 + kap psi'(kap)^2]/P    (microrotation slip, walls)
                          Db/P = 1 - Dv/P - Dc/P                          (bulk)
  By identity (30), Dv/P = -d ln|G|/d ln ls1 and Dc/P = -d ln|G|/d ln ls2.
"""
import numpy as np

from solver_closed_form import scaled_bessel_basis


def basis_rows(kap, Dm, lm, r):
    """Rows V, V', Psi, Psi', T of Eqs. (18) and (14) (arrays in r, four columns)."""
    a = Dm / (1 + Dm); q = lm * np.sqrt((2 + Dm) / (1 + Dm)); c0 = (1 + Dm) / (2 + Dm)
    r = np.atleast_1d(np.asarray(r, float))
    I0, I1, K0, K1 = scaled_bessel_basis(r, q, kap)
    z = np.zeros_like(r)
    V = np.stack([c0 * r, a / q * I1, -a / q * K1, 1 / r], -1)
    Vp = np.stack([c0 + z, a * (I0 - I1 / (q * r)), a * (K0 + K1 / (q * r)), -1 / r**2], -1)
    P = np.stack([c0 + z, I0, K0, z], -1)
    Pp = np.stack([z, q * I1, -q * K1, z], -1)
    T = (1 + Dm) * Vp - V / r[:, None] - Dm * P
    return V, Vp, P, Pp, T


def solve_grid(kap, Dm, lm, L1, L2, rprof=None):
    """L1, L2: arrays of the same shape (lambda_s1, lambda_s2); returns a dictionary of derived
    quantities for every point and the constants C (shape + (4,))."""
    L1 = np.asarray(L1, float); L2 = np.asarray(L2, float)
    sh = L1.shape; l1 = L1.ravel(); l2 = L2.ravel()
    V1, _, P1, Pp1, T1 = [x[0] for x in basis_rows(kap, Dm, lm, 1.0)]
    Vk, _, Pk, Ppk, Tk = [x[0] for x in basis_rows(kap, Dm, lm, kap)]
    M = np.empty((l1.size, 4, 4))
    M[:, 0] = V1 - l1[:, None] * T1
    M[:, 1] = Vk + l1[:, None] * Tk
    M[:, 2] = P1 - l2[:, None] * Pp1
    M[:, 3] = Pk + l2[:, None] * Ppk
    b = np.array([1.0, 0.0, 1.0, 0.0])
    C = np.linalg.solve(M, np.broadcast_to(b, (l1.size, 4))[..., None])[..., 0]
    g = Dm / lm**2
    G = -(2 + Dm) * C[:, 3]
    t1, tk = C @ T1, C @ Tk
    d1, dk = C @ Pp1, C @ Ppk
    P = -G
    Dv = l1 * (t1**2 + kap * tk**2)
    Dc = g * l2 * (d1**2 + kap * dk**2)
    out = dict(G=G, v1=C @ V1, vk=C @ Vk, psi1=C @ P1, psik=C @ Pk, T1=t1, Tk=tk, dpsi1=d1, dpsik=dk,
               Dv=Dv / P, Dc=Dc / P, Db=1 - Dv / P - Dc / P, cupl1=g * d1 / G, cuplk=g * kap * dk / G)
    if rprof is not None:
        Pr = basis_rows(kap, Dm, lm, rprof)[2]
        psi = C @ Pr.T
        out["minpsi"] = psi.min(axis=1)
        out["rmin"] = rprof[np.argmin(psi, axis=1)]
    return {k: v.reshape(sh) for k, v in out.items()}, C.reshape(sh + (4,))


PARAMETER_SETS = {  # name: (kap, Dm, lm)
    "D05_l2": (2.0, 0.5, 2.0),
    "D2_l2": (2.0, 2.0, 2.0),
    "D5_l2": (2.0, 5.0, 2.0),
    "D05_l05": (2.0, 0.5, 0.5),
    "D05_l10": (2.0, 0.5, 10.0),
}
