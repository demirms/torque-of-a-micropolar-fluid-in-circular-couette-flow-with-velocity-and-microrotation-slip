"""Power balance and sign of the wall dissipation for each microrotation wall condition over 8820 parameter sets; co-rotation torque +0.474 for zero wall microrotation.

Paper items: Eqs. (27)-(28) (power balance); Sect. 3.2 (wall dissipation of indefinite sign for zero wall microrotation and spin conditions below half the vorticity); Sect. 4 (co-rotation torque +0.474 for zero wall microrotation, torque increasing with microrotation slip in part of the parameter range).

Mechanical power balance and the sign of the wall (interface) dissipation (second law) for each microrotation
wall condition psi_w = chi*Omega_w + n*omega_w.
Wall conditions (label: (chi, n)):
    Z    : (0, 0)      psi_w = 0
    S1/2 : (0, 1/2)    spin condition, n = 1/2
    S1/4 : (0, 1/4)    spin condition, n = 1/4
    W    : (1, 0)      psi_w = Omega_w (the wall condition of the paper)
    F1/4 : (1/2, 1/4)  frame-indifferent family chi = 1 - 2n with n = 1/4
Dimensionless power balance (shown identical with SymPy in check_symbolic_wall_condition.py):
    P_motor = -G (1 - om2) = int_1^k Phibar r dr + D_in + D_out
    D_in  = T(1)(v(1)-1) + g psi'(1)(psi(1)-1)                        [inner wall, Omega_w = 1]
    D_out = k[-T(k)(v(k)-om2 k) - g psi'(k)(psi(k)-om2)]               [outer wall, Omega_w = om2]
    g = Dm/lm^2. After substituting the boundary conditions:
    D_in  = ls1 T1^2 + g[ls2 psi1'^2 + psi1'(chi + n om1 - 1)]
    D_out = k{ls1 Tk^2 + g[ls2 psik'^2 - psik'(chi om2 + n omk - om2)]}
The velocity-slip term ls1 T^2 is >= 0 independently of the sign of the slip. The microrotation term
(except for the wall-rotation condition W) has no definite sign; the second law requires D_in >= 0 and
D_out >= 0 (no energy accumulates at the interface; the entropy production of an isothermal interface = D/T >= 0).
    1) Numerical closure of the power balance (quad) for selected sets.
    2) Parameter scan: kap x Dm x lm x ls1 x ls2 (rule ls2 = Dm ls1 and fixed ls2),
       om2 = 0 (fixed outer cylinder) and om2 = 0.5, -1. The fraction with D < 0 and the smallest value are
       reported.
    3) Variation of the wall terms with ls1 for the reference case (kap=2, Dm=0.5, lm=2).
    4) Near co-rotation (om2 = 0.9, 0.99, 1): motor power and bulk dissipation.
The module is import-safe: the grid constants and wall_terms() are imported by
check_numerical_wall_dissipation_extended.py, and the scan runs only when this file is executed. The
console lines of section 2 are parsed by that script.

Run: python scripts/check_numerical_wall_dissipation_sign.py
"""
import itertools
import numpy as np
from scipy.integrate import quad
from solver_wall_conditions import WallConditionSolution

KOS = {"Z": (0.0, 0.0), "S1/2": (0.0, 0.5), "S1/4": (0.0, 0.25), "W": (1.0, 0.0), "F1/4": (0.5, 0.25)}

# scan grid of section 2
KAP = [1.1, 1.25, 1.5, 2.0, 3.0, 5.0]
DM = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
LM = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
LS1 = [0.0, 0.01, 0.1, 0.5, 1.0, 10.0]
LS2 = ["rule", 0.0, 0.05, 0.5, 5.0]
TOL = 1e-12


def wall_terms(s):
    """Wall dissipation (D_in(v), D_in(c), D_out(v), D_out(c)): velocity and couple-stress parts."""
    k, g, om2 = s.kap, s.Dm / s.lm**2, s.om2
    v1, T1, p1, d1 = s.v(1.0)[0], s.T(1.0)[0], s.psi(1.0)[0], s.dpsi(1.0)[0]
    vk, Tk, pk, dk = s.v(k)[0], s.T(k)[0], s.psi(k)[0], s.dpsi(k)[0]
    Din_v, Din_c = T1 * (v1 - 1), g * d1 * (p1 - 1)
    Dout_v, Dout_c = k * (-Tk * (vk - om2 * k)), k * (-g * dk * (pk - om2))
    return Din_v, Din_c, Dout_v, Dout_c


def bulk_dissipation(s):
    Dm, lm = s.Dm, s.lm

    def Phi(r):
        v, dv, p, dp = s.v(r)[0], s.dv(r)[0], s.psi(r)[0], s.dpsi(r)[0]
        gd, om = dv - v / r, dv + v / r
        return ((1 + Dm / 2) * gd**2 + 2 * Dm * (om / 2 - p)**2 + Dm / lm**2 * dp**2) * r
    return quad(Phi, 1, s.kap, epsabs=1e-14, epsrel=1e-13, limit=200)[0]


def main():
    print("1) Closure of the power balance: |P_motor - (bulk + D_in + D_out)| / P_motor")
    print(" cond      kap  Dm   lm   ls1  ls2   om2 |  P_motor      bulk        D_in(v)     D_in(c)      D_out(v)    D_out(c)     | relative difference")
    for (kap, Dm, lm, ls1, ls2, om2) in [(2, 0.5, 2, 0.0, 0.0, 0), (2, 0.5, 2, 0.1, 0.05, 0), (2, 0.5, 2, 0.5, 0.25, 0),
                                         (2, 5, 2, 0.1, 0.5, 0), (1.25, 4 / 3, np.sqrt(32), 0, 0, 0.5), (2, 0.5, 10, 0.1, 0.05, -1)]:
        for name, (chi, n) in KOS.items():
            s = WallConditionSolution(kap, Dm, lm, ls1, ls2, chi, n, om2)
            P = -s.G_closed() * (1 - om2)
            vol = bulk_dissipation(s); a1, a2, b1, b2 = wall_terms(s)
            print(f" {name:9s} {kap:4.2f} {Dm:4.2f} {lm:5.2f} {ls1:4.2f} {ls2:4.2f} {om2:5.2f} | {P:+.4e}  {vol:+.4e}  {a1:+.3e}  {a2:+.3e}  {b1:+.3e}  {b2:+.3e} | {abs(P - vol - a1 - a2 - b1 - b2) / abs(P):.1e}")

    print("\n2) Scan: cases with wall dissipation D_in, D_out < 0")
    for om2 in [0.0, 0.5, -1.0]:
        print(f"\n om2 = {om2}  (scan size {len(KAP) * len(DM) * len(LM) * len(LS1) * len(LS2)} sets / condition)")
        print("  cond       | D_in<0 fraction  min D_in (param)                              | D_out<0 fraction  min D_out (param)                            | min(ls1 T^2 terms)")
        for name, (chi, n) in KOS.items():
            Nin = Nout = Ntot = 0; mn_in = (np.inf, None); mn_out = (np.inf, None); mv = np.inf
            for kap, Dm, lm, ls1, l2 in itertools.product(KAP, DM, LM, LS1, LS2):
                ls2 = Dm * ls1 if l2 == "rule" else l2
                s = WallConditionSolution(kap, Dm, lm, ls1, ls2, chi, n, om2)
                a1, a2, b1, b2 = wall_terms(s)
                Din, Dout = a1 + a2, b1 + b2
                Ntot += 1
                # scale: relative to P_motor (to separate numerical zeros)
                P = abs(s.G_closed() * (1 - om2)) + 1e-300
                if Din < -TOL * max(1.0, P):
                    Nin += 1
                if Dout < -TOL * max(1.0, P):
                    Nout += 1
                if Din / P < mn_in[0]:
                    mn_in = (Din / P, (kap, Dm, lm, ls1, ls2))
                if Dout / P < mn_out[0]:
                    mn_out = (Dout / P, (kap, Dm, lm, ls1, ls2))
                mv = min(mv, a1, b1)

            def fm(t):
                return "kap=%.2f Dm=%.2f lm=%.1f ls1=%.2f ls2=%.2f" % t[1] if t[1] else "-"
            print(f"  {name:9s}  | {Nin / Ntot:6.3f}       {mn_in[0]:+.3e} ({fm(mn_in)}) | {Nout / Ntot:6.3f}        {mn_out[0]:+.3e} ({fm(mn_out)}) | {mv:+.2e}")

    print("\n3) Reference case (kap=2, Dm=0.5, lm=2, om2=0): wall terms / P_motor, ls2 = Dm ls1 and ls2 = 0.05")
    print("  cond       ls1   ls2  |  D_in(v)/P   D_in(c)/P   D_out(v)/P  D_out(c)/P  | psi(1)-1   psi(2)-0  psi'(1)    psi'(2)")
    for name, (chi, n) in KOS.items():
        for ls1 in [0.0, 0.05, 0.1, 0.5, 1.0]:
            for ls2 in [0.5 * ls1, 0.05]:
                s = WallConditionSolution(2.0, 0.5, 2.0, ls1, ls2, chi, n, 0.0)
                P = -s.G_closed(); a1, a2, b1, b2 = wall_terms(s)
                flag = "  <-- NEGATIVE" if min(a1 + a2, b1 + b2) < -1e-12 else ""
                print(f"  {name:9s} {ls1:4.2f} {ls2:5.3f} | {a1 / P:+.3e}  {a2 / P:+.3e}  {b1 / P:+.3e}  {b2 / P:+.3e} | {s.psi(1.0)[0] - 1:+.4f}  {s.psi(2.0)[0]:+.4f}  {s.dpsi(1.0)[0]:+.4f}  {s.dpsi(2.0)[0]:+.4f}{flag}")

    print("\n4) Near co-rotation (om2 = 0.9, 0.99, 1): motor power P = -G(1-om2) and bulk dissipation (kap=2, Dm=0.5, lm=2, ls1=0.1, ls2=0.05)")
    print("  cond       om2   |  G            P_motor       bulk         D_in+D_out    | comment")
    for name, (chi, n) in KOS.items():
        for om2 in [0.9, 0.99, 1.0]:
            s = WallConditionSolution(2.0, 0.5, 2.0, 0.1, 0.05, chi, n, om2)
            P = -s.G_closed() * (1 - om2); vol = bulk_dissipation(s); a1, a2, b1, b2 = wall_terms(s)
            comment = "P < bulk: the interfaces produce net energy (second-law violation)" if a1 + a2 + b1 + b2 < -1e-12 else "consistent"
            print(f"  {name:9s} {om2:4.2f}  | {s.G_closed():+.4e}  {P:+.4e}  {vol:+.4e}  {a1 + a2 + b1 + b2:+.4e}  | {comment}")


if __name__ == "__main__":
    main()
