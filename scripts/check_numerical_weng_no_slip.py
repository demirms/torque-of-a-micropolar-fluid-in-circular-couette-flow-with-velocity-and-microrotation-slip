"""No-slip limit of the closed-form solution compared with the base flow of Weng, Chen and Chang (2009), the closed form coded literally, and optionally their figure digitised from a user-supplied PDF.

Paper items: Sect. 3.3 (agreement with the closed form of Weng et al. to within 4.6e-14, cases A1 and A2 of their Table 1); response-letter checks, Sect. 3.3.

Validation of the wall-condition solution in the no-slip limit against the base flow of Weng, Chen and Chang
(2009, J. Fluid Mech. 631, 343-362; doi:10.1017/S0022112009007150).
        (A) Weng's closed forms are coded literally:
              [A1] (wall microrotation = wall angular velocity)  Eqs. (21), (23)-(26)
              [A2] (zero microrotation at the wall)              Eqs. (42)-(43) (S, d, e: Eq. 24)
            and compared with the wall conditions psi_w = Omega_w (A1) and psi_w = 0 (A2) of
            WallConditionSolution through the parameter mapping (all slip lengths zero), at the parameters
            of their base-flow figure: eta_v = 0.4, eta_s = 0.4, zeta = 0.9, 0.8, 0.7 ; mu = 0.5, 0, -1.
            Part (A) is the comparison used in the paper (4.6e-14) and needs no file.
        (B) Optional. The curve vertices are read from the vector drawings of the Weng et al. figure with
            PyMuPDF (solid line = [A1], dashed = [A2]; axis frames from the PDF rectangles); each curve is
            matched to the nearest model curve and the distance to the nearest model point is reported in
            normalised plot coordinates (axis width/height = 1). The published PDF is not part of the
            repository (copyright); it is read only if the user supplies its path with --weng-pdf PATH
            (or the environment variable WENG_PDF). Otherwise part (B) is skipped.
Mapping (Weng et al. -> this work):
        Weng: eta = mu_v + kappa_v/2 (shear viscosity), eta_R = kappa_v/2 (vortex viscosity)
              [Weng et al. p. 346: "replacing eta + eta_R/2 with the shear viscosity and eta_R/2 with the
               vortex viscosity"; momentum equations (6)-(7) identical to the Eringen form]
        Dm   = kappa_v/mu_v = 2 eta_v / (1 - eta_v)             (eta_v = 0.4 -> Dm = 4/3)
        lm^2 = kappa_v R1^2/gamma = (2 eta_v/eta_s) (zeta/(1-zeta))^2
        kappa (radius ratio) = 1/zeta ; rbar = kappa_W / zeta (Weng: kappa_W = r/R2)
        v = U = u/(R1 Omega1) ; psi = Omega_W = omega/Omega1 ; om2 = mu = Omega2/Omega1
        eta_b and the microinertia do not enter the base flow.

Run: python scripts/check_numerical_weng_no_slip.py [--weng-pdf PATH]
"""
import argparse
import os
import numpy as np
from scipy.special import iv, kv
from solver_wall_conditions import WallConditionSolution

ETAV, ETAS = 0.4, 0.4
ZETAS, MUS = [0.9, 0.8, 0.7], [0.5, 0.0, -1.0]


def parameter_mapping(etav, etas, zeta):
    """Radius ratio, vortex-viscosity ratio and internal-length ratio of this work for Weng's parameters."""
    Dm = 2 * etav / (1 - etav)
    lm = np.sqrt(2 * etav / etas) * zeta / (1 - zeta)
    return 1 / zeta, Dm, lm


def weng(etav, etas, zeta, mu, kw, cond):
    """Weng et al. (2009) Eqs. (21)-(26) [A1] and (42)-(43) [A2]; kw = r/R2 array."""
    I0, I1, K0, K1 = (lambda x: iv(0, x)), (lambda x: iv(1, x)), (lambda x: kv(0, x)), (lambda x: kv(1, x))
    eps = 2 / (1 - zeta) * np.sqrt(etav / (etas * (1 + etav)))       # k R2, (21) and d = R2 - R1
    z, e_ = zeta, eps
    b = I1(e_) - z * I1(z * e_); c = K1(e_) - z * K1(z * e_); d = K0(e_) - K0(z * e_)
    e = I0(e_) - I0(z * e_); f = K0(e_) - mu * K0(z * e_); g = I0(e_) - mu * I0(z * e_)
    h = 2 * etav / (1 + etav)
    S = h / e_ * (b * d + c * e) + (1 - z**2) * (-d * I0(z * e_) + e * K0(z * e_))
    if cond == "A1":
        N = d * (mu - z**2) - f * (1 - z**2) - h * c / e_ * (1 - mu)
        O = e * (mu - z**2) - g * (1 - z**2) + h * b / e_ * (1 - mu)
        P = h / e_ * (b * f + c * g) + (mu - z**2) * (-d * I0(z * e_) + e * K0(z * e_))
        Q = h / e_ * (N * I1(e_) + O * K1(e_)) + P
        U = (h / (z * e_) * (N * I1(e_ * kw) + O * K1(e_ * kw)) + P * kw / z - Q / (z * kw)) / S + mu / (z * kw)
        Om = (N * I0(e_ * kw) - O * K0(e_ * kw) + P) / S
    else:
        U = (h / (z * e_) * (mu - z**2) * (d * (I1(e_ * kw) - I1(e_) / kw) + e * (K1(e_ * kw) - K1(e_) / kw))
             + (mu - z**2) * (-d * I0(z * e_) + e * K0(z * e_)) * (kw / z - 1 / (z * kw))) / S + mu / (z * kw)
        Om = (mu - z**2) * (d * (I0(e_ * kw) - I0(z * e_)) - e * (K0(e_ * kw) - K0(z * e_))) / S
    return U, Om


def model(zeta, mu, cond):
    kap, Dm, lm = parameter_mapping(ETAV, ETAS, zeta)
    chi = 1.0 if cond == "A1" else 0.0
    return WallConditionSolution(kap, Dm, lm, 0.0, 0.0, chi, 0.0, mu)


def part_a():
    print("Mapping: eta_v = 0.4 -> Dm = %.10f ; eta_s = 0.4" % (2 * ETAV / (1 - ETAV)))
    for z in ZETAS:
        k_, D_, l_ = parameter_mapping(ETAV, ETAS, z)
        print(f"  zeta = {z}: kappa = {k_:.6f}, lm = {l_:.6f} (lm^2 = {l_**2:.6f}), q = {l_ * np.sqrt((2 + D_) / (1 + D_)):.6f}")

    print("\n(A) Closed forms of Weng et al. (literal) vs wall-condition solution, all slip lengths zero, "
          "maximum difference over 2001 points")
    print(" case   zeta   mu  | max|U_W - v|   max|Om_W - psi| | Om_W(zeta)  Om_W(1)   U_W(1)    | G (solution)")
    max_diff = 0.0
    for cond in ["A1", "A2"]:
        for z in ZETAS:
            for mu in MUS:
                kw = np.linspace(z, 1, 2001)
                U, Om = weng(ETAV, ETAS, z, mu, kw, cond)
                s = model(z, mu, cond)
                dv, dp = np.max(abs(U - s.v(kw / z))), np.max(abs(Om - s.psi(kw / z)))
                max_diff = max(max_diff, dv, dp)
                print(f"  {cond}  {z:4.2f} {mu:5.2f} |  {dv:10.2e}     {dp:10.2e}    | {Om[0]:+.6f} {Om[-1]:+.6f} {U[-1]:+.6f} | {s.G_closed():+.8f}")
    print(f" Largest difference (closed form): {max_diff:.2e}")


def part_b(pdf_path):
    import pymupdf          # needed only here
    print("\n(B) Vector curves of the base-flow figure of Weng et al. (page 12 of the PDF) vs wall-condition solution")
    page = pymupdf.open(pdf_path)[11]
    dr = page.get_drawings()
    rects = [it[1] for g in dr for it in g["items"] if it[0] == "re" and it[1].width > 100]
    # frames: row (mu = 0.5, 0, -1) x column (a: U, b: Omega)
    rects = sorted(rects, key=lambda R: (round(R.y0), R.x0))
    assert len(rects) == 6, len(rects)
    panel = {}
    for i, R in enumerate(rects):
        panel[(MUS[i // 2], "U" if R.x0 < 200 else "Om")] = R
    XR = {"U": (-1.5, 1.0), "Om": (-4.0, 1.0)}
    YR = (0.7, 1.0)
    curves = []
    for g in dr:
        it = g["items"]
        if len(it) < 50 or any(k[0] != "l" for k in it):
            continue
        gaps = sum(1 for k in range(len(it) - 1) if abs(it[k][2].x - it[k + 1][1].x) + abs(it[k][2].y - it[k + 1][1].y) > 1e-3)
        pts = np.array([[k[1].x, k[1].y] for k in it] + [[it[-1][2].x, it[-1][2].y]])
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        key = [k for k, R in panel.items() if R.x0 - 1 <= cx <= R.x1 + 1 and R.y0 - 1 <= cy <= R.y1 + 1]
        if not key:
            continue
        curves.append((key[0], "A2" if gaps > 0 else "A1", pts, gaps))
    print(f" curves read: {len(curves)} (expected 36 = 3 mu x 3 zeta x 2 cases x 2 fields)")

    def norm(X, Y, field):
        x0, x1 = XR[field]
        return (X - x0) / (x1 - x0), (Y - YR[0]) / (YR[1] - YR[0])

    print(" mu    field case (line) -> matched zeta | vertices | max distance  mean distance (normalised)  | second-best zeta mean distance")
    results = []
    for key, cond, pts, gaps in sorted(curves, key=lambda c: (-c[0][0], c[0][1], c[1])):
        mu, field = key
        R = panel[key]; x0, x1 = XR[field]
        X = x0 + (pts[:, 0] - R.x0) / (R.x1 - R.x0) * (x1 - x0)
        Y = YR[1] - (pts[:, 1] - R.y0) / (R.y1 - R.y0) * (YR[1] - YR[0])      # kappa_W
        Xn, Yn = norm(X, Y, field)
        dist = {}
        for z in ZETAS:
            s = model(z, mu, cond)
            kw = np.linspace(z, 1, 4001)
            f = s.v(kw / z) if field == "U" else s.psi(kw / z)
            mx, my = norm(f, kw, field)
            dist[z] = np.sqrt((Xn[:, None] - mx[None, :])**2 + (Yn[:, None] - my[None, :])**2).min(axis=1)
        best = min(dist, key=lambda z: dist[z].mean())
        second = sorted(dist, key=lambda z: dist[z].mean())[1]
        results.append((mu, field, cond, best, dist[best].max(), dist[best].mean()))
        print(f" {mu:5.2f} {field:3s}  {cond} ({'dashed' if gaps else 'solid'})  -> {best:4.2f}  | {len(pts):4d} | {dist[best].max():.2e}     {dist[best].mean():.2e}               | {second:4.2f}: {dist[second].mean():.2e}")
    mx_all = max(r[4] for r in results); mean_all = np.mean([r[5] for r in results])
    print(f"\n Largest normalised distance: {mx_all:.2e} ; mean of the curve means: {mean_all:.2e}")
    found = sorted((r[0], r[1], r[2], r[3]) for r in results)
    expected = sorted((mu, a, k, z) for mu in MUS for a in ["U", "Om"] for k in ["A1", "A2"] for z in ZETAS)
    print(" every (mu, field, case, zeta) combination matched exactly once?:", found == expected)


def examples():
    for cond in ["A1", "A2"]:
        s = model(0.8, 0.0, cond); rr = np.linspace(1, 1.25, 20001); p = s.psi(rr)
        print(f" example mu=0, zeta=0.8, {cond}: min psi = {p.min():+.6f} (kappa_W = {rr[p.argmin()] * 0.8:.4f}), v(kappa_W=0.9) = {s.v(0.9 / 0.8)[0]:+.6f}, G = {s.G_closed():+.6f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weng-pdf", default=None, help="path of the published PDF of Weng, Chen and Chang (2009) for part (B)")
    args = ap.parse_args()
    pdf = args.weng_pdf or os.environ.get("WENG_PDF")
    part_a()
    if pdf and os.path.isfile(pdf):
        part_b(pdf)
        examples()
    else:
        print("\nPart (B) skipped: no PDF supplied")


if __name__ == "__main__":
    main()
