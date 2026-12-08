"""Fig. 3: torque map over (lambda_s1, lambda_s2) and map of the largest share of the input power.

Paper items: Fig. 3a-f, Eq. (27) (power shares), Sect. 4 (no-slip torques -4.0719, -8.2198, -16.4624;
slip regimes), Conclusion 5.

kappa = 2, lambda_m = 2, Delta_m = 0.5, 2 and 5 (further sets: lambda_m = 0.5 and 10 for the printed numbers
only). Panels (a)-(c): contours of G/G0; panels (d)-(f): largest part of the input power (bulk dissipation,
velocity-slip dissipation or microrotation-slip dissipation), by Eq. (30) also the largest logarithmic
sensitivity. The grid is 101 x 101 points over 1e-3 <= lambda_s1, lambda_s2 <= 1e2. The solver is the
vectorised solve_grid (solver_slip_grid); single points are compared with WallConditionSolution.
Map data are written to data/fig3_map_<set>.csv (the three sets of the figure).

Run: python scripts/fig3_torque_map_regimes.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from figure_style import FS_LEG, W2, MM, panel_letter, save_figure, pdf_check
from repo_paths import DATA_DIR
from solver_slip_grid import solve_grid, PARAMETER_SETS
from solver_wall_conditions import WallConditionSolution

K, LM = 2.0, 2.0
ls = np.logspace(-3, 2, 101)                 # 20 points/decade
L1, L2 = np.meshgrid(ls, ls, indexing="xy")  # row: ls2, column: ls1

RESULTS = {}
print("1) Consistency: grid solver versus WallConditionSolution at 6 points per set")
for name, (kap, Dm, lm) in PARAMETER_SETS.items():
    rp = np.linspace(1, kap, 401)
    R, C = solve_grid(kap, Dm, lm, L1, L2, rp)
    RESULTS[name] = R
    mx = 0
    for (i, j) in [(0, 0), (40, 20), (100, 100), (0, 100), (100, 0), (57, 83)]:
        s = WallConditionSolution(kap, Dm, lm, ls[j], ls[i])
        mx = max(mx, abs(s.G_closed() - R["G"][i, j]) / abs(s.G_closed()), abs(s.psi(1.0)[0] - R["psi1"][i, j]),
                 abs(s.v(1.0)[0] - R["v1"][i, j]))
    G0 = solve_grid(kap, Dm, lm, np.array([0.0]), np.array([0.0]))[0]["G"][0]
    R["G0"] = G0
    print(f"  {name:8s} kap={kap} Dm={Dm} lm={lm}: max difference {mx:.1e};  G0 = G(0,0) = {G0:.10f}")
    if name in ("D05_l2", "D2_l2", "D5_l2"):
        cols = ["G", "Db", "Dv", "Dc"]
        arr = np.column_stack([L1.ravel(), L2.ravel()] + [R[c].ravel() for c in cols] + [R["G"].ravel() / G0])
        np.savetxt(DATA_DIR / f"fig3_map_{name}.csv", arr, delimiter=",", fmt="%.10e",
                   header=f"# kap={kap}, Dm={Dm}, lm={lm}, wall condition psi_w = Omega_w; G0={G0:.12f}\n"
                          "ls1,ls2," + ",".join(cols) + ",G_over_G0", comments="")

print("\n2) Plateau values and edges of the map (G/G0)")
for name in PARAMETER_SETS:
    R = RESULTS[name]
    print(f"  {name}: G0={R['G0']:.6f}; G(1e2,1e-3)/G0={R['G'][0, -1] / R['G0']:.4f} (ls1 large, ls2 small); "
          f"G(1e-3,1e2)/G0={R['G'][-1, 0] / R['G0']:.4f} (ls1 small, ls2 large); G(1e2,1e2)/G0={R['G'][-1, -1] / R['G0']:.4f}")

print("\n2b) Couple-stress share of the torque at the inner wall g psi'(1)/G (the rest is the force stress r^2 T(1))")
for name, (kap, Dm, lm) in PARAMETER_SETS.items():
    pts = [(0, 0), (0.1, 0.05), (0.1, 0.5), (1, 0.05), (10, 0.05), (100, 0.05), (100, 5)]
    Rr = solve_grid(kap, Dm, lm, np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float))[0]
    print(f"  {name}: " + "; ".join(f"({p[0]:g},{p[1]:g}): {c:+.4f}" for p, c in zip(pts, Rr["cupl1"])))

print("\n3) Regimes: largest power share (bulk Db, velocity slip Dv, microrotation slip Dc), fraction of the grid")
for name in PARAMETER_SETS:
    R = RESULTS[name]
    k = np.argmax(np.stack([R["Db"], R["Dv"], R["Dc"]]), axis=0)
    print(f"  {name}: bulk {np.mean(k == 0) * 100:5.1f} %, velocity slip {np.mean(k == 1) * 100:5.1f} %, "
          f"microrotation slip {np.mean(k == 2) * 100:5.1f} %;  max Dc/P = {R['Dc'].max():.4f} "
          f"(ls1={L1.ravel()[np.argmax(R['Dc'])]:.3g}, ls2={L2.ravel()[np.argmax(R['Dc'])]:.3g}); min Db/P = {R['Db'].min():.2e}")
    for l1v in [1e-3, 1e-1, 1.0, 1e2]:
        j = np.argmin(abs(ls - l1v))
        print(f"      ls1={ls[j]:.3g}: Dc/P max over ls2 = {R['Dc'][:, j].max():.4f} at ls2={ls[np.argmax(R['Dc'][:, j])]:.3g};"
              f"  |G| decrease with ls2: 1e-3 -> 1e2 : {R['G'][0, j] / R['G0']:.4f} -> {R['G'][-1, j] / R['G0']:.4f}")

print("\n4) Curve lambda_s2 = Dm lambda_s1 (checked against WallConditionSolution):")
for name, (kap, Dm, lm) in PARAMETER_SETS.items():
    R = RESULTS[name]
    for l1v in [0.01, 0.1, 1.0, 10.0]:
        s = WallConditionSolution(kap, Dm, lm, l1v, Dm * l1v)
        Rr = solve_grid(kap, Dm, lm, np.array([l1v]), np.array([Dm * l1v]))[0]
        print(f"  {name}: ls1={l1v:5.2f}, ls2={Dm * l1v:6.3f}: G/G0={s.G_closed() / R['G0']:.4f}, "
              f"Db={Rr['Db'][0]:.3f}, Dv={Rr['Dv'][0]:.3f}, Dc={Rr['Dc'][0]:.3f}")

# ------------------------------------------------------------------------------ figure
HAR = {}
for name, d in [("D05_l2", 0.5), ("D2_l2", 2.0), ("D5_l2", 5.0)]:
    R = RESULTS[name]
    HAR[name] = (d, R, R["G0"])
    print(f"Fig. 3 {name}: G0 = {R['G0']:.4f}; grid {len(ls)}x{len(ls)}")

LEV = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
LEV_LABELLED = [0.05, 0.2, 0.5, 0.8, 0.95]          # at most 5 labels per panel
SHADES = ["white", "0.85", "0.55"]
X, Y = np.log10(L1), np.log10(L2)


def set_axes(ax, bottom, left):
    ax.set_xlim(-3, 2); ax.set_ylim(-3, 2); ax.set_aspect("equal")
    ax.set_xticks(range(-3, 3)); ax.set_yticks(range(-3, 3)); ax.tick_params(axis="x", pad=7)
    ax.set_xticklabels([rf"$10^{{{k}}}$" for k in range(-3, 3)] if bottom else [])
    ax.set_yticklabels([rf"$10^{{{k}}}$" for k in range(-3, 3)] if left else [])
    if bottom:
        ax.set_xlabel(r"$\lambda_{s1}$")
    if left:
        ax.set_ylabel(r"$\lambda_{s2}$")


def torque_panel(ax, name):
    d, R, G0 = HAR[name]
    cs = ax.contour(X, Y, R["G"] / G0, levels=LEV, colors="k", linewidths=0.6)
    ax.clabel(cs, levels=[l for l in LEV_LABELLED if l in cs.levels], fmt="%g", fontsize=FS_LEG, inline_spacing=2)
    xl = np.linspace(-3, 2, 50)
    ax.plot(xl, xl + np.log10(d), "k--", lw=1.3)


def regime_panel(ax, name):
    d, R, G0 = HAR[name]
    k = np.argmax(np.stack([R["Db"], R["Dv"], R["Dc"]]), axis=0)
    ax.contourf(X, Y, k, levels=[-0.5, 0.5, 1.5, 2.5], colors=SHADES)
    ax.contour(X, Y, k, levels=[0.5, 1.5], colors="k", linewidths=0.7)
    xl = np.linspace(-3, 2, 50)
    ax.plot(xl, xl + np.log10(d), "k--", lw=1.3)
    return k


handles = [Patch(facecolor=SHADES[0], edgecolor="k", lw=0.6, label="bulk dissipation largest"),
           Patch(facecolor=SHADES[1], edgecolor="k", lw=0.6, label="velocity-slip dissipation largest"),
           Patch(facecolor=SHADES[2], edgecolor="k", lw=0.6, label="microrotation-slip dissipation largest")]
NAMES = ["D05_l2", "D2_l2", "D5_l2"]
fig, axs = plt.subplots(2, 3, figsize=(W2, 128 * MM), layout="constrained")
for c, name in enumerate(NAMES):
    torque_panel(axs[0, c], name); regime_panel(axs[1, c], name)
    set_axes(axs[0, c], bottom=False, left=(c == 0)); set_axes(axs[1, c], bottom=True, left=(c == 0))
    panel_letter(axs[0, c], "abc"[c]); panel_letter(axs[1, c], "def"[c])
fig.legend(handles=handles, loc="outside lower center", ncol=3, handlelength=1.6, columnspacing=1.2)
save_figure(fig, "fig3_torque_map_regimes")
pdf_check("fig3_torque_map_regimes")
