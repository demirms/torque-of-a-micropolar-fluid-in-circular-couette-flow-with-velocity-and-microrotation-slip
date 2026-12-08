"""Draws Fig. 1, the geometry of the Couette cell with the velocity and microrotation slip conditions at both walls.

Paper items: Fig. 1 (conditions of Eq. (10)). Schematic only; no numerical data.

Run: python scripts/fig1_schematic.py"""
import hashlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from repo_paths import FIGURE_DIR

MM = 1 / 25.4
W1 = 84 * MM
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "pdf.fonttype": 42, "savefig.dpi": 600})

fig = plt.figure(figsize=(W1, 96 * MM))
ax = fig.add_axes([0.0, 0.24, 1.0, 0.76])
ax.set_aspect("equal"); ax.axis("off")
R1, R2 = 1.0, 2.0
t = np.linspace(0, 2 * np.pi, 400)
ax.fill(R2 * np.cos(t), R2 * np.sin(t), color="0.88", zorder=0)
ax.fill(R1 * np.cos(t), R1 * np.sin(t), color="white", zorder=1)
ax.plot(R1 * np.cos(t), R1 * np.sin(t), "k-", lw=1.4, zorder=2)
ax.plot(R2 * np.cos(t), R2 * np.sin(t), "k-", lw=1.4, zorder=2)
for a0 in np.linspace(0, 2 * np.pi, 48, endpoint=False):
    ax.plot([R2 * np.cos(a0), (R2 + 0.14) * np.cos(a0 + 0.06)],
            [R2 * np.sin(a0), (R2 + 0.14) * np.sin(a0 + 0.06)], "k-", lw=0.6)
ta = np.linspace(np.deg2rad(200), np.deg2rad(320), 60)
ax.plot(0.62 * np.cos(ta), 0.62 * np.sin(ta), "k-", lw=0.9)
ax.annotate("", xy=(0.62 * np.cos(ta[-1]), 0.62 * np.sin(ta[-1])),
            xytext=(0.62 * np.cos(ta[-3]), 0.62 * np.sin(ta[-3])),
            arrowprops=dict(arrowstyle="-|>", color="k", lw=0.9))
ax.text(0.0, -0.28, r"$\Omega$", ha="center", va="center", fontsize=10)
ax.annotate("", xy=(R1 * np.cos(np.deg2rad(135)), R1 * np.sin(np.deg2rad(135))), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8))
ax.text(-0.55, 0.22, r"$R$", fontsize=10)
ax.annotate("", xy=(R2 * np.cos(np.deg2rad(60)), R2 * np.sin(np.deg2rad(60))), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8))
ax.text(0.74, 1.0, r"$\kappa R$", fontsize=10)
ax.plot(0, 0, "k+", ms=7, mew=0.8)
p0 = np.array([1.3 * np.cos(np.deg2rad(-35)), 1.3 * np.sin(np.deg2rad(-35))])
er = np.array([np.cos(np.deg2rad(-35)), np.sin(np.deg2rad(-35))]); et = np.array([-er[1], er[0]])
for d, lb in [(er, r"$r$"), (et, r"$\theta$")]:
    ax.annotate("", xy=p0 + 0.36 * d, xytext=p0, arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8))
    ax.text(*(p0 + 0.50 * d), lb, ha="center", va="center", fontsize=10)
ax.text(-1.5, 0.45, r"$v(r)$" + "\n" + r"$\psi(r)$", ha="center", va="center", fontsize=9)
ax.set_xlim(-2.25, 2.25); ax.set_ylim(-2.25, 2.25)
fig.text(0.04, 0.195, r"inner wall, $r=R$ (slip lengths $\lambda_{s1,i}$, $\lambda_{s2,i}$):", fontsize=8.5)
fig.text(0.08, 0.145, r"$\beta_{1,i}(v-\Omega R)=t_{r\theta}$,  $\beta_{2,i}(\psi-\Omega)=m_{rz}$", fontsize=8.5)
fig.text(0.04, 0.080, r"outer wall, $r=\kappa R$ (slip lengths $\lambda_{s1,o}$, $\lambda_{s2,o}$):", fontsize=8.5)
fig.text(0.08, 0.030, r"$\beta_{1,o}\,v=-t_{r\theta}$,  $\beta_{2,o}\,\psi=-m_{rz}$", fontsize=8.5)
for ext in ("pdf", "png"):
    p = FIGURE_DIR / ("fig1_schematic." + ext)
    fig.savefig(p)
    print("written:", p.relative_to(FIGURE_DIR.parent).as_posix(),
          hashlib.sha256(p.read_bytes()).hexdigest()[:16].upper())
