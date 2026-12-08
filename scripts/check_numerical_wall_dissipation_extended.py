"""Extended wall-dissipation scan for five microrotation wall conditions and four outer-cylinder rotation ratios on three grids; sign of the wall dissipation and co-rotation torques.

Paper items: Sect. 3.2 (wall dissipation of indefinite sign for zero wall microrotation and spin conditions; sum of squares for the wall-rotation condition); Sect. 4 (co-rotation torque +0.474 for zero wall microrotation; torque increasing with microrotation slip in part of the parameter range); response-letter checks, Sects. 3.2 and 4.

Extended repetition of check_numerical_wall_dissipation_sign.py (which is not modified).
Five microrotation wall conditions  psi_w = chi*Omega_w + n*omega_w :
    Z  : (chi, n) = (0, 0)      psi_w = 0
    S1/2 : (0, 1/2)            spin condition, n = 1/2
    S1/4 : (0, 1/4)            spin condition, n = 1/4
    F1/4 : (1/2, 1/4)          frame-indifferent family chi = 1 - 2n, n = 1/4
    W  : (1, 0)                wall angular velocity (the condition of the paper)
Outer-cylinder rotation ratio mu = Omega_2/Omega_1 in {0, 0.5, 0.9, -1}; also mu = 1 (co-rotation torque).
Dimensionless quantities (same formulas as in check_numerical_wall_dissipation_sign.py, imported from it):
    P_motor = -G (1 - mu) = bulk + D_in + D_out
    D_in  = T(1)(v(1) - 1)            + g psi'(1)(psi(1) - 1)          (velocity + couple-stress part)
    D_out = k[-T(k)(v(k) - mu k)]     + k[-g psi'(k)(psi(k) - mu)]
Grids:
  (i)   the parameter range stated in the paper: kap in {1.25, 2, 4}, Dm in {0.01, 0.1, 0.5, 1, 2, 5, 10},
        lm in {0.5, 1, 2, 5, 10, 30}, ls1, ls2 in {0} U logspace(-3, 2, 15) independent (16 x 16)
        -> 32 256 sets / condition / mu; negativity threshold D < -1e-12 |P_motor|.
  (ii)  the grid of check_numerical_wall_dissipation_sign.py (KAP, DM, LM, LS1, LS2, TOL imported from it;
        8820 sets), with its threshold TOL*max(1,|P|) -> comparison with the ratios in its recorded
        output outputs/check_numerical_wall_dissipation_sign.txt (run that script first); also with the
        threshold relative to |P| and with mu = 0.9; also the subset falling into the stated range.
  (iii) a third grid (3645 sets: kap {1.25,2,4}, Dm {0.01,0.1,0.5,2,10}, lm {0.5,2,10},
        9 x 9 equal inner/outer slip, logspace(-3,2,9)), threshold -1e-12 |G|.
The bulk dissipation uses Gauss-Legendre (N = 400; confirmed with N = 800 for the worst-closure set).
The work is split into independent units; --workers N (default 1) runs them in a pool of N processes
(no pool for N = 1). The results do not depend on N.
Output: data/check_numerical_wall_dissipation_extended.csv (one row per grid, condition, mu and wall).

Run: python scripts/check_numerical_wall_dissipation_extended.py [--workers N]
"""
import argparse
import csv
import itertools
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from repo_paths import DATA_DIR, OUTPUT_DIR
from solver_wall_conditions import WallConditionSolution
from check_numerical_wall_dissipation_sign import KAP, DM, LM, LS1, LS2, TOL, wall_terms

KOS = {"Z": (0.0, 0.0), "S1/2": (0.0, 0.5), "S1/4": (0.0, 0.25), "F1/4": (0.5, 0.25), "W": (1.0, 0.0)}
MU = [0.0, 0.5, 0.9, -1.0]
GL_N = 400
SIGN_OUTPUT = OUTPUT_DIR / "check_numerical_wall_dissipation_sign.txt"
CSV_PATH = DATA_DIR / "check_numerical_wall_dissipation_extended.csv"

_GL = {}


def bulk_dissipation(s, N=GL_N):
    if N not in _GL:
        _GL[N] = np.polynomial.legendre.leggauss(N)
    x, w = _GL[N]
    k = s.kap
    r = 0.5 * (k - 1) * x + 0.5 * (k + 1)
    V, Vp, P, Pp, T, W = s.rows(r)
    v, dv, p, dp = V @ s.Cs, Vp @ s.Cs, P @ s.Cs, Pp @ s.Cs
    gd, om = dv - v / r, dv + v / r
    Phi = (1 + s.Dm / 2) * gd**2 + 2 * s.Dm * (om / 2 - p)**2 + s.Dm / s.lm**2 * dp**2
    return 0.5 * (k - 1) * np.sum(w * Phi * r)


# ---------------------------------------------------------------- grids
LSi = [0.0] + list(np.logspace(-3, 2, 15))


def grid(name):
    if name == "i":
        return [(k, D, l, a, b) for k in (1.25, 2.0, 4.0) for D in (0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
                for l in (0.5, 1.0, 2.0, 5.0, 10.0, 30.0) for a in LSi for b in LSi]
    if name == "ii":
        out = []
        for kap, Dm, lm, ls1, l2 in itertools.product(KAP, DM, LM, LS1, LS2):
            out.append((kap, Dm, lm, ls1, Dm * ls1 if l2 == "rule" else l2))
        return out
    if name == "iii":
        return [(k, D, l, a, b) for k in (1.25, 2, 4) for D in (0.01, 0.1, 0.5, 2, 10) for l in (0.5, 2, 10)
                for a in np.logspace(-3, 2, 9) for b in np.logspace(-3, 2, 9)]
    raise ValueError(name)


def within_stated_range(p):
    k, D, l, a, b = p
    return 1.25 <= k <= 4 and 0.01 <= D <= 10 and 0.5 <= l <= 30 and (a == 0 or 1e-3 <= a <= 1e2) and (b == 0 or 1e-3 <= b <= 1e2)


# ---------------------------------------------------------------- work units
def run_unit(arg):
    gname, cname, mu, with_bulk = arg
    chi, n = KOS[cname]
    sets = grid(gname)
    res = np.empty((len(sets), 9))
    for i, (k, D, l, a, b) in enumerate(sets):
        s = WallConditionSolution(k, D, l, a, b, chi, n, mu)
        G = s.G_closed()
        P = -G * (1 - mu)
        a1, a2, b1, b2 = wall_terms(s)
        vol = bulk_dissipation(s) if with_bulk else np.nan
        res[i] = (G, P, a1, a2, b1, b2, vol, s.cond, 0.0)
    return gname, cname, mu, res


def corotation_unit(arg):
    """mu = 1 (co-rotation): torque."""
    gname, cname = arg
    chi, n = KOS[cname]
    sets = grid(gname)
    return gname, cname, np.array([WallConditionSolution(k, D, l, a, b, chi, n, 1.0).G_closed() for (k, D, l, a, b) in sets])


def pmap(fn, items, workers):
    """Ordered map over the work units: a pool of `workers` processes, or a plain loop for one worker."""
    if workers <= 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


def recorded_sign_ratios():
    """Parse section 2 of the recorded output of check_numerical_wall_dissipation_sign.py:
    {(om2, condition): (D_in<0 fraction, D_out<0 fraction)}; empty if the output is not available."""
    if not SIGN_OUTPUT.exists():
        return {}
    out, om2 = {}, None
    for line in SIGN_OUTPUT.read_text(encoding="utf-8-sig").split("\n"):
        m = re.match(r"\s*om2 = ([-\d.]+)\s+\(scan size", line)
        if m:
            om2 = float(m.group(1)); continue
        if om2 is not None:
            m = re.match(r"\s{2}(\S+)\s+\|\s+([\d.]+)\s+\S+ \(.*?\)\s+\|\s+([\d.]+)", line)
            if m:
                out[(om2, m.group(1))] = (float(m.group(2)), float(m.group(3)))
        if line.startswith("3)"):
            break
    return out


def fmt(p):
    k, D, l, a, b = p
    return f"kap={k:g}, Dm={D:g}, lm={l:g}, ls1={a:.6g}, ls2={b:.6g}"


def yesno(flag):
    return "YES" if flag else "NO"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=1, help="number of worker processes (default 1: no pool)")
    workers = max(1, ap.parse_args().workers)

    t0 = time.time()
    print("check_numerical_wall_dissipation_extended.py: wall-dissipation scan (five conditions, four mu, three grids)")
    print(f"Gauss-Legendre N = {GL_N}")
    print(f"Grid of the sign script: KAP={KAP} DM={DM} LM={LM} LS1={LS1} LS2={LS2} TOL={TOL}")
    G_ = {g: grid(g) for g in ("i", "ii", "iii")}
    print(f"Grid sizes: (i) {len(G_['i'])}, (ii) {len(G_['ii'])}, (iii) {len(G_['iii'])} sets / condition / mu", flush=True)

    units = [(g, k, mu, g == "i") for g in ("i", "ii", "iii") for k in KOS for mu in MU]
    R = {}
    for gname, cname, mu, res in pmap(run_unit, units, workers):
        R[(gname, cname, mu)] = res
    ES = {(g, k): G for g, k, G in pmap(corotation_unit, [(g, k) for g in ("i",) for k in KOS], workers)}
    print(f"Computation time: {time.time() - t0:.1f} s")

    rows = []
    accept = {}

    # ---------- (i) stated range
    print("\n" + "=" * 110)
    print("1) Grid (i): the parameter range stated in the paper, 32 256 sets; negative: D < -1e-12 |P_motor|")
    print("=" * 110)
    print(" cond   mu   | D_in<0  fraction  min D_in/|P|      | D_out<0 fraction  min D_out/|P|     | couple<0 (in/out) fraction   min couple/|P| in, out      | max closure/|P| (/term scale)  min P")
    print(" (term scale = |P| + |bulk| + |D_in(v)| + |D_in(c)| + |D_out(v)| + |D_out(c)|; when |P| << terms (mu = 0.5, 0.9; Z, S1/4) the closure relative to |P| grows by cancellation)")
    sets = G_["i"]
    for cname in KOS:
        for mu in MU:
            r = R[("i", cname, mu)]
            _, P, a1, a2, b1, b2, vol = r[:, 0], r[:, 1], r[:, 2], r[:, 3], r[:, 4], r[:, 5], r[:, 6]
            aP = np.abs(P)
            Din, Dout = a1 + a2, b1 + b2
            nin, nout = Din < -1e-12 * aP, Dout < -1e-12 * aP
            cin, cout = a2 < -1e-12 * aP, b2 < -1e-12 * aP
            clo = np.abs(P - vol - Din - Dout) / aP
            scale = np.abs(P) + np.abs(vol) + np.abs(a1) + np.abs(a2) + np.abs(b1) + np.abs(b2)
            clo2 = np.abs(P - vol - Din - Dout) / scale
            ii, io = int(np.argmin(Din / aP)), int(np.argmin(Dout / aP))
            print(f" {cname:5s} {mu:+4.1f} | {nin.sum():6d}  {nin.mean() * 100:6.2f} %  {Din[ii] / aP[ii]:+.6e} | {nout.sum():6d}  {nout.mean() * 100:6.2f} %  {Dout[io] / aP[io]:+.6e} |"
                  f" {cin.mean() * 100:6.2f} / {cout.mean() * 100:6.2f} %  {np.min(a2 / aP):+.3e}, {np.min(b2 / aP):+.3e} | {clo.max():.2e} ({clo2.max():.1e})  {P.min():+.3e}")
            for wall, neg, Dd, idx, cneg, cc in (("inner", nin, Din, ii, cin, a2), ("outer", nout, Dout, io, cout, b2)):
                rows.append(dict(grid="i", condition=cname, chi=KOS[cname][0], n_spin=KOS[cname][1], mu=mu, wall=wall, n_sets=len(sets),
                                 threshold="D<-1e-12|P|", negative_count=int(neg.sum()), negative_fraction=f"{neg.mean():.6f}",
                                 min_D_over_P=f"{Dd[idx] / aP[idx]:.10e}", couple_negative_fraction=f"{cneg.mean():.6f}",
                                 min_couple_over_P=f"{np.min(cc / aP):.6e}", counterexample=fmt(sets[idx]) if neg.any() else "-",
                                 max_closure=f"{clo.max():.3e} (|P|); {clo2.max():.3e} (term scale)"))
            accept[("i", cname, mu)] = (int(nin.sum()), int(nout.sum()), clo.max(), clo2.max())

    # worst counter-examples (exact value)
    print("\n Worst counter-examples (grid (i); for each condition and mu the wall with the smallest D/|P|):")
    for cname in ("Z", "S1/4", "F1/4"):
        for mu in MU:
            r = R[("i", cname, mu)]
            aP = np.abs(r[:, 1])
            Din, Dout = r[:, 2] + r[:, 3], r[:, 4] + r[:, 5]
            ii, io = int(np.argmin(Din / aP)), int(np.argmin(Dout / aP))
            print(f"  {cname:5s} mu={mu:+.1f}: inner {Din[ii] / aP[ii]:+.10e} ({fmt(sets[ii])})   outer {Dout[io] / aP[io]:+.10e} ({fmt(sets[io])})")

    # frame-indifferent: D/P independent of mu
    print("\n Independence of D/P from mu for the frame-indifferent conditions (chi = 1 - 2n: S1/2, F1/4, W), grid (i):")
    for cname in ("S1/2", "F1/4", "W", "Z", "S1/4"):
        ref = R[("i", cname, 0.0)]
        rr = [np.max(np.abs((R[("i", cname, mu)][:, [2, 3, 4, 5]] / R[("i", cname, mu)][:, [1]]) - ref[:, [2, 3, 4, 5]] / ref[:, [1]]))
              for mu in (0.5, 0.9, -1.0)]
        print(f"  {cname:5s}: max |D/P(mu) - D/P(0)|, mu = 0.5, 0.9, -1: {rr[0]:.2e}, {rr[1]:.2e}, {rr[2]:.2e}")

    # mu = 0.9, Z: is the motor power negative?
    r = R[("i", "Z", 0.9)]
    print(f"\n mu = 0.9, Z: fraction of sets with P_motor < 0: {np.mean(r[:, 1] < 0) * 100:.2f} %; smallest P_motor {r[:, 1].min():+.4e}")
    for cname in KOS:
        r = R[("i", cname, 0.9)]
        print(f"   {cname:5s}: fraction with P_motor < 0: {np.mean(r[:, 1] < 0) * 100:6.2f} %, min P/bulk {np.min(r[:, 1] / r[:, 6]):+.4e}")

    # co-rotation
    print("\n Torque for co-rotation (mu = 1), grid (i): max |G|")
    for cname in KOS:
        g = np.abs(ES[("i", cname)])
        print(f"  {cname:5s}: max |G| = {g.max():.3e}   ({fmt(sets[int(np.argmax(g))])})")
        accept[("co", cname)] = g.max()

    # closure: confirmation with N = 800 on the worst set
    print("\n Power balance: confirmation with N = 800 Gauss-Legendre on the set of worst closure")
    for cname in KOS:
        best = (0, None, None)
        for mu in MU:
            r = R[("i", cname, mu)]
            clo = np.abs(r[:, 1] - r[:, 6] - r[:, 2] - r[:, 3] - r[:, 4] - r[:, 5]) / np.abs(r[:, 1])
            j = int(np.argmax(clo))
            if clo[j] > best[0]:
                best = (clo[j], mu, j)
        e, mu, j = best
        k, D, l, a, b = sets[j]
        s = WallConditionSolution(k, D, l, a, b, *KOS[cname], mu)
        P = -s.G_closed() * (1 - mu); a1, a2, b1, b2 = wall_terms(s)
        e8 = abs(P - bulk_dissipation(s, 800) - a1 - a2 - b1 - b2) / abs(P)
        print(f"  {cname:5s}: N=400 {e:.2e} -> N=800 {e8:.2e}  (mu={mu}, {fmt(sets[j])}, cond(M)={s.cond:.2e})")

    # ---------- (ii) grid of the sign script
    print("\n" + "=" * 110)
    print("2) Grid (ii): the grid of check_numerical_wall_dissipation_sign.py (8820 sets), its threshold D < -TOL*max(1,|P|)")
    print("=" * 110)
    recorded = recorded_sign_ratios()
    sets2 = G_["ii"]
    inside = np.array([within_stated_range(p) for p in sets2])
    print(f" Sets inside the stated range: {inside.sum()} / {len(sets2)} (outside: kap = 1.1, 5; lm = 0.2; for ls1 = 10 the value ls2 = Dm ls1 = 100 lies at the edge, inside)")
    if not recorded:
        print(" Recorded output of check_numerical_wall_dissipation_sign.py not found: comparison with its ratios skipped (run that script first).")
    print(" cond   mu   | this script D_in<0  D_out<0 | recorded sign script D_in  D_out | identical? | threshold relative to |P| D_in D_out | subset inside stated range D_in D_out")
    identical_all = bool(recorded)
    for cname in KOS:
        for mu in MU:
            r = R[("ii", cname, mu)]
            P, a1, a2, b1, b2 = r[:, 1], r[:, 2], r[:, 3], r[:, 4], r[:, 5]
            aP = np.abs(P) + 1e-300
            Din, Dout = a1 + a2, b1 + b2
            nin, nout = Din < -TOL * np.maximum(1.0, aP), Dout < -TOL * np.maximum(1.0, aP)
            pin, pout = Din < -1e-12 * aP, Dout < -1e-12 * aP
            fin, fout = round(nin.mean(), 3), round(nout.mean(), 3)
            if mu in (0.0, 0.5, -1.0) and recorded:
                kk = recorded.get((mu, cname))
                ok = kk is not None and abs(kk[0] - fin) < 1e-9 and abs(kk[1] - fout) < 1e-9
                identical_all &= ok
                ks = f"{kk[0]:.3f}  {kk[1]:.3f}" if kk else "  -      -  "
                oks = "yes" if ok else "NO"
            else:
                ks, oks = "(not recorded)", "  -  "
            print(f" {cname:5s} {mu:+4.1f} | {nin.mean():.3f}       {nout.mean():.3f} | {ks:>17s} | {oks:5s}   | {pin.mean() * 100:6.2f} % {pout.mean() * 100:6.2f} % |"
                  f" {pin[inside].mean() * 100:6.2f} % {pout[inside].mean() * 100:6.2f} %")
            io = int(np.argmin(Dout / aP)); ii = int(np.argmin(Din / aP))
            for wall, neg, pneg, Dd, idx in (("inner", nin, pin, Din, ii), ("outer", nout, pout, Dout, io)):
                rows.append(dict(grid="ii", condition=cname, chi=KOS[cname][0], n_spin=KOS[cname][1], mu=mu, wall=wall, n_sets=len(sets2),
                                 threshold="D<-1e-12*max(1,|P|)", negative_count=int(neg.sum()), negative_fraction=f"{neg.mean():.6f}",
                                 min_D_over_P=f"{Dd[idx] / aP[idx]:.10e}", couple_negative_fraction="", min_couple_over_P="",
                                 counterexample=fmt(sets2[idx]) if neg.any() else "-", max_closure=""))
                rows.append(dict(grid="ii-within-stated-range", condition=cname, chi=KOS[cname][0], n_spin=KOS[cname][1], mu=mu, wall=wall,
                                 n_sets=int(inside.sum()), threshold="D<-1e-12|P|", negative_count=int(pneg[inside].sum()),
                                 negative_fraction=f"{pneg[inside].mean():.6f}", min_D_over_P="", couple_negative_fraction="",
                                 min_couple_over_P="", counterexample="", max_closure=""))
    if recorded:
        print(f" Exact reproduction of the recorded ratios of the sign script (mu = 0, 0.5, -1; 15 condition-mu rows x 2 walls): {yesno(identical_all)}")
    accept["sign"] = identical_all if recorded else None

    # which parameters cause the F1/4 negativity on grid (ii)
    r = R[("ii", "F1/4", 0.0)]
    aP = np.abs(r[:, 1]); neg = (r[:, 4] + r[:, 5]) < -1e-12 * aP
    arr = np.array(sets2)
    print("\n Grid (ii), F1/4, mu = 0: distribution of the outer-wall negative sets over the parameters (value: number of negative sets / number of sets with that value)")
    for j, name in enumerate(("kap", "Dm", "lm", "ls1")):
        vals = sorted(set(arr[:, j]))
        print("   " + name + ": " + ", ".join(f"{v:g}: {int(neg[arr[:, j] == v].sum())}/{int((arr[:, j] == v).sum())}" for v in vals))
    vals = sorted(set(arr[:, 4]))
    print("   ls2: " + ", ".join(f"{v:g}: {int(neg[arr[:, 4] == v].sum())}/{int((arr[:, 4] == v).sum())}" for v in vals))
    for cname in ("Z", "S1/4"):
        r = R[("ii", cname, 0.5)]
        aP = np.abs(r[:, 1]); ni = (r[:, 2] + r[:, 3]) < -1e-12 * aP; no = (r[:, 4] + r[:, 5]) < -1e-12 * aP
        print(f" Grid (ii), {cname}, mu = 0.5: negative fraction inner/outer for ls1 = 0: {ni[arr[:, 3] == 0].mean() * 100:.1f} / {no[arr[:, 3] == 0].mean() * 100:.1f} %;"
              f" ls1 > 0: {ni[arr[:, 3] > 0].mean() * 100:.1f} / {no[arr[:, 3] > 0].mean() * 100:.1f} %;"
              f" lm = 0.2: {ni[arr[:, 2] == 0.2].mean() * 100:.1f} / {no[arr[:, 2] == 0.2].mean() * 100:.1f} %")

    # ---------- (iii) third grid
    print("\n" + "=" * 110)
    print("3) Grid (iii): equal inner/outer slip, 3645 sets, threshold D < -1e-12 |G|")
    print("=" * 110)
    print(" cond   mu   | inner %  outer %")
    sets3 = G_["iii"]
    for cname in KOS:
        for mu in MU:
            r = R[("iii", cname, mu)]
            aG = np.abs(r[:, 0])
            ni = (r[:, 2] + r[:, 3]) < -1e-12 * aG; no = (r[:, 4] + r[:, 5]) < -1e-12 * aG
            fi, fo = round(ni.mean() * 100, 1), round(no.mean() * 100, 1)
            print(f" {cname:5s} {mu:+4.1f} | {fi:6.1f}  {fo:6.1f}")
            for wall, neg in (("inner", ni), ("outer", no)):
                rows.append(dict(grid="iii", condition=cname, chi=KOS[cname][0], n_spin=KOS[cname][1], mu=mu, wall=wall, n_sets=len(sets3),
                                 threshold="D<-1e-12|G|", negative_count=int(neg.sum()), negative_fraction=f"{neg.mean():.6f}",
                                 min_D_over_P="", couple_negative_fraction="", min_couple_over_P="", counterexample="", max_closure=""))

    # ---------- single values (kap = 2, Dm = 0.5, lm = 2)
    print("\n4) Single values (kap = 2, Dm = 0.5, lm = 2)")
    s = WallConditionSolution(2.0, 0.5, 2.0, 1.0, 0.05, 0.0, 0.0, 0.0)
    P = -s.G_closed(); a1, a2, b1, b2 = wall_terms(s)
    print(f"  Z, mu = 0, ls1 = 1, ls2 = 0.05: couple-stress part of the inner wall / P = {a2 / P * 100:+.4f} %")
    s = WallConditionSolution(2.0, 0.5, 2.0, 0.1, 0.05, 0.0, 0.0, 0.9)
    P = -s.G_closed() * 0.1
    print(f"  Z, mu = 0.9, ls1 = 0.1, ls2 = 0.05: P_motor = {P:+.4f}, bulk = {bulk_dissipation(s):+.4f}")

    # ---------- acceptance summary
    print("\n" + "=" * 110)
    print("5) Summary of the acceptance criteria")
    print("=" * 110)
    c1 = all(accept[("i", k, mu)][0] == 0 and accept[("i", k, mu)][1] == 0 for k in ("S1/2", "W") for mu in MU)
    c1b = all(int(((R[(g, k, mu)][:, 2] + R[(g, k, mu)][:, 3]) < -1e-12 * np.abs(R[(g, k, mu)][:, 1])).sum()) == 0 and
              int(((R[(g, k, mu)][:, 4] + R[(g, k, mu)][:, 5]) < -1e-12 * np.abs(R[(g, k, mu)][:, 1])).sum()) == 0
              for g in ("ii", "iii") for k in ("S1/2", "W") for mu in MU)
    cmax = max(v[2] for kk, v in accept.items() if kk[0] == "i")
    cmax2 = max(v[3] for kk, v in accept.items() if kk[0] == "i")
    c4 = max(accept[("co", "S1/2")], accept[("co", "W")])
    print(f"  (a) S1/2 and W: no negative case, grid (i), all mu: {yesno(c1)};  grids (ii) and (iii), all mu: {yesno(c1b)}")
    print(f"  (b) closure of the power balance (grid (i), 5 conditions x 4 mu x 32 256): max relative to |P| {cmax:.2e}  <= 1e-11: {yesno(cmax <= 1e-11)};"
          f"  relative to the term scale max {cmax2:.2e}  <= 1e-11: {yesno(cmax2 <= 1e-11)}")
    for cname in KOS:
        print(f"      {cname:5s}: closure relative to |P|, mu = 0, 0.5, 0.9, -1: " + ", ".join(f"{accept[('i', cname, mu)][2]:.1e}" for mu in MU)
              + "   | relative to the term scale: " + ", ".join(f"{accept[('i', cname, mu)][3]:.1e}" for mu in MU))
    if accept["sign"] is None:
        print("  (c) grid (ii) reproduces the recorded ratios of the sign script: not checked (recorded output not found)")
    else:
        print(f"  (c) grid (ii) reproduces the recorded ratios of the sign script: {yesno(accept['sign'])}")
    zs = {k: [accept[('i', k, mu)][0] + accept[('i', k, mu)][1] for mu in MU] for k in ("Z", "S1/4", "F1/4")}
    print(f"  (d) number of counter-examples for Z, S1/4, F1/4 (grid (i), mu = 0, 0.5, 0.9, -1; inner + outer): {zs}; F1/4 at mu = 0: {zs['F1/4'][0]} > 0")
    print(f"  (e) torque for co-rotation, max |G|: S1/2 {accept[('co', 'S1/2')]:.2e}, W {accept[('co', 'W')]:.2e}  <= 1e-12: {yesno(c4 <= 1e-12)}")
    print(f"\nTotal time: {time.time() - t0:.1f} s")

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("CSV written:", CSV_PATH.name)


if __name__ == "__main__":
    main()
