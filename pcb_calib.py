"""pcb_calib.py - calibrate the physical layout of a parallel-coupled BPF against an openEMS result.

The ABCD model and the 3-D simulation disagree (centre frequency, bandwidth).  We assume the simulation behaves like the ABCD model with
an *effective* length scale and coupling strength:  EM(design)  ~  ABCD(length_scale * a, kappa * b).   The fit gives (a, b); the layout is
then corrected by (1/a, 1/b) so that the simulation lands on the intended (tuned) response.  One or two iterations normally suffice.

    fit_effective(design, result_csv)   -> (a, b, cost)
    corrected_factors(design, csv)      -> (ls_factor, k_factor)   to be passed to pcb.apply_em_correction
"""
from __future__ import annotations
import math, copy
import numpy as np
import pcb as P
import pcb_openems as E


def read_result(path):
    m = np.genfromtxt(path, delimiter=",", names=True)
    return m["f_Hz"], m["S21_dB"], m["S11_dB"]


def _model(d: P.PcbDesign, ls, kp, f, lossy=True):
    dd = copy.deepcopy(d)
    P.bpf_rebuild(dd, ls, kp)
    dd = E._with_feeds(dd)
    old = P.SIGMA_CU
    if not lossy:
        dd.sub.t = 0.0; dd.sub.rough = 0.0
    try:
        if not lossy: P.SIGMA_CU = 1e30
        for s in dd.sections: s._line = None
        s11, s21 = dd.s21(f)
    finally:
        P.SIGMA_CU = old
    db = lambda x: 20 * np.log10(np.abs(x) + 1e-12)
    return db(s21), db(s11)


def fit_effective(d: P.PcbDesign, csv_path, span=0.35, floor=-30.0, w11=0.5):
    from scipy.optimize import minimize
    f, e21, e11 = read_result(csv_path)
    f0 = d.info["f0"]
    sel = np.abs(f / f0 - 1) < span
    f, e21, e11 = f[sel], e21[sel], e11[sel]
    ls0, k0 = d.info["length_scale"], d.info["kappa"]
    P._NPER[0] = 14
    try:
        def cost(p):
            if abs(p[0]) > 0.15 or abs(p[1]) > 1.2: return 1e9 * (1 + abs(p[0]) + abs(p[1]))
            try:
                m21, m11 = _model(d, ls0 * math.exp(p[0]), k0 * math.exp(p[1]), f)
            except ValueError:
                return 1e9
            return float(np.sum((np.maximum(e21, floor) - np.maximum(m21, floor)) ** 2 + w11 * (np.maximum(e11, floor) - np.maximum(m11, floor)) ** 2))
        best = None
        for c in ((0.0, 0.0), (-0.03, -0.3), (0.03, 0.3)):
            sim = np.array([c, [c[0] + 0.02, c[1]], [c[0], c[1] + 0.15]])
            r = minimize(cost, np.array(c), method="Nelder-Mead", options={"initial_simplex": sim, "xatol": 2e-4, "fatol": 1e-2, "maxiter": 90})
            if best is None or r.fun < best.fun: best = r
    finally:
        P._NPER[0] = 28
    return math.exp(best.x[0]), math.exp(best.x[1]), float(best.fun) / max(len(f), 1)


def corrected_factors(d: P.PcbDesign, csv_path, band=True):
    """band=True: fit only around the pass band (+-12 %), floor -25 dB, S11 weighted 1.5 (matches the pass band, ignores far leakage)."""
    a, b, c = fit_effective(d, csv_path, span=0.12, floor=-25.0, w11=1.5) if band else fit_effective(d, csv_path)
    return 1.0 / a, 1.0 / b, c


if __name__ == "__main__":
    import sys
    print("use from pcb_gui (Calibrate from openEMS result ...) or: import pcb_calib; pcb_calib.corrected_factors(design, 'ems_result.csv')")
