"""pcb_openems.py - writes a stand-alone openEMS Python script for a microstrip filter designed with pcb.py.

    write_openems_script(design, "my_filter_ems.py")

creates   my_filter_ems.py              (run it with the Python that has openEMS: WSL2 venv or Windows)
          my_filter_ems_model.csv       (the ABCD-model S21 / S11 used for the comparison plot)

The generated script
  * builds the geometry (ground plane, substrate, copper rectangles, two MSL ports with 50 ohm feeds),
  * meshes it with the 1/3 - 2/3 rule at every metal edge,
  * without arguments only writes the geometry XML (view with AppCSXCAD) and prints the cell count,
  * with --run simulates and writes my_filter_ems_result.csv + a comparison plot against the model.
Copper is modelled as a PEC sheet (zero thickness, no conductor loss); dielectric loss is set at the centre frequency
as kappa = w eps0 er tand.  The comparison therefore uses the model with t = 0 and lossless copper ("matched").
"""
from __future__ import annotations
import json, math, os
import numpy as np
import pcb as P


def _with_feeds(d: P.PcbDesign):
    """the openEMS reference planes sit at the outer end of the feed lines: put the same 50-ohm line lengths into the model"""
    import copy
    dd = copy.deepcopy(d)
    lf = d.info.get("feed_len_mm", 3.0) * 1e-3
    if lf > 0:
        w = d.info["w50"]
        mk = lambda n: P.Section("line", n, lf, w, z0=d.z0)
        dd.sections = [mk("F1")] + list(dd.sections) + [mk("F2")]
    return dd


def _model_csv(d: P.PcbDesign, f, path):
    import copy
    d1 = _with_feeds(d)
    s11, s21 = d1.s21(f)
    d2 = _with_feeds(d)
    d2.sub.t = 0.0; d2.sub.rough = 0.0
    old = P.SIGMA_CU
    try:
        P.SIGMA_CU = 1e30                                          # lossless copper for the like-for-like comparison
        for s in d2.sections: s._line = None
        m11, m21 = d2.s21(f)
    finally:
        P.SIGMA_CU = old
    db = lambda x: 20 * np.log10(np.abs(x) + 1e-12)
    ide = np.full(len(f), np.nan)
    try:
        g = d.info["g"]; n = d.info["n"]
        if d.kind == "LPF-SI": ide = P._ladder_ideal_db(g[:n], 1, f, d.f_edges[0], d.z0)
        elif d.kind == "BPF-PC":
            f0 = d.info["f0"]; xx = np.abs(f / f0 - f0 / f) / d.info["fbw"]; ide = P._ladder_ideal_db(g[:n], 1, xx, 1.0, d.z0)
    except Exception:
        pass
    with open(path, "w") as fh:
        fh.write("f_Hz,S21_model_dB,S11_model_dB,S21_matched_dB,S11_matched_dB,S21_ideal_dB\n")
        for a, b, c, e, g, i in zip(f, db(s21), db(s11), db(m21), db(m11), ide): fh.write(f"{a:.6e},{b:.4f},{c:.4f},{e:.4f},{g:.4f},{i:.4f}\n")


def sim_range(d: P.PcbDesign):
    if d.info.get("sim"): return d.info["sim"]
    if d.kind == "LPF-SI": return 0.05 * d.f_edges[0], 3.0 * d.f_edges[0]
    return 0.6 * d.info["f0"], 1.5 * d.info["f0"]


def write_openems_script(d: P.PcbDesign, path: str, fmin=None, fmax=None, cells_per_lambda=20, nts=800000, end_criteria=1e-5):
    sub = d.sub
    lo, hi = sim_range(d)
    fmin = fmin or lo; fmax = fmax or hi
    rects = P.layout_rects(d)                                        # mm
    feeds = [r for r in rects if r[0].startswith("feed")]
    metal = [r for r in rects]
    h = sub.h * 1e3
    lam_min = P.C0 / (fmax * math.sqrt(sub.er)) * 1e3                # mm, dielectric wavelength at fmax
    res = lam_min / cells_per_lambda
    f0 = 0.5 * (fmin + fmax)
    kappa = 2 * math.pi * f0 * P.EPS0 * sub.er * sub.tand
    half = 0.5 * (fmax - fmin)
    exc_fc = min(1.6 * half, 0.8 * f0)                              # wider than the analysed band: flat spectrum at the band edges
    cfg = dict(exc_f0=f0, exc_fc=exc_fc, name=os.path.splitext(os.path.basename(path))[0], er=sub.er, kappa=kappa, h=h, rects=[list(r) for r in metal],
               feeds=[list(r) for r in feeds], res=res, fmin=fmin, fmax=fmax, f0=f0, nts=nts, end=end_criteria,
               model_csv=os.path.splitext(os.path.basename(path))[0] + "_model.csv", z0=d.z0, kind=d.kind,
               desc=f"{d.kind} on {sub.name} h={h:g} mm")
    cfg["min_gap"] = min((s.s for s in d.sections if s.kind == "coupled"), default=0.0) * 1e3
    cfg["cells_estimate"] = estimate_cells(cfg)
    f = np.linspace(fmin, fmax, 401)
    _model_csv(d, f, os.path.splitext(path)[0] + "_model.csv")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(TEMPLATE.replace("@@CFG@@", json.dumps(cfg, indent=1)))
    return cfg


def estimate_cells(cfg):
    """rough upper estimate of the number of FDTD cells (uniform fill between the mesh lines, no 1.4 grading)"""
    rects = cfg["rects"]; res = cfg["res"]; h = cfg["h"]
    xs = sorted({round(a, 6) for r in rects for a in (r[1], r[3])}); ys = sorted({round(a, 6) for r in rects for a in (r[2], r[4])})
    feat = min(min(r[3] - r[1], r[4] - r[2]) for r in rects)
    dfine = min(res, feat / 4.0)
    if cfg.get("min_gap"): dfine = min(dfine, cfg["min_gap"])
    dfine = max(dfine, res / 12.0)
    lam0 = P.C0 / cfg["f0"] * 1e3
    margin = 8 * res * 1.2 + max(8 * h, lam0 / 8)
    def count(lines, lo, hi):
        pts = sorted(set([lo, hi] + [a + k * dfine / 3 for a in lines for k in (-1, 1)]))
        n = 0
        for a, b in zip(pts[:-1], pts[1:]):
            L = b - a
            n += max(1, int(math.ceil(L / (dfine if L < 3 * dfine else res))) if L < 6 * dfine else int(math.ceil(math.log(1 + (L / dfine) * 0.4) / math.log(1.4))) + int(math.ceil(L / res)))
        return n
    nx = count(xs, xs[0] - 12 * res, xs[-1] + 12 * res); ny = count(ys, ys[0] - margin, ys[-1] + margin)
    nz = int(min(12, max(4, math.ceil(h / (res / 2))))) + int(math.ceil((8 * h if h * 8 > lam0 / 8 else lam0 / 8) / res)) + 6
    return nx * ny * nz


TEMPLATE = r'''#!/usr/bin/env python3
# openEMS model written by pcb_openems.py -- microstrip filter (PEC copper sheet, lossy dielectric via kappa).
#   python NAME.py            -> writes geometry XML + prints the cell count (view with AppCSXCAD)
#   python NAME.py --run      -> simulate, write NAME_result.csv and NAME_compare.png
import os, sys, json
import numpy as np
from CSXCAD import ContinuousStructure
from openEMS import openEMS
from openEMS.physical_constants import C0, EPS0

CFG = json.loads(r"""@@CFG@@""")
here = os.path.dirname(os.path.abspath(__file__))
name = CFG["name"]; sim_path = os.path.join(here, name + "_sim")
unit = 1e-3                                           # all geometry in mm
rects = CFG["rects"]; feeds = CFG["feeds"]
h = CFG["h"]; res = CFG["res"]
fmin, fmax, f0 = CFG["fmin"], CFG["fmax"], CFG["f0"]

def _arg(flag, default, cast=float):
    return cast(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default
res = res / _arg("--resfactor", 1.0)                    # e.g. --resfactor 2 : twice as fine mesh (8x cells, ~16x time) for a convergence check
NTS = _arg("--nts", CFG["nts"], int); END = _arg("--end", CFG["end"])      # e.g.  --run --nts 600000 --end 1e-4
FDTD = openEMS(NrTS=NTS, EndCriteria=END)
FDTD.SetGaussExcite(CFG["exc_f0"], CFG["exc_fc"])
FDTD.SetBoundaryCond(["PML_8", "PML_8", "PML_8", "PML_8", "PEC", "PML_8"])    # x-, x+, y-, y+, z- (ground), z+
CSX = ContinuousStructure()
FDTD.SetCSX(CSX)
mesh = CSX.GetGrid()
mesh.SetDeltaUnit(unit)

# ---------------------------------------------------------------- domain
xmin = min(r[1] for r in rects); xmax = max(r[3] for r in rects)
ymin = min(r[2] for r in rects); ymax = max(r[4] for r in rects)
lam0 = C0 / f0 / unit                                  # free-space wavelength [mm]
pad_x = 12 * res                                       # feed lines run 12 cells into the boundary: 8 cells PML + 4 cells clean line
margin = 8 * res * 1.2 + max(8 * h, lam0 / 8)         # PML thickness (8 cells) + clearance for the fringing fields
air = margin
X0, X1 = xmin - pad_x, xmax + pad_x
Y0, Y1 = ymin - margin, ymax + margin
Z1 = h + air

# ---------------------------------------------------------------- materials
sub = CSX.AddMaterial("substrate", epsilon=CFG["er"], kappa=CFG["kappa"])
sub.AddBox([X0, Y0, 0], [X1, Y1, h], priority=1)
pec = CSX.AddMetal("copper")
DROP = [s for s in _arg("--drop", "", str).split(",") if s]   # diagnostic: --drop strip2  removes that copper
if DROP: print("DROPPED copper:", DROP, "(diagnostic run - the filter chain is broken on purpose)")
for nm, x0, y0, x1, y1 in rects:
    if nm in DROP: continue
    if nm == "feed1": x0 -= pad_x
    if nm == "feed2": x1 += pad_x
    pec.AddBox([x0, y0, h], [x1, y1, h], priority=10)

# ---------------------------------------------------------------- mesh (1/3 - 2/3 rule at every copper edge)
def edge_lines(vals_lo, vals_hi, d):
    """lines ON every copper edge plus the 1/3-2/3 refinement: d/3 outside the metal, 2d/3 inside"""
    out = []
    for e in vals_lo: out += [e - d / 3.0, e, e + 2 * d / 3.0]
    for e in vals_hi: out += [e + d / 3.0, e, e - 2 * d / 3.0]
    return out

def merge_lines(edges, extra, tol):
    """all copper-edge lines are kept; refinement lines closer than tol to an existing line are dropped"""
    keep = sorted(set(edges))
    for a in sorted(extra):
        if min(abs(a - k) for k in keep) > tol: keep.append(a)
    return sorted(keep)

feat = min(min(r[3] - r[1], r[4] - r[2]) for r in rects)
GAPCELLS = _arg("--gapcells", 2, int)                  # FDTD cells across the narrowest coupling gap (2 or 3; 1 = old behaviour)
dfine = min(res, feat / 4.0)
if CFG["min_gap"]:
    # lines at e+d/3 (gap side of one strip) and e'-d/3 (other strip): d = 3*gap/GAPCELLS puts GAPCELLS equal cells in the gap (2: d=1.5 gap, 3: d=gap)
    dfine = min(dfine, CFG["min_gap"] * (1.5 if GAPCELLS == 2 else 1.0))
if GAPCELLS <= 1: dfine = max(dfine, res / 12.0)
rnd = lambda s: sorted({round(a, 6) for a in s})
xs_lo = rnd(r[1] for r in rects); xs_hi = rnd(r[3] for r in rects)
ys_lo = rnd(r[2] for r in rects); ys_hi = rnd(r[4] for r in rects)
xl = merge_lines([X0, X1] + xs_lo + xs_hi, edge_lines(xs_lo, xs_hi, dfine), dfine / 10.0)
yl = merge_lines([Y0, Y1] + ys_lo + ys_hi, edge_lines(ys_lo, ys_hi, dfine), dfine / 10.0)
nz = _arg("--nz", int(min(16, max(6, np.ceil(h / (dfine / 1.5))))), int)     # cells across the substrate (cheap: does not change the time step)
zl = list(np.linspace(0, h, nz + 1)) + [Z1]
mesh.AddLine("x", xl); mesh.AddLine("y", yl); mesh.AddLine("z", zl)
mesh.SmoothMeshLines("all", res, 1.4)

# ---------------------------------------------------------------- ports (MSL ports on the two feed lines, 50 ohm reference)
f1 = [r for r in feeds if r[0] == "feed1"][0]; f2 = [r for r in feeds if r[0] == "feed2"][0]
# Port boxes run from the domain edge to the inner end of the 50-ohm feed (as in the openEMS MSL tutorials); source and measurement
# plane sit outside the 8-cell PML on the straight feed line.  start z = h, stop z = 0, excite -1: tutorial convention.
ports = []
ports.append(FDTD.AddMSLPort(1, pec, [X0, f1[2], h], [f1[3], f1[4], 0], "x", "z", excite=-1,
                             FeedShift=9 * res, MeasPlaneShift=f1[1] - X0, priority=10))
ports.append(FDTD.AddMSLPort(2, pec, [X1, f2[2], h], [f2[1], f2[4], 0], "x", "z", excite=0,
                             MeasPlaneShift=X1 - f2[3], priority=10))
# measurement planes = outer ends of the feed rectangles (the model compares with the same 50-ohm feed lengths in front of the filter)

ncell = np.prod([len(mesh.GetLines(d)) for d in "xyz"])
print(f"{CFG['desc']}   mesh {[len(mesh.GetLines(d)) for d in 'xyz']}  ~ {ncell/1e6:.1f} Mcells,  {fmin/1e9:.2f}-{fmax/1e9:.2f} GHz")

os.makedirs(sim_path, exist_ok=True)
CSX.Write2XML(os.path.join(sim_path, name + "_geometry.xml"))
if "--run" not in sys.argv:
    print("geometry written (view: AppCSXCAD %s); run again with --run to simulate" % os.path.join(sim_path, name + "_geometry.xml"))
    sys.exit(0)

# ---------------------------------------------------------------- run + post-processing
FDTD.Run(sim_path, cleanup=True, verbose=1)
f = np.linspace(fmin, fmax, 401)
for p in ports: p.CalcPort(sim_path, f)
s11 = ports[0].uf_ref / ports[0].uf_inc
s21 = ports[1].uf_ref / ports[0].uf_inc
db = lambda x: 20 * np.log10(np.abs(x) + 1e-12)
pw = np.abs(s11) ** 2 + np.abs(s21) ** 2
print("max |S11|^2+|S21|^2 = %.3f  (must be <= 1; larger => NOT converged / ports wrong)" % pw.max())
if pw.max() > 1.05: print("WARNING: passive-check failed -> result unreliable; raise --nts, lower --end, or check the ports in AppCSXCAD")
out = os.path.join(here, name + "_result.csv")
with open(out, "w") as fh:
    fh.write("f_Hz,S11_re,S11_im,S21_re,S21_im,S11_dB,S21_dB\n")
    for i in range(len(f)):
        fh.write(f"{f[i]:.6e},{s11[i].real:.6e},{s11[i].imag:.6e},{s21[i].real:.6e},{s21[i].imag:.6e},{db(s11[i]):.4f},{db(s21[i]):.4f}\n")
print("saved", out)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    mp = os.path.join(here, CFG["model_csv"])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(f / 1e9, db(s21), lw=2, label="S21 openEMS"); ax.plot(f / 1e9, db(s11), lw=1.5, label="S11 openEMS")
    if os.path.exists(mp):
        m = np.genfromtxt(mp, delimiter=",", names=True)
        ax.plot(m["f_Hz"] / 1e9, m["S21_matched_dB"], "k--", lw=1, label="S21 model (PEC, t=0)")
        ax.plot(m["f_Hz"] / 1e9, m["S11_matched_dB"], "k:", lw=1, label="S11 model (PEC, t=0)")
        ax.plot(m["f_Hz"] / 1e9, m["S21_model_dB"], color="gray", lw=0.8, label="S21 model (t, copper loss)")
        if "S21_ideal_dB" in m.dtype.names and np.isfinite(m["S21_ideal_dB"]).any():
            ax.plot(m["f_Hz"] / 1e9, m["S21_ideal_dB"], color="green", lw=1, ls="--", label="S21 ideal lumped (the target)")
    ax.set_ylim(-70, 3); ax.grid(alpha=.3); ax.set_xlabel("GHz"); ax.set_ylabel("dB"); ax.legend(loc="lower right"); ax.set_title(CFG["desc"])
    fig.tight_layout(); fig.savefig(os.path.join(here, name + "_compare.png"), dpi=110)
    print("saved", os.path.join(here, name + "_compare.png"))
except Exception as e:
    print("plot skipped:", e)
'''


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] == "ref":
        print(write_openems_script(P.comsol_reference(), sys.argv[2]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "thru":
        print(write_openems_script(P.through_line_reference(), sys.argv[2]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "ref2":
        print(write_openems_script(P.article_reference(), sys.argv[2]))
    else:
        print("usage: python pcb_openems.py ref NAME.py     (COMSOL coupled-line-filter reference case)")
