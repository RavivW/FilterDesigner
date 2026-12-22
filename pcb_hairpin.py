"""pcb_hairpin.py - hairpin band-pass filter on microstrip (U-shaped half-wave resonators, tapped input / output).

Model: every hairpin is a half-wave resonator made of two arms and a short bend; the facing arms of neighbouring hairpins
form a coupled-line section (even / odd mode, Kobayashi dispersion, same field solver as pcb.py).  The whole filter is
solved as a nodal network (Y matrix) per frequency, so tap points, open-end effects and the coupling between neighbours
are in the circuit model.  Synthesis follows Hong & Lancaster: coupling coefficients M(i,i+1) = FBW / sqrt(g_i g_(i+1)) and
the external Q  Qe = g1 / FBW  are mapped to gaps and tap positions with the same circuit model, then 3 global parameters
(length scale, coupling factor, tap factor) are tuned against the ideal lumped response.

Not modelled: the coupling between the two arms of one hairpin, bend / T-junction discontinuities, radiation, and the
coupling between non-adjacent hairpins.  Confirm with an EM simulation (openEMS) - the correction factors of
apply_em_correction() work as for the parallel-coupled filter.
"""
from __future__ import annotations
import math
import numpy as np
import pcb as P
from pcb import C0, Section

_SEC_CACHE: dict = {}


def _coup_section(sub, w, s):
    key = (id(sub), round(w * 1e9), round(s * 1e9), P._NPER[0])
    r = _SEC_CACHE.get(key)
    if r is None:
        q = P.line_static(sub, w, s)
        r = Section("coupled", "K", 0.0, w, z0=math.sqrt(q["Z0e"] * q["Z0o"]), s=s, z0e=q["Z0e"], z0o=q["Z0o"], ee=q["ee"], eo=q["eo"])
        if len(_SEC_CACHE) > 4000: _SEC_CACHE.clear()
        _SEC_CACHE[key] = r
    return r


# ====================================================================================================== network solver
def _coupled_y(sub, sec, l, f):
    """4x4 Y matrix of two identical coupled lines, ports (1,2) = line 1 (near, far end), (3,4) = line 2"""
    ze, ge, zo, go = P._coupled_modes(sub, sec, f)
    se = (1 / ze) / np.tanh(ge * l); so = (1 / zo) / np.tanh(go * l)
    me = -(1 / ze) / np.sinh(ge * l); mo = -(1 / zo) / np.sinh(go * l)
    a, b = 0.5 * (se + so), 0.5 * (se - so); c, d = 0.5 * (me + mo), 0.5 * (me - mo)
    return np.array([[a, c, b, d], [c, a, d, b], [b, d, a, c], [d, b, c, a]], complex)


def _assemble(sub, par, f, t_in, t_out):
    """nodal admittance matrix.  The arms are 2n parallel lines  L0 R0 L1 R1 ...  coupled pairwise to their neighbours
    (gaps gin, s1, gin, s2, ...); a line that belongs to two pairs is counted once (one isolated line is subtracted).
    Tapped arms (L0, R_n-1) are split at the tap; the partner arm gets an internal node there."""
    n = par["n"]; w = par["w"]; Lm = par["Lm"]; lb = par["bend"]; ln = par["line"]; gaps = par["gaps"]; gin = par["gin"]
    nt = 4 * n; tin = tout = xin = xout = None
    if t_in is not None: tin = nt; xin = nt + 1; nt += 2
    if t_out is not None: tout = nt; xout = nt + 1; nt += 2
    Y = np.zeros((nt, nt), complex)
    z, g = ln.gamma(f); Y0 = 1 / z
    yoc = 1j * 2 * math.pi * f * par["coc"]

    def line(a, b, l, sign=1.0):
        gl = g * l; y11 = sign * Y0 / np.tanh(gl); y12 = -sign * Y0 / np.sinh(gl)
        Y[a, a] += y11; Y[b, b] += y11; Y[a, b] += y12; Y[b, a] += y12

    def pair(n1a, n1b, n2a, n2b, l, gap):
        yc = _coupled_y(sub, _coup_section(sub, w, gap), l, f)
        idx = [n1a, n1b, n2a, n2b]
        for p in range(4):
            for q in range(4): Y[idx[p], idx[q]] += yc[p, q]

    A = lambda i: 4 * i; B = lambda i: 4 * i + 1; C = lambda i: 4 * i + 2; D = lambda i: 4 * i + 3
    for i in range(n):
        line(B(i), C(i), lb)
        Y[A(i), A(i)] += yoc; Y[D(i), D(i)] += yoc
        if i == 0 and tin is not None:
            t = max(min(t_in, Lm - 1e-6), 1e-6)
            pair(B(i), tin, C(i), xin, t, gin); pair(tin, A(i), xin, D(i), Lm - t, gin)
        elif i == n - 1 and tout is not None:
            t = max(min(t_out, Lm - 1e-6), 1e-6)
            pair(C(i), tout, B(i), xout, t, gin); pair(tout, D(i), xout, A(i), Lm - t, gin)
        else:
            pair(B(i), A(i), C(i), D(i), Lm, gin)
        if i < n - 1: pair(C(i), D(i), B(i + 1), A(i + 1), Lm, gaps[i])
    for i in range(n - 1):
        line(C(i), D(i), Lm, -1.0)                       # R_i sits in two pairs
        line(B(i + 1), A(i + 1), Lm, -1.0)               # L_i+1 sits in two pairs
    return Y, tin, tout, A, D


def hp_s(sub, par, f, tap=True):
    """(S11, S21) of the whole filter at frequencies f (reference planes at the tap points, Z0 = par['z0'])"""
    f = np.atleast_1d(np.asarray(f, float)); z0 = par["z0"]
    s11 = np.zeros(len(f), complex); s21 = np.zeros(len(f), complex)
    for k, fv in enumerate(f):
        Y, tin, tout, *_ = _assemble(sub, par, fv, par["t_in"], par["t_out"])
        Y[tin, tin] += 1 / z0; Y[tout, tout] += 1 / z0
        I = np.zeros(len(Y), complex); I[tin] = 1 / z0
        V = np.linalg.solve(Y, I)
        s11[k] = 2 * V[tin] - 1; s21[k] = 2 * V[tout]
    return s11, s21


# ====================================================================================================== extraction helpers
class _Lossless:
    """lossless copy of the substrate and ideal copper while extracting k(s) and Qe(t)"""
    def __init__(self, sub, par):
        import copy
        self.sub = copy.copy(sub); self.sub.tand = 0.0; self.sub.rough = 0.0
        self.par = dict(par); self.par["line"] = P.Line(self.sub, par["w"])
    def __enter__(self):
        self._old = P.SIGMA_CU; P.SIGMA_CU = 1e18; return self.sub, self.par
    def __exit__(self, *a): P.SIGMA_CU = self._old


def _peaks(f, a):
    out = []
    for i in range(1, len(a) - 1):
        if a[i] > a[i - 1] and a[i] >= a[i + 1]:
            d = a[i - 1] - 2 * a[i] + a[i + 1]
            off = 0.5 * (a[i - 1] - a[i + 1]) / d if d != 0 else 0.0
            out.append((f[i] + off * (f[1] - f[0]), a[i]))
    return out


def coupling_k(sub, par0, s, f0, npt=1500):
    """coupling coefficient of two neighbouring hairpins with the gap s (two weakly excited resonators; split of the two modes)"""
    with _Lossless(sub, par0) as (sub, par):
        par["n"] = 2; par["gaps"] = [s]
        fs = f0 * np.linspace(0.85, 1.15, npt); cp = 0.05e-15
        amp = np.zeros(npt)
        for k, fv in enumerate(fs):
            Y, _, _, A, D = _assemble(sub, par, fv, None, None)
            yp = 1j * 2 * math.pi * fv * cp / (1 + 1j * 2 * math.pi * fv * cp * par["z0"])
            Y[A(0), A(0)] += yp; Y[D(1), D(1)] += yp
            I = np.zeros(len(Y), complex); I[A(0)] = yp
            amp[k] = abs(np.linalg.solve(Y, I)[D(1)])
    pk = sorted(_peaks(fs, 20 * np.log10(amp + 1e-30)), key=lambda p: -p[1])[:2]
    if len(pk) < 2: return None
    f1, f2 = sorted(p[0] for p in pk)
    if pk[1][1] < pk[0][1] - 25: return None
    return (f2 * f2 - f1 * f1) / (f2 * f2 + f1 * f1)


def external_q(sub, par0, t, f0, npt=200):
    """Qe of one hairpin tapped at distance t from the bend centre line (single-port group delay at resonance)"""
    with _Lossless(sub, par0) as (sub, par):
        par["n"] = 1; par["gaps"] = []; z0 = par["z0"]
        def sweep(fs):
            ph = np.zeros(len(fs))
            for k, fv in enumerate(fs):
                Y, tin, _, *_ = _assemble(sub, par, fv, t, None)
                Y[tin, tin] += 1 / z0
                I = np.zeros(len(Y), complex); I[tin] = 1 / z0
                ph[k] = np.angle(2 * np.linalg.solve(Y, I)[tin] - 1)
            ph = np.unwrap(ph); return -np.gradient(ph, 2 * math.pi * fs)
        fs = f0 * np.linspace(0.9, 1.1, npt); tau = sweep(fs); k = int(np.argmax(tau)); fr = fs[k]
        for width in (0.02, 0.004):                         # refine around the resonance (narrow lines at weak taps)
            fs = fr * np.linspace(1 - width, 1 + width, npt); tau = sweep(fs); k = int(np.argmax(tau)); fr = fs[k]
    return 2 * math.pi * fr * tau[k] / 4, fr


def _tables(sub, par0, f0, fbw_hint=None):
    """k(s) and Qe(t) tables for the geometry of par0"""
    s_grid = np.geomspace(0.03e-3, 1.5e-3, 16); ks = []; ss = []
    for s in s_grid:
        k = coupling_k(sub, par0, s, f0)
        if k is not None and k > 0: ss.append(s); ks.append(k)
    ss = np.array(ss); ks = np.array(ks)
    keep = np.ones(len(ks), bool)                                # k must fall monotonically with the gap
    for i in range(1, len(ks)): keep[i] = ks[i] < ks[:i][keep[:i]].min() if keep[:i].any() else True
    ss, ks = ss[keep], ks[keep]
    o = np.argsort(ks)
    ks_s, ss_s = ks[o], ss[o]                                   # increasing k  <-> decreasing s
    Lm = par0["Lm"]; t_grid = np.geomspace(0.004, 0.97, 34) * Lm; qs = []
    for t in t_grid: qs.append(external_q(sub, par0, t, f0)[0])
    qs = np.array(qs); o = np.argsort(qs)
    return dict(k=ks_s, s=ss_s, q=qs[o], t=t_grid[o], tq=(t_grid, qs))


def _gap_for_k(tab, k):
    return float(np.exp(np.interp(math.log(k), np.log(tab["k"]), np.log(tab["s"]))))


def _tap_for_q(tab, q):
    return float(np.interp(math.log(q), np.log(tab["q"]), tab["t"]))


# ====================================================================================================== design
def _params(sub, w, z0, f0, gin):
    ln = P.Line(sub, w)
    z, g = ln.gamma(f0); beta = g.imag
    ext = P.open_end_ext(sub, w, ln.e0)
    coc = ext * math.sqrt(ln.e0) / (ln.z00 * C0)
    bend = w + gin
    ltot = math.pi / beta - 2 * ext
    Lm = max((ltot - bend) / 2, 0.5e-3)
    return dict(w=w, Lm=Lm, bend=bend, line=ln, coc=coc, z0=z0, gin=gin, ext=ext)


def _layout(sub, par, w50):
    """copper rectangles in mm (hairpins side by side, open ends up, bends at y = 0 ... w)"""
    mm = 1e3; w = par["w"] * mm; gin = par["gin"] * mm; Lm = par["Lm"] * mm; n = par["n"]; w5 = w50 * mm
    out = []; X = 0.0; xs = []
    for i in range(n):
        xs.append(X)
        out.append((f"hp{i}_bend", X, 0.0, X + 2 * w + gin, w))
        out.append((f"hp{i}_L", X, 0.0, X + w, Lm + w / 2))
        out.append((f"hp{i}_R", X + w + gin, 0.0, X + 2 * w + gin, Lm + w / 2))
        if i < n - 1: X += 2 * w + gin + par["gaps"][i] * mm
    yi = w / 2 + par["t_in"] * mm; yo = w / 2 + par["t_out"] * mm
    out.append(("feed1", -3.0, yi - w5 / 2, 0.0, yi + w5 / 2))
    xe = xs[-1] + 2 * w + gin
    out.append(("feed2", xe, yo - w5 / 2, xe + 3.0, yo + w5 / 2))
    return out


def design_bpf_hp(sub, f1, f2, approx="chebyshev", n=3, ripple_db=0.1, z0=50.0, tune=True, gin=None, zres=None):
    import filterlib as fl
    if n < 2: raise ValueError("hairpin filter: order >= 2")
    g, gl = fl.ladder_g(approx, n, ripple_db); g = list(g) + [gl]
    f0 = math.sqrt(f1 * f2); fbw = (f2 - f1) / f0
    if fbw > 0.25: raise ValueError("hairpin filters are narrow-band (fractional bandwidth <~ 20 %)")
    w50 = P.width_for_z0(sub, z0)
    w = P.width_for_z0(sub, zres) if zres else w50
    qmax = max(g[0], g[n - 1] * g[n]) / fbw
    auto = not gin
    gin = gin if gin else max(2 * w, 0.8e-3)
    for _ in range(8):                                            # the tap can only reach Qe(max) when the bend is short
        par = _params(sub, w, z0, f0, gin)
        par["n"] = n; par["gaps"] = [0.5e-3] * (n - 1); par["t_in"] = par["t_out"] = 0.3 * par["Lm"]
        qlim = external_q(sub, par, 0.004 * par["Lm"], f0)[0]
        if not auto or qlim >= 1.3 * qmax or gin <= 1.1 * w: break
        gin = max(0.75 * gin, 1.05 * w)
    tab = _tables(sub, par, f0)
    qwarn = f"the required external Q ({qmax:.0f}) is larger than the tap can reach ({tab['q'][-1]:.0f}): use a narrower resonator line (resonator Z) or a smaller arm spacing" if qmax > tab["q"][-1] else ""
    M = [fbw / math.sqrt(g[i] * g[i + 1]) for i in range(n - 1)]
    qe_in = g[0] / fbw; qe_out = g[n - 1] * g[n] / fbw
    d = P.PcbDesign("BPF-HP", sub, [], (f1, f2), z0, {"g": g, "f0": f0, "fbw": fbw, "approx": approx, "n": n, "ripple": ripple_db,
                                                       "w50": w50, "M": M, "qe": (qe_in, qe_out), "tab": tab, "par": par, "length_scale": 1.0,
                                                       "kappa": 1.0, "qfac": 1.0})
    if qwarn: d.notes.append(qwarn)
    d.info["solver"] = lambda dd, f: hp_s(dd.sub, dd.info["par"], f)
    hp_rebuild(d, 1.0, 1.0, 1.0)
    d.notes.append("Hong-Lancaster synthesis: M(i,i+1) = FBW/sqrt(g_i g_i+1), Qe = g1/FBW; gaps and tap positions from the circuit model (two-resonator split / single-port group delay)")
    d.notes.append("the coupling between the two arms of one hairpin, bends and T-junctions are not modelled: use the length / coupling factors after an openEMS run")
    if tune: _tune(d)
    return d


def hp_rebuild(d, length_scale, kfac, qfac):
    """rebuild the geometry with a length scale (arms), a coupling factor (k targets) and a tap factor (Qe targets)"""
    par = d.info["par"]; tab = d.info["tab"]; f0 = d.info["f0"]
    base = d.info.get("_Lm0")
    if base is None: base = d.info["_Lm0"] = par["Lm"]
    par["Lm"] = base * length_scale
    par["gaps"] = [_gap_for_k(tab, m * kfac) for m in d.info["M"]]
    qi, qo = d.info["qe"]
    par["t_in"] = min(_tap_for_q(tab, qi * qfac), 0.97 * base) * length_scale
    par["t_out"] = min(_tap_for_q(tab, qo * qfac), 0.97 * base) * length_scale
    d.info.update(length_scale=length_scale, kappa=kfac, qfac=qfac)
    d.sections = []
    for j, s in enumerate(par["gaps"]):
        sec = _coup_section(d.sub, par["w"], s)
        sec = Section("coupled", f"K{j+1}", par["Lm"], par["w"], z0=sec.z0, s=s, z0e=sec.z0e, z0o=sec.z0o, ee=sec.ee, eo=sec.eo)
        d.sections.append(sec)
    d.info["rects"] = _layout(d.sub, par, d.info["w50"])
    return d


def _tune(d):
    from scipy.optimize import minimize
    sub = d.sub; f0 = d.info["f0"]; fbw = d.info["fbw"]; g = d.info["g"][:-1]
    f = f0 * np.linspace(0.8, 1.2, 80)
    x = np.abs(f / f0 - f0 / f) / fbw
    t21, t11 = P._ladder_ideal_db(g, 1.0, x, 1.0, d.z0, both=True)
    wt = np.where(x <= 1.0, 1.0, 0.4)
    def cost(p):
        hp_rebuild(d, math.exp(p[0]), math.exp(p[1]), math.exp(p[2]))
        s11, s21 = d.s21(f)
        a21 = 20 * np.log10(np.abs(s21) + 1e-12); a11 = 20 * np.log10(np.abs(s11) + 1e-12)
        off = np.mean((a21 - t21)[x < 0.8])
        e21 = np.maximum(a21 - off, -40) - np.maximum(t21, -40)
        e11 = np.maximum(a11, -30) - np.maximum(t11, -30)
        return float(np.sum(wt * (e21 ** 2 + 0.3 * e11 ** 2)))
    best = None
    for c in ((0.0, 0.0, 0.0), (-0.02, 0.05, 0.1)):
        sim = np.array([c, [c[0] + 0.02, c[1], c[2]], [c[0], c[1] + 0.08, c[2]], [c[0], c[1], c[2] + 0.1]])
        r = minimize(cost, np.array(c), method="Nelder-Mead", options={"initial_simplex": sim, "xatol": 3e-4, "fatol": 1e-3, "maxiter": 90})
        if best is None or r.fun < best.fun: best = r
    hp_rebuild(d, math.exp(best.x[0]), math.exp(best.x[1]), math.exp(best.x[2]))
    d.info["tune_cost"] = float(best.fun)
