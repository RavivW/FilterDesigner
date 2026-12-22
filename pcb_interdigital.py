"""pcb_interdigital.py - interdigital band-pass filter on microstrip (n quarter-wave resonators, alternately short-circuited
at opposite ends with vias, tapped input / output on the end resonators).

Model: the n parallel lines are ONE multiconductor transmission line (MoM capacitance matrices with and without the
dielectric -> L, C -> modal Y matrix), so the coupling to non-adjacent lines is included.  Short circuits are via
inductances, open ends have the Hammerstad extension (as a capacitance), the taps split the multiconductor section.
Synthesis (Hong & Lancaster): M(i,i+1) = FBW / sqrt(g_i g_(i+1)),  Qe = g1 / FBW; gaps and tap positions come from tables
computed with the same circuit model, then 3 global parameters (length scale, coupling factor, tap factor) are tuned
against the ideal lumped response.

Not modelled: via pad / T-junction / end-effects beyond the above, radiation.  Confirm with an EM simulation (openEMS);
apply_em_correction() works with the length / coupling factors as for the other filters.
"""
from __future__ import annotations
import math
import numpy as np
import pcb as P
from pcb import C0, MU0, EPS0, Section

_CAP_CACHE: dict = {}
VIA_L_SCALE = 0.11     # via inductance of the model relative to the physical formula; 0.11 matches the EMS Sim / openEMS box via (calibrated), 1.0 = real via


# ====================================================================================================== multiconductor MoM
def cap_matrices(sub, widths, gaps):
    """capacitance matrices per unit length [F/m]: (C with dielectric, C0 air) for N parallel strips (finite metal thickness included)"""
    key = (round(sub.er, 4), round(sub.h * 1e9), round(sub.t * 1e9), tuple(round(w * 1e9) for w in widths), tuple(round(g * 1e9) for g in gaps))
    r = _CAP_CACHE.get(key)
    if r is not None: return r
    N = len(widths); nper = max(8, int(P._NPER[0] * 0.55))
    dws = [P._dw(sub, w) for w in widths]
    xl_s = []; xr_s = []; x = 0.0; own = []
    for i in range(N):
        we = widths[i] + dws[i]
        xs = P._grid(x, x + we, nper)
        xl_s.append(xs[:-1]); xr_s.append(xs[1:]); own += [i] * nper
        if i < N - 1: x += we + max(gaps[i] - 0.5 * (dws[i] + dws[i + 1]), 1e-7)
    xl = np.concatenate(xl_s); xr = np.concatenate(xr_s); xc = 0.5 * (xl + xr); wd = xr - xl; own = np.array(own)
    out = []
    for er in (sub.er, 1.0):
        Pm = P._pot_matrix(xc, xl, xr, er, sub.h)
        V = np.zeros((len(xc), N))
        for j in range(N): V[own == j, j] = 1.0
        sig = np.linalg.solve(Pm, V)
        Cm = np.array([[float(np.sum(sig[own == i, j] * wd[own == i])) for j in range(N)] for i in range(N)])
        out.append(0.5 * (Cm + Cm.T))
    if len(_CAP_CACHE) > 3000: _CAP_CACHE.clear()
    _CAP_CACHE[key] = tuple(out)
    return _CAP_CACHE[key]


class _Modal:
    """modal data of the N-line section (frequency independent part)"""
    def __init__(self, sub, widths, gaps):
        C, C0m = cap_matrices(sub, widths, gaps)
        L = np.linalg.inv(C0m) / C0 ** 2
        lam, T = np.linalg.eig(L @ C)
        lam = lam.real; T = T.real
        self.T = T; self.Ti = np.linalg.inv(T); self.vinv = np.sqrt(np.maximum(lam, 1e-30))     # 1/v of the modes
        self.Zinv = np.linalg.inv(L)                                                             # (jw L)^-1 = Zinv / (jw)
        self.N = len(widths)

    def Y(self, l, f, ds, alpha):
        w = 2 * math.pi * f
        gam = alpha + 1j * w * self.vinv * ds
        gl = gam * l
        f1 = gam / np.tanh(gl); f2 = gam / np.sinh(gl)
        F1 = (self.T * f1) @ self.Ti; F2 = (self.T * f2) @ self.Ti
        Zi = self.Zinv / (1j * w)
        Y11 = Zi @ F1; Y12 = -(Zi @ F2)
        return np.block([[Y11, Y12], [Y12, Y11]])


# ====================================================================================================== network
def _assemble(sub, par, f, t_in, t_out, lossless=False):
    N = par["N"]; Lm = par["Lm"]; mod = par["modal"]; sb = par["sb"]
    ln = par["line"]; z, ef, a = ln.at(f)
    ds = math.sqrt(ef / ln.e0); alpha = 0.0 if lossless else a
    # tap heights measured from the bottom plane
    hin = None if t_in is None else (t_in if sb[0] else Lm - t_in)
    hout = None if t_out is None else (t_out if sb[N - 1] else Lm - t_out)
    planes = sorted({0.0, Lm} | ({hin} if hin is not None else set()) | ({hout} if hout is not None else set()))
    # merge nearly equal planes
    pl = [planes[0]]
    for p in planes[1:]:
        if p - pl[-1] > 1e-7: pl.append(p)
    pl[-1] = Lm
    K = len(pl); n_nodes = K * N
    Y = np.zeros((n_nodes, n_nodes), complex)
    idx = lambda k, i: k * N + i
    for k in range(K - 1):
        Ys = mod.Y(pl[k + 1] - pl[k], f, ds, alpha)
        nodes = [idx(k, i) for i in range(N)] + [idx(k + 1, i) for i in range(N)]
        Y[np.ix_(nodes, nodes)] += Ys
    w = 2 * math.pi * f
    for i in range(N):
        short = idx(0, i) if sb[i] else idx(K - 1, i)
        opn = idx(K - 1, i) if sb[i] else idx(0, i)
        Y[short, short] += 1 / (1j * w * par["lvia"] + 1e-4)
        Y[opn, opn] += 1j * w * par["coc"][i]
    def near(h):
        return min(range(K), key=lambda k: abs(pl[k] - h))
    pin = idx(near(hin), 0) if hin is not None else None
    pout = idx(near(hout), N - 1) if hout is not None else None
    return Y, pin, pout, idx, K


def id_s(sub, par, f):
    f = np.atleast_1d(np.asarray(f, float)); z0 = par["z0"]
    s11 = np.zeros(len(f), complex); s21 = np.zeros(len(f), complex)
    for k, fv in enumerate(f):
        Y, pin, pout, *_ = _assemble(sub, par, fv, par["t_in"], par["t_out"])
        Y[pin, pin] += 1 / z0; Y[pout, pout] += 1 / z0
        I = np.zeros(len(Y), complex); I[pin] = 1 / z0
        V = np.linalg.solve(Y, I)
        s11[k] = 2 * V[pin] - 1; s21[k] = 2 * V[pout]
    return s11, s21


def _peaks(f, a):
    out = []
    for i in range(1, len(a) - 1):
        if a[i] > a[i - 1] and a[i] >= a[i + 1]:
            d = a[i - 1] - 2 * a[i] + a[i + 1]
            off = 0.5 * (a[i - 1] - a[i + 1]) / d if d != 0 else 0.0
            out.append((f[i] + off * (f[1] - f[0]), a[i]))
    return out


def _sub_par(par, N, gaps, widths=None):
    p = dict(par); p["N"] = N; p["gaps"] = list(gaps)
    p["sb"] = [(i % 2 == 0) for i in range(N)]
    widths = widths or [par["w"]] * N
    p["modal"] = _Modal(par["sub"], widths, gaps) if N > 1 else _Modal(par["sub"], widths, [])
    c0 = par.get("coc0", par["coc"]); p["coc0"] = c0; p["coc"] = [c0] * N
    return p


def coupling_k(par0, s, f0, npt=1200):
    """k of two neighbouring resonators (gap s): two weakly excited lines, split of the two modes (lossless)"""
    sub = par0["sub"]; p = _sub_par(par0, 2, [s]); cp = 0.05e-15
    fs = f0 * np.linspace(0.6, 1.4, npt); amp = np.zeros(npt)
    for k, fv in enumerate(fs):
        Y, _, _, idx, K = _assemble(sub, p, fv, None, None, lossless=True)
        yp = 1j * 2 * math.pi * fv * cp / (1 + 1j * 2 * math.pi * fv * cp * p["z0"])
        a = idx(K - 1, 0); b = idx(0, 1)                       # open ends: line 0 short at bottom (open at top), line 1 the opposite
        Y[a, a] += yp; Y[b, b] += yp
        I = np.zeros(len(Y), complex); I[a] = yp
        amp[k] = abs(np.linalg.solve(Y, I)[b])
    pk = sorted(_peaks(fs, 20 * np.log10(amp + 1e-30)), key=lambda q: -q[1])[:2]
    if len(pk) < 2: return None
    f1, f2 = sorted(q[0] for q in pk)
    if pk[1][1] < pk[0][1] - 30: return None
    return (f2 * f2 - f1 * f1) / (f2 * f2 + f1 * f1)


def external_q(par0, t, f0, npt=200):
    """Qe of one resonator tapped at distance t from the short-circuited end (single-port group delay at resonance, lossless)"""
    sub = par0["sub"]; p = _sub_par(par0, 1, []); z0 = p["z0"]
    def sweep(fs):
        ph = np.zeros(len(fs))
        for k, fv in enumerate(fs):
            Y, pin, _, *_ = _assemble(sub, p, fv, t, None, lossless=True)
            Y[pin, pin] += 1 / z0
            I = np.zeros(len(Y), complex); I[pin] = 1 / z0
            ph[k] = np.angle(2 * np.linalg.solve(Y, I)[pin] - 1)
        ph = np.unwrap(ph); return -np.gradient(ph, 2 * math.pi * fs)
    fs = f0 * np.linspace(0.7, 1.3, npt); tau = sweep(fs); k = int(np.argmax(tau)); fr = fs[k]
    for width in (0.03, 0.005):
        fs = fr * np.linspace(1 - width, 1 + width, npt); tau = sweep(fs); k = int(np.argmax(tau)); fr = fs[k]
    return 2 * math.pi * fr * tau[k] / 4, fr


def _tables(par0, f0):
    s_grid = np.geomspace(0.04e-3, 4.0e-3, 18); ss = []; ks = []
    for s in s_grid:
        k = coupling_k(par0, s, f0)
        if k is not None and k > 0: ss.append(s); ks.append(k)
    ss = np.array(ss); ks = np.array(ks)
    keep = np.ones(len(ks), bool)
    for i in range(1, len(ks)): keep[i] = ks[i] < ks[:i][keep[:i]].min() if keep[:i].any() else True
    ss, ks = ss[keep], ks[keep]; o = np.argsort(ks)
    Lm = par0["Lm"]; t_grid = np.geomspace(0.004, 0.97, 30) * Lm
    qs = np.array([external_q(par0, t, f0)[0] for t in t_grid]); o2 = np.argsort(qs)
    return dict(k=ks[o], s=ss[o], q=qs[o2], t=t_grid[o2])


def _gap_for_k(tab, k):
    return float(np.exp(np.interp(math.log(k), np.log(tab["k"]), np.log(tab["s"]))))


def _tap_for_q(tab, q):
    return float(np.interp(math.log(q), np.log(tab["q"]), tab["t"]))


# ====================================================================================================== design
def _via_dims(w):
    drill = min(0.30, max(0.15, 0.55 * w * 1e3)); pad = drill + 0.10
    return drill, pad                                               # [mm]


def _base_par(sub, w, z0, f0):
    ln = P.Line(sub, w); z, g = ln.gamma(f0); beta = g.imag
    ext = P.open_end_ext(sub, w, ln.e0)
    coc = ext * math.sqrt(ln.e0) / (ln.z00 * C0)
    dr, pad = _via_dims(w)
    lvia = VIA_L_SCALE * 2e-7 * sub.h * (math.log(4 * sub.h / (dr * 1e-3)) + 1.0)                 # via inductance [H]
    Lm = max(math.pi / (2 * beta) - ext, 0.3e-3)
    return dict(sub=sub, w=w, z0=z0, line=ln, coc=coc, ext=ext, lvia=lvia, Lm=Lm, via_drill=dr, via_pad=pad)


def design_bpf_id(sub, f1, f2, approx="chebyshev", n=3, ripple_db=0.1, z0=50.0, tune=True, zres=None):
    import filterlib as fl
    if n < 2: raise ValueError("interdigital filter: order >= 2")
    g, gl = fl.ladder_g(approx, n, ripple_db); g = list(g) + [gl]
    f0 = math.sqrt(f1 * f2); fbw = (f2 - f1) / f0
    if fbw > 0.7: raise ValueError("interdigital filters: fractional bandwidth up to about 50-60 %")
    w50 = P.width_for_z0(sub, z0)
    w = P.width_for_z0(sub, zres) if zres else P.width_for_z0(sub, 60.0)
    par = _base_par(sub, w, z0, f0); par["n"] = n; par["coc0"] = par["coc"]
    tab = _tables(par, f0)
    M = [fbw / math.sqrt(g[i] * g[i + 1]) for i in range(n - 1)]
    qi, qo = g[0] / fbw, g[n - 1] * g[n] / fbw
    d = P.PcbDesign("BPF-ID", sub, [], (f1, f2), z0, {"g": g, "f0": f0, "fbw": fbw, "approx": approx, "n": n, "ripple": ripple_db, "w50": w50,
                                                       "M": M, "qe": (qi, qo), "tab": tab, "par": par, "_Lm0": par["Lm"], "length_scale": 1.0,
                                                       "kappa": 1.0, "qfac": 1.0})
    d.info["solver"] = lambda dd, f: id_s(dd.sub, dd.info["par"], f)
    id_rebuild(d, 1.0, 1.0, 1.0)
    d.notes.append("Hong-Lancaster synthesis: M(i,i+1) = FBW/sqrt(g_i g_i+1), Qe = g1/FBW; gaps / taps from the multiconductor circuit model; "
                   "shorting vias: drill %.2f mm, pad %.2f mm" % (par["via_drill"], par["via_pad"]))
    if qi > tab["q"][-1] * 1.0 or max(M) > tab["k"][-1]:
        d.notes.append("the required coupling or external Q is outside the range of the model tables: check the gaps / taps")
    if tune: _tune(d)
    return d


def id_rebuild(d, length_scale, kfac, qfac):
    par = d.info["par"]; tab = d.info["tab"]; n = par["n"]
    base = d.info["_Lm0"]; par["Lm"] = base * length_scale
    par["gaps"] = [_gap_for_k(tab, m * kfac) for m in d.info["M"]]
    par = _full_par(d)
    qi, qo = d.info["qe"]
    par["t_in"] = min(_tap_for_q(tab, qi * qfac), 0.97 * base) * length_scale
    par["t_out"] = min(_tap_for_q(tab, qo * qfac), 0.97 * base) * length_scale
    d.info.update(length_scale=length_scale, kappa=kfac, qfac=qfac)
    d.sections = []
    for j, s in enumerate(par["gaps"]):
        q = P.line_static(d.sub, par["w"], s)
        d.sections.append(Section("coupled", f"K{j+1}", par["Lm"], par["w"], z0=math.sqrt(q["Z0e"] * q["Z0o"]), s=s, z0e=q["Z0e"], z0o=q["Z0o"], ee=q["ee"], eo=q["eo"]))
    d.info["rects"], d.info["vias"] = _layout(par, d.info["w50"])
    return d


def _full_par(d):
    par = d.info["par"]; n = par["n"]
    par.update(_sub_par(par, n, par["gaps"]))
    par["n"] = n
    return par


def _layout(par, w50):
    mm = 1e3; w = par["w"] * mm; Lm = par["Lm"] * mm; n = par["N"]; pad = par["via_pad"]; dr = par["via_drill"]; sb = par["sb"]
    H = Lm + pad / 2
    out = []; xs = []; vias = []; x = 0.0
    for i in range(n):
        xs.append(x); out.append((f"res{i}", x, 0.0, x + w, H))
        vias.append((x + w / 2, pad / 2 if sb[i] else Lm, dr, pad))
        if i < n - 1: x += w + par["gaps"][i] * mm
    yi = (pad / 2 + par["t_in"] * mm) if sb[0] else (Lm - par["t_in"] * mm)
    yo = (pad / 2 + par["t_out"] * mm) if sb[n - 1] else (Lm - par["t_out"] * mm)
    out.append(("feed1", -3.0, yi - w50 * mm / 2, 0.0, yi + w50 * mm / 2))
    xe = xs[-1] + w
    out.append(("feed2", xe, yo - w50 * mm / 2, xe + 3.0, yo + w50 * mm / 2))
    return out, vias


def _tune(d):
    from scipy.optimize import minimize
    f0 = d.info["f0"]; fbw = d.info["fbw"]; g = d.info["g"][:-1]
    f = f0 * np.linspace(0.6, 1.4, 90) if fbw > 0.3 else f0 * np.linspace(0.78, 1.22, 90)
    x = np.abs(f / f0 - f0 / f) / fbw
    t21, t11 = P._ladder_ideal_db(g, 1.0, x, 1.0, d.z0, both=True)
    wt = np.where(x <= 1.0, 1.0, 0.4)
    def cost(p):
        id_rebuild(d, math.exp(p[0]), math.exp(p[1]), math.exp(p[2]))
        s11, s21 = d.s21(f)
        a21 = 20 * np.log10(np.abs(s21) + 1e-12); a11 = 20 * np.log10(np.abs(s11) + 1e-12)
        off = np.mean((a21 - t21)[x < 0.8])
        e21 = np.maximum(a21 - off, -40) - np.maximum(t21, -40)
        e11 = np.maximum(a11, -30) - np.maximum(t11, -30)
        return float(np.sum(wt * (e21 ** 2 + 0.3 * e11 ** 2)))
    best = None
    for c in ((0.0, 0.0, 0.0), (-0.03, 0.05, 0.05)):
        sim = np.array([c, [c[0] + 0.03, c[1], c[2]], [c[0], c[1] + 0.1, c[2]], [c[0], c[1], c[2] + 0.1]])
        r = minimize(cost, np.array(c), method="Nelder-Mead", options={"initial_simplex": sim, "xatol": 3e-4, "fatol": 1e-3, "maxiter": 90})
        if best is None or r.fun < best.fun: best = r
    id_rebuild(d, math.exp(best.x[0]), math.exp(best.x[1]), math.exp(best.x[2]))
    d.info["tune_cost"] = float(best.fun)
