"""pcb.py - distributed (microstrip) filters for PCB, 1 - 50 GHz.

Engine:
  * substrate library (FR4, Rogers RO4350B / RO4003C / RO3003, Panasonic MEGTRON 6 / 7) or a custom substrate
  * quasi-static field solver for single and coupled microstrip (method of moments, grounded dielectric slab,
    exact image series) -> Z0, eps_eff (single), Z0e / Z0o / eps_e / eps_o (coupled)
  * dispersion (Kobayashi eps_eff(f), Z0(f)), conductor loss (with roughness) and dielectric loss
  * width / gap synthesis from Z0 or (Z0e, Z0o)
  * filters: stepped-impedance low-pass, parallel-coupled-line band-pass
  * circuit-level verification (cascaded ABCD, lossy, dispersive) and layout rectangles

All lengths in this module are in metres unless a name ends in _mm.
The model is quasi-static + simple dispersion: junction discontinuities and radiation are NOT included, so the
result must be confirmed with a 3-D / EM simulation (openEMS) before manufacturing - especially above ~10 GHz.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np

C0 = 299792458.0
MU0 = 4e-7 * math.pi
EPS0 = 1 / (MU0 * C0 ** 2)
SIGMA_CU = 5.8e7


# ====================================================================================================== substrates
@dataclass
class Substrate:
    name: str
    er: float                 # dielectric constant used for design
    tand: float               # loss tangent
    h: float                  # dielectric thickness [m]
    t: float = 35e-6          # copper thickness [m]
    rough: float = 0.0        # RMS surface roughness [m]
    note: str = ""

    def label(self):
        return f"{self.name}  er={self.er:g}  tand={self.tand:g}  h={self.h*1e3:g} mm  t={self.t*1e6:g} um"


# (er, tand, thicknesses [mm], note).  Values are manufacturer "typical / design" numbers at the quoted frequency.
LIBRARY = {
    "FR4":                     (4.4, 0.020, [0.2, 0.4, 0.8, 1.0, 1.6], "typical FR4, er 4.2-4.6 depends on the maker/frequency; use up to ~5 GHz"),
    "RO4350B":                 (3.66, 0.0037, [0.168, 0.254, 0.338, 0.508, 0.762, 1.524], "Rogers design Dk 3.66, Df 0.0037 @10 GHz"),
    "RO4003C":                 (3.55, 0.0027, [0.203, 0.305, 0.406, 0.508, 0.813, 1.524], "Rogers design Dk 3.55, Df 0.0027 @10 GHz"),
    "RO3003":                  (3.00, 0.0010, [0.127, 0.25, 0.5, 0.75, 1.52], "Rogers Dk 3.00 (process), Df 0.0010 @10 GHz"),
    "MEGTRON6 R-5775(N)":      (3.34, 0.0037, [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75], "Panasonic low-Dk glass, Dk 3.34, Df 0.0037 @13 GHz (typical, not guaranteed)"),
    "MEGTRON6 R-5775(K/G)":    (3.62, 0.0046, [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75], "Panasonic normal glass, Dk 3.62, Df 0.0046 @13 GHz (typical)"),
    "MEGTRON7 R-5785(N)":      (3.31, 0.0023, [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75], "Panasonic low-Dk glass, Dk 3.31, Df 0.0023 @14 GHz (typical)"),
    "MEGTRON7 R-5785(GE)":     (3.60, 0.0034, [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75], "Panasonic E-glass, Dk 3.60, Df 0.0034 @13 GHz (typical)"),
}


def substrate(name: str, h_mm: float | None = None, t_um: float = 35.0, rough_um: float = 0.0) -> Substrate:
    er, td, hs, note = LIBRARY[name]
    h = (hs[len(hs) // 2] if h_mm is None else h_mm)
    return Substrate(name, er, td, h * 1e-3, t_um * 1e-6, rough_um * 1e-6, note)


# ====================================================================================================== MoM solver
def _terms(er):
    K = (1 - er) / (1 + er)
    if abs(K) < 1e-12: return 2
    return int(min(400, max(8, math.ceil(math.log(1e-7) / math.log(abs(K))) + 2)))


def _F(u, a):
    """antiderivative of ln(u^2 + a^2) with respect to u"""
    if a == 0.0:
        return np.where(u == 0, 0.0, u * np.log(np.where(u == 0, 1.0, u * u)) - 2 * u)
    return u * np.log(u * u + a * a) - 2 * u + 2 * a * np.arctan(u / a)


def _pot_matrix(xc, xl, xr, er, h):
    K = (1 - er) / (1 + er)
    A = 1.0 / (2 * math.pi * EPS0 * (1 + er))
    P = np.zeros((len(xc), len(xl)))
    nt = _terms(er)
    for n in range(nt):
        if n == 0: c, a = 1.0, 0.0
        else: c, a = (K - 1) * K ** (n - 1), 2 * n * h
        if abs(c) < 1e-14: continue
        P += c * (_F(xc[:, None] - xl[None, :], a) - _F(xc[:, None] - xr[None, :], a))
    return -A * P


def _grid(x0, x1, n):
    k = np.arange(n + 1)
    return x0 + (x1 - x0) * (1 - np.cos(math.pi * k / n)) / 2


def _capacitances(er, h, w, s, nper):
    """returns (C_even, C_odd) per strip [F/m] for two coupled strips (s given) or (C, C) for one strip (s None)."""
    if s is None:
        xs = _grid(-w / 2, w / 2, nper)
        xl, xr = xs[:-1], xs[1:]; xc = (xl + xr) / 2
        P = _pot_matrix(xc, xl, xr, er, h)
        sig = np.linalg.solve(P, np.ones(len(xc)))
        c = float(np.sum(sig * (xr - xl)))
        return c, c
    xa = _grid(-s / 2 - w, -s / 2, nper); xb = _grid(s / 2, s / 2 + w, nper)
    xl = np.concatenate([xa[:-1], xb[:-1]]); xr = np.concatenate([xa[1:], xb[1:]]); xc = (xl + xr) / 2
    P = _pot_matrix(xc, xl, xr, er, h)
    wd = xr - xl
    out = []
    for v2 in (1.0, -1.0):
        V = np.concatenate([np.ones(nper), v2 * np.ones(nper)])
        sig = np.linalg.solve(P, V)
        out.append(float(np.sum(sig[:nper] * wd[:nper])))
    return out[0], out[1]


def _dw(sub: Substrate, w):
    """effective width increase for finite metal thickness (Hammerstad-Jensen)"""
    t, h = sub.t, sub.h
    if t <= 0: return 0.0
    u = w / h
    dw1 = (t / math.pi) * math.log(1 + 4 * math.e / ((t / h) / (1 / math.tanh(math.sqrt(6.517 * u))) ** 2))
    return 0.5 * (1 + 1 / math.cosh(math.sqrt(sub.er - 1))) * dw1


_NPER = [28]


def line_static(sub: Substrate, w, s=None, nper=None):
    """quasi-static parameters.  single line (s None): dict Z0, eeff.  coupled: Z0e, Z0o, ee, eo (and Z0, eeff of one line)."""
    nper = nper or _NPER[0]
    dw = _dw(sub, w)
    we = w + dw; se = None if s is None else max(s - dw, 1e-7)
    ce, co = _capacitances(sub.er, sub.h, we, se, nper)
    ae, ao = _capacitances(1.0, sub.h, we, se, nper)
    z = lambda c, ca: 1 / (C0 * math.sqrt(c * ca))
    if s is None:
        return {"Z0": z(ce, ae), "eeff": ce / ae}
    return {"Z0e": z(ce, ae), "Z0o": z(co, ao), "ee": ce / ae, "eo": co / ao}


# ---- closed forms (Hammerstad-Jensen) used only as cross-check / initial guess
def z0_hj(er, u):
    ee = (er + 1) / 2 + (er - 1) / 2 * ((1 + 12 / u) ** -0.5 + (0.04 * (1 - u) ** 2 if u < 1 else 0))
    if u <= 1: z = 60 / math.sqrt(ee) * math.log(8 / u + u / 4)
    else: z = 120 * math.pi / (math.sqrt(ee) * (u + 1.393 + 0.667 * math.log(u + 1.444)))
    return z, ee


def width_for_z0(sub: Substrate, z0, tol=1e-4):
    """strip width [m] that gives Z0 (quasi-static)"""
    lo, hi = 0.02 * sub.h, 40 * sub.h
    f = lambda w: line_static(sub, w)["Z0"] - z0
    flo, fhi = f(lo), f(hi)
    if flo < 0: raise ValueError(f"Z0 = {z0:g} ohm is above the achievable maximum on this substrate")
    if fhi > 0: raise ValueError(f"Z0 = {z0:g} ohm is below the achievable minimum on this substrate")
    for _ in range(60):
        mid = math.sqrt(lo * hi); fm = f(mid)
        if abs(fm) < tol * z0 or hi / lo < 1 + 1e-7: return mid
        if fm > 0: lo = mid
        else: hi = mid
    return mid


def coupled_for_z(sub: Substrate, z0e, z0o, tol=2e-4):
    """(w, s) [m] for a given even / odd impedance pair (Newton with a numerical Jacobian)."""
    zc = math.sqrt(z0e * z0o)
    w = width_for_z0(sub, zc); s = 0.5 * w
    x = np.array([math.log(w), math.log(s)])
    def res(x):
        r = line_static(sub, math.exp(x[0]), math.exp(x[1]))
        return np.array([r["Z0e"] - z0e, r["Z0o"] - z0o])
    r0 = res(x)
    for _ in range(40):
        if np.max(np.abs(r0) / np.array([z0e, z0o])) < tol: break
        J = np.zeros((2, 2))
        for j in range(2):
            d = np.zeros(2); d[j] = 1e-3
            J[:, j] = (res(x + d) - r0) / 1e-3
        try: dx = -np.linalg.solve(J, r0)
        except np.linalg.LinAlgError: break
        dx = np.clip(dx, -0.7, 0.7)
        lam = 1.0
        while lam > 1e-3:                                  # damped step
            xn = x + lam * dx; rn = res(xn)
            if np.linalg.norm(rn / np.array([z0e, z0o])) < np.linalg.norm(r0 / np.array([z0e, z0o])) or lam < 2e-3: break
            lam /= 2
        x, r0 = xn, rn
    if np.max(np.abs(r0) / np.array([z0e, z0o])) > 5e-3:
        raise ValueError(f"no coupled-line geometry for Z0e = {z0e:.1f}, Z0o = {z0o:.1f} ohm on this substrate (coupling too tight/loose)")
    return math.exp(x[0]), math.exp(x[1])


# ====================================================================================================== dispersion & loss
def eeff_f(er, e0, u, h, f):
    """Kobayashi dispersion model for eps_eff(f).  u = w/h."""
    if e0 >= er - 1e-9: return er
    fk = C0 * math.atan(er * math.sqrt((e0 - 1) / (er - e0))) / (2 * math.pi * h * math.sqrt(er - e0))
    f50 = fk / (0.75 + (0.75 - 0.332 * er ** -1.73) * u)
    m0 = 1 + 1 / (1 + math.sqrt(u)) + 0.32 * (1 + math.sqrt(u)) ** -3
    mc = 1 + 1.4 / (1 + u) * (0.15 - 0.235 * math.exp(-0.45 * f / f50)) if u <= 0.7 else 1.0
    m = min(m0 * mc, 2.32)
    return er - (er - e0) / (1 + (f / f50) ** m)


def z0_f(z00, e0, ef):
    return z00 * math.sqrt(e0 / ef) * (ef - 1) / (e0 - 1)


def alpha_c(sub: Substrate, z0, w, f):
    """conductor attenuation [Np/m] (Hammerstad-Jensen incl. roughness)"""
    rs = math.sqrt(math.pi * f * MU0 / SIGMA_CU)
    a = rs / (z0 * w) * (1.0 if w / sub.h < 1 else 1.0)
    # use the finite-width estimate  alpha = Rs/(Z0 w) * K_w  with K_w ~ 1 for w/h>1; Hammerstad's frequency-independent form
    a = rs / (z0 * w)
    if sub.rough > 0:
        delta = 1 / math.sqrt(math.pi * f * MU0 * SIGMA_CU)
        a *= 1 + (2 / math.pi) * math.atan(1.4 * (sub.rough / delta) ** 2)
    return a


def alpha_d(sub: Substrate, ee, f):
    er = sub.er
    return math.pi * f / C0 * er / (er - 1) * (ee - 1) / math.sqrt(ee) * sub.tand


class Line:
    """single microstrip line: Z0 / eeff / loss as functions of frequency"""
    def __init__(self, sub: Substrate, w):
        self.sub, self.w = sub, w
        r = line_static(sub, w); self.z00, self.e0 = r["Z0"], r["eeff"]

    def at(self, f):
        sub = self.sub
        ef = eeff_f(sub.er, self.e0, self.w / sub.h, sub.h, f)
        z = z0_f(self.z00, self.e0, ef)
        a = alpha_c(sub, z, self.w, f) + alpha_d(sub, ef, f)
        return z, ef, a

    def gamma(self, f):
        z, ef, a = self.at(f)
        return z, a + 1j * 2 * math.pi * f * math.sqrt(ef) / C0


def open_end_ext(sub: Substrate, w, e0):
    """Hammerstad open-end length extension [m]"""
    u = w / sub.h
    return sub.h * 0.412 * (e0 + 0.3) / (e0 - 0.258) * (u + 0.264) / (u + 0.8)


# ====================================================================================================== circuit model
def _abcd_line(z, gamma, l, f):
    gl = gamma * l
    c, s = np.cosh(gl), np.sinh(gl)
    return c, z * s, s / z, c


def _mul(a, b):
    return (a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3])


def _s_from_abcd(m, z0=50.0):
    A, B, C, D = m
    den = A + B / z0 + C * z0 + D
    return (A + B / z0 - C * z0 - D) / den, 2 / den


@dataclass
class Section:
    kind: str                  # "line" | "coupled"
    name: str
    l: float
    w: float
    z0: float = 0.0            # line impedance (kind line) / sqrt(Z0e Z0o)
    s: float = 0.0             # gap (coupled)
    z0e: float = 0.0
    z0o: float = 0.0
    ee: float = 0.0
    eo: float = 0.0
    ext: float = 0.0           # open-end extension used in the model [m] (coupled)
    _line: Line | None = field(default=None, repr=False)
    _coup: dict | None = field(default=None, repr=False)

    def line(self, sub):
        if self._line is None: self._line = Line(sub, self.w)
        return self._line


def _coupled_modes(sub, sec: Section, f):
    """(Z0e, gamma_e, Z0o, gamma_o) at frequency f (approximate dispersion: Kobayashi per mode)"""
    h = sub.h
    ue, uo = sec.w / h, sec.w / h
    efe = eeff_f(sub.er, sec.ee, ue, h, f); efo = eeff_f(sub.er, sec.eo, uo, h, f)
    ze = z0_f(sec.z0e, sec.ee, efe); zo = z0_f(sec.z0o, sec.eo, efo)
    ae = alpha_c(sub, ze, sec.w, f) * 1.0 + alpha_d(sub, efe, f)
    ao = alpha_c(sub, zo, sec.w, f) * 1.0 + alpha_d(sub, efo, f)
    k = 2 * math.pi * f / C0
    return ze, ae + 1j * k * math.sqrt(efe), zo, ao + 1j * k * math.sqrt(efo)


def abcd_section(sub, sec: Section, f):
    f = np.atleast_1d(np.asarray(f, float))
    out = []
    for fv in f:
        if sec.kind == "line":
            z, g = sec.line(sub).gamma(fv)
            out.append(_abcd_line(z, g, sec.l, fv))
        else:
            ze, ge, zo, go = _coupled_modes(sub, sec, fv)
            le = sec.l + sec.ext
            z11 = 0.5 * (ze / np.tanh(ge * le) + zo / np.tanh(go * le))
            z12 = 0.5 * (ze / np.sinh(ge * le) - zo / np.sinh(go * le))
            out.append((z11 / z12, (z11 ** 2 - z12 ** 2) / z12, 1 / z12, z11 / z12))
    return tuple(np.array([o[i] for o in out], complex) for i in range(4))


@dataclass
class PcbDesign:
    kind: str                         # "LPF-SI" | "BPF-PC"
    sub: Substrate
    sections: list
    f_edges: tuple                    # (fc,) or (f1, f2)
    z0: float = 50.0
    info: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def s21(self, f, ideal_loss=False):
        f = np.atleast_1d(np.asarray(f, float))
        if self.info.get("solver"): return self.info["solver"](self, f)          # network solver (hairpin)
        m = None
        for sec in self.sections:
            a = abcd_section(self.sub, sec, f)
            m = a if m is None else _mul(m, a)
        s11, s21 = _s_from_abcd(m, self.z0)
        return s11, s21


def _ideal_proto_s21(g, f, kind, f1, f2=None):
    """ideal lumped response (ladder g values, pi/T arbitrary) via ABCD, 50 ohm"""
    s = 2j * np.pi * f
    return None


# ====================================================================================================== LPF (stepped impedance)
def design_lpf_si(sub: Substrate, fc, approx="chebyshev", n=5, ripple_db=0.1, zl=20.0, zh=110.0, z0=50.0, tune=True, wmin=0.0):
    import filterlib as fl
    g, gl = fl.ladder_g(approx, n, ripple_db)
    if abs(gl - 1) > 1e-6 and approx == "chebyshev":
        raise ValueError("even-order Chebyshev is not matched to equal terminations: use an odd order (3, 5, 7, ...)")
    notes_pre = []
    if wmin:                                                   # highest realisable impedance = the narrowest allowed trace
        zmax = line_static(sub, wmin)["Z0"]
        if zh > zmax:
            notes_pre.append(f"Zh reduced from {zh:g} to {zmax:.1f} ohm: the minimum trace width {wmin*1e3:g} mm limits the high impedance")
            zh = zmax
    wh = width_for_z0(sub, zh); wl = width_for_z0(sub, zl); w0 = width_for_z0(sub, z0)
    Lh, Ll, L0 = Line(sub, wh), Line(sub, wl), Line(sub, w0)
    wc = 2 * math.pi * fc
    secs = []
    for k, gk in enumerate(g, start=1):
        shunt = (k % 2 == 1)                                     # pi: first element = shunt C (low-Z line)
        ln = Ll if shunt else Lh
        z, ef, _ = ln.at(fc)
        beta = 2 * math.pi * fc * math.sqrt(ef) / C0
        bl = (gk * zl / z0) if shunt else (gk * z0 / zh)         # electrical length at fc [rad] (low-order approximation)
        l = bl / beta
        secs.append(Section("line", f"{'C' if shunt else 'L'}{k}", l, wh if not shunt else wl, z0=zh if not shunt else zl))
    d = PcbDesign("LPF-SI", sub, secs, (fc,), z0, {"g": list(g), "zl": zl, "zh": zh, "w50": w0, "approx": approx, "n": n, "ripple": ripple_db})
    d.notes += notes_pre
    d.info["zh"] = zh
    d.notes.append("lengths from the g-values (first approximation), then tuned numerically on the full model" if tune else "lengths from the g-values only")
    if tune: _tune_lpf(d)
    return d


def _ladder_ideal_db(g, gl, f, fc, z0=50.0, both=False):
    """ideal lumped lowpass |S21| (and |S11|) in dB (pi ladder, first element = shunt C)"""
    w = 2 * np.pi * f; wc = 2 * np.pi * fc
    A = np.ones_like(w, complex); B = np.zeros_like(A); C = np.zeros_like(A); D = np.ones_like(A)
    for k, gk in enumerate(g, start=1):
        if k % 2 == 1: Y = 1j * w * gk / (z0 * wc); A, C = A + B * Y, C + D * Y
        else: Z = 1j * w * gk * z0 / wc; B, D = A * Z + B, C * Z + D
    den = A + B / z0 + C * z0 + D
    s21 = 20 * np.log10(np.abs(2 / den) + 1e-12)
    if not both: return s21
    s11 = 20 * np.log10(np.abs((A + B / z0 - C * z0 - D) / den) + 1e-12)
    return s21, s11


def _tune_lpf(d: PcbDesign):
    """tune the section lengths on the full model: match the ideal ladder in the pass-band / transition (weighted heavily)"""
    from scipy.optimize import minimize
    fc = d.f_edges[0]; g = d.info["g"]
    f = fc * np.concatenate([np.linspace(0.05, 1.0, 24), np.linspace(1.05, 1.6, 12), np.linspace(1.7, 2.6, 8)])
    t21, t11 = _ladder_ideal_db(g, 1.0, f, fc, d.z0, both=True)
    wt = np.where(f <= fc, 1.0, np.where(f <= 1.6 * fc, 0.4, 0.05))
    l0 = np.array([s.l for s in d.sections])
    def cost(x):
        for s, v in zip(d.sections, x): s.l = abs(v) * 1e-3
        s11, s21 = d.s21(f)
        a21 = 20 * np.log10(np.abs(s21) + 1e-12); a11 = 20 * np.log10(np.abs(s11) + 1e-12)
        e21 = np.maximum(a21, -45) - np.maximum(t21, -45)
        e11 = np.maximum(a11, -30) - np.maximum(t11, -30)
        return float(np.sum(wt * (e21 ** 2 + 0.15 * e11 ** 2)))
    best = None
    for scale in (1.0, 0.95, 1.05):
        r = minimize(cost, l0 * 1e3 * scale, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 2500})
        if best is None or r.fun < best.fun: best = r
    for s, v in zip(d.sections, best.x): s.l = abs(v) * 1e-3
    d.info["tune_cost"] = float(best.fun)


# ====================================================================================================== BPF (parallel coupled)
def _pc_sections(sub, J, f0, z0, kappa=1.0):
    secs = []
    for k, j in enumerate(J, start=1):
        zj = j * kappa                                            # = Z0 J (normalised)
        z0e = z0 * (1 + zj + zj * zj); z0o = z0 * (1 - zj + zj * zj)
        w, s = coupled_for_z(sub, z0e, z0o)
        r = line_static(sub, w, s)
        sec = Section("coupled", f"S{k}", 0.0, w, z0=math.sqrt(r["Z0e"] * r["Z0o"]), s=s, z0e=r["Z0e"], z0o=r["Z0o"], ee=r["ee"], eo=r["eo"])
        efe = eeff_f(sub.er, r["ee"], w / sub.h, sub.h, f0); efo = eeff_f(sub.er, r["eo"], w / sub.h, sub.h, f0)
        ev = 0.5 * (math.sqrt(efe) + math.sqrt(efo))
        sec.ext = open_end_ext(sub, w, 0.5 * (r["ee"] + r["eo"]))
        sec.l = C0 / (4 * f0 * ev) - sec.ext                      # quarter wave minus the open-end extension
        secs.append(sec)
    return secs


def design_bpf_pc(sub: Substrate, f1, f2, approx="chebyshev", n=3, ripple_db=0.1, z0=50.0, tune=True):
    import filterlib as fl
    g, gl = fl.ladder_g(approx, n, ripple_db)
    g = list(g) + [gl]                                        # g_{n+1} = load
    f0 = math.sqrt(f1 * f2); fbw = (f2 - f1) / f0
    if fbw > 0.4: raise ValueError("coupled-line synthesis is a narrow-band design (fractional bandwidth <~ 20-30 %); "
                                   "wider bands need another structure")
    J = [math.sqrt(math.pi * fbw / (2 * g[0]))]
    for k in range(2, n + 1): J.append(math.pi * fbw / (2 * math.sqrt(g[k - 2] * g[k - 1])))
    J.append(math.sqrt(math.pi * fbw / (2 * g[n - 1] * g[n])))
    secs = _pc_sections(sub, J, f0, z0)
    d = PcbDesign("BPF-PC", sub, secs, (f1, f2), z0, {"g": g, "J": J, "w50": width_for_z0(sub, z0), "f0": f0, "fbw": fbw,
                                                         "approx": approx, "n": n, "ripple": ripple_db, "kappa": 1.0, "length_scale": 1.0})
    d.notes.append("Matthaei/Pozar J-inverter synthesis; even/odd modes from the MoM solver; section length = lambda/4 minus the open-end extension")
    if tune: _tune_bpf(d)
    return d


def _tune_bpf(d: PcbDesign):
    """two-parameter tuning on the full model (length scale, coupling strength kappa) against the ideal lumped Chebyshev/Butterworth BPF"""
    from scipy.optimize import minimize
    sub = d.sub; f1, f2 = d.f_edges; f0 = d.info["f0"]; fbw = d.info["fbw"]; g = d.info["g"][:-1]
    f = f0 * np.linspace(0.78, 1.22, 90)
    x = np.abs(f / f0 - f0 / f) / fbw                          # LP-equivalent frequency (pass-band edge = 1)
    t21, t11 = _ladder_ideal_db(g, 1.0, x, 1.0, d.z0, both=True)
    wt = np.where(x <= 1.0, 1.0, 0.4)
    base = [s.l for s in d.sections]
    def build(p):
        sc, kp = math.exp(p[0]), math.exp(p[1])
        secs = _pc_sections(sub, d.info["J"], f0, d.z0, kp)
        for s in secs: s.l *= sc
        return secs
    def cost(p):
        d.sections = build(p)
        s11, s21 = d.s21(f)
        a21 = 20 * np.log10(np.abs(s21) + 1e-12); a11 = 20 * np.log10(np.abs(s11) + 1e-12)
        off = np.mean((a21 - t21)[x < 0.8])                    # dissipative level shift is not an error
        e21 = np.maximum(a21 - off, -40) - np.maximum(t21, -40)
        e11 = np.maximum(a11, -30) - np.maximum(t11, -30)
        return float(np.sum(wt * (e21 ** 2 + 0.3 * e11 ** 2)))
    _NPER[0] = 14                                              # fast field solutions while tuning (0.5 % accuracy)
    try:
        best = None
        for c in ((0.0, 0.0), (-0.01, 0.08)):
            sim = np.array([c, [c[0] + 0.02, c[1]], [c[0], c[1] + 0.1]])
            r = minimize(cost, np.array(c), method="Nelder-Mead", options={"initial_simplex": sim, "xatol": 3e-4, "fatol": 1e-3, "maxiter": 70})
            if best is None or r.fun < best.fun: best = r
    finally:
        _NPER[0] = 28
    d.sections = build(best.x)
    d.info["length_scale"] = math.exp(best.x[0]); d.info["kappa"] = math.exp(best.x[1]); d.info["tune_cost"] = float(best.fun)


def bpf_rebuild(d: PcbDesign, length_scale: float, kappa: float):
    """re-synthesise the parallel-coupled sections with given length scale and coupling strength (the two tuning parameters)"""
    f0 = d.info["f0"]
    secs = _pc_sections(d.sub, d.info["J"], f0, d.z0, kappa)
    for s in secs: s.l *= length_scale
    d.sections = secs
    d.info["length_scale"] = length_scale; d.info["kappa"] = kappa
    return d


def apply_em_correction(d: PcbDesign, ls_f: float, k_f: float):
    """physical-layout correction found by openEMS calibration: lengths x ls_f, coupling strength x k_f (relative to the tuned design)"""
    if d.kind == "BPF-HP":
        import pcb_hairpin as H
        H.hp_rebuild(d, d.info["length_scale"] * ls_f, d.info["kappa"] * k_f, d.info["qfac"]); d.info["em_corr"] = (ls_f, k_f)
        d.notes.append(f"openEMS correction applied: length x {ls_f:.4f}, coupling x {k_f:.4f}")
        return d
    if d.kind == "BPF-ID":
        import pcb_interdigital as ID
        ID.id_rebuild(d, d.info["length_scale"] * ls_f, d.info["kappa"] * k_f, d.info["qfac"]); d.info["em_corr"] = (ls_f, k_f)
        d.notes.append(f"openEMS correction applied: length x {ls_f:.4f}, coupling x {k_f:.4f}")
        return d
    if d.kind != "BPF-PC": return d
    base_ls = d.info.get("length_scale", 1.0); base_k = d.info.get("kappa", 1.0)
    bpf_rebuild(d, base_ls * ls_f, base_k * k_f)
    d.info["em_corr"] = (ls_f, k_f)
    d.notes.append(f"openEMS correction applied: length x {ls_f:.4f}, coupling x {k_f:.4f}")
    return d


# ====================================================================================================== layout
def layout_rects(d: PcbDesign):
    """top-copper rectangles (name, x0, y0, x1, y1) in mm.  Parallel-coupled: strips alternate between two rows, strip k couples
    to strip k-1 over section k and to strip k+1 over section k+1 (inner edges at +-s/2)."""
    if d.info.get("rects"): return [tuple(r) for r in d.info["rects"]]
    mm = 1e3; out = []; w50 = d.info["w50"] * mm
    if d.kind == "LPF-SI":
        x = 0.0
        out.append(("feed1", -3.0, -w50 / 2, 0.0, w50 / 2))
        for s in d.sections:
            out.append((s.name, x, -s.w * mm / 2, x + s.l * mm, s.w * mm / 2)); x += s.l * mm
        out.append(("feed2", x, -w50 / 2, x + 3.0, w50 / 2))
        return out
    # stair-step layout (Pozar / COMSOL): every strip is offset transversally from the previous one and overlaps it over one section;
    # strip k (k = 0..n) lies in sections k and k+1.  Strips of different sections keep a common centre line.
    n = len(d.sections); out = []
    xs = [0.0]
    for sec in d.sections: xs.append(xs[-1] + sec.l * mm)
    yc = []                                           # transverse centre of the pair of strips in section k
    ys = 0.0
    for k, sec in enumerate(d.sections):
        w, s = sec.w * mm, sec.s * mm
        if k: ys += (d.sections[k - 1].s * mm + d.sections[k - 1].w * mm + s + w) / 2
        yc.append(ys)
    cen = {}                                          # strip index -> centre line
    for k, sec in enumerate(d.sections):
        w, s = sec.w * mm, sec.s * mm
        cen[k] = yc[k] - s / 2 - w / 2                # strip k lies below the section-k axis ...
        cen[k + 1] = yc[k] + s / 2 + w / 2            # ... and strip k+1 above it
    # strip k+1 in section k+1 and strip k+1 in section k+2 must share the centre line: shift sections so that they do
    # (yc above already enforces equal centres: yc[k+1] - s_{k+1}/2 - w_{k+1}/2 = yc[k] + s_k/2 + w_k/2)
    for k, sec in enumerate(d.sections):
        w, s = sec.w * mm, sec.s * mm
        out.append((f"strip{k}", xs[k], yc[k] - s / 2 - w, xs[k + 1], yc[k] - s / 2))
        out.append((f"strip{k+1}", xs[k], yc[k] + s / 2, xs[k + 1], yc[k] + s / 2 + w))
    c0 = yc[0] - d.sections[0].s * mm / 2 - d.sections[0].w * mm / 2
    cn = yc[-1] + d.sections[-1].s * mm / 2 + d.sections[-1].w * mm / 2
    out.append(("feed1", -3.0, c0 - w50 / 2, 0.0, c0 + w50 / 2))
    out.append(("feed2", xs[-1], cn - w50 / 2, xs[-1] + 3.0, cn + w50 / 2))
    return out


def plot_layout(d: PcbDesign, ax=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    if ax is None: _, ax = plt.subplots(figsize=(9, 3))
    for nm, x0, y0, x1, y1 in layout_rects(d):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#c9a227", ec="#6b5410", lw=0.6))
    r = layout_rects(d); xs = [a for q in r for a in (q[1], q[3])]; ys = [a for q in r for a in (q[2], q[4])]
    ax.set_xlim(min(xs) - 1, max(xs) + 1); ax.set_ylim(min(ys) - 1, max(ys) + 1); ax.set_aspect("equal")
    ax.set_xlabel("mm"); ax.set_title(f"{d.kind}  on  {d.sub.name}  h={d.sub.h*1e3:g} mm")
    return ax


# ====================================================================================================== reference case
def comsol_reference():
    """COMSOL 'Coupled-Line Bandpass Filter' (RF Module, coupled_line_filter) as a test case: 5 side-by-side strips, 3.6 GHz,
    er 3.38, h 20 mil, w 1.13 mm, gap 0.7 mm (outer gaps 0.07 x gap), strip length 25 mm, PEC copper, lossless.
    Published result: passband ~3.4-3.8 GHz, S11 < -20 dB, S21 ~ -35 dB at 3 GHz and -33 dB at 4.2 GHz."""
    sub = Substrate("COMSOL ref (er 3.38, 20 mil)", 3.38, 0.0, 20 * 0.0254e-3, t=0.0)
    w = 1.13e-3; g = 0.7e-3; l = 25e-3
    gaps = [0.07 * g, g, g, 0.07 * g]
    secs = []
    for k, s in enumerate(gaps, 1):
        r = line_static(sub, w, s)
        sec = Section("coupled", f"S{k}", l / 2, w, z0=math.sqrt(r["Z0e"] * r["Z0o"]), s=s, z0e=r["Z0e"], z0o=r["Z0o"], ee=r["ee"], eo=r["eo"])
        sec.ext = open_end_ext(sub, w, 0.5 * (r["ee"] + r["eo"])); secs.append(sec)
    mm = 1e3; W = w * mm; G = g * mm; L = l * mm
    cx = [-2 * W - 1.07 * G, -W - G, 0.0, W + G, 2 * W + 1.07 * G]                 # transverse centres (COMSOL x)
    y0 = [-1.1 * L, -L, -L / 2, 0.0, 0.5 * L]; y1 = [-0.5 * L, 0.0, L / 2, L, 1.1 * L]
    off = 1.1 * L                                                                       # longitudinal axis starts at 0
    rects = [(f"strip{i}", y0[i] + off, cx[i] - W / 2, y1[i] + off, cx[i] + W / 2) for i in range(5)]
    rects.append(("feed1", 0.0, cx[0] - W / 2, 3.0, cx[0] + W / 2))                  # 3 mm of the first / last strip carry the ports
    rects.append(("feed2", 2.2 * L - 3.0, cx[4] - W / 2, 2.2 * L, cx[4] + W / 2))
    d = PcbDesign("BPF-PC", sub, secs, (3.4e9, 3.8e9), info={"f0": 3.6e9, "rects": rects, "w50": W * 1e-3, "sim": (3.0e9, 4.2e9), "feed_len_mm": 2.5})
    d.notes.append("COMSOL reference geometry (not synthesised)")
    return d


def article_reference(inner_gap_mm=0.42):
    """Taoufik, Amar Touhami, Agoutane, 'Designing a Microstrip coupled line bandpass filter', IJET 2(4) 2013, 266-269:
    FR4 er 4.3, h 1.56 mm, tand 0.025, t 35 um, 6 GHz, FBW 33 %, n = 3.  Table 2: outer sections w 1.4 / s 0.2, inner w 2.4, L 6 mm.
    The printed inner gap (0.2) is inconsistent with the printed Z0e/Z0o = 71/39 (the solver gives Z0o = 33 for s = 0.2, 39 for s ~ 0.4),
    so the inner gap defaults to 0.42 mm.  Published result: IL ~ -2 dB, RL better than -15 dB, bandwidth ~ 2 GHz."""
    sub = Substrate("FR4 (article: er 4.3, h 1.56)", 4.3, 0.025, 1.56e-3, t=35e-6)
    dims = [(1.4, 0.2), (2.4, inner_gap_mm), (2.4, inner_gap_mm), (1.4, 0.2)]
    secs = []
    for k, (w, s) in enumerate(dims, 1):
        r = line_static(sub, w * 1e-3, s * 1e-3)
        sec = Section("coupled", f"S{k}", 6e-3, w * 1e-3, z0=math.sqrt(r["Z0e"] * r["Z0o"]), s=s * 1e-3, z0e=r["Z0e"], z0o=r["Z0o"], ee=r["ee"], eo=r["eo"])
        sec.ext = open_end_ext(sub, w * 1e-3, 0.5 * (r["ee"] + r["eo"])); secs.append(sec)
    d = PcbDesign("BPF-PC", sub, secs, (5e9, 7e9), info={"f0": 6e9, "w50": width_for_z0(sub, 50.0), "sim": (3.5e9, 8.5e9)})
    d.notes.append("article reference geometry (not synthesised)")
    return d


def through_line_reference(length_mm=20.0):
    """a plain 50-ohm microstrip line on the article's FR4 (er 4.3, h 1.56): the simplest check of the openEMS ports / PML / mesh.
    Ideal expectation: S11 very low (< -30 dB), S21 ~ -0.2..-0.5 dB (dielectric loss only)."""
    sub = Substrate("FR4 (article: er 4.3, h 1.56)", 4.3, 0.025, 1.56e-3, t=0.0)
    w = width_for_z0(sub, 50.0); mm = 1e3
    sec = Section("line", "L1", length_mm * 1e-3, w, z0=50.0)
    rects = [("line", 0.0, -w * mm / 2, length_mm, w * mm / 2), ("feed1", -3.0, -w * mm / 2, 0.0, w * mm / 2),
             ("feed2", length_mm, -w * mm / 2, length_mm + 3.0, w * mm / 2)]
    d = PcbDesign("LINE", sub, [sec], (6e9,), info={"f0": 6e9, "w50": w, "rects": rects, "sim": (3.5e9, 8.5e9)})
    return d


# ====================================================================================================== checks
def check_design(d: PcbDesign, wmin=1e-4, smin=1e-4):
    """manufacturability / validity warnings (list of strings)"""
    w = []
    fmax = d.f_edges[-1]
    sub = d.sub
    for s in d.sections:
        if s.w < wmin * 0.999: w.append(f"{s.name}: width {s.w*1e3:.3f} mm < minimum trace {wmin*1e3:g} mm")
        if s.kind == "coupled" and s.s < smin * 0.999: w.append(f"{s.name}: gap {s.s*1e3:.3f} mm < minimum gap {smin*1e3:g} mm")
        if s.l <= 0: w.append(f"{s.name}: negative length - not realisable")
    wmax = max(s.w for s in d.sections)
    fchk = 2 * fmax if d.kind == "LPF-SI" else fmax                 # the LPF stop band extends to ~2 fc
    lam = C0 / (fchk * math.sqrt((sub.er + 1) / 2))
    if wmax > lam / 8: w.append(f"widest line {wmax*1e3:.2f} mm is wider than lambda/8 at {fchk/1e9:g} GHz: transverse effects, the model becomes optimistic")
    fq = 0.3 * C0 / (2 * math.pi * sub.h * math.sqrt(sub.er - 1))
    if fmax > fq: w.append(f"{fmax/1e9:g} GHz is above ~{fq/1e9:.0f} GHz for h = {sub.h*1e3:g} mm: surface waves / radiation grow - use a thinner substrate")
    if sub.name.startswith("FR4") and fmax > 5e9: w.append("FR4 above ~5 GHz: Dk/Df vary strongly and are uncertain - prefer Rogers / MEGTRON")
    if d.kind == "BPF-PC":
        sm = min(s.s for s in d.sections)
        if sm < smin * 0.999: w.append("tight coupling: a thinner substrate or a smaller bandwidth/order relaxes the gap")
    if d.kind == "LPF-SI":
        lam = C0 / (fmax * math.sqrt(sub.er))
        for s in d.sections:
            if s.l > lam / 4: w.append(f"{s.name}: length {s.l*1e3:.2f} mm is longer than lambda/4 - the lumped approximation is poor")
    return w


def em_default_factors(fbw: float, n: int = 3):
    """Empirical (length, coupling) factors for apply_em_correction, from openEMS sweeps (RO4350B/RO3003/FR4, 5-15 GHz).
    n=3: coupling 0.63 up to 10 % FBW, rising linearly to 0.80 at 33 %.  n=5 (10 % FBW): 0.80 -> +0.085 per extra order
    (n=4 and n>5 are interpolated/extrapolated, capped at 0.95).  Length 0.994.  Confirm every new design with openEMS."""
    k = 0.63 if fbw <= 0.10 else 0.63 + 0.17 * (min(fbw, 0.33) - 0.10) / 0.23
    k += 0.085 * (min(max(n, 2), 6) - 3)
    return 0.994, min(k, 0.95)
