"""
filterlib.py - core of the filter design app (milestone 1).

Covers what the 'Filter' sheet of dB_calculator_C.xlsx does for the approximations
Butterworth / Chebyshev / Bessel (Gauss: sheet tables, flagged), but computed from theory:

  * order from specs (same formulas as the sheet)
  * 2nd/1st order section tables (F0, Q) for active filters
  * doubly-terminated LC ladders (PI / T, LPF / HPF) for passive filters
  * E-series rounding

Normalisation (user decision): Butterworth and Bessel are normalised to the -3 dB point.
Chebyshev is normalised to the ripple-edge frequency (as in the sheet); use
cheb_f3db_ratio() for the -3 dB frequency.  Elliptic: planned, not implemented yet.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from scipy import signal

APPROXIMATIONS = ("butterworth", "chebyshev", "bessel")  # + "gauss" (legacy tables), "elliptic" (planned)


# ----------------------------------------------------------------------------- order
def order_butterworth(a0_db: float, ah_db: float, f0: float, fh: float) -> int:
    """Sheet D21: t = log((10^(Ah/10)-1)/(10^(A0/10)-1)) / (2 log(Fh/F0)), rounded up."""
    t = math.log10((10 ** (ah_db / 10) - 1) / (10 ** (a0_db / 10) - 1)) / (2 * math.log10(fh / f0))
    return max(1, math.ceil(t - 1e-12))


def order_chebyshev(ripple_db: float, ah_db: float, f0: float, fh: float) -> int:
    """Sheet E44: acosh(sqrt((10^(Ah/10)-1)/(10^(A0/10)-1))) / acosh(Fh/F0), rounded up.
    f0 is the ripple-edge frequency, ripple_db the passband ripple (A0)."""
    t = math.acosh(math.sqrt((10 ** (ah_db / 10) - 1) / (10 ** (ripple_db / 10) - 1))) / math.acosh(fh / f0)
    return max(1, math.ceil(t - 1e-12))


def cheb_f3db_ratio(n: int, ripple_db: float) -> float:
    """-3 dB frequency / ripple-edge frequency of a Chebyshev type-1 filter."""
    eps = math.sqrt(10 ** (ripple_db / 10) - 1)
    return math.cosh(math.acosh(1 / eps) / n)


# ----------------------------------------------------------------------------- poles
ZERO_APPROX = ("chebyshev2", "elliptic")          # approximations with finite transmission zeros


def _prototype(approx: str, n: int, ripple_db: float = 0.5, rs_db: float = 40.0):
    approx = approx.lower()
    if approx == "butterworth":
        return signal.buttap(n)                       # -3 dB at 1 rad/s
    if approx == "chebyshev":
        return signal.cheb1ap(n, ripple_db)           # ripple edge at 1 rad/s
    if approx == "bessel":
        return signal.besselap(n, norm="mag")         # -3 dB at 1 rad/s (exact)
    if approx == "chebyshev2":
        return signal.cheb2ap(n, rs_db)               # STOP-band edge at 1 rad/s, attenuation rs_db
    if approx == "elliptic":
        return signal.ellipap(n, ripple_db, rs_db)    # pass-band edge at 1 rad/s (ripple rp), stop-band >= rs_db
    raise ValueError(f"approximation not implemented: {approx}")


def proto_dc_gain(approx, n, ripple_db=0.5, rs_db=40.0) -> float:
    """|H(0)| of the low-pass prototype (== |H(inf)| of the high-pass obtained by s -> 1/s)."""
    z, p, k = _prototype(approx, n, ripple_db, rs_db)
    return float(abs(k * np.prod(-np.asarray(z)) / np.prod(-np.asarray(p))))


def proto_edges(approx, n, ripple_db=0.5, rs_db=40.0):
    """normalised (prototype) frequencies: x3 = first -3 dB point relative to DC, xs = first frequency where the
    attenuation reaches rs_db (stop-band edge, relative to the pass-band peak), g0 = |H(0)|."""
    z, p, k = _prototype(approx, n, ripple_db, rs_db)
    x = np.logspace(-3, 3, 60001)
    s = 1j * x
    h = np.abs(k * np.prod(s[:, None] - np.asarray(z)[None, :], axis=1) / np.prod(s[:, None] - np.asarray(p)[None, :], axis=1)) \
        if len(z) else np.abs(k / np.prod(s[:, None] - np.asarray(p)[None, :], axis=1))
    g0 = proto_dc_gain(approx, n, ripple_db, rs_db)
    peak = max(h[x < 1.0].max(), g0)
    def first(level, ref):
        i = np.where(h <= level * ref)[0]
        i = i[x[i] > 0.05] if len(i) else i
        return float(x[i[0]]) if len(i) else None
    return {"x3": first(10 ** (-3.0103 / 20), g0), "xs": first(10 ** (-rs_db / 20), peak) if approx in ZERO_APPROX else None, "g0": g0}


@dataclass(frozen=True)
class Section:
    f: float          # pole frequency, normalised (reference frequency = 1)
    q: float          # Q (0.5 marks a real pole)
    order: int        # 1 = first-order (real pole), 2 = biquad
    fz: float | None = None    # transmission-zero frequency (normalised) of this biquad, None = no finite zero

    def scaled(self, f_ref_hz: float) -> "Section":
        return Section(self.f * f_ref_hz, self.q, self.order, None if self.fz is None else self.fz * f_ref_hz)


def sections(approx: str, n: int, ripple_db: float = 0.5, rs_db: float = 40.0) -> list[Section]:
    """Sections sorted by increasing Q (first-order first), normalised F=1 reference.
    For approximations with finite zeros every biquad gets one zero pair; the highest-Q pole is paired with the
    lowest zero frequency (the usual pairing for low dynamic range)."""
    z, p, _ = _prototype(approx, n, ripple_db, rs_db)
    zf = sorted(float(abs(x.imag)) for x in np.asarray(z) if x.imag > 1e-9)
    p = np.asarray(p)
    idx = [i for i in range(len(p)) if p[i].imag > 1e-9]
    idx_sorted = sorted(idx, key=lambda i: -(abs(p[i]) / (-2 * p[i].real)))      # descending Q
    pair = {}
    if zf:
        for i, f_z in zip(idx_sorted, zf): pair[i] = f_z
    out = []
    for i, x in enumerate(p):
        if abs(x.imag) < 1e-9:
            out.append(Section(abs(x.real), 0.5, 1))
        elif x.imag > 0:
            out.append(Section(float(abs(x)), float(abs(x) / (-2 * x.real)), 2, pair.get(i)))
    return sorted(out, key=lambda s: (s.q, s.f))


# ----------------------------------------------------------------------------- ladders
def _hurwitz_denominator(approx, n, ripple_db):
    z, p, k = _prototype(approx, n, ripple_db)
    d = np.real(np.poly(p))                           # descending, monic
    return d


def _trim(p, tol=1e-9):
    p = np.array(p, float)
    scale = max(1.0, np.max(np.abs(p)))
    i = 0
    while i < len(p) - 1 and abs(p[i]) < tol * scale:
        i += 1
    return p[i:]


def ladder_g(approx: str, n: int, ripple_db: float = 0.5):
    """g1..gn (shunt-C-first normalised LPF ladder, source 1 ohm) and the load g_{n+1}.
    Butterworth / Bessel: computed by Darlington synthesis from the exact transfer function
    (equal terminations).  Chebyshev: closed form (Matthaei); even order needs gL != 1."""
    approx = approx.lower()
    if approx == "chebyshev":
        return _cheb_g(n, ripple_db)
    d = _hurwitz_denominator(approx, n, ripple_db)
    b0 = d[-1]
    # spectral factorisation: E(s)E(-s) = D(s)D(-s) - b0^2
    dm = d * np.array([(-1) ** (len(d) - 1 - k) for k in range(len(d))])      # D(-s)
    P = np.polysub(np.polymul(d, dm), [b0 * b0])
    # strip the multiple root at s=0 (P = s^(2m) * Q(s)), factor the rest into its LHP roots
    P = np.array(P, float); tol = 1e-9 * max(1.0, np.max(np.abs(P)))
    k0 = 0
    while k0 < len(P) - 1 and abs(P[-1 - k0]) < tol:
        k0 += 1
    Q = P[: len(P) - k0] if k0 else P
    lhp = [x for x in np.roots(Q) if x.real < 0]
    E = np.atleast_1d(np.real(np.poly(lhp)))
    E = np.concatenate([E, np.zeros(k0 // 2)])       # s^(k0/2) factor
    E = E * (d[0] if abs(E[0]) < 1e-12 else d[0] / E[0])
    best = None
    for sign in (1, -1):
        num = _trim(np.polyadd(d, sign * E))
        den = _trim(np.polysub(d, sign * E))
        if len(den) == len(num) - 1:                 # Y has a pole at infinity -> shunt C first
            best = (num, den)
            break
    if best is None:
        raise RuntimeError("synthesis failed")
    num, den = best
    g = []
    for _ in range(n):
        q, rem = np.polydiv(num, den)
        g.append(float(q[0]))
        num, den = den, _trim(rem)
        if len(den) == 0:
            break
    gl = 1.0
    return g, gl


def _cheb_g(n, ripple_db):
    beta = math.log(1 / math.tanh(ripple_db / 17.37))
    gamma = math.sinh(beta / (2 * n))
    a = [math.sin((2 * k - 1) * math.pi / (2 * n)) for k in range(1, n + 1)]
    b = [gamma ** 2 + math.sin(k * math.pi / n) ** 2 for k in range(1, n + 1)]
    g = [2 * a[0] / gamma]
    for k in range(2, n + 1):
        g.append(4 * a[k - 2] * a[k - 1] / (b[k - 2] * g[k - 2]))
    gl = 1.0 if n % 2 else 1 / math.tanh(beta / 4) ** 2
    return g, gl


@dataclass(frozen=True)
class Part:
    name: str      # C1, L2 ...
    kind: str      # 'C' or 'L'
    place: str     # 'shunt' or 'series'
    value: float   # SI (F or H)


def ladder_parts(g, f_ref_hz: float, r_ohm: float = 50.0, topology: str = "pi", response: str = "LPF"):
    """Element values for a doubly terminated ladder.
    topology 'pi' = first element shunt, 'T' = first element series.
    response 'LPF': shunt C / series L ;  'HPF': shunt L / series C with 1/g (LPF->HPF transform)."""
    w = 2 * math.pi * f_ref_hz
    parts = []
    for k, gk in enumerate(g, start=1):
        shunt = (k % 2 == 1) if topology.lower() == "pi" else (k % 2 == 0)
        if response.upper() == "LPF":
            if shunt: parts.append(Part(f"C{k}", "C", "shunt", gk / (r_ohm * w)))
            else:     parts.append(Part(f"L{k}", "L", "series", gk * r_ohm / w))
        else:
            if shunt: parts.append(Part(f"L{k}", "L", "shunt", r_ohm / (gk * w)))
            else:     parts.append(Part(f"C{k}", "C", "series", 1 / (gk * r_ohm * w)))
    return parts


def ladder_response_db(parts, f_hz, r_src=50.0, r_load=50.0, response_ref_db=None):
    """Voltage transfer |Vo/Vs| in dB of the ladder (source r_src, load r_load), vs frequency array.
    Normalised so that the ideal DC (LPF) / HF (HPF) level with equal terminations is 0 dB."""
    f = np.atleast_1d(np.asarray(f_hz, float))
    out = np.empty_like(f)
    for i, fv in enumerate(f):
        s = 2j * math.pi * fv
        M = np.eye(2, dtype=complex)
        for pt in parts:
            z = s * pt.value if pt.kind == "L" else 1 / (s * pt.value)
            E = np.array([[1, z], [0, 1]]) if pt.place == "series" else np.array([[1, 0], [1 / z, 1]])
            M = M @ E
        A, B, C, D = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
        h = r_load / (A * r_load + B + C * r_src * r_load + D * r_src)
        out[i] = 20 * math.log10(abs(h) * (r_src + r_load) / r_load)
    return out


# ----------------------------------------------------------------------------- E series
_E96 = [1.00,1.02,1.05,1.07,1.10,1.13,1.15,1.18,1.21,1.24,1.27,1.30,1.33,1.37,1.40,1.43,1.47,1.50,1.54,1.58,
        1.62,1.65,1.69,1.74,1.78,1.82,1.87,1.91,1.96,2.00,2.05,2.10,2.15,2.21,2.26,2.32,2.37,2.43,2.49,2.55,
        2.61,2.67,2.74,2.80,2.87,2.94,3.01,3.09,3.16,3.24,3.32,3.40,3.48,3.57,3.65,3.74,3.83,3.92,4.02,4.12,
        4.22,4.32,4.42,4.53,4.64,4.75,4.87,4.99,5.11,5.23,5.36,5.49,5.62,5.76,5.90,6.04,6.19,6.34,6.49,6.65,
        6.81,6.98,7.15,7.32,7.50,7.68,7.87,8.06,8.25,8.45,8.66,8.87,9.09,9.31,9.53,9.76]
_E24 = [1.0,1.1,1.2,1.3,1.5,1.6,1.8,2.0,2.2,2.4,2.7,3.0,3.3,3.6,3.9,4.3,4.7,5.1,5.6,6.2,6.8,7.5,8.2,9.1]
_E12 = [1.0,1.2,1.5,1.8,2.2,2.7,3.3,3.9,4.7,5.6,6.8,8.2]


def _e_values(series: str):
    s = series.upper()
    return {"E12": _E12, "E24": _E24, "E48": _E96[::2], "E96": _E96}[s]


def round_e_series(x: float, series: str = "E96") -> float:
    """Nearest standard value (by ratio)."""
    if x <= 0:
        raise ValueError("x must be positive")
    base = _e_values(series) + [10.0]
    dec = math.floor(math.log10(x))
    m = x / 10 ** dec
    best = min(base, key=lambda v: abs(math.log(m / v)))
    return best * 10 ** dec


def fmt_si(x: float, unit: str) -> str:
    for p, s in ((1e-12, "p"), (1e-9, "n"), (1e-6, "u"), (1e-3, "m"), (1, ""), (1e3, "k"), (1e6, "M")):
        if abs(x) < p * 1000 or s == "M":
            return f"{x / p:.4g} {s}{unit}"
    return f"{x} {unit}"
