"""designer.py - spec -> filter design (stages + components) -> verification.

Flow (same as the GUI):  response (LPF/HPF) -> approximation -> order (manual or from spec)
-> implementation (active Sallen-Key / MFB, or passive LC ladder) -> components -> verification.
"""
from __future__ import annotations
import itertools
import math
from dataclasses import dataclass, field
import numpy as np
from scipy import signal
import filterlib as fl
import mna

LPF, HPF, BPF, BSF = "LPF", "HPF", "BPF", "BSF"


# ============================================================================ data
@dataclass
class Spec:
    response: str = LPF                 # "LPF" | "HPF" | "BPF" | "BSF"
    approx: str = "butterworth"         # butterworth | chebyshev | bessel
    implementation: str = "active"      # active | passive
    f0: float = 1000.0                  # Hz: passband edge (A0 attenuation); Chebyshev: ripple edge
    order: int | None = None            # None -> from spec (a0_db / ah_db / fh)
    a0_db: float = 3.0103               # attenuation allowed at f0   (Butterworth)
    ripple_db: float = 0.5              # Chebyshev / elliptic passband ripple
    rs_db: float = 40.0                 # Chebyshev II / elliptic stop-band attenuation (manual order)
    ah_db: float | None = None          # required attenuation at fh
    fh: float | None = None             # Hz: stopband edge (BPF/BSF: lower stop-band edge)
    f2: float = 0.0                     # BPF/BSF: upper band edge [Hz] (f0 = lower edge; both at attenuation a0 / ripple edge)
    fh2: float | None = None            # BPF/BSF: upper stop-band edge [Hz]
    # active
    topology: str = "SK"                # SK | MFB | TIA
    notch_impl: str = "SV"              # Chebyshev II / elliptic notch biquad: SV (4 op-amps) | OA1 (1 op-amp per stage)
    rz: float = 10e3                    # target resistor level (ohm)
    gain_db: float = 0.0                # total passband gain (active)
    cap_series: str = "E12"
    res_series: str = "E96"
    # passive
    ladder: str = "pi"                  # pi | T
    r_ohm: float = 50.0
    lc_series: str = "E24"
    # digital IIR
    fs: float = 48000.0                 # sampling rate [Hz]
    dig_fmt: str = "float32"            # float64 | float32 | Q15 | Q31 (coefficient format)
    fir_method: str = "kaiser"          # kaiser | hamming | hann | blackman | boxcar | remez | firls
    taps: int | None = None             # FIR: number of taps (None -> from spec)


@dataclass
class Comp:
    name: str
    ideal: float
    value: float
    unit: str                           # "ohm" | "F" | "H"
    orig: float = None                  # value as designed (for "reset values")

    def __post_init__(self):
        if self.orig is None:
            self.orig = self.value

    def text(self):
        if self.unit == "coef": return f"{self.value:.8g}"
        u = {"ohm": "Ω", "F": "F", "H": "H"}[self.unit]
        return fl.fmt_si(self.value, u)

    def err_pct(self):
        return (self.value / self.ideal - 1) * 100 if self.ideal else 0.0

    def changed(self):
        return abs(self.value - self.orig) > 1e-9 * abs(self.orig)


@dataclass
class Stage:
    title: str
    kind: str                           # SK_LPF SK_HPF MFB_LPF MFB_HPF RC_LPF RC_HPF LADDER
    comps: list[Comp]
    netlist: list
    f0: float = 0.0
    q: float = 0.0
    gain: float = 1.0                   # signed linear gain of the stage (actual)
    note: str = ""
    extra: dict = field(default_factory=dict)

    def comp(self, name):
        return next(c for c in self.comps if c.name == name)


@dataclass
class Design:
    spec: Spec
    order: int
    f_ref: float                        # reference frequency of the prototype (Hz)
    f3db: float                         # nominal -3 dB frequency (Hz)
    stages: list[Stage]
    gain_lin: float = 1.0
    polarity: int = 1
    notes: list[str] = field(default_factory=list)
    r_load: float | None = None
    rs_db: float = 0.0                  # stop-band attenuation of the prototype (Chebyshev II / elliptic)
    f_stop: float | None = None         # stop-band edge [Hz] (Chebyshev II / elliptic)
    digital: object = None              # digital.DigInfo for digital IIR designs


# ============================================================================ order / reference
def _hp(spec): return spec.response == HPF
def _bp(spec): return spec.response in (BPF, BSF)
def fc_of(spec): return math.sqrt(spec.f0 * spec.f2)


def omega_bp(spec, f):
    """LP-equivalent frequency of the band-pass mapping (band edges f0, f2 -> 1)."""
    fc = fc_of(spec); f = np.asarray(f, float)
    return np.abs(f / fc - fc / f) * fc / (spec.f2 - spec.f0)


def min_order(spec: Spec) -> int:
    """Order from the spec (sheet formulas; Bessel by search)."""
    if spec.fh is None or spec.ah_db is None:
        raise ValueError("fh and ah_db are required to compute the order")
    if _bp(spec):
        if spec.fh2 is None:
            raise ValueError("both stop-band edges (Fs1, Fs2) are required for BPF / BSF")
        om = [float(omega_bp(spec, x)) for x in (spec.fh, spec.fh2)]
        if spec.response == BSF: om = [1 / max(x, 1e-12) for x in om]
        ratio = min(om)
        if ratio <= 1:
            raise ValueError("BPF: stop-band edges must lie outside the pass-band (Fs1 < F1, Fs2 > F2); "
                             "BSF: inside the rejection band (F1 < Fs1 < Fs2 < F2)")
    else:
        ratio = spec.fh / spec.f0 if not _hp(spec) else spec.f0 / spec.fh
    if ratio <= 1:
        raise ValueError("stop-band edge must be beyond the pass-band edge")
    if spec.approx == "butterworth":
        return fl.order_butterworth(spec.a0_db, spec.ah_db, 1.0, ratio)
    if spec.approx == "chebyshev":
        return fl.order_chebyshev(spec.ripple_db, spec.ah_db, 1.0, ratio)
    if spec.approx in fl.ZERO_APPROX:
        from scipy import signal as _sg
        fn = _sg.cheb2ord if spec.approx == "chebyshev2" else _sg.ellipord
        gp = spec.a0_db if spec.approx == "chebyshev2" else spec.ripple_db
        return int(fn(1.0, ratio, gp, spec.ah_db, analog=True)[0])
    for n in range(1, 21):            # bessel: f0 is the -3 dB point
        if _att_lp(spec.approx, n, spec.ripple_db, ratio) >= spec.ah_db:
            return n
    raise ValueError("no order <= 20 meets the spec")


def _att_lp(approx, n, ripple, x):
    z, p, k = fl._prototype(approx, n, ripple)
    s = 1j * x
    return -20 * math.log10(abs(k * np.prod(s - z) / np.prod(s - p)))


def rs_of(spec: Spec) -> float:
    """stop-band attenuation used for the prototype: the spec'd attenuation when the order comes from the spec."""
    return spec.ah_db if (spec.order is None and spec.ah_db is not None) else spec.rs_db


def reference_freq(spec: Spec, n: int):
    """(f_ref, f_3db): prototype reference frequency (Hz) and the -3 dB frequency (Hz)."""
    if _bp(spec):
        import dataclasses
        kw = {}
        if spec.approx in fl.ZERO_APPROX and spec.fh is not None and spec.fh2 is not None:     # stop edge, normalised to the pass-band width
            oo = [float(omega_bp(spec, x)) for x in (spec.fh, spec.fh2)]
            kw["fh"] = min(oo) if spec.response == BPF else min(1 / max(x, 1e-12) for x in oo)
        f1, f31 = reference_freq(dataclasses.replace(spec, response=LPF, f0=1.0, **kw), n)
        bw = spec.f2 - spec.f0
        return bw * f1, bw * f31                    # prototype unit = bandwidth [Hz] (BPF/BSF)
    hp = _hp(spec)
    if spec.approx == "butterworth":
        k = (10 ** (spec.a0_db / 10) - 1) ** (1 / (2 * n))      # fc/f0 (LPF) = 1/k
        f_ref = spec.f0 / k if not hp else spec.f0 * k
        return f_ref, f_ref
    if spec.approx == "chebyshev":
        r = fl.cheb_f3db_ratio(n, spec.ripple_db)
        return spec.f0, (spec.f0 * r if not hp else spec.f0 / r)
    if spec.approx in fl.ZERO_APPROX:
        e = fl.proto_edges(spec.approx, n, spec.ripple_db, rs_of(spec))
        f_ref = spec.fh if (spec.approx == "chebyshev2" and spec.order is None) else spec.f0   # Chebyshev II: stop-band edge
        return f_ref, (f_ref * e["x3"] if not hp else f_ref / e["x3"])
    return spec.f0, spec.f0


# ============================================================================ ideal responses
def ideal_response(spec: Spec, n: int, f_ref: float, f, gain=1.0, rel_dc=False):
    """gain * H_proto (LPF, or HPF via s -> 1/s). rel_dc: normalise so that |H(0)| (HF for HPF) is `gain`."""
    z, p, k = fl._prototype(spec.approx, n, spec.ripple_db, rs_of(spec))
    z = np.asarray(z); p = np.asarray(p)
    if _bp(spec):                                    # LP -> BP / BS mapping; f_ref = prototype bandwidth [Hz]
        fv = np.asarray(f, float); fcn = fc_of(spec)
        den = 1j * fv * f_ref
        sb = (fcn ** 2 - fv ** 2) / den                           # BP: (s^2+w0^2)/(B s)
        s = sb if spec.response == BPF else 1 / np.where(sb == 0, 1e-300, sb)
    else:
        x = np.asarray(f, float) / f_ref
        s = 1j * x if spec.response == LPF else 1 / (1j * x)
    num = np.prod(s[:, None] - z[None, :], axis=1) if len(z) else 1.0
    h = k * num / np.prod(s[:, None] - p[None, :], axis=1)
    if rel_dc: h = h / fl.proto_dc_gain(spec.approx, n, spec.ripple_db, rs_of(spec))
    return gain * h


# ============================================================================ helpers
def _r(x, spec): return fl.round_e_series(x, spec.res_series)
def _c(x, spec): return fl.round_e_series(x, spec.cap_series)


def _next_c(c, spec, direction):
    """neighbour standard capacitor value (direction +1 / -1)."""
    vals = fl._e_values(spec.cap_series)
    dec = math.floor(math.log10(c * (1 + 1e-9)))
    m = c / 10 ** dec
    i = min(range(len(vals)), key=lambda j: abs(math.log(m / vals[j])))
    j = i + direction
    if j >= len(vals): return vals[0] * 10 ** (dec + 1)
    if j < 0: return vals[-1] * 10 ** (dec - 1)
    return vals[j] * 10 ** dec


def _gain_network(k_target, spec, out="out", inn="m"):
    """Rb to ground, Ra from output: returns (K_actual, comps, netlist-elements)."""
    if k_target <= 1.0005:
        return 1.0, [], [], out          # follower: inverting input tied to the output
    rb = _r(spec.rz, spec)
    ra = _r((k_target - 1) * rb, spec)
    ka = 1 + ra / rb
    comps = [Comp("Rb", spec.rz, rb, "ohm"), Comp("Ra", (k_target - 1) * spec.rz, ra, "ohm")]
    nl = [("R", inn, 0, "Rb"), ("R", out, inn, "Ra")]
    return ka, comps, nl, inn


# ============================================================================ stage designs
def design_sk_lpf(f0, q, k_t, spec) -> Stage:
    w0 = 2 * math.pi * f0
    K, gc, gnl, minus = _gain_network(k_t, spec)
    n_min = 4 / (1 / q ** 2 + 4 * (K - 1))
    n_max = 1 / (K - 1) if K > 1 else math.inf
    n_t = max(1.0, 1.15 * n_min) if K == 1 else math.sqrt(n_min * n_max)
    c2_0 = _c(1 / (w0 * math.sqrt(n_t) * spec.rz), spec)

    def solve(c1, c2):
        P = 1 / (w0 ** 2 * c1 * c2)
        a = c2 + c1 * (1 - K); b = -1 / (w0 * q); c = P * c2
        if abs(a) < 1e-30:
            roots = [-c / b]
        else:
            d = b * b - 4 * a * c
            if d < 0: return None
            roots = [(-b + s * math.sqrt(d)) / (2 * a) for s in (+1, -1)]
        roots = [r for r in roots if r > 0]
        if not roots: return None
        r1 = min(roots, key=lambda r: abs(math.log(r / (P / r))))
        return r1, P / r1

    best = None                      # search neighbouring standard capacitor pairs
    cs2 = [c2_0]
    for dirn in (+1, -1):
        c = c2_0
        for _ in range(3):
            c = _next_c(c, spec, dirn); cs2.append(c)
    for c2 in cs2:
        c1 = _c(n_t * c2, spec); cs1 = [c1]
        for dirn in (+1, -1):
            c = c1
            for _ in range(4):
                c = _next_c(c, spec, dirn); cs1.append(c)
        for c1c in cs1:
            sol = solve(c1c, c2)
            if sol is None: continue
            r1, r2 = sol
            score = abs(math.log(math.sqrt(r1 * r2) / spec.rz)) + 0.3 * abs(math.log(c1c / c2 / n_t))
            if best is None or score < best[0]: best = (score, c1c, c2, r1, r2)
    if best is None:
        raise ValueError(f"Sallen-Key LPF infeasible for Q={q:.3f}, K={K:.3f} with standard capacitors "
                         f"(try MFB, a lower gain, or a finer capacitor series)")
    _, c1, c2, r1, r2 = best
    r1r, r2r = _r(r1, spec), _r(r2, spec)
    comps = [Comp("R1", r1, r1r, "ohm"), Comp("R2", r2, r2r, "ohm"),
             Comp("C1", c1, c1, "F"), Comp("C2", c2, c2, "F")] + gc
    nl = [("R", "in", "n1", "R1"), ("R", "n1", "p", "R2"), ("C", "n1", "out", "C1"), ("C", "p", 0, "C2"),
          ("OA", "out", "p", minus)] + gnl
    return Stage(f"Sallen-Key LPF  f0={fl.fmt_si(f0,'Hz')}  Q={q:.3f}", "SK_LPF", comps, nl, f0, q, K,
                 extra={"K": K})


def design_sk_hpf(f0, q, k_t, spec) -> Stage:
    w0 = 2 * math.pi * f0
    K, gc, gnl, minus = _gain_network(k_t, spec)
    c = _c(1 / (w0 * spec.rz), spec)
    P = 1 / (w0 * c) ** 2
    a = (1 - K) / (P * c); b = -w0 / q; cc = 2 / c
    if abs(a) < 1e-30: roots = [-cc / b]
    else:
        d = b * b - 4 * a * cc
        if d < 0: raise ValueError(f"Sallen-Key HPF infeasible for Q={q:.3f}, K={K:.3f}")
        roots = [(-b + s * math.sqrt(d)) / (2 * a) for s in (+1, -1)]
    roots = [r for r in roots if r > 0]
    r2 = min(roots, key=lambda r: abs(math.log(r / (P / r))))
    r1 = P / r2
    r1r, r2r = _r(r1, spec), _r(r2, spec)
    comps = [Comp("C1", c, c, "F"), Comp("C2", c, c, "F"), Comp("R1", r1, r1r, "ohm"), Comp("R2", r2, r2r, "ohm")] + gc
    nl = [("C", "in", "n1", "C1"), ("C", "n1", "p", "C2"), ("R", "n1", "out", "R1"), ("R", "p", 0, "R2"),
          ("OA", "out", "p", minus)] + gnl
    return Stage(f"Sallen-Key HPF  f0={fl.fmt_si(f0,'Hz')}  Q={q:.3f}", "SK_HPF", comps, nl, f0, q, K, extra={"K": K})


def design_mfb_lpf(f0, q, a_t, spec) -> Stage:
    w0 = 2 * math.pi * f0
    A = abs(a_t)
    n_min = 4 * q * q * (1 + A)
    c2 = _c(1 / (w0 * q * spec.rz) / math.sqrt(1 + A), spec)
    c1 = _c(1.25 * n_min * c2, spec)
    for _ in range(12):
        if c1 / c2 < n_min * 1.02: c1 = _next_c(c1, spec, +1)
        else: break
    r3 = (1 + math.sqrt(1 - n_min * c2 / c1)) / (2 * w0 * q * c2)
    r1 = r3 / A
    r2 = 1 / (w0 ** 2 * c1 * c2 * r3)
    r1r, r2r, r3r = _r(r1, spec), _r(r2, spec), _r(r3, spec)
    comps = [Comp("R1", r1, r1r, "ohm"), Comp("R2", r2, r2r, "ohm"), Comp("R3", r3, r3r, "ohm"),
             Comp("C1", c1, c1, "F"), Comp("C2", c2, c2, "F")]
    nl = [("R", "in", "n1", "R1"), ("C", "n1", 0, "C1"), ("R", "n1", "out", "R3"), ("R", "n1", "m", "R2"),
          ("C", "m", "out", "C2"), ("OA", "out", 0, "m")]
    return Stage(f"MFB LPF  f0={fl.fmt_si(f0,'Hz')}  Q={q:.3f}", "MFB_LPF", comps, nl, f0, q, -r3r / r1r,
                 extra={"K": -r3r / r1r})


def design_mfb_hpf(f0, q, a_t, spec) -> Stage:
    w0 = 2 * math.pi * f0
    A = abs(a_t)
    c = _c(q * (A + 2) / (w0 * spec.rz), spec)
    c1 = _c(A * c, spec)
    A_act = c1 / c
    r2 = (c1 + 2 * c) * q / (w0 * c * c)
    r1 = 1 / (w0 ** 2 * r2 * c * c)
    r1r, r2r = _r(r1, spec), _r(r2, spec)
    comps = [Comp("C1", A * c, c1, "F"), Comp("C2", c, c, "F"), Comp("C3", c, c, "F"),
             Comp("R1", r1, r1r, "ohm"), Comp("R2", r2, r2r, "ohm")]
    nl = [("C", "in", "n1", "C1"), ("R", "n1", 0, "R1"), ("C", "n1", "out", "C3"), ("C", "n1", "m", "C2"),
          ("R", "m", "out", "R2"), ("OA", "out", 0, "m")]
    return Stage(f"MFB HPF  f0={fl.fmt_si(f0,'Hz')}  Q={q:.3f}", "MFB_HPF", comps, nl, f0, q, -A_act,
                 extra={"K": -A_act})


def design_tia_lpf(f0, q, a_t, spec) -> Stage:
    """Single-op-amp 2-pole LPF, voltage input (RI), inverting: VO/VI = -(RF/RI)/(1+sCF(RF+RO)+s^2 CF CO RO RF)."""
    w0 = 2 * math.pi * f0
    A = abs(a_t)
    best = None
    cf0 = 1 / (w0 * q * 2 * spec.rz)
    c = cf0
    cands = [cf0]
    for dirn in (+1, -1):
        c = _c(cf0, spec)
        for _ in range(4):
            c = _next_c(c, spec, dirn); cands.append(c)
    for cf in cands:
        cf = _c(cf, spec)
        co0 = 1.3 * 4 * q * q * cf
        co = _c(co0, spec)
        for _ in range(6):
            if co < 4 * q * q * cf * 1.02: co = _next_c(co, spec, +1)
            else: break
        S = 1 / (w0 * q * cf); P = 1 / (w0 ** 2 * cf * co)
        d = S * S - 4 * P
        if d < 0: continue
        rf = (S + math.sqrt(d)) / 2; ro = P / rf
        score = abs(math.log(math.sqrt(rf * ro) / spec.rz))
        if best is None or score < best[0]: best = (score, cf, co, rf, ro)
    if best is None:
        raise ValueError(f"single-op-amp LPF infeasible for Q={q:.3f} with standard capacitors")
    _, cf, co, rf, ro = best
    ri = rf / A
    rfr, ror, rir = _r(rf, spec), _r(ro, spec), _r(ri, spec)
    comps = [Comp("RI", ri, rir, "ohm"), Comp("RF", rf, rfr, "ohm"), Comp("RO", ro, ror, "ohm"),
             Comp("CF", cf, cf, "F"), Comp("CO", co, co, "F")]
    nl = [("R", "in", "vn", "RI"), ("R", "vo", "vn", "RF"), ("C", "va", "vn", "CF"), ("R", "va", "vo", "RO"),
          ("C", "vo", 0, "CO"), ("OA", "va", 0, "vn")]
    return Stage(f"Single-op-amp LPF  f0={fl.fmt_si(f0,'Hz')}  Q={q:.3f}", "TIA_LPF", comps, nl, f0, q, -rfr / rir,
                 extra={"K": -rfr / rir, "out_node": "vo"})


def design_tia_hpf(f0, q, a_t, spec) -> Stage:
    """Single-op-amp 2-pole HPF, voltage input (Cin), inverting, CF=CO=C:
    VO/VI = -(Cin/CF) s^2/(s^2 + s(CO+CF)/(R1 CO CF) + 1/(R1 CF CO RO))."""
    w0 = 2 * math.pi * f0
    A = abs(a_t)
    c = _c(1 / (w0 * spec.rz), spec)        # C=CF=CO; R1*RO = 1/(w0 C)^2
    r1 = 2 * q / (w0 * c); ro = 1 / (2 * q * w0 * c)
    cin = _c(A * c, spec)
    r1r, ror = _r(r1, spec), _r(ro, spec)
    comps = [Comp("Cin", A * c, cin, "F"), Comp("CF", c, c, "F"), Comp("CO", c, c, "F"),
             Comp("R1", r1, r1r, "ohm"), Comp("RO", ro, ror, "ohm")]
    nl = [("C", "in", "vn", "Cin"), ("C", "vo", "vn", "CF"), ("R", "va", "vn", "R1"), ("C", "va", "vo", "CO"),
          ("R", "vo", 0, "RO"), ("OA", "va", 0, "vn")]
    return Stage(f"Single-op-amp HPF  f0={fl.fmt_si(f0,'Hz')}  Q={q:.3f}", "TIA_HPF", comps, nl, f0, q, -cin / c,
                 extra={"K": -cin / c, "out_node": "vo"})



def _near(x, series, k):
    """the 2k+1 standard values of `series` around x."""
    vals = fl._e_values(series)
    dec = math.floor(math.log10(x * (1 + 1e-9)))
    flat = [v * 10 ** d for d in (dec - 1, dec, dec + 1) for v in vals]
    i = min(range(len(flat)), key=lambda j: abs(math.log(x / flat[j])))
    return flat[max(0, i - k): i + k + 1]


def design_sv(f0, q, fz, d_t, spec, hp, wz_weight=1.0) -> Stage:
    """State-variable (KHN) biquad + summing amplifier: H = k (s^2 + wz^2)/(s^2 + s w0/Q + w0^2), 4 op-amps.
    HP = -(s^2)/D, BP = -HP/(s tau), LP = -(w0^2)/D with D = s^2 + s w0/Q + w0^2 (R1=R2=R3, tau = 1/w0).
    Output = -R8 (HP/R6 + LP/R7): wz^2 = (R6/R7) w0^2, gain k = R8/R6.
    d_t = target gain at DC (LPF) / at HF (HPF)."""
    w0 = 2 * math.pi * f0
    rz = spec.rz
    cap = _c(1 / (w0 * rz), spec)
    r_int = 1 / (w0 * cap)
    k = d_t * (f0 / fz) ** 2 if not hp else d_t              # LPF: DC gain = k (wz/w0)^2
    r8 = rz
    r6 = r8 / k
    r7 = r6 * (f0 / fz) ** 2
    rb = rz
    ra = rb * (3 * q - 1)
    ideal = {"R1": rz, "R2": rz, "R3": rz, "Ra": ra, "Rb": rb, "R4": r_int, "R5": r_int, "R6": r6, "R7": r7, "R8": r8}
    vals = {n_: _r(v, spec) for n_, v in ideal.items()}
    # joint choice of nearby standard resistor values: w0, Q, wz and the gain follow from the closed-form expressions
    #   a=R2/R1 b=R2/R3 c=(1+R2/(R1||R3))*Rb/(Ra+Rb) ta=R4*C1 tb=R5*C2
    #   w0^2=b/(ta*tb)  Q=w0*ta/c  wz^2=R6/(R7*ta*tb)  k=a*R8/R6
    tgt = {"w0": w0, "q": q, "wz": 2 * math.pi * fz, "k": k}
    best = None
    for r4 in _near(ideal["R4"], spec.res_series, 3):
        for r5 in _near(ideal["R5"], spec.res_series, 3):
            ta, tb = r4 * cap, r5 * cap
            for ra_ in _near(ideal["Ra"], spec.res_series, 3):
                c_ = (1 + vals["R2"] * (1 / vals["R1"] + 1 / vals["R3"])) * vals["Rb"] / (ra_ + vals["Rb"])
                w0a = math.sqrt((vals["R2"] / vals["R3"]) / (ta * tb)); qa = w0a * ta / c_
                for r6 in _near(ideal["R6"], spec.res_series, 2 if wz_weight == 1 else 3):
                    for r7 in _near(ideal["R7"], spec.res_series, 2 if wz_weight == 1 else 3):
                        wza = math.sqrt(r6 / (r7 * ta * tb))
                        ka = (vals["R2"] / vals["R1"]) * vals["R8"] / r6
                        err = max(abs(math.log(w0a / tgt["w0"])), abs(math.log(qa / tgt["q"])),
                                  wz_weight * abs(math.log(wza / tgt["wz"])), 0.5 * abs(math.log(ka / tgt["k"])))
                        if best is None or err < best[0]:
                            best = (err, r4, r5, ra_, r6, r7)
    _, vals["R4"], vals["R5"], vals["Ra"], vals["R6"], vals["R7"] = best
    comps = [Comp(n_, ideal[n_], vals[n_], "ohm") for n_ in ideal]
    comps += [Comp("C1", cap, cap, "F"), Comp("C2", cap, cap, "F")]
    nl = [("R", "in", "n1", "R1"), ("R", "lp", "n1", "R3"), ("R", "hp", "n1", "R2"),
          ("R", "bp", "pa", "Ra"), ("R", "pa", 0, "Rb"), ("OA", "hp", "pa", "n1"),
          ("R", "hp", "n2", "R4"), ("C", "n2", "bp", "C1"), ("OA", "bp", 0, "n2"),
          ("R", "bp", "n3", "R5"), ("C", "n3", "lp", "C2"), ("OA", "lp", 0, "n3"),
          ("R", "hp", "n4", "R6"), ("R", "lp", "n4", "R7"), ("R", "n4", "out", "R8"), ("OA", "out", 0, "n4")]
    st = Stage(f"State-variable notch biquad  f0={fl.fmt_si(f0,'Hz')}  Q={q:.3f}  fz={fl.fmt_si(fz,'Hz')}", "SV", comps, nl, f0, q, 1.0,
               extra={"out_node": "out", "fz": fz, "hp": hp})
    ft = f0 * (1e-3 if not hp else 1e3)
    st.gain = float(abs(stage_response(st, [ft])[0]))
    return st



def design_mfb_bp(f0, q, h0, spec) -> Stage:
    """Multiple-feedback band-pass biquad (1 op-amp, inverting): C1 = C2 = C,
    f0 = sqrt((R1+R2)/(R1 R2 R3))/(2 pi C), Q = pi f0 R3 C, gain at f0 = -R3/(2 R1)  (needs h0 < 2 Q^2)."""
    h0 = abs(h0)
    if h0 >= 2 * q * q * 0.98:
        raise ValueError(f"MFB band-pass stage f0={fl.fmt_si(f0,'Hz')}, Q={q:.2f}: required stage gain {h0:.2f} >= 2Q^2 = {2*q*q:.2f} "
                         "(lower the total gain or use a wider band / lower order)")
    w0 = 2 * math.pi * f0
    c_id = 2 * math.sqrt(max(q, 1.0)) / (w0 * spec.rz)

    def ideal_r(c):
        r3 = 2 * q / (w0 * c); r1 = q / (h0 * w0 * c)
        inv = w0 * c * (2 * q * q - h0) / q
        return r1, (1 / inv if inv > 0 else None), r3

    def metrics(r1, r2, r3, c):
        w = math.sqrt((r1 + r2) / (r1 * r2 * r3)) / c
        return w, w * r3 * c / 2, r3 / (2 * r1)          # w0, Q (= w0 R3 C / 2), H0

    best = None
    cs = [c_id]
    cc = _c(c_id, spec); cs = [cc, _next_c(cc, spec, +1), _next_c(cc, spec, -1)]
    for c in cs:
        r1i, r2i, r3i = ideal_r(c)
        if r2i is None: continue
        for r1 in _near(r1i, spec.res_series, 3):
            for r3 in _near(r3i, spec.res_series, 3):
                for r2 in _near(r2i, spec.res_series, 4):
                    w, qq, hh = metrics(r1, r2, r3, c)
                    e = max(abs(math.log(w / w0)), abs(math.log(qq / q)), 0.5 * abs(math.log(hh / h0)))
                    if best is None or e < best[0]: best = (e, c, r1, r2, r3, (r1i, r2i, r3i))
    if best is None:
        raise ValueError(f"MFB band-pass stage f0={fl.fmt_si(f0,'Hz')}, Q={q:.2f}, gain {h0:.2f}: not realisable")
    _, c, r1, r2, r3, (r1i, r2i, r3i) = best
    comps = [Comp("R1", r1i, r1, "ohm"), Comp("R2", r2i, r2, "ohm"), Comp("R3", r3i, r3, "ohm"),
             Comp("C1", c, c, "F"), Comp("C2", c, c, "F")]
    nl = [("R", "in", "n1", "R1"), ("R", "n1", 0, "R2"), ("C", "n1", "m", "C1"), ("C", "n1", "out", "C2"),
          ("R", "m", "out", "R3"), ("OA", "out", 0, "m")]
    return Stage(f"MFB BPF  f0={fl.fmt_si(f0,'Hz')}  Q={q:.3f}", "MFB_BP", comps, nl, f0, q, -r3 / (2 * r1),
                 extra={"K": -r3 / (2 * r1)})


def design_sv3(f0, q, k_t, spec, hp) -> Stage:
    """State-variable (KHN) biquad WITHOUT the summing amplifier: 3 op-amps, all-pole 2nd order stage.
    LPF = LP output, HPF = HP output.  R1=R2.. with a=R2/R1, b=R2/R3=1:  gain = -R3/R1 (DC for LP, HF for HP),
    w0^2 = b/(ta tb), Q = w0 ta / c, c = (1 + a + b) Rb/(Ra+Rb).  Inverting; Q is set by Ra/Rb, f0 by R4=R5, C1=C2."""
    w0 = 2 * math.pi * f0
    rz = spec.rz
    k = abs(k_t)
    cap = _c(1 / (w0 * rz), spec)
    r_int = 1 / (w0 * cap)
    r2 = rz; r3 = rz; r1 = rz / k                          # gain = R3/R1 = k
    a, b = r2 / r1, 1.0
    beta = 1.0 / (q * (1 + a + b))
    rb = rz
    ra = rb * (1 / beta - 1)
    ideal = {"R1": r1, "R2": r2, "R3": r3, "Ra": ra, "Rb": rb, "R4": r_int, "R5": r_int}
    vals = {n_: _r(v, spec) for n_, v in ideal.items()}
    best = None
    for r1_ in _near(ideal["R1"], spec.res_series, 2):
        for r4 in _near(r_int, spec.res_series, 3):
            for r5 in _near(r_int, spec.res_series, 3):
                ta, tb = r4 * cap, r5 * cap
                for ra_ in _near(ideal["Ra"], spec.res_series, 3):
                    a_ = vals["R2"] / r1_; b_ = vals["R2"] / vals["R3"]
                    c_ = (1 + a_ + b_) * vals["Rb"] / (ra_ + vals["Rb"])
                    w0a = math.sqrt(b_ / (ta * tb)); qa = w0a * ta / c_; ka = vals["R3"] / r1_
                    err = max(abs(math.log(w0a / w0)), abs(math.log(qa / q)), 0.5 * abs(math.log(ka / k)))
                    if best is None or err < best[0]:
                        best = (err, r1_, r4, r5, ra_)
    _, vals["R1"], vals["R4"], vals["R5"], vals["Ra"] = best
    comps = [Comp(n_, ideal[n_], vals[n_], "ohm") for n_ in ideal]
    comps += [Comp("C1", cap, cap, "F"), Comp("C2", cap, cap, "F")]
    nl = [("R", "in", "n1", "R1"), ("R", "lp", "n1", "R3"), ("R", "hp", "n1", "R2"),
          ("R", "bp", "pa", "Ra"), ("R", "pa", 0, "Rb"), ("OA", "hp", "pa", "n1"),
          ("R", "hp", "n2", "R4"), ("C", "n2", "bp", "C1"), ("OA", "bp", 0, "n2"),
          ("R", "bp", "n3", "R5"), ("C", "n3", "lp", "C2"), ("OA", "lp", 0, "n3")]
    st = Stage(f"State-variable {'HPF' if hp else 'LPF'} (3 op-amps)  f0={fl.fmt_si(f0,'Hz')}  Q={q:.3f}", "SV3", comps, nl, f0, q, 1.0,
               extra={"out_node": "hp" if hp else "lp", "hp": hp})
    ft = f0 * (1e3 if hp else 1e-3)
    st.gain = float(np.real(stage_response(st, [ft])[0]))       # signed (inverting)
    return st


# ---- single op-amp notch biquad (Chebyshev II / elliptic) ---------------------------------------------------------
def _oa1_coeffs(R1, R2, R3, C1, C2, b, Gn, Cn):
    """H(s) = (N2 s^2 + N1 s + N0)/(D2 s^2 + D1 s + D0) of the 1-op-amp notch (see design_oa1)."""
    N0 = (R1 + R3) * (Gn * R2 * b - Gn * R2 + b)
    N1 = (C1 * Gn * R1 * R2 * R3 * b - C1 * Gn * R1 * R2 * R3 + C1 * R1 * R2 * b + C1 * R1 * R3 * b + C1 * R2 * R3 * b
          - C1 * R2 * R3 + C2 * Gn * R1 * R2 * R3 * b - C2 * Gn * R1 * R2 * R3 + C2 * R1 * R3 * b
          + Cn * R1 * R2 * b - Cn * R1 * R2 + Cn * R2 * R3 * b - Cn * R2 * R3)
    N2 = R1 * R2 * R3 * (C1 * C2 * b + C1 * Cn * b - C1 * Cn + C2 * Cn * b - C2 * Cn)
    D0 = R1 + R3
    D1 = R1 * R3 * (C1 + C2)
    D2 = C1 * C2 * R1 * R2 * R3
    return N2, N1, N0, D2, D1, D0


def _oa1_b_for_null(R1, R2, R3, C1, C2, Gn, Cn):
    """N1 is linear in b: value of b that puts the zeros exactly on the jw axis."""
    n0 = _oa1_coeffs(R1, R2, R3, C1, C2, 0.0, Gn, Cn)[1]
    n1 = _oa1_coeffs(R1, R2, R3, C1, C2, 1.0, Gn, Cn)[1]
    return -n0 / (n1 - n0)


def _oa1_continuous(q, rzr, b, hp):
    """normalised solution (w0 = 1, C1 = 1): returns (R1, R2, R3, C2, e) with e = Cn (LPF) or Gn (HPF), or None."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(3)

    def P(x):
        R1, R2, R3, C2, e = np.exp(x)
        return R1, R2, R3, 1.0, C2, b, (e if hp else 0.0), (0.0 if hp else e)

    def eq(x):
        N2, N1, N0, D2, D1, D0 = _oa1_coeffs(*P(x))
        return np.array([math.log(abs(D0 / D2)), (D1 / D2) * q - 1, N1 / D2,
                         math.log(abs(N0 / N2) * rzr ** 2) if hp else math.log(abs(N0 / N2) / rzr ** 2)])
    best = None
    for _ in range(10):
        x0 = rng.normal(0, 1, 5)
        try:
            r = minimize(lambda x: np.sum(x[:4] ** 2) + 0.3 * x[4] ** 2, x0, method="SLSQP",
                         constraints=[{"type": "eq", "fun": eq},
                                      {"type": "ineq", "fun": lambda x: [_oa1_coeffs(*P(x))[0] / _oa1_coeffs(*P(x))[3] - 1e-3,
                                                                          _oa1_coeffs(*P(x))[2] / _oa1_coeffs(*P(x))[5] - 1e-3]}],
                         bounds=[(-7, 7)] * 5, options={"maxiter": 400})
        except Exception:
            continue
        N2c, _, N0c, _, _, _ = _oa1_coeffs(*P(r.x))
        if r.success and N2c > 0 and N0c > 0 and np.max(np.abs(eq(r.x))) < 1e-9 and (best is None or r.fun < best[0]):
            best = (r.fun, np.exp(r.x))
    return None if best is None else best[1]


def design_oa1(f0, q, fz, g_t, spec, hp) -> Stage:
    """tries a descending list of stage gains b (lower b = easier) and returns the first realisable stage."""
    top = min(max(g_t, 0.05), 0.95)
    cands = [top] + [b for b in (0.8, 0.65, 0.5, 0.35, 0.25, 0.15) if b < top - 1e-9]
    err = None
    for b_t in cands:
        try:
            return _design_oa1_b(f0, q, fz, b_t, spec, hp)
        except ValueError as e:
            err = e
    raise ValueError(f"1-op-amp notch: not realisable for Q={q:.2f}, fz/f0={fz/f0:.3f} "
                     f"(resistor spread too large) - use the state-variable option")


def _design_oa1_b(f0, q, fz, b_t, spec, hp) -> Stage:
    """ONE op-amp notch biquad:  H = k (s^2 + wz^2) / (s^2 + s w0/Q + w0^2).
    C1 and C2 meet at node a; R1 in->a, R3 a->gnd, C2 a->out (feedback), C1 a->m (inverting input),
    R2 m->out (feedback), non-inverting input = b*Vin from a divider Rb1/Rb2.
    LPF (wz > w0): Cn  in->m  lowers the HF gain;   HPF (wz < w0): Rn  in->m  lowers the DC gain.
    The zeros lie on the jw axis when N1 = 0, which fixes b; the gain of the stage is then b (DC for LPF, HF for HPF).
    Q limit: R2 ~ 2 Q /(w0 C) so the resistor spread grows ~ Q^2 (practical up to Q ~ 8-10)."""
    w0 = 2 * math.pi * f0
    rzr = (f0 / fz) if hp else (fz / f0)
    sol = _oa1_continuous(q, rzr, b_t, hp)
    if sol is None:
        raise ValueError("no solution")
    R1, R2, R3, C2n, en = sol
    if max(R1, R2, R3) / min(R1, R2, R3) > 400 or not (1 / 25 < C2n < 25) or not (1 / 25 < en < 25):
        raise ValueError("spread")
    gm = (R1 * R2 * R3) ** (1 / 3)
    c1 = _c(gm / (w0 * spec.rz), spec)                   # C1 so that the geometric mean of R1..R3 is about rz
    u = 1 / (w0 * c1)                                    # resistance unit for normalised R = 1
    c2 = _c(C2n * c1, spec)
    # re-solve R1,R2,R3 and e for the rounded C1, C2 (b fixed): unknowns R1,R2,R3,e
    from scipy.optimize import least_squares

    def f(x):
        R1_, R2_, R3_, e_ = np.exp(x)
        N2, N1, N0, D2, D1, D0 = _oa1_coeffs(R1_ * u, R2_ * u, R3_ * u, c1, c2, b_t, (e_ / u if hp else 0.0), (0.0 if hp else e_ * c1))
        return [math.log(abs(D0 / D2) / w0 ** 2), (D1 / D2) * q * 1 / w0 - 1, N1 / D2 / w0,
                (math.log(abs(N0 / N2) * (rzr ** 2) / w0 ** 2) if hp else math.log(abs(N0 / N2) / (rzr ** 2) / w0 ** 2))]
    r = least_squares(f, np.log([R1, R2, R3, en]), xtol=1e-14, ftol=1e-14)
    if max(abs(np.array(f(r.x)))) > 1e-6:
        raise ValueError("no solution for the rounded capacitors")
    R1_, R2_, R3_, e_ = np.exp(r.x)
    ideal = {"R1": R1_ * u, "R2": R2_ * u, "R3": R3_ * u}
    if hp:
        Rn_i = u / e_; ideal["Rn"] = Rn_i
        ideal_cn = None
    else:
        cn_i = e_ * c1
    # round the notch element, then re-solve R1,R2,R3,b for it (b follows from N1 = 0)
    if hp:
        rn = _r(ideal["Rn"], spec); Gn, Cn = 1 / rn, 0.0
    else:
        cn = _c(cn_i, spec); Gn, Cn = 0.0, cn

    def f2(x):
        R1_, R2_, R3_ = np.exp(x[:3]); bb = x[3]
        N2, N1, N0, D2, D1, D0 = _oa1_coeffs(R1_ * u, R2_ * u, R3_ * u, c1, c2, bb, Gn, Cn)
        return [math.log(abs(D0 / D2) / w0 ** 2), (D1 / D2) * q / w0 - 1, N1 / D2 / w0,
                (math.log(abs(N0 / N2) * (rzr ** 2) / w0 ** 2) if hp else math.log(abs(N0 / N2) / (rzr ** 2) / w0 ** 2))]
    r2s = least_squares(f2, np.r_[np.log([R1_, R2_, R3_]), b_t], xtol=1e-14, ftol=1e-14)
    N2c, _, N0c, _, _, _ = _oa1_coeffs(*(np.exp(r2s.x[:3]) * u), c1, c2, r2s.x[3], Gn, Cn)
    if max(abs(np.array(f2(r2s.x)))) > 1e-6 or not 0.02 < r2s.x[3] < 0.99 or N2c <= 0 or N0c <= 0:
        raise ValueError("no solution for the rounded notch element")
    ideal = {"R1": float(np.exp(r2s.x[0]) * u), "R2": float(np.exp(r2s.x[1]) * u), "R3": float(np.exp(r2s.x[2]) * u),
             **({"Rn": ideal["Rn"]} if hp else {})}
    b_t = float(r2s.x[3])
    tgt_w0, tgt_wz = w0, 2 * math.pi * fz
    best = None
    for r1 in _near(ideal["R1"], spec.res_series, 2):
        for r2 in _near(ideal["R2"], spec.res_series, 2):
            for r3 in _near(ideal["R3"], spec.res_series, 2):
                b = _oa1_b_for_null(r1, r2, r3, c1, c2, Gn, Cn)
                if not 0.02 < b < 1.0:
                    continue
                N2, N1, N0, D2, D1, D0 = _oa1_coeffs(r1, r2, r3, c1, c2, b, Gn, Cn)
                if D2 <= 0 or N2 <= 0 or N0 <= 0:
                    continue
                w0a = math.sqrt(D0 / D2); qa = w0a * D2 / D1; wza = math.sqrt(N0 / N2)
                err = max(abs(math.log(w0a / tgt_w0)), abs(math.log(qa / q)), abs(math.log(wza / tgt_wz)),
                          0.3 * abs(math.log(b / b_t)))
                if best is None or err < best[0]:
                    best = (err, r1, r2, r3, b)
    if best is None:
        raise ValueError("1-op-amp notch: no realisable standard-value set (use the state-variable option)")
    _, r1, r2, r3, b = best
    # divider b = Rb2/(Rb1+Rb2) with Rb1+Rb2 about 2 rz
    bd = None
    for rb2 in _near(b * 2 * spec.rz, spec.res_series, 4):
        for rb1 in _near((1 - b) * 2 * spec.rz, spec.res_series, 4):
            bb = rb2 / (rb1 + rb2)
            if bd is None or abs(bb - b) < bd[0]:
                bd = (abs(bb - b), rb1, rb2)
    _, rb1, rb2 = bd
    comps = [Comp("R1", ideal["R1"], r1, "ohm"), Comp("R2", ideal["R2"], r2, "ohm"), Comp("R3", ideal["R3"], r3, "ohm"),
             Comp("C1", c1, c1, "F"), Comp("C2", C2n * c1, c2, "F")]
    nl = [("R", "in", "a", "R1"), ("R", "a", 0, "R3"), ("C", "a", "m", "C1"), ("C", "a", "out", "C2"),
          ("R", "m", "out", "R2"), ("R", "in", "p", "Rb1"), ("R", "p", 0, "Rb2"), ("OA", "out", "p", "m")]
    if hp:
        comps.append(Comp("Rn", ideal["Rn"], rn, "ohm")); nl.append(("R", "in", "m", "Rn"))
    else:
        comps.append(Comp("Cn", cn_i, cn, "F")); nl.append(("C", "in", "m", "Cn"))
    comps += [Comp("Rb1", (1 - b_t) * 2 * spec.rz, rb1, "ohm"), Comp("Rb2", b_t * 2 * spec.rz, rb2, "ohm")]
    st = Stage(f"1-op-amp notch biquad  f0={fl.fmt_si(f0,'Hz')}  Q={q:.3f}  fz={fl.fmt_si(fz,'Hz')}", "OA1", comps, nl, f0, q, 1.0,
               extra={"out_node": "out", "fz": fz, "hp": hp, "spread": max(r1, r2, r3) / min(r1, r2, r3)})
    ft = f0 * (1e-3 if not hp else 1e3)
    st.gain = float(abs(stage_response(st, [ft])[0]))
    return st


# ---- single op-amp bridged twin-T notch (Chebyshev II / elliptic): non-inverting amp, gain K ----------------------
# positions: 1 in-a, 2 a-p, 3 a-out (bootstrap through K), 4 in-b, 5 b-p, 6 b-gnd, 7 p-gnd, 8 p-gnd ; amp: K = 1 + Ra/Rb
_TT_LPN = "RRCCCRCR"
_TT_HPN = "CCRRRCRC"
_TT_NAMES = {False: ["R1", "R2", "C1", "C3", "C4", "R3", "C2", "R4"],
             True: ["C1", "C2", "R1", "R3", "R4", "C3", "R2", "C4"]}
_TT_NODES = [("in", "a"), ("a", "p"), ("a", "out"), ("in", "b"), ("b", "p"), ("b", 0), ("p", 0), ("p", 0)]


def _tt_H(sv, types, vals, K):
    """vectorised transfer function Vout/Vin of the twin-T stage at complex frequencies sv."""
    Y = [(1.0 / v) if t == "R" else sv * v for t, v in zip(types, vals)]
    n = len(sv)
    A = np.zeros((n, 3, 3), complex); r = np.zeros((n, 3), complex)
    A[:, 0, 0] = -(Y[0] + Y[1] + Y[2]); A[:, 0, 2] = Y[1] + K * Y[2]; r[:, 0] = -Y[0]
    A[:, 1, 1] = -(Y[3] + Y[4] + Y[5]); A[:, 1, 2] = Y[4]; r[:, 1] = -Y[3]
    A[:, 2, 0] = Y[1]; A[:, 2, 1] = Y[4]; A[:, 2, 2] = -(Y[1] + Y[4] + Y[6] + Y[7])
    v = np.linalg.solve(A, r[..., None])[..., 0]
    return K * v[:, 2]


def _tt_target(sv, w0, q, wz, k):
    return k * (sv ** 2 + wz ** 2) / (sv ** 2 + sv * w0 / q + w0 ** 2)


_TT_W = 1j * np.logspace(-1.3, 1.3, 40)


def _tt_fit_norm(q, rzr, k):
    """normalised (w0 = 1) LPN solution of minimum spread: returns values for positions 1..8 and K, or None."""
    from scipy.optimize import least_squares
    rng = np.random.default_rng(5)
    tg = _tt_target(_TT_W, 1.0, q, rzr, k); sc = 1 / (np.abs(tg) + 1e-3)
    best = None

    def res(lx, lam):
        v = np.exp(lx[:8]); K = np.exp(lx[8])
        vals = list(v[:7]) + [1.0 / v[7]]                       # lx[7] is the conductance G4
        d = (_tt_H(_TT_W, _TT_LPN, vals, K) - tg) * sc
        out = np.r_[d.real, d.imag]
        return np.r_[out, math.sqrt(lam) * lx[:8]] if lam else out
    lo = [-2.2] * 8 + [math.log(1.05)]; hi = [2.2] * 8 + [math.log(60)]
    for _ in range(14):
        x0 = np.r_[rng.uniform(-1, 1, 8), math.log(rng.uniform(1.5, 6))]
        try:
            r1 = least_squares(res, x0, args=(0.0,), bounds=(lo, hi))
            if np.max(np.abs(r1.fun)) > 1e-6:
                continue
            r2 = least_squares(res, r1.x, args=(2e-3,), bounds=(lo, hi))
            r3 = least_squares(res, r2.x, args=(0.0,), bounds=(lo, hi))
        except Exception:
            continue
        x = r3.x if np.max(np.abs(r3.fun)) < 1e-6 else r1.x
        sp = float(np.sum(x[:8] ** 2))
        if best is None or sp < best[0]:
            best = (sp, x)
    if best is None:
        return None
    v = np.exp(best[1][:8]); K = float(np.exp(best[1][8]))
    return list(v[:7]) + [1.0 / v[7]], K


def design_tt(f0, q, fz, g_t, spec, hp) -> Stage:
    """ONE op-amp bridged twin-T notch with bootstrap (gain K) and shunt C2/R4 (LPF) - its R/C dual for the HPF:
    H = k (s^2 + wz^2)/(s^2 + s w0/Q + w0^2); the extra real pole/zero of the 3rd-order network cancel exactly."""
    from scipy.optimize import least_squares
    w0 = 2 * math.pi * f0; wz = 2 * math.pi * fz
    k = abs(g_t)
    if hp:
        sol = _tt_fit_norm(q, f0 / fz, k * (fz / f0) ** 2)
    else:
        sol = _tt_fit_norm(q, fz / f0, k * (f0 / fz) ** 2)     # k here = HF gain: DC gain = k wz^2/w0^2
    if sol is None:
        raise ValueError(f"twin-T notch: no solution for Q={q:.2f}, fz/f0={fz/f0:.3f}, gain {k:.2f}")
    vn, K = sol
    if hp:   # R/C dual (s -> 1/s) of the normalised LPN solution
        types = list(_TT_HPN); vals = [1.0 / v for v in vn]
    else:
        types = list(_TT_LPN); vals = list(vn)
    ridx = [i for i, t in enumerate(types) if t == "R"]; cidx = [i for i, t in enumerate(types) if t == "C"]
    gm = float(np.exp(np.mean([math.log(vals[i]) for i in ridx])))
    Zr = spec.rz / gm
    ideal = [v * Zr if t == "R" else v / (w0 * Zr) for t, v in zip(types, vals)]
    k_hf = k if hp else k * (f0 / fz) ** 2
    tg = _tt_target(_TT_W * w0, w0, q, wz, k_hf); sc = 1 / (np.abs(tg) + 1e-3)
    rg = spec.rz

    def resid(vs, Kx):
        d = (_tt_H(_TT_W * w0, types, vs, Kx) - tg) * sc
        return np.r_[d.real, d.imag]

    # candidate capacitor sets (neighbouring standard values), ranked by how little the resistors must move
    cand = []
    for ccombo in itertools.product(*[_near(ideal[i], spec.cap_series, 1) for i in cidx]):
        cur = list(ideal)
        for j, i in enumerate(cidx):
            cur[i] = ccombo[j]

        def f(lx, cur=cur):
            vs = list(cur)
            for j, i in enumerate(ridx):
                vs[i] = math.exp(lx[j])
            return resid(vs, math.exp(lx[4]))
        x0 = [math.log(ideal[i]) for i in ridx] + [math.log(K)]
        try:
            r = least_squares(f, x0, bounds=([math.log(1e2)] * 4 + [math.log(1.02)], [math.log(1e8)] * 4 + [math.log(80)]))
        except Exception:
            continue
        if np.max(np.abs(r.fun)) > 1e-3:
            continue
        dist = sum(abs(r.x[j] - math.log(ideal[i])) for j, i in enumerate(ridx))
        cand.append((dist, cur, r.x))
    if not cand:
        raise ValueError("twin-T notch: capacitor rounding leaves no exact solution")
    cand.sort(key=lambda c: c[0])
    best = None
    for dist, cur, x in cand[:6]:
        rr = [math.exp(v) for v in x[:4]]; Kx = math.exp(x[4])
        rf_ideal = (Kx - 1) * rg
        nb = [_near(v, spec.res_series, 1) for v in rr]
        nf = _near(rf_ideal, spec.res_series, 2) if Kx > 1.03 else [0.0]
        for combo in itertools.product(*nb, nf):
            vs = list(cur)
            for j, i in enumerate(ridx):
                vs[i] = combo[j]
            e = float(np.max(np.abs(resid(vs, 1 + combo[4] / rg))))
            if best is None or e < best[0]:
                best = (e, vs, combo[4], rf_ideal)
    _, vs, rf, rf_ideal = best
    names = _TT_NAMES[hp]
    comps = [Comp(names[i], ideal[i] if types[i] == "R" else ideal[i], vs[i], "ohm" if types[i] == "R" else "F") for i in range(8)]
    nl = [(types[i], a, b_, names[i]) for i, (a, b_) in enumerate(_TT_NODES)]
    if rf > 0:
        comps += [Comp("Ra", rf_ideal, rf, "ohm"), Comp("Rb", rg, rg, "ohm")]
        nl += [("R", "m", 0, "Rb"), ("R", "m", "out", "Ra"), ("OA", "out", "p", "m")]
    else:
        nl += [("OA", "out", "p", "out")]
    st = Stage(f"1-op-amp twin-T notch biquad  f0={fl.fmt_si(f0,'Hz')}  Q={q:.3f}  fz={fl.fmt_si(fz,'Hz')}", "TT", comps, nl, f0, q, 1.0,
               extra={"out_node": "out", "fz": fz, "hp": hp, "K": 1 + rf / rg})
    ft = f0 * (1e-3 if not hp else 1e3)
    st.gain = float(np.real(stage_response(st, [ft])[0]))
    return st


def design_rc1(f0, k_t, spec, hp) -> Stage:
    w0 = 2 * math.pi * f0
    K, gc, gnl, minus = _gain_network(k_t, spec)
    c = _c(1 / (w0 * spec.rz), spec)
    r = 1 / (w0 * c); rr = _r(r, spec)
    comps = [Comp("R1", r, rr, "ohm"), Comp("C1", c, c, "F")] + gc
    if not hp:
        nl = [("R", "in", "p", "R1"), ("C", "p", 0, "C1"), ("OA", "out", "p", minus)] + gnl
    else:
        nl = [("C", "in", "p", "C1"), ("R", "p", 0, "R1"), ("OA", "out", "p", minus)] + gnl
    return Stage(f"RC + buffer {'HPF' if hp else 'LPF'} (1st order)  f0={fl.fmt_si(f0,'Hz')}", "RC_HPF" if hp else "RC_LPF",
                 comps, nl, f0, 0.5, K, extra={"K": K})


def design_ladder(spec: Spec, n: int, f_ref: float) -> tuple[Stage, float]:
    g, gl = fl.ladder_g(spec.approx, n, spec.ripple_db)
    parts = fl.ladder_parts(g, f_ref, spec.r_ohm, spec.ladder, spec.response)
    comps, rounded = [], []
    for p in parts:
        v = fl.round_e_series(p.value, spec.lc_series)
        comps.append(Comp(p.name, p.value, v, "F" if p.kind == "C" else "H"))
        rounded.append(fl.Part(p.name, p.kind, p.place, v))
    # g_{n+1}: load resistance factor for a series-first (T) ladder, load conductance factor for shunt-first (pi)
    r_load = spec.r_ohm * gl if spec.ladder.lower() == "t" else spec.r_ohm / gl
    nl = [("V", "src", 0, 1), ("R", "src", "in", spec.r_ohm)]
    node = "in"; cnt = 0
    for p in rounded:
        if p.place == "shunt":
            nl.append((p.kind, node, 0, p.name))
        else:
            cnt += 1; nxt = f"x{cnt}"
            nl.append((p.kind, node, nxt, p.name)); node = nxt
    nl.append(("R", node, 0, r_load))
    st = Stage(f"LC ladder {spec.ladder.upper() if spec.ladder.lower()=='t' else 'π'} {spec.response}  n={n}", "LADDER",
               comps, nl, f_ref, 0.0, 1.0, extra={"out_node": node, "r_src": spec.r_ohm, "r_load": r_load,
                                                   "first": spec.ladder.lower()})
    return st, r_load


# ---- passive LC ladders with finite transmission zeros (Chebyshev II / elliptic, odd order) ------------------------
def _zl_actual(arms, response, R, w):
    """prototype arms (R = 1, w = 1) -> arms in actual units: ('shC',C) ('shL',L) ('serL',L) ('serC',C)
    ('serpar',L,C) (parallel L-C in a series arm) ('shser',L,C) (series L-C in a shunt arm)."""
    out = []
    for a in arms:
        t = a[0]
        if response == LPF:
            if t == "shC": out.append(("shC", a[1] / (R * w)))
            elif t == "serL": out.append(("serL", a[1] * R / w))
            elif t == "serLC": out.append(("serpar", a[1] * R / w, a[2] / (R * w)))
            else: out.append(("shser", a[1] * R / w, a[2] / (R * w)))
        else:                                        # s -> 1/s : C <-> L with inverted values
            if t == "shC": out.append(("shL", R / (a[1] * w)))
            elif t == "serL": out.append(("serC", 1 / (a[1] * R * w)))
            elif t == "serLC": out.append(("serpar", R / (a[2] * w), 1 / (a[1] * R * w)))
            else: out.append(("shser", R / (a[2] * w), 1 / (a[1] * R * w)))
    return out


def _zl_response(arms, f, R, RL=None):
    """S21 of a doubly terminated ladder. arms: ('shC',C) ('shL',L) ('serL',L) ('serC',C) ('serpar',L,C) ('shser',L,C)
    ('shpar',L,C) (parallel L-C in a shunt arm) ('serser',L,C) (series L-C in a series arm)."""
    RL = R if RL is None else RL
    s = 2j * math.pi * np.atleast_1d(np.asarray(f, float))
    A = np.ones_like(s); B = np.zeros_like(s); C = np.zeros_like(s); D = np.ones_like(s)
    for a in arms:
        t = a[0]
        if t in ("shC", "shL"): Y = s * a[1] if t == "shC" else 1 / (s * a[1]); A, C = A + B * Y, C + D * Y
        elif t in ("serL", "serC"):
            Z = s * a[1] if t == "serL" else 1 / (s * a[1]); B, D = A * Z + B, C * Z + D
        elif t == "serpar":
            Z = 1 / (1 / (s * a[1]) + s * a[2]); B, D = A * Z + B, C * Z + D
        elif t == "serser":
            Z = s * a[1] + 1 / (s * a[2]); B, D = A * Z + B, C * Z + D
        elif t == "shpar":
            Y = 1 / (s * a[1]) + s * a[2]; A, C = A + B * Y, C + D * Y
        elif t == "serpar2":                      # two parallel L-C blocks in series (one series arm)
            Z = 1 / (1 / (s * a[1]) + s * a[2]) + 1 / (1 / (s * a[3]) + s * a[4]); B, D = A * Z + B, C * Z + D
        elif t == "shser2":                       # two series L-C branches in parallel (one shunt arm)
            Y = 1 / (s * a[1] + 1 / (s * a[2])) + 1 / (s * a[3] + 1 / (s * a[4])); A, C = A + B * Y, C + D * Y
        else:
            Y = 1 / (s * a[1] + 1 / (s * a[2])); A, C = A + B * Y, C + D * Y
    v = RL / (A * RL + B + C * R * RL + D * R)
    return 2 * v * math.sqrt(R / RL)


def design_ladder_zero(spec: Spec, n: int, f_ref: float) -> tuple[Stage, float]:
    import zladder as zl
    R = spec.r_ohm; w = 2 * math.pi * f_ref
    rs = rs_of(spec)
    proto = zl.synth(spec.approx, n, spec.ripple_db, rs, spec.ladder)
    arms = _zl_actual(proto, spec.response, R, w)
    # element list: (arm index, kind letter, ideal value)
    elems = []
    for k, a in enumerate(arms, start=1):
        t = a[0]
        if t == "shC": elems.append([(f"C{k}", "C", a[1])])
        elif t == "shL": elems.append([(f"L{k}", "L", a[1])])
        elif t == "serL": elems.append([(f"L{k}", "L", a[1])])
        elif t == "serC": elems.append([(f"C{k}", "C", a[1])])
        else: elems.append([(f"L{k}", "L", a[1]), (f"C{k}", "C", a[2])])
    flat = [e for grp in elems for e in grp]
    ideal = [e[2] for e in flat]
    vals = [fl.round_e_series(v, spec.lc_series) for v in ideal]
    fg = f_ref * np.logspace(-1.3, 1.2, 260)
    tgt = 20 * np.log10(np.abs(ideal_response(spec, n, f_ref, fg, 1.0)) + 1e-12)
    clip = -(rs + 10.0)

    def build(vv):
        out = []; i = 0
        for a in arms:
            if a[0] in ("serpar", "shser"): out.append((a[0], vv[i], vv[i + 1])); i += 2
            else: out.append((a[0], vv[i])); i += 1
        return out

    def err(vv):
        h = _zl_response(build(vv), fg, R)
        return float(np.max(np.abs(np.maximum(20 * np.log10(np.abs(h) + 1e-12), clip) - np.maximum(tgt, clip))))
    cur = err(vals)
    for _ in range(10):
        improved = False
        for i in range(len(vals)):                              # single-element moves
            for cand in _near(vals[i], spec.lc_series, 3):
                if cand == vals[i]: continue
                trial = list(vals); trial[i] = cand
                e = err(trial)
                if e < cur - 1e-9: cur, vals, improved = e, trial, True
        for i in range(len(vals) - 1):                          # moves of neighbouring pairs (L/C of a resonator, ...)
            for ca in _near(vals[i], spec.lc_series, 2):
                for cb in _near(vals[i + 1], spec.lc_series, 2):
                    if ca == vals[i] and cb == vals[i + 1]: continue
                    trial = list(vals); trial[i] = ca; trial[i + 1] = cb
                    e = err(trial)
                    if e < cur - 1e-9: cur, vals, improved = e, trial, True
        if not improved: break
    comps = [Comp(nm, iv, v, "F" if kd == "C" else "H") for (nm, kd, iv), v in zip(flat, vals)]
    nl = [("V", "src", 0, 1), ("R", "src", "in", R)]
    node = "in"; cnt = 0; layout = []; i = 0
    for k, a in enumerate(arms, start=1):
        t = a[0]
        if t in ("shC", "shL"):
            nl.append(("C" if t == "shC" else "L", node, 0, flat[i][0])); layout.append(("sh", (flat[i][0],))); i += 1
        elif t in ("serL", "serC"):
            cnt += 1; nxt = f"x{cnt}"; nl.append(("L" if t == "serL" else "C", node, nxt, flat[i][0]))
            layout.append(("ser", (flat[i][0],))); node = nxt; i += 1
        elif t == "serpar":
            cnt += 1; nxt = f"x{cnt}"; nl += [("L", node, nxt, flat[i][0]), ("C", node, nxt, flat[i + 1][0])]
            layout.append(("serpar", (flat[i][0], flat[i + 1][0]))); node = nxt; i += 2
        else:
            mid = f"m{k}"; nl += [("L", node, mid, flat[i][0]), ("C", mid, 0, flat[i + 1][0])]
            layout.append(("shser", (flat[i][0], flat[i + 1][0]))); i += 2
    nl.append(("R", node, 0, R))
    st = Stage(f"LC ladder {'T' if spec.ladder.lower()=='t' else 'π'} {spec.response} with transmission zeros  n={n}", "LADDER",
               comps, nl, f_ref, 0.0, 1.0, extra={"out_node": node, "r_src": R, "r_load": R, "first": spec.ladder.lower(),
                                                   "layout": layout, "ladder_err_db": cur})
    return st, R


# ---- passive band-pass / band-stop ladders (all-pole: Butterworth / Chebyshev / Bessel) ------------------------------
def _split_zero_arm(L, C, w0, bpf=True, B=1.0):
    """LP arm (L||C in a series arm, or series L-C in a shunt arm; actual values, cutoff at the bandwidth B) -> two Foster blocks
    K s/(s^2+x) with x1 < w0^2 < x2, x1 x2 = w0^4.  Returns ((a1, x1), (a2, x2)), the partial-fraction weights a_i."""
    q = 2 * w0 * w0 + (1 / (L * C) if bpf else L * C * B ** 4)
    d = math.sqrt(q * q - 4 * w0 ** 4)
    x1, x2 = (q - d) / 2, (q + d) / 2
    a1 = (w0 * w0 - x1) / (x2 - x1); a2 = (w0 * w0 - x2) / (x1 - x2)
    return (a1, x1), (a2, x2)


def design_ladder_bp_zero(spec: Spec, n: int, f_ref: float) -> tuple[Stage, float]:
    """passive Chebyshev II / elliptic BPF: odd-order LP ladder with finite zeros -> BPF.  Every LP resonator arm becomes TWO
    resonators (Foster form), so one transmission zero gives a zero pair below and above the band."""
    import zladder as zl
    R = spec.r_ohm; B = 2 * math.pi * f_ref; w0 = 2 * math.pi * fc_of(spec)
    rs = rs_of(spec)
    proto = zl.synth(spec.approx, n, spec.ripple_db, rs, spec.ladder)
    lp = _zl_actual(proto, LPF, R, B)
    arms = []                                            # kinds: shpar serser serpar2 shser2 (BPF);  shser serpar serpar2 shser2 (BSF)
    bpf = spec.response == BPF
    for a in lp:
        t = a[0]
        if t == "shC":
            c = a[1]
            if bpf: arms.append(("shpar", 1 / (w0 * w0 * c), c))
            else:
                l = 1 / (B * B * c); arms.append(("shser", l, 1 / (w0 * w0 * l)))
        elif t == "serL":
            l = a[1]
            if bpf: arms.append(("serser", l, 1 / (w0 * w0 * l)))
            else:
                c = 1 / (B * B * l); arms.append(("serpar", 1 / (w0 * w0 * c), c))
        elif t == "serpar":                              # BPF: Z = (1/C) sum a_i s/(s^2+x_i);  BSF: Z = L B^2 sum a_i s/(s^2+x_i)
            (a1, x1), (a2, x2) = _split_zero_arm(a[1], a[2], w0, bpf, B)
            v = []
            for ai, xi in ((a1, x1), (a2, x2)):
                K = ai / a[2] if bpf else ai * a[1] * B * B
                v += [K / xi, 1 / K]                                   # L_p = K/x, C_p = 1/K
            arms.append(("serpar2", *v))
        else:                                            # BPF: Y = (1/L) sum a_i s/(s^2+x_i);  BSF: Y = C B^2 sum a_i s/(s^2+x_i)
            (a1, x1), (a2, x2) = _split_zero_arm(a[1], a[2], w0, bpf, B)
            v = []
            for ai, xi in ((a1, x1), (a2, x2)):
                K = ai / a[1] if bpf else ai * a[2] * B * B
                v += [1 / K, K / xi]                                   # L_s = 1/K, C_s = K/x
            arms.append(("shser2", *v))
    flat = []
    for k, a in enumerate(arms, start=1):
        if a[0] in ("shpar", "serser", "shser", "serpar"): flat += [(f"L{k}", "L", a[1]), (f"C{k}", "C", a[2])]
        else: flat += [(f"L{k}a", "L", a[1]), (f"C{k}a", "C", a[2]), (f"L{k}b", "L", a[3]), (f"C{k}b", "C", a[4])]
    ideal = [e[2] for e in flat]
    vals = [fl.round_e_series(v, spec.lc_series) for v in ideal]
    beta = (spec.f2 - spec.f0) / fc_of(spec)
    om = beta * np.sinh(np.linspace(-math.asinh(14 / beta), math.asinh(14 / beta), 400))
    fg = fc_of(spec) * (om + np.sqrt(om * om + 4)) / 2
    tgt = 20 * np.log10(np.abs(ideal_response(spec, n, f_ref, fg, 1.0)) + 1e-12)
    clip = -rs                                    # target: follow the ideal down to the specified stop-band attenuation

    def build(vv):
        out = []; i = 0
        for a in arms:
            m = 2 if a[0] in ("shpar", "serser", "shser", "serpar") else 4
            out.append((a[0], *vv[i:i + m])); i += m
        return out

    def err(vv):
        h = _zl_response(build(vv), fg, R)
        return float(np.max(np.abs(np.maximum(20 * np.log10(np.abs(h) + 1e-12), clip) - np.maximum(tgt, clip))))
    cur = err(vals)
    for _ in range(12):
        improved = False
        for i in range(len(vals)):
            for cand in _near(vals[i], spec.lc_series, 3):
                if cand == vals[i]: continue
                trial = list(vals); trial[i] = cand
                e = err(trial)
                if e < cur - 1e-9: cur, vals, improved = e, trial, True
        for i in range(len(vals) - 1):
            for ca in _near(vals[i], spec.lc_series, 2):
                for cb in _near(vals[i + 1], spec.lc_series, 2):
                    if ca == vals[i] and cb == vals[i + 1]: continue
                    trial = list(vals); trial[i] = ca; trial[i + 1] = cb
                    e = err(trial)
                    if e < cur - 1e-9: cur, vals, improved = e, trial, True
        if not improved: break
    comps = [Comp(nm, iv, v, "F" if kd == "C" else "H") for (nm, kd, iv), v in zip(flat, vals)]
    nl = [("V", "src", 0, 1), ("R", "src", "in", R)]
    node = "in"; cnt = 0; layout = []; i = 0
    for k, a in enumerate(arms, start=1):
        t = a[0]
        if t in ("shpar", "serser", "shser", "serpar"):
            ln, cn = flat[i][0], flat[i + 1][0]; i += 2
            if t == "shpar":
                nl += [("L", node, 0, ln), ("C", node, 0, cn)]; layout.append(("shpar", (ln, cn)))
            elif t == "shser":
                mid = f"m{k}"; nl += [("L", node, mid, ln), ("C", mid, 0, cn)]; layout.append(("shser", (ln, cn)))
            elif t == "serpar":
                cnt += 1; nxt = f"x{cnt}"; nl += [("L", node, nxt, ln), ("C", node, nxt, cn)]; layout.append(("serpar", (ln, cn))); node = nxt
            else:
                cnt += 1; nxt = f"x{cnt}"; mid = f"m{k}"
                nl += [("L", node, mid, ln), ("C", mid, nxt, cn)]; layout.append(("serser", (ln, cn))); node = nxt
        elif t == "serpar2":
            names = [flat[i + j][0] for j in range(4)]; i += 4
            cnt += 1; mid = f"x{cnt}"; cnt += 1; nxt = f"x{cnt}"
            nl += [("L", node, mid, names[0]), ("C", node, mid, names[1]), ("L", mid, nxt, names[2]), ("C", mid, nxt, names[3])]
            layout.append(("serpar", (names[0], names[1]))); layout.append(("serpar", (names[2], names[3]))); node = nxt
        else:
            names = [flat[i + j][0] for j in range(4)]; i += 4
            m1, m2 = f"m{k}a", f"m{k}b"
            nl += [("L", node, m1, names[0]), ("C", m1, 0, names[1]), ("L", node, m2, names[2]), ("C", m2, 0, names[3])]
            layout.append(("shser2", tuple(names)))
    nl.append(("R", node, 0, R))
    st = Stage(f"LC ladder {'π' if spec.ladder.lower() != 't' else 'T'} {spec.response} with transmission zeros  n={n} ({2*n} poles)", "LADDER", comps, nl,
               f_ref, 0.0, 1.0, extra={"out_node": node, "r_src": R, "r_load": R, "first": spec.ladder.lower(),
                                       "layout": layout, "ladder_err_db": cur, "clip_db": -rs})
    return st, R


def design_ladder_bp(spec: Spec, n: int, f_ref: float) -> tuple[Stage, float]:
    """LP prototype ladder -> BPF / BSF by the s -> (s^2+w0^2)/(B s) (or inverse) mapping; f_ref = prototype bandwidth [Hz]."""
    if spec.approx in fl.ZERO_APPROX: return design_ladder_bp_zero(spec, n, f_ref)
    g, gl = fl.ladder_g(spec.approx, n, spec.ripple_db)
    R = spec.r_ohm; B = 2 * math.pi * f_ref; w0 = 2 * math.pi * fc_of(spec)
    pi = spec.ladder.lower() != "t"
    r_load = R * gl if not pi else R / gl
    bpf = spec.response == BPF
    arms = []
    for k, gk in enumerate(g, start=1):
        shunt = (k % 2 == 1) if pi else (k % 2 == 0)
        if bpf:
            if shunt:
                c = gk / (R * B); arms.append(("shpar", 1 / (w0 * w0 * c), c))
            else:
                l = gk * R / B; arms.append(("serser", l, 1 / (w0 * w0 * l)))
        else:
            if shunt:
                l = R / (gk * B); arms.append(("shser", l, 1 / (w0 * w0 * l)))
            else:
                c = 1 / (R * gk * B); arms.append(("serpar", 1 / (w0 * w0 * c), c))
    flat = []
    for k, a in enumerate(arms, start=1):
        flat += [(f"L{k}", "L", a[1]), (f"C{k}", "C", a[2])]
    ideal = [e[2] for e in flat]
    vals = [fl.round_e_series(v, spec.lc_series) for v in ideal]
    # frequency grid for the tuning metric: dense around the band, down to -50 dB
    beta = (spec.f2 - spec.f0) / fc_of(spec)
    om = beta * np.sinh(np.linspace(-math.asinh(12 / beta), math.asinh(12 / beta), 320))
    fg = fc_of(spec) * (om + np.sqrt(om * om + 4)) / 2
    tgt = 20 * np.log10(np.abs(ideal_response(spec, n, f_ref, fg, 1.0)) + 1e-12)
    clip = -40.0 if spec.response == BPF else -30.0

    def build(vv):
        return [(a[0], vv[2 * i], vv[2 * i + 1]) for i, a in enumerate(arms)]

    def err(vv):
        h = _zl_response(build(vv), fg, R, r_load)
        return float(np.max(np.abs(np.maximum(20 * np.log10(np.abs(h) + 1e-12), clip) - np.maximum(tgt, clip))))
    cur = err(vals)
    for _ in range(12):
        improved = False
        for i in range(len(vals)):
            for cand in _near(vals[i], spec.lc_series, 3):
                if cand == vals[i]: continue
                trial = list(vals); trial[i] = cand
                e = err(trial)
                if e < cur - 1e-9: cur, vals, improved = e, trial, True
        for i in range(len(vals) - 1):                          # neighbouring pairs (L/C of one resonator, resonator/next)
            for ca in _near(vals[i], spec.lc_series, 2):
                for cb in _near(vals[i + 1], spec.lc_series, 2):
                    if ca == vals[i] and cb == vals[i + 1]: continue
                    trial = list(vals); trial[i] = ca; trial[i + 1] = cb
                    e = err(trial)
                    if e < cur - 1e-9: cur, vals, improved = e, trial, True
        if not improved: break
    comps = [Comp(nm, iv, v, "F" if kd == "C" else "H") for (nm, kd, iv), v in zip(flat, vals)]
    nl = [("V", "src", 0, 1), ("R", "src", "in", R)]
    node = "in"; cnt = 0; layout = []
    for k, a in enumerate(arms, start=1):
        ln, cn = f"L{k}", f"C{k}"
        if a[0] == "shpar":
            nl += [("L", node, 0, ln), ("C", node, 0, cn)]; layout.append(("shpar", (ln, cn)))
        elif a[0] == "shser":
            mid = f"m{k}"; nl += [("L", node, mid, ln), ("C", mid, 0, cn)]; layout.append(("shser", (ln, cn)))
        elif a[0] == "serser":
            cnt += 1; nxt = f"x{cnt}"; mid = f"m{k}"
            nl += [("L", node, mid, ln), ("C", mid, nxt, cn)]; layout.append(("serser", (ln, cn))); node = nxt
        else:
            cnt += 1; nxt = f"x{cnt}"
            nl += [("L", node, nxt, ln), ("C", node, nxt, cn)]; layout.append(("serpar", (ln, cn))); node = nxt
    nl.append(("R", node, 0, r_load))
    st = Stage(f"LC ladder {'π' if pi else 'T'} {spec.response}  n={n}", "LADDER", comps, nl, f_ref, 0.0, 1.0,
               extra={"out_node": node, "r_src": R, "r_load": r_load, "first": spec.ladder.lower(),
                      "layout": layout, "ladder_err_db": cur})
    return st, r_load


# ============================================================================ top level
def design(spec: Spec) -> Design:
    if spec.implementation in ("digital", "fir"):
        import digital
        return digital.design_fir(spec) if spec.implementation == "fir" else digital.design(spec)
    if _bp(spec):
        return _design_bp(spec)
    n = spec.order if spec.order else min_order(spec)
    bumped = False
    if spec.implementation == "passive" and spec.approx in fl.ZERO_APPROX and n % 2 == 0:
        if spec.order:
            raise ValueError("passive Chebyshev II / elliptic ladders need an ODD order (finite zeros at both ends cannot be "
                             "built as a plain LC ladder with even order): choose n = %d or %d" % (max(3, n - 1), n + 1))
        n += 1; bumped = True
    f_ref, f3 = reference_freq(spec, n)
    notes = []
    if spec.approx == "chebyshev":
        notes.append(f"Chebyshev: f0 = ripple edge ({spec.ripple_db} dB); -3 dB at {fl.fmt_si(f3,'Hz')}")
    rs, f_stop = 0.0, None
    if spec.approx in fl.ZERO_APPROX:
        rs = rs_of(spec)
        e = fl.proto_edges(spec.approx, n, spec.ripple_db, rs)
        xs = e["xs"]
        f_stop = f_ref * xs if not _hp(spec) else f_ref / xs
        if spec.approx == "chebyshev2":
            notes.append(f"Chebyshev II: F = stop-band edge (attenuation >= {rs:g} dB); -3 dB at {fl.fmt_si(f3,'Hz')}")
        else:
            notes.append(f"Elliptic: F = pass-band edge (ripple {spec.ripple_db:g} dB); stop-band edge {fl.fmt_si(f_stop,'Hz')} "
                         f"(attenuation >= {rs:g} dB); -3 dB at {fl.fmt_si(f3,'Hz')}")
        if spec.implementation == "active":
            if spec.notch_impl == "TT":
                notes.append("finite zeros need notch biquads: ONE op-amp per stage, bridged twin-T with bootstrap (gain K per stage, any gain >= ~1)")
            elif spec.notch_impl == "OA1":
                notes.append("finite zeros need notch biquads: ONE op-amp per stage (stage gain <= 0.95, practical Q up to ~8-10)")
            else:
                notes.append("finite zeros need notch biquads: state-variable (KHN) + summing amplifier, 4 op-amps per stage")
    if spec.implementation == "passive" and spec.approx in fl.ZERO_APPROX:
        if bumped:
            notes.append(f"order raised to the next odd value n = {n} (passive ladders with finite zeros need odd order)")
        st, rl = design_ladder_zero(spec, n, f_ref)
        notes.append("zero frequencies are realised by L||C resonators in the series arms (pi) / series L-C in the shunt arms (T); "
                     f"E-series values were tuned for best match to the ideal (max error {st.extra['ladder_err_db']:.2f} dB, "
                     "stop-band notches are sensitive to L/C tolerance)")
        return Design(spec, n, f_ref, f3, [st], 1.0, 1, notes, rl)
    if spec.implementation == "passive":
        st, rl = design_ladder(spec, n, f_ref)
        if abs(rl / spec.r_ohm - 1) > 1e-6:
            notes.append(f"even-order Chebyshev needs a load of {rl:.1f} Ω (source {spec.r_ohm:g} Ω)")
        return Design(spec, n, f_ref, f3, [st], 1.0, 1, notes, rl)
    secs = fl.sections(spec.approx, n, spec.ripple_db, rs)
    hp = _hp(spec)
    G = 10 ** (spec.gain_db / 20)
    m = len(secs)
    gk = G ** (1 / m)
    if spec.topology == "SK" and gk < 1 - 1e-9 and spec.approx not in fl.ZERO_APPROX:
        raise ValueError("Sallen-Key stages need total gain >= 0 dB (use MFB for attenuation)")
    stages = []
    for i, s in enumerate(secs, start=1):
        f0s = f_ref * s.f if not hp else f_ref / s.f
        if s.order == 1:
            stg = design_rc1(f0s, gk, spec, hp)
        elif spec.approx in fl.ZERO_APPROX:
            fzs = f_ref * s.fz if not hp else f_ref / s.fz
            if spec.notch_impl == "TT":
                stg = design_tt(f0s, s.q, fzs, gk, spec, hp)
            elif spec.notch_impl == "OA1":
                stg = design_oa1(f0s, s.q, fzs, gk, spec, hp)
            else:
                stg = design_sv(f0s, s.q, fzs, gk, spec, hp)
        elif spec.topology == "SK":
            stg = (design_sk_hpf if hp else design_sk_lpf)(f0s, s.q, gk, spec)
        elif spec.topology == "SV3":
            stg = design_sv3(f0s, s.q, gk, spec, hp)
        elif spec.topology == "TIA":
            stg = (design_tia_hpf if hp else design_tia_lpf)(f0s, s.q, gk, spec)
        else:
            stg = (design_mfb_hpf if hp else design_mfb_lpf)(f0s, s.q, gk, spec)
        stg.title = f"Stage {i}: " + stg.title
        stages.append(stg)
    gain_act = float(np.prod([s.gain for s in stages]))
    pol = -1 if gain_act < 0 else 1
    if spec.notch_impl == "OA1" and spec.approx in fl.ZERO_APPROX and abs(20 * math.log10(abs(gain_act)) - spec.gain_db) > 0.1:
        notes.append(f"1-op-amp notch stages cannot amplify: overall pass-band gain is {20*math.log10(abs(gain_act)):+.2f} dB "
                     f"(requested {spec.gain_db:+.2f} dB) - add a gain stage if needed")
    if pol < 0: notes.append("overall polarity is inverting (odd number of MFB stages)")
    return Design(spec, n, f_ref, f3, stages, abs(gain_act), pol, notes, rs_db=rs, f_stop=f_stop)


def bp_stage_poles(spec: Spec, n: int, f_ref: float):
    """(f0, Q) of the biquads of the LP -> BP / BS transformed prototype (poles only), sorted by Q."""
    z, p, _ = fl._prototype(spec.approx, n, spec.ripple_db, rs_of(spec))
    B = 2 * math.pi * f_ref; w0 = 2 * math.pi * fc_of(spec)
    out = []
    for x in np.asarray(p):
        if x.imag < -1e-9: continue
        if spec.response == BPF: b = x * B                  # s^2 - (p B) s + w0^2 = 0
        else: b = B / x                                     # s^2 - (B/p) s + w0^2 = 0
        if abs(x.imag) < 1e-9:
            out.append((w0 / 2 / math.pi, w0 / (-b.real)))
        else:
            d = np.sqrt(complex(b * b - 4 * w0 * w0))
            for s_ in ((b + d) / 2, (b - d) / 2):
                out.append((abs(s_) / 2 / math.pi, abs(s_) / (-2 * s_.real)))
    return sorted(out, key=lambda a: (a[1], a[0]))


def _design_bp_active(spec: Spec, n, f_ref, f3) -> Design:
    fc = fc_of(spec)
    st_list = bp_stage_poles(spec, n, f_ref)
    m = len(st_list)
    G = 10 ** (spec.gain_db / 20); gk = G ** (1 / m)
    stages, notes = [], []
    gs = [gk] * m; short = False
    if spec.response == BPF:                         # MFB needs H0 < 2 Q^2: low-Q stages get less gain, the others more
        shp = [1 / math.sqrt(1 + (q * (fc / f0s - f0s / fc)) ** 2) for f0s, q in st_list]
        caps = [1.6 * q * q * s_ for (f0s, q), s_ in zip(st_list, shp)]
        fixed = set()
        for _ in range(m + 1):
            free = [i for i in range(m) if i not in fixed]
            if not free: break
            rem = G / float(np.prod([gs[i] for i in fixed])) if fixed else G
            for i in free: gs[i] = rem ** (1 / len(free))
            new_f = [i for i in free if gs[i] > caps[i]]
            if not new_f: break
            for i in new_f: gs[i] = caps[i]; fixed.add(i)
        short = abs(float(np.prod(gs)) / G - 1) > 1e-3
    for i, (f0s, q) in enumerate(st_list, start=1):
        if spec.response == BPF:
            shape = 1 / math.sqrt(1 + (q * (fc / f0s - f0s / fc)) ** 2)            # |H(fc)| / H(f0s) of a unit-peak biquad
            stg = design_mfb_bp(f0s, q, gs[i - 1] / shape, spec)
            h = stage_response(stg, [fc])[0]
            stg.gain = -abs(h)
        else:
            hp = f0s > fc * (1 + 1e-9)
            d_t = gk * (f0s / fc) ** 2 if hp else gk
            stg = design_sv(f0s, q, fc, d_t, spec, hp, wz_weight=4.0)
            stg.gain = float(abs(stage_response(stg, [fc * 1e-3])[0]))
        stg.title = f"Stage {i}: " + stg.title
        stages.append(stg)
    _tune_bp_active(spec, n, f_ref, stages, float(np.prod(gs)))
    for s_ in stages:
        s_.gain = (-abs(stage_response(s_, [fc])[0]) if spec.response == BPF else float(abs(stage_response(s_, [fc * 1e-3])[0])))
    gain_act = float(np.prod([s.gain for s in stages]))
    pol = -1 if gain_act < 0 else 1
    notes = [f"{spec.response}: F1 = {fl.fmt_si(spec.f0,'Hz')}, F2 = {fl.fmt_si(spec.f2,'Hz')}, centre {fl.fmt_si(fc,'Hz')}, "
             f"bandwidth {fl.fmt_si(spec.f2-spec.f0,'Hz')} (Q = {fc/(spec.f2-spec.f0):.2f}); LP prototype order {n} -> {m} biquad stages, {2*n} poles"]
    notes.append("each biquad is an MFB band-pass (1 op-amp, inverting)" if spec.response == BPF else
                 "each biquad is a state-variable notch (4 op-amps) with its zeros at the centre frequency")
    if short:
        notes.append(f"MFB band-pass stages cannot provide the requested gain with these low-Q stages: overall gain is "
                     f"{20*math.log10(abs(gain_act)):+.2f} dB (requested {spec.gain_db:+.2f} dB) - add a gain stage, or use a narrower band")
    if pol < 0: notes.append("overall polarity is inverting (odd number of MFB stages)")
    notes.append("resistor values were fine-tuned among neighbouring standard values against the ideal response")
    return Design(spec, n, f_ref, f3, stages, abs(gain_act), pol, notes)


def _tune_bp_active(spec, n, f_ref, stages, G):
    """coordinate search over the resistors of every stage: minimise the max dB error of the cascade vs the ideal response."""
    fc = fc_of(spec); beta = (spec.f2 - spec.f0) / fc
    om = beta * np.sinh(np.linspace(-math.asinh(8 / beta), math.asinh(8 / beta), 240))
    fg = fc * (om + np.sqrt(om * om + 4)) / 2
    tg = 20 * np.log10(np.abs(ideal_response(spec, n, f_ref, fg, G, rel_dc=True)) + 1e-12)
    lvl = 20 * math.log10(G); depth = 40 if spec.response == BPF else 30
    clip = lvl - depth
    tgc = np.maximum(tg, clip)
    names = {"MFB_BP": ("R1", "R2", "R3"), "SV": ("R4", "R5", "Ra", "R6", "R7")}
    resp = [np.abs(stage_response(s, fg)) for s in stages]

    def score(d_): return float(np.sqrt(np.mean(d_ ** 2)) + 0.3 * np.max(d_))
    def total(rr): return score(np.abs(np.maximum(20 * np.log10(np.prod(rr, axis=0) + 1e-12), clip) - tgc))
    cur = total(resp)
    for _ in range(6):
        improved = False
        for si, s in enumerate(stages):
            others = np.prod([r for j, r in enumerate(resp) if j != si], axis=0) if len(stages) > 1 else 1.0
            for nm in names.get(s.kind, ()):
                c = s.comp(nm); v0 = c.value
                best = (cur, v0, resp[si])
                for cand in _near(v0, spec.res_series, 2):
                    if cand == v0: continue
                    c.value = cand
                    try: r = np.abs(stage_response(s, fg))
                    except Exception: continue
                    e = score(np.abs(np.maximum(20 * np.log10(others * r + 1e-12), clip) - tgc))
                    if e < best[0] - 1e-9: best = (e, cand, r)
                c.value = best[1]
                if best[1] != v0: cur = best[0]; resp[si] = best[2]; improved = True
        if not improved: break
    return cur


def _design_bp(spec: Spec) -> Design:
    if spec.f2 <= spec.f0 or spec.f0 <= 0:
        raise ValueError("band edges: need 0 < F1 < F2")
    if spec.approx in fl.ZERO_APPROX and spec.implementation != "passive":
        raise ValueError("Chebyshev II / elliptic band-pass / band-stop is available as PASSIVE LC only (active versions: not yet)")
    n = spec.order if spec.order else min_order(spec)
    bumped = False
    if spec.approx in fl.ZERO_APPROX and n % 2 == 0:
        if spec.order:
            raise ValueError("passive Chebyshev II / elliptic ladders need an ODD prototype order: choose n = %d or %d" % (max(3, n - 1), n + 1))
        n += 1; bumped = True
    f_ref, f3 = reference_freq(spec, n)
    if spec.implementation != "passive":
        return _design_bp_active(spec, n, f_ref, f3)
    fc = fc_of(spec)
    notes = [f"{spec.response}: F1 = {fl.fmt_si(spec.f0,'Hz')}, F2 = {fl.fmt_si(spec.f2,'Hz')}, centre {fl.fmt_si(fc,'Hz')} "
             f"(geometric), bandwidth {fl.fmt_si(spec.f2-spec.f0,'Hz')} (Q = {fc/(spec.f2-spec.f0):.2f}); "
             f"LP prototype order {n} -> {2*n} poles"]
    if spec.approx == "chebyshev":
        notes.append(f"Chebyshev: F1/F2 are the edges of the {spec.ripple_db} dB ripple band")
    if bumped: notes.append(f"prototype order raised to the next odd value n = {n} (passive ladders with finite zeros need odd order)")
    if spec.approx in fl.ZERO_APPROX:
        rs = rs_of(spec)
        if spec.approx == "elliptic":
            notes.append(f"Elliptic: F1/F2 are the edges of the {spec.ripple_db:g} dB ripple band; attenuation >= {rs:g} dB beyond the stop-band edges")
        elif spec.order:
            notes.append(f"Chebyshev II (manual order): F1/F2 are the edges where the attenuation reaches {rs:g} dB (stop band outside them)")
        else:
            notes.append(f"Chebyshev II: F1/F2 = pass-band edges ({spec.a0_db:g} dB), Fs1/Fs2 = stop-band edges (attenuation >= {rs:g} dB)")
        notes.append("each finite zero of the low-pass prototype becomes a PAIR of zeros (below and above the band): every resonator arm "
                     "is realised as two L||C (series arm) / two series L-C (shunt arm) resonators; the notches are sensitive to L/C tolerance")
    st, rl = design_ladder_bp(spec, n, f_ref)
    if abs(rl / spec.r_ohm - 1) > 1e-6:
        notes.append(f"even-order Chebyshev needs a load of {rl:.1f} Ω (source {spec.r_ohm:g} Ω)")
    notes.append(f"L/C values were tuned among neighbouring {spec.lc_series} values (max error vs ideal {st.extra['ladder_err_db']:.2f} dB, "
                 f"clipped at {st.extra.get('clip_db', -40 if spec.response == BPF else -30)} dB); resonators are sensitive to tolerance - use E96 for narrow bands")
    return Design(spec, n, f_ref, f3, [st], 1.0, 1, notes, rl)


# ============================================================================ responses / verification
def stage_netlist(stage: Stage):
    """netlist with component names resolved to their CURRENT values (so edited values take effect)."""
    vals = {c.name: c.value for c in stage.comps}
    out = []
    for e in stage.netlist:
        if e[0] in ("R", "C", "L") and isinstance(e[3], str):
            e = (e[0], e[1], e[2], vals[e[3]])
        out.append(e)
    return out


def step_comp(d: Design, stage: Stage, comp: Comp, direction: int) -> float:
    if d.digital is not None:
        import digital
        return digital.step_value(d, comp, direction)
    """next standard value above (+1) / below (-1) the current value, in the series that fits the part."""
    sp = d.spec
    series = sp.lc_series if stage.kind == "LADDER" else (sp.res_series if comp.unit == "ohm" else sp.cap_series)
    vals = fl._e_values(series)
    x = comp.value
    dec = math.floor(math.log10(x * (1 + 1e-9)))
    m = x / 10 ** dec
    i = min(range(len(vals)), key=lambda j: abs(math.log(m / vals[j])))
    if abs(math.log(m / vals[i])) > 1e-3:               # off-series value: go to the nearest series value in that direction
        cand = [v for v in vals if (v > m * 1.0005 if direction > 0 else v < m * 0.9995)]
        if cand:
            return (min(cand) if direction > 0 else max(cand)) * 10 ** dec
        return (vals[0] * 10 ** (dec + 1)) if direction > 0 else (vals[-1] * 10 ** (dec - 1))
    j = i + direction
    if j >= len(vals): return vals[0] * 10 ** (dec + 1)
    if j < 0: return vals[-1] * 10 ** (dec - 1)
    return vals[j] * 10 ** dec


def parse_si(text: str) -> float:
    """'4.7k' '10n' '2.2u' '100p' '1M' '1meg' '0.47µF' '330 ohm' -> float. Raises ValueError."""
    import re
    t = text.strip().replace(",", ".").replace("µ", "u").replace("μ", "u")
    t = re.sub(r"(ohms?|Ω|hz|F|H|s)$", "", t, flags=re.I).strip() if not re.search(r"\d(F|H)?$", t) or re.search(r"[FH]$", t) else t
    m = re.fullmatch(r"([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*(meg|[pnumkKMG])?", t)
    if not m: raise ValueError(f"cannot parse '{text}'")
    mult = {None: 1, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "k": 1e3, "K": 1e3, "M": 1e6, "meg": 1e6, "G": 1e9}[m.group(2)]
    v = float(m.group(1)) * mult
    if v <= 0: raise ValueError("value must be positive")
    return v


def stage_response(stage: Stage, f, gbw_hz=None):
    out = stage.extra.get("out_node", "out")
    nl = stage_netlist(stage)
    return mna.solve_ac(nl if stage.kind == "LADDER" else [("V", "in", 0, 1)] + nl, f, out, gbw_hz)


def actual_response(d: Design, f, gbw_hz=None):
    if d.digital is not None:
        import digital
        return digital.response(d, f, False)
    if d.stages[0].kind == "LADDER":
        st = d.stages[0]
        v = stage_response(st, f, gbw_hz)
        rs, rl = st.extra["r_src"], st.extra["r_load"]
        return 2 * v * math.sqrt(rs / rl)          # S21 (power-referenced)
    h = np.ones(len(np.atleast_1d(f)), complex)
    for st in d.stages:
        h = h * stage_response(st, f, gbw_hz)
    return h


def expected_response(d: Design, f):
    if d.digital is not None:
        import digital
        return digital.response(d, f, True)
    if d.stages[0].kind == "LADDER":
        return ideal_response(d.spec, d.order, d.f_ref, f, 1.0)
    return ideal_response(d.spec, d.order, d.f_ref, f, d.gain_lin * d.polarity, rel_dc=True)


def _db(x): return 20 * np.log10(np.maximum(np.abs(x), 1e-300))


@dataclass
class Verdict:
    f: np.ndarray
    ideal_db: np.ndarray
    actual_db: np.ndarray
    actual_gbw_db: np.ndarray | None
    ideal_c: np.ndarray
    actual_c: np.ndarray
    actual_gbw_c: np.ndarray | None
    rows: list[tuple[str, str, str]]            # (item, value, status)
    ok: bool


def _verify_bp(d: Design, gbw_hz, npts=2400) -> "Verdict":
    sp = d.spec; fc = fc_of(sp); beta = (sp.f2 - sp.f0) / fc
    om = beta * np.sinh(np.linspace(-math.asinh(100 / beta), math.asinh(100 / beta), npts))
    f = fc * (om + np.sqrt(om * om + 4)) / 2
    ideal_c = expected_response(d, f); act_c = actual_response(d, f)
    actg_c = actual_response(d, f, gbw_hz) if gbw_hz else None
    ideal, act = _db(ideal_c), _db(act_c)
    actg = _db(actg_c) if gbw_hz else None
    bpf = sp.response == BPF
    inb = (f >= sp.f0) & (f <= sp.f2)
    def lvl(arr): return np.max(arr[inb]) if bpf else 0.5 * (arr[0] + arr[-1])
    def at(arr, fx): return float(np.interp(math.log(fx), np.log(f), arr))
    rows, ok = [], True
    rows.append(("Pass-band level (ideal / actual)", f"{lvl(ideal):+.3f} dB / {lvl(act):+.3f} dB",
                 "OK" if abs(lvl(ideal) - lvl(act)) < 0.3 else "CHECK"))
    zero = sp.approx in fl.ZERO_APPROX
    rsx = rs_of(sp) if zero else 0.0
    tgt = sp.ripple_db if sp.approx in ("chebyshev", "elliptic") else (3.0103 if sp.approx == "bessel" else sp.a0_db)
    if sp.approx == "chebyshev2" and sp.order: tgt = rsx           # manual order: F1/F2 are the edges where the attenuation reaches rs
    thr = lvl(act) - (3.0103 if sp.approx == "chebyshev2" else tgt)  # (Chebyshev II: centre from the -3 dB points)
    if bpf: idx = np.where(act >= thr)[0]
    else:                                                  # contiguous region around the deepest point of the notch
        i0 = int(np.argmin(np.where((f > sp.f0 * 0.8) & (f < sp.f2 * 1.2), act, 1e9)))
        lo = hi = i0
        while lo > 0 and act[lo - 1] <= thr: lo -= 1
        while hi < len(f) - 1 and act[hi + 1] <= thr: hi += 1
        idx = np.array([lo, hi])
    if len(idx):
        fl_, fh_ = f[idx[0]], f[idx[-1]]; fcm = math.sqrt(fl_ * fh_)
        rows.append(("Centre frequency (design / actual, from the band edges)",
                     f"{fl.fmt_si(fc,'Hz')} / {fl.fmt_si(fcm,'Hz')}  ({(fcm/fc-1)*100:+.2f} %);  edges {fl.fmt_si(fl_,'Hz')} .. {fl.fmt_si(fh_,'Hz')}",
                     "OK" if abs(fcm / fc - 1) < 0.3 * beta else "CHECK"))
    a1, a2 = lvl(act) - at(act, sp.f0), lvl(act) - at(act, sp.f2)
    if sp.approx == "chebyshev":
        pk = lvl(act)
    rows.append((f"Attenuation at F1 / F2 (design {tgt:.2f} dB)", f"{a1:.2f} dB / {a2:.2f} dB",
                 "OK" if max(abs(a1 - tgt), abs(a2 - tgt)) < 0.6 else "CHECK"))
    if sp.approx in ("chebyshev", "elliptic"):
        rb = inb if bpf else ~((f > sp.f0) & (f < sp.f2)) & (f > fc / 10) & (f < fc * 10)
        pr = np.max(act[rb]) - np.min(act[rb])
        rows.append(("Pass-band ripple (spec / actual)", f"{sp.ripple_db:.2f} dB / {pr:.2f} dB", "OK" if pr < sp.ripple_db * 1.6 + 0.05 else "CHECK"))
    if sp.fh and sp.fh2 and sp.ah_db is not None and sp.order is None:
        aa = [lvl(act) - at(act, x) for x in (sp.fh, sp.fh2)]; ai = [lvl(ideal) - at(ideal, x) for x in (sp.fh, sp.fh2)]
        st = "OK" if min(aa) >= sp.ah_db - 0.3 else "FAIL"
        ok &= (st != "FAIL")
        rows.append((f"Attenuation at Fs1 / Fs2 (spec ≥ {sp.ah_db:g} dB)",
                     f"ideal {ai[0]:.1f} / {ai[1]:.1f} dB, actual {aa[0]:.1f} / {aa[1]:.1f} dB", st))
    if not bpf:
        di = lvl(ideal) - np.min(ideal[(f > sp.f0) & (f < sp.f2)]); da = lvl(act) - np.min(act[(f > sp.f0) & (f < sp.f2)])
        rows.append(("Notch depth (ideal / actual)", f"{'>' if di > 60 else ''}{min(di, 99):.1f} dB / {da:.1f} dB", "OK" if da >= min(25, rsx - 5 if zero else 25) else "CHECK"))
    if zero:
        e = fl.proto_edges(sp.approx, d.order, sp.ripple_db, rsx)
        bwv = sp.f2 - sp.f0
        pf = (np.abs(om) / beta * bwv / d.f_ref) if bpf else (d.f_ref / (fc * np.maximum(np.abs(om), 1e-12)))   # prototype frequency
        reg = pf >= e["xs"] * (1 - 1e-9)
        ai = lvl(ideal) - float(np.max(ideal[reg])); aa = lvl(act) - float(np.max(act[reg]))
        st = "OK" if aa >= rsx - 1.0 else ("CHECK" if aa >= rsx - 3.0 else "FAIL")
        ok &= (st != "FAIL")
        rows.append((f"Stop-band attenuation outside the stop edges (spec ≥ {rsx:g} dB; ideal / actual)", f"{ai:.1f} dB / {aa:.1f} dB", st))
    depth = 40 if bpf else 20
    if zero: depth = max(10, 0.75 * rsx)
    clipnote = ''
    mask = ideal > (lvl(ideal) - depth)
    dev = np.max(np.abs(act[mask] - ideal[mask]))
    st = "OK" if dev < 0.75 else ("CHECK" if dev < 2.5 else "FAIL")       # steep skirts: a 0.3 % frequency error already shows
    ok &= (st != "FAIL")
    rows.append((f"Max deviation vs ideal (down to -{depth} dB)", f"{dev:.2f} dB  (E-series rounding)", st))
    if actg is not None:
        devg = np.max(np.abs(actg[mask] - act[mask]))
        rows.append((f"Effect of op-amp GBW = {fl.fmt_si(gbw_hz,'Hz')}", f"max {devg:.2f} dB vs ideal op-amp", "OK" if devg < 0.5 else "CHECK"))
    return Verdict(f, ideal, act, actg, ideal_c, act_c, actg_c, rows, ok)


def verify(d: Design, gbw_hz: float | None = None, npts=1200) -> Verdict:
    sp = d.spec
    if d.digital is not None:
        import digital
        return digital.verify(d, gbw_hz)
    if _bp(sp):
        return _verify_bp(d, gbw_hz)
    f = np.logspace(math.log10(d.f_ref) - 2, math.log10(d.f_ref) + 2, npts)
    ideal_c = expected_response(d, f)
    act_c = actual_response(d, f)
    actg_c = actual_response(d, f, gbw_hz) if gbw_hz else None
    ideal, act = _db(ideal_c), _db(act_c)
    actg = _db(actg_c) if gbw_hz else None
    rows, ok = [], True
    hp = sp.response == HPF
    def lvl(arr): return arr[-1] if hp else arr[0]
    rows.append(("Pass-band gain (ideal / actual)", f"{lvl(ideal):+.3f} dB / {lvl(act):+.3f} dB",
                 "OK" if abs(lvl(ideal) - lvl(act)) < 0.3 else "CHECK"))
    # -3 dB frequency relative to the pass-band level
    ref_lvl = lvl(act)
    def cross(arr, level):
        if hp: idx = np.where(arr >= level)[0]; return f[idx[0]] if len(idx) else None
        idx = np.where(arr <= level)[0]; return f[idx[0]] if len(idx) else None
    fa = cross(act, ref_lvl - 3.0103)
    if sp.approx != "chebyshev" and fa and d.f3db:
        err = (fa / d.f3db - 1) * 100
        st = "OK" if abs(err) < 3 else "CHECK"
        rows.append(("-3 dB frequency (design / actual)", f"{fl.fmt_si(d.f3db,'Hz')} / {fl.fmt_si(fa,'Hz')}  ({err:+.2f} %)", st))
    if sp.approx in ("chebyshev", "elliptic"):
        band = (f >= d.f_ref) if hp else (f <= d.f_ref)
        pr = np.max(act[band]) - np.min(act[band]) if hp else (np.max(act[band]) - np.min(act[band]))
        band_in = (f >= d.f_ref) & (f <= d.f_ref * 100) if hp else (f <= d.f_ref) & (f >= d.f_ref / 100)
        pr = np.max(act[band_in]) - np.min(act[band_in])
        rows.append(("Pass-band ripple (spec / actual)", f"{sp.ripple_db:.2f} dB / {pr:.2f} dB", "OK" if pr < sp.ripple_db * 1.6 + 0.05 else "CHECK"))
    if sp.fh and sp.ah_db is not None:
        i = int(np.argmin(abs(f - sp.fh)))
        a_act = lvl(act) - act[i]
        a_ide = lvl(ideal) - ideal[i]
        st = "OK" if a_act >= sp.ah_db - 0.3 else "FAIL"
        ok &= (st != "FAIL")
        rows.append((f"Attenuation at {fl.fmt_si(sp.fh,'Hz')} (spec ≥ {sp.ah_db:g} dB)", f"ideal {a_ide:.1f} dB / actual {a_act:.1f} dB", st))
    if sp.approx in fl.ZERO_APPROX and d.f_stop:
        band_p = (f <= d.f_ref) if not hp else (f >= d.f_ref)
        peak = np.max(act[band_p]) if sp.approx == "elliptic" else lvl(act)
        sb = (f >= d.f_stop) if not hp else (f <= d.f_stop)
        a_act = peak - np.max(act[sb]); a_ide = np.max(ideal[band_p]) - np.max(ideal[sb]) if sp.approx == "elliptic" else lvl(ideal) - np.max(ideal[sb])
        st = "OK" if a_act >= d.rs_db - 0.5 else ("CHECK" if a_act >= d.rs_db - 3 else "FAIL")
        ok &= (st != "FAIL")
        rows.append((f"Stop-band attenuation above {fl.fmt_si(d.f_stop,'Hz')} (spec ≥ {d.rs_db:g} dB)", f"ideal {a_ide:.1f} dB / actual {a_act:.1f} dB", st))
    # max deviation where the ideal response is above -40 dB (relative to pass band)
    depth = 40 if sp.approx not in fl.ZERO_APPROX else max(10.0, d.rs_db - 6)      # stop-band nulls are checked by the row above
    mask = ideal > (lvl(ideal) - depth)
    dev = np.max(np.abs(act[mask] - ideal[mask]))
    st = "OK" if dev < 0.5 else ("CHECK" if dev < 1.5 else "FAIL")
    ok &= (st != "FAIL")
    rows.append(("Max deviation vs ideal (down to -40 dB)", f"{dev:.2f} dB  (E-series rounding)", st))
    if actg is not None:
        devg = np.max(np.abs(actg[mask] - act[mask]))
        rows.append((f"Effect of op-amp GBW = {fl.fmt_si(gbw_hz,'Hz')}", f"max {devg:.2f} dB vs ideal op-amp", "OK" if devg < 0.5 else "CHECK"))
    return Verdict(f, ideal, act, actg, ideal_c, act_c, actg_c, rows, ok)


def phase_deg(h):
    """unwrapped phase in degrees, offset by a multiple of 360 so that it starts within (-180, 180]."""
    ph = np.degrees(np.unwrap(np.angle(h)))
    return ph - 360 * np.round(ph[0] / 360)


def group_delay(f, h):
    """group delay [s] = -dphi/domega, from the unwrapped phase on the (log) frequency grid."""
    ph = np.unwrap(np.angle(h))
    return -np.gradient(ph, 2 * np.pi * np.asarray(f))


# ============================================================================ time domain (pulse / step response)
def make_input(t, amp=1.0, td=0.0, tr=0.0, width=0.0, step=False):
    """trapezoid pulse (width = time between the 50 % points) or a step with finite rise time."""
    dt = t[1] - t[0]
    tr = max(tr, dt)
    if step:
        return np.interp(t, [td, td + tr], [0.0, amp], left=0.0, right=amp)
    top = max(width - tr, 0.0)
    return np.interp(t, [td, td + tr, td + tr + top, td + 2 * tr + top], [0.0, amp, amp, 0.0], left=0.0, right=0.0)


def pulse_response(d: Design, t, x, kind="actual", gbw_hz=None):
    """Output waveform for input samples x(t) (uniform t). kind: 'actual' (current component values,
    exact circuit solution in the frequency domain), 'ideal' (the design target) or 'gbw' (actual + op-amp GBW).
    Passive ladders: x is the SOURCE voltage (Rs in series), the output is the voltage across the load."""
    t = np.asarray(t, float); x = np.asarray(x, float)
    if d.digital is not None:
        import digital
        return digital.pulse(d, t, x, "ideal" if kind == "ideal" else "actual")
    dt = t[1] - t[0]; n = len(t)
    nfft = 1 << int(math.ceil(math.log2(4 * n)))          # zero padding: wrap-around error stays negligible
    X = np.fft.rfft(x, nfft)
    fr = np.fft.rfftfreq(nfft, dt)
    fg = np.logspace(math.log10(fr[1] * 0.5), math.log10(fr[-1]), 3000)
    if _bp(d.spec):                                       # narrow band: add a dense grid around the centre frequency
        fcn = fc_of(d.spec); bt = (d.spec.f2 - d.spec.f0) / fcn
        dense = fcn * np.exp(np.linspace(-8 * bt, 8 * bt, 4000))
        fg = np.unique(np.concatenate([fg, dense[(dense > fg[0]) & (dense < fg[-1])]]))
    if kind == "ideal":
        Hg = expected_response(d, fg)
    elif kind == "gbw":
        Hg = actual_response(d, fg, gbw_hz)
    else:
        Hg = actual_response(d, fg)
    lm = np.log(np.abs(Hg) + 1e-300); ph = np.unwrap(np.angle(Hg)); lf = np.log(fg)
    lfr = np.log(fr[1:])
    H = np.empty(len(fr), complex)
    H[1:] = np.exp(np.interp(lfr, lf, lm) + 1j * np.interp(lfr, lf, ph))
    H[0] = Hg[0].real                                     # DC: value at half the first FFT bin
    y = np.fft.irfft(X * H, nfft)[:n]
    if d.stages[0].kind == "LADDER":
        y = y * 0.5 * math.sqrt(d.r_load / d.stages[0].extra["r_src"])
    return y


def step_metrics(t, y, td, tr):
    """LPF step metrics: final value, overshoot, 10-90 % rise time, 50 % delay, 2 % settling time (None if not applicable)."""
    n = len(y); k = max(3, n // 20)
    yf = float(np.mean(y[-k:]))
    if abs(yf) < 1e-6 * max(np.max(np.abs(y)), 1e-30): return None
    yn = y / yf
    def cross(level):
        i = np.where(yn >= level)[0]
        if len(i) == 0 or i[0] == 0: return None
        j = i[0]; return t[j - 1] + (level - yn[j - 1]) / (yn[j] - yn[j - 1]) * (t[j] - t[j - 1])
    t10, t50, t90 = cross(0.1), cross(0.5), cross(0.9)
    out = {"final": yf, "overshoot": max(0.0, (float(np.max(yn)) - 1) * 100)}
    out["rise"] = (t90 - t10) if (t10 is not None and t90 is not None) else None
    out["delay"] = (t50 - (td + tr / 2)) if t50 is not None else None
    bad = np.where(np.abs(yn - 1) > 0.02)[0]
    if len(bad) == 0: out["settle"] = 0.0
    elif bad[-1] >= n - k: out["settle"] = None            # not settled within the span
    else: out["settle"] = float(t[bad[-1] + 1] - (td + tr / 2))
    return out
