"""digital.py - digital IIR filter design (cascade of biquads, SOS) with coefficient quantisation.

Design: scipy.signal.iirfilter / bessel (bilinear transform with pre-warping) from the same specification fields as the
analog designs.  Every biquad is normalised (max |b| = 1) and the product of the section gains is kept in one output
gain G.  Coefficients are quantised to float32, Q2.14 ("Q15", 16 bit) or Q2.30 ("Q31", 32 bit).
"""
from __future__ import annotations
import io
import math
import numpy as np
from scipy import signal
import designer as D
import filterlib as fl

FMTS = ["float64", "float32", "Q15", "Q31"]
FRAC = {"Q15": 14, "Q31": 30}                      # fractional bits of the coefficients (range +-2)
BTYPE = {"LPF": "lowpass", "HPF": "highpass", "BPF": "bandpass", "BSF": "bandstop"}




class DigInfo:
    def __init__(self, fs, fmt, nsec, kind="iir"):
        self.fs, self.fmt, self.nsec, self.kind = fs, fmt, nsec, kind


# ----------------------------------------------------------------------------- quantisation
def _cf(x):
    s = f"{float(x):.9g}"
    if not any(c in s for c in ".eEn"): s += ".0"
    return s + "f"


def quantise(v: float, fmt: str) -> float:
    if fmt == "float64": return float(v)
    if fmt == "float32": return float(np.float32(v))
    F = FRAC[fmt]; lim = 2.0 - 2.0 ** -F
    return float(np.clip(round(v * 2 ** F) / 2 ** F, -2.0, lim))


def lsb(fmt: str, v: float = 1.0) -> float:
    if fmt in FRAC: return 2.0 ** -FRAC[fmt]
    return abs(float(np.spacing(np.float32(v)))) if fmt == "float32" else abs(float(np.spacing(v)))


# ----------------------------------------------------------------------------- design
def _wn_butter(spec, n, fs):
    """-3 dB edge(s) [Hz] for a Butterworth filter whose attenuation at the given edge(s) is a0."""
    k = (10 ** (spec.a0_db / 10) - 1) ** (1 / (2 * n))
    om = lambda f: math.tan(math.pi * f / fs)
    af = lambda x: fs / math.pi * math.atan(x)
    r = spec.response
    if r == D.LPF: return af(om(spec.f0) / k)
    if r == D.HPF: return af(om(spec.f0) * k)
    o1, o2 = om(spec.f0), om(spec.f2); o0sq = o1 * o2; B = o2 - o1
    B3 = B / k if r == D.BPF else B * k
    hi = (B3 + math.sqrt(B3 * B3 + 4 * o0sq)) / 2
    return [af(hi - B3), af(hi)]


def _edges(spec):
    return [spec.f0, spec.f2] if D._bp(spec) else spec.f0


def _order_from_spec(spec):
    fs = spec.fs
    wp = _edges(spec); ws = [spec.fh, spec.fh2] if D._bp(spec) else spec.fh
    if spec.fh is None or spec.ah_db is None or (D._bp(spec) and spec.fh2 is None):
        raise ValueError("stop-band edge(s) and attenuation are required to compute the order")
    if spec.approx == "bessel":
        for n in range(1, 21):
            sos = _sos(spec, n, None)[0]
            w = 2 * np.pi * np.atleast_1d(ws) / fs
            h = np.abs(signal.sosfreqz(sos, worN=w)[1])
            if min(-20 * np.log10(h + 1e-300)) >= spec.ah_db: return n, None
        raise ValueError("no order <= 20 meets the spec")
    fn = {"butterworth": signal.buttord, "chebyshev": signal.cheb1ord, "chebyshev2": signal.cheb2ord, "elliptic": signal.ellipord}[spec.approx]
    gp = spec.ripple_db if spec.approx in ("chebyshev", "elliptic") else spec.a0_db
    n, wn = fn(wp, ws, gp, spec.ah_db, fs=fs)
    return int(n), wn


def _sos(spec, n, wn):
    fs = spec.fs; bt = BTYPE[spec.response]; a = spec.approx
    rs = D.rs_of(spec)
    if wn is None:
        if a == "butterworth": wn = _wn_butter(spec, n, fs)
        else: wn = _edges(spec)
    if a == "bessel":
        return signal.bessel(n, wn, btype=bt, output="sos", norm="mag", fs=fs), wn
    ft = {"butterworth": "butter", "chebyshev": "cheby1", "chebyshev2": "cheby2", "elliptic": "ellip"}[a]
    return signal.iirfilter(n, wn, rp=spec.ripple_db, rs=rs, btype=bt, ftype=ft, output="sos", fs=fs), wn


def _section_title(i, row):
    b = row[:3]; a = row[3:]
    p = np.roots(a)
    z = np.roots(b)
    fp = abs(np.angle(p[0])) / (2 * math.pi)
    return f"Section {i}: poles r = {abs(p[0]):.5f}, angle = {fp:.5f} x fs" + (f", zeros angle = {abs(np.angle(z[0]))/(2*math.pi):.5f} x fs" if abs(abs(z[0]) - 1) < 1e-3 and abs(np.angle(z[0])) > 1e-6 else "")


def design(spec) -> D.Design:
    fs = spec.fs
    if D._bp(spec):
        if spec.f2 <= spec.f0 or spec.f0 <= 0: raise ValueError("band edges: need 0 < F1 < F2")
        top = spec.f2
    else:
        top = spec.f0
    if top >= fs / 2: raise ValueError("band edges must be below fs/2")
    if spec.order:
        n, wn = spec.order, None
    else:
        n, wn = _order_from_spec(spec)
    sos, wn = _sos(spec, n, wn)
    m = len(sos)
    G = 10 ** (spec.gain_db / 20)
    rows = []
    for r in sos:
        g = float(np.max(np.abs(r[:3])))
        if g <= 0: g = 1.0
        rows.append((r[:3] / g, r[4:6])); G *= g
    fmt = spec.dig_fmt
    stages = []
    for i, (b, a) in enumerate(rows, start=1):
        vals = [("b0", b[0]), ("b1", b[1]), ("b2", b[2]), ("a1", a[0]), ("a2", a[1])]
        comps = [D.Comp(nm, float(v), quantise(v, fmt), "coef") for nm, v in vals]
        stages.append(D.Stage(_section_title(i, np.r_[b, 1.0, a]), "DIG_SOS", comps, [], 0.0, 0.0, 1.0, extra={"index": i}))
    stages.append(D.Stage("Output gain", "DIG_GAIN", [D.Comp("G", float(G), float(G), "coef")], [], 0.0, 0.0, 1.0))
    f_ref = (spec.f2 - spec.f0) if D._bp(spec) else spec.f0
    notes = [f"digital IIR ({spec.approx}), fs = {fl.fmt_si(fs,'Hz')}, bilinear transform with pre-warping, order {n}"
             + (f" ({2*n} poles after LP->BP/BS transform)" if D._bp(spec) else "") + f", {m} biquad section(s)",
             f"coefficients: {fmt}" + (f" (Q2.{FRAC[fmt]}: value = integer / 2^{FRAC[fmt]})" if fmt in FRAC else "")
             + "; each biquad has max|b| = 1, the section gains are collected in the output gain G (float)",
             "Bessel via bilinear transform does not keep the constant group delay of the analog filter" if spec.approx == "bessel" else
             "fixed point: narrow bands at low f/fs need many bits - check the quantised response and stability"]
    d = D.Design(spec, n, f_ref, spec.f0, stages, 1.0, 1, notes)
    d.digital = DigInfo(fs, fmt, m)
    return d


# ----------------------------------------------------------------------------- responses
def sos_of(d, ideal=False):
    secs = [s for s in d.stages if s.kind == "DIG_SOS"]
    arr = np.array([[c.ideal if ideal else c.value for c in s.comps[:3]] + [1.0] + [c.ideal if ideal else c.value for c in s.comps[3:]] for s in secs])
    g = next(s for s in d.stages if s.kind == "DIG_GAIN").comps[0]
    return arr, (g.ideal if ideal else g.value)


def response(d, f, ideal=False):
    if d.digital.kind == "fir": return fir_response(d, f, ideal)
    sos, g = sos_of(d, ideal)
    w = 2 * np.pi * np.asarray(f, float) / d.digital.fs
    return g * signal.sosfreqz(sos, worN=w)[1]


def pulse(d, t, x, kind="actual"):
    """sample the input at fs, filter with the (quantised) biquads, zero-order hold back to the time grid."""
    fs = d.digital.fs
    if d.digital.kind == "fir":
        h, g = fir_taps(d, ideal=(kind == "ideal"))
        ns = int(math.floor(t[-1] * fs)) + 1
        xs = np.interp(np.arange(ns) / fs, t, x)
        ys = g * signal.lfilter(h, [1.0], xs)
        return ys[np.clip(np.floor(t * fs + 1e-9).astype(int), 0, ns - 1)]
    sos, g = sos_of(d, ideal=(kind == "ideal"))
    ns = int(math.floor(t[-1] * fs)) + 1
    tk = np.arange(ns) / fs
    xs = np.interp(tk, t, x)
    ys = g * signal.sosfilt(sos, xs)
    idx = np.clip(np.floor(t * fs + 1e-9).astype(int), 0, ns - 1)
    return ys[idx]


def step_value(d, comp, direction):
    if d.digital.kind == "fir": return comp.value
    fmt = d.digital.fmt
    return comp.value + direction * lsb(fmt, comp.value) if comp.name != "G" else comp.value * (1.0 + 0.01 * direction)


# ----------------------------------------------------------------------------- verification
def _grid(d):
    sp = d.spec; fs = d.digital.fs; nyq = fs / 2 * (1 - 1e-4)
    g = [np.logspace(math.log10(fs / 5000), math.log10(nyq), 1800)]
    if D._bp(sp):
        fc = D.fc_of(sp); bt = (sp.f2 - sp.f0) / fc
        g.append(fc * np.exp(np.linspace(-6 * bt, 6 * bt, 1500)))
    f = np.unique(np.concatenate(g)); return f[(f > 0) & (f < nyq)]


def verify(d, gbw_hz=None, npts=0):
    if d.digital.kind == "fir": return verify_fir(d)
    sp = d.spec; fs = d.digital.fs
    f = _grid(d)
    ic, ac = response(d, f, True), response(d, f, False)
    ideal, act = D._db(ic), D._db(ac)
    bt = sp.response
    inb = (f >= sp.f0) & (f <= sp.f2) if D._bp(sp) else None

    rip = sp.approx in ("chebyshev", "elliptic")          # ripple in the pass-band: reference = pass-band maximum
    def lvl(a):
        if bt == D.LPF: return np.max(a[f <= sp.f0]) if rip else a[0]
        if bt == D.HPF: return np.max(a[f >= sp.f0]) if rip else a[-1]
        if bt == D.BPF: return np.max(a[inb])
        return np.max(a[(f < sp.f0) | (f > sp.f2)]) if rip else 0.5 * (a[0] + a[-1])
    def at(a, fx): return float(np.interp(math.log(fx), np.log(f), a))
    rows, ok = [], True
    rows.append(("Pass-band level (float64 / actual format)", f"{lvl(ideal):+.3f} dB / {lvl(act):+.3f} dB",
                 "OK" if abs(lvl(ideal) - lvl(act)) < 0.3 else "CHECK"))
    a = sp.approx
    if a == "chebyshev2" and sp.order: tgt = sp.rs_db
    elif a in ("chebyshev", "elliptic"): tgt = sp.ripple_db
    elif a == "bessel": tgt = 3.0103
    else: tgt = sp.a0_db
    edges = [sp.f0, sp.f2] if D._bp(sp) else [sp.f0]
    att = [lvl(act) - at(act, e) for e in edges]
    rows.append((f"Attenuation at {'F1 / F2' if len(edges) == 2 else 'F0'} (design {tgt:.2f} dB)", " / ".join(f"{x:.2f} dB" for x in att),
                 "OK" if max(abs(x - tgt) for x in att) < 0.6 else "CHECK"))
    if a in ("chebyshev", "elliptic"):
        if bt == D.LPF: rb = f <= sp.f0
        elif bt == D.HPF: rb = f >= sp.f0
        elif bt == D.BPF: rb = inb
        else: rb = (f < sp.f0) | (f > sp.f2)
        pr = np.max(act[rb]) - np.min(act[rb])
        rows.append(("Pass-band ripple (spec / actual)", f"{sp.ripple_db:.2f} dB / {pr:.2f} dB", "OK" if pr < sp.ripple_db * 1.6 + 0.05 else "CHECK"))
    if sp.order is None and sp.fh and sp.ah_db is not None:
        sx = [sp.fh] + ([sp.fh2] if D._bp(sp) else [])
        aa = [lvl(act) - at(act, x) for x in sx]
        st = "OK" if min(aa) >= sp.ah_db - 0.3 else "FAIL"; ok &= st != "FAIL"
        rows.append((f"Attenuation at the stop edge(s) (spec >= {sp.ah_db:g} dB)", " / ".join(f"{x:.1f} dB" for x in aa), st))
    depth = 50
    mask = ideal > lvl(ideal) - depth
    dev = float(np.max(np.abs(act[mask] - ideal[mask])))
    st = "OK" if dev < 0.3 else ("CHECK" if dev < 1.5 else "FAIL"); ok &= st != "FAIL"
    rows.append((f"Coefficient quantisation: max deviation (down to -{depth} dB)", f"{dev:.3f} dB  ({d.digital.fmt})", st))
    sos, _ = sos_of(d)
    rmax = max(float(np.max(np.abs(np.roots(r[3:])))) for r in sos)
    st = "OK" if rmax < 0.9999 else ("CHECK" if rmax < 1.0 else "FAIL"); ok &= st != "FAIL"
    rows.append(("Stability (largest pole radius, must be < 1)", f"{rmax:.6f}", st))
    return D.Verdict(f, ideal, act, None, ic, ac, None, rows, ok)


# ----------------------------------------------------------------------------- export (text / CSV + C snippets)
def export_text(d) -> str:
    if d.digital.kind == "fir": return export_fir(d)
    sp = d.spec; fmt = d.digital.fmt; fs = d.digital.fs
    sos, G = sos_of(d)
    L = [f"# {sp.approx} {sp.response} IIR, order {d.order}, fs = {fs:g} Hz, {len(sos)} biquad section(s), coefficients: {fmt}",
         "# y[n] = G * cascade of biquads, each in Direct Form II transposed:  y = b0*x + z1;  z1 = b1*x - a1*y + z2;  z2 = b2*x - a2*y",
         f"# edges: F0 = {sp.f0:g} Hz" + (f", F2 = {sp.f2:g} Hz" if D._bp(sp) else ""), "",
         "# CSV (values of the chosen format, as float)", "section,b0,b1,b2,a1,a2"]
    for i, r in enumerate(sos, start=1):
        L.append(f"{i}," + ",".join(f"{v:.12g}" for v in (r[0], r[1], r[2], r[4], r[5])))
    L.append(f"gain,{G:.12g}")
    if fmt in FRAC:
        F = FRAC[fmt]
        L += ["", f"# integers (Q2.{F}: value = integer / {2**F})", "section,b0,b1,b2,a1,a2"]
        for i, r in enumerate(sos, start=1):
            L.append(f"{i}," + ",".join(str(int(round(v * 2 ** F))) for v in (r[0], r[1], r[2], r[4], r[5])))
    L += ["", "// ---------------- C (Arduino / ESP32) ----------------", "#include <stdint.h>", f"#define NSEC {len(sos)}"]
    if fmt in FRAC:
        ct = "int16_t" if fmt == "Q15" else "int32_t"; F = FRAC[fmt]
        L.append(f"const {ct} COEF[NSEC][5] = {{   // b0 b1 b2 a1 a2, Q2.{F}")
        for r in sos: L.append("  {" + ", ".join(str(int(round(v * 2 ** F))) for v in (r[0], r[1], r[2], r[4], r[5])) + "},")
        L += ["};", f"const float GAIN = {_cf(G)};", "static int64_t z1[NSEC], z2[NSEC];",
              "float filter_sample(float xin) {   // xin scaled as you like; integer math inside, 64-bit accumulators",
              "  int64_t x = (int64_t)xin;",
              "  for (int k = 0; k < NSEC; k++) {",
              f"    int64_t y = (COEF[k][0] * x + z1[k]) >> {F};",
              "    z1[k] = COEF[k][1] * x - COEF[k][3] * y + z2[k];",
              "    z2[k] = COEF[k][2] * x - COEF[k][4] * y;",
              "    x = y;",
              "  }",
              "  return GAIN * (float)x;", "}"]
    else:
        ctype = "float" if fmt == "float32" else "double"
        suf = "f" if fmt == "float32" else ""
        L.append(f"const {ctype} COEF[NSEC][5] = {{   // b0 b1 b2 a1 a2")
        for r in sos: L.append("  {" + ", ".join(f"{_cf(v)[:-1]}{suf}" for v in (r[0], r[1], r[2], r[4], r[5])) + "},")
        L += ["};", f"const {ctype} GAIN = {_cf(G)};", f"static {ctype} z1[NSEC], z2[NSEC];",
              f"{ctype} filter_sample({ctype} x) {{",
              "  for (int k = 0; k < NSEC; k++) {",
              "    " + f"{ctype} y = COEF[k][0] * x + z1[k];",
              "    z1[k] = COEF[k][1] * x - COEF[k][3] * y + z2[k];",
              "    z2[k] = COEF[k][2] * x - COEF[k][4] * y;",
              "    x = y;", "  }", "  return GAIN * x;", "}"]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- block diagram (Direct Form II transposed)
class _Fig:
    def __init__(self, fig): self.fig = fig
    def get_imagedata(self, fmt="png"):
        b = io.BytesIO(); self.fig.savefig(b, format="png", dpi=100, facecolor="white"); return b.getvalue()
    def save(self, path, dpi=110): self.fig.savefig(path, dpi=dpi, facecolor="white")


def draw_section(st):
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Rectangle, Polygon
    fig = Figure(figsize=(7.6, 3.4)); ax = fig.add_subplot(111); ax.set_xlim(0, 12); ax.set_ylim(-0.3, 5.0); ax.axis("off")
    cm = {c.name: c for c in st.comps}
    def line(x0, y0, x1, y1): ax.plot([x0, x1], [y0, y1], "k", lw=1.4)
    def arrow(x0, y0, x1, y1): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.4))
    def circ(x, y): ax.add_patch(Circle((x, y), 0.22, fill=False, lw=1.4)); ax.text(x, y, "+", ha="center", va="center", fontsize=11)
    def delay(x, y): ax.add_patch(Rectangle((x - 0.4, y - 0.25), 0.8, 0.5, fill=False, lw=1.4)); ax.text(x, y, "z⁻¹", ha="center", va="center", fontsize=9)
    def gain(x, y, nm, left=False):
        s = -1 if left else 1
        ax.add_patch(Polygon([[x - 0.3 * s, y - 0.35], [x - 0.3 * s, y + 0.35], [x + 0.3 * s, y]], fill=False, lw=1.4))
        key = nm.lstrip("-"); v = cm[key].value
        ax.text(x, y + 0.55, f"{nm} = {-v if nm.startswith('-') else v:.6g}", ha="center", fontsize=8.5)
    y0, y1, y2 = 3.8, 2.3, 0.8
    xa, xg, xf = 4.6, 2.6, 9.4
    ax.text(0.15, 4.75, st.title, fontsize=9, weight="bold")
    ax.text(0.1, y0 + 0.2, "x[n]", fontsize=10)
    line(0.3, y0, 1.0, y0); line(1.0, y0, 1.0, y2)                      # input bus
    for y, nm in ((y0, "b0"), (y1, "b1"), (y2, "b2")):
        line(1.0, y, xg - 0.3, y); gain(xg, y, nm); line(xg + 0.3, y, xa - 0.22, y); arrow(xa - 0.5, y, xa - 0.22, y); circ(xa, y)
    line(xa + 0.22, y0, 11.3, y0); arrow(10.8, y0, 11.3, y0); ax.text(11.35, y0 - 0.1, "y[n]", fontsize=10)
    for ya, yb in ((y2, y1), (y1, y0)):                                  # delays between the adders
        ym = (ya + yb) / 2
        line(xa, ya + 0.22, xa, ym - 0.25); delay(xa, ym); arrow(xa, ym + 0.25, xa, yb - 0.22)
    ax.text(xa + 0.5, (y1 + y0) / 2 + 0.05, "z1", fontsize=8, color="#444"); ax.text(xa + 0.5, (y2 + y1) / 2 + 0.05, "z2", fontsize=8, color="#444")
    line(xf, y0, xf, y2)
    ax.plot([xf], [y0], "ko", ms=4)
    for y, nm in ((y1, "-a1"), (y2, "-a2")):                             # feedback from y (right to left)
        line(xf, y, 7.0 + 0.3, y); gain(7.0, y, nm, left=True); line(7.0 - 0.3, y, xa + 0.22, y); arrow(xa + 1.0, y, xa + 0.22, y); ax.plot([xf], [y], "ko", ms=4)
    ax.text(0.1, -0.2, "Direct Form II transposed:  y = b0 x + z1;  z1 = b1 x - a1 y + z2;  z2 = b2 x - a2 y", fontsize=8, color="#444")
    return _Fig(fig)


def draw_gain(st):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7.6, 1.0)); ax = fig.add_subplot(111); ax.axis("off")
    ax.text(0.01, 0.5, f"y[n] = G · (output of the last biquad),   G = {st.comps[0].value:.9g}   ({20*math.log10(abs(st.comps[0].value)):+.2f} dB)",
            fontsize=10, va="center")
    return _Fig(fig)


# ============================================================================ FIR (linear phase, odd number of taps)
WIN_C = {"hamming": 3.3, "hann": 3.1, "blackman": 5.5, "boxcar": 0.9}
FIR_NAMES = {"kaiser": "Kaiser window", "hamming": "Hamming window", "hann": "Hann window", "blackman": "Blackman window",
             "boxcar": "Rectangular window", "remez": "Equiripple (Parks-McClellan)", "firls": "Least squares"}


def _fir_edges(spec):
    r = spec.response
    if spec.fh is None or spec.ah_db is None: raise ValueError("FIR design needs the stop-band edge Fs and the attenuation")
    if D._bp(spec):
        if spec.fh2 is None or spec.f2 <= spec.f0: raise ValueError("BPF / BSF: need F1 < F2 and both stop-band edges")
        fp, fs_ = [spec.f0, spec.f2], [spec.fh, spec.fh2]
    else:
        fp, fs_ = [spec.f0], [spec.fh]
    if r == D.LPF: ok = fp[0] < fs_[0]
    elif r == D.HPF: ok = fs_[0] < fp[0]
    elif r == D.BPF: ok = fs_[0] < fp[0] < fp[1] < fs_[1]
    else: ok = fp[0] < fs_[0] < fs_[1] < fp[1]
    if not ok: raise ValueError({D.LPF: "LPF: need F0 < Fs", D.HPF: "HPF: need Fs < F0", D.BPF: "BPF: need Fs1 < F1 < F2 < Fs2",
                                 D.BSF: "BSF: need F1 < Fs1 < Fs2 < F2"}[r])
    if max(fp + fs_) >= spec.fs / 2: raise ValueError("all edges must be below fs/2")
    if r == D.LPF: tw = fs_[0] - fp[0]
    elif r == D.HPF: tw = fp[0] - fs_[0]
    elif r == D.BPF: tw = min(fp[0] - fs_[0], fs_[1] - fp[1])
    else: tw = min(fs_[0] - fp[0], fp[1] - fs_[1])
    return fp, fs_, tw


def _fir_h(spec, N, fp, fs_, tw):
    fs = spec.fs; nyq = fs / 2; r = spec.response; m = spec.fir_method
    mid = [(a + b) / 2 for a, b in zip(fp, fs_)] if r in (D.LPF, D.HPF) else None
    if r == D.BPF: cut = [(fs_[0] + fp[0]) / 2, (fp[1] + fs_[1]) / 2]
    elif r == D.BSF: cut = [(fp[0] + fs_[0]) / 2, (fs_[1] + fp[1]) / 2]
    else: cut = mid[0]
    rp = 10 ** (spec.ripple_db / 20); dp = (rp - 1) / (rp + 1); ds = 10 ** (-spec.ah_db / 20)
    wp_, ws_ = 1 / dp, 1 / ds
    if m in ("remez", "firls"):
        if r == D.LPF: bands, des, w = [0, fp[0], fs_[0], nyq], [1, 0], [wp_, ws_]
        elif r == D.HPF: bands, des, w = [0, fs_[0], fp[0], nyq], [0, 1], [ws_, wp_]
        elif r == D.BPF: bands, des, w = [0, fs_[0], fp[0], fp[1], fs_[1], nyq], [0, 1, 0], [ws_, wp_, ws_]
        else: bands, des, w = [0, fp[0], fs_[0], fs_[1], fp[1], nyq], [1, 0, 1], [wp_, ws_, wp_]
        if m == "remez": return signal.remez(N, bands, des, weight=w, fs=fs, maxiter=200, grid_density=32)
        dd = [v for g in des for v in (g, g)]
        return signal.firls(N, bands, dd, weight=w, fs=fs)
    pz = r in (D.LPF, D.BSF)
    if m == "kaiser":
        _, beta = signal.kaiserord(spec.ah_db, tw / nyq)
        win = ("kaiser", beta)
    else:
        win = m
    return signal.firwin(N, cut, window=win, pass_zero=pz, fs=fs)


def _fir_metrics(spec, h, fp, fs_):
    """(pass-band ripple [dB p-p], worst stop-band attenuation [dB]) of a coefficient set."""
    fs = spec.fs; r = spec.response
    f = np.linspace(0, fs / 2, 6000)
    H = np.abs(signal.freqz(h, 1, worN=2 * np.pi * f / fs)[1]) + 1e-12
    db = 20 * np.log10(H)
    if r == D.LPF: pb, sb = f <= fp[0], f >= fs_[0]
    elif r == D.HPF: pb, sb = f >= fp[0], f <= fs_[0]
    elif r == D.BPF: pb, sb = (f >= fp[0]) & (f <= fp[1]), (f <= fs_[0]) | (f >= fs_[1])
    else: pb, sb = (f <= fp[0]) | (f >= fp[1]), (f >= fs_[0]) & (f <= fs_[1])
    ref = 0.5 * (np.max(db[pb]) + np.min(db[pb]))
    return float(np.max(db[pb]) - np.min(db[pb])), float(ref - np.max(db[sb]))


def design_fir(spec) -> D.Design:
    fs = spec.fs
    fp, fs_, tw = _fir_edges(spec)
    m = spec.fir_method
    notes = []
    if spec.taps:
        N = int(spec.taps)
        if N % 2 == 0: N += 1; notes.append(f"number of taps raised to {N} (odd length: linear phase type I, needed for HPF / BSF)")
    else:
        if m == "kaiser":
            N, _ = signal.kaiserord(spec.ah_db, tw / (fs / 2)); N = int(N)
        elif m in WIN_C:
            N = int(math.ceil(WIN_C[m] * fs / tw)) + 1
        else:
            N = int(math.ceil((spec.ah_db - 8) / (2.285 * 2 * math.pi * tw / fs))) + 1
        if N % 2 == 0: N += 1
        if m in ("remez", "firls"):                    # grow until the specification is met
            tol_rp = spec.ripple_db
            for _ in range(25):
                try:
                    h = _fir_h(spec, N, fp, fs_, tw)
                    rpv, att = _fir_metrics(spec, h, fp, fs_)
                    if att >= spec.ah_db - 0.2 and rpv <= tol_rp * 1.05 + 0.02: break
                except Exception: pass
                N += 2
        notes.append(f"number of taps from the specification: {N}")
    inh = {"boxcar": 21, "hann": 44, "hamming": 53, "blackman": 74}.get(m)
    if inh and inh < spec.ah_db:
        notes.append(f"the {FIR_NAMES[m]} cannot give more than about {inh} dB stop-band attenuation (requested {spec.ah_db:g} dB): "
                     "use Kaiser, Blackman or equiripple")
    h = np.asarray(_fir_h(spec, N, fp, fs_, tw), float)
    if len(h) < 3 or not np.all(np.isfinite(h)): raise ValueError("FIR design failed (try more taps or a wider transition)")
    G = 10 ** (spec.gain_db / 20)
    fmt = spec.dig_fmt
    S = 1.0
    if fmt in FRAC:                                   # Q1.15 / Q1.31: |h| < 1, the power-of-two scale goes into G
        mx = float(np.max(np.abs(h)))
        S = 2.0 ** math.ceil(math.log2(mx + 1e-12)) if mx >= 1 else 1.0
    hn = h / S; G *= S
    F = {"Q15": 15, "Q31": 31}.get(fmt)
    hq = np.array([float(np.float32(v)) if fmt == "float32" else (float(v) if fmt == "float64" else
                   float(np.clip(round(v * 2 ** F) / 2 ** F, -1.0, 1.0 - 2.0 ** -F))) for v in hn])
    st = D.Stage(f"FIR {FIR_NAMES[m]}: {N} taps (linear phase, group delay {(N-1)/2:g} samples = {fl.fmt_si((N-1)/2/fs,'s')})", "DIG_FIR",
                 [], [], 0.0, 0.0, 1.0, extra={"h_ideal": hn, "h_q": hq, "G": G, "taps": N})
    f_ref = (spec.f2 - spec.f0) if D._bp(spec) else spec.f0
    notes += [f"FIR {FIR_NAMES[m]}, fs = {fl.fmt_si(fs,'Hz')}, {N} taps, symmetric coefficients (linear phase), constant group delay {(N-1)/2:g} samples",
              f"coefficients: {fmt}" + (f" (Q1.{F}: value = integer / 2^{F}; scale 2^{int(math.log2(S))} is in the output gain G)" if fmt in FRAC else ""),
              "pass edge(s) F = end of the pass-band, Fs = start of the stop-band; ripple = peak-to-peak in the pass-band"]
    d = D.Design(spec, N - 1, f_ref, spec.f0, [st], 1.0, 1, notes)
    d.digital = DigInfo(fs, fmt, 1, "fir")
    return d


def fir_taps(d, ideal=False):
    st = d.stages[0]
    return (st.extra["h_ideal"] if ideal else st.extra["h_q"]), st.extra["G"]


def fir_response(d, f, ideal=False):
    h, g = fir_taps(d, ideal)
    return g * signal.freqz(h, 1, worN=2 * np.pi * np.asarray(f, float) / d.digital.fs)[1]


def verify_fir(d):
    sp = d.spec; fs = d.digital.fs; N = d.order + 1
    fp, fs_, tw = _fir_edges(sp)
    nyq = fs / 2 * (1 - 1e-4)
    f = np.unique(np.concatenate([np.logspace(math.log10(fs / 5000), math.log10(nyq), 1500), np.linspace(fs / 5000, nyq, 4000)]))
    ic, ac = fir_response(d, f, True), fir_response(d, f, False)
    ideal, act = D._db(ic), D._db(ac)
    r = sp.response
    if r == D.LPF: pb, sb = f <= fp[0], f >= fs_[0]
    elif r == D.HPF: pb, sb = f >= fp[0], f <= fs_[0]
    elif r == D.BPF: pb, sb = (f >= fp[0]) & (f <= fp[1]), (f <= fs_[0]) | (f >= fs_[1])
    else: pb, sb = (f <= fp[0]) | (f >= fp[1]), (f >= fs_[0]) & (f <= fs_[1])
    lv = lambda a: 0.5 * (np.max(a[pb]) + np.min(a[pb]))
    rows, ok = [], True
    rows.append(("Pass-band level, centre of the ripple (float64 / actual format)", f"{lv(ideal):+.3f} dB / {lv(act):+.3f} dB",
                 "OK" if abs(lv(ideal) - lv(act)) < 0.3 else "CHECK"))
    rip = lambda a: float(np.max(a[pb]) - np.min(a[pb]))
    st = "OK" if rip(act) <= sp.ripple_db * 1.15 + 0.02 else ("CHECK" if rip(act) <= sp.ripple_db * 2 + 0.1 else "FAIL"); ok &= st != "FAIL"
    rows.append((f"Pass-band ripple p-p (spec {sp.ripple_db:g} dB; ideal / actual)", f"{rip(ideal):.3f} dB / {rip(act):.3f} dB", st))
    att = lambda a: float(lv(a) - np.max(a[sb]))
    st = "OK" if att(act) >= sp.ah_db - 0.3 else ("CHECK" if att(act) >= sp.ah_db - 3 else "FAIL"); ok &= st != "FAIL"
    rows.append((f"Stop-band attenuation (spec >= {sp.ah_db:g} dB; ideal / actual)", f"{att(ideal):.1f} dB / {att(act):.1f} dB", st))
    rows.append(("Group delay (constant)", f"{(N-1)/2:g} samples = {fl.fmt_si((N-1)/2/fs,'s')}", "OK"))
    mask = ideal > lv(ideal) - 40
    dev = float(np.max(np.abs(act[mask] - ideal[mask])))
    st = "OK" if dev < 0.3 else ("CHECK" if dev < 1.5 else "FAIL"); ok &= st != "FAIL"
    rows.append((f"Coefficient quantisation: max deviation (down to -40 dB)", f"{dev:.3f} dB  ({d.digital.fmt})", st))
    return D.Verdict(f, ideal, act, None, ic, ac, None, rows, ok)


def export_fir(d) -> str:
    sp = d.spec; fmt = d.digital.fmt; fs = d.digital.fs
    h, G = fir_taps(d); N = len(h)
    L = [f"# FIR {FIR_NAMES[sp.fir_method]} {sp.response}, {N} taps (linear phase, symmetric), fs = {fs:g} Hz, coefficients: {fmt}",
         "# y[n] = GAIN * sum_k h[k] * x[n-k]", f"# group delay = {(N-1)/2:g} samples", "", "# CSV: k,h[k]", "k,h"]
    for k, v in enumerate(h): L.append(f"{k},{v:.12g}")
    L.append(f"gain,{G:.12g}")
    if fmt in FRAC:
        F = {"Q15": 15, "Q31": 31}[fmt]
        L += ["", f"# integers (Q1.{F}: value = integer / {2**F})", "k,h_int"] + [f"{k},{int(round(v * 2 ** F))}" for k, v in enumerate(h)]
    L += ["", "// ---------------- C (Arduino / ESP32) ----------------", "#include <stdint.h>", f"#define NTAPS {N}"]
    if fmt in FRAC:
        ct = "int16_t" if fmt == "Q15" else "int32_t"; F = {"Q15": 15, "Q31": 31}[fmt]
        L.append(f"const {ct} H[NTAPS] = {{")
        L += ["  " + ", ".join(str(int(round(v * 2 ** F))) for v in h[i:i + 8]) + "," for i in range(0, N, 8)]
        L += ["};", f"const float GAIN = {_cf(G)};", f"static {ct} buf[NTAPS]; static int pos = 0;",
              f"float filter_sample({ct} x) {{   // x: integer sample, 64-bit accumulator",
              "  buf[pos] = x; int64_t acc = 0; int j = pos;",
              "  for (int k = 0; k < NTAPS; k++) { acc += (int64_t)H[k] * buf[j]; if (--j < 0) j = NTAPS - 1; }",
              "  if (++pos >= NTAPS) pos = 0;",
              f"  return GAIN * (float)(acc >> {F});", "}"]
    else:
        ct = "float" if fmt == "float32" else "double"; sf = "f" if fmt == "float32" else ""
        L.append(f"const {ct} H[NTAPS] = {{")
        L += ["  " + ", ".join(f"{_cf(v)[:-1]}{sf}" for v in h[i:i + 6]) + "," for i in range(0, N, 6)]
        L += ["};", f"const {ct} GAIN = {_cf(G)};", f"static {ct} buf[NTAPS]; static int pos = 0;",
              f"{ct} filter_sample({ct} x) {{",
              f"  buf[pos] = x; {ct} acc = 0; int j = pos;",
              "  for (int k = 0; k < NTAPS; k++) { acc += H[k] * buf[j]; if (--j < 0) j = NTAPS - 1; }",
              "  if (++pos >= NTAPS) pos = 0;", "  return GAIN * acc;", "}"]
    return "\n".join(L) + "\n"


def draw_fir(st):
    from matplotlib.figure import Figure
    h = st.extra["h_q"]; fig = Figure(figsize=(7.6, 3.0)); ax = fig.add_subplot(111)
    ax.stem(np.arange(len(h)), h, basefmt="k-", markerfmt="C0.", linefmt="C0-")
    ax.set_xlabel("tap k"); ax.set_ylabel("h[k]"); ax.grid(True, alpha=0.3)
    ax.set_title(st.title, fontsize=9, loc="left"); fig.subplots_adjust(bottom=0.2, top=0.88)
    return _Fig(fig)
