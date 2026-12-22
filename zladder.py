"""Synthesis of doubly terminated LC ladders with finite transmission zeros (elliptic / Chebyshev II), odd order.
Normalised prototype: w = 1 rad/s reference, R = 1 ohm.   Arms ('pi' topology = shunt C first):
    ('shC', c)          shunt capacitor
    ('serLC', l, c)     series arm: L parallel C            (resonates at the transmission zero)
'T' topology (dual): ('serL', l) and ('shLC', l, c)  (shunt arm: L in series with C to ground)."""
import itertools
import numpy as np
import mpmath as mp
from scipy import signal

mp.mp.dps = 40


# ------------------------------------------------------------------ small polynomial toolbox (ascending, mpf)
def _padd(a, b):
    n = max(len(a), len(b)); return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]
def _pneg(a): return [-x for x in a]
def _pmul(a, b):
    r = [mp.mpf(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] += x * y
    return r
def _ptrim(a, tol=None):
    a = list(a)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a
def _pdiv(a, b):
    a = list(a); db = len(b) - 1
    if len(a) - 1 < db: return [mp.mpf(0)], a
    q = [mp.mpf(0)] * (len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        c = a[i] / b[-1]; q[i - db] = c
        for j in range(db + 1): a[i - db + j] -= c * b[j]
    return q, a[:db] if db else [mp.mpf(0)]
def _pev(a, s):
    r = mp.mpf(0) if isinstance(s, mp.mpf) else mp.mpc(0)
    for c in reversed(a): r = r * s + c
    return r
def _pder(a): return [i * a[i] for i in range(1, len(a))] or [mp.mpf(0)]
def _from_np(c): return [mp.mpf(float(np.real(x))) for x in c[::-1]]


def _prototype_polys(approx, n, rp, rs):
    if approx == "elliptic":
        z, p, k = signal.ellipap(n, rp, rs)
    else:
        z, p, k = signal.cheb2ap(n, rs)
    E = _from_np(np.poly(p)); P = _from_np(np.poly(z)) if len(z) else [mp.mpf(1)]
    P = [mp.mpf(float(k)) * x for x in P]
    om = sorted(abs(float(np.imag(x))) for x in z if np.imag(x) > 0)
    return E, P, om


def _reflection_F0(E, P, n, approx):
    """monic F0 with |S11|^2 = |F0|^2 / |E|^2 (odd n)."""
    if approx != "elliptic":
        return [mp.mpf(0)] * n + [mp.mpf(1)]
    neg = lambda a: [x * (-1) ** i for i, x in enumerate(a)]
    Q = _padd(_pmul(E, neg(E)), _pneg(_pmul(P, neg(P))))          # even polynomial in s
    q = [Q[2 * j] * (-1) ** j for j in range((len(Q) + 1) // 2)]  # in x = w^2
    dq = _pder(q); ddq = _pder(dq)
    cand = np.roots([float(c) for c in dq[::-1]])
    cand = [float(np.real(c)) for c in cand if abs(np.imag(c)) < 1e-6 and np.real(c) > 1e-9]
    cand.sort(key=lambda x: abs(float(_pev(q, mp.mpf(x)))))
    xs = cand[: (n - 1) // 2]
    ref = []
    for x in xs:
        xm = mp.mpf(x)
        for _ in range(30):
            xm = xm - _pev(dq, xm) / _pev(ddq, xm)
        ref.append(xm)
    F0 = [mp.mpf(0), mp.mpf(1)]
    for x in ref:
        F0 = _pmul(F0, [x, mp.mpf(0), mp.mpf(1)])
    return F0


def _extract(Nn, Dd, order):
    """zero-shifting extraction for the zero frequencies in `order`; returns arms or None."""
    arms = []; s_poly = [mp.mpf(0), mp.mpf(1)]
    for w in order:
        w = mp.mpf(w); jw = mp.mpc(0, w)
        Yz = _pev(Nn, jw) / _pev(Dd, jw)
        C = Yz.imag / w
        if C <= 0: return None
        N2 = _padd(Nn, _pneg(_pmul(_pmul(Dd, s_poly), [C])))
        M, rem = _pdiv(N2, [w * w, mp.mpf(0), mp.mpf(1)])
        a = (_pev(Dd, jw) / (_pev(M, jw) * jw)).real
        if a <= 0: return None
        Tn, rem2 = _pdiv(_padd(Dd, _pneg(_pmul(_pmul([a], s_poly), M))), [w * w, mp.mpf(0), mp.mpf(1)])
        c2 = 1 / a; l2 = 1 / (w * w * c2)
        arms.append(("shC", float(C))); arms.append(("serLC", float(l2), float(c2)))
        Nn, Dd = _ptrim(M), _ptrim(Tn)
    if len(Nn) != 2 or len(Dd) != 1: return None
    cn = Nn[1] / Dd[0]; g = Nn[0] / Dd[0]
    if cn <= 0 or abs(g - 1) > 1e-4: return None
    arms.append(("shC", float(cn)))
    return arms


def synth(approx, n, rp=0.5, rs=40.0, topology="pi"):
    """returns the arms list of the best (smallest element spread) zero ordering."""
    if n % 2 == 0 or n < 3:
        raise ValueError("passive Chebyshev II / elliptic ladders: odd orders only (3, 5, 7, ...)")
    E, P, zer = _prototype_polys(approx, n, rp, rs)
    F0 = _reflection_F0(E, P, n, approx)
    Nn = _padd(E, F0); Dd = _padd(E, _pneg(F0)); Dd = _ptrim(Dd)
    best = None
    for perm in itertools.permutations(zer):
        try:
            arms = _extract(Nn, Dd, perm)
        except Exception:
            arms = None
        if arms is None: continue
        vals = [v for a in arms for v in a[1:]]
        sp = max(vals) / min(vals)
        if best is None or sp < best[0]: best = (sp, arms)
    if best is None:
        raise ValueError("no positive-element ladder found for this specification")
    arms = best[1]
    if topology.lower() == "t":
        arms = [("serL", a[1]) if a[0] == "shC" else ("shLC", a[2], a[1]) for a in arms]
        # dual of parallel (l, c) series arm = series (L=c, C=l) shunt arm
        arms = [("serL", a[1]) if a[0] == "serL" else ("shLC", a[1], a[2]) for a in arms]
    return arms


def arms_response(arms, w, r_src=1.0, r_load=1.0):
    """S21 of the normalised ladder at angular frequencies w (rad/s), element values in R=1, w=1 units."""
    w = np.atleast_1d(np.asarray(w, float)); s = 1j * w
    A = np.ones_like(s); B = np.zeros_like(s); C = np.zeros_like(s); D = np.ones_like(s)
    def mul(Z=None, Yv=None):
        nonlocal A, B, C, D
        if Z is not None:
            B, D = A * Z + B, C * Z + D
        else:
            A, C = A + B * Yv, C + D * Yv
    for a in arms:
        if a[0] == "shC": mul(Yv=s * a[1])
        elif a[0] == "serL": mul(Z=s * a[1])
        elif a[0] == "serLC": mul(Z=1 / (1 / (s * a[1]) + s * a[2]))
        elif a[0] == "shLC": mul(Yv=1 / (s * a[1] + 1 / (s * a[2])))
    h = r_load / (A * r_load + B + C * r_src * r_load + D * r_src)
    return 2 * h * np.sqrt(r_src / r_load)
