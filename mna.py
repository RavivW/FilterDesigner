"""mna.py - tiny linear circuit solver (modified nodal analysis) used to verify designs.

netlist: list of tuples
  ("R", n1, n2, ohm)   ("C", n1, n2, farad)   ("L", n1, n2, henry)
  ("V", n_plus, 0, 1)           the single AC source (amplitude 1) - named node "in" is usual
  ("OA", out, n_plus, n_minus)  op-amp, output referenced to ground; ideal if gbw is None
Node "0" (or 0) is ground.  Op-amp model: A(s) = A0/(1+s/wp) with A0 = 1e5, wp = 2*pi*GBW/A0.
"""
from __future__ import annotations
import numpy as np


def solve_ac(netlist, freqs_hz, out_node, gbw_hz=None, a0=1e5):
    nodes = {}
    def idx(n):
        n = str(n)
        if n in ("0", "gnd", "GND"):
            return -1
        if n not in nodes:
            nodes[n] = len(nodes)
        return nodes[n]
    for el in netlist:
        for n in el[1:3] if el[0] != "OA" else el[1:4]:
            idx(n)
    n_nodes = len(nodes)
    n_oa = sum(1 for e in netlist if e[0] == "OA")
    n_v = sum(1 for e in netlist if e[0] == "V")
    size = n_nodes + n_oa + n_v
    freqs = np.atleast_1d(np.asarray(freqs_hz, float))
    out = np.empty(len(freqs), complex)
    io = idx(out_node)
    for fi, f in enumerate(freqs):
        s = 2j * np.pi * f
        M = np.zeros((size, size), complex)
        b = np.zeros(size, complex)
        k_oa = n_nodes; k_v = n_nodes + n_oa
        for el in netlist:
            t = el[0]
            if t in ("R", "C", "L"):
                a, c, val = idx(el[1]), idx(el[2]), el[3]
                y = 1 / val if t == "R" else (s * val if t == "C" else 1 / (s * val if f > 0 else 1e-30))
                if a >= 0: M[a, a] += y
                if c >= 0: M[c, c] += y
                if a >= 0 and c >= 0: M[a, c] -= y; M[c, a] -= y
            elif t == "V":
                p = idx(el[1])
                if p >= 0: M[p, k_v] += 1; M[k_v, p] += 1
                b[k_v] = 1; k_v += 1
            elif t == "OA":
                o, p, m = idx(el[1]), idx(el[2]), idx(el[3])
                if o >= 0: M[o, k_oa] += 1          # output current injected into node
                if gbw_hz is None:                  # ideal: v+ = v-
                    if p >= 0: M[k_oa, p] += 1
                    if m >= 0: M[k_oa, m] -= 1
                else:                               # v_out - A(s)(v+ - v-) = 0
                    A = a0 / (1 + s / (2 * np.pi * gbw_hz / a0))
                    if o >= 0: M[k_oa, o] += 1
                    if p >= 0: M[k_oa, p] -= A
                    if m >= 0: M[k_oa, m] += A
                k_oa += 1
        x = np.linalg.solve(M, b)
        out[fi] = x[io]
    return out
