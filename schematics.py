"""schematics.py - principle schematics (schemdraw) for every stage kind of designer.py.
draw_stage(stage) -> schemdraw.Drawing ; png_bytes(stage) -> bytes."""
from __future__ import annotations
import schemdraw
import schemdraw.elements as elm
schemdraw.use("matplotlib")


def _l(st, name):
    try:
        return f"{name}\n{st.comp(name).text()}"
    except StopIteration:
        return name


def _buffer(d, st, p):
    """non-inverting stage: signal enters the '+' pin at point p (already on the drawing);
    returns (op, out_end) after drawing the output and the gain network (Ra/Rb or follower)."""
    d += elm.Line().at(p).right().length(2.0)
    op = elm.Opamp().flip().anchor("in2").at(d.here)
    d += op
    d += elm.Line().at(op.out).right().length(2.2)
    d += elm.Dot(); oe = d.here
    d += elm.Dot(open=True).label("Vout", "right")
    has = any(c.name == "Ra" for c in st.comps)
    d += elm.Line().at(op.in1).left().length(0.4)
    d += elm.Dot(); m = d.here
    if has:
        d.push()
        d += elm.Resistor().down().label(_l(st, "Rb"), loc="bottom")
        d += elm.Ground()
        d.pop()
        d += elm.Line().down().length(0.7)
        d += elm.Resistor().right().tox(oe.x).label(_l(st, "Ra"), loc="bottom")
        d += elm.Line().up().toy(oe.y)
    else:
        d += elm.Line().down().length(1.0)
        d += elm.Line().right().tox(oe.x)
        d += elm.Line().up().toy(oe.y)
    return op, oe


def _sk_lpf(st):
    d = schemdraw.Drawing(show=False)
    d += elm.Dot(open=True).label("Vin", "left")
    d += elm.Resistor().right().label(_l(st, "R1"))
    d += elm.Dot(); n1 = d.here
    d += elm.Resistor().right().label(_l(st, "R2"))
    d += elm.Dot(); p = d.here
    d.push()
    d += elm.Capacitor().down().label(_l(st, "C2"))
    d += elm.Ground()
    d.pop()
    op, oe = _buffer(d, st, p)
    d += elm.Line().at(n1).up().length(1.8)
    d += elm.Capacitor().right().tox(oe.x).label(_l(st, "C1"), loc="top")
    d += elm.Line().down().toy(oe.y)
    return d


def _sk_hpf(st):
    d = schemdraw.Drawing(show=False)
    d += elm.Dot(open=True).label("Vin", "left")
    d += elm.Capacitor().right().label(_l(st, "C1"))
    d += elm.Dot(); n1 = d.here
    d += elm.Capacitor().right().label(_l(st, "C2"))
    d += elm.Dot(); p = d.here
    d.push()
    d += elm.Resistor().down().label(_l(st, "R2"))
    d += elm.Ground()
    d.pop()
    op, oe = _buffer(d, st, p)
    d += elm.Line().at(n1).up().length(1.8)
    d += elm.Resistor().right().tox(oe.x).label(_l(st, "R1"), loc="top")
    d += elm.Line().down().toy(oe.y)
    return d


def _rc1(st, hp):
    d = schemdraw.Drawing(show=False)
    d += elm.Dot(open=True).label("Vin", "left")
    if not hp:
        d += elm.Resistor().right().label(_l(st, "R1"))
        d += elm.Dot(); p = d.here
        d.push(); d += elm.Capacitor().down().label(_l(st, "C1")); d += elm.Ground(); d.pop()
    else:
        d += elm.Capacitor().right().label(_l(st, "C1"))
        d += elm.Dot(); p = d.here
        d.push(); d += elm.Resistor().down().label(_l(st, "R1")); d += elm.Ground(); d.pop()
    _buffer(d, st, p)
    return d


def _mfb_lpf(st):
    d = schemdraw.Drawing(show=False)
    d += elm.Dot(open=True).label("Vin", "left")
    d += elm.Resistor().right().label(_l(st, "R1"))
    d += elm.Dot(); n1 = d.here
    d += elm.Capacitor().down().label(_l(st, "C1"))
    d += elm.Ground()
    d += elm.Resistor().at(n1).right().label(_l(st, "R2"))
    d += elm.Dot(); m = d.here
    op = elm.Opamp().anchor("in1").at(m)
    d += op
    d += elm.Line().at(op.in2).left().length(0.5)
    d += elm.Line().down().length(0.6)
    d += elm.Ground()
    d += elm.Line().at(op.out).right().length(2.2)
    d += elm.Dot(); oe = d.here
    d += elm.Dot(open=True).label("Vout", "right")
    d += elm.Line().at(m).up().length(1.4)
    d += elm.Capacitor().right().tox(oe.x).label(_l(st, "C2"), loc="top")
    d += elm.Line().down().toy(oe.y)
    d += elm.Line().at(n1).up().length(2.9)
    d += elm.Resistor().right().tox(oe.x + 0.0).label(_l(st, "R3"), loc="top")
    d += elm.Line().down().toy(oe.y + 1.4)
    return d


def _mfb_bp(st):
    d = schemdraw.Drawing(show=False)
    d += elm.Dot(open=True).label("Vin", "left")
    d += elm.Resistor().right().label(_l(st, "R1"))
    d += elm.Dot(); n1 = d.here
    d += elm.Resistor().down().label(_l(st, "R2"))
    d += elm.Ground()
    d += elm.Capacitor().at(n1).right().label(_l(st, "C1"))
    d += elm.Dot(); m = d.here
    op = elm.Opamp().anchor("in1").at(m)
    d += op
    d += elm.Line().at(op.in2).left().length(0.5)
    d += elm.Line().down().length(0.6)
    d += elm.Ground()
    d += elm.Line().at(op.out).right().length(2.2)
    d += elm.Dot(); oe = d.here
    d += elm.Dot(open=True).label("Vout", "right")
    d += elm.Line().at(m).up().length(1.4)
    d += elm.Resistor().right().tox(oe.x).label(_l(st, "R3"), loc="top")
    d += elm.Line().down().toy(oe.y)
    d += elm.Line().at(n1).up().length(2.9)
    d += elm.Capacitor().right().tox(oe.x).label(_l(st, "C2"), loc="top")
    d += elm.Line().down().toy(oe.y + 1.4)
    return d


def _mfb_hpf(st):
    d = schemdraw.Drawing(show=False)
    d += elm.Dot(open=True).label("Vin", "left")
    d += elm.Capacitor().right().label(_l(st, "C1"))
    d += elm.Dot(); n1 = d.here
    d += elm.Resistor().down().label(_l(st, "R1"))
    d += elm.Ground()
    d += elm.Capacitor().at(n1).right().label(_l(st, "C2"))
    d += elm.Dot(); m = d.here
    op = elm.Opamp().anchor("in1").at(m)
    d += op
    d += elm.Line().at(op.in2).left().length(0.5)
    d += elm.Line().down().length(0.6)
    d += elm.Ground()
    d += elm.Line().at(op.out).right().length(2.2)
    d += elm.Dot(); oe = d.here
    d += elm.Dot(open=True).label("Vout", "right")
    d += elm.Line().at(m).up().length(1.4)
    d += elm.Resistor().right().tox(oe.x).label(_l(st, "R2"), loc="top")
    d += elm.Line().down().toy(oe.y)
    d += elm.Line().at(n1).up().length(2.9)
    d += elm.Capacitor().right().tox(oe.x).label(_l(st, "C3"), loc="top")
    d += elm.Line().down().toy(oe.y + 1.4)
    return d


def _tia_lpf(st):
    d = schemdraw.Drawing(show=False)
    d += elm.Dot(open=True).label("Vin", "left")
    d += elm.Resistor().right().label(_l(st, "RI"))
    d += elm.Dot(); vn = d.here
    op = elm.Opamp().anchor("in1").at(vn)
    d += op
    d += elm.Line().at(op.in2).left().length(0.5)
    d += elm.Line().down().length(0.6)
    d += elm.Ground()
    d += elm.Line().at(op.out).right().length(0.6)
    d += elm.Dot(); va = d.here
    d += elm.Resistor().right().label(_l(st, "RO"))
    d += elm.Dot(); vo = d.here
    d.push()
    d += elm.Capacitor().down().label(_l(st, "CO"))
    d += elm.Ground()
    d.pop()
    d += elm.Line().right().length(1.0)
    d += elm.Dot(open=True).label("Vout", "right")
    d += elm.Line().at(vn).up().length(1.2)
    d += elm.Capacitor().right().tox(va.x).label(_l(st, "CF"), loc="top")
    d += elm.Line().down().toy(va.y)
    d += elm.Line().at(vn).up().length(2.6)
    d += elm.Resistor().right().tox(vo.x).label(_l(st, "RF"), loc="top")
    d += elm.Line().down().toy(vo.y)
    return d


def _tia_hpf(st):
    d = schemdraw.Drawing(show=False)
    d += elm.Dot(open=True).label("Vin", "left")
    d += elm.Capacitor().right().label(_l(st, "Cin"))
    d += elm.Dot(); vn = d.here
    op = elm.Opamp().anchor("in1").at(vn)
    d += op
    d += elm.Line().at(op.in2).left().length(0.5)
    d += elm.Line().down().length(0.6)
    d += elm.Ground()
    d += elm.Line().at(op.out).right().length(0.6)
    d += elm.Dot(); va = d.here
    d += elm.Capacitor().right().label(_l(st, "CO"))
    d += elm.Dot(); vo = d.here
    d.push()
    d += elm.Resistor().down().label(_l(st, "RO"))
    d += elm.Ground()
    d.pop()
    d += elm.Line().right().length(1.0)
    d += elm.Dot(open=True).label("Vout", "right")
    d += elm.Line().at(vn).up().length(1.2)
    d += elm.Resistor().right().tox(va.x).label(_l(st, "R1"), loc="top")
    d += elm.Line().down().toy(va.y)
    d += elm.Line().at(vn).up().length(2.6)
    d += elm.Capacitor().right().tox(vo.x).label(_l(st, "CF"), loc="top")
    d += elm.Line().down().toy(vo.y)
    return d



def _sv(st, summer=True):
    """state-variable (KHN) biquad + summing amplifier, drawn as four op-amp blocks joined by named nets."""
    d = schemdraw.Drawing(show=False)

    def flag(name, side, at=None):
        e = elm.Dot(open=True).label(name, side)
        return e.at(at) if at is not None else e

    def amp_out(op, label):
        d.add(elm.Line().at(op.out).right().length(1.8))
        d.add(elm.Dot().label(label, "right"))
        return d.here

    # ---- A1: HP = -R2/R1 Vin - R2/R3 LP + (1+R2/(R1||R3)) Rb/(Ra+Rb) BP
    y = 0
    d.add(flag("Vin", "left", (0, y)))
    d.add(elm.Resistor().right().label(_l(st, "R1")))
    d.add(elm.Dot()); n1 = d.here
    op = elm.Opamp().anchor("in1").at(n1); d.add(op)
    d.add(elm.Line().at(op.in2).left().length(0.5)); d.add(elm.Dot()); pa = d.here
    d.push(); d.add(elm.Resistor().down().label(_l(st, "Rb"), loc="bottom")); d.add(elm.Ground()); d.pop()
    d.add(elm.Resistor().left().label(_l(st, "Ra"), loc="bottom")); d.add(flag("BP", "left"))
    oe = amp_out(op, "HP (Vout)" if (not summer and st.extra.get("hp")) else "HP")
    d.add(elm.Line().at(n1).up().length(2.0)); d.add(elm.Dot()); j = d.here
    d.add(elm.Resistor().right().tox(oe[0]).label(_l(st, "R2"), loc="top")); d.add(elm.Line().down().toy(oe[1]))
    d.add(elm.Resistor().at(j).left().label(_l(st, "R3"), loc="top")); d.add(flag("LP", "left"))

    def integrator(y, fin, rin, cap, fout):
        d.add(flag(fin, "left", (0, y)))
        d.add(elm.Resistor().right().label(_l(st, rin)))
        d.add(elm.Dot()); n = d.here
        op = elm.Opamp().anchor("in1").at(n); d.add(op)
        d.add(elm.Line().at(op.in2).left().length(0.5)); d.add(elm.Line().down().length(0.5)); d.add(elm.Ground())
        oe = amp_out(op, "LP (Vout)" if (not summer and fout == "LP" and not st.extra.get("hp")) else fout)
        d.add(elm.Line().at(n).up().length(1.3))
        d.add(elm.Capacitor().right().tox(oe[0]).label(_l(st, cap), loc="top")); d.add(elm.Line().down().toy(oe[1]))

    integrator(-8.5, "HP", "R4", "C1", "BP")
    integrator(-16.5, "BP", "R5", "C2", "LP")

    if not summer:
        return d
    # ---- A4: summing amplifier  Vout = -R8 (HP/R6 + LP/R7)
    y = -24.5
    d.add(flag("HP", "left", (0, y)))
    d.add(elm.Resistor().right().label(_l(st, "R6")))
    d.add(elm.Dot()); n4 = d.here
    op = elm.Opamp().anchor("in1").at(n4); d.add(op)
    d.add(elm.Line().at(op.in2).left().length(0.5)); d.add(elm.Line().down().length(0.5)); d.add(elm.Ground())
    d.add(elm.Line().at(op.out).right().length(1.8)); d.add(elm.Dot(open=True).label("Vout", "right")); oe = d.here
    d.add(elm.Line().at(n4).up().length(1.7)); d.add(elm.Dot()); j2 = d.here
    d.add(elm.Resistor().left().label(_l(st, "R7"), loc="top")); d.add(flag("LP", "left"))
    d.add(elm.Line().at(j2).up().length(1.1))
    d.add(elm.Resistor().right().tox(oe[0]).label(_l(st, "R8"), loc="top")); d.add(elm.Line().down().toy(oe[1]))
    return d



def _oa1(st):
    """single op-amp notch biquad (see designer.design_oa1)."""
    hp = st.extra.get("hp", False)
    d = schemdraw.Drawing(show=False)
    d += elm.Dot(open=True).label("Vin", "left")
    d += elm.Line().right().length(1.0)
    d += elm.Dot(); vb = d.here
    d += elm.Resistor().right().length(2.6).label(_l(st, "R1"), loc="top")
    d += elm.Dot(); a = d.here
    d.push()
    d += elm.Line().down().length(1.5)
    d += elm.Resistor().down().length(1.6).label(_l(st, "R3"), loc="bottom")
    d += elm.Ground()
    d.pop()
    d += elm.Capacitor().right().length(2.6).label(_l(st, "C1"), loc="top")
    d += elm.Dot(); m = d.here
    d += elm.Line().right().length(0.6)
    op = elm.Opamp().anchor("in1")
    d += op
    d += elm.Line().at(op.out).right().length(0.7)
    d += elm.Dot(); vo = d.here
    d += elm.Line().right().length(0.8)
    d += elm.Dot(open=True).label("Vout", "right")
    # R2 feedback (inverting input -> output)
    d += elm.Line().at(m).up().length(3.2)
    d += elm.Resistor().right().tox(vo.x).label(_l(st, "R2"), loc="top")
    d += elm.Line().down().toy(vo.y)
    # C2 feedback (node a -> output)
    d += elm.Line().at(a).up().length(4.6)
    d += elm.Capacitor().right().tox(vo.x).label(_l(st, "C2"), loc="top")
    d += elm.Line().down().toy(3.2)
    # notch element Cn / Rn  (input -> inverting node)
    d += elm.Line().at(m).up().length(1.8)
    d += elm.Dot()
    nm = "Rn" if hp else "Cn"
    el = elm.Resistor() if hp else elm.Capacitor()
    d += el.left().length(2.0).label(_l(st, nm), loc="top")
    d += elm.Line().left().tox(vb.x)
    d += elm.Line().down().toy(vb.y)
    # non-inverting input: divider Rb1/Rb2 from Vin
    d += elm.Resistor().at(vb).down().toy(op.in2.y).label(_l(st, "Rb1"), loc="bottom")
    d += elm.Dot(); p = d.here
    d.push()
    d += elm.Resistor().down().length(1.8).label(_l(st, "Rb2"), loc="bottom")
    d += elm.Ground()
    d.pop()
    d += elm.Line().right().tox(op.in2.x)
    return d


def _tt(st):
    """single op-amp bridged twin-T notch with bootstrap (positions 1..8, see designer._TT_NAMES)."""
    hp = st.extra.get("hp", False)
    import designer as _D
    names = _D._TT_NAMES[hp]; types = _D._TT_HPN if hp else _D._TT_LPN

    def part(i):
        return elm.Resistor() if types[i] == "R" else elm.Capacitor()
    d = schemdraw.Drawing(show=False)
    d += elm.Dot(open=True).label("Vin", "left")
    d += elm.Line().right().length(1.0)
    d += elm.Dot(); x0 = d.here
    d += elm.Line().up().length(2.6)
    d += part(0).right().length(3.0).label(_l(st, names[0]), loc="top")
    d += elm.Dot(); a = d.here
    d += part(1).right().length(3.0).label(_l(st, names[1]), loc="top")
    d += elm.Line().down().length(2.6); pnode = d.here
    d += elm.Line().at(x0).down().length(2.6)
    d += part(3).right().length(3.0).label(_l(st, names[3]), loc="bottom")
    d += elm.Dot(); b = d.here
    d.push()
    d += part(5).down().length(2.0).label(_l(st, names[5]), loc="bottom")
    d += elm.Ground()
    d.pop()
    d += part(4).right().length(3.0).label(_l(st, names[4]), loc="bottom")
    d += elm.Line().up().length(2.6)
    d += elm.Dot(); p = d.here
    # shunt elements at p (positions 7 and 8)
    d += elm.Line().right().length(1.6)
    d += elm.Dot()
    d.push()
    d += part(6).down().length(2.0).label(_l(st, names[6]), loc="left")
    d += elm.Ground()
    d.pop()
    d += elm.Line().right().length(2.6)
    d += elm.Dot()
    d.push()
    d += part(7).down().length(2.0).label(_l(st, names[7]), loc="bottom")
    d += elm.Ground()
    d.pop()
    op, oe = _buffer(d, st, d.here)
    # bootstrap capacitor/resistor (position 3): node a -> output
    d += elm.Line().at(a).up().length(2.4)
    d += part(2).right().tox(oe.x).label(_l(st, names[2]), loc="top")
    d += elm.Line().down().toy(oe.y)
    return d


def _ladder_z(st):
    """passive ladder with resonator arms (layout from designer.design_ladder_zero)."""
    d = schemdraw.Drawing(show=False)
    cm = {c.name: c for c in st.comps}

    def part(nm): return elm.Capacitor() if nm[0] == "C" else elm.Inductor2(loops=3)
    def lab(nm): return f"{nm}\n{cm[nm].text()}"
    d += elm.Ground()
    d += elm.SourceSin().up().label("Vs")
    d += elm.Line().right().length(0.3)
    d += elm.Resistor().right().label(f"Rs\n{st.extra['r_src']:g} Ω")
    for kind, names in st.extra["layout"]:
        if kind == "sh":
            d += elm.Dot(); d.push()
            d += part(names[0]).down().label(lab(names[0]), loc="right")
            d += elm.Ground(); d.pop()
            d += elm.Line().right().length(1.8)
        elif kind == "ser":
            d += part(names[0]).right().length(2.6).label(lab(names[0]), loc="top")
        elif kind == "serpar":
            d += elm.Dot(); start = d.here
            xend = start.x + 4.2
            d.push()
            d += elm.Line().up().length(1.4)
            d += part(names[0]).right().label(lab(names[0]), loc="top")
            d += elm.Line().right().tox(xend)
            d += elm.Line().down().length(1.4); end = d.here
            d.pop(); d.push()
            d += elm.Line().down().length(1.4)
            d += part(names[1]).right().label(lab(names[1]), loc="bottom")
            d += elm.Line().right().tox(xend)
            d += elm.Line().up().length(1.4)
            d.pop()
            d += elm.Dot().at(end)
            d += elm.Line().right().length(1.1)
        elif kind == "serser":
            d += part(names[0]).right().length(2.4).label(lab(names[0]), loc="top")
            d += part(names[1]).right().length(2.4).label(lab(names[1]), loc="top")
        elif kind == "shpar":
            d += elm.Dot(); d.push()
            d += elm.Line().down().length(1.3); j1 = d.here
            d += elm.Dot(); d.push()
            d += elm.Line().left().length(1.0)
            d += part(names[0]).down().length(2.2).label(lab(names[0]), loc="left")
            d += elm.Line().right().tox(j1.x)
            d.pop()
            d += elm.Line().right().length(1.0)
            d += part(names[1]).down().length(2.2).label(lab(names[1]), loc="right")
            d += elm.Line().left().tox(j1.x)
            d += elm.Dot()
            d += elm.Line().down().length(0.7)
            d += elm.Ground(); d.pop()
            d += elm.Line().right().length(3.8)
        elif kind == "shser2":                        # two series L-C branches in parallel (zero pair in a shunt arm)
            def branch(nm, side):
                e = part(nm).down().length(1.9); d.add(e)
                cx, cy = e.start.x, (e.start.y + e.end.y) / 2
                d.add(elm.Label().at((cx + (0.25 if side > 0 else -0.25), cy)).label(lab(nm), halign="left" if side > 0 else "right", valign="center"))
            d += elm.Line().right().length(1.4)
            d += elm.Dot(); d.push()
            d += elm.Line().down().length(0.7); j1 = d.here
            d += elm.Dot(); d.push()
            d += elm.Line().left().length(1.8)
            branch(names[0], -1); branch(names[1], -1)
            d += elm.Ground(); d.pop()
            d += elm.Line().right().length(1.8)
            branch(names[2], 1); branch(names[3], 1)
            d += elm.Ground(); d.pop()
            d += elm.Line().right().length(4.4)
        else:
            d += elm.Dot(); d.push()
            d += part(names[0]).down().label(lab(names[0]), loc="right")
            d += part(names[1]).down().label(lab(names[1]), loc="right")
            d += elm.Ground(); d.pop()
            d += elm.Line().right().length(1.8)
    d += elm.Dot(); d.push()
    d += elm.Resistor().down().label(f"RL\n{st.extra['r_load']:.1f} Ω", loc="bottom")
    d += elm.Ground(); d.pop()
    d += elm.Line().right().length(0.6)
    d += elm.Dot(open=True).label("Vout", "right")
    return d


def _ladder(st):
    if "layout" in st.extra:
        return _ladder_z(st)
    d = schemdraw.Drawing(show=False)
    d += elm.SourceSin().up().label("Vs")
    d += elm.Line().right().length(0.3)
    d.push()
    d += elm.Resistor().right().label(f"Rs\n{st.extra['r_src']:g} Ω")
    for c in st.comps:
        shunt = (c.name[0] in "CL") and _is_shunt(st, c)
        if shunt:
            d += elm.Dot()
            d.push()
            d += (elm.Capacitor() if c.unit == "F" else elm.Inductor2(loops=3)).down().label(f"{c.name}\n{c.text()}")
            d += elm.Ground()
            d.pop()
            d += elm.Line().right().length(0.6)
        else:
            d += (elm.Capacitor() if c.unit == "F" else elm.Inductor2(loops=3)).right().label(f"{c.name}\n{c.text()}", loc="top")
    d += elm.Dot()
    d.push()
    d += elm.Resistor().down().label(f"RL\n{st.extra['r_load']:.1f} Ω", loc="bottom")
    d += elm.Ground()
    d.pop()
    d += elm.Line().right().length(0.6)
    d += elm.Dot(open=True).label("Vout", "right")
    d.pop()
    d += elm.Line().down().length(0.1).at(d.here)   # keeps a clean anchor; source return below
    return d


def _is_shunt(st, comp):
    k = int(comp.name[1:])
    return (k % 2 == 1) if st.extra["first"] == "pi" else (k % 2 == 0)


def draw_stage(st):
    k = st.kind
    if k == "DIG_SOS":
        import digital; return digital.draw_section(st)
    if k == "DIG_FIR":
        import digital; return digital.draw_fir(st)
    if k == "DIG_GAIN":
        import digital; return digital.draw_gain(st)
    return {"SK_LPF": _sk_lpf, "SK_HPF": _sk_hpf, "MFB_LPF": _mfb_lpf, "MFB_HPF": _mfb_hpf, "MFB_BP": _mfb_bp,
            "SV": _sv, "SV3": lambda s: _sv(s, False), "TT": _tt, "OA1": _oa1, "TIA_LPF": _tia_lpf, "TIA_HPF": _tia_hpf, "RC_LPF": lambda s: _rc1(s, False), "RC_HPF": lambda s: _rc1(s, True), "LADDER": _ladder}[k](st)


def png_bytes(st, dpi=110):
    d = draw_stage(st)
    return d.get_imagedata("png")


def save_png(st, path):
    d = draw_stage(st)
    d.save(path, dpi=110)
