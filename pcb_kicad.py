"""KiCad (.kicad_pcb, format of KiCad 7/8/9) export of a microstrip filter layout from pcb.layout_rects().
F.Cu: every connected conductor (strip + its feed) as ONE filled zone polygon (no seams); B.Cu: ground plane; Edge.Cuts: board outline.
The feeds end exactly on the board edge (edge-launch connector).  Copper is drawn as graphic items (no net),
so run DRC with 'unconnected items' ignored, or add edge-launch pads on top of the feed ends."""
from __future__ import annotations
import uuid
import pcb as P


def _id(): return str(uuid.uuid4())


def _rect(layer, x0, y0, x1, y1, fill=True, w=0.0):
    return (f'  (gr_rect (start {x0:.4f} {y0:.4f}) (end {x1:.4f} {y1:.4f}) (stroke (width {w}) (type default)) '
            f'(fill {"solid" if fill else "none"}) (layer "{layer}") (tstamp {_id()}))\n')


def _union_polys(rects, eps=1e-6):
    """Union of axis-aligned rectangles (x0,y0,x1,y1) -> list of outline polygons (one per connected conductor)."""
    xs = sorted({round(v, 6) for r in rects for v in (r[0], r[2])}); ys = sorted({round(v, 6) for r in rects for v in (r[1], r[3])})
    nx, ny = len(xs) - 1, len(ys) - 1
    fill = [[False] * ny for _ in range(nx)]
    for r in rects:
        i0, i1 = xs.index(round(r[0], 6)), xs.index(round(r[2], 6)); j0, j1 = ys.index(round(r[1], 6)), ys.index(round(r[3], 6))
        for i in range(i0, i1):
            for j in range(j0, j1): fill[i][j] = True
    F = lambda i, j: 0 <= i < nx and 0 <= j < ny and fill[i][j]
    edges = {}
    for i in range(nx):
        for j in range(ny):
            if not fill[i][j]: continue
            if not F(i, j - 1): edges[(i, j)] = (i + 1, j)          # bottom edge, going +x
            if not F(i + 1, j): edges[(i + 1, j)] = (i + 1, j + 1)  # right edge, going +y
            if not F(i, j + 1): edges[(i + 1, j + 1)] = (i, j + 1)  # top edge, going -x
            if not F(i - 1, j): edges[(i, j + 1)] = (i, j)          # left edge, going -y
    polys = []
    while edges:
        a = next(iter(edges)); pts = [a]; b = edges.pop(a)
        while b != a:
            pts.append(b); b = edges.pop(b)
        # drop collinear points
        out = []
        n = len(pts)
        for k in range(n):
            p0, p1, p2 = pts[k - 1], pts[k], pts[(k + 1) % n]
            if (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]) != 0: out.append(p1)
        polys.append([(xs[i], ys[j]) for i, j in out])
    return polys


def write_kicad_pcb(d: P.PcbDesign, path: str, side_margin_mm: float | None = None, as_zone: bool = True, ports: bool = True):
    rects = P.layout_rects(d)
    xs0 = min(float(r[1]) for r in rects); xs1 = max(float(r[3]) for r in rects)
    ys0 = min(float(r[2]) for r in rects); ys1 = max(float(r[4]) for r in rects)
    h_mm = d.sub.h * 1e3
    m = side_margin_mm if side_margin_mm is not None else max(4.0, 6 * h_mm)
    # KiCad: y axis points down -> flip; put the board at a sheet-friendly offset
    ox, oy = 50.0 - xs0, 50.0 + ys1 + m
    X = lambda x: float(x) + ox
    Y = lambda y: oy - float(y)
    bx0, bx1 = X(xs0), X(xs1)
    by0, by1 = Y(ys1 + m), Y(ys0 - m)
    t_mm = max(d.sub.t * 1e3, 0.0) if getattr(d.sub, "t", 0) else 0.035
    out = ['(kicad_pcb (version 20221018) (generator "FilterDesigner")\n',
           '  (general (thickness %.4f))\n' % (h_mm + 2 * t_mm),
           '  (paper "A4")\n',
           '  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (36 "B.SilkS" user "B.Silkscreen") (37 "F.SilkS" user "F.Silkscreen") '
           '(38 "B.Mask" user) (39 "F.Mask" user) (40 "Dwgs.User" user "User.Drawings") (44 "Edge.Cuts" user) '
           '(46 "B.CrtYd" user "B.Courtyard") (47 "F.CrtYd" user "F.Courtyard") (48 "B.Fab" user) (49 "F.Fab" user))\n',
           '  (setup\n    (stackup\n      (layer "F.Cu" (type "copper") (thickness %.4f))\n'
           '      (layer "dielectric 1" (type "core") (thickness %.4f) (material "%s") (epsilon_r %.3f) (loss_tangent %.5f))\n'
           '      (layer "B.Cu" (type "copper") (thickness %.4f))\n      (copper_finish "None"))\n'
           '    (pad_to_mask_clearance 0))\n' % (t_mm, h_mm, getattr(d.sub, "name", "substrate"), d.sub.er, d.sub.tand, t_mm),
           '  (net 0 "")\n']
    # board outline
    for (a, b, c, e) in ((bx0, by0, bx1, by0), (bx1, by0, bx1, by1), (bx1, by1, bx0, by1), (bx0, by1, bx0, by0)):
        out.append(f'  (gr_line (start {a:.4f} {b:.4f}) (end {c:.4f} {e:.4f}) (stroke (width 0.1) (type default)) (layer "Edge.Cuts") (tstamp {_id()}))\n')
    out.append(_rect("B.Cu", bx0, by0, bx1, by1))                      # ground plane
    # one single filled polygon per connected conductor (overlapping pieces are merged, no seams)
    r4 = [(float(r[1]), float(r[2]), float(r[3]), float(r[4])) for r in rects]
    comps = []                                       # group rectangles into connected conductors
    for r in r4:
        hit = [c for c in comps if any(min(r[2], q[2]) - max(r[0], q[0]) > -1e-9 and min(r[3], q[3]) - max(r[1], q[1]) > -1e-9
                                       and (min(r[2], q[2]) - max(r[0], q[0]) > 1e-9 or min(r[3], q[3]) - max(r[1], q[1]) > 1e-9) for q in c)]
        merged = [r] + [q for c in hit for q in c]
        comps = [c for c in comps if c not in hit] + [merged]
    npoly = 0
    for c in comps:
        for poly in _union_polys(c):
            pts = " ".join(f"(xy {X(x):.4f} {Y(y):.4f})" for x, y in poly)
            if as_zone:
                out.append(f'  (zone (net 0) (net_name "") (layer "F.Cu") (tstamp {_id()}) (hatch none 0.5)\n'
                           f'    (connect_pads (clearance 0)) (min_thickness 0.05) (filled_areas_thickness no)\n'
                           f'    (fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5))\n'
                           f'    (polygon (pts {pts}))\n'
                           f'    (filled_polygon (layer "F.Cu") (pts {pts})))\n')
            else:
                out.append(f'  (gr_poly (pts {pts}) (stroke (width 0) (type default)) (fill solid) (layer "F.Cu") (tstamp {_id()}))\n')
            npoly += 1
    if ports:                                        # one small SMD pad at the outer end of each feed (so the EMS Sim PORTS tab is filled)
        for k, (cond, left) in enumerate(((lambda q: abs(q[0] - xs0) < 1e-6, True), (lambda q: abs(q[2] - xs1) < 1e-6, False)), 1):
            q = [r for r in r4 if cond(r)][0]
            pl = min(0.3, 0.5 * (q[2] - q[0])); pw = q[3] - q[1]
            cx = X(q[0] + pl / 2) if left else X(q[2] - pl / 2); cy = Y((q[1] + q[3]) / 2)
            out.append(f'  (footprint "Port:P{k}" (layer "F.Cu") (tstamp {_id()}) (at {cx:.4f} {cy:.4f})\n'
                       f'    (attr smd)\n'
                       f'    (fp_text reference "P{k}" (at 0 0) (layer "F.SilkS") hide (effects (font (size 0.5 0.5) (thickness 0.1))) (tstamp {_id()}))\n'
                       f'    (pad "1" smd rect (at 0 0) (size {pl:.4f} {pw:.4f}) (layers "F.Cu") (tstamp {_id()})))\n')
    for (vx, vy, dr, pd) in (d.info.get("vias") or []):         # shorting vias of interdigital filters (F.Cu -> B.Cu)
        out.append(f'  (via (at {X(vx):.4f} {Y(vy):.4f}) (size {pd:.3f}) (drill {dr:.3f}) (layers "F.Cu" "B.Cu") (net 0) (tstamp {_id()}))\n')
    txt = "%s  |  %s  |  FilterDesigner" % (d.kind, d.sub.label())
    out.append(f'  (gr_text "{txt}" (at {(bx0 + bx1) / 2:.3f} {by1 + 2:.3f}) (layer "Dwgs.User") (tstamp {_id()}) (effects (font (size 1 1) (thickness 0.15))))\n')
    out.append(')\n')
    s = "".join(out)
    assert s.count("(") == s.count(")"), "unbalanced parentheses"
    with open(path, "w", encoding="utf-8") as fh: fh.write(s)
    return dict(board_mm=(xs1 - xs0, ys1 - ys0 + 2 * m), n_rects=len(rects), n_conductors=npoly)
