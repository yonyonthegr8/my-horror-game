"""Horned grille-faced helmet: parametric CadQuery model for 3D printing.

Run:  python tools/helmet/build_helmet.py
Outputs go to models/helmet/:
  helmet.step              - multi-body colored assembly (open in Fusion 360, then save as .f3d)
  helmet_all.stl           - everything merged as one body (single-color print)
  helmet_silver.stl        - body, grille, side buttons
  helmet_black.stl         - horns + visor
  print_parts_256mm/       - the helmet cut into 4 pieces that fit a 256 x 256 x 256 mm printer
  print_parts_180mm/       - the helmet cut into 10 pieces that fit a 180 x 180 x 180 mm printer
Wearable size: body 22 cm wide x 26 cm tall, hollow with an open bottom, eye holes cut through.
It is a face mask: only the front half of the helmet is kept, with strap slots at the back edges,
and the grille juts forward (NOSE_ROOM) to leave space for the nose.
The shape is designed at a small reference size (R = 35) and scaled up uniformly at the end.
Units: millimetres. Z is up, the face points toward -Y.
"""
import math
import os

import cadquery as cq

# ---------------- print split (for printers smaller than the whole helmet) ----------------
CUT_Z = 135.0         # body is cut in two at this height (mm, final size)
COLLAR_H = 8.0        # alignment collar on the bottom piece, height above and below the cut
COLLAR_T = 3.0        # collar thickness
FIT = 0.25            # sliding clearance for collar and pegs
PEG_R = 6.0           # horn peg radius
PEG_LEN = 4.0         # how far the horn peg goes into the body wall
DOWEL_R = 1.05        # small-printer split: holes for 1.75 mm filament used as alignment pins
DOWEL_DEPTH = 8.0     # hole depth on each side of a seam (cut filament pins ~15 mm long)

# ---------------- final real-world size ----------------
FINAL_DIAMETER = 220.0   # 22 cm
FINAL_HEIGHT = 260.0     # 26 cm (body, without horns)
WALL = 4.5               # shell wall thickness after scaling
NOSE_ROOM = 30.0         # the grille/muzzle juts this far forward to make room for the nose (mm)
CUT_Y = 0.0              # everything behind this plane is removed (front-half mask)
STRAP_Z = 100.0          # height of the strap slots near the back edges (mm)
STRAP_SLOT = (6.0, 30.0) # strap slot width (front-back) and height (mm)

# ---------------- reference-size parameters ----------------
R = 35.0                          # helmet body radius at reference size
S = FINAL_DIAMETER / (2 * R)      # uniform scale factor applied at the end
H = FINAL_HEIGHT / S              # body height at reference size
TOP_FILLET = 7.0  # rounded top edge

VISOR_DEPTH = 0.8     # how deep the black visor is recessed

GRILLE_PROUD = 3.5    # grille ribs stand this far off the body
GRILLE_HALF_ANGLE = 38.0
GROOVE_COUNT = 9
GROOVE_W = 2.4

HORN_Z = 59.0         # height of the horn root axis
HORN_ROOT_R = 11.0
HORN_ROOT_LEN = 20.0  # how far the root tube sticks out of the body
HORN_BEND_R = 13.0
HORN_RISE = 16.0      # straight part after the bend, up to the tip
HORN_Y = -12.5        # horns sit in front of the back cut

BUTTON_AZ = 62.0      # degrees from the face toward each side
BUTTON_Z = 11.5
BUTTON_R = 9.0

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "models", "helmet")


def front_prism(pts2d, y0=-R - 10, depth=R + 10):
    """Polygon drawn in the XZ plane (as seen from the front), extruded along +Y."""
    return (
        cq.Workplane("XZ", origin=(0, y0 + depth, 0))
        .polyline(pts2d).close()
        .extrude(depth)  # XZ normal is -Y; extrudes from y0+depth toward y0
    )


def annulus(r_in, r_out, z0=0, h=H, cy=0.0):
    return (cq.Workplane("XY", origin=(0, cy, z0)).circle(r_out).circle(r_in).extrude(h))


NOSE = NOSE_ROOM / S   # nose room at reference size


# ---------------- body ----------------
body = cq.Workplane("XY").circle(R).extrude(H).faces(">Z").edges().fillet(TOP_FILLET)

# ---------------- visor (black) + eyes (red) ----------------
# Shape seen from the front: wide band with pointed outer corners. Its bottom edge is the
# grille's chevron, which peaks in the middle, so the black is thick at the eyes and thin
# between them.
def chevron_z(x):
    """Top line of the grille/brow: highest at the centre, sloping down to the sides."""
    return CHEV_TOP - abs(x) * CHEV_SLOPE


CHEV_SLOPE = 0.27
EYE_X = 11.0        # eye centre offset from the middle (~3.5 cm after scaling, fits a normal eye spacing)
EYE_R = 6.5         # eye half-disc radius
EYE_TOP_FINAL = 112.5  # top of the eye holes, mm above the bottom edge (11.25 cm)
# place the whole face so the top of the eye holes lands at EYE_TOP_FINAL
CHEV_TOP = EYE_TOP_FINAL / S - EYE_R - 0.6 + EYE_X * CHEV_SLOPE
visor_outline = [
    (-31, CHEV_TOP + 2.5), (-13, CHEV_TOP + 7), (0, CHEV_TOP + 5.3),
    (13, CHEV_TOP + 7), (31, CHEV_TOP + 2.5),
    (27, chevron_z(27) - 1), (0, chevron_z(0) - 1), (-27, chevron_z(27) - 1),
]
visor_zone = front_prism(visor_outline).intersect(annulus(R - VISOR_DEPTH, R + 1))
body = body.cut(visor_zone)

eye_shapes = None
for sx in (-1, 1):
    cx = sx * EYE_X
    eye_r = EYE_R
    base_z = chevron_z(cx) + 0.6  # sits on the chevron slope
    # half-disc: flat side down, tilted to follow the chevron
    tilt = -sx * math.degrees(math.atan(CHEV_SLOPE))
    eye2d = (
        cq.Workplane("XZ", origin=(0, 0, 0))
        .center(cx, base_z)
        .transformed(rotate=(0, 0, tilt))
        .moveTo(-eye_r, 0).threePointArc((0, eye_r), (eye_r, 0)).close()
        .extrude(R + 10)
    )
    eye_shapes = eye2d if eye_shapes is None else eye_shapes.union(eye2d)

visor = visor_zone.intersect(annulus(R - VISOR_DEPTH, R)).cut(eye_shapes)

# ---------------- grille (silver) ----------------
# Raised plate under the visor, chevron-topped, with vertical radial grooves.
grille_outline = [(-24, 0), (24, 0), (24, chevron_z(24) - 2.2), (0, chevron_z(0) - 2.2),
                  (-24, chevron_z(24) - 2.2)]
wedge = (
    cq.Workplane("XY")
    .moveTo(0, 0)
    .lineTo((R + 10) * math.sin(math.radians(-GRILLE_HALF_ANGLE)),
            -(R + 10) * math.cos(math.radians(GRILLE_HALF_ANGLE)))
    .threePointArc((0, -(R + 10)),
                   ((R + 10) * math.sin(math.radians(GRILLE_HALF_ANGLE)),
                    -(R + 10) * math.cos(math.radians(GRILLE_HALF_ANGLE))))
    .close().extrude(H)
)
# The grille sits on a "muzzle": the same cylinder shifted forward by NOSE, so the lower face
# juts out and leaves room for the nose inside.
DEEP = dict(y0=-R - NOSE - 10, depth=R + NOSE + 10)
muzzle_outline = [(-24, 0), (24, 0), (24, chevron_z(24)), (0, chevron_z(0)), (-24, chevron_z(24))]
muzzle = front_prism(muzzle_outline, **DEEP).intersect(
    cq.Workplane("XY", origin=(0, -NOSE, 0)).circle(R).extrude(H))
wedge = wedge.translate((0, -NOSE, 0))
grille = (front_prism(grille_outline, **DEEP)
          .intersect(annulus(R - 0.5, R + GRILLE_PROUD, cy=-NOSE)).intersect(wedge))

# chevron "brow" lip along the top of the grille
brow_outline = [(-26, chevron_z(26) - 2.6), (0, chevron_z(0) - 2.6), (26, chevron_z(26) - 2.6),
                (26, chevron_z(26)), (0, chevron_z(0)), (-26, chevron_z(26))]
brow = front_prism(brow_outline, **DEEP).intersect(annulus(R - 0.5, R + 1.2, cy=-NOSE))

step = 2 * GRILLE_HALF_ANGLE / GROOVE_COUNT
for i in range(GROOVE_COUNT):
    az = -GRILLE_HALF_ANGLE + step * (i + 0.5)
    groove = (
        cq.Workplane("XY")
        .center(0, -(R + GRILLE_PROUD))
        .rect(GROOVE_W, 2 * (GRILLE_PROUD + 0.5))
        .extrude(H)
        .rotate((0, 0, 0), (0, 0, 1), az)
        .translate((0, -NOSE, 0))
    )
    grille = grille.cut(groove)

# ---------------- horns (black) ----------------
def horn(side):
    """side = +1 (right, +X) or -1 (left)."""
    x_root_in = R - 8.0
    x0 = R + HORN_ROOT_LEN
    root = (
        cq.Workplane("YZ", origin=(x_root_in, HORN_Y, HORN_Z))
        .circle(HORN_ROOT_R).extrude(x0 - x_root_in)
    )
    # Loft circles along: bend (quarter arc, outward then up) + straight rise to tip.
    sections = []
    n_bend = 10
    total_len = HORN_BEND_R * math.pi / 2 + HORN_RISE
    for k in range(n_bend + 1):
        t = (math.pi / 2) * k / n_bend
        x = x0 + HORN_BEND_R * math.sin(t)
        z = HORN_Z + HORN_BEND_R * (1 - math.cos(t))
        s = HORN_BEND_R * t / total_len
        sections.append(((x, z), (math.cos(t), math.sin(t)), s))
    for k in range(1, 5):
        s_len = HORN_RISE * k / 4
        x = x0 + HORN_BEND_R
        z = HORN_Z + HORN_BEND_R + s_len
        sections.append(((x, z), (0.0, 1.0), (HORN_BEND_R * math.pi / 2 + s_len) / total_len))

    wires = []
    for (x, z), (dx, dz), s in sections:
        r = HORN_ROOT_R * (1 - s) ** 0.85 + 0.4 * s
        plane = cq.Plane(origin=(x, HORN_Y, z), xDir=(0, 1, 0), normal=(dx, 0, dz))
        wires.append(cq.Workplane(plane).circle(r).val())
    curve = cq.Workplane("XY").add(cq.Solid.makeLoft(wires, False))
    # shift the bend so the horn's outer face continues the root tube's end
    h = root.union(curve.translate((-HORN_BEND_R + HORN_ROOT_R * 0.15, 0, 0)))
    if side < 0:
        h = h.mirror("YZ")
    return h


horns = horn(1).union(horn(-1))
# trim the part buried inside the body so the color bodies don't overlap
horns = horns.cut(cq.Workplane("XY").circle(R - 0.01).extrude(H))

# ---------------- side buttons (silver) ----------------
def button(az_deg):
    a = math.radians(az_deg)
    d = (math.sin(a), -math.cos(a), 0)
    b = (
        cq.Workplane("XY")
        .circle(BUTTON_R).extrude(R + 3.0)
        .faces(">Z").edges().chamfer(0.8)
        .faces(">Z").workplane().circle(BUTTON_R * 0.72).extrude(1.6)
        .faces(">Z").edges().fillet(0.8)
    )
    # orient the +Z axis along the outward direction d
    b = b.rotate((0, 0, 0), (1, 0, 0), 90).rotate((0, 0, 0), (0, 0, 1), az_deg)
    return b.translate((0, 0, BUTTON_Z))


buttons = button(BUTTON_AZ).union(button(-BUTTON_AZ))
buttons = buttons.cut(cq.Workplane("XY").circle(R - 0.01).extrude(H))

silver = body.union(muzzle).union(grille).union(brow).union(buttons)
black = horns.union(visor)

# ---------------- scale to real size, hollow out, cut eye holes ----------------
silver = cq.Workplane("XY").add(silver.val().scale(S))
black = cq.Workplane("XY").add(black.val().scale(S))
eye_holes = cq.Workplane("XY").add(eye_shapes.val().scale(S))

cavity = (
    cq.Workplane("XY", origin=(0, 0, -1))
    .circle(R * S - WALL).extrude(FINAL_HEIGHT - WALL + 1)
    .faces(">Z").edges().fillet(TOP_FILLET * S - WALL)
)
# hollow inside the muzzle too: this is the room for the nose
w = WALL / S
muzzle_inner_outline = [(-24 + w, -1), (24 - w, -1), (24 - w, chevron_z(24) - w),
                        (0, chevron_z(0) - w), (-24 + w, chevron_z(24) - w)]
muzzle_inner = front_prism(muzzle_inner_outline, **DEEP).intersect(
    cq.Workplane("XY", origin=(0, -NOSE, -1)).circle(R - w).extrude(H))
cavity = cavity.union(cq.Workplane("XY").add(muzzle_inner.val().scale(S)))

# keep only the front half, and cut a strap slot near each back edge
BIG = 1000.0
front_half = cq.Workplane("XY").box(BIG, BIG, BIG).translate((0, CUT_Y - BIG / 2, 0))
slot_y = CUT_Y - 15.0
slots = None
for sx in (1, -1):
    xw = math.sqrt((R * S) ** 2 - slot_y ** 2) - WALL / 2
    sl = cq.Workplane("XY").box(WALL * 3, STRAP_SLOT[0], STRAP_SLOT[1]).translate((sx * xw, slot_y, STRAP_Z))
    slots = sl if slots is None else slots.union(sl)

silver = silver.cut(cavity).cut(eye_holes).intersect(front_half).cut(slots)
black = black.cut(eye_holes).intersect(front_half)

os.makedirs(OUT, exist_ok=True)

assy = cq.Assembly(name="helmet")
assy.add(silver, name="body_silver", color=cq.Color(0.72, 0.73, 0.75))
assy.add(black, name="horns_visor_black", color=cq.Color(0.06, 0.06, 0.07))
assy.save(os.path.join(OUT, "helmet.step"))

for name, part in (("silver", silver), ("black", black)):
    cq.exporters.export(part, os.path.join(OUT, f"helmet_{name}.stl"), tolerance=0.02, angularTolerance=0.1)

merged = silver.union(black)
cq.exporters.export(merged, os.path.join(OUT, "helmet_all.stl"), tolerance=0.02, angularTolerance=0.1)
bb = merged.val().BoundingBox()
print(f"size: {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm, valid={merged.val().isValid()}")


# ================= split into printable pieces =================
PARTS = os.path.join(OUT, "print_parts_256mm")
os.makedirs(PARTS, exist_ok=True)
R_OUT = R * S
R_IN = R_OUT - WALL

horns_s = cq.Workplane("XY").add(horns.val().scale(S)).intersect(front_half)
visor_s = cq.Workplane("XY").add(visor.val().scale(S)).cut(eye_holes)


def zbox(z0, z1):
    return cq.Workplane("XY").box(BIG, BIG, z1 - z0, centered=(True, True, False)).translate((0, 0, z0))


# horn pegs: a short peg on each horn root, a matching hole through the body wall
pegs = holes = None
for side in (1, -1):
    peg = (cq.Workplane("YZ", origin=(side * (R_OUT - PEG_LEN) if side > 0 else -(R_OUT + 1), HORN_Y * S, HORN_Z * S))
           .circle(PEG_R).extrude(PEG_LEN + 1))
    hole = (cq.Workplane("YZ", origin=(R_IN - 1 if side > 0 else -(R_OUT + 1), HORN_Y * S, HORN_Z * S))
            .circle(PEG_R + FIT).extrude(WALL + 2))
    pegs = peg if pegs is None else pegs.union(peg)
    holes = hole if holes is None else holes.union(hole)

# body pieces: bottom (with an alignment collar sticking up) and top
collar = (
    cq.Workplane("XY", origin=(0, 0, CUT_Z - COLLAR_H)).circle(R_IN + 0.5).circle(R_IN - COLLAR_T).extrude(COLLAR_H)
    .union(cq.Workplane("XY", origin=(0, 0, CUT_Z)).circle(R_IN - FIT).circle(R_IN - COLLAR_T).extrude(COLLAR_H))
).intersect(front_half)
bottom_silver = silver.intersect(zbox(-1, CUT_Z)).union(collar)
bottom_black = visor_s.intersect(zbox(-1, CUT_Z))
top_silver = silver.intersect(zbox(CUT_Z, BIG)).cut(holes)
top_up = top_silver
# print the top piece upside down: flat crown on the bed, no supports needed inside
top_silver = top_silver.rotate((0, 0, 0), (1, 0, 0), 180)
top_silver = top_silver.translate((0, 0, -top_silver.val().BoundingBox().zmin))

horn_parts = {}
for side, name in ((1, "right"), (-1, "left")):
    sel = cq.Workplane("XY").box(BIG, BIG, BIG).translate((side * BIG / 2, 0, 0))
    h = horns_s.intersect(sel).union(pegs.intersect(sel))
    bbh = h.val().BoundingBox()
    horn_parts[name] = h.translate((-(bbh.xmin + bbh.xmax) / 2, -(bbh.ymin + bbh.ymax) / 2, -bbh.zmin))

pieces = {
    "1_bottom_silver": bottom_silver,
    "1_bottom_visor_black": bottom_black,
    "1_bottom_single_color": bottom_silver.union(bottom_black),
    "2_top_silver": top_silver,
    "3_horn_right_black": horn_parts["right"],
    "4_horn_left_black": horn_parts["left"],
}
for name, part in pieces.items():
    cq.exporters.export(part, os.path.join(PARTS, f"{name}.stl"), tolerance=0.02, angularTolerance=0.1)
    b = part.val().BoundingBox()
    print(f"  {name}: {b.xlen:.0f} x {b.ylen:.0f} x {b.zlen:.0f} mm, valid={part.val().isValid()}")


# ================= small-printer split: quarters, fits 180 x 180 x 180 mm =================
SMALL = os.path.join(OUT, "print_parts_180mm")
os.makedirs(SMALL, exist_ok=True)
R_MID = R_OUT - WALL / 2


def dowels(points):
    """Pin holes across the front seam (plane x=0); points are (y, z) inside the wall."""
    d = None
    for y, z in points:
        c = cq.Workplane("YZ", origin=(-DOWEL_DEPTH, y, z)).circle(DOWEL_R).extrude(2 * DOWEL_DEPTH)
        d = c if d is None else d.union(c)
    return d


def quadrant(qx, qy):
    return (cq.Workplane("XY").box(BIG, BIG, BIG)
            .translate((qx * BIG / 2, qy * BIG / 2, 0)))


QUADS = {"left": (-1, -1), "right": (1, -1)}
muzzle_wall_mid = -(NOSE_ROOM + R_OUT - 3.0)  # front wall of the muzzle, behind the centre groove
bottom_holes = dowels([(muzzle_wall_mid, 30.0), (muzzle_wall_mid, 70.0), (-R_MID, 125.0)])
top_holes = dowels([(-R_MID, CUT_Z + 30.0), (-R_MID, CUT_Z + 90.0)])

small = {}
for qname, (qx, qy) in QUADS.items():
    q = quadrant(qx, qy)
    b_s = bottom_silver.intersect(q).cut(bottom_holes)
    t_s = top_up.intersect(q).cut(top_holes)
    t_s = t_s.rotate((0, 0, 0), (1, 0, 0), 180)  # crown down on the bed
    t_s = t_s.translate((0, 0, -t_s.val().BoundingBox().zmin))
    small[f"bottom_{qname}_silver"] = b_s
    if qy < 0:  # front quarters carry the black visor
        b_k = visor_s.intersect(zbox(-1, CUT_Z)).intersect(q)
        small[f"bottom_{qname}_visor_black"] = b_k
        small[f"bottom_{qname}_single_color"] = b_s.union(b_k)
    small[f"top_{qname}_silver"] = t_s
small["horn_right_black"] = horn_parts["right"]
small["horn_left_black"] = horn_parts["left"]

print("180 mm split:")
for name, part in small.items():
    cq.exporters.export(part, os.path.join(SMALL, f"{name}.stl"), tolerance=0.02, angularTolerance=0.1)
    b = part.val().BoundingBox()
    fits = max(b.xlen, b.ylen, b.zlen) <= 180
    print(f"  {name}: {b.xlen:.0f} x {b.ylen:.0f} x {b.zlen:.0f} mm, fits180={fits}, valid={part.val().isValid()}")
