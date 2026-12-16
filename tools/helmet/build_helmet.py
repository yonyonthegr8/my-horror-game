"""Horned grille-faced helmet: parametric CadQuery model for 3D printing.

Run:  python tools/helmet/build_helmet.py
Outputs go to models/helmet/:
  helmet.step              - multi-body colored assembly (open in Fusion 360, then save as .f3d)
  helmet_all.stl           - everything merged as one body (single-color print)
  helmet_silver.stl        - body, grille, side buttons
  helmet_black.stl         - horns + eye-visor insert
  helmet_red.stl           - eyes
Units: millimetres. Z is up, the face points toward -Y.
"""
import math
import os

import cadquery as cq

# ---------------- parameters ----------------
R = 35.0          # helmet body radius
H = 78.0          # helmet body height
TOP_FILLET = 7.0  # rounded top edge

VISOR_DEPTH = 2.0     # how deep the black visor is recessed
EYE_PROUD = 0.6       # red eyes stand this far above the visor

GRILLE_PROUD = 3.5    # grille ribs stand this far off the body
GRILLE_HALF_ANGLE = 38.0
GROOVE_COUNT = 9
GROOVE_W = 2.4

HORN_Z = 56.0         # height of the horn root axis
HORN_ROOT_R = 11.0
HORN_ROOT_LEN = 20.0  # how far the root tube sticks out of the body
HORN_BEND_R = 13.0
HORN_RISE = 16.0      # straight part after the bend, up to the tip
HORN_Y = 4.0          # horns sit slightly behind centre

BUTTON_AZ = 62.0      # degrees from the face toward each side
BUTTON_Z = 16.0
BUTTON_R = 10.0

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "models", "helmet")


def front_prism(pts2d, y0=-R - 10, depth=R + 10):
    """Polygon drawn in the XZ plane (as seen from the front), extruded along +Y."""
    return (
        cq.Workplane("XZ", origin=(0, y0 + depth, 0))
        .polyline(pts2d).close()
        .extrude(depth)  # XZ normal is -Y; extrudes from y0+depth toward y0
    )


def annulus(r_in, r_out, z0=0, h=H):
    return (cq.Workplane("XY", origin=(0, 0, z0)).circle(r_out).circle(r_in).extrude(h))


# ---------------- body ----------------
body = cq.Workplane("XY").circle(R).extrude(H).faces(">Z").edges().fillet(TOP_FILLET)

# ---------------- visor (black) + eyes (red) ----------------
# Shape seen from the front: wide band, top edge dips slightly toward the centre,
# bottom edge is a chevron that rises to a point in the middle.
visor_outline = [
    (-30, 51), (-12, 49), (0, 48.5), (12, 49), (30, 51),
    (30, 40), (0, 32.5), (-30, 40),
]
visor_zone = front_prism(visor_outline).intersect(annulus(R - VISOR_DEPTH, R + 1))
body = body.cut(visor_zone)

eye_shapes = None
for sx in (-1, 1):
    cx = sx * 15.5
    eye_r = 6.5
    base_z = 38.6  # sits on the chevron slope
    # half-disc: flat side down, tilted to follow the chevron
    tilt = -sx * math.degrees(math.atan2(7.5, 30))
    eye2d = (
        cq.Workplane("XZ", origin=(0, 0, 0))
        .center(cx, base_z)
        .transformed(rotate=(0, 0, tilt))
        .moveTo(-eye_r, 0).threePointArc((0, eye_r), (eye_r, 0)).close()
        .extrude(R + 10)
    )
    eye_shapes = eye2d if eye_shapes is None else eye_shapes.union(eye2d)

eyes = eye_shapes.intersect(annulus(R - VISOR_DEPTH, R + EYE_PROUD - 0.01))
visor = visor_zone.intersect(annulus(R - VISOR_DEPTH, R)).cut(eye_shapes)

# ---------------- grille (silver) ----------------
# Raised plate under the visor, chevron-topped, with vertical radial grooves.
grille_outline = [(-24, 2), (24, 2), (24, 36.5), (0, 30.2), (-24, 36.5)]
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
grille = front_prism(grille_outline).intersect(annulus(R - 0.5, R + GRILLE_PROUD)).intersect(wedge)

# chevron "brow" lip along the top of the grille
brow_outline = [(-26, 37.5), (0, 31.0), (26, 37.5), (26, 40.0), (0, 33.6), (-26, 40.0)]
brow = front_prism(brow_outline).intersect(annulus(R - 0.5, R + 1.2))

step = 2 * GRILLE_HALF_ANGLE / GROOVE_COUNT
for i in range(GROOVE_COUNT):
    az = -GRILLE_HALF_ANGLE + step * (i + 0.5)
    groove = (
        cq.Workplane("XY")
        .center(0, -(R + GRILLE_PROUD))
        .rect(GROOVE_W, 2 * (GRILLE_PROUD + 0.5))
        .extrude(H)
        .rotate((0, 0, 0), (0, 0, 1), az)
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

silver = body.union(grille).union(brow).union(buttons)
silver = silver.cut(eyes)  # keep eyes as their own body
black = horns.union(visor)
red = eyes

os.makedirs(OUT, exist_ok=True)

assy = cq.Assembly(name="helmet")
assy.add(silver, name="body_silver", color=cq.Color(0.72, 0.73, 0.75))
assy.add(black, name="horns_visor_black", color=cq.Color(0.06, 0.06, 0.07))
assy.add(red, name="eyes_red", color=cq.Color(0.9, 0.05, 0.2))
assy.save(os.path.join(OUT, "helmet.step"))

for name, part in (("silver", silver), ("black", black), ("red", red)):
    cq.exporters.export(part, os.path.join(OUT, f"helmet_{name}.stl"), tolerance=0.02, angularTolerance=0.1)

merged = silver.union(black).union(red)
cq.exporters.export(merged, os.path.join(OUT, "helmet_all.stl"), tolerance=0.02, angularTolerance=0.1)
bb = merged.val().BoundingBox()
print(f"size: {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm, valid={merged.val().isValid()}")
