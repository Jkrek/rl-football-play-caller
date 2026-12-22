"""Model the stadium in Blender, then export docs/stadium.glb.

    pip install bpy==5.3.1
    python tools/stadium/build.py

Units are yards. +x runs downfield from the offense's goal line, +z is up, and -y is the
side the page's sideline camera sits on. The bowl is cut into eight sections so the page can
hide whichever one the camera is inside. Seats are exported as bare points, and the page
puts a fan on each.
"""
from math import atan2, cos, hypot, pi, sin
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[2]
CENTRE, HALF_LENGTH, HALF_WIDTH, CORNER = 50, 72, 35, 14   # the front wall, a rounded rectangle
ROWS, RUN, RISE, WALL = 22, .9, .5, 1.5
DECK = dict(start=16.5, floor=14.5, rows=12, run=.9, rise=.62, x0=2, x1=98)
SECTIONS = ["east", "northeast", "north", "northwest", "west", "southwest", "south", "southeast"]
COLORS = {"tread": "#747b96", "riser": "#4c5474", "stairs": "#a7aec4", "wall": "#1f2f63", "rim": "#161f40", "trim": "#c9cfe0", "dark": "#090c18",
          "steel": "#59617d", "apron": "#3d6c3a", "border": "#d3d3d0", "gold": "#f2c230", "red": "#c23c25", "bench": "#d4d9e6",
          "ribbon": "#8a5cff", "lamp": "#fff6de", "glass": "#7fb2ff", "screen": "#0d1226"}
GLOWING = {"ribbon": 1.0, "lamp": 1.0, "glass": .55, "screen": .3}


def linear(hexcode):
    c = [int(hexcode[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in c] + [1]


def material(name):
    full = f"stadium_{name}"
    m = bpy.data.materials.get(full) or bpy.data.materials.new(full)
    m.use_nodes = True
    m.diffuse_color = linear(COLORS[name])
    shader = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = linear(COLORS[name])
    shader.inputs["Roughness"].default_value = .85
    if name in GLOWING:
        shader.inputs["Emission Color"].default_value = linear(COLORS[name])
        shader.inputs["Emission Strength"].default_value = GLOWING[name]
    return m


class Shape:
    """Collects flat faces with named colors, then becomes one object."""

    def __init__(self):
        self.points, self.faces, self.colors, self.uv = [], [], [], {}

    def face(self, points, color, uv=None):
        n = len(self.points)
        self.points += points
        if uv:
            self.uv[len(self.faces)] = uv
        self.faces.append(tuple(range(n, n + len(points))))
        self.colors.append(color)

    def box(self, low, high, color):
        (a, b, c), (d, e, f) = low, high
        p = [(x, y, z) for z in (c, f) for x, y in ((a, b), (d, b), (d, e), (a, e))]
        for f in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            self.face([p[i] for i in f], color)

    def beam(self, a, b, r, color):
        """A square bar from a to b."""
        d = [b[i] - a[i] for i in range(3)]
        n = hypot(*d); d = [v / n for v in d]
        side = (-d[1], d[0], 0) if hypot(d[0], d[1]) > .1 else (1, 0, 0)
        k = hypot(*side); side = [v / k * r for v in side]
        up = [d[1] * side[2] - d[2] * side[1], d[2] * side[0] - d[0] * side[2], d[0] * side[1] - d[1] * side[0]]
        ring = [[side[i] * s + up[i] * t for i in range(3)] for s, t in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        for i in range(4):
            u, v = ring[i], ring[(i + 1) % 4]
            self.face([tuple(q[k] + w[k] for k in range(3)) for q, w in ((a, u), (a, v), (b, v), (b, u))], color)

    def object(self, name, home):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.points, [], self.faces)
        used = sorted(set(self.colors))
        for c in used:
            mesh.materials.append(material(c))
        mesh.polygons.foreach_set("material_index", [used.index(c) for c in self.colors])
        if self.uv:
            layer = mesh.uv_layers.new(name="UVMap")
            for f, coords in self.uv.items():
                for loop, c in zip(mesh.polygons[f].loop_indices, coords):
                    layer.data[loop].uv = c
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        home.objects.link(obj)
        return obj


def path(section, out):
    """Points along one section of the bowl, `out` yards behind the front wall, going around counterclockwise."""
    a, b, r = HALF_LENGTH - CORNER, HALF_WIDTH - CORNER, CORNER + out
    i = SECTIONS.index(section)
    if i % 2:
        cx, cy = ((a, b), (-a, b), (-a, -b), (a, -b))[i // 2]
        return [(CENTRE + cx + r * cos(t), cy + r * sin(t)) for t in (i // 2 * pi / 2 + k * pi / 16 for k in range(9))]
    return [[(CENTRE + a + r, -b), (CENTRE + a + r, b)], [(CENTRE + a, b + r), (CENTRE - a, b + r)],
            [(CENTRE - a - r, b), (CENTRE - a - r, -b)], [(CENTRE - a, -b - r), (CENTRE + a, -b - r)]][i // 2]


def along(points, spacing, inset=0.0, shift=.5):
    """Evenly spaced places on a polyline, as (point, distance from its start)."""
    lengths = [hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(points, points[1:])]
    whole = sum(lengths)
    count = max(1, int((whole - 2 * inset) / spacing))
    step = (whole - 2 * inset) / count
    for i in range(count):
        d = s = inset + (i + shift) * step
        for p, q, n in zip(points, points[1:], lengths):
            if s <= n:
                yield (p[0] + (q[0] - p[0]) * s / n, p[1] + (q[1] - p[1]) * s / n), d
                break
            s -= n


def bowl(section, home):
    shape, seats = Shape(), []

    def strip(out0, up0, out1, up1, color):
        p, q = path(section, out0), path(section, out1)
        for i in range(len(p) - 1):
            shape.face([(*p[i + 1], up0), (*p[i], up0), (*q[i], up1), (*q[i + 1], up1)], color)

    back, top = ROWS * RUN, WALL + (ROWS - 1) * RISE
    strip(0, -.3, 0, WALL - .55, "wall"); strip(0, WALL - .55, 0, WALL - .25, "ribbon"); strip(0, WALL - .25, 0, WALL, "wall")
    aisles = {"north": 9, "south": 9, "east": 4, "west": 4}.get(section, 1)
    for r in range(ROWS):
        up = WALL + r * RISE
        strip(r * RUN, up, (r + 1) * RUN, up, "tread")
        if r < ROWS - 1:
            strip((r + 1) * RUN, up, (r + 1) * RUN, up + RISE, "riser")
        line = path(section, (r + .45) * RUN)
        whole = sum(hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(line, line[1:]))
        gaps = [whole * (k + .5) / aisles for k in range(aisles)]
        for g in gaps:
            (x, y), t = at(line, g)
            half, deep = .62, RUN * .45
            corners = [(x + t[0] * s * half + t[1] * d * deep, y + t[1] * s * half - t[0] * d * deep, up + .03) for s, d in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            shape.face(corners[::-1] if cross(corners) < 0 else corners, "stairs")
        for (x, y), d in along(line, .88, .1, .25 if r % 2 else .75):   # each row is offset, so fans see past the row in front
            tunnel = section in ("east", "west") and abs(y) < 5.4 and r < 7
            if not tunnel and all(abs(d - g) > 1.05 for g in gaps):
                seats.append((x, y, up))
    strip(back, top, back, top + 1.3, "rim"); strip(back, top + 1.3, back + .5, top + 1.3, "trim")
    strip(back + .5, top + 1.3, back + .5, top + 1.0, "trim"); strip(back + .5, top + 1.0, back + .5, -.3, "wall")

    if section in ("east", "west"):   # the players' tunnel
        s = 1 if section == "east" else -1
        x0, x1 = CENTRE + s * (HALF_LENGTH - .25), CENTRE + s * (HALF_LENGTH + 6.6)
        low, high = min(x0, x1), max(x0, x1)
        shape.box((low, -4.9, 0), (high, 4.9, 4.6), "wall")
        shape.box((min(x0, x0 - s * .06), -3.6, 0), (max(x0, x0 - s * .06), 3.6, 3.5), "dark")
        shape.box((min(x0, x0 - s * .1), -4.9, 4.2), (max(x0, x0 - s * .1), 4.9, 4.6), "ribbon")
    if section in ("north", "northeast", "northwest"):   # pennants along the far rim
        for i, ((x, y), _) in enumerate(along(path(section, back + .2), 9.5)):
            shape.beam((x, y, top + 1.3), (x, y, top + 5.2), .06, "trim")
            color = ("red", "wall", "gold")[(i + SECTIONS.index(section)) % 3]
            flag = [(x, y, top + 5.1), (x, y, top + 3.7), (x + 2.6, y + .5, top + 4.4)]
            shape.face(flag, color); shape.face(flag[::-1], color)
    shape.object(f"bowl_{section}", home)
    points(f"seats_{section}", seats, home)
    return len(seats)


def at(line, distance):
    for p, q in zip(line, line[1:]):
        n = hypot(q[0] - p[0], q[1] - p[1])
        if distance <= n:
            t = ((q[0] - p[0]) / n, (q[1] - p[1]) / n)
            return (p[0] + t[0] * distance, p[1] + t[1] * distance), t
        distance -= n
    raise ValueError("past the end of the line")


def cross(p):
    return (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0])


def points(name, places, home):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(places, [], [])
    home.objects.link(bpy.data.objects.new(name, mesh))


def deck(home):
    """The upper deck and press box over the near sideline."""
    d, shape, seats = DECK, Shape(), []
    y = lambda out: -(HALF_WIDTH + out)
    x0, x1 = d["x0"], d["x1"]
    back, top = d["start"] + d["rows"] * d["run"], d["floor"] + (d["rows"] - 1) * d["rise"]
    low = d["floor"] - 1.2
    shape.box((x0, y(d["start"]), low), (x1, y(d["start"] - .35), d["floor"] + .9), "wall")
    shape.box((x0, y(d["start"] - .35), low + .55), (x1, y(d["start"] - .42), low + 1.15), "ribbon")
    for r in range(d["rows"]):
        out, up = d["start"] + r * d["run"], d["floor"] + r * d["rise"]
        shape.box((x0, y(out + d["run"]), up - .75), (x1, y(out), up), "tread")
        for k in range(7):
            x = x0 + (x1 - x0) * (k + .5) / 7
            shape.box((x - .6, y(out + d["run"]), up), (x + .6, y(out), up + .03), "stairs")
        n = int((x1 - x0 - 1) / .88)
        for i in range(n):
            x = x0 + .5 + (i + (.25 if r % 2 else .75)) * (x1 - x0 - 1) / n
            if all(abs(x - x0 - (x1 - x0) * (k + .5) / 7) > 1.05 for k in range(7)):
                seats.append((x, y(out + .45), up))
    for x in (x0 - .4, x1):
        for r in range(d["rows"]):
            out, up = d["start"] + r * d["run"], d["floor"] + r * d["rise"]
            shape.box((x, y(out + d["run"]), low), (x + .4, y(out), up + 1), "wall")
    for k in range(9):
        x = x0 + 3 + (x1 - x0 - 6) * k / 8
        shape.box((x - .5, y(back - 1), 0), (x + .5, y(back - 2), low + 5), "steel")
        shape.beam((x, y(back - 1.5), low - 3), (x, y(d["start"] + 1.5), low + .1), .3, "steel")
    shape.box((x0, y(back + .5), 0), (x1, y(back), top + 1.2), "wall")
    shape.box((22, y(back + 4.5), top - 1), (78, y(back + .4), top + 5), "rim")
    shape.box((23, y(back + .4), top + 1.7), (77, y(back + .3), top + 3.9), "glass")
    for k in range(15):
        shape.box((23 + k * 54 / 14 - .1, y(back + .3), top + 1.7), (23 + k * 54 / 14 + .1, y(back + .22), top + 3.9), "rim")
    shape.box((20.5, y(back + 5), top + 5), (79.5, y(back - 2.2), top + 5.4), "trim")
    for k in range(20):
        x = 23 + k * 54 / 19
        shape.box((x - .8, y(back - 2.2), top + 5.45), (x + .8, y(back - 2.5), top + 6.35), "lamp")
    shape.object("deck_south", home)
    points("seats_deck", seats, home)
    return len(seats)


def tower(name, x, y, height, home):
    """A lattice mast with a bank of lamps that faces midfield."""
    shape = Shape()
    turn = atan2(-y, CENTRE - x)
    face = lambda u, v, z: (x + u * cos(turn) - v * sin(turn), y + u * sin(turn) + v * cos(turn), z)
    legs = lambda z: [face(s * w, t * w, z) for w in [1.5 - .9 * z / height] for s, t in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    levels = [height * k / 6 for k in range(7)]
    for low, high in zip(levels, levels[1:]):
        a, b = legs(low), legs(high)
        for i in range(4):
            shape.beam(a[i], b[i], .13, "steel"); shape.beam(a[i], b[(i + 1) % 4], .07, "steel"); shape.beam(b[i], b[(i + 1) % 4], .07, "steel")
    lean = .22
    tilt = lambda u, v, w: face(u * cos(lean) + w * sin(lean) + .5, v, height + 2 + w * cos(lean) - u * sin(lean))
    def slab(u0, u1, v0, v1, w0, w1, color):
        p = [tilt(u, v, w) for w in (w0, w1) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
        for f in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            shape.face([p[i] for i in f], color)
    slab(-.25, 0, -4.6, 4.6, -2.3, 2.3, "rim")
    for row in range(4):
        for k in range(7):
            v, w = -3.9 + k * 1.3, -1.72 + row * 1.15
            slab(0, .25, v - .5, v + .5, w - .43, w + .43, "lamp")
    shape.object(f"tower_{name}", home)
    glow = bpy.data.objects.new(f"glow_{name}", None)
    glow.location = tilt(.6, 0, 0)
    home.objects.link(glow)


def scoreboard(home):
    """The video board behind the far end zone. The page draws on the face called `screen`."""
    shape, x, half, low, high = Shape(), CENTRE + HALF_LENGTH + ROWS * RUN + 5, 22, 15.2, 27.2
    for y in (-15, 15):
        shape.box((x + .4, y - 1.1, 0), (x + 2.6, y + 1.1, low), "steel")
        shape.beam((x + 1.5, y, low - 9), (x + 1.5, y * .35, low), .35, "steel")
    shape.box((x, -half - 1, low - 1), (x + 3, half + 1, high + 1), "rim")
    shape.box((x - .12, -half - 1, high + .55), (x, half + 1, high + 1), "ribbon")
    shape.box((x - .12, -half - 1, low - 1), (x, half + 1, low - .55), "ribbon")
    for s in (-1, 1):   # speaker stacks
        for k in range(4):
            y = s * (half + 3)
            shape.box((x + .3, y - 1.4, low + .4 + k * 2.9), (x + 2.2, y + 1.4, low + 2.9 + k * 2.9), "dark")
    shape.object("scoreboard", home)
    face = Shape()
    face.face([(x - .06, half, low), (x - .06, -half, low), (x - .06, -half, high), (x - .06, half, high)], "screen", [(0, 0), (1, 0), (1, 1), (0, 1)])
    face.object("screen", home)


def ground(home):
    shape = Shape()

    def frame(x0, x1, y0, y1, w, color):
        for a, b, c, d in ((x0 - w, x1 + w, y0 - w, y0), (x0 - w, x1 + w, y1, y1 + w), (x0 - w, x0, y0, y1), (x1, x1 + w, y0, y1)):
            shape.face([(a, c, 0), (b, c, 0), (b, d, 0), (a, d, 0)], color)

    frame(-10, 110, -26.667, 26.667, 1.5, "border")
    rim = [p for s in SECTIONS for p in path(s, 0)[:-1]]
    x0, x1, y0, y1 = -11.5, 111.5, -28.167, 28.167
    clamp = lambda p: (min(max(p[0], x0), x1), min(max(p[1], y0), y1))
    for p, q in zip(rim, rim[1:] + rim[:1]):
        a, b = clamp(p), clamp(q)
        if a == b:
            shape.face([(*a, 0), (*p, 0), (*q, 0)], "apron")
        else:
            shape.face([(*a, 0), (*p, 0), (*q, 0), (*b, 0)], "apron")
    for s in (-1, 1):
        for k in range(4):
            x, y = 34 + k * 9, s * 32
            shape.box((x, y - .3, .4), (x + 6, y + .3, .55), "bench")
            shape.box((x, y + s * .3 - .05, .55), (x + 6, y + s * .3 + .05, 1.05), "wall")
            for u in (.4, 5.6):
                shape.box((x + u - .08, y - .25, 0), (x + u + .08, y + .25, .4), "steel")
    shape.object("ground", home)


def build(home):
    """Put the whole stadium in the collection `home`. Returns the number of seats."""
    seats = sum(bowl(s, home) for s in SECTIONS) + deck(home)
    for name, x, y, height in (("east_north", 137, 53, 20.5), ("east_south", 137, -53, 20.5), ("west_north", -37, 53, 20.5), ("west_south", -37, -53, 20.5),
                               ("north_east", 84, 59, 16), ("north_west", 16, 59, 16)):
        tower(name, x, y, height, home)
    scoreboard(home); ground(home)
    return seats


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    seats = build(bpy.context.scene.collection)
    out = ROOT / "docs" / "stadium.glb"
    bpy.ops.export_scene.gltf(filepath=str(out), export_format="GLB", export_yup=True, export_animations=False, use_mesh_vertices=True)
    triangles = sum(len(p.vertices) - 2 for m in bpy.data.meshes for p in m.polygons)
    print(f"{out.name}: {out.stat().st_size / 1e6:.2f} MB, {triangles} triangles, {seats} seats")


if __name__ == "__main__":
    main()
