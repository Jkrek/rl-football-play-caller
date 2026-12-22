"""Model, rig and animate the football player in Blender, then export docs/player.glb.

    pip install bpy==5.3.1 numpy
    python tools/player/build.py

The body, uniform and rig are modelled here. The motion is from the CMU Graphics Lab
Motion Capture Database (mocap.cs.cmu.edu, created with funding from NSF EIA-0196217),
in Bruce Hahne's BVH conversion. Clips are downloaded on first use.
"""
from pathlib import Path
import sys
from urllib.request import urlretrieve

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).parent))
from bvh import Motion  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CLIPS = ROOT / "data" / "mocap"
SOURCE = "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/{}/{}.bvh"
FPS = 30

# Palette slots. The page recolors each one per team.
JERSEY, PANTS, HELMET, TRIM, SKIN, GLOVE, SHOE, SOCK, MASK, VISOR, WHITE, DARK, STRIPE = range(13)
SLOTS = 13

# name: (parent, joint position in metres, y up, z forward, +x is the player's left)
RIG = {"hips": (None, (0, .98, 0)), "spine": ("hips", (0, 1.09, 0)), "chest": ("spine", (0, 1.27, -.005)),
       "neck": ("chest", (0, 1.53, -.01)), "head": ("neck", (0, 1.62, 0))}
for side, s in (("L", 1), ("R", -1)):
    RIG.update({f"upperarm.{side}": ("chest", (.2 * s, 1.455, -.005)), f"forearm.{side}": (f"upperarm.{side}", (.475 * s, 1.455, -.005)),
                f"hand.{side}": (f"forearm.{side}", (.735 * s, 1.455, -.005)), f"thigh.{side}": ("hips", (.1 * s, .93, 0)),
                f"shin.{side}": (f"thigh.{side}", (.1 * s, .5, .005)), f"foot.{side}": (f"shin.{side}", (.1 * s, .085, -.015))})
MOCAP = {"hips": "Hips", "spine": "Spine", "chest": "Spine1", "neck": "Neck", "head": "Head",
         **{f"{ours}.{side}": word + theirs for side, word in (("L", "Left"), ("R", "Right")) for ours, theirs in
            (("upperarm", "Arm"), ("forearm", "ForeArm"), ("hand", "Hand"), ("thigh", "UpLeg"), ("shin", "Leg"), ("foot", "Foot"))}}

to_blender = lambda p: Vector((p[0], -p[2], p[1]))
AXES = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))  # y-up to Blender's z-up


class Shape:
    """Collects vertices, faces, palette slots and bone weights."""

    def __init__(self):
        self.points, self.faces, self.slots, self.weights = [], [], [], []

    def loft(self, rings, axis, sides=12, power=2.4, caps=True):
        """Skin a tube through rings of (centre, half-size a, half-size b, slot, weights).

        `slot` colors the band after the ring. It may be a function of the angle.
        """
        across = {"x": ((0, 0, 1), (0, 1, 0)), "y": ((1, 0, 0), (0, 0, 1)), "z": ((1, 0, 0), (0, 1, 0))}[axis]
        a_dir, b_dir = map(np.array, across)
        base = len(self.points)
        for centre, a, b, _, weight in rings:
            for k in range(sides):
                t = 2 * np.pi * (k + .5) / sides
                c, s = np.cos(t), np.sin(t)
                self.points.append(np.array(centre, float) + a_dir * a * np.sign(c) * abs(c) ** (2 / power) + b_dir * b * np.sign(s) * abs(s) ** (2 / power))
                self.weights.append(weight)
        for r in range(len(rings) - 1):
            for k in range(sides):
                m = (k + 1) % sides
                self.faces.append((base + r * sides + k, base + r * sides + m, base + (r + 1) * sides + m, base + (r + 1) * sides + k))
                slot = rings[r][3]
                self.slots.append(slot(2 * np.pi * (k + 1) / sides) if callable(slot) else slot)
        if caps:
            for r, flip in ((0, True), (len(rings) - 1, False)):
                ring = [base + r * sides + k for k in range(sides)]
                self.faces.append(tuple(reversed(ring)) if flip else tuple(ring))
                slot = rings[min(r, len(rings) - 2)][3]
                self.slots.append(slot(0) if callable(slot) else slot)

    def tube(self, path, radius, slot, weight, sides=6):
        path = [np.array(p, float) for p in path]
        base = len(self.points)
        for i, p in enumerate(path):
            ahead = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
            ahead /= np.linalg.norm(ahead)
            u = np.cross(ahead, (0, 1, 0) if abs(ahead[1]) < .9 else (1, 0, 0)); u /= np.linalg.norm(u)
            v = np.cross(ahead, u)
            for k in range(sides):
                t = 2 * np.pi * k / sides
                self.points.append(p + radius * (np.cos(t) * u + np.sin(t) * v)); self.weights.append(weight)
        for r in range(len(path) - 1):
            for k in range(sides):
                m = (k + 1) % sides
                self.faces.append((base + r * sides + k, base + r * sides + m, base + (r + 1) * sides + m, base + (r + 1) * sides + k)); self.slots.append(slot)

    def grid(self, points, slot, weight):
        rows, columns = len(points), len(points[0])
        base = len(self.points)
        for row in points:
            for p in row:
                self.points.append(np.array(p, float)); self.weights.append(weight)
        for r in range(rows - 1):
            for c in range(columns - 1):
                i = base + r * columns + c
                self.faces.append((i, i + 1, i + columns + 1, i + columns)); self.slots.append(slot)

    def build(self, name, subdivide=0, uvs=None, solid=True):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([to_blender(p) for p in self.points], [], self.faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        for i in range(SLOTS):
            mesh.materials.append(bpy.data.materials.get(f"slot{i}") or bpy.data.materials.new(f"slot{i}"))
        mesh.polygons.foreach_set("material_index", self.slots)
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        for bone in RIG:
            group = obj.vertex_groups.new(name=bone)
            for i, w in enumerate(self.weights):
                if w and bone in w:
                    group.add([i], w[bone], "REPLACE")
        mesh.validate()
        if uvs is not None:
            layer = mesh.uv_layers.new(name="uv")
            for loop in mesh.loops:
                layer.data[loop.index].uv = uvs[loop.vertex_index]
        activate(obj)
        if solid:
            bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode="OBJECT")
        if subdivide:
            obj.modifiers.new("smooth", "SUBSURF").levels = subdivide
            bpy.ops.object.modifier_apply(modifier="smooth")
        return obj


def activate(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def mix(a, b, t):
    return {a: 1 - t, b: t}


# Torso outline by height: half width, half depth, depth offset. The chest is broad because the
# jersey hangs from the shoulder pads.
TORSO = [(.845, .09, .085, 0), (.9, .165, .135, -.008), (.98, .178, .146, -.014), (1.05, .163, .126, -.004), (1.085, .16, .122, 0), (1.1, .167, .13, 0), (1.18, .172, .134, .002),
         (1.27, .194, .15, .004), (1.35, .222, .168, .002), (1.42, .238, .172, -.004), (1.48, .222, .156, -.01), (1.525, .15, .122, -.014), (1.555, .092, .092, -.012),
         (1.572, .078, .08, -.01), (1.66, .068, .074, 0)]


def body():
    shape = Shape()
    bones = [{"hips": 1}, {"hips": 1}, {"hips": 1}, mix("hips", "spine", .4), mix("hips", "spine", .6), mix("hips", "spine", .7), {"spine": 1}, mix("spine", "chest", .4), {"chest": 1},
             {"chest": 1}, {"chest": 1}, {"chest": 1}, mix("chest", "neck", .3), {"neck": 1}, {"head": 1}]
    slots = [PANTS, PANTS, PANTS, DARK, JERSEY, JERSEY, JERSEY, JERSEY, JERSEY, JERSEY, JERSEY, STRIPE, SKIN, SKIN, SKIN]
    shape.loft([((0, y, z), a, b, slot, w) for (y, a, b, z), slot, w in zip(TORSO, slots, bones)], "y", 16, 2.5)

    # Shoulder pads under the jersey: an arch that meets the chest flush and caps each arm.
    pads = []
    for x, y, depth, height in [(-.345, 1.428, .06, .05), (-.325, 1.438, .1, .078), (-.27, 1.455, .133, .1), (-.19, 1.482, .15, .096), (-.1, 1.5, .138, .068), (0, 1.502, .122, .046),
                                (.1, 1.5, .138, .068), (.19, 1.482, .15, .096), (.27, 1.455, .133, .1), (.325, 1.438, .1, .078), (.345, 1.428, .06, .05)]:
        side = "L" if x > 0 else "R"
        pads.append(((x, y, -.006), depth, height, JERSEY, mix("chest", f"upperarm.{side}", .5 if abs(x) > .3 else .35 if abs(x) > .25 else .1 if abs(x) > .15 else 0)))
    shape.loft(pads, "x", 14, 2.5)

    for side, s in (("L", 1), ("R", -1)):
        arm, fore = f"upperarm.{side}", f"forearm.{side}"
        rows = [(.17, .078, .078, JERSEY, mix("chest", arm, .6)), (.25, .088, .085, JERSEY, {arm: 1}), (.315, .083, .081, STRIPE, {arm: 1}), (.332, .081, .08, JERSEY, {arm: 1}), (.35, .079, .078, STRIPE, {arm: 1}),
                (.367, .077, .076, JERSEY, {arm: 1}), (.383, .073, .072, DARK, {arm: 1}), (.386, .058, .058, SKIN, {arm: 1}), (.43, .056, .057, SKIN, {arm: 1}), (.475, .047, .048, SKIN, mix(arm, fore, .5)),
                (.53, .054, .052, SKIN, {fore: 1}), (.61, .047, .044, SKIN, {fore: 1}), (.67, .037, .033, WHITE, {fore: 1}), (.7, .036, .032, GLOVE, {fore: 1}), (.74, .035, .027, GLOVE, mix(fore, f"hand.{side}", .5))]
        shape.loft([((x * s, 1.455, -.005), a, b, slot, w) for x, a, b, slot, w in rows], "x", 12, 2.2)

        thigh, shin, foot = f"thigh.{side}", f"shin.{side}", f"foot.{side}"
        def outside(t, s=s):
            c = np.cos(t) * s
            return STRIPE if c > .97 else TRIM if c > .82 else PANTS
        rows = [(.97, .085, .105, outside, mix("hips", thigh, .5), -.004), (.88, .106, .122, outside, mix("hips", thigh, .75), -.002), (.78, .107, .122, outside, {thigh: 1}, .008),
                (.66, .091, .104, outside, {thigh: 1}, .014), (.57, .073, .082, outside, {thigh: 1}, .012), (.505, .071, .083, outside, mix(thigh, shin, .5), .016), (.455, .066, .076, PANTS, {shin: 1}, .01),
                (.435, .066, .074, SOCK, {shin: 1}, .004), (.36, .064, .076, SOCK, {shin: 1}, -.014), (.285, .058, .066, WHITE, {shin: 1}, -.016), (.2, .045, .05, WHITE, {shin: 1}, -.014), (.125, .038, .042, WHITE, {shin: 1}, -.014),
                (.1, .044, .052, SHOE, mix(shin, foot, .6), -.012), (.05, .042, .052, SHOE, {foot: 1}, -.008)]
        shape.loft([((.1 * s, y, z), a, b, slot, w) for y, a, b, slot, w, z in rows], "y", 16, 2.2)
        shoe = lambda t: WHITE if np.sin(t) < -.5 else SHOE
        shape.loft([((.1 * s, y, z), a, b, shoe, {foot: 1}) for z, y, a, b in ((-.082, .046, .028, .032), (-.058, .046, .042, .046), (.01, .048, .043, .047),
                                                                              (.08, .038, .05, .037), (.15, .03, .049, .03), (.2, .025, .032, .02))], "z", 12, 2.8)
    return shape.build("body", subdivide=1)


def hands():
    """Gloves with four fingers and a thumb, slightly curled. The palm faces down in the T-pose."""
    shape = Shape()
    for side, s in (("L", 1), ("R", -1)):
        weight = {f"hand.{side}": 1}
        place = lambda x, y, z: (x * s, 1.455 + y, -.005 + z)
        shape.loft([(place(x, y, 0), a, b, GLOVE, weight) for x, y, a, b in ((.735, 0, .034, .024), (.765, 0, .044, .023), (.81, -.002, .049, .021), (.835, -.004, .046, .017))], "x", 10, 2.4)
        for z, length in ((-.034, .06), (-.012, .076), (.011, .08), (.034, .07)):
            tip = .83 + length
            shape.loft([(place(x, y, z * f), a, a, GLOVE, weight) for x, y, a, f in ((.82, -.003, .0125, 1), (.83 + length * .5, -.012, .0122, 1.08), (tip - .008, -.03, .0105, 1.12), (tip, -.036, .006, 1.12))], "x", 6, 2)
        shape.tube([place(*p) for p in ((.762, -.006, .034), (.79, -.016, .062), (.822, -.026, .076), (.84, -.032, .078))], .0125, GLOVE, weight, 6)
    return shape.build("hands")


# -- helmet ---------------------------------------------------------------------
HEAD, CENTRE = {"head": 1}, np.array((0, 1.742, .004))


def on_shell(yaw, pitch, out=0.0):
    """A point on the helmet: rounder at the back, flatter at the sides, squarer at the jaw."""
    c, s = np.cos(pitch), np.sin(pitch)
    if pitch < 0:
        c = c ** .55                                     # walls stay upright below the ear
    x, z = np.sin(yaw), np.cos(yaw)
    long = .158 if z > 0 else .166
    p = np.array((.129 * np.sign(x) * abs(x) ** .92 * c, (.143 if s > 0 else .15) * s, long * z * c))
    if z < 0:
        p[2] += .035 * max(0, -s) ** 1.5 * -z            # tuck in at the nape
    return CENTRE + p * (1 + out / .15)


def prism(outline, half):
    """A solid cut from a side-view outline of (z, y) points, as wide as 2 * half."""
    mesh = bpy.data.meshes.new("cut")
    n = len(outline)
    points = [to_blender((x, y, z)) for x in (-half, half) for z, y in outline]
    faces = [tuple(range(n)), tuple(reversed(range(n, 2 * n)))] + [(k, n + k, n + (k + 1) % n, (k + 1) % n) for k in range(n)]
    mesh.from_pydata(points, [], faces)
    obj = bpy.data.objects.new("cut", mesh)
    bpy.context.scene.collection.objects.link(obj)
    activate(obj)
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def rounded(points, radius, steps=4):
    """Round the corners of a closed outline."""
    out, n = [], len(points)
    for i in range(n):
        p, a, b = (np.array(points[k % n], float) for k in (i, i - 1, i + 1))
        r = min(radius, np.linalg.norm(a - p) * .45, np.linalg.norm(b - p) * .45)
        start, stop = p + (a - p) / np.linalg.norm(a - p) * r, p + (b - p) / np.linalg.norm(b - p) * r
        out += [tuple((1 - t) ** 2 * start + 2 * t * (1 - t) * p + t * t * stop) for t in np.linspace(0, 1, steps)]
    return out


def helmet():
    y0, z0 = CENTRE[1], CENTRE[2]
    yaws, pitches = np.linspace(-np.pi, np.pi, 37)[:-1], np.linspace(-1.12, 1.5, 17)
    outer, n = Shape(), len(yaws)
    outer.points = [on_shell(y, p) for p in pitches for y in yaws] + [on_shell(0, np.pi / 2)]
    outer.weights = [HEAD] * len(outer.points)
    outer.faces = [(r * n + k, r * n + (k + 1) % n, (r + 1) * n + (k + 1) % n, (r + 1) * n + k) for r in range(len(pitches) - 1) for k in range(n)]
    outer.faces += [((len(pitches) - 1) * n + k, (len(pitches) - 1) * n + (k + 1) % n, len(outer.points) - 1) for k in range(n)]
    outer.slots = [HELMET] * len(outer.faces)
    shell = outer.build("shell")
    thick = shell.modifiers.new("thick", "SOLIDIFY")
    thick.thickness, thick.offset, thick.material_offset, thick.material_offset_rim = .013, -1, DARK - HELMET, 0
    activate(shell); bpy.ops.object.modifier_apply(modifier="thick")
    # The face opening: a level brow, a cut back past the cheek and a jaw flap that comes forward.
    face = rounded([(.4, y0 + .052), (.4, y0 - .3), (.07, y0 - .3), (.075, y0 - .1), (.098, y0 - .062), (.074, y0 - .03), (.07, y0 + .03), (.1, y0 + .052)], .022)
    nape = rounded([(-.4, y0 - .098), (.02, y0 - .104), (.055, y0 - .122), (.12, y0 - .122), (.12, y0 - .4), (-.4, y0 - .4)], .02)
    for outline in (face, nape):
        cutter = prism(outline, .3)
        cut = shell.modifiers.new("cut", "BOOLEAN")
        cut.operation, cut.object, cut.solver, cut.material_mode = "DIFFERENCE", cutter, "EXACT", "INDEX"
        activate(shell); bpy.ops.object.modifier_apply(modifier="cut")
        bpy.data.objects.remove(cutter)
    group = shell.vertex_groups["head"]
    group.add([v.index for v in shell.data.vertices], 1, "REPLACE")
    activate(shell); bpy.ops.object.shade_smooth_by_angle(angle=np.radians(38))

    parts = Shape()
    # Stripes from the brow to the nape.
    arc = np.linspace(.42, np.pi + .42, 20)
    ridge = lambda a, x, out: on_shell(0 if a < np.pi / 2 else np.pi, a if a < np.pi / 2 else np.pi - a, out) + np.array((x, -abs(x) ** 2 * 3.2, 0))
    for low, high, slot in ((-.017, .017, TRIM), (-.03, -.0225, STRIPE), (.0225, .03, STRIPE)):
        parts.grid([[ridge(a, x, .0025) for x in np.linspace(low, high, 3)] for a in arc], slot, HEAD)
    # Ear holes and the bumper above the brow.
    for s in (1, -1):
        for yaw, pitch, r in ((1.62, -.16, .017), (1.88, .5, .008), (1.6, .56, .008)):
            hub, rim = on_shell(yaw * s, pitch, .002), []
            for k in range(10):
                t = 2 * np.pi * k / 10
                rim.append(on_shell(yaw * s + r / .15 * np.cos(t), pitch + r / .15 * np.sin(t), .0015))
            base = len(parts.points)
            parts.points += [hub, *rim]; parts.weights += [HEAD] * 11
            parts.faces += [(base, base + 1 + k, base + 1 + (k + 1) % 10) for k in range(10)]; parts.slots += [DARK] * 10
    # The head inside: jaw, nose, brow and eyes.
    parts.loft([((0, y0 + y, z), a, b, SKIN, HEAD) for y, a, b, z in ((-.142, .03, .03, .052), (-.128, .056, .058, .05), (-.095, .075, .08, .044), (-.05, .086, .094, .034), (0, .092, .1, .026), (.03, .093, .102, .024), (.08, .09, .1, .012))], "y", 14, 2.2)
    parts.loft([((0, y0 + y, z), a, b, SKIN, HEAD) for y, a, b, z in ((-.058, .012, .01, .128), (-.046, .019, .02, .13), (-.03, .013, .016, .13), (0, .009, .01, .124))], "y", 8, 2)
    for s in (1, -1):
        parts.loft([((.033 * s, y0 - .012 + y, .117), a, .011, WHITE, HEAD) for y, a in ((-.008, .008), (0, .016), (.008, .008))], "y", 8, 2)
        parts.loft([((.031 * s, y0 - .012 + y, .1255), a, .0055, DARK, HEAD) for y, a in ((-.007, .004), (0, .0075), (.007, .004))], "y", 6, 2)
        parts.loft([((.034 * s, y0 + .01 + y, .118), .021, .012, DARK, HEAD) for y in (-.0035, .0035)], "y", 8, 2)
    parts.loft([((0, y0 - .083 + y, .116), .024, .01, DARK, HEAD) for y in (-.003, .003)], "y", 8, 2)
    # Chin strap: a cup and two straps to each side of the shell.
    parts.loft([((0, y0 + y, z), a, b, WHITE, HEAD) for y, a, b, z in ((-.146, .024, .026, .074), (-.138, .042, .04, .076), (-.118, .046, .044, .084), (-.103, .036, .03, .092))], "y", 10, 2.3)
    for s in (1, -1):
        for start, stop in (((.042, -.112, .092), (.121, -.075, .055)), ((.04, -.134, .08), (.117, -.108, .03))):
            a, b = np.array(start), np.array(stop)
            path = [a + (b - a) * t + np.array((.012 * np.sin(np.pi * t), 0, .01 * np.sin(np.pi * t))) for t in np.linspace(0, 1, 5)]
            parts.grid([[(q[0] * s, y0 + q[1] + h, q[2]) for h in (-.0065, .0065)] for q in path], WHITE, HEAD)

    # The cage. Each bar runs from one jaw flap, around the front, to the other.
    def bar(y, front, side, back, drop=0.0, turn=2.6):
        ts = np.linspace(-1, 1, 17)
        return [(side * np.sign(np.sin(t * np.pi / 2)) * abs(np.sin(t * np.pi / 2)) ** (2 / turn * 1.1), y0 + y - drop * (1 - abs(t) ** 2), back + (front - back) * np.cos(t * np.pi / 2) ** (2 / turn)) for t in ts]
    bars = [bar(-.026, .196, .131, .068, .004), bar(-.07, .203, .13, .082, .006), bar(-.116, .19, .122, .07, .014)]
    for path in bars:
        parts.tube(path, .0062, MASK, HEAD, 6)
    at = lambda path, x: np.array([np.interp(x, [q[0] for q in path], [q[k] for q in path]) for k in range(3)])
    for x in (-.088, -.03, .03, .088):
        parts.tube([at(bars[0], x), (at(bars[0], x) + at(bars[1], x)) / 2 + np.array((0, 0, .002)), at(bars[1], x), at(bars[2], x * .92)], .0055, MASK, HEAD, 6)
    for s in (1, -1):                                    # clips that hold the cage to the shell
        for y, z in ((-.026, .062), (-.09, .07)):
            parts.loft([((.129 * s, y0 + y, z + d), .006, .011, DARK, HEAD) for d in (-.012, .012)], "z", 6, 3)
    rest = parts.build("face")

    tint = Shape()
    tint.grid([[on_shell(y, p, -.006) for y in np.linspace(-1.0, 1.0, 15)] for p in np.linspace(-.2, .4, 6)], VISOR, HEAD)
    return [shell, rest, tint.build("tint")]


def decals(body, shell):
    """Patches for the page to print on: numbers on the chest, back and shoulders, and a helmet logo.

    The left half of the texture is the number and the right half is the logo.
    """
    surfaces = {}
    for obj in (body, shell):
        mesh = obj.data
        surfaces[obj] = (BVHTree.FromPolygons([v.co for v in mesh.vertices], [p.vertices for p in mesh.polygons]), mesh, [g.name for g in obj.vertex_groups])
    shape, uvs = Shape(), []

    def project(obj, start, direction, lift):
        tree, mesh, names = surfaces[obj]
        hit, normal, index, _ = tree.ray_cast(to_blender(start), to_blender(direction))
        assert hit is not None, f"nothing under {start}"
        near = min(mesh.polygons[index].vertices, key=lambda v: (mesh.vertices[v].co - hit).length)
        weight = {names[g.group]: g.weight for g in mesh.vertices[near].groups if g.weight}
        p = hit - to_blender(direction).normalized() * lift
        return np.array((p.x, p.z, -p.y)), weight

    def patch(obj, origin, right, up, width, height, direction, half, lift=.005, rows=8, columns=9):
        origin, right, up, direction = (np.array(v, float) for v in (origin, right, up, direction))
        base = len(shape.points)
        for v in np.linspace(0, 1, rows):
            for u in np.linspace(0, 1, columns):
                p, w = project(obj, origin + right * (u - .5) * width + up * (v - .5) * height - direction, direction, lift)
                shape.points.append(p); shape.weights.append(w); uvs.append((half + u / 2, v))
        for r in range(rows - 1):
            for c in range(columns - 1):
                i = base + r * columns + c
                shape.faces.append((i, i + 1, i + columns + 1, i + columns)); shape.slots.append(TRIM)
    patch(body, (0, 1.29, 0), (1, 0, 0), (0, 1, 0), .3, .25, (0, 0, -1), 0)
    patch(body, (0, 1.29, 0), (-1, 0, 0), (0, 1, 0), .32, .29, (0, 0, 1), 0)
    for s in (1, -1):
        slope = np.array((s, 1.1, 0)) / np.hypot(1, 1.1)
        base = len(shape.points)
        patch(body, (.232 * s, 1.546, -.006), (0, 0, -s), np.array((-1.1 * s, 1, 0)) / np.hypot(1, 1.1), .12, .098, -slope, 0, .006, 7, 8)
        for k in range(base, len(shape.points)):         # move with the pad, not the sleeve under it
            shape.weights[k] = mix("chest", f"upperarm.{'L' if s > 0 else 'R'}", np.interp(abs(shape.points[k][0]), (.1, .19, .27, .345), (0, .1, .35, .5)))
        patch(shell, (0, CENTRE[1] + .028, -.035), (0, 0, -s), (0, 1, 0), .13, .13, (-s, 0, 0), .5, .002, 8, 8)
    return shape.build("number", uvs=uvs, solid=False)


def ball():
    shape = Shape()
    t = np.linspace(-1, 1, 17)
    ring = lambda u: .085 * (1 - abs(u) ** 1.9) ** .82 + .001
    shape.loft([((u * .142, 0, 0), ring(u), ring(u), TRIM if .55 < abs(u + .06) < .72 else SKIN, None) for u in t], "x", 16, 2)
    shape.tube([(x, .0875 - (x / .142) ** 2 * .05, 0) for x in np.linspace(-.05, .05, 7)], .0045, TRIM, None)
    for x in np.linspace(-.04, .04, 6):
        shape.tube([(x, .088 - (x / .142) ** 2 * .05, z) for z in (-.014, 0, .014)], .0035, TRIM, None, 5)
    return shape.build("ball")


def armature():
    rig = bpy.data.objects.new("player", bpy.data.armatures.new("player"))
    bpy.context.scene.collection.objects.link(rig)
    activate(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (parent, joint) in RIG.items():
        bone = rig.data.edit_bones.new(name)
        bone.head = to_blender(joint)
        bone.tail = bone.head + Vector((0, 0, .1))  # the same resting axes for every bone
        if parent:
            bone.parent = rig.data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


# -- motion ---------------------------------------------------------------------
def fetch(clip):
    CLIPS.mkdir(parents=True, exist_ok=True)
    path = CLIPS / f"{clip}.bvh"
    if not path.exists():
        urlretrieve(SOURCE.format(clip.split("_")[0].zfill(3), clip), path)
    return Motion(path)


def turns(motion, start, stop, face="hips"):
    """World rotation of each bone away from the T-pose, plus hip height as a share of standing.

    The clip is turned so the player faces +z on average.
    """
    a, b = int(start / motion.seconds) + 1, min(int(stop / motion.seconds) + 1, len(motion.position))
    step = max(1, round(1 / FPS / motion.seconds))
    frames = np.arange(a, b, step)
    rest = motion.rotation[0]
    world = np.stack([motion.rotation[frames, motion.joint(MOCAP[n])] @ rest[motion.joint(MOCAP[n])].T for n in RIG], 1)
    ahead = world[:, list(RIG).index(face)][:, :, 2].mean(0)
    yaw = -np.arctan2(ahead[0], ahead[2])
    spin = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    height = motion.position[frames, motion.joint("Hips"), 1] / motion.position[0, motion.joint("Hips"), 1]
    return spin @ world, height, frames


def quats(world):
    return np.array([[Matrix(m).to_quaternion() for m in frame] for frame in world])


def one_cycle(motion, start, stop, name, longest=1.4):
    """Cut a loop that starts as the right foot passes furthest forward, and close the seam."""
    world, height, frames = turns(motion, start, stop)
    seconds = motion.seconds
    foot = lambda s: motion.position[:, motion.joint(f"{s}Foot")] - motion.position[:, motion.joint("Hips")]
    a, b = int(start / seconds) + 1, min(int(stop / seconds) + 1, len(motion.position))
    path = motion.position[a:b, motion.joint("Hips")][:, [0, 2]]
    move = path[-1] - path[0]
    move = move / np.linalg.norm(move)
    reach = (foot("Right") - foot("Left"))[a:b][:, [0, 2]] @ move
    n = len(reach)
    # The stride is the lag at which the feet repeat themselves.
    lags = np.arange(int((.8 if longest > 2 else .5) / seconds), min(int(longest / seconds), n - 8))
    cost = np.array([np.mean((reach[l:] - reach[:-l]) ** 2) for l in lags])
    lag = int(lags[np.argmin(cost)])
    first = int(np.argmax(reach[:max(1, n - lag)]))
    distance = np.linalg.norm(path[min(first + lag, n - 1)] - path[first]) * .056444 / .99 * .98
    count = 24
    source = a + first + np.linspace(0, lag, count, endpoint=False)
    index = np.clip(np.rint(source).astype(int), 1, len(motion.position) - 1)
    rest = motion.rotation[0]
    ahead = motion.rotation[index, motion.joint("Hips")] @ rest[motion.joint("Hips")].T
    ahead = ahead[:, :, 2].mean(0)
    yaw = -np.arctan2(ahead[0], ahead[2])
    spin = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    pick = lambda idx: spin @ np.stack([motion.rotation[idx, motion.joint(MOCAP[b])] @ rest[motion.joint(MOCAP[b])].T for b in RIG], 1)
    q, h = quats(pick(index)), motion.position[index, motion.joint("Hips"), 1] / motion.position[0, motion.joint("Hips"), 1]
    # Spread the mismatch between the last and first frames over the final third of the loop.
    end = np.clip(a + first + lag, 1, len(motion.position) - 1)
    q_end, h_end = quats(pick(np.array([end])))[0], motion.position[end, motion.joint("Hips"), 1] / motion.position[0, motion.joint("Hips"), 1]
    for k in range(count * 2 // 3, count):
        t = (k - count * 2 / 3) / (count / 3)
        t = t * t * (3 - 2 * t)
        for j in range(len(RIG)):
            fix = Quaternion(q[0, j]) @ Quaternion(q_end[j]).inverted()
            q[k, j] = Quaternion().slerp(fix, t) @ Quaternion(q[k, j])
        h[k] += (h[0] - h_end) * t
    print(f"{name}: stride {lag * seconds:.2f}s, {distance:.2f} m, seam {np.sqrt(cost.min()):.2f}")
    return q, h, distance


def one_shot(motion, start, stop, straight=False):
    world, height, _ = turns(motion, start, stop)
    if straight:                                         # keep a curling dive pointed ahead
        lean = world[:, list(RIG).index("spine")][:, :, 1]
        way, far = np.arctan2(lean[:, 0], lean[:, 2]), np.hypot(lean[:, 0], lean[:, 2]) > .5
        way[~far] = way[np.argmax(far)]
        way = np.unwrap(way)
        way = np.convolve(np.pad(way, 3, "edge"), np.ones(7) / 7, "valid")
        world = np.stack([np.array(Matrix.Rotation(-w, 3, "Y")) @ frame for w, frame in zip(way, world)])
    return quats(world), height


def action(rig, name, q, height, loop):
    """Key world-space turns onto the rig. Every bone rests with the same axes, which keeps this short."""
    clip = bpy.data.actions.new(name)
    rig.animation_data_create()
    rig.animation_data.action = clip
    order = list(RIG)
    frames = list(range(len(q))) + ([0] if loop else [])
    previous = {}
    for f, k in enumerate(frames):
        for j, bone in enumerate(order):
            parent = RIG[bone][0]
            turn = Quaternion(q[k, j])
            local = turn if parent is None else Quaternion(q[k, order.index(parent)]).inverted() @ turn
            rest = rig.data.bones[bone].matrix_local.to_3x3()
            local = (rest.inverted() @ AXES @ local.to_matrix() @ AXES.inverted() @ rest).to_quaternion()
            if bone in previous and previous[bone].dot(local) < 0:
                local.negate()
            previous[bone] = local
            pose = rig.pose.bones[bone]
            pose.rotation_mode = "QUATERNION"
            pose.rotation_quaternion = local
            pose.keyframe_insert("rotation_quaternion", frame=f)
            if parent is None:
                pose.location = rest.inverted() @ Vector((0, 0, (height[k] - 1) * RIG["hips"][1][1]))
                pose.keyframe_insert("location", frame=f)
    track = rig.animation_data.nla_tracks.new()
    track.name = name
    track.strips.new(name, 0, clip)
    rig.animation_data.action = None


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = FPS
    rig = armature()
    parts = [body(), hands(), *helmet()]
    patch, football = decals(parts[0], parts[2]), ball()
    activate(parts[0])
    for part in parts:
        part.select_set(True)
    bpy.ops.object.join()
    player = parts[0]
    player.data.validate()
    for obj in (player, patch):
        obj.parent = rig
        obj.modifiers.new("rig", "ARMATURE").object = rig
        activate(obj)
        bpy.ops.object.vertex_group_normalize_all()

    strides = {}
    for name, clip, start, stop in (("sprint", "16_46", 0, 9), ("jog", "09_03", 0, 9), ("backpedal", "76_11", .9, 3.1), ("drive", "81_05", 3.0, 9.6)):
        q, height, strides[name] = one_cycle(fetch(clip), start, stop, name, 3.2 if name == "drive" else 1.4)
        action(rig, name, q, height, True)
    for name, clip, start, stop, straight in (("throw", "79_91", 1.0, 3.1, False), ("catch", "34_01", 4.55, 5.25, False), ("reach", "13_10", .3, 1.6, False),
                                          ("idle", "34_01", 6.6, 7.4, False), ("fall_forward", "90_16", 2.95, 4.1, True), ("fall_back", "90_18", .55, 1.6, False)):
        action(rig, name, *one_shot(fetch(clip), start, stop, straight), False)
    rig["strides"] = [float(strides[k]) for k in ("sprint", "jog", "backpedal", "drive")]

    out = ROOT / "docs" / "player.glb"
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=str(out), export_format="GLB", export_animations=True, export_animation_mode="NLA_TRACKS",
                              export_extras=True, export_yup=True, export_force_sampling=False, export_optimize_animation_size=False)
    print(f"{out.name}: {out.stat().st_size / 1e6:.2f} MB, {sum(len(p.vertices) - 2 for p in player.data.polygons)} triangles, strides {strides}")


if __name__ == "__main__":
    main()
