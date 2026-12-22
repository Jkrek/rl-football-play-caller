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

sys.path.insert(0, str(Path(__file__).parent))
from bvh import Motion  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CLIPS = ROOT / "data" / "mocap"
SOURCE = "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/{}/{}.bvh"
FPS = 30

# Palette slots. The page recolors each one per team.
JERSEY, PANTS, HELMET, TRIM, SKIN, GLOVE, SHOE, SOCK, MASK, VISOR = range(10)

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

    def build(self, name, subdivide=0, uvs=None):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([to_blender(p) for p in self.points], [], self.faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        for i in range(10):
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


# Torso outline by height: half width, half depth, depth offset.
TORSO = [(.845, .09, .085, 0), (.9, .165, .13, -.004), (.98, .18, .14, -.008), (1.06, .162, .122, 0), (1.09, .158, .12, 0), (1.18, .168, .124, 0),
         (1.28, .19, .136, 0), (1.38, .208, .146, -.004), (1.46, .2, .138, -.008), (1.52, .13, .11, -.012), (1.57, .075, .078, -.01), (1.66, .066, .072, 0)]


def body():
    shape = Shape()
    bones = [{"hips": 1}, {"hips": 1}, {"hips": 1}, mix("hips", "spine", .5), {"spine": 1}, mix("spine", "chest", .4), {"chest": 1}, {"chest": 1},
             {"chest": 1}, mix("chest", "neck", .4), {"neck": 1}, {"head": 1}]
    slots = [PANTS, PANTS, PANTS, TRIM, JERSEY, JERSEY, JERSEY, JERSEY, JERSEY, SKIN, SKIN, SKIN]
    shape.loft([((0, y, z), a, b, slot, w) for (y, a, b, z), slot, w in zip(TORSO, slots, bones)], "y", 16)

    # Shoulder pads: one arch over both shoulders. The tips follow the arms a little.
    pads = []
    for x, y, depth, height in [(-.315, 1.45, .055, .045), (-.29, 1.462, .1, .078), (-.22, 1.485, .137, .095), (-.12, 1.5, .155, .082), (0, 1.5, .15, .06),
                                (.12, 1.5, .155, .082), (.22, 1.485, .137, .095), (.29, 1.462, .1, .078), (.315, 1.45, .055, .045)]:
        side = "L" if x > 0 else "R"
        pads.append(((x, y, -.006), depth, height, JERSEY, mix("chest", f"upperarm.{side}", .45 if abs(x) > .25 else .15 if abs(x) > .2 else 0)))
    shape.loft(pads, "x", 12, 2.6)

    for side, s in (("L", 1), ("R", -1)):
        arm, fore, hand = f"upperarm.{side}", f"forearm.{side}", f"hand.{side}"
        rows = [(.17, .075, .075, JERSEY, mix("chest", arm, .6)), (.24, .083, .08, JERSEY, {arm: 1}), (.31, .076, .074, JERSEY, {arm: 1}), (.355, .069, .068, TRIM, {arm: 1}),
                (.375, .06, .06, SKIN, {arm: 1}), (.43, .05, .05, SKIN, {arm: 1}), (.475, .046, .046, SKIN, mix(arm, fore, .5)), (.53, .053, .05, SKIN, {fore: 1}),
                (.62, .046, .043, SKIN, {fore: 1}), (.69, .036, .033, GLOVE, {fore: 1}), (.735, .036, .029, GLOVE, mix(fore, hand, .5)), (.775, .05, .026, GLOVE, {hand: 1}),
                (.83, .05, .024, GLOVE, {hand: 1}), (.89, .042, .019, GLOVE, {hand: 1}), (.925, .028, .012, GLOVE, {hand: 1})]
        shape.loft([((x * s, 1.455, -.005), a, b, slot, w) for x, a, b, slot, w in rows], "x", 10, 2.2)
        shape.loft([((x * s, 1.45, z), .017, .017, GLOVE, {hand: 1}) for x, z in ((.765, .035), (.8, .065), (.84, .078))], "x", 6, 2)

        thigh, shin, foot = f"thigh.{side}", f"shin.{side}", f"foot.{side}"
        outside = (lambda t: TRIM if np.cos(t) > .93 else PANTS) if s > 0 else (lambda t: TRIM if np.cos(t) < -.93 else PANTS)
        rows = [(.97, .085, .1, outside, mix("hips", thigh, .5), 0), (.88, .1, .115, outside, mix("hips", thigh, .75), 0), (.78, .1, .113, outside, {thigh: 1}, .006),
                (.66, .086, .096, outside, {thigh: 1}, .01), (.56, .071, .078, outside, {thigh: 1}, .008), (.5, .066, .074, outside, mix(thigh, shin, .5), .01),
                (.445, .062, .069, SOCK, {shin: 1}, .002), (.36, .06, .07, SOCK, {shin: 1}, -.012), (.25, .05, .055, SOCK, {shin: 1}, -.012), (.14, .04, .044, SOCK, {shin: 1}, -.012),
                (.09, .042, .048, SHOE, mix(shin, foot, .6), -.01), (.05, .042, .05, SHOE, {foot: 1}, -.008)]
        shape.loft([((.1 * s, y, z), a, b, slot, w) for y, a, b, slot, w, z in rows], "y", 12, 2.3)
        shape.loft([((.1 * s, y, z), a, b, SHOE, {foot: 1}) for z, y, a, b in ((-.075, .045, .03, .032), (-.05, .046, .041, .044), (.02, .046, .045, .045),
                                                                                 (.09, .036, .05, .034), (.15, .028, .046, .026), (.19, .024, .028, .017))], "z", 10, 2.8)
    return shape.build("body", subdivide=1)


def helmet():
    shape, head, centre = Shape(), {"head": 1}, np.array((0, 1.745, .012))
    size = np.array((.138, .15, .168))
    # Shell with a face opening, a raised stripe, then a dark visor and a cage.
    def on_shell(yaw, pitch, scale=1.0):
        return centre + size * scale * np.array((np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)))
    yaws, pitches = np.linspace(-np.pi, np.pi, 41), np.linspace(-1.0, np.pi / 2, 21)
    shell = Shape()
    shell.grid([[on_shell(y, p) for y in yaws] for p in pitches], HELMET, head)
    keep = []
    for f, face in enumerate(shell.faces):
        c = (np.mean([shell.points[i] for i in face], 0) - centre) / size
        yaw, pitch = np.arctan2(c[0], c[2]), np.arcsin(np.clip(c[1] / np.linalg.norm(c), -1, 1))
        if not (abs(yaw) < 1.02 and pitch < .3):
            keep.append(f)
    shell.faces, shell.slots = [shell.faces[f] for f in keep], [HELMET] * len(keep)
    outer = shell.build("shell")
    outer.modifiers.new("thick", "SOLIDIFY").thickness = .012
    activate(outer); bpy.ops.object.modifier_apply(modifier="thick")

    shape.grid([[on_shell(np.pi if p > np.pi / 2 else 0, np.pi - p if p > np.pi / 2 else p, 1.015) + np.array((x, 0, 0)) for x in (-.02, 0, .02)]
                for p in np.linspace(.36, np.pi - .1, 18)], TRIM, head)
    shape.grid([[on_shell(y, p, .93) for y in np.linspace(-1.1, 1.1, 13)] for p in np.linspace(-.16, .36, 6)], VISOR, head)
    shape.loft([((0, y, z), a, b, SKIN, head) for y, a, b, z in ((1.6, .05, .05, .03), (1.635, .078, .078, .045), (1.68, .094, .1, .035), (1.74, .1, .11, .02), (1.8, .1, .11, .01))], "y", 12)
    for pitch, reach, width in ((-.2, 1.2, 1.12), (-.46, 1.25, 1.1), (-.74, 1.22, 1.02)):
        shape.tube([on_shell(y, pitch, 1 + (reach - 1) * np.cos(y / width * np.pi / 2) ** .6 if abs(y) < width else 1.0) for y in np.linspace(-width, width, 13)], .0075, MASK, head)
    for yaw in (-.3, .3):
        shape.tube([on_shell(yaw, p, r) for p, r in ((-.2, 1.18), (-.46, 1.23), (-.74, 1.2))], .0075, MASK, head)
    rest = shape.build("face")
    return [outer, rest]


def numbers():
    """A patch on the chest and back that the page fills with a jersey number."""
    heights = [t[0] for t in TORSO]
    outline = lambda y: [np.interp(y, heights, [t[i] for t in TORSO]) for i in (1, 2, 3)]
    shape, uvs = Shape(), []
    for sign, (low, high) in ((1, (1.17, 1.4)), (-1, (1.16, 1.42))):
        rows = []
        for v in np.linspace(0, 1, 7):
            a, b, z = outline(low + (high - low) * v)
            row = []
            for u in np.linspace(-1, 1, 9):
                x = u * .135
                row.append((x * sign, low + (high - low) * v, z + sign * (b * (1 - min(abs(x) / a, .999) ** 2.4) ** (1 / 2.4) + .012)))
                uvs.append((.5 + u / 2, v))
            rows.append(row)
        shape.grid(rows, TRIM, {"chest": 1})
    return shape.build("number", uvs=uvs)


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


def one_shot(motion, start, stop, face="hips"):
    world, height, _ = turns(motion, start, stop, face)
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
    parts = [body(), *helmet()]
    activate(parts[0])
    for part in parts:
        part.select_set(True)
    bpy.ops.object.join()
    player, patch, football = parts[0], numbers(), ball()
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
    for name, clip, start, stop, face in (("throw", "79_91", 1.0, 3.1, "hips"), ("catch", "34_01", 4.55, 5.25, "hips"), ("reach", "13_10", .3, 1.6, "hips"),
                                          ("idle", "34_01", 6.6, 7.4, "hips"), ("fall_forward", "90_16", 3.45, 4.35, "hips"), ("fall_back", "90_18", .55, 1.6, "hips")):
        action(rig, name, *one_shot(fetch(clip), start, stop, face), False)
    rig["strides"] = [float(strides[k]) for k in ("sprint", "jog", "backpedal", "drive")]

    out = ROOT / "docs" / "player.glb"
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=str(out), export_format="GLB", export_animations=True, export_animation_mode="NLA_TRACKS",
                              export_extras=True, export_yup=True, export_force_sampling=False, export_optimize_animation_size=False)
    print(f"{out.name}: {out.stat().st_size / 1e6:.2f} MB, {sum(len(p.vertices) - 2 for p in player.data.polygons)} triangles, strides {strides}")


if __name__ == "__main__":
    main()
