"""Read a BVH motion file into world-space joint positions and rotations."""
import numpy as np


def _rotation(axis, degrees):
    angle = np.radians(degrees)
    c, s, o, i = np.cos(angle), np.sin(angle), np.zeros_like(angle), np.ones_like(angle)
    rows = {"X": [[i, o, o], [o, c, -s], [o, s, c]], "Y": [[c, o, s], [o, i, o], [-s, o, c]], "Z": [[c, -s, o], [s, c, o], [o, o, i]]}
    return np.moveaxis(np.array(rows[axis]), [0, 1], [-2, -1])


class Motion:
    """`position[frame, joint]` and `rotation[frame, joint]`. Frame 0 is the T-pose."""

    def __init__(self, path):
        header, body = open(path).read().split("MOTION")
        self.names, self.parent, offset, channels, stack = [], [], [], [], []
        current = -1
        for words in map(str.split, header.splitlines()):
            if not words:
                continue
            if words[0] in ("ROOT", "JOINT", "End"):
                self.names.append(words[1] if words[0] != "End" else self.names[current] + "_end")
                self.parent.append(stack[-1] if stack else -1)
                offset.append(np.zeros(3)); channels.append([])
                current = len(self.names) - 1
            elif words[0] == "{":
                stack.append(current)
            elif words[0] == "}":
                stack.pop()
                current = stack[-1] if stack else 0
            elif words[0] == "OFFSET":
                offset[current] = np.array(words[1:], float)
            elif words[0] == "CHANNELS":
                channels[current] = words[2:]
        lines = body.strip().splitlines()
        self.seconds = float(lines[1].split()[-1])
        data = np.array([line.split() for line in lines[2:] if line.strip()], float)
        n, joints, column = len(data), len(self.names), 0
        self.position, self.rotation = np.zeros((n, joints, 3)), np.zeros((n, joints, 3, 3))
        for j in range(joints):
            turn, move = np.broadcast_to(np.eye(3), (n, 3, 3)), np.broadcast_to(offset[j], (n, 3)).copy()
            for channel in channels[j]:
                value = data[:, column]; column += 1
                if channel.endswith("position"):
                    move[:, "XYZ".index(channel[0])] += value
                else:
                    turn = turn @ _rotation(channel[0], value)
            p = self.parent[j]
            if p < 0:
                self.position[:, j], self.rotation[:, j] = move, turn
            else:
                self.position[:, j] = self.position[:, p] + np.einsum("nij,nj->ni", self.rotation[:, p], move)
                self.rotation[:, j] = self.rotation[:, p] @ turn

    def joint(self, name):
        return self.names.index(name)
