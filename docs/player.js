// The 22 players: one skinned model from Blender (tools/player/build.py), recolored per
// team and posed by blending motion-captured clips. Poses depend only on the play and the
// time, so the replay can be scrubbed.
import * as THREE from 'three';
import { GLTFLoader } from './vendor/loaders/GLTFLoader.js';
import { ARMS_UP, BACKWARD, BLOCK, CATCH, CROUCH, FALL, HEADING, NUMBERS, PHASE, SPEED, STRIDE, THROW, X, Z } from './plays.js';

// Palette order matches the slots in build.py: jersey, pants, helmet, trim, skin, glove, shoe, sock, mask, visor.
const OFFENSE = ['#e2492f', '#f6f1e6', '#f6f1e6', '#8f2416', null, '#f6f1e6', '#23262e', '#e2492f', '#8f2416', '#10131a'];
const DEFENSE = ['#22397a', '#c3ccda', '#22397a', '#f2c230', null, '#22397a', '#23262e', '#22397a', '#dfe4ec', '#10131a'];
const SKIN = ['#8d5a3b', '#b97f57', '#5d3826', '#d9a27a'];
const YARD = 1.0936;
const BONES = ['hips', 'spine', 'chest', 'neck', 'head', 'upperarmL', 'forearmL', 'handL', 'upperarmR', 'forearmR', 'handR', 'thighL', 'shinL', 'footL', 'thighR', 'shinR', 'footR'];
const ARMS = [5, 6, 7, 8, 9, 10], RIGHT_ARM = [8, 9, 10], UPPER = [1, 2, 3, 4, ...ARMS], ALL = BONES.map((_, i) => i);
const PARENT = [-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15];
const { min, max, PI } = Math;
const clamp = (v, a = 0, b = 1) => min(b, max(a, v));
const smooth = (v, a, b) => { const t = clamp((v - a) / (b - a)); return t * t * (3 - 2 * t); };
const mix = (a, b, t) => a + (b - a) * t;

export async function loadModel(url) {
  const gltf = await new GLTFLoader().loadAsync(url);
  const clips = {};
  for (const animation of gltf.animations) {
    const tracks = BONES.map(name => animation.tracks.find(t => t.name === `${name}.quaternion`));
    const count = tracks[0].times.length, q = new Float32Array(count * BONES.length * 4);
    tracks.forEach((t, b) => { for (let f = 0; f < count; f++) for (let k = 0; k < 4; k++) q[(f * BONES.length + b) * 4 + k] = t.values[f * 4 + k]; });
    clips[animation.name] = { count, q };
  }
  const meshes = { body: [], number: [], ball: [] };
  gltf.scene.traverse(o => {
    if (!o.isMesh) return;
    const group = Object.keys(meshes).find(k => o.name.startsWith(k) || o.parent.name.startsWith(k));
    if (group) meshes[group].push(o);
  });
  return { clips, meshes, skeleton: meshes.body[0].skeleton };
}

// Join the parts of one model into a single geometry, colored from a palette.
function paint(parts, palette) {
  const names = ['position', 'normal', 'uv', 'skinIndex', 'skinWeight'].filter(n => parts[0].geometry.attributes[n]);
  const merged = new THREE.BufferGeometry(), index = [], colors = [];
  let base = 0;
  for (const { geometry, material } of parts) {
    const c = new THREE.Color(palette[Number(material.name.match(/slot(\d)/)[1])] || '#ffffff');
    for (let i = 0; i < geometry.attributes.position.count; i++) colors.push(c.r, c.g, c.b);
    for (const i of geometry.index.array) index.push(i + base);
    base += geometry.attributes.position.count;
  }
  for (const n of names) {
    const first = parts[0].geometry.attributes[n], out = new first.array.constructor(base * first.itemSize);
    let at = 0;
    for (const { geometry } of parts) { out.set(geometry.attributes[n].array, at); at += geometry.attributes[n].array.length; }
    merged.setAttribute(n, new THREE.BufferAttribute(out, first.itemSize, first.normalized));
  }
  merged.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  merged.setIndex(index);
  return merged;
}

function numberTexture(n, anisotropy) {
  const c = document.createElement('canvas'); c.width = 256; c.height = 256;
  const g = c.getContext('2d');
  g.translate(128, 138); g.scale(1.12, 1);
  g.font = '700 262px "Barlow Condensed", "Arial Narrow", sans-serif';
  g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillStyle = '#ffffff'; g.fillText(n, 0, 0);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = anisotropy; t.flipY = false;
  return t;
}

// -- poses ---------------------------------------------------------------------
// A pose is 17 local quaternions. The rig rests with every bone's axes aligned, so a pose
// can be written as the direction each bone turns in the player's own frame.
const deg = PI / 180;
const turn = (x = 0, y = 0, z = 0, order = 'XYZ') => new THREE.Quaternion().setFromEuler(new THREE.Euler(x * deg, y * deg, z * deg, order));
const aim = (side, down, forward, inward = 0) => {
  // Point an arm bone: 0 down is straight out to the side, 90 is straight down.
  const from = new THREE.Vector3(side, 0, 0), d = down * deg, f = forward * deg;
  const to = new THREE.Vector3(side * Math.cos(d) * Math.cos(f), -Math.sin(d), Math.cos(d) * Math.sin(f));
  if (inward) to.applyAxisAngle(new THREE.Vector3(0, 1, 0), -side * inward * deg);
  return new THREE.Quaternion().setFromUnitVectors(from, to.normalize());
};

function pose(world) {
  const full = BONES.map((name, b) => world[name] || (PARENT[b] < 0 ? turn() : null));
  BONES.forEach((_, b) => { if (!full[b]) full[b] = full[PARENT[b]].clone(); });
  const q = new Float32Array(BONES.length * 4);
  BONES.forEach((_, b) => {
    const local = PARENT[b] < 0 ? full[b].clone() : full[PARENT[b]].clone().invert().multiply(full[b]);
    q.set([local.x, local.y, local.z, local.w], b * 4);
  });
  return q;
}

const STANCE = pose({   // three-point stance on the line
  hips: turn(62), spine: turn(70), chest: turn(72), neck: turn(35), head: turn(4),
  upperarmR: aim(-1, 84, 60), forearmR: aim(-1, 86, 60), upperarmL: aim(1, 62, 40), forearmL: aim(1, 25, 80, 40),
  thighL: turn(-62, 0, 8), shinL: turn(38, 0, 2), footL: turn(4), thighR: turn(-40, 0, -9), shinR: turn(62), footR: turn(34),
});
const READY = pose({    // knees bent, hands low
  hips: turn(26), spine: turn(32), chest: turn(30), neck: turn(14), head: turn(2),
  upperarmR: aim(-1, 74, 60), forearmR: aim(-1, 38, 82), upperarmL: aim(1, 74, 60), forearmL: aim(1, 38, 82),
  thighL: turn(-38, 0, 9), shinL: turn(28, 0, 4), footL: turn(0), thighR: turn(-30, 0, -9), shinR: turn(34, 0, -4), footR: turn(6),
});
const PUNCH = pose({    // hands inside, arms out
  hips: turn(16), spine: turn(20), chest: turn(18), neck: turn(4), head: turn(0),
  upperarmR: aim(-1, 34, 72, 6), forearmR: aim(-1, 4, 86, 10), upperarmL: aim(1, 34, 72, 6), forearmL: aim(1, 4, 86, 10),
  handL: turn(-60, -80, 0), handR: turn(-60, 80, 0),
});
const TUCK = pose({     // ball high and tight under the right arm
  upperarmR: aim(-1, 78, -30), forearmR: aim(-1, 8, 78, 12), handR: aim(-1, -4, 80, 50),
});
const HOLD = pose({     // quarterback with two hands on the ball
  upperarmR: aim(-1, 66, 40), forearmR: aim(-1, 2, 74, 42), upperarmL: aim(1, 66, 40), forearmL: aim(1, 2, 74, 42),
});

const spare = new Float32Array(BONES.length * 4);
function sample(clip, at, loop) {
  const n = clip.count, w = BONES.length * 4;
  const x = loop ? (at - Math.floor(at)) * (n - 1) : clamp(at) * (n - 1), f = min(Math.floor(x), n - 2), u = x - f;
  for (let i = 0; i < w; i += 4) {
    let d = 0;
    for (let k = 0; k < 4; k++) d += clip.q[f * w + i + k] * clip.q[(f + 1) * w + i + k];
    const s = d < 0 ? -1 : 1;
    for (let k = 0; k < 4; k++) spare[i + k] = mix(clip.q[f * w + i + k], s * clip.q[(f + 1) * w + i + k], u);
  }
  return spare;
}

function blend(out, other, weight, bones = ALL) {
  if (weight <= .001) return;
  for (const b of bones) {
    const i = b * 4;
    const d = out[i] * other[i] + out[i + 1] * other[i + 1] + out[i + 2] * other[i + 2] + out[i + 3] * other[i + 3], s = d < 0 ? -weight : weight;
    let l = 0;
    for (let k = 0; k < 4; k++) { out[i + k] = out[i + k] * (1 - weight) + other[i + k] * s; l += out[i + k] ** 2; }
    l = Math.sqrt(l);
    for (let k = 0; k < 4; k++) out[i + k] /= l;
  }
}

const v = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), forward = new THREE.Vector3();

export class Team {
  constructor(scene, model, anisotropy) {
    this.clips = model.clips;
    this.q = new Float32Array(BONES.length * 4);
    const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .62 });
    const bodies = [OFFENSE, DEFENSE].map(palette => SKIN.map(skin => paint(model.meshes.body, palette.map(c => c || skin))));
    const patch = model.meshes.number[0].geometry;
    this.players = NUMBERS.map((number, i) => {
      const side = i < 11 ? 0 : 1, line = i < 5 || (i > 10 && i < 15);
      const bones = model.skeleton.bones.map(bone => { const c = new THREE.Bone(); c.name = bone.name; c.position.copy(bone.position); return c; });
      model.skeleton.bones.forEach((bone, k) => { const p = model.skeleton.bones.indexOf(bone.parent); if (p >= 0) bones[p].add(bones[k]); });
      const skeleton = new THREE.Skeleton(bones, model.skeleton.boneInverses);
      const root = new THREE.Group(), hips = bones.find(o => o.name === 'hips');
      root.add(hips);
      const digits = new THREE.MeshStandardMaterial({ map: numberTexture(number, anisotropy), roughness: .7, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 });
      for (const [geometry, m] of [[bodies[side][(i * 7 + side) % 4], material], [patch, digits]]) {
        const mesh = new THREE.SkinnedMesh(geometry, m);
        mesh.frustumCulled = false; mesh.castShadow = m === material;
        root.add(mesh); mesh.bind(skeleton, new THREE.Matrix4());
      }
      const size = YARD * (line ? 1.05 : i === 5 ? 1.03 : 1);
      root.scale.set(size * (line ? 1.17 : 1.04), size, size * (line ? 1.17 : 1.04));
      scene.add(root);
      return { root, hips, bones: BONES.map(n => bones.find(o => o.name === n)) };
    });
    const leather = ['', '', '', '#f4f1ea', '#7a3f1d'];
    this.ball = new THREE.Mesh(paint(model.meshes.ball, leather), new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .55 }));
    this.ball.scale.setScalar(YARD * 1.2); this.ball.castShadow = true;
    scene.add(this.ball);
  }

  pose(play, time, f, g, u) {
    const holder = play.holderAt(time);
    this.players.forEach((p, i) => {
      const A = (f * 22 + i) * STRIDE, B = (g * 22 + i) * STRIDE, d = play.players;
      const value = k => mix(d[A + k], d[B + k], u);
      const swing = d[B + HEADING] - d[A + HEADING];
      const heading = d[A + HEADING] + Math.atan2(Math.sin(swing), Math.cos(swing)) * u;
      const speed = value(SPEED), phase = value(PHASE) + i * .17, crouch = value(CROUCH), block = value(BLOCK), fall = value(FALL);
      const up = value(ARMS_UP), thrown = value(THROW), grab = value(CATCH), back = value(BACKWARD), q = this.q;

      q.set(sample(this.clips.idle, .5 + .5 * Math.sin(time * 1.3 + i), false));
      const moving = smooth(speed, .3, 2.2);
      blend(q, sample(this.clips.jog, phase, true), moving);
      blend(q, sample(this.clips.sprint, phase, true), moving * smooth(speed, 3.5, 6.5));
      blend(q, sample(this.clips.backpedal, phase, true), moving * back);
      if (block > .02) {
        blend(q, sample(this.clips.drive, phase * .5 + time * .12, true), block * .75);
        blend(q, PUNCH, block, ARMS); blend(q, PUNCH, block * .4, [1, 2, 3, 4]);
      }
      blend(q, READY, smooth(crouch, .02, .3) * .9);
      blend(q, STANCE, smooth(crouch, .55, .95));
      const carrying = holder === i && !thrown;
      if (carrying) blend(q, i === 5 ? HOLD : TUCK, 1, i === 5 ? ARMS : RIGHT_ARM);
      if (thrown > 0 && thrown < 1) blend(q, sample(this.clips.throw, thrown, false), smooth(thrown, 0, .22) * (1 - smooth(thrown, .8, 1)), speed > 1.5 ? UPPER : ALL);
      blend(q, sample(this.clips.reach, .72, false), up, ARMS);
      blend(q, sample(this.clips.catch, .38, false), grab, UPPER);
      if (fall > 0) {
        const clip = i === 5 && play.sack ? this.clips.fall_back : this.clips.fall_forward;
        blend(q, sample(clip, mix(.12, 1, fall), false), smooth(fall, 0, .3));
        if (i === play.tackled) blend(q, TUCK, .8, RIGHT_ARM);
      }

      p.bones.forEach((bone, k) => bone.quaternion.set(q[k * 4], q[k * 4 + 1], q[k * 4 + 2], q[k * 4 + 3]));
      p.root.position.set(value(X), 0, value(Z));
      p.root.rotation.y = PI / 2 - heading;
      p.hips.position.set(0, .98, 0);
      p.root.updateMatrixWorld(true);
      // Stand on the lowest point of the body instead of trusting blended hip heights.
      let low = Infinity;
      for (const foot of [13, 16]) for (const [y, z] of [[-.085, .15], [-.085, -.05]]) low = min(low, v.set(0, y, z).applyMatrix4(p.bones[foot].matrixWorld).y);
      if (fall > .05) for (const [bone, drop] of [[0, .12], [2, .14], [4, .1], [7, .03], [10, .03], [12, .07], [15, .07]]) low = min(low, v.setFromMatrixPosition(p.bones[bone].matrixWorld).y - drop * YARD);
      const flight = .06 * smooth(speed, 3, 7) * (1 - fall) * (.5 - .5 * Math.cos(phase * 4 * PI));
      p.hips.position.y += (flight - low) / p.root.scale.y;
      p.root.updateMatrixWorld(true);
    });
    this.placeBall(play, time, f, g, u, holder);
  }

  // The ball follows the hands of whoever has it, and the recorded flight otherwise.
  placeBall(play, time, f, g, u, holder) {
    const k = n => mix(play.ball[f * 6 + n], play.ball[g * 6 + n], u);
    v.set(k(0), k(1), k(2)); forward.set(k(3), k(4), k(5) || 1e-4);
    const inHands = i => {
      const p = this.players[i];
      a.set(-.09, 0, 0).applyMatrix4(p.bones[10].matrixWorld);
      if (i === 5) { b.set(.09, 0, 0).applyMatrix4(p.bones[7].matrixWorld); a.lerp(b, .5); }
      else { b.set(-.1, 0, 0).applyMatrix4(p.bones[9].matrixWorld); a.lerp(b, .55); a.y += .05; }
      a.y = max(a.y, .12);
    };
    if (typeof holder === 'number') {
      inHands(holder);
      const since = play.passer && holder !== 5 ? time - play.passer.caught : 1;
      v.lerp(a, smooth(since, 0, .3));
      if (holder === 5) forward.set(0, .25, 1);
      else forward.setFromMatrixColumn(this.players[holder].root.matrixWorld, 2);
    } else if (play.passer && time < play.passer.thrown + .2 && time > play.passer.thrown - .05) {
      a.set(-.12, .04, 0).applyMatrix4(this.players[5].bones[10].matrixWorld);
      v.lerp(a, 1 - smooth(time, play.passer.thrown, play.passer.thrown + .2));
    }
    this.ball.position.copy(v);
    this.ball.quaternion.setFromUnitVectors(a.set(1, 0, 0), forward.normalize());
  }
}
