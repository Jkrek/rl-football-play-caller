// The 22 players: one skinned model from Blender (tools/player/build.py), recolored per
// team and posed by blending motion-captured clips. Poses depend only on the play and the
// time, so the replay can be scrubbed.
import * as THREE from 'three';
import { GLTFLoader } from './vendor/loaders/GLTFLoader.js';
import { ARMS_UP, BACKWARD, BLOCK, CATCH, CROUCH, DT, FALL, HEADING, NUMBERS, PHASE, SPEED, STRIDE, THROW, WRAP, X, Z } from './plays.js';

// Palette order matches the slots in build.py: jersey, pants, helmet, trim, skin, glove, shoe, sock, mask, visor, white, dark, stripe.
const OFFENSE = ['#e2492f', '#f6f1e6', '#f6f1e6', '#a52a18', null, '#f6f1e6', '#23262e', '#e2492f', '#a52a18', '#1a1d2b', '#f4f1ea', '#1b1d24', '#f6f1e6'];
const DEFENSE = ['#22397a', '#c3ccda', '#22397a', '#f2c230', null, '#22397a', '#23262e', '#22397a', '#dfe4ec', '#1a1d2b', '#f4f1ea', '#14182a', '#e8ecf4'];
const ROUGH = { 2: .24, 6: .5, 8: .35, 9: .08 }, CLOTH = .82, VISOR = 9;
const SKIN = ['#8d5a3b', '#b97f57', '#5d3826', '#d9a27a'];
const YARD = 1.0936;
const BONES = ['hips', 'spine', 'chest', 'neck', 'head', 'upperarmL', 'forearmL', 'handL', 'upperarmR', 'forearmR', 'handR', 'thighL', 'shinL', 'footL', 'thighR', 'shinR', 'footR'];
const ARMS = [5, 6, 7, 8, 9, 10], RIGHT_ARM = [8, 9, 10], UPPER = [1, 2, 3, 4, ...ARMS], ALL = BONES.map((_, i) => i);
const PARENT = [-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15];
const { abs, min, max, PI } = Math;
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
function paint(parts, palette, skip = -1) {
  const slot = part => Number(part.material.name.match(/slot(\d+)/)[1]);
  parts = parts.filter(part => slot(part) !== skip);
  const names = ['position', 'normal', 'uv', 'skinIndex', 'skinWeight'].filter(n => parts[0].geometry.attributes[n]);
  const merged = new THREE.BufferGeometry(), index = [], colors = [], rough = [];
  let base = 0;
  for (const part of parts) {
    const { geometry } = part, c = new THREE.Color(palette[slot(part)] || '#ffffff');
    for (let i = 0; i < geometry.attributes.position.count; i++) { colors.push(c.r, c.g, c.b); rough.push(ROUGH[slot(part)] ?? CLOTH); }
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
  merged.setAttribute('rough', new THREE.Float32BufferAttribute(rough, 1));
  merged.setIndex(index);
  return merged;
}

// The number on the left half and the helmet logo on the right.
function decalTexture(n, offense, anisotropy) {
  const c = document.createElement('canvas'); c.width = 512; c.height = 256;
  const g = c.getContext('2d'), edge = offense ? '#7d1c0e' : '#f2c230';
  g.textAlign = 'center'; g.textBaseline = 'middle'; g.lineJoin = 'round';
  g.save(); g.translate(128, 136); g.scale(n > 9 ? 1.16 : 1.3, 1);
  g.font = '700 236px "Barlow Condensed", "Arial Narrow", sans-serif';
  g.strokeStyle = edge; g.lineWidth = 16; g.strokeText(n, 0, 0);
  g.fillStyle = '#ffffff'; g.fillText(n, 0, 0); g.restore();
  g.translate(384, 128);
  if (offense) {                     // a Q whose tail is a route
    g.strokeStyle = '#a52a18'; g.lineWidth = 34; g.beginPath(); g.ellipse(-4, -6, 66, 74, 0, 0, 7); g.stroke();
    g.lineCap = 'butt'; g.lineWidth = 30; g.beginPath(); g.moveTo(10, 14); g.lineTo(62, 70); g.lineTo(104, 70); g.stroke();
  } else {                           // three swept bars
    g.fillStyle = '#f2c230';
    for (const [y, left, right] of [[-62, -96, 100], [-14, -60, 76], [34, -24, 52]]) { g.beginPath(); g.moveTo(left, y); g.lineTo(right, y); g.lineTo(right - 26, y + 32); g.lineTo(left + 26, y + 32); g.fill(); }
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = anisotropy; t.flipY = false;
  return t;
}

// What the helmets reflect: a dark violet bowl with banks of floodlights.
export function floodlights(renderer) {
  const scene = new THREE.Scene(), add = (geometry, color, power, x, y, z) => {
    const m = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(power), side: THREE.DoubleSide }));
    m.position.set(x, y, z); m.lookAt(0, 0, 0); scene.add(m);
  };
  scene.background = new THREE.Color('#2b1d55');
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.MeshBasicMaterial({ color: '#2f5a2a' })); ground.rotation.x = -PI / 2; ground.position.y = -3; scene.add(ground);
  for (let k = 0; k < 6; k++) { const t = k / 6 * 2 * PI + .5; add(new THREE.PlaneGeometry(4.2, 1.6), '#fff6e6', 14, Math.cos(t) * 12, 7, Math.sin(t) * 12); }
  const maker = new THREE.PMREMGenerator(renderer), map = maker.fromScene(scene, .03).texture;
  maker.dispose();
  return map;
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
const DRIVE = pose({    // low and leaning into a tackle, eyes up
  hips: turn(26), spine: turn(46), chest: turn(52), neck: turn(26), head: turn(8),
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

// -- reaching ------------------------------------------------------------------
// After a player is posed, his arms can be bent so the hands meet something real: the ball,
// or the man he is tackling.
const CHAIN = [[5, 6, 7], [8, 9, 10]];
const NONE = new THREE.Quaternion(), UP = new THREE.Vector3(0, 1, 0);
const spin = new THREE.Quaternion(), above = new THREE.Quaternion(), basis = new THREE.Matrix4();
const [shoulder, elbow, wrist, toward, pole, bent, was, now] = Array.from({ length: 8 }, () => new THREE.Vector3());

// World rotation of a bone, built from the chain so the root's uneven scale stays out of it.
function facing(p, bone, out) {
  out.identity();
  for (let k = bone; k >= 0; k = PARENT[k]) out.premultiply(p.bones[k].quaternion);
  return out.premultiply(p.root.quaternion);
}

function swing(p, bone, from, to, weight) {
  facing(p, PARENT[bone], above);
  spin.setFromUnitVectors(from.normalize(), to.normalize()).slerp(NONE, 1 - weight);
  // Turn in the world, written back in the parent's frame.
  p.bones[bone].quaternion.premultiply(above).premultiply(spin).premultiply(above.invert());
  p.bones[bone].updateMatrixWorld(true);
}

// Bend one arm to put its wrist on a target. `palm` is the way the palm should face.
function reach(p, side, target, fingers, palm, weight) {
  if (weight < .01) return;
  const [upper, fore, hand] = CHAIN[side].map(k => p.bones[k]), out = side ? -1 : 1;
  const place = () => { shoulder.setFromMatrixPosition(upper.matrixWorld); elbow.setFromMatrixPosition(fore.matrixWorld); wrist.setFromMatrixPosition(hand.matrixWorld); };
  place();
  const one = shoulder.distanceTo(elbow), two = elbow.distanceTo(wrist);
  toward.subVectors(target, shoulder);
  const d = clamp(toward.length(), Math.abs(one - two) + .02, (one + two) * .995);
  toward.normalize();
  // Elbows point down and out.
  pole.set(out, 0, 0).applyQuaternion(p.root.quaternion).multiplyScalar(.45).addScaledVector(UP, -.8);
  pole.addScaledVector(toward, -pole.dot(toward)).normalize();
  const along = clamp((one * one + d * d - two * two) / (2 * one * d), -1, 1);
  bent.copy(shoulder).addScaledVector(toward, one * along).addScaledVector(pole, one * Math.sqrt(1 - along * along));
  swing(p, CHAIN[side][0], was.subVectors(elbow, shoulder), now.subVectors(bent, shoulder), weight);
  place();
  swing(p, CHAIN[side][1], was.subVectors(wrist, elbow), now.copy(shoulder).addScaledVector(toward, d).lerp(wrist, 1 - weight).sub(elbow), 1);
  // Lay the palm on it. At rest the fingers run along +-x and the palm faces down.
  was.copy(fingers).multiplyScalar(out).normalize();
  now.copy(palm).negate().addScaledVector(was, palm.dot(was)).normalize();
  basis.makeBasis(was, now, bent.crossVectors(was, now));
  facing(p, CHAIN[side][1], above);
  hand.quaternion.slerp(spin.setFromRotationMatrix(basis).premultiply(above.invert()), weight);
  hand.updateMatrixWorld(true);
}

const now4 = new THREE.Quaternion();
const [v, a, b, forward, spot, other, hold, grip, palm, target, along, across] = Array.from({ length: 12 }, () => new THREE.Vector3());

export class Team {
  constructor(scene, model, renderer) {
    const anisotropy = renderer.capabilities.getMaxAnisotropy();
    this.clips = model.clips;
    this.q = new Float32Array(BONES.length * 4);
    const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1, envMap: floodlights(renderer), envMapIntensity: .55 });
    // Cloth is matte, helmets and visors shine.
    material.onBeforeCompile = shader => {
      shader.vertexShader = shader.vertexShader.replace('#include <common>', '#include <common>\nattribute float rough; varying float vRough;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvRough = rough;');
      shader.fragmentShader = shader.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vRough;').replace('#include <roughnessmap_fragment>', 'float roughnessFactor = vRough;');
    };
    // Every other player wears a visor.
    const bodies = [OFFENSE, DEFENSE].map(palette => SKIN.map((skin, k) => paint(model.meshes.body, palette.map(c => c || skin), k % 2 ? -1 : VISOR)));
    const patch = model.meshes.number[0].geometry;
    this.players = NUMBERS.map((number, i) => {
      const side = i < 11 ? 0 : 1, line = i < 5 || (i > 10 && i < 15);
      const bones = model.skeleton.bones.map(bone => { const c = new THREE.Bone(); c.name = bone.name; c.position.copy(bone.position); return c; });
      model.skeleton.bones.forEach((bone, k) => { const p = model.skeleton.bones.indexOf(bone.parent); if (p >= 0) bones[p].add(bones[k]); });
      const skeleton = new THREE.Skeleton(bones, model.skeleton.boneInverses);
      const root = new THREE.Group(), hips = bones.find(o => o.name === 'hips');
      root.add(hips);
      const digits = new THREE.MeshStandardMaterial({ map: decalTexture(number, side === 0, anisotropy), roughness: .7, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 });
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
      const wrap = value(WRAP);
      blend(q, DRIVE, wrap * .9, [0, 1, 2, 3, 4]);
      if (fall > 0) {
        const clip = i === play.tackled && play.fallBack ? this.clips.fall_back : this.clips.fall_forward;
        blend(q, sample(clip, mix(.1, 1, fall), false), smooth(fall, 0, .35));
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
      // A tackler ends up on top of the man he brings down.
      p.hips.position.y += (flight + .17 * wrap * smooth(fall, .4, 1) - low) / p.root.scale.y;
      p.root.updateMatrixWorld(true);
    });
    this.watchBall(play, time, f, g, u);
    this.placeBall(play, time, f, g, u, holder);
    this.wrap(play, value => mix(play.players[f * 22 * STRIDE + value], play.players[g * 22 * STRIDE + value], u));
  }

  // Heads follow a pass in the air, and the man it is thrown to turns his chest to it.
  watchBall(play, time, f, g, u) {
    if (!play.passer) return;
    const { thrown, caught } = play.passer, weight = smooth(time, thrown, thrown + .3) * (1 - smooth(time, caught, caught + .3));
    if (weight < .01) return;
    b.set(...[0, 1, 2].map(n => mix(play.ball[f * 6 + n], play.ball[g * 6 + n], u)));
    const catcher = play.thief ?? play.lead;
    for (const i of [catcher, 15, 16, 17, 18, 19, 20, 21]) {
      if (i === catcher && i > 14 && i !== play.thief) continue;
      const p = this.players[i], to = a.subVectors(b, v.setFromMatrixPosition(p.bones[4].matrixWorld)), yaw = p.root.rotation.y;
      const side = clamp(Math.atan2(Math.sin(Math.atan2(to.x, to.z) - yaw), Math.cos(Math.atan2(to.x, to.z) - yaw)), -1.35, 1.35);
      const lift = clamp(Math.atan2(to.y, Math.hypot(to.x, to.z)), -.6, .7);
      const twist = (bone, y, x) => {
        facing(p, PARENT[bone], above);
        spin.setFromEuler(new THREE.Euler(-x, y, 0, 'YXZ')); spin.premultiply(p.root.quaternion).multiply(now4.copy(p.root.quaternion).invert());
        p.bones[bone].quaternion.premultiply(above).premultiply(spin).premultiply(above.invert());
      };
      if (i === catcher) twist(2, side * .35 * weight, 0);
      twist(4, side * (i === catcher ? .6 : .85) * weight, lift * .8 * weight);
      p.root.updateMatrixWorld(true);
    }
  }

  // A tackler gets both arms around the carrier's waist and stays on him to the ground.
  wrap(play, value) {
    if (play.tackled === null) return;
    const carrier = this.players[play.tackled];
    for (const i of play.tacklers) {
      const weight = value(i * STRIDE + WRAP), p = this.players[i];
      if (weight < .01) continue;
      const waist = v.setFromMatrixPosition(carrier.bones[1].matrixWorld), ahead = a.setFromMatrixPosition(p.bones[2].matrixWorld).sub(waist).negate();
      ahead.y = 0; ahead.normalize();
      const left = b.set(ahead.z, 0, -ahead.x);
      for (const side of [0, 1]) {
        const out = side ? -1 : 1;
        reach(p, side, hold.copy(waist).addScaledVector(left, out * .2).addScaledVector(ahead, .04), grip.copy(ahead).addScaledVector(left, -out * .5), palm.copy(left).multiplyScalar(-out), weight);
      }
    }
  }

  // The ball follows the hands of whoever has it, and the recorded flight otherwise. Around a
  // catch or a handoff the hands go to the ball instead.
  placeBall(play, time, f, g, u, holder) {
    const k = n => mix(play.ball[f * 6 + n], play.ball[g * 6 + n], u);
    v.set(k(0), k(1), k(2)); forward.set(k(3), k(4), k(5) || 1e-4);
    const carried = (i, out) => {
      const p = this.players[i];
      out.set(-.09, 0, 0).applyMatrix4(p.bones[10].matrixWorld);
      if (i === 5) { b.set(.09, 0, 0).applyMatrix4(p.bones[7].matrixWorld); out.lerp(b, .5); }
      else { b.set(-.1, 0, 0).applyMatrix4(p.bones[9].matrixWorld); out.lerp(b, .55); out.y += .05; }
      out.y = max(out.y, .12);
      return out;
    };
    const ahead = p => a.set(0, 0, 1).applyQuaternion(p.root.quaternion);
    const { passer, handoff } = play, catcher = play.thief ?? play.lead;

    if (typeof holder === 'number') {
      v.copy(carried(holder, spot));
      if (holder === 5) forward.set(0, .25, 1);
      else forward.setFromMatrixColumn(this.players[holder].root.matrixWorld, 2);
      if (handoff && abs(time - handoff) < .3 && play.lead === 6) {
        // Out of the quarterback's hands, across, and into the runner's.
        const middle = carried(5, spot).add(carried(6, other)).multiplyScalar(.5), after = time > handoff;
        v.copy(carried(after ? 6 : 5, other)).lerp(middle, 1 - smooth(abs(time - handoff), 0, .28));
        this.grab(6, v, 1 - smooth(abs(time - handoff), .1, .3), forward);
        this.grab(5, v, after ? 0 : 1 - smooth(handoff - time, .1, .3), forward, [1]);
      }
    } else if (holder === 'loose') {
      v.lerp(carried(play.tackled, spot), 1 - smooth(time, play.loose, play.loose + .18));
    } else if (passer && time < passer.thrown + .2 && time > passer.thrown - .05) {
      a.set(-.12, .04, 0).applyMatrix4(this.players[5].bones[10].matrixWorld);
      v.lerp(a, 1 - smooth(time, passer.thrown, passer.thrown + .2));
    }

    if (passer && time > passer.caught - .5 && time < passer.caught + .7) {
      // Where the ball meets the catcher, carried along with his body.
      const n = Math.floor(passer.caught / DT), w = passer.caught / DT - n, d = play.players, p = this.players[catcher];
      const then = slot => mix(d[(n * 22 + catcher) * STRIDE + slot], d[((n + 1) * 22 + catcher) * STRIDE + slot], w);
      const x = passer.meet[0] - then(X), z = passer.meet[2] - then(Z), h = then(HEADING);
      const along = x * Math.cos(h) + z * Math.sin(h), across = x * Math.sin(h) - z * Math.cos(h);
      const meet = spot.set(across, 0, along).applyQuaternion(p.root.quaternion).add(p.root.position); meet.y = passer.meet[1];
      const since = time - passer.caught, nose = ahead(p);
      if (since < 0 || play.incomplete) {
        const o2 = catcher * STRIDE + CATCH;
        this.grab(catcher, meet, mix(d[f * 22 * STRIDE + o2], d[g * 22 * STRIDE + o2], u), nose);
      } else {
        v.lerpVectors(meet, v, smooth(since, .05, .42));
        this.grab(catcher, v, 1 - smooth(since, .15, .4), nose, [0]);
        this.grab(catcher, v, 1 - smooth(since, .3, .55), nose, [1]);
      }
    }
    this.ball.position.copy(v);
    this.ball.quaternion.setFromUnitVectors(a.set(1, 0, 0), forward.normalize());
  }

  // Put a player's hands on either side of a point, fingers up and spread around the ball.
  grab(i, point, weight, nose, sides = [0, 1]) {
    if (weight < .01) return;
    const p = this.players[i], out = hold.copy(point), front = grip.copy(nose).normalize(), left = palm.set(front.z, 0, -front.x);
    for (const side of sides) {
      const s = side ? -1 : 1;
      target.copy(out).addScaledVector(left, s * .1).addScaledVector(front, -.06); target.y -= .09;
      reach(p, side, target, along.copy(front).multiplyScalar(.45).addScaledVector(left, -s * .1).addScaledVector(UP, .9), across.copy(left).multiplyScalar(-s).addScaledVector(front, .55), weight);
    }
  }
}
