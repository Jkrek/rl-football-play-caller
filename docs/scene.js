// The stadium, the 22 players and the camera.
import * as THREE from './vendor/three.module.min.js';
import { BLOCK, ARMS_UP, CROUCH, DT, FALL, HEADING, NUMBERS, PHASE, SPEED, STRIDE, THROW, X, Z } from './plays.js';

const OFFENSE = { jersey: '#e2492f', helmet: '#fbf7ee', pants: '#fbf7ee', trim: '#8f2416', mask: '#8f2416', number: '#ffffff' };
const DEFENSE = { jersey: '#1f3568', helmet: '#1f3568', pants: '#c3ccda', trim: '#f2c230', mask: '#dfe4ec', number: '#ffffff' };
const SKIN = ['#8d5a3b', '#c68d63', '#6b4128', '#e0ac82'];
const HALF = 26.667;                 // half the field's width in yards
const { cos, sin, max, min, PI } = Math;
const mix = (a, b, t) => a + (b - a) * t;

// Merge simple shapes into one flat-shaded, vertex-coloured geometry.
function merge(parts) {
  const position = [], normal = [], color = [];
  for (const [shape, hex, x = 0, y = 0, z = 0, rx = 0, ry = 0, rz = 0] of parts) {
    const g = shape.index ? shape.toNonIndexed() : shape.clone();
    g.applyMatrix4(new THREE.Matrix4().compose(new THREE.Vector3(x, y, z),
      new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz)), new THREE.Vector3(1, 1, 1)));
    g.computeVertexNormals();
    const c = new THREE.Color(hex);
    position.push(...g.attributes.position.array);
    normal.push(...g.attributes.normal.array);
    for (let i = 0; i < g.attributes.position.count; i++) color.push(c.r, c.g, c.b);
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  out.setAttribute('normal', new THREE.Float32BufferAttribute(normal, 3));
  out.setAttribute('color', new THREE.Float32BufferAttribute(color, 3));
  return out;
}

const box = (x, y, z) => new THREE.BoxGeometry(x, y, z);
const tube = (top, bottom, h, n = 7) => new THREE.CylinderGeometry(top, bottom, h, n);

// Players face +x. Limbs hang from their joint, so each geometry starts at y = 0.
function kit(team) {
  const torso = tube(.3, .23, .56, 8); torso.scale(.78, 1, 1.15);
  const hips = tube(.24, .23, .24, 8); hips.scale(.85, 1, 1.1);
  const pads = new THREE.SphereGeometry(.42, 10, 5, 0, PI * 2, 0, PI / 2); pads.scale(.68, .58, 1.12);
  return {
    torso: merge([
      [hips, team.pants, 0, .06, 0], [torso, team.jersey, 0, .42, 0], [pads, team.jersey, 0, .6, 0],
      [box(.3, .05, .5), team.trim, 0, .17, 0],
      [new THREE.SphereGeometry(.225, 14, 11), team.helmet, .04, 1.04, 0],
      [new THREE.TorusGeometry(.214, .02, 5, 18, PI * .85), team.trim, .04, 1.04, 0, 0, 0, .8],
      [box(.08, .2, .27), '#6b4530', .22, .97, 0], [box(.02, .045, .2), '#1b1f29', .262, 1.02, 0],
      ...[.96, .89].map(y => [box(.05, .028, .3), team.mask, .31, y, 0]), [box(.04, .13, .028), team.mask, .325, .925, 0],
      ...[-.15, .15].map(z => [box(.16, .028, .028), team.mask, .25, .925, z]),
    ]),
    upperArm: merge([[tube(.12, .095, .34), team.jersey, 0, -.15, 0]]),
    foreArm: merge([[tube(.075, .06, .3), '#ffffff', 0, -.15, 0], [new THREE.SphereGeometry(.08, 7, 5), '#ffffff', 0, -.33, 0]]),
    thigh: merge([[tube(.155, .115, .5), team.pants, 0, -.24, 0]]),
    shin: merge([[tube(.11, .075, .44), team.jersey, 0, -.22, 0], [box(.3, .11, .13), '#22252d', .07, -.47, 0]]),
  };
}

function numberTexture(n, ink) {
  const c = document.createElement('canvas'); c.width = 128; c.height = 96;
  const g = c.getContext('2d');
  g.font = '700 92px "Barlow Condensed", "Arial Narrow", sans-serif';
  g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillStyle = ink; g.fillText(n, 64, 52);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4;
  return t;
}

class Players {
  constructor(scene) {
    this.rigs = [];
    this.batches = [];
    const material = new THREE.MeshLambertMaterial({ vertexColors: true });
    [OFFENSE, DEFENSE].forEach((team, side) => {
      const parts = kit(team), batch = {};
      for (const [name, geometry] of Object.entries(parts)) {
        const count = name === 'torso' ? 11 : 22;
        const mesh = new THREE.InstancedMesh(geometry, material, count);
        mesh.castShadow = true; mesh.frustumCulled = false;
        if (name === 'foreArm') for (let i = 0; i < 22; i++) mesh.setColorAt(i, new THREE.Color(SKIN[((i >> 1) * 7 + side * 3) % 4]));
        scene.add(mesh); batch[name] = mesh;
      }
      this.batches.push(batch);
      for (let i = 0; i < 11; i++) this.rigs.push(this.rig(scene, NUMBERS[side * 11 + i], team, side * 11 + i));
    });
  }

  rig(scene, number, team, index) {
    const node = (parent, x, y, z) => { const o = new THREE.Object3D(); o.position.set(x, y, z); parent.add(o); return o; };
    const root = new THREE.Object3D(); scene.add(root);
    const tilt = node(root, 0, 0, 0), hip = node(tilt, 0, 1, 0), torso = node(hip, 0, 0, 0);
    const r = { root, tilt, hip, torso, arms: [], legs: [] };
    for (const side of [-1, 1]) {
      const shoulder = node(torso, 0, .7, side * .42), elbow = node(shoulder, 0, -.32, 0);
      const joint = node(hip, 0, 0, side * .145), knee = node(joint, 0, -.48, 0);
      r.arms.push([shoulder, elbow]); r.legs.push([joint, knee]);
    }
    const label = new THREE.MeshLambertMaterial({ map: numberTexture(number, team.number), transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 });
    for (const [x, turn] of [[.262, PI / 2], [-.262, -PI / 2]]) {
      const plane = new THREE.Mesh(new THREE.PlaneGeometry(.52, .39), label);
      plane.position.set(x, .47, 0); plane.rotation.y = turn; torso.add(plane);
    }
    // Linemen are bigger.
    const big = index < 5 || (index > 10 && index < 15);
    root.scale.set(big ? 1.16 : 1.04, 1.04, big ? 1.16 : 1.04);
    return r;
  }

  pose(data, frame, blend, limit) {
    const a = frame * 22 * STRIDE, b = min(frame + 1, limit - 1) * 22 * STRIDE;
    this.rigs.forEach((r, i) => {
      const v = k => mix(data[a + i * STRIDE + k], data[b + i * STRIDE + k], blend);
      let turn = data[b + i * STRIDE + HEADING] - data[a + i * STRIDE + HEADING];
      turn = Math.atan2(sin(turn), cos(turn));
      const heading = data[a + i * STRIDE + HEADING] + turn * blend;
      const run = min(v(SPEED) / 6.5, 1.15), phase = v(PHASE), crouch = v(CROUCH), block = v(BLOCK), fall = v(FALL), up = v(ARMS_UP), pass = v(THROW);
      const upright = 1 - fall;
      const lean = (.1 + .26 * run) * (1 - crouch) + crouch * .98 + block * .22;

      r.root.position.set(v(X), 0, v(Z));
      r.root.rotation.y = -heading;
      r.torso.rotation.set(sin(phase) * .07 * run, -sin(phase) * .16 * run, -lean * upright);

      let height = 0;
      r.legs.forEach(([hip, knee], n) => {
        const p = phase + n * PI;
        const swing = sin(p) * .82 * run + .1 * run, lift = (.2 + .95 * max(0, cos(p))) * run;
        const thigh = mix(swing + block * .3 + .04, 1.12, crouch) * upright + fall * (n ? .55 : .1);
        const bend = mix(lift + block * .5 + .08, 1.62, crouch) * upright + fall * (n ? 1 : .3);
        hip.rotation.set((n ? -1 : 1) * -(crouch * .22 + block * .12 + .03), 0, thigh);
        knee.rotation.z = -bend;
        height = max(height, .48 * cos(thigh) + .5 * cos(thigh - bend));
      });
      r.hip.position.y = mix(height + Math.abs(cos(phase)) * .06 * run, .28, fall);
      r.tilt.rotation.z = -1.42 * fall;

      r.arms.forEach(([shoulder, elbow], n) => {
        const p = phase + (n ? 0 : PI), side = n ? 1 : -1;
        let raise = sin(p) * .75 * run + .08, bend = .3 + 1.15 * run, out = .1;
        raise = mix(raise, n ? .95 : 1.05, crouch); bend = mix(bend, .15, crouch);
        raise = mix(raise, 1.25, block); bend = mix(bend, .55, block);
        const carrying = this.carrier === i && !pass;
        if (carrying && (i === 5 || n)) { raise = mix(.35, 2.2, fall * .3); bend = i === 5 ? 1.9 : 1.75; out = i === 5 ? -.25 : .02; }
        if (pass > 0 && pass < 1 && n) { const w = pass < .5 ? pass / .5 : 1; raise = pass < .5 ? mix(.9, 2.6, w) : mix(2.6, .4, (pass - .5) / .5); bend = pass < .5 ? mix(1.8, 1.7, w) : .2; }
        raise = mix(raise, 2.75, up); bend = mix(bend, .25, up); out = mix(out, .22, up);
        raise = mix(raise, 2.1, fall); bend = mix(bend, .5, fall);
        shoulder.rotation.set(-side * out, 0, raise + lean * upright * .55);
        elbow.rotation.z = bend;
      });

      r.root.updateMatrixWorld(true);
      const batch = this.batches[i < 11 ? 0 : 1], k = i % 11;
      batch.torso.setMatrixAt(k, r.torso.matrixWorld);
      for (const n of [0, 1]) {
        batch.upperArm.setMatrixAt(k * 2 + n, r.arms[n][0].matrixWorld); batch.foreArm.setMatrixAt(k * 2 + n, r.arms[n][1].matrixWorld);
        batch.thigh.setMatrixAt(k * 2 + n, r.legs[n][0].matrixWorld); batch.shin.setMatrixAt(k * 2 + n, r.legs[n][1].matrixWorld);
      }
    });
    for (const batch of this.batches) for (const mesh of Object.values(batch)) mesh.instanceMatrix.needsUpdate = true;
  }
}

function fieldTexture(size) {
  const S = size / 120, c = document.createElement('canvas');
  c.width = size; c.height = Math.round(HALF * 2 * S);
  const g = c.getContext('2d'), px = x => (x + 10) * S, pz = z => (z + HALF) * S;
  for (let x = -10; x < 110; x += 5) { g.fillStyle = (x / 5) % 2 ? '#4d8a41' : '#57974a'; g.fillRect(px(x), 0, 5 * S + 1, c.height); }
  for (const [x, color, word, turn] of [[-10, '#1f3568', 'PLAY CALLER', -PI / 2], [100, '#c23c25', 'DEEP Q', PI / 2]]) {
    g.fillStyle = color; g.fillRect(px(x), 0, 10 * S, c.height);
    g.save(); g.translate(px(x + 5), c.height / 2); g.rotate(turn);
    g.fillStyle = '#ffffffe6'; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.font = `700 ${7.6 * S}px "Barlow Condensed", "Arial Narrow", sans-serif`;
    if ('letterSpacing' in g) g.letterSpacing = `${1.4 * S}px`;
    g.fillText(word, 0, .4 * S); g.restore();
  }
  g.fillStyle = '#fbfbf4';
  const line = (x, z, w, h) => g.fillRect(px(x) - w * S / 2, pz(z), w * S, h * S);
  for (let x = 0; x <= 100; x += 5) line(x, -HALF, x % 100 ? .16 : .32, HALF * 2);
  for (let x = 1; x < 100; x++) if (x % 5) for (const z of [-HALF + .5, -3.4, 2.75, HALF - 1.15]) line(x, z, .12, .65);
  g.fillRect(0, 0, c.width, .5 * S); g.fillRect(0, c.height - .5 * S, c.width, .5 * S);
  g.fillRect(0, 0, .5 * S, c.height); g.fillRect(c.width - .5 * S, 0, .5 * S, c.height);
  g.font = `700 ${3.1 * S}px "Barlow Condensed", "Arial Narrow", sans-serif`; g.textAlign = 'center'; g.textBaseline = 'middle';
  for (let x = 10; x < 100; x += 10) {
    const n = String(x > 50 ? 100 - x : x);
    for (const [z, turn] of [[16.5, 0], [-16.5, PI]]) {
      g.save(); g.translate(px(x), pz(z)); g.rotate(turn);
      g.fillText(n[0], -1.25 * S, 0); g.fillText(n[1], 1.25 * S, 0); g.restore();
    }
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function stadium(scene) {
  const solid = color => new THREE.MeshLambertMaterial({ color });
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(420, 320), solid('#4b7f43')); ground.rotation.x = -PI / 2; ground.position.set(50, -.05, 0); ground.receiveShadow = true; scene.add(ground);

  // Goalposts: crossbar at 10 feet, uprights 18.5 feet apart.
  const yellow = solid('#f4c92e');
  for (const [x, away] of [[-10, -1], [110, 1]]) {
    const add = (g, px, y, z) => { const m = new THREE.Mesh(g, yellow); m.position.set(px, y, z); m.castShadow = true; scene.add(m); };
    add(tube(.16, .16, 3.33, 8), x + away * 1.6, 1.66, 0); add(box(1.7, .16, .16), x + away * .8, 3.33, 0);
    add(box(.14, .14, 6.17), x, 3.33, 0); add(box(.12, 10, .12), x, 8.3, -3.08); add(box(.12, 10, .12), x, 8.3, 3.08);
  }
  const pylon = solid('#ef7d2b');
  for (const x of [0, 100]) for (const z of [-HALF, HALF]) { const m = new THREE.Mesh(box(.2, .5, .2), pylon); m.position.set(x, .25, z); scene.add(m); }

  // Stands on all four sides, filled with a quiet, low-contrast crowd.
  const seats = [], tier = solid('#8c93a1'), wall = solid('#26375c');
  const stand = (length, place, rows) => {
    for (let r = 0; r < rows; r++) {
      const step = new THREE.Mesh(box(length, .95, 1.7), tier);
      place(step, 0, .9 + r * .95, r * 1.7); scene.add(step);
      for (let s = -length / 2 + 1; s < length / 2; s += 1.25) seats.push([place, s + (r % 2) * .5, 1.75 + r * .95, r * 1.7]);
    }
    const front = new THREE.Mesh(box(length, 1.5, .3), wall); place(front, 0, .75, -1); scene.add(front);
  };
  const along = sign => (o, s, y, out) => { o.position.set(50 + s, y, sign * (37 + out)); };
  const across = (base, sign) => (o, s, y, out) => { o.position.set(base + sign * out, y, s); o.rotation.y = PI / 2; };
  stand(136, along(-1), 13); stand(136, along(1), 5);
  stand(66, across(125, 1), 12); stand(66, across(-25, -1), 8);
  const crowd = new THREE.InstancedMesh(box(.62, .9, .5), new THREE.MeshLambertMaterial(), seats.length);
  const shades = ['#a9aebb', '#9aa3b5', '#b9b3ad', '#8791a8', '#c0887b', '#7484a6'].map(c => new THREE.Color(c)), dummy = new THREE.Object3D();
  seats.forEach(([place, s, y, out], i) => { dummy.rotation.y = 0; place(dummy, s, y, out); dummy.updateMatrix(); crowd.setMatrixAt(i, dummy.matrix); crowd.setColorAt(i, shades[(i * 2654435761 >>> 9) % 6]); });
  scene.add(crowd);
}

export const CAMERAS = {
  behind: { label: 'Behind the offense', yaw: 0, pitch: .33, distance: 18, ahead: 4.5, follow: .8, fov: 46 },
  sideline: { label: 'Sideline', yaw: -PI / 2, pitch: .3, distance: 47, ahead: 3, follow: .25, fov: 27 },
  overhead: { label: 'Overhead', yaw: 0, pitch: 1.12, distance: 50, ahead: 5, follow: .2, fov: 40 },
};

export class Stage {
  constructor(canvas) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    const scene = this.scene = new THREE.Scene();
    scene.background = new THREE.Color('#a9cbdd'); scene.fog = new THREE.Fog('#b9d2dc', 90, 260);
    scene.add(new THREE.HemisphereLight('#dfeeff', '#6d8a55', 1.55));
    const sun = this.sun = new THREE.DirectionalLight('#fff0d2', 2.5);
    sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -.0006; sun.shadow.normalBias = .03;
    Object.assign(sun.shadow.camera, { left: -38, right: 38, top: 38, bottom: -38, near: 1, far: 120 });
    scene.add(sun, sun.target);

    const field = new THREE.Mesh(new THREE.PlaneGeometry(120, HALF * 2), new THREE.MeshLambertMaterial({ map: fieldTexture(min(4096, this.renderer.capabilities.maxTextureSize)) }));
    field.material.map.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
    field.rotation.x = -PI / 2; field.position.x = 50; field.receiveShadow = true; scene.add(field);
    stadium(scene);

    const marker = (color, order) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(.22, HALF * 2), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: .9, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1 - order }));
      m.rotation.x = -PI / 2; m.position.y = .015 + order * .005; m.renderOrder = order; scene.add(m); return m;
    };
    this.scrimmage = marker('#2456d6', 1); this.firstDown = marker('#ffd21f', 2);

    const shape = new THREE.SphereGeometry(.165, 12, 9); shape.scale(1.75, 1, 1);
    this.ball = new THREE.Mesh(merge([[shape, '#7a3f1d'], [box(.2, .02, .03), '#ffffff', 0, .165, 0]]), new THREE.MeshLambertMaterial({ vertexColors: true }));
    this.ball.castShadow = true; scene.add(this.ball);
    this.players = new Players(scene);

    this.camera = new THREE.PerspectiveCamera(46, 16 / 9, .3, 400);
    this.setCamera('behind');
  }

  setCamera(name) { this.view = { ...CAMERAS[name], name }; }

  orbit(dx, dy) {
    this.view.yaw += dx * .006;
    this.view.pitch = min(1.45, max(.06, this.view.pitch + dy * .005));
  }

  resize(width, height, ratio) {
    this.renderer.setPixelRatio(ratio); this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
  }

  show(play, time) {
    const at = min(max(time / DT, 0), play.frames - 1), f = Math.floor(at), g = min(f + 1, play.frames - 1), u = at - f;
    this.players.carrier = play.holderAt(time);
    this.players.pose(play.players, f, u, play.frames);
    const b = k => mix(play.ball[f * 6 + k], play.ball[g * 6 + k], u);
    this.ball.position.set(b(0), b(1), b(2));
    this.ball.quaternion.setFromUnitVectors(new THREE.Vector3(1, 0, 0), new THREE.Vector3(b(3), b(4), b(5) || 1e-4).normalize());
    this.scrimmage.position.x = play.scrimmage;
    this.firstDown.position.x = play.firstDown; this.firstDown.visible = play.firstDown < 100;

    const v = this.view, x = mix(play.focus[f * 2], play.focus[g * 2], u), z = mix(play.focus[f * 2 + 1], play.focus[g * 2 + 1], u);
    const wide = max(1, 1.35 / this.camera.aspect), d = v.distance * wide;
    // Start a touch closer and ease out as the ball is snapped.
    const push = v.name === 'behind' ? 1 - .1 * (1 - min(1, max(0, (time - 1) / 1.6))) : 1;
    const tx = x + v.ahead, tz = z * v.follow;
    this.camera.position.set(tx - cos(v.yaw) * cos(v.pitch) * d * push, max(1, .8 + sin(v.pitch) * d * push), tz - sin(v.yaw) * cos(v.pitch) * d * push);
    this.camera.fov = v.fov; this.camera.updateProjectionMatrix();
    // Tip the camera up a little to keep a high ball in the picture.
    this.camera.lookAt(tx, .8 + max(0, this.ball.position.y - 2) * (play.kick ? .75 : .3), tz);
    this.sun.position.set(x - 24, 38, z + 30); this.sun.target.position.set(x + 4, 0, z);
    this.renderer.render(this.scene, this.camera);
  }
}
