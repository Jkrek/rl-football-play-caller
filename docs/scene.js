// The stadium, the 22 players and the camera.
import * as THREE from 'three';
import { Team } from './player.js';
import { DT } from './plays.js';
import { Sky } from './sky.js';
import { Stadium } from './stadium.js';

const HALF = 26.667;                 // half the field's width in yards
const { cos, sin, max, min, PI } = Math;
const mix = (a, b, t) => a + (b - a) * t;
const smooth = v => { const t = min(1, max(0, v)); return t * t * (3 - 2 * t); };

const box = (x, y, z) => new THREE.BoxGeometry(x, y, z);
const tube = (top, bottom, h, n = 7) => new THREE.CylinderGeometry(top, bottom, h, n);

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

function goals(scene) {
  const solid = color => new THREE.MeshLambertMaterial({ color });
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(700, 600), solid('#1b2138')); ground.rotation.x = -PI / 2; ground.position.set(50, -.3, 0); scene.add(ground);

  // Goalposts: crossbar at 10 feet, uprights 18.5 feet apart.
  const yellow = solid('#f4c92e');
  for (const [x, away] of [[-10, -1], [110, 1]]) {
    const add = (g, px, y, z) => { const m = new THREE.Mesh(g, yellow); m.position.set(px, y, z); m.castShadow = true; scene.add(m); };
    add(tube(.16, .16, 3.33, 8), x + away * 1.6, 1.66, 0); add(box(1.7, .16, .16), x + away * .8, 3.33, 0);
    add(box(.14, .14, 6.17), x, 3.33, 0); add(box(.12, 10, .12), x, 8.3, -3.08); add(box(.12, 10, .12), x, 8.3, 3.08);
  }
  const pylon = solid('#ef7d2b');
  for (const x of [0, 100]) for (const z of [-HALF, HALF]) { const m = new THREE.Mesh(box(.2, .5, .2), pylon); m.position.set(x, .25, z); scene.add(m); }
}

export const CAMERAS = {
  behind: { label: 'Behind', yaw: 0, pitch: .23, distance: 18, ahead: 5, follow: .8, fov: 50 },
  sideline: { label: 'Sideline', yaw: -PI / 2, pitch: .17, distance: 47, ahead: 3, follow: .25, fov: 32 },
  close: { label: 'Close-up', yaw: -2.15, pitch: .14, distance: 9.5, ahead: 0, follow: 1, fov: 36, aim: 1.9 },
  overhead: { label: 'Overhead', yaw: 0, pitch: 1.12, distance: 50, ahead: 5, follow: .2, fov: 40 },
};

export class Stage {
  // `model` is the loaded docs/player.glb and `bowl` is docs/stadium.glb.
  constructor(canvas, model, bowl) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    const scene = this.scene = new THREE.Scene();
    scene.background = new THREE.Color('#0a0620'); scene.fog = new THREE.Fog('#2a1455', 70, 230);
    this.sky = new Sky(scene, this.renderer);
    // Violet light from the sky, white from the stadium's floodlights.
    scene.add(new THREE.HemisphereLight('#cdbcff', '#4f6a58', 1.35));
    const sun = this.sun = new THREE.DirectionalLight('#f6f4ff', 2.6);
    sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -.0006; sun.shadow.normalBias = .03;
    Object.assign(sun.shadow.camera, { left: -38, right: 38, top: 38, bottom: -38, near: 1, far: 120 });
    scene.add(sun, sun.target);

    const field = new THREE.Mesh(new THREE.PlaneGeometry(120, HALF * 2), new THREE.MeshLambertMaterial({ map: fieldTexture(min(4096, this.renderer.capabilities.maxTextureSize)) }));
    field.material.map.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
    field.rotation.x = -PI / 2; field.position.x = 50; field.receiveShadow = true; scene.add(field);
    goals(scene);
    this.stadium = new Stadium(scene, bowl);

    const marker = (color, order) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(.22, HALF * 2), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: .9, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1 - order }));
      m.rotation.x = -PI / 2; m.position.y = .015 + order * .005; m.renderOrder = order; scene.add(m); return m;
    };
    this.scrimmage = marker('#2456d6', 1); this.firstDown = marker('#ffd21f', 2);

    this.team = new Team(scene, model, this.renderer);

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
    this.team.pose(play, time, f, g, u);
    this.scrimmage.position.x = play.scrimmage;
    this.firstDown.position.x = play.firstDown; this.firstDown.visible = play.firstDown < 100;

    const v = this.view, x = mix(play.focus[f * 2], play.focus[g * 2], u), z = mix(play.focus[f * 2 + 1], play.focus[g * 2 + 1], u);
    const wide = max(1, 1.35 / this.camera.aspect), d = v.distance * wide;
    // Near the goal the video board is almost overhead, so step back and look up to keep it in the picture.
    const near = v.name === 'behind' ? smooth((x - 50) / 38) : 0;
    // Start a touch closer and ease out as the ball is snapped.
    const push = (1 + .2 * near) * (v.name !== 'behind' ? 1 : 1 - .1 * (1 - min(1, max(0, (time - 1) / 1.6))));
    const tx = x + v.ahead, tz = z * v.follow;
    this.camera.position.set(tx - cos(v.yaw) * cos(v.pitch) * d * push, max(1, .8 + sin(v.pitch) * d * push), tz - sin(v.yaw) * cos(v.pitch) * d * push);
    this.camera.fov = v.fov + 5 * near; this.camera.updateProjectionMatrix();
    // Tip the camera up a little to keep a high ball in the picture.
    // After a score, look up at the video board.
    const lift = this.scored && v.name === 'behind' ? smooth((time - play.whistle + .3) / 1.1) : 0;
    this.camera.lookAt(tx, (v.aim ?? .8) + max(4.6 * lift, 3 * near) + max(0, this.team.ball.position.y - 2) * (play.kick ? .75 : .3), tz);
    this.sun.position.set(x - 24, 38, z + 30); this.sun.target.position.set(x + 4, 0, z);
    this.stadium.clear(this.camera.position);
    this.sky.update(this.camera, this.renderer.domElement.height);
    this.renderer.render(this.scene, this.camera);
  }
}
