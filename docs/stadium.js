// The stadium from Blender (tools/stadium/build.py), with a crowd in the seats and a video
// board that follows the play.
import * as THREE from 'three';
import { GLTFLoader } from './vendor/loaders/GLTFLoader.js';

const SHIRTS = ['#8f3325', '#7a2c22', '#2a3d78', '#1f3062', '#5d6684', '#7c849c', '#4a5272', '#8a8792', '#363f5e', '#9a8038'].map(c => new THREE.Color(c));
const SKIN = ['#8d5a3b', '#b97f57', '#5d3826', '#d9a27a'].map(c => new THREE.Color(c));
const GLOWS = { ribbon: '#a884ff', lamp: '#fffaf0', glass: '#6f8fd8' };
const DECK_FRONT = 51.5;             // where the upper deck starts, in yards from midfield
const { abs, hypot, max, min } = Math;

export const loadStadium = async url => (await new GLTFLoader().loadAsync(url)).scene;

// A steady random number for each fan.
const scatter = i => { let t = Math.imul(i + 1, 0x9E3779B1); t = Math.imul(t ^ t >>> 15, 0x85EBCA6B); t = Math.imul(t ^ t >>> 13, 0xC2B2AE35); return ((t ^ t >>> 16) >>> 0) / 4294967296; };

export class Stadium {
  constructor(scene, model) {
    const materials = {}, sections = new Map(), seats = [], glows = [];
    const paint = ({ name, color }) => materials[name] ??= GLOWS[name.slice(8)]
      ? new THREE.MeshBasicMaterial({ color: GLOWS[name.slice(8)], fog: false }) : new THREE.MeshLambertMaterial({ color });
    const section = name => { if (!sections.has(name)) { const g = new THREE.Group(); g.userData.near = []; sections.set(name, g); scene.add(g); } return sections.get(name); };
    model.updateMatrixWorld(true);
    model.traverse(o => {
      const name = o.isMesh && o.parent !== model ? o.parent.name || o.name : o.name;
      if (o.isPoints) seats.push([name.replace('seats_', ''), o.geometry.attributes.position]);
      else if (name.startsWith('glow_')) glows.push(o.getWorldPosition(new THREE.Vector3()));
      else if (o.isMesh) {
        const mesh = new THREE.Mesh(o.geometry, name === 'screen' ? this.screen() : paint(o.material));
        mesh.receiveShadow = name === 'ground';
        const home = name.match(/^(bowl|deck)_(\w+)/);
        (home ? section(home[1] === 'deck' ? 'deck' : home[2]) : scene).add(mesh);
      }
    });

    const body = new THREE.CylinderGeometry(.2, .27, .72, 5, 1, true); body.translate(0, .36, 0); body.scale(1, 1, .7);
    const head = new THREE.IcosahedronGeometry(.17, 0); head.translate(0, .88, 0);
    const at = new THREE.Object3D();
    let fan = 0;
    for (const [name, place] of seats) {
      const count = place.count, group = section(name);
      const bodies = new THREE.InstancedMesh(body, new THREE.MeshLambertMaterial(), count), heads = new THREE.InstancedMesh(head, new THREE.MeshLambertMaterial(), count);
      for (let i = 0; i < count; i++, fan++) {
        const x = place.getX(i), z = place.getZ(i), a = scatter(fan), b = scatter(fan + 50021);
        const size = b < .05 ? 0 : .92 + .2 * a;       // a few empty seats
        at.position.set(x + (a - .5) * .22, place.getY(i), z + (b - .5) * .15);
        at.rotation.y = Math.atan2(min(95, max(5, x)) - x, -z); at.scale.setScalar(size); at.updateMatrix();
        bodies.setMatrixAt(i, at.matrix); heads.setMatrixAt(i, at.matrix);
        bodies.setColorAt(i, SHIRTS[Math.floor(scatter(fan * 7 + 3) * SHIRTS.length)]); heads.setColorAt(i, SKIN[Math.floor(b * 4)]);
        if (i % 9 === 0) group.userData.near.push(x, z);
      }
      group.add(bodies, heads);
    }
    this.sections = [...sections];

    const halo = document.createElement('canvas'); halo.width = halo.height = 64;
    const g = halo.getContext('2d'), fade = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    fade.addColorStop(0, 'rgba(255,248,230,.75)'); fade.addColorStop(.25, 'rgba(222,205,255,.28)'); fade.addColorStop(1, 'rgba(150,120,255,0)');
    g.fillStyle = fade; g.fillRect(0, 0, 64, 64);
    const map = new THREE.CanvasTexture(halo); map.colorSpace = THREE.SRGBColorSpace;
    for (const p of glows) {
      const s = new THREE.Sprite(new THREE.SpriteMaterial({ map, blending: THREE.AdditiveBlending, depthWrite: false, fog: false }));
      s.position.copy(p); s.scale.set(26, 20, 1); scene.add(s);
    }
  }

  screen() {
    this.canvas = document.createElement('canvas'); this.canvas.width = 1408; this.canvas.height = 384;
    this.texture = new THREE.CanvasTexture(this.canvas); this.texture.colorSpace = THREE.SRGBColorSpace; this.texture.flipY = false; this.texture.anisotropy = 8;
    return new THREE.MeshBasicMaterial({ map: this.texture, fog: false });
  }

  // Put two lines on the video board. `loud` lights it up for a score.
  show(title, detail, loud = false) {
    const key = `${title}|${detail}|${loud}`;
    if (key === this.shown) return;
    this.shown = key;
    const c = this.canvas, g = c.getContext('2d'), font = size => `700 ${size}px "Barlow Condensed", "Arial Narrow", sans-serif`;
    const back = g.createLinearGradient(0, 0, c.width, c.height);
    for (const [stop, color] of loud ? [[0, '#c93a22'], [1, '#7d1f6b']] : [[0, '#111a44'], [1, '#2a1455']]) back.addColorStop(stop, color);
    g.fillStyle = back; g.fillRect(0, 0, c.width, c.height);
    g.textAlign = 'center'; g.textBaseline = 'middle';
    let size = 214; g.font = font(size);
    size = min(size, size * 1300 / g.measureText(title).width); g.font = font(size);
    g.fillStyle = loud ? '#fff' : '#ffdf3d'; g.fillText(title, c.width / 2, 142);
    g.font = font(104); g.fillStyle = '#fff'; g.fillText(detail, c.width / 2, 306, 1300);
    this.texture.needsUpdate = true;
  }

  // Hide whichever stand the camera is sitting in, so it never blocks the field.
  clear({ x, y, z }) {
    const out = max(abs(x - 50) - 72, abs(z) - 35);
    for (const [name, group] of this.sections) {
      let hide = false;
      if (name === 'deck') hide = z > DECK_FRONT - 4 && y < 28;
      else if (out > 0 && y < 3.6 + min(out, 21) * .56) {
        const near = group.userData.near;
        for (let i = 0; i < near.length && !hide; i += 2) hide = hypot(near[i] - x, near[i + 1] - z) < 14;
      }
      group.visible = !hide;
    }
  }
}
