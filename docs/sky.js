// A galaxy sky: a nebula painted once on the graphics card, with stars that twinkle in front of it.
import * as THREE from 'three';

const TILT = [.25, .8, .5];          // the axis the galaxy's bright band circles

const NEBULA = `
  varying vec3 way;
  float hash(vec3 p) { p = fract(p * .3183099 + .1); p *= 17.; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
  float noise(vec3 p) {
    vec3 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
    return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
  }
  float cloud(vec3 p) { float v = 0., a = .5; for (int i = 0; i < 6; i++) { v += a * noise(p); p = p * 2.03 + 11.7; a *= .5; } return v; }
  void main() {
    vec3 d = normalize(way);
    // Bend the clouds with more clouds, which gives them their swirl.
    vec3 bend = vec3(cloud(d * 2.1 + 3.), cloud(d * 2.1 + 17.), cloud(d * 2.1 + 31.)) - .5;
    vec3 q = d * 2.6 + bend * 2.4;
    float gas = smoothstep(.3, .78, cloud(q)), veil = smoothstep(.36, .76, cloud(q * 1.3 + 9.)), dust = smoothstep(.46, .72, cloud(q * 1.9 + 23.));
    float off = dot(d + bend * .35, normalize(vec3(${TILT})));
    float band = exp(-off * off * 9.), core = exp(-off * off * 60.);
    vec3 c = mix(vec3(.008, .006, .035), vec3(.03, .012, .11), d.y * .5 + .5);
    c += vec3(.20, .035, .62) * gas * (.35 + .9 * band);
    c += vec3(.95, .07, .48) * veil * gas * (.15 + 1.15 * band);
    c += vec3(.02, .38, .85) * smoothstep(.45, .8, cloud(q * .9 + 41.)) * (.35 + .65 * band);
    c += vec3(1., .62, .80) * core * gas * veil * .9;
    c *= 1. - .72 * dust * band;
    gl_FragColor = vec4(c, 1.);
  }`;

export class Sky {
  constructor(scene, renderer) {
    const group = this.group = new THREE.Group();
    this.clock = 0; this.still = false; this.last = 0;

    // Paint the nebula into a cube once, so it costs almost nothing per frame.
    const cube = new THREE.WebGLCubeRenderTarget(1024, { type: THREE.HalfFloatType });
    const booth = new THREE.Scene(), painter = new THREE.CubeCamera(.1, 10, cube);
    booth.add(new THREE.Mesh(new THREE.SphereGeometry(5, 48, 24), new THREE.ShaderMaterial({
      side: THREE.BackSide, fragmentShader: NEBULA,
      vertexShader: 'varying vec3 way; void main() { way = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
    })));
    painter.update(renderer, booth);
    booth.children[0].geometry.dispose(); booth.children[0].material.dispose();
    const dome = new THREE.Mesh(new THREE.SphereGeometry(300, 48, 24), new THREE.ShaderMaterial({
      side: THREE.BackSide, depthTest: false, depthWrite: false, uniforms: { cube: { value: cube.texture } },
      vertexShader: 'varying vec3 way; void main() { way = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
      fragmentShader: 'uniform samplerCube cube; varying vec3 way; void main() { gl_FragColor = vec4(textureCube(cube, vec3(-way.x, way.yz)).rgb, 1.);\n#include <colorspace_fragment>\n}',
    }));
    dome.renderOrder = -2;

    // Stars, thicker along the band. A few are bright enough to flare.
    let seed = 7;
    const random = () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    const axis = new THREE.Vector3(...TILT).normalize(), way = new THREE.Vector3();
    const place = [], look = [], tint = [], tints = ['#ffffff', '#ffffff', '#cfe3ff', '#9fd0ff', '#ffd3ee', '#e2c6ff'].map(c => new THREE.Color(c));
    while (place.length < 3 * 5200) {
      const y = random() * 2 - 1, turn = random() * 2 * Math.PI, r = Math.sqrt(1 - y * y);
      way.set(r * Math.cos(turn), y, r * Math.sin(turn));
      const off = way.dot(axis);
      if (random() > .3 + .7 * Math.exp(-off * off * 7)) continue;
      const rank = random(), flare = rank > .985;
      place.push(way.x * 290, way.y * 290, way.z * 290);
      look.push(flare ? 13 + random() * 11 : 1.5 + 2.6 * rank ** 5, random() * 6.283, flare ? 1 : 0);
      const c = tints[Math.floor(random() * 6)], bright = flare ? 1 : .35 + .65 * random();
      tint.push(c.r * bright, c.g * bright, c.b * bright);
    }
    const points = new THREE.BufferGeometry();
    points.setAttribute('position', new THREE.Float32BufferAttribute(place, 3));
    points.setAttribute('look', new THREE.Float32BufferAttribute(look, 3));
    points.setAttribute('tint', new THREE.Float32BufferAttribute(tint, 3));
    const stars = this.stars = new THREE.Points(points, new THREE.ShaderMaterial({
      // Not marked transparent, so the stars are drawn before the stadium and stay behind it.
      depthTest: false, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: { time: { value: 0 }, scale: { value: 1 } },
      vertexShader: `attribute vec3 look, tint; uniform float time, scale; varying vec3 color; varying float flare;
        void main() {
          color = tint * (.72 + .28 * sin(time * (1.1 + fract(look.y * 3.7) * 1.9) + look.y)); flare = look.z;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); gl_PointSize = look.x * scale;
        }`,
      fragmentShader: `varying vec3 color; varying float flare;
        void main() {
          vec2 p = abs(gl_PointCoord * 2. - 1.); float r = length(p);
          float dot = 1. - smoothstep(.35, 1., r);
          float cross = (exp(-r * r * 60.) * 1.6 + exp(-r * r * 9.) * .3 + (exp(-p.x * 26.) * (1. - p.y) + exp(-p.y * 26.) * (1. - p.x)) * .8) * (1. - smoothstep(.8, 1., r));
          gl_FragColor = vec4(color * mix(dot, cross, flare), 1.);
          #include <colorspace_fragment>
        }`,
    }));
    stars.renderOrder = -1;
    for (const o of [dome, stars]) { o.frustumCulled = false; group.add(o); }
    scene.add(group);
  }

  // Keep the sky centred on the camera, turning slowly unless `still` is set.
  update(camera, height) {
    const now = performance.now() / 1000;
    if (!this.still) this.clock += Math.min(.1, now - this.last);
    this.last = now;
    this.group.position.copy(camera.position);
    this.group.rotation.y = this.clock * .006;
    this.stars.material.uniforms.time.value = this.clock;
    this.stars.material.uniforms.scale.value = Math.max(1, height / 720);
  }
}
