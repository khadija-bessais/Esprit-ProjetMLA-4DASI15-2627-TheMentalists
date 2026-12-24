// Scènes Three.js : hélice d'ADN, particules et journal en 3D.
import * as THREE from './vendor/three.module.min.js';

const VIOLET = 0x6a4cc4, PINK = 0xe07aa4, LILAC = 0xb9a4ea;
const ZONES = { benign: 0x2b9a70, uncertain: 0xe0a021, malignant: 0xd13f55 };

function stage(canvas, { fov = 35, z = 10 } = {}) {
  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(fov, 1, 0.1, 100);
  camera.position.z = z;
  scene.add(new THREE.HemisphereLight(0xffffff, 0xc9a8dc, 2.2));
  const lamp = new THREE.DirectionalLight(0xffffff, 2.6);
  lamp.position.set(3, 5, 6);
  scene.add(lamp);
  const fit = () => {
    const w = canvas.clientWidth, h = canvas.clientHeight, ratio = Math.min(devicePixelRatio || 1, 2);
    if (!w || !h) return false;
    if (canvas.width !== Math.floor(w * ratio) || canvas.height !== Math.floor(h * ratio)) {
      renderer.setPixelRatio(ratio);
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    return true;
  };
  return { renderer, scene, camera, lamp, fit };
}

/* ---------- Hélice d'ADN, derrière le nom de l'équipe ---------- */
export function dna(canvas, { pointer }) {
  const { renderer, scene, camera, lamp, fit } = stage(canvas, { fov: 30, z: 9 });
  const PAIRS = 84, STEP = 0.24, group = new THREE.Group();
  const shiny = { roughness: 0.28, metalness: 0.1 };
  const beads = new THREE.InstancedMesh(new THREE.SphereGeometry(0.13, 20, 14), new THREE.MeshStandardMaterial(shiny), PAIRS * 2);
  const rungs = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.035, 0.035, 1, 8), new THREE.MeshStandardMaterial(shiny), PAIRS * 2);
  const color = new THREE.Color(), bases = [LILAC, 0xf3b3cb, 0x8fd0c0, 0xf4cf8e];
  for (let i = 0; i < PAIRS; i++) {
    beads.setColorAt(i * 2, color.set(VIOLET));
    beads.setColorAt(i * 2 + 1, color.set(PINK));
    const pair = (i * 7) % 4 < 2 ? 0 : 2;               // les bases vont toujours par deux
    rungs.setColorAt(i * 2, color.set(bases[pair]));
    rungs.setColorAt(i * 2 + 1, color.set(bases[pair + 1]));
  }
  group.add(beads, rungs);
  scene.add(group);
  const item = new THREE.Object3D();
  return (time) => {
    if (!fit()) return;
    for (let i = 0; i < PAIRS; i++) {
      const x = (i - (PAIRS - 1) / 2) * STEP, a = i * 0.36 + time * 0.8, radius = 0.95 + 0.08 * Math.sin(time * 1.4 + i * 0.3);
      const y = Math.cos(a) * radius, z = Math.sin(a) * radius;
      for (const side of [0, 1]) {
        const s = side ? -1 : 1;
        item.rotation.set(0, 0, 0); item.scale.setScalar(1); item.position.set(x, y * s, z * s);
        item.updateMatrix(); beads.setMatrixAt(i * 2 + side, item.matrix);
        item.position.set(x, y * s / 2, z * s / 2); item.rotation.x = a; item.scale.set(1, radius, 1);
        item.updateMatrix(); rungs.setMatrixAt(i * 2 + side, item.matrix);
      }
    }
    beads.instanceMatrix.needsUpdate = rungs.instanceMatrix.needsUpdate = true;
    group.rotation.set(pointer.y * 0.12, pointer.x * 0.1, 0.05 + Math.sin(time * 0.3) * 0.03);
    lamp.position.x = 3 + pointer.x * 5;
    renderer.render(scene, camera);
  };
}

/* ---------- Particules : ruban rose, cellule, ADN ---------- */
export function morph(canvas, { pointer }) {
  const { renderer, scene, camera, fit } = stage(canvas, { z: 7.6 });
  const COUNT = 9000, shapes = [0, 1, 2].map(() => new Float32Array(COUNT * 3)), seeds = new Float32Array(COUNT);
  const rand = (a, b) => a + Math.random() * (b - a);
  const direction = () => {
    const u = rand(-1, 1), a = rand(0, Math.PI * 2), r = Math.sqrt(1 - u * u);
    return [r * Math.cos(a), u, r * Math.sin(a)];
  };
  for (let i = 0; i < COUNT; i++) {
    // Ruban : une boucle en haut, deux pans croisés en bas
    const t = rand(-1.36, 1.36), dx = 3 * t * t - 1, dy = -2.6 * t, n = Math.hypot(dx * 1.25, dy) || 1, w = rand(-0.24, 0.24);
    shapes[0].set([1.25 * t * (t * t - 1) - (dy / n) * w, 1.45 - 1.6 * t * t + (dx * 1.25 / n) * w, t * 0.22 + rand(-0.03, 0.03)], i * 3);
    // Cellule : un noyau bosselé et une membrane
    const [x, y, z] = direction(), nucleus = i % 5 < 3;
    const r = nucleus ? 0.85 + 0.09 * Math.sin(x * 6) * Math.cos(y * 7 + z * 4) : 1.6 + 0.05 * Math.sin(y * 5 + x * 3);
    shapes[1].set([x * r, y * r, z * r], i * 3);
    // ADN : deux brins et leurs barreaux
    const h = rand(-2.6, 2.6), kind = i % 4, level = kind === 3 ? Math.round(h / 0.26) * 0.26 : h, a = level * 2.3;
    const s = kind === 3 ? rand(-1, 1) : kind % 2 ? 1 : -1, blur = kind === 3 ? 0.02 : 0.07;
    shapes[2].set([level + rand(-blur, blur), Math.cos(a) * 0.95 * s + rand(-blur, blur), Math.sin(a) * 0.95 * s + rand(-blur, blur)], i * 3);
    seeds[i] = Math.random();
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(shapes[0], 3));
  geometry.setAttribute('shapeB', new THREE.BufferAttribute(shapes[1], 3));
  geometry.setAttribute('shapeC', new THREE.BufferAttribute(shapes[2], 3));
  geometry.setAttribute('seed', new THREE.BufferAttribute(seeds, 1));
  const uniforms = { phase: { value: 0 }, time: { value: 0 }, size: { value: 1 }, violet: { value: new THREE.Color(0x5a3fb0) }, pink: { value: new THREE.Color(0xdb5f92) } };
  const points = new THREE.Points(geometry, new THREE.ShaderMaterial({
    uniforms, transparent: true, depthWrite: false,
    vertexShader: `
      attribute vec3 shapeB, shapeC; attribute float seed;
      uniform float phase, time, size; varying float tint; varying float fade;
      vec3 shape(float k) { return k < .5 ? position : k < 1.5 ? shapeB : shapeC; }
      void main() {
        float k = floor(phase), t = smoothstep(0., 1., clamp((phase - k) * 1.5 - seed * .5, 0., 1.));
        vec3 p = mix(shape(k), shape(mod(k + 1., 3.)), t);
        float burst = sin(t * 3.14159), a = burst * (1.2 + seed * 2.);
        p.xz = mat2(cos(a), -sin(a), sin(a), cos(a)) * p.xz;
        p *= 1. + burst * (.25 + seed * .5);
        p += .02 * sin(time * 1.5 + seed * vec3(40., 70., 90.));
        // Couleur : ruban rose, puis violet et rose
        float b = length(shapeB) < 1.2 ? 0. : 1., c = clamp(shapeC.y * .5 + .5, 0., 1.);
        vec3 tints = vec3(1., b, c);
        float from = k < .5 ? tints.x : k < 1.5 ? tints.y : tints.z, to = k < .5 ? tints.y : k < 1.5 ? tints.z : tints.x;
        tint = mix(from, to, t);
        vec4 view = modelViewMatrix * vec4(p, 1.);
        fade = clamp(1.25 + (view.z + 7.6) * .3, .3, 1.);
        gl_PointSize = size * (.6 + seed * .8) / -view.z;
        gl_Position = projectionMatrix * view;
      }`,
    fragmentShader: `
      uniform vec3 violet, pink; varying float tint; varying float fade;
      void main() {
        float d = length(gl_PointCoord - .5);
        if (d > .5) discard;
        gl_FragColor = vec4(mix(violet, pink, tint) + .25 * (1. - d * 2.), smoothstep(.5, .3, d) * .8 * fade);
        #include <colorspace_fragment>
      }`,
  }));
  points.frustumCulled = false;
  scene.add(points);
  const HOLD = 4, MOVE = 2.2, look = { x: 0, y: 0 };
  return (time) => {
    if (!fit()) return;
    const at = time / (HOLD + MOVE), step = Math.floor(at), rest = (at - step) * (HOLD + MOVE);
    uniforms.phase.value = (step % 3) + Math.min(0.9999, Math.max(0, (rest - HOLD) / MOVE));
    uniforms.time.value = time;
    uniforms.size.value = canvas.height * 0.085;
    look.x += (pointer.x - look.x) * 0.05; look.y += (pointer.y - look.y) * 0.05;
    points.rotation.set(look.y * 0.25, Math.sin(time * 0.5) * 0.55 + look.x * 0.4, 0);
    renderer.render(scene, camera);
  };
}

/* ---------- Journal : une bille par analyse ---------- */
export function timeline(canvas, { pointer, motion, data, onHover }) {
  const { renderer, scene, camera, fit } = stage(canvas, { fov: 32 });
  const rows = [...data.rows].reverse(), n = rows.length;   // de la plus ancienne à la plus récente
  const WIDTH = 9, HEIGHT = 2.6, gap = Math.min(0.9, WIDTH / n), radius = Math.min(0.2, Math.max(0.07, gap * 0.4));
  const group = new THREE.Group();
  group.position.y = -HEIGHT / 2;
  scene.add(group);
  const spots = rows.map((r, i) => new THREE.Vector3((i - (n - 1) / 2) * gap, Number(r.probability) * HEIGHT, 0));

  const balls = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 28, 20), new THREE.MeshStandardMaterial({ roughness: 0.25, metalness: 0.1 }), n);
  const stems = new THREE.InstancedMesh(new THREE.CylinderGeometry(radius * 0.16, radius * 0.16, 1, 8), new THREE.MeshStandardMaterial({ roughness: 0.6 }), n);
  const color = new THREE.Color();
  rows.forEach((r, i) => { balls.setColorAt(i, color.set(ZONES[r.zone])); stems.setColorAt(i, color.lerp(new THREE.Color(0xffffff), 0.45)); });
  group.add(balls, stems);

  // Trois niveaux : le sol et les deux seuils du modèle
  const plate = new THREE.PlaneGeometry(WIDTH + 1, 1.8);
  for (const [level, tint, opacity] of [[0, VIOLET, 0.16], [data.low, ZONES.uncertain, 0.2], [data.high, ZONES.malignant, 0.16]]) {
    const plane = new THREE.Mesh(plate, new THREE.MeshBasicMaterial({ color: tint, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false }));
    plane.rotation.x = -Math.PI / 2;
    plane.position.y = level * HEIGHT;
    group.add(plane);
  }

  const ray = new THREE.Raycaster(), cursor = new THREE.Vector2(), item = new THREE.Object3D(), size = new Float32Array(n);
  let inside = false, hover = null, turn = 0, tilt = 0;
  canvas.addEventListener('pointermove', (e) => {
    const box = canvas.getBoundingClientRect();
    cursor.set(((e.clientX - box.left) / box.width) * 2 - 1, 1 - ((e.clientY - box.top) / box.height) * 2);
    inside = true;
  });
  canvas.addEventListener('pointerleave', () => { inside = false; });
  return (time) => {
    if (!fit()) return;
    const live = motion();
    // Recule la caméra pour garder toute la largeur visible, même sur téléphone
    const half = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)), wide = Math.max(4, (n * gap) / 2 + 0.7);
    camera.position.set(0, 1.5, Math.max(7, wide / (half * camera.aspect) + 1));
    camera.lookAt(0, 0, 0);
    turn += ((live ? Math.sin(time * 0.4) * 0.14 + pointer.x * 0.12 : 0) - turn) * (live ? 0.06 : 1);
    tilt += ((live ? pointer.y * 0.05 : 0) - tilt) * (live ? 0.06 : 1);
    group.rotation.set(tilt, turn, 0);
    spots.forEach((p, i) => {
      const t = live ? Math.min(1, Math.max(0, time * 1.4 - (i / n) * 1.4)) : 1, rise = 1 - (1 - t) ** 3;
      const y = Math.max(0.001, p.y * rise);
      size[i] += ((i === hover ? 1.5 : 1) - size[i]) * (live ? 0.2 : 1);
      item.position.set(p.x, y + (live ? Math.sin(time * 1.6 + i * 0.7) * 0.03 : 0), 0);
      item.scale.setScalar(radius * size[i] * Math.max(0.001, rise));
      item.updateMatrix(); balls.setMatrixAt(i, item.matrix);
      item.position.y = y / 2; item.scale.set(1, y, 1);
      item.updateMatrix(); stems.setMatrixAt(i, item.matrix);
    });
    balls.instanceMatrix.needsUpdate = stems.instanceMatrix.needsUpdate = true;
    balls.computeBoundingSphere();
    scene.updateMatrixWorld();
    hover = null;
    if (inside) {
      ray.setFromCamera(cursor, camera);
      hover = ray.intersectObject(balls)[0]?.instanceId ?? null;
    }
    onHover(hover === null ? '' : rows[hover]);
    renderer.render(scene, camera);
  };
}
