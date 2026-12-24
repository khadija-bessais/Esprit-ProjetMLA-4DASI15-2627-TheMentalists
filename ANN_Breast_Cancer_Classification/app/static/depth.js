// Nom de l'équipe en relief et réseau de neurones 3D, sans bibliothèque externe.

/* ---------- Texte en relief : chaque lettre est un empilement de couches ---------- */
const LAYERS = 10;
export function extrude(el) {
  const text = el.textContent.trim(), word = document.createElement('span');
  word.className = 'word';
  word.setAttribute('aria-hidden', 'true');
  [...text].forEach((char, i, all) => {
    const letter = document.createElement('span');
    letter.className = 'letter';
    letter.style.setProperty('--i', i);
    letter.style.setProperty('--mix', `${(i / (all.length - 1)) * 100}%`);
    for (let k = LAYERS; k >= 0; k--) {
      const layer = document.createElement('span');
      layer.textContent = char;
      layer.style.setProperty('--k', k);
      if (k === 0) layer.className = 'front';
      letter.append(layer);
    }
    word.append(letter);
  });
  const label = document.createElement('span');
  label.className = 'sr';
  label.textContent = text;
  el.replaceChildren(label, word);
}

/* ---------- Le vrai réseau : 30 entrées, 15 neurones, 1 sortie ---------- */
const ROSE = '196,58,92', GREEN = '31,111,81';
const COLORS = { input: ['#b9a4ea', '#5a3fa8'], hidden: ['#f3b3cb', '#b8487a'], output: ['#ffd9a0', '#c27c00'] };

function ball([light, dark]) {
  const c = document.createElement('canvas'), g = c.getContext('2d');
  c.width = c.height = 96;
  const fill = g.createRadialGradient(34, 30, 3, 48, 48, 46);
  fill.addColorStop(0, '#fff'); fill.addColorStop(0.28, light); fill.addColorStop(1, dark);
  g.fillStyle = fill; g.beginPath(); g.arc(48, 48, 46, 0, Math.PI * 2); g.fill();
  return c;
}

export function network(canvas, data, { motion, pointer, onHover }) {
  const g = canvas.getContext('2d');
  const sprites = Object.fromEntries(Object.entries(COLORS).map(([k, v]) => [k, ball(v)]));
  const nodes = [];
  // Entrées : 10 mesures en hauteur, 3 statistiques en profondeur
  data.labels.forEach((label, i) => nodes.push({ kind: 'input', r: 0.1, label, p: [-2.3, (4.5 - (i % 10)) * 0.4, (Math.floor(i / 10) - 1) * 0.95] }));
  const inputs = nodes.length, hidden = data.paths[0].length;
  for (let j = 0; j < hidden; j++) nodes.push({ kind: 'hidden', r: 0.15, label: `Neurone caché ${j + 1}`, p: [0.1, (2 - (j % 5)) * 0.7, (Math.floor(j / 5) - (Math.ceil(hidden / 5) - 1) / 2) * 0.95] });
  nodes.push({ kind: 'output', r: 0.3, label: 'Probabilité de malignité', p: [2.4, 0, 0] });

  const links = [], out = nodes.length - 1;
  data.paths.forEach((row, i) => row.forEach((w, j) => links.push({ a: i, b: inputs + j, w })));
  links.sort((x, y) => Math.abs(y.w) - Math.abs(x.w));
  const strongest = Math.abs(links[0].w);
  links.forEach((l, i) => { l.s = Math.abs(l.w) / strongest; l.phase = (i * 0.618) % 1; });
  const totals = data.outputs, top = Math.max(...totals.map(Math.abs));
  totals.forEach((w, j) => links.push({ a: inputs + j, b: out, w: 1, s: Math.abs(w) / top, phase: (j * 0.618) % 1, last: true }));

  const view = { x: -0.22, y: 0.5, vx: 0, vy: 0 };
  let drag = null, hover = null, cursor = null;
  canvas.addEventListener('pointerdown', (e) => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', (e) => {
    const box = canvas.getBoundingClientRect();
    cursor = [e.clientX - box.left, e.clientY - box.top];
    if (drag) {
      view.vy = (e.clientX - drag[0]) * 0.008; view.vx = (e.clientY - drag[1]) * 0.006;
      view.y += view.vy; view.x = Math.max(-1.2, Math.min(1.2, view.x + view.vx));
      drag = [e.clientX, e.clientY];
    }
  });
  for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, () => { drag = null; });
  canvas.addEventListener('pointerleave', () => { cursor = null; });

  return (time) => {
    const ratio = Math.min(devicePixelRatio || 1, 2), W = canvas.clientWidth, H = canvas.clientHeight;
    if (canvas.width !== Math.round(W * ratio) || canvas.height !== Math.round(H * ratio)) { canvas.width = Math.round(W * ratio); canvas.height = Math.round(H * ratio); }
    g.setTransform(ratio, 0, 0, ratio, 0, 0);
    g.clearRect(0, 0, W, H);
    if (motion() && !drag) { view.vy *= 0.95; view.vx *= 0.92; view.y += view.vy; view.x += (-0.22 - view.x) * 0.01 + view.vx; }
    const sway = motion() ? Math.sin(time * 0.35) * 0.35 + pointer.x * 0.12 : 0, ry = view.y + sway, rx = view.x;
    const cy = Math.cos(ry), sy = Math.sin(ry), cx = Math.cos(rx), sx = Math.sin(rx), size = Math.min(W / 6.6, H / 6);
    const project = ([x, y, z]) => {
      const X = x * cy + z * sy, Z0 = z * cy - x * sy, Y = y * cx - Z0 * sx, Z = Z0 * cx + y * sx, k = 7.5 / (7.5 - Z);
      return { x: W / 2 + X * k * size, y: H * 0.54 - Y * k * size, z: Z, k };
    };
    const seen = nodes.map((n) => project(n.p));

    hover = null;
    if (cursor && !drag) {
      let best = 14;
      seen.forEach((s, i) => { const d = Math.hypot(s.x - cursor[0], s.y - cursor[1]) - nodes[i].r * s.k * size; if (d < best) { best = d; hover = i; } });
    }
    onHover(hover === null ? null : nodes[hover].label);

    for (const l of links) {
      const a = seen[l.a], b = seen[l.b], focus = hover === null || l.a === hover || l.b === hover;
      const color = l.last ? '90,63,168' : l.w > 0 ? ROSE : GREEN;
      g.strokeStyle = `rgba(${color},${(hover !== null && focus ? 0.3 + 0.5 * l.s : 0.07 + 0.42 * l.s ** 2) * (focus ? 1 : 0.15)})`;
      g.lineWidth = (0.6 + 1.8 * l.s) * (hover !== null && focus ? 1.5 : 1);
      g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke();
      if (!motion() || !focus || (!l.last && l.s < 0.62)) continue;
      // Impulsions : entrées vers neurones, puis neurones vers sortie
      const t = ((time * 0.32 + l.phase * 0.35) % 1) * 2 - (l.last ? 1 : 0);
      if (t < 0 || t > 1) continue;
      g.fillStyle = `rgba(${color},${Math.sin(t * Math.PI)})`;
      g.beginPath(); g.arc(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, 2.6 * (a.k + (b.k - a.k) * t), 0, Math.PI * 2); g.fill();
    }
    seen.map((s, i) => [s, i]).sort((p, q) => p[0].z - q[0].z).forEach(([s, i]) => {
      const n = nodes[i], beat = n.kind === 'output' && motion() ? 1 + 0.07 * Math.sin(time * 4) : 1;
      const r = n.r * s.k * size * beat * (i === hover ? 1.35 : 1);
      g.globalAlpha = 0.6 + 0.4 * Math.min(1, Math.max(0, (s.z + 2.5) / 4));
      g.drawImage(sprites[n.kind], s.x - r, s.y - r, r * 2, r * 2);
    });
    g.globalAlpha = 1;
  };
}
