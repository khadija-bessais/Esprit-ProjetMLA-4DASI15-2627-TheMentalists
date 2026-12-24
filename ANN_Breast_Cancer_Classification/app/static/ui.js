import { CellScene } from './cell3d.js';
import { extrude, network } from './depth.js';

const root = document.documentElement;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const motion = () => root.dataset.motion !== 'off';
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const number = (text) => { const t = text.trim().replace(',', '.'); return t === '' ? NaN : Number(t); };

const pointer = { x: 0, y: 0 };                       // de -1 à 1
addEventListener('pointermove', (e) => {
  pointer.x = (e.clientX / innerWidth) * 2 - 1;
  pointer.y = (e.clientY / innerHeight) * 2 - 1;
}, { passive: true });

/* ---------- Apparition au défilement ---------- */
const revealer = new IntersectionObserver((entries) => {
  entries.filter((e) => e.isIntersecting).forEach((e, i) => {
    e.target.style.setProperty('--delay', `${Math.min(i, 8) * 60}ms`);
    e.target.classList.add('in');
    revealer.unobserve(e.target);
  });
}, { threshold: 0.08 });
$$('.reveal').forEach((el) => revealer.observe(el));

/* ---------- Compteurs : la valeur exacte est déjà dans la page ---------- */
$$('[data-count]').forEach((el) => {
  if (!motion()) return;
  const text = el.textContent, end = Number(el.dataset.count), start = performance.now(), duration = 1100;
  const finish = () => { el.textContent = text; };
  const step = (now) => {
    const t = (now - start) / duration;
    if (t >= 1) return finish();
    el.textContent = (end * (1 - (1 - Math.max(t, 0)) ** 4)).toFixed(1).replace('.', ',') + '\u00a0%';
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
  setTimeout(finish, duration + 200);
});

/* ---------- Inclinaison 3D et reflet ---------- */
if (matchMedia('(hover: hover) and (pointer: fine)').matches) {
  $$('.tilt').forEach((card) => {
    card.addEventListener('pointermove', (e) => {
      if (!motion()) return;
      const box = card.getBoundingClientRect();
      const x = (e.clientX - box.left) / box.width, y = (e.clientY - box.top) / box.height;
      const max = box.width > 400 ? 4 : 9;
      card.style.setProperty('--ry', `${(x - 0.5) * 2 * max}deg`);
      card.style.setProperty('--rx', `${(0.5 - y) * 2 * max}deg`);
      card.style.setProperty('--mx', `${x * 100}%`);
      card.style.setProperty('--my', `${y * 100}%`);
    });
    card.addEventListener('pointerleave', () => {
      card.style.setProperty('--rx', '0deg');
      card.style.setProperty('--ry', '0deg');
    });
  });
}

/* ---------- Onde au clic ---------- */
document.addEventListener('pointerdown', (e) => {
  const target = e.target.closest('button, .btn, .example');
  if (!target || !motion()) return;
  const box = target.getBoundingClientRect(), wave = document.createElement('span');
  wave.className = 'wave';
  wave.style.left = `${e.clientX - box.left}px`;
  wave.style.top = `${e.clientY - box.top}px`;
  target.append(wave);
  setTimeout(() => wave.remove(), 650);
});

/* ---------- Chargement ---------- */
const setLoading = (on) => {
  root.classList.toggle('loading', on);
  $$('button[data-busy]').forEach((b) => b.toggleAttribute('aria-busy', on));
};
$$('form').forEach((form) => form.addEventListener('submit', () => setLoading(true)));
document.addEventListener('click', (e) => {
  const link = e.target.closest('a[href]');
  if (!link || e.defaultPrevented || e.ctrlKey || e.metaKey || e.shiftKey || link.target || link.hasAttribute('download')) return;
  if (link.origin === location.origin && !link.hash) setLoading(true);
});
addEventListener('pageshow', () => setLoading(false));

/* ---------- Interrupteur des animations ---------- */
const motionButton = $('#motion');
const showMotion = () => { motionButton.textContent = motion() ? 'Désactiver les animations' : 'Activer les animations'; };
motionButton.hidden = false;
showMotion();
motionButton.addEventListener('click', () => {
  root.dataset.motion = motion() ? 'off' : 'on';
  try { localStorage.setItem('motion', root.dataset.motion); } catch { /* stockage indisponible */ }
  showMotion();
  wake();
});

/* ---------- Formulaire : retour immédiat ---------- */
const inputs = $$('.inputs input');
const measures = {};                                  // mesure -> position dans la plage, de 0 à 1
if (inputs.length) {
  const counter = $('#filled'), bar = $('#filled-bar'), stale = $('#stale');
  const read = (input) => {
    const { min, max, median } = input.dataset, value = number(input.value);
    const filled = input.value.trim() !== '', valid = filled && Number.isFinite(value) && value >= 0;
    const at = (v) => clamp((v - min) / (max - min), 0, 1);
    measures[input.name] = at(valid ? value : Number(median));
    const cell = input.closest('td');
    cell.classList.toggle('ok', valid);
    cell.classList.toggle('out', valid && (value < Number(min) || value > Number(max)));
    cell.classList.toggle('bad', filled && !valid);
    cell.style.setProperty('--at', `${measures[input.name] * 100}%`);
    return valid;
  };
  const update = () => {
    const done = inputs.filter(read).length;
    counter.textContent = `${done} / ${inputs.length} mesures saisies`;
    bar.style.transform = `scaleX(${done / inputs.length})`;
    wake();
  };
  inputs.forEach((input) => input.addEventListener('input', () => {
    update();
    if (stale) { stale.hidden = false; $('.result').classList.add('is-stale'); }
  }));
  addEventListener('pageshow', update);
}

/* ---------- Dépôt de fichier ---------- */
const drop = $('.drop');
if (drop) {
  const file = $('input', drop), name = $('.file-name', drop);
  const show = () => {
    drop.classList.toggle('has-file', file.files.length > 0);
    name.textContent = file.files.length ? file.files[0].name : 'Aucun fichier choisi';
  };
  file.addEventListener('change', show);
  for (const type of ['dragenter', 'dragover']) drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add('over'); });
  for (const type of ['dragleave', 'drop']) drop.addEventListener(type, () => drop.classList.remove('over'));
  drop.addEventListener('drop', (e) => {
    e.preventDefault();
    if (e.dataTransfer.files.length) { file.files = e.dataTransfer.files; show(); }
  });
  addEventListener('pageshow', show);
}

/* ---------- Scènes 3D ---------- */
const VIOLET = [0.21, 0.13, 0.46], LILAC = [0.52, 0.40, 0.80], EOSIN = [0.93, 0.55, 0.70];
const RIMS = { benign: [0.25, 0.75, 0.55], uncertain: [0.95, 0.65, 0.2], malignant: [0.95, 0.25, 0.3] };
const scenes = [];

const make = (selector, options, build) => {
  const canvas = $(selector);
  if (!canvas) return;
  try {
    const scene = new CellScene(canvas, options);
    const entry = { visible: true, render: build(scene, canvas) };
    new IntersectionObserver(([e]) => { entry.visible = e.isIntersecting; wake(); }).observe(canvas);
    canvas.addEventListener('webglcontextlost', () => { entry.visible = false; canvas.hidden = true; });
    scenes.push(entry);
  } catch { canvas.parentElement.classList.add('no-3d'); }
};

make('#backdrop', { detail: 3, maxRatio: 0.6 }, (scene) => {
  const cells = [[-4.6, 1.7, -3, .8], [4.9, 2.1, -4, 1], [3.9, -2.3, -2.5, .6], [-4.1, -2.4, -4.5, 1.1], [.6, 3.2, -6, .9], [-1.2, -3.6, -5, .7]];
  let x = 0, y = 0;
  return (time) => {
    x += (pointer.x - x) * 0.05; y += (pointer.y - y) * 0.05;
    scene.begin(time, [0.4, 0.8, 0.8]);
    cells.forEach(([cx, cy, cz, size], i) => {
      const near = 1 / (1 - cz * 0.25);                // les cellules proches bougent davantage
      const offset = [cx - x * near * 0.9, cy + y * near * 0.6 + (scrollY / innerHeight) * near * 1.6 + Math.sin(time * 0.25 + i * 2) * 0.12, cz];
      const pose = { offset, rx: time * 0.05 + i, ry: time * 0.07 + i * 2, seed: i * 7.3 };
      scene.draw({ ...pose, scale: size * 0.5, core: LILAC, edge: EOSIN, alpha: 0.8 });
      scene.draw({ ...pose, scale: size, core: EOSIN, edge: EOSIN, shell: true, alpha: 0.7 });
    });
  };
});

make('#cell', { detail: 5 }, (scene, canvas) => {
  const spin = { x: 0.3, y: 0, vx: 0, vy: 0.004 }, look = { x: 0, y: 0 };
  let drag = null, shown = null;
  canvas.addEventListener('pointerdown', (e) => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); wake(); });
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return;
    spin.vy = (e.clientX - drag[0]) * 0.008; spin.vx = (e.clientY - drag[1]) * 0.008;
    spin.y += spin.vy; spin.x = clamp(spin.x + spin.vx, -1.4, 1.4);
    drag = [e.clientX, e.clientY];
    wake();
  });
  for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, () => { drag = null; });
  return (time) => {
    const m = (name) => measures[name] ?? 0.25;
    const target = {
      scale: 0.72 + 0.62 * m('radius1'), lump: 0.01 + 0.19 * (m('concavity3') + m('concave_points3')),
      rough: 0.045 * m('smoothness1') * (0.3 + m('concavity3')), stretch: 0.22 * m('symmetry1'), grain: 0.25 + 1.3 * m('texture1'),
    };
    shown ??= { ...target };
    for (const k in target) shown[k] += (target[k] - shown[k]) * (motion() ? 0.08 : 1);
    if (!drag && motion()) {
      spin.vy += (0.004 - spin.vy) * 0.04; spin.vx *= 0.94;
      spin.y += spin.vy; spin.x = clamp(spin.x + spin.vx, -1.4, 1.4);
    }
    look.x += (pointer.x - look.x) * 0.06; look.y += (pointer.y - look.y) * 0.06;
    scene.begin(time, [0.5 + look.x * 0.8, 0.8 - look.y * 0.8, 0.9]);
    const pose = { rx: spin.x, ry: spin.y, seed: 3.1 };
    scene.draw({ ...pose, ...shown, core: VIOLET, edge: LILAC, rim: RIMS[canvas.dataset.zone] ?? LILAC });
    scene.draw({ ...pose, scale: 1.72, lump: 0.05, seed: 9, core: EOSIN, edge: EOSIN, shell: true });
  };
});

$$('.mark3d').forEach(extrude);

const netCanvas = $('#network');
if (netCanvas) {
  const label = $('#net-label');
  const entry = { visible: true, render: network(netCanvas, JSON.parse($('#network-data').textContent), {
    motion, pointer, onHover: (text) => { if (label.textContent !== (text ?? '')) label.textContent = text ?? ''; },
  }) };
  new IntersectionObserver(([e]) => { entry.visible = e.isIntersecting; wake(); }).observe(netCanvas);
  netCanvas.addEventListener('pointermove', wake);
  netCanvas.addEventListener('pointerleave', wake);
  scenes.push(entry);
}

/* ---------- Scènes Three.js : chargées seulement si la page en contient ---------- */
const THREE_SCENES = {
  '#dna': (lib, canvas) => lib.dna(canvas, { pointer }),
  '#morph': (lib, canvas) => lib.morph(canvas, { pointer }),
  '#timeline': (lib, canvas) => {
    const label = $('#time-label');
    canvas.addEventListener('pointermove', wake);
    canvas.addEventListener('pointerleave', wake);
    return lib.timeline(canvas, {
      pointer, motion, data: JSON.parse($('#timeline-data').textContent),
      onHover: (row) => {
        const text = row ? `${row.date.replace('T', ' ')} : ${(row.probability * 100).toFixed(1).replace('.', ',')} %` : '';
        if (label.textContent !== text) label.textContent = text;
      },
    });
  },
};
const wanted = Object.keys(THREE_SCENES).filter((s) => $(s));
if (wanted.length) import('./scenes3.js').then((lib) => {
  for (const selector of wanted) {
    const canvas = $(selector);
    try {
      const entry = { visible: true, render: THREE_SCENES[selector](lib, canvas) };
      new IntersectionObserver(([e]) => { entry.visible = e.isIntersecting; wake(); }).observe(canvas);
      canvas.addEventListener('webglcontextlost', () => { entry.visible = false; canvas.hidden = true; });
      scenes.push(entry);
      canvas.classList.add('ready');
    } catch { canvas.parentElement.classList.add('no-3d'); }
  }
  wake();
}).catch(() => wanted.forEach((s) => $(s).parentElement.classList.add('no-3d')));

/* ---------- Copie des commandes ---------- */
if (navigator.clipboard) $$('.copy').forEach((button) => {
  button.hidden = false;
  button.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(button.previousElementSibling.textContent); } catch { return; }
    button.textContent = 'Copié';
    $('#copied').textContent = 'Commande copiée';
    setTimeout(() => { button.textContent = 'Copier'; $('#copied').textContent = ''; }, 1600);
  });
});

let frame = 0, last = 0, clock = 0;
function loop(now) {
  frame = 0;
  if (now - last > 15) {
    clock += motion() ? Math.min(now - last, 60) / 1000 : 0;
    last = now;
    scenes.filter((s) => s.visible).forEach((s) => s.render(clock));
    root.style.setProperty('--px', pointer.x.toFixed(3));
    root.style.setProperty('--py', pointer.y.toFixed(3));
  }
  if (motion() && !document.hidden) wake();
}
function wake() { frame ||= requestAnimationFrame(loop); }
document.addEventListener('visibilitychange', wake);
addEventListener('resize', wake);
addEventListener('scroll', wake, { passive: true });
wake();
window.uiReady = true;
