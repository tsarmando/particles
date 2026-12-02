import init, { Sim } from './pkg/ferro_web.js';
import { Renderer } from './render.js';

const $ = (id) => document.getElementById(id);
const num = (id) => parseFloat($(id).value);
const err = (e) => { $('err').textContent = e ? String(e.message || e) : ''; };

await init();
const renderer = new Renderer($('view'));
let sim = null, paused = false;
let stepTimes = [];

for (const el of document.querySelectorAll('input[type=range]')) {
  const out = document.querySelector(`output[for=${el.id}]`);
  const show = () => { out.textContent = el.value; };
  el.addEventListener('input', show);
  show();
}

function fieldVec() {
  const v = [0, 0, 0];
  v[parseInt($('axis').value)] = num('field');
  return v;
}

// Which boundary each solver needs: cutoff works with either.
const NEEDS = { pme: 'periodic', fmm: 'walls', direct: 'walls' };

function syncSolverUI() {
  const s = $('solver').value;
  $('rc').disabled = !(s === 'cutoff' || s === 'pme');
  if (NEEDS[s]) $('boundary').value = NEEDS[s];
  $('solvernote').textContent = {
    cutoff: 'Dipoles smoothly truncated at rc. O(N). Periodic or walls.',
    pme: 'Full periodic Ewald sum: real space within rc + particle-mesh FFT. O(N log N). Periodic box.',
    fmm: 'Fast multipole (order 5, θ = 0.7): all pairs, O(N). Walled box.',
    direct: 'Exact all-pairs sum, O(N²). Slow beyond ~2000 particles. Walled box.',
  }[s];
}

function reset() {
  syncSolverUI();
  try {
    sim?.free();
    sim = new Sim(parseInt($('n').value), num('phi'), $('boundary').value === 'walls', $('solver').value,
      num('rc'), num('lambda'), num('kt'), num('gamma'), BigInt(parseInt($('seed').value) || 1));
    const f = fieldVec();
    sim.set_field(f[0], f[1], f[2]);
    renderer.setBox(sim.side());
    err(null);
  } catch (e) { sim = null; err(e); }
}

function live(fn) {
  return () => { if (!sim) return; try { fn(); err(null); } catch (e) { err(e); } };
}
$('lambda').addEventListener('input', live(() => sim.set_lambda(num('lambda'))));
$('kt').addEventListener('input', live(() => sim.set_kt(num('kt'))));
$('gamma').addEventListener('input', live(() => sim.set_gamma(num('gamma'))));
const setField = live(() => { const f = fieldVec(); sim.set_field(f[0], f[1], f[2]); });
$('field').addEventListener('input', setField);
$('axis').addEventListener('change', setField);
$('rc').addEventListener('change', live(() => sim.set_solver($('solver').value, num('rc'))));
$('solver').addEventListener('change', () => {
  const before = $('boundary').value;
  syncSolverUI();
  if ($('boundary').value !== before) return reset(); // boundary changed: need a new box
  live(() => sim.set_solver($('solver').value, num('rc')))();
});
$('boundary').addEventListener('change', () => {
  const need = NEEDS[$('solver').value];
  if (need && need !== $('boundary').value) $('solver').value = 'cutoff';
  reset();
});
$('reset').addEventListener('click', reset);
$('pause').addEventListener('click', () => { paused = !paused; $('pause').textContent = paused ? 'Run' : 'Pause'; });

function showStats(stepsPerSec) {
  const s = sim.stats();
  const axis = parseInt($('axis').value);
  const m = [s[7], s[8], s[9]];
  const rows = [
    ['time', s[0].toFixed(2)],
    ['steps / s', stepsPerSec.toFixed(0)],
    ['kinetic / N', (s[1] + s[2]).toFixed(3)],
    ['dipolar U / N', s[3].toFixed(3)],
    ['total E / N', s[6].toFixed(3)],
    ['M along field', m[axis].toFixed(3)],
    ['|M|', Math.hypot(...m).toFixed(3)],
  ];
  $('stats').innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('');
}

let lastStats = 0;
function frame(t) {
  if (sim) {
    if (!paused) {
      const n = parseInt($('spf').value);
      const t0 = performance.now();
      sim.step(n);
      stepTimes.push([performance.now() - t0, n]);
      if (stepTimes.length > 30) stepTimes.shift();
    }
    const ax = [0, 0, 0];
    ax[parseInt($('axis').value)] = 1;
    renderer.setField(ax, num('field'));
    renderer.update(sim.positions(), sim.orientations());
    if (t - lastStats > 250) {
      const ms = stepTimes.reduce((a, [dt]) => a + dt, 0), steps = stepTimes.reduce((a, [, n]) => a + n, 0);
      showStats(paused || !ms ? 0 : (1000 * steps) / ms);
      lastStats = t;
    }
  }
  renderer.draw();
  requestAnimationFrame(frame);
}

reset();
requestAnimationFrame(frame);
