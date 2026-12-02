import init, { Sim, GpuSim } from './pkg/ferro_web.js';
import { Renderer } from './render.js';

const $ = (id) => document.getElementById(id);
const num = (id) => parseFloat($(id).value);
const err = (e) => { $('err').textContent = e ? String(e.message || e) : ''; };

await init();
const renderer = new Renderer($('view'));
let sim = null, paused = false;
// GPU mode: `sim` is a GpuSim. Its readbacks are async, and parameter changes
// must wait until a readback finishes, so UI changes made meanwhile queue up.
let gpuMode = false, busy = false, pending = [], generation = 0;
const GPU_SOLVERS = ['cutoff', 'direct'];

if (!navigator.gpu) {
  $('gpu').disabled = true;
  $('gpunote').textContent = '(not available in this browser)';
}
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

async function reset() {
  syncSolverUI();
  const gen = ++generation;
  const wantGpu = $('gpu').checked && GPU_SOLVERS.includes($('solver').value);
  if ($('gpu').checked && !wantGpu) $('gpunote').textContent = '(FMM and PME run on the CPU)';
  const args = [parseInt($('n').value), num('phi'), $('boundary').value === 'walls', $('solver').value,
    num('rc'), num('lambda'), num('kt'), num('gamma'), BigInt(parseInt($('seed').value) || 1)];
  try {
    const old = sim;
    sim = null;
    while (busy) await new Promise((r) => setTimeout(r, 5)); // let a pending readback finish
    old?.free();
    const next = wantGpu ? await GpuSim.create(...args) : new Sim(...args);
    if (gen !== generation) { next.free(); return; } // superseded by a newer reset
    gpuMode = wantGpu;
    if (gpuMode) $('gpunote').textContent = next.adapter();
    const f = fieldVec();
    next.set_field(f[0], f[1], f[2]);
    renderer.setBox(next.side());
    stepTimes = [];
    sim = next;
    err(null);
  } catch (e) { sim = null; err(e); }
}

function live(fn) {
  const run = () => { if (!sim) return; try { fn(); err(null); } catch (e) { err(e); } };
  return () => (busy ? pending.push(run) : run());
}
$('lambda').addEventListener('input', live(() => sim.set_lambda(num('lambda'))));
$('kt').addEventListener('input', live(() => sim.set_kt(num('kt'))));
$('gamma').addEventListener('input', live(() => sim.set_gamma(num('gamma'))));
const setField = live(() => { const f = fieldVec(); sim.set_field(f[0], f[1], f[2]); });
$('field').addEventListener('input', setField);
$('axis').addEventListener('change', setField);
// On the GPU a new cutoff can change the cell layout, so rebuild there.
$('rc').addEventListener('change', () => (gpuMode ? reset() : live(() => sim.set_solver($('solver').value, num('rc')))()));
$('solver').addEventListener('change', () => {
  const before = $('boundary').value;
  syncSolverUI();
  if ($('boundary').value !== before) return reset(); // boundary changed: need a new box
  if ($('gpu').checked) return reset(); // GPU: other layout, or back to the CPU for FMM/PME
  live(() => sim.set_solver($('solver').value, num('rc')))();
});
$('boundary').addEventListener('change', () => {
  const need = NEEDS[$('solver').value];
  if (need && need !== $('boundary').value) $('solver').value = 'cutoff';
  reset();
});
$('reset').addEventListener('click', reset);
$('gpu').addEventListener('change', reset);
$('pause').addEventListener('click', () => { paused = !paused; $('pause').textContent = paused ? 'Run' : 'Pause'; });

async function showStats(stepsPerSec) {
  const s = gpuMode ? await sim.stats() : sim.stats();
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
async function frame(t) {
  const s = sim;
  if (s) {
    busy = true;
    try {
      const n = parseInt($('spf').value);
      const t0 = performance.now();
      if (!paused) s.step(n);
      let pos, dir;
      if (gpuMode) {
        // Wait for the GPU to finish the steps and copy positions back.
        const buf = await s.read_positions();
        const k = buf.length / 2;
        pos = buf.subarray(0, k);
        dir = buf.subarray(k);
      } else {
        pos = s.positions();
        dir = s.orientations();
      }
      if (!paused) {
        stepTimes.push([performance.now() - t0, n]);
        if (stepTimes.length > 30) stepTimes.shift();
      }
      if (s === sim) {
        const ax = [0, 0, 0];
        ax[parseInt($('axis').value)] = 1;
        renderer.setField(ax, num('field'));
        renderer.update(pos, dir);
        if (t - lastStats > 250) {
          const ms = stepTimes.reduce((a, [dt]) => a + dt, 0), steps = stepTimes.reduce((a, [, k]) => a + k, 0);
          await showStats(paused || !ms ? 0 : (1000 * steps) / ms);
          lastStats = t;
        }
      }
    } catch (e) { err(e); }
    busy = false;
    for (const f of pending.splice(0)) f();
  }
  renderer.draw();
  requestAnimationFrame(frame);
}

reset();
requestAnimationFrame(frame);
