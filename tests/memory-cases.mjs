// Deterministic cases. Only the field and protocol in this repository are required.
import assert from 'node:assert/strict';
import { randomStream } from '../Tools/MemoryReplay/field.mjs';
import { seedOf, range } from '../study/shared.mjs';
import { clear, copy, count, design, horizon, N, seam, train } from '../study/design.mjs';
import { runOffline } from '../study/offline.mjs';
import { probe } from '../study/readout.mjs';

function readout(d, m, w = m.w) {
  assert.equal(m.cfg.boot, 0, 'background must be off during testing');
  const cues = probe(d, m, { w });
  assert.equal(cues.length, 6);
  return {
    exact: cues.filter(r => r.aligned_hit > 0).length,
    near: cues.filter(r => r.aligned_near).length,
    trained: cues.filter(r => r.trained_near).length
  };
}

// Reset the detector at the start of the observation window. A sustained
// high state counts only once until both halves go low again.
export function returnDetector() {
  let low = 0, high = 0, armed = false;
  return (left, right, allowed = true) => {
    low = left <= 3 && right <= 3 ? low + 1 : 0;
    if (low >= 3) armed = true;
    high = left >= 29 && right >= 29 && allowed ? high + 1 : 0;
    if (!armed || high < 2) return 0;
    armed = false;
    return 1;
  };
}

function drive(m, d, duration) {
  // Restart the same random stream for each arm of a paired network.
  const rng = randomStream(seedOf('pulses:' + d.seed));
  let draws = 0, pulses = 0;
  m.cfg.boot = duration ? m.t + duration : 0;
  m.cfg.noise = 1e-4;
  m.rng = () => {
    const u = rng();
    draws++;
    if (u < m.cfg.noise) pulses++;
    return u;
  };
  return () => {
    assert.equal(draws, duration * N);
    m.cfg.boot = 0;
    return pulses;
  };
}

function restart(d, src, arm, duration) {
  const m = copy(src, arm === 'cut' || arm === 'naive' ? [] : src.links);
  clear(m);
  if (arm === 'naive') m.w.fill(0);
  const stop = drive(m, d, duration);
  const rows = range(3).map(() => ({
    detect: returnDetector(), strict: returnDetector(), returns: 0, clean: 0
  }));
  let total = 0, tail = 0;
  for (let t = 1; t <= horizon; t++) {
    const n = m.step();
    total += n;
    if (t <= 3500) continue;
    tail += n;
    for (let j = 0; j < 3; j++) {
      const x = count(m.f, d.ids[j]), y = count(m.f, d.ids[j + 3]);
      rows[j].returns += rows[j].detect(x, y);
      rows[j].clean += rows[j].strict(x, y, n - x - y <= 6);
    }
  }
  const pulses = stop();
  const { near, exact, trained } = readout(d, m);
  assert.equal(exact, 0);
  assert.equal(trained, 0);
  return {
    pulses, total, tail, near,
    repeated: Number(rows.some(r => r.returns >= 2)),
    strict: Number(rows.some(r => r.clean >= 2))
  };
}

export function restartCases(i) {
  const d = design('background', i), { m } = train(d);
  const result = {};
  for (const [arm, steps] of Object.entries({zero: 0, full: horizon, stop: 1000, cut: 1000, naive: 1000})) {
    result[arm] = restart(d, m, arm, steps);
  }
  assert.equal(result.zero.total, 0);
  assert.equal(result.naive.tail, 0);
  assert.equal(result.stop.pulses, result.cut.pulses);
  assert.equal(result.stop.pulses, result.naive.pulses);
  return result;
}

export function completionCases(split, i) {
  const d = design(split, i), { m } = train(d);
  const result = {};
  for (const arm of ['keep', 'cut']) {
    const branch = copy(m, arm === 'keep' ? m.links : []);
    runOffline(branch, d);
    result[arm] = readout(d, branch);
  }
  return result;
}

export function ablationCases(i) {
  const d = design('background', i), { m } = train(d);
  const result = { frozen: readout(d, m).near };
  for (const [background, duration] of [['silent', 0], ['sparse', horizon]]) {
    const group = result[background] = {};
    for (const arm of ['keep', 'cut', 'noD', 'noH']) {
      const branch = copy(m, arm === 'cut' ? [] : m.links);
      const stop = drive(branch, d, duration);
      runOffline(branch, d, arm);
      stop();
      // Disabling local inhibition is an offline intervention only.
      branch.cfg.gain = m.cfg.gain;
      group[arm] = readout(d, branch).near;
      if (arm === 'keep') {
        const w = branch.w.slice();
        for (const edge of seam) w[edge] = 0;
        group.noSeam = readout(d, branch, w).near;
      }
    }
  }
  return result;
}
