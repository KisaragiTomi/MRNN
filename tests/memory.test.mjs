import test from 'node:test';
import assert from 'node:assert/strict';
import { Field, defaults, lattice } from '../Tools/MemoryReplay/field.mjs';
import { clear } from '../study/design.mjs';
import { completionCases, ablationCases, restartCases, returnDetector } from './memory-cases.mjs';

test('nine cells: clearing concentration erases the location of the first pulse', () => {
  function centre(first, reset) {
    const m = new Field({ ...defaults, n: 3, gain: 0, boot: 0 }, 'fixed',
      { w: new Float64Array(lattice(3).a.length) });
    m.c[first] = 0.5;
    m.step();
    // Isolate diffusion and decay from recurrent input, learning and residual excitation.
    m.w.fill(0);
    m.d.fill(0);
    if (reset) clear(m);
    m.c[4] += 0.2;
    m.step();
    return [Number(m.c[4].toFixed(4)), m.f[4]];
  }
  assert.deepEqual(centre(4, false), [0.27, 1]);
  assert.deepEqual(centre(0, false), [0.1161, 0]);
  for (const first of [0, 4]) assert.deepEqual(centre(first, true), [0.108, 0]);
});

test('mismatched halves: removal time changes near completion for test network 0', () => {
  assert.deepEqual(completionCases('test', 0), {
    keep: { exact: 0, near: 2, trained: 0 },
    cut: { exact: 0, near: 0, trained: 0 }
  });
});

test('a long high state counts once; a second return must follow three low steps', () => {
  const detect = returnDetector();
  const low = () => detect(3, 3), high = () => detect(29, 29);
  assert.deepEqual([low(), low(), high(), high()], [0, 0, 0, 0]);
  assert.deepEqual([low(), low(), low(), high(), high(), high()], [0, 0, 0, 0, 1, 0]);
  assert.deepEqual([low(), low(), low(), high(), detect(29, 29, false), high(), high()],
    [0, 0, 0, 0, 0, 0, 1]);
});

test('after reset: matched short drives, late reactivation and six fresh cues', () => {
  const { zero, full, stop, cut, naive } = restartCases(0);
  assert.equal(zero.total, 0);
  assert.equal(full.pulses, 746);
  assert.equal(stop.pulses, 190);
  assert.equal(naive.tail, 0);
  assert.ok(cut.tail > 0, 'the cut network still fires');
  assert.deepEqual([zero, full, stop, cut, naive].map(r => [r.repeated, r.strict, r.near]),
    [[0, 0, 0], [1, 1, 6], [1, 1, 6], [0, 0, 0], [0, 0, 0]]);
});

test('offline ablations: no input versus a paired sparse pulse stream', () => {
  assert.deepEqual(ablationCases(0), {
    frozen: 0,
    silent: { keep: 4, cut: 0, noD: 0, noH: 0, noSeam: 0 },
    sparse: { keep: 6, cut: 2, noD: 2, noH: 0, noSeam: 0 }
  });
});
