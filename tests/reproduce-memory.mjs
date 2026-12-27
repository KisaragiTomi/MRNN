// Optional full replication. No CSV fixtures or external packages.
import assert from 'node:assert/strict';
import { availableParallelism } from 'node:os';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { once } from 'node:events';
import { completionCases, restartCases, ablationCases } from './memory-cases.mjs';

const suites = {
  test: [120, i => completionCases('test', i)],
  followup: [96, i => completionCases('followup', i)],
  restart: [192, restartCases],
  ablation: [192, ablationCases]
};

if (!isMainThread) {
  const { suite, start, stride } = workerData;
  const [size, run] = suites[suite];
  const rows = [];
  for (let i = start; i < size; i += stride) rows.push(run(i));
  parentPort.postMessage(rows);
} else {
  const stride = Number(process.argv[2] ?? Math.min(4, availableParallelism()));
  assert.ok(Number.isInteger(stride) && stride >= 1 && stride <= 16, 'workers: 1..16');
  const selected = process.argv[3] ?? 'all';
  assert.ok(selected === 'all' || Object.hasOwn(suites, selected), 'choose all, test, followup, restart or ablation');
  for (const [suite, [size]] of Object.entries(suites)) {
    if (selected !== 'all' && selected !== suite) continue;
    const chunks = await Promise.all(Array.from({ length: stride }, async (_, start) => {
      const worker = new Worker(new URL(import.meta.url), { workerData: { suite, start, stride } });
      const [rows] = await once(worker, 'message');
      return rows;
    }));
    const rows = chunks.flat();
    assert.equal(rows.length, size);
    const sum = fn => rows.reduce((s, row) => s + fn(row), 0);
    console.log(suite, size, 'networks');
    if (suite === 'restart') {
      const counts = Object.fromEntries(Object.keys(rows[0]).map(arm => [arm, {
        repeated: sum(r => r[arm].repeated), strict: sum(r => r[arm].strict), near: sum(r => r[arm].near)
      }]));
      console.table(counts);
      assert.deepEqual(counts, {
        zero:  { repeated: 0,   strict: 0,   near: 0 },
        full:  { repeated: 192, strict: 119, near: 563 },
        stop:  { repeated: 189, strict: 116, near: 474 },
        cut:   { repeated: 22,  strict: 0,   near: 37 },
        naive: { repeated: 0,   strict: 0,   near: 0 }
      });
    } else if (suite === 'ablation') {
      const counts = {};
      for (const condition of ['silent', 'sparse']) {
        counts[condition] = Object.fromEntries(Object.keys(rows[0][condition]).map(k => [k, sum(r => r[condition][k])]));
      }
      console.table(counts);
      assert.equal(sum(r => r.frozen), 0);
      assert.deepEqual(counts, {
        silent: { keep: 334, cut: 139, noD: 28, noH: 0, noSeam: 0 },
        sparse: { keep: 565, cut: 145, noD: 155, noH: 0, noSeam: 0 }
      });
    } else {
      const counts = ['keep', 'cut'].map(arm => ({
        arm, exact: sum(r => r[arm].exact), near: sum(r => r[arm].near)
      }));
      console.table(counts);
      assert.deepEqual(counts, suite === 'test'
        ? [{ arm: 'keep', exact: 2, near: 216 }, { arm: 'cut', exact: 0, near: 77 }]
        : [{ arm: 'keep', exact: 0, near: 167 }, { arm: 'cut', exact: 0, near: 78 }]);
    }
  }
}
