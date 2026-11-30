import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { buildSnapshot, familyFor, relevance, FAMILIES } from '../model.mjs';

function issue(overrides = {}) {
  return { number: 42, title: 'Triton GEMM returns wrong results', body: '', labels: [], assignees: [], state: 'OPEN', stateReason: '', updatedAt: '2026-11-30T00:00:00Z', url: 'https://github.com/ROCm/aiter/issues/42', ...overrides };
}

test('scope includes unlabelled body mentions without including unrelated issues', () => {
  assert.equal(relevance(issue({ title: 'Quant kernel issue', body: 'aiter/ops/triton/quant.py' })), 'Triton/Gluon in body');
  assert.equal(relevance(issue({ title: 'Gluon attention' })), 'Triton/Gluon in title');
  assert.equal(relevance(issue({ title: 'Kernel issue', labels: [{ name: 'Triton/Gluon' }] })), 'Triton/Gluon label');
  assert.equal(relevance(issue({ title: 'CK build error' })), null);
});

test('open linked PR marks progress, assignment and a fork merge do not claim resolution', () => {
  const upstream = issue({ number: 8137, assignees: [{ login: 'owner' }] });
  const pr = { number: 3, title: 'Fix scale offsets', state: 'OPEN', url: 'https://github.com/cog-tech-vert/aiter/pull/3' };
  assert.equal(buildSnapshot([upstream], [pr]).issues[0].status, 'in-progress');
  assert.equal(buildSnapshot([upstream], [{ ...pr, state: 'MERGED' }]).issues[0].status, 'open');
  assert.equal(buildSnapshot([upstream], []).issues[0].status, 'open');
});

test('only completed upstream closure enters fixed history', () => {
  const s = buildSnapshot([
    issue({ number: 1, state: 'CLOSED', stateReason: 'COMPLETED' }),
    issue({ number: 2, state: 'CLOSED', stateReason: 'NOT_PLANNED' }),
    issue({ number: 3, state: 'CLOSED', stateReason: 'DUPLICATE' }),
    issue({ number: 4, labels: [{ name: 'work-in-progress' }] }),
  ], []);
  assert.deepEqual(s.issues.map(i => [i.number, i.status]), [[1, 'fixed'], [4, 'in-progress']]);
  assert.equal(s.excludedClosed, 2);
});

test('follow-up PR is not a fabricated upstream issue', () => {
  const s = buildSnapshot([issue({ number: 8135 })], [{ number: 8, title: 'Split-K follow-up', state: 'OPEN' }]);
  assert.equal(s.issues.length, 1);
  assert.equal(s.prs[0].issueNumber, null);
  assert.equal(s.prs[0].family, 'gemm');
  assert.equal(s.issues[0].prs.length, 0);
});

test('kernel family uses specific title before paths and provides a fallback', () => {
  assert.equal(familyFor(issue({ title: 'Triton GEMM fails', body: 'Compare against attention.' })), 'gemm');
  assert.equal(familyFor(issue({ title: 'Kernel failure', body: 'aiter/ops/triton/quant/dynamic.py' })), 'quantization');
  assert.equal(familyFor(issue({ title: 'Triton opaque kernel' })), 'other');
});

test('bundled real snapshot has unique source issues, complete state partitions and valid links', async () => {
  const s = JSON.parse(await readFile(new URL('../data/snapshot.json', import.meta.url), 'utf8'));
  assert.equal(new Set(s.issues.map(i => i.number)).size, s.issues.length);
  assert.ok(s.issues.some(i => i.status === 'open'));
  assert.ok(s.issues.some(i => i.status === 'in-progress'));
  assert.ok(s.issues.some(i => i.status === 'fixed'));
  for (const i of s.issues) {
    assert.ok(FAMILIES.some(f => f.id === i.family));
    assert.equal(i.url, `https://github.com/ROCm/aiter/issues/${i.number}`);
    assert.equal(i.status === 'fixed', i.state === 'CLOSED');
  }
  assert.equal(s.issues.filter(i => i.prs.length > 0).length, 5);
  assert.equal(s.prs.length, 6);
  assert.equal(s.issues.filter(i => i.state === 'OPEN').length, s.issues.filter(i => i.status === 'open' || i.status === 'in-progress').length);
});
