/** Metadata-only intake of the separately authorized, complete dr100Eval roster. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { createReadStream, openSync, closeSync, readSync, fstatSync } from 'node:fs';
import { readFile, writeFile, mkdir, realpath } from 'node:fs/promises';
import { basename, resolve } from 'node:path';
import { readCandidateMetadata } from './lib/raf-training-candidate-metadata.mjs';

const ROOT = process.cwd();
const PLAN = 'training/diagnostics/dr100-independent-validation-plan.json';
const OUT = 'training/checkpoints/dr100-independent-validation';
const MANIFEST = 'calibration-input/phase4-dr100eval-manifest.json';
const PATHS = 'calibration-input/phase4-dr100eval-paths.json';
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
async function hashFile(path) {
  const hash = createHash('sha256');
  for await (const bytes of createReadStream(path)) hash.update(bytes);
  return hash.digest('hex');
}
async function checked(path, digest, committed = false) {
  assert.equal(await hashFile(path), digest, 'Binding changed');
  if (committed) assert.equal(sha(execFileSync('git', ['show', `HEAD:${path}`], { cwd: ROOT, maxBuffer: 32 << 20 })), digest, 'Binding not committed');
}

const [expected] = process.argv.slice(2);
assert.match(expected, /^[0-9a-f]{64}$/);
await checked(PLAN, expected, true);
const plan = JSON.parse(await readFile(PLAN, 'utf8'));
assert.equal(plan.schema, 'dr100-independent-validation-plan-v1');
assert.equal(plan.scope, 'dr100Eval');
for (const [path, digest] of Object.entries(plan.bindings)) await checked(path, digest, !path.startsWith('calibration-input/') && !path.startsWith('node_modules/') && !path.startsWith('training/coordination/.local/'));
const roster = JSON.parse(await readFile(MANIFEST, 'utf8'));
const paths = JSON.parse(await readFile(PATHS, 'utf8'));
assert.equal(roster.length, 20);
assert.equal(new Set(roster.map(row => row.filename)).size, 20);
assert.deepEqual(new Set(paths.map(path => basename(path))), new Set(roster.map(row => row.filename)));
const rows = [];
for (const [index, row] of roster.entries()) {
  assert.equal(row.tier, 'dr100Eval');
  assert.match(row.filename, /^DSCF\d{4}\.RAF$/);
  assert.match(row.shoot_folder, /^Shoot \d+$/);
  const path = `calibration-input/phase4-dr100eval-raw/${row.filename}`;
  const original = await realpath(path);
  for (const alias of [paths.find(value => basename(value) === row.filename), `calibration-input/${row.shoot_folder}/${row.filename}`, `calibration-input/phase4-dr100eval-batch/${row.filename}`]) {
    assert.equal(await realpath(alias), original, 'Protected source alias differs');
  }
  const beforeHash = await hashFile(path);
  const fd = openSync(path, 'r');
  let metadata;
  try {
    const before = fstatSync(fd);
    const source = { size: before.size, slice(start, end) {
      assert(Number.isSafeInteger(start) && Number.isSafeInteger(end) && start >= 0 && end >= start && end <= before.size && end - start <= 65535);
      return { async arrayBuffer() { const bytes = Buffer.alloc(end - start); assert.equal(readSync(fd, bytes, 0, bytes.length, start), bytes.length); return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength); } };
    } };
    metadata = await readCandidateMetadata(source);
    const after = fstatSync(fd);
    assert.equal(after.size, before.size);
    assert.equal(after.mtimeMs, before.mtimeMs);
  } finally { closeSync(fd); }
  assert.equal(await hashFile(path), beforeHash, 'Protected source changed during intake');
  rows.push({ case_id: `case-${String(index + 1).padStart(2, '0')}`, name: row.filename, shoot: row.shoot_folder, path, raf_sha256: beforeHash, metadata });
  console.log('HELDOUT_METADATA_CHECKED', index + 1, 20);
}
await mkdir(OUT, { recursive: true });
await writeFile(resolve(OUT, 'metadata.json'), JSON.stringify({ schema: 'dr100-independent-metadata-v1', plan_sha256: expected, rows }, null, 2) + '\n', { flag: 'wx' });
