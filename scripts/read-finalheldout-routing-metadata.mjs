/** Source-only metadata and identity intake for the reserved final-held-out roster. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { createReadStream, openSync, closeSync, readSync, fstatSync } from 'node:fs';
import { readFile, writeFile, realpath } from 'node:fs/promises';
import { resolve } from 'node:path';
import { readCandidateMetadata } from './lib/raf-training-candidate-metadata.mjs';

const PLAN = 'training/diagnostics/final-heldout-routing-readiness-plan.json';
const CORPUS = 'calibration-input/phase4-corpus-manifest.json';
const OUT = 'training/checkpoints/dr100-independent-validation/final-heldout-metadata.json';
const ROOT = process.cwd();
const sha = data => createHash('sha256').update(data).digest('hex');
async function hash(path) { const h = createHash('sha256'); for await (const data of createReadStream(path)) h.update(data); return h.digest('hex'); }
const [expected] = process.argv.slice(2);
assert.match(expected, /^[0-9a-f]{64}$/);
const bytes = await readFile(PLAN);
assert.equal(sha(bytes), expected);
assert.equal(sha(execFileSync('git', ['show', `HEAD:${PLAN}`], { cwd: ROOT, maxBuffer: 32 << 20 })), expected);
const plan = JSON.parse(bytes);
assert.equal(plan.schema, 'final-heldout-routing-readiness-plan-v1');
for (const [path, digest] of Object.entries(plan.bindings)) assert.equal(await hash(path), digest, 'Readiness binding changed');
const roster = JSON.parse(await readFile(CORPUS, 'utf8')).tiers.finalHeldOut.scenes;
assert.equal(roster.length, 94);
assert.equal(new Set(roster.map(row => row.name)).size, 94);
const output = [];
for (const [index, row] of roster.entries()) {
  assert.equal(row.trip, 'Egypt');
  assert.match(row.name, /^DSCF\d{4}\.RAF$/);
  const path = resolve(ROOT, '..', 'Egypt:Spain 2026', row.trip, row.name);
  const sourceHash = await hash(path);
  if (row.shoot) {
    assert.match(row.shoot, /^Shoot \d+$/);
    const alias = resolve(ROOT, 'calibration-input', row.shoot, row.name);
    if (await realpath(alias) !== await realpath(path)) assert.equal(await hash(alias), sourceHash, 'Documented source alias differs');
  }
  const fd = openSync(path, 'r');
  let metadata = null, metadataError = null;
  try {
    const before = fstatSync(fd);
    const source = { size: before.size, slice(start, end) {
      assert(Number.isSafeInteger(start) && Number.isSafeInteger(end) && start >= 0 && end >= start && end <= before.size && end - start <= 65535);
      return { async arrayBuffer() { const b = Buffer.alloc(end - start); assert.equal(readSync(fd, b, 0, b.length, start), b.length); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); } };
    } };
    try { metadata = await readCandidateMetadata(source); } catch (error) { metadataError = String(error.message); }
    const after = fstatSync(fd);
    assert.equal(before.size, after.size); assert.equal(before.mtimeMs, after.mtimeMs);
  } finally { closeSync(fd); }
  assert.equal(await hash(path), sourceHash, 'Source changed during metadata intake');
  output.push({ case_id: `final-${String(index + 1).padStart(3, '0')}`, name: row.name, shoot: row.shoot, path, raf_sha256: sourceHash, metadata, metadata_error: metadataError });
  if ((index + 1) % 10 === 0 || index + 1 === 94) console.log('FINAL_HELDOUT_METADATA_CHECKED', index + 1, 94);
}
await writeFile(OUT, JSON.stringify({ schema: 'final-heldout-routing-metadata-v1', plan_sha256: expected, rows: output }, null, 2) + '\n', { flag: 'wx' });
