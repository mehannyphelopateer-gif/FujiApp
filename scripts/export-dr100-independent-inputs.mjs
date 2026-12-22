/** Exact, evaluation-only G input capture with an independent repeat for every case. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { createServer } from 'node:http';
import { createReadStream, existsSync } from 'node:fs';
import { readFile, writeFile, mkdir, mkdtemp, rename } from 'node:fs/promises';
import { resolve, extname } from 'node:path';
import { chromium } from 'playwright';
import { decodeFjlrgV2, serializeOptions } from './lib/fjlrg-v2.mjs';

const ROOT = process.cwd();
const CAPTURE = 'training/diagnostics/dr100-independent-input-capture-plan.json';
const PLAN = 'training/diagnostics/dr100-independent-validation-plan.json';
const READINESS = 'training/diagnostics/dr100-independent-validation-readiness.json';
const OUT = 'training/checkpoints/dr100-independent-validation';
const PRIVATE_MANIFEST = `${OUT}/qualified-input-manifest.json`;
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const hash = async path => { const h = createHash('sha256'); for await (const bytes of createReadStream(path)) h.update(bytes); return h.digest('hex'); };
const checked = async (path, digest, committed = false) => {
  assert.equal(await hash(path), digest, 'Changed binding');
  if (committed) assert.equal(sha(execFileSync('git', ['show', `HEAD:${path}`], { cwd: ROOT, maxBuffer: 32 << 20 })), digest, 'Unpublished binding');
};
const read = async path => JSON.parse(await readFile(path, 'utf8'));
const [captureSha] = process.argv.slice(2);
assert.match(captureSha, /^[0-9a-f]{64}$/);
await checked(CAPTURE, captureSha, true);
const capture = await read(CAPTURE);
assert.equal(capture.schema, 'dr100-independent-G-capture-plan-v1');
await checked(PLAN, capture.validation_plan_sha256, true);
await checked(READINESS, capture.readiness_sha256, true);
const plan = await read(PLAN), readiness = await read(READINESS);
assert.equal(readiness.ready_for_input_capture, true);
assert.deepEqual(readiness.source_policy_counts, { G: 20 });
await checked(PRIVATE_MANIFEST, capture.local_qualified_manifest_sha256);
const manifest = await read(PRIVATE_MANIFEST);
assert.equal(manifest.plan_sha256, capture.validation_plan_sha256);
assert.equal(manifest.all_references_and_source_policies_qualified, true);
assert.equal(manifest.rows.length, 20);
for (const [path, digest] of Object.entries(capture.bindings)) await checked(path, digest, !path.startsWith('node_modules/'));
const resources = new Map([
  ['/decode.mjs', 'scripts/lib/decode-dr100-candidate-g.mjs'], ['/codec.mjs', 'scripts/lib/fjlrg-v2.mjs'],
  ['/wb.mjs', 'scripts/lib/raf-wb-coefficients.mjs'],
  ...['index.js', 'worker.js', 'libraw.js', 'libraw.wasm'].map(name => [`/libraw/${name}`, `node_modules/libraw-wasm/dist/${name}`]),
]);
const rows = new Map(manifest.rows.map(row => [row.name, row]));
assert.equal(rows.size, 20);
for (const [index, row] of manifest.rows.entries()) {
  assert.match(row.name, /^DSCF\d{4}\.RAF$/);
  assert.equal(row.case_id, `case-${String(index + 1).padStart(2, '0')}`);
  assert.equal(row.path, `calibration-input/phase4-dr100eval-raw/${row.name}`);
  assert.equal(row.kind, 'G');
  assert.equal(row.capture_dynamic_range, 100);
  assert.deepEqual(row.source_wb_fine_tune_raw, [0, 0]);
}

let active;
const server = createServer(async (req, res) => {
  try {
    assert.equal(req.method, 'GET');
    const path = new URL(req.url, 'http://localhost').pathname;
    if (path === '/') { res.writeHead(200, { 'Content-Type': 'text/html', 'Cache-Control': 'no-store' }); res.end('<!doctype html><link rel="icon" href="data:,">'); return; }
    let file, digest;
    if (path.startsWith('/raw/')) {
      const name = decodeURIComponent(path.slice(5));
      assert.equal(name, active);
      const row = rows.get(name); assert(row);
      file = row.path; digest = row.raf_sha256;
    } else { file = resources.get(path); assert(file); digest = capture.bindings[file]; assert(digest); }
    const bytes = await readFile(resolve(ROOT, file));
    assert.equal(sha(bytes), digest);
    res.writeHead(200, { 'Content-Length': bytes.length, 'Cache-Control': 'no-store', 'Content-Type': ['.mjs', '.js'].includes(extname(file)) ? 'text/javascript' : extname(file) === '.wasm' ? 'application/wasm' : 'application/octet-stream' });
    res.end(bytes);
  } catch { res.writeHead(404); res.end(); }
});
await mkdir(`${OUT}/inputs`, { recursive: true });
await new Promise(ok => server.listen(0, '127.0.0.1', ok));
const browser = await chromium.launch({ headless: true });

async function validateSeal(row, folder) {
  const seal = await read(`${folder}/seal.json`);
  assert.equal(seal.capture_plan_sha256, captureSha);
  assert.equal(seal.case_id, row.case_id);
  assert.equal(seal.source_sha256, row.raf_sha256);
  for (const arm of ['G', 'R']) {
    const info = seal.arms[arm], file = `${folder}/${arm}.fjlrg`;
    await checked(file, info.sha256);
    await checked(`${file}.json`, info.sidecar_sha256);
    await checked(`${folder}/${arm}-strips.u16le`, info.strips_sha256);
    await decodeFjlrgV2(new Uint8Array(await readFile(file)), await read(`${file}.json`), { expectedContract: 'v2-linear-asshot', expectedSourceSha256: row.raf_sha256, expectedWasmSha256: manifest.wasm_sha256 });
  }
  for (const key of ['sha256', 'sidecar_sha256', 'strips_sha256', 'native_sha256', 'working_payload_sha256', 'options_json']) assert.equal(seal.arms.G[key], seal.arms.R[key], 'Independent repeat differs');
  assert.deepEqual(seal.arms.G.native_size, seal.arms.R.native_size);
  return seal;
}

try {
  for (const row of manifest.rows) {
    const folder = `${OUT}/inputs/${row.case_id}`;
    assert.equal(await hash(row.path), row.raf_sha256);
    if (existsSync(folder)) { await validateSeal(row, folder); console.log('HELDOUT_G_REUSED', row.case_id); continue; }
    const temporary = await mkdtemp(`${OUT}/inputs/${row.case_id}-stage-`);
    const seal = { capture_plan_sha256: captureSha, case_id: row.case_id, source_sha256: row.raf_sha256, arms: {} };
    active = row.name;
    for (const arm of ['G', 'R']) {
      const page = await browser.newPage();
      const started = Date.now();
      try {
        await page.goto(`http://127.0.0.1:${server.address().port}/`);
        const result = await page.evaluate(async ({ scene, wasmSha, origin }) => {
          const { decodeCandidateRaw } = await import('/decode.mjs');
          return decodeCandidateRaw({ scene, options: scene.options, wasmSha, inputContract: 'v2-linear-asshot', origin });
        }, { scene: row, wasmSha: manifest.wasm_sha256, origin: manifest.capture_DR_annotation });
        const container = Buffer.from(result.base64, 'base64'), strips = Buffer.from(result.stripsBase64, 'base64');
        assert.equal(result.options_json, serializeOptions(row.options));
        assert.equal(result.native_channels, result.native_size[0] * result.native_size[1] * 3);
        assert.deepEqual([result.width, result.height], row.legacy_input.working_wh);
        await decodeFjlrgV2(new Uint8Array(container), result.provenance, { expectedContract: 'v2-linear-asshot', expectedSourceSha256: row.raf_sha256, expectedWasmSha256: manifest.wasm_sha256 });
        const file = `${temporary}/${arm}.fjlrg`, side = Buffer.from(JSON.stringify(result.provenance, null, 2) + '\n');
        await writeFile(file, container, { flag: 'wx' });
        await writeFile(`${file}.json`, side, { flag: 'wx' });
        await writeFile(`${temporary}/${arm}-strips.u16le`, strips, { flag: 'wx' });
        const { base64, stripsBase64, provenance, ...info } = result;
        seal.arms[arm] = { ...info, sha256: sha(container), sidecar_sha256: sha(side), strips_sha256: sha(strips), seconds: (Date.now() - started) / 1000 };
        console.log('HELDOUT_G_ARM', row.case_id, arm, seal.arms[arm].seconds.toFixed(1));
      } finally { await page.close(); }
    }
    assert.equal(await hash(row.path), row.raf_sha256);
    await writeFile(`${temporary}/seal.json`, JSON.stringify(seal, null, 2) + '\n', { flag: 'wx' });
    await validateSeal(row, temporary);
    await rename(temporary, folder);
    console.log('HELDOUT_G_SEALED', row.case_id);
  }
  console.log('HELDOUT_G_COMPLETE', 20);
} finally { await browser.close(); await new Promise(ok => server.close(ok)); }
