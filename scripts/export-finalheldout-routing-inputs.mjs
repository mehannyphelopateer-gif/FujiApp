/** Source-only held-out G/W/P capture; exact roster and canary proof required. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { createServer } from 'node:http';
import { createReadStream, existsSync } from 'node:fs';
import { readFile, writeFile, mkdir, mkdtemp, rename } from 'node:fs/promises';
import { resolve, extname } from 'node:path';
import { chromium } from 'playwright';
import { decodeFjlrgV2 } from './lib/fjlrg-v2.mjs';
import { decodeFjnrgbProfile } from './lib/fjnrgb-profile.mjs';

const ROOT = process.cwd(), OUT = 'training/checkpoints/dr100-independent-validation';
const PLAN = 'training/diagnostics/final-heldout-routing-input-plan.json';
const CANARIES = 'training/diagnostics/final-heldout-routing-input-canaries.json';
const LOCAL = `${OUT}/final-heldout-input-manifest.json`;
const [expected, mode] = process.argv.slice(2);
assert.match(expected, /^[0-9a-f]{64}$/); assert(['--canaries', '--resume'].includes(mode));
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const hash = async path => { const h = createHash('sha256'); for await (const bytes of createReadStream(path)) h.update(bytes); return h.digest('hex'); };
const read = async path => JSON.parse(await readFile(path, 'utf8'));
const committed = async (path, digest) => { assert.equal(await hash(path), digest); assert.equal(sha(execFileSync('git', ['show', `HEAD:${path}`], { cwd: ROOT, maxBuffer: 32 << 20 })), digest); };
await committed(PLAN, expected);
const plan = await read(PLAN);
assert.equal(plan.schema, 'final-heldout-routing-input-plan-v1');
assert.equal(await hash(LOCAL), plan.local_manifest_sha256);
for (const [path, digest] of Object.entries(plan.bindings)) { assert.equal(await hash(path), digest); if (!path.startsWith('node_modules/')) await committed(path, digest); }
const manifest = await read(LOCAL);
assert.equal(manifest.rows.length, 94); assert.equal(manifest.scope, 'finalHeldOut');
assert.equal(new Set(manifest.rows.map(row => row.name)).size, 94);
for (const [index, row] of manifest.rows.entries()) {
  assert.match(row.name, /^DSCF\d{4}\.RAF$/); assert.equal(row.case_id, `final-${String(index + 1).padStart(3, '0')}`);
  assert.equal(row.role, 'finalHeldOut'); assert(['P', 'W'].includes(row.kind)); assert.equal(row.capture_dynamic_range, 400);
  assert.equal(row.path, resolve(ROOT, '..', 'Egypt:Spain 2026', 'Egypt', row.name));
}
if (mode === '--resume') {
  await committed(CANARIES, await hash(CANARIES)); const proof = await read(CANARIES);
  assert.equal(proof.verified, true); assert.equal(proof.plan_sha256, expected); assert.equal(proof.source_count, 2);
}
const cases = new Map(manifest.rows.map(row => [row.name, row]));
const resources = new Map([
  ['/decode.mjs', 'scripts/lib/decode-finalheldout-v2.mjs'], ['/profile-decode.mjs', 'scripts/lib/decode-fjnrgb-profile-finalheldout.mjs'],
  ['/codec.mjs', 'scripts/lib/fjlrg-v2.mjs'], ['/fjlrg-v2.mjs', 'scripts/lib/fjlrg-v2.mjs'],
  ['/profile-codec.mjs', 'scripts/lib/fjnrgb-profile.mjs'], ['/wb.mjs', 'scripts/lib/raf-wb-coefficients.mjs'],
  ...['index.js', 'worker.js', 'libraw.js', 'libraw.wasm'].map(name => [`/libraw/${name}`, `node_modules/libraw-wasm/dist/${name}`]),
]);
let active;
const server = createServer(async (req, res) => {
  try {
    assert.equal(req.method, 'GET'); const path = new URL(req.url, 'http://localhost').pathname;
    if (path === '/') { res.writeHead(200, { 'Content-Type': 'text/html', 'Cache-Control': 'no-store' }); res.end('<!doctype html><link rel="icon" href="data:,">'); return; }
    let file, digest;
    if (path.startsWith('/raw/')) { const name = decodeURIComponent(path.slice(5)); assert.equal(name, active); const row = cases.get(name); assert(row); file = row.path; digest = row.raf_sha256; }
    else { file = resources.get(path); assert(file); digest = plan.bindings[file]; assert(digest); }
    const bytes = await readFile(file); assert.equal(sha(bytes), digest);
    res.writeHead(200, { 'Content-Length': bytes.length, 'Cache-Control': 'no-store', 'Content-Type': ['.mjs', '.js'].includes(extname(file)) ? 'text/javascript' : extname(file) === '.wasm' ? 'application/wasm' : 'application/octet-stream' }); res.end(bytes);
  } catch { res.writeHead(404); res.end(); }
});
await mkdir(`${OUT}/final-heldout-inputs`, { recursive: true });
await new Promise(ok => server.listen(0, '127.0.0.1', ok));
const browser = await chromium.launch({ headless: true });

function equalEvidence(seal) {
  for (const key of ['native_sha256', 'working_payload_sha256', 'strips_sha256']) assert.equal(seal.arms.G[key], seal.arms.C[key], 'As-shot control differs');
  for (const key of ['sha256', 'sidecar_sha256', 'native_sha256', 'working_payload_sha256', 'strips_sha256', 'options_json']) assert.equal(seal.arms.N[key], seal.arms.R[key], 'Treatment repeat differs');
  for (const arm of ['C', 'N', 'R']) { assert.deepEqual(seal.arms[arm].native_size, seal.arms.G.native_size); assert.deepEqual(seal.arms[arm].working_size, seal.arms.G.working_size); }
}
async function validateSeal(row, folder) {
  const seal = await read(`${folder}/seal.json`);
  assert.equal(seal.plan_sha256, expected); assert.equal(seal.case_id, row.case_id); assert.equal(seal.source_sha256, row.raf_sha256); assert.equal(seal.kind, row.kind);
  for (const arm of ['G', 'C', 'N', 'R']) {
    const info = seal.arms[arm]; const file = `${folder}/${arm}${info.extension}`;
    assert.equal(await hash(file), info.sha256); assert.equal(await hash(`${folder}/${arm}-strips.u16le`), info.strips_sha256);
    if (info.extension !== '.u16le') {
      assert.equal(await hash(`${file}.json`), info.sidecar_sha256);
      const bytes = new Uint8Array(await readFile(file)), provenance = await read(`${file}.json`);
      if (info.extension === '.fjnrgb') await decodeFjnrgbProfile(bytes, provenance, { expectedSourceSha256: row.raf_sha256, expectedWasmSha256: manifest.wasm_sha256 });
      else await decodeFjlrgV2(bytes, provenance, { expectedContract: arm === 'G' || arm === 'C' ? 'v2-linear-asshot' : 'v2-linear-autowb', expectedSourceSha256: row.raf_sha256, expectedWasmSha256: manifest.wasm_sha256 });
    }
  }
  equalEvidence(seal); return seal;
}

try {
  const selected = manifest.rows.filter(row => mode === '--resume' || plan.canary_case_ids.includes(row.case_id));
  for (const row of selected) {
    const folder = `${OUT}/final-heldout-inputs/${row.case_id}`;
    assert.equal(await hash(row.path), row.raf_sha256);
    if (existsSync(folder)) { await validateSeal(row, folder); console.log('FINAL_INPUT_REUSED', row.case_id); continue; }
    const temporary = await mkdtemp(`${OUT}/final-heldout-inputs/${row.case_id}-stage-`);
    const seal = { plan_sha256: expected, case_id: row.case_id, kind: row.kind, source_sha256: row.raf_sha256, arms: {} };
    active = row.name;
    for (const arm of ['G', 'C', 'N', 'R']) {
      const page = await browser.newPage(), started = Date.now();
      try {
        await page.goto(`http://127.0.0.1:${server.address().port}/`);
        const gNativeSize = seal.arms.G?.native_size;
        const result = await page.evaluate(async ({ scene, arm, wasmSha, gNativeSize }) => {
          if (scene.kind === 'P' && arm !== 'G') {
            const { decodeFjnrgbProfileFinalHeldOut } = await import('/profile-decode.mjs');
            const r = await decodeFjnrgbProfileFinalHeldOut({ scene: { ...scene, g_native_size: gNativeSize }, arm: arm === 'C' ? 'control' : 'treatment', wasmSha256: wasmSha });
            return { base64: arm === 'C' ? r.working_payload.base64 : r.container.base64, provenance: arm === 'C' ? null : r.container.provenance,
                     stripsBase64: r.strips.base64, stripRows: r.strips.rows, native_size: r.native_size, working_size: r.working_size,
                     native_sha256: r.native_sha256, working_payload_sha256: r.working_payload_sha256, options_json: r.options_json,
                     options_sha256: r.options_sha256, source_coefficients: r.source_coefficients };
          }
          const { decodeFinalHeldOutRaw } = await import('/decode.mjs');
          const asShot = arm === 'G' || arm === 'C';
          const r = await decodeFinalHeldOutRaw({ scene, options: asShot ? scene.G_options : scene.N_options, wasmSha, inputContract: asShot ? 'v2-linear-asshot' : 'v2-linear-autowb' });
          return { ...r, working_size: [r.width, r.height] };
        }, { scene: row, arm, wasmSha: manifest.wasm_sha256, gNativeSize });
        const bytes = Buffer.from(result.base64, 'base64'), strips = Buffer.from(result.stripsBase64, 'base64');
        const extension = row.kind === 'P' && arm === 'C' ? '.u16le' : row.kind === 'P' && ['N', 'R'].includes(arm) ? '.fjnrgb' : '.fjlrg';
        const file = `${temporary}/${arm}${extension}`, side = result.provenance ? Buffer.from(JSON.stringify(result.provenance, null, 2) + '\n') : null;
        if (extension === '.fjnrgb') await decodeFjnrgbProfile(new Uint8Array(bytes), result.provenance, { expectedSourceSha256: row.raf_sha256, expectedWasmSha256: manifest.wasm_sha256 });
        else if (extension === '.fjlrg') await decodeFjlrgV2(new Uint8Array(bytes), result.provenance, { expectedContract: ['G', 'C'].includes(arm) ? 'v2-linear-asshot' : 'v2-linear-autowb', expectedSourceSha256: row.raf_sha256, expectedWasmSha256: manifest.wasm_sha256 });
        await writeFile(file, bytes, { flag: 'wx' }); if (side) await writeFile(`${file}.json`, side, { flag: 'wx' });
        await writeFile(`${temporary}/${arm}-strips.u16le`, strips, { flag: 'wx' });
        const { base64, stripsBase64, provenance, ...info } = result;
        seal.arms[arm] = { ...info, extension, sha256: sha(bytes), sidecar_sha256: side ? sha(side) : null, strips_sha256: sha(strips), seconds: (Date.now() - started) / 1000 };
        console.log('FINAL_INPUT_ARM', row.case_id, arm, seal.arms[arm].seconds.toFixed(1));
      } finally { await page.close(); }
    }
    equalEvidence(seal); assert.equal(await hash(row.path), row.raf_sha256);
    await writeFile(`${temporary}/seal.json`, JSON.stringify(seal, null, 2) + '\n', { flag: 'wx' });
    await validateSeal(row, temporary); await rename(temporary, folder);
    console.log('FINAL_INPUT_SEALED', row.case_id);
  }
  console.log('FINAL_INPUT_CAPTURE_COMPLETE', selected.length);
} finally { await browser.close(); await new Promise(ok => server.close(ok)); }
