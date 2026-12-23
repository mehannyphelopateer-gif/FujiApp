/** Exact reserved-source geometry metadata query, before any pixel method. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { createServer } from 'node:http';
import { createReadStream } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve, extname } from 'node:path';
import { chromium } from 'playwright';

const root=process.cwd(), local='training/checkpoints/dr100-independent-validation';
const planPath='training/diagnostics/final-heldout-geometry-readiness-plan.json';
const planSha=process.argv[2];
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const hash=async path=>{const h=createHash('sha256');for await(const bytes of createReadStream(path))h.update(bytes);return h.digest('hex');};
const read=async path=>JSON.parse(await readFile(path,'utf8'));
async function committed(path,digest){assert.equal(await hash(path),digest);assert.equal(sha(execFileSync('git',['show',`HEAD:${path}`],{maxBuffer:32<<20})),digest);}
assert.match(planSha,/^[0-9a-f]{64}$/);await committed(planPath,planSha);
const plan=await read(planPath);
assert.equal(plan.schema,'final-heldout-geometry-readiness-plan-v1');
for(const [path,digest] of Object.entries(plan.bindings)) {
  if(path.startsWith('node_modules/'))assert.equal(await hash(path),digest);
  else await committed(path,digest);
}
const inputFile=`${local}/final-heldout-input-manifest.json`;
assert.equal(await hash(inputFile),plan.local_input_manifest_sha256);
const manifest=await read(inputFile);
assert.equal(manifest.scope,'finalHeldOut');assert.equal(manifest.rows.length,94);
const resources=new Map([['/geometry.mjs','scripts/lib/libraw-geometry-metadata.mjs'],...['index.js','worker.js','libraw.js','libraw.wasm'].map(n=>[`/libraw/${n}`,`node_modules/libraw-wasm/dist/${n}`])]);
let active;
const server=createServer(async(req,res)=>{try {
  assert.equal(req.method,'GET');const path=new URL(req.url,'http://localhost').pathname;
  if(path==='/'){res.writeHead(200,{'Content-Type':'text/html'});res.end('<!doctype html><link rel="icon" href="data:,">');return;}
  let file,digest;
  if(path==='/raw'){assert(active);file=active.path;digest=active.raf_sha256;}
  else {file=resources.get(path);digest=plan.bindings[file];assert(file&&digest);}
  const bytes=await readFile(file);assert.equal(sha(bytes),digest);
  res.writeHead(200,{'Content-Length':bytes.length,'Cache-Control':'no-store','Content-Type':['.mjs','.js'].includes(extname(file))?'text/javascript':extname(file)==='.wasm'?'application/wasm':'application/octet-stream'});res.end(bytes);
}catch{res.writeHead(404);res.end();}});
await new Promise(ok=>server.listen(0,'127.0.0.1',ok));
const browser=await chromium.launch({headless:true}), rows=[];
try {
  for(const source of manifest.rows){
    assert.equal(source.role,'finalHeldOut');assert.equal(source.capture_dynamic_range,400);
    assert.match(source.name,/^DSCF\d{4}\.RAF$/);assert.equal(source.path,resolve(root,'..','Egypt:Spain 2026','Egypt',source.name));
    const seal=await read(`${local}/final-heldout-inputs/${source.case_id}/seal.json`);
    assert.equal(seal.source_sha256,source.raf_sha256);assert.equal(seal.plan_sha256,plan.input_plan_sha256);
    active=source;
    const page=await browser.newPage();
    try {
      await page.goto(`http://127.0.0.1:${server.address().port}/`);
      const geometry=await page.evaluate(async row=>{
        const {default:LibRaw}=await import('/libraw/index.js');
        const {selectGeometry}=await import('/geometry.mjs');
        const response=await fetch('/raw');if(!response.ok)throw Error('Missing source');
        const raw=new Uint8Array(await response.arrayBuffer());
        const digest=[...new Uint8Array(await crypto.subtle.digest('SHA-256',raw))].map(n=>n.toString(16).padStart(2,'0')).join('');
        if(digest!==row.raf_sha256)throw Error('Source SHA differs');
        const decoder=new LibRaw();try {
          await decoder.open(raw,row.G_options);
          const meta=await decoder.metadata(true);
          if(String(meta?.camera_model).trim()!=='X100VI'||meta.fuji?.WB_Preset!==row.source_wb_mode||JSON.stringify(Array.from(meta.color_data?.cam_mul??[]))!==JSON.stringify(row.cam_mul))throw Error('Source metadata differs');
          return selectGeometry(meta);
        } finally {decoder.dispose();}
      },source);
      assert.deepEqual([geometry.width,geometry.height],seal.arms.G.native_size);
      rows.push({case_id:source.case_id,source_sha256:source.raf_sha256,geometry});
      console.log('FINAL_GEOMETRY_METADATA',rows.length,94);
    } finally {await page.close();}
  }
  await writeFile(`${local}/final-heldout-decoder-geometry.json`,JSON.stringify({schema:'final-heldout-decoder-geometry-v1',plan_sha256:planSha,completed:true,rows},null,2)+'\n',{flag:'wx'});
} finally {await browser.close();await new Promise(ok=>server.close(ok));}
