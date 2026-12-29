// Run the compiled website against the private, real-image Python references.
const {chromium} = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const {createServer} = require('node:http');
const {readFile, writeFile} = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {performance} = require('node:perf_hooks');

const root = path.resolve(__dirname, 'dist');
const evidence = path.resolve(process.argv[2] || 'artifacts/web-export');
const prefix = '/sda-aie-212-capstone/';
const mime = {'.html':'text/html','.js':'application/javascript','.css':'text/css',
  '.mjs':'application/javascript','.wasm':'application/wasm','.png':'image/png','.json':'application/json'};
const server = createServer(async (req,res)=>{
  const pathname = new URL(req.url,'http://localhost').pathname;
  const base = pathname.startsWith('/cases/') ? path.join(evidence,'cases') : root;
  if (!pathname.startsWith('/cases/') && !pathname.startsWith(prefix)) {res.writeHead(404).end();return;}
  const name = pathname.startsWith('/cases/') ? pathname.slice(7) : pathname.slice(prefix.length) || 'index.html';
  const target = path.resolve(base,name);
  if (!target.startsWith(base+path.sep)) {res.writeHead(403).end();return;}
  try {
    res.setHeader('Content-Type',mime[path.extname(target)] || 'application/octet-stream');
    res.end(await readFile(target));
  } catch {res.writeHead(404).end();}
});

async function collect(page, row) {
  const start=performance.now();
  await page.locator('#photo').setInputFiles(path.join(evidence,'cases',row.image));
  await page.locator('#result').waitFor({state:'visible',timeout:120000});
  const duration=performance.now()-start;
  const detectionCount=Number(await page.locator('#count').textContent());
  const coverage=Number.parseFloat(await page.locator('#coverage').textContent());
  const inferenceMs=Number.parseFloat(await page.locator('#duration').textContent());
  const scores=(await page.locator('#detections li').allTextContents()).map(s=>Number.parseFloat(s.split('confidence ')[1])/100);
  await page.locator('#show-boxes').uncheck();
  const maskIoU=await page.evaluate(async filename=>{
    const a=document.getElementById('original'), b=document.getElementById('result');
    const w=a.width,h=a.height;
    const image=await createImageBitmap(await (await fetch('/cases/'+filename)).blob());
    const c=document.createElement('canvas');c.width=w;c.height=h;
    const ctx=c.getContext('2d');ctx.drawImage(image,0,0);image.close();
    const expected=ctx.getImageData(0,0,w,h).data;
    const original=a.getContext('2d').getImageData(0,0,w,h).data;
    const overlay=b.getContext('2d').getImageData(0,0,w,h).data;
    let union=0,intersection=0;
    for (let i=0;i<original.length;i+=4) {
      const found=original[i]!==overlay[i] || original[i+1]!==overlay[i+1] || original[i+2]!==overlay[i+2];
      const reference=expected[i]>127;
      if (found || reference) union++;
      if (found && reference) intersection++;
    }
    return union ? intersection/union : 1;
  },row.mask);
  await page.locator('#show-boxes').check();
  const expectedScores=row.detections.map(d=>d.score).sort((a,b)=>b-a);
  scores.sort((a,b)=>b-a);
  const scoreDelta=scores.length===expectedScores.length ?
    Math.max(0,...scores.map((s,i)=>Math.abs(s-expectedScores[i]))) : null;
  const coverageDelta=Math.abs(coverage-row.coverage_pct);
  return {image:row.image,source:row.source,expectedCount:row.pt_count,detectionCount,
    expectedCoverage:row.coverage_pct,coverage,coverageDelta,maskIoU,scoreDelta,
    inferenceMs,uploadToDisplayMs:duration,
    passed:detectionCount===row.pt_count && maskIoU>=.90 && coverageDelta<=.30 && scoreDelta!==null && scoreDelta<=.01};
}

(async()=>{
  const python=JSON.parse(await readFile(path.join(evidence,'python-parity.json'),'utf8'));
  const demo=python.rows.find(r=>r.image===process.env.ROADCHECK_DEMO_IMAGE && r.pt_count>0)
    || python.rows.find(r=>r.pt_count>0) || python.rows[0];
  const metadata=JSON.parse(await readFile(path.join(root,'models','metadata.json'),'utf8'));
  assert(python.python_postprocessing_parity_passed);
  assert.equal(python.model_sha256,metadata.model_sha256);
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  const base='http://127.0.0.1:'+server.address().port;
  const browser=await chromium.launch({executablePath:process.env.CHROME_PATH || undefined,headless:true});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1000}});
    const external=[], errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    await page.route('**/*',route=>{
      if (!route.request().url().startsWith(base+'/')) {external.push(route.request().url());return route.abort();}
      return route.continue();
    });
    await page.goto(base+prefix);
    await page.waitForFunction(()=>/Model 1 (loaded|ready)/.test(document.getElementById('model-state').textContent),{},{timeout:90000});
    const rows=[];
    // One real warmup, then repeat the same image as part of the timed checks.
    await collect(page,python.rows[0]);
    await page.locator('#reset').click();
    for (const row of python.rows) {
      const result=await collect(page,row);rows.push(result);
      console.log(JSON.stringify(result));
      if (row.image===demo.image) {
        await page.screenshot({path:path.join(evidence,'website-desktop.png'),fullPage:true});
      }
      await page.locator('#reset').click();
    }
    // Invalid MIME and a damaged image must both produce a visible error.
    await page.locator('#photo').setInputFiles({name:'invalid.txt',mimeType:'text/plain',buffer:Buffer.from('invalid')});
    await page.getByText('Choose a JPG or PNG image under 15 MB.').waitFor();
    await page.locator('#photo').setInputFiles({name:'broken.png',mimeType:'image/png',buffer:Buffer.from('invalid')});
    await page.waitForFunction(()=>document.getElementById('status').textContent!=='Choose a JPG or PNG image under 15 MB.');
    assert(await page.locator('#result').isHidden());
    // Real drag-and-drop and a mobile viewport with no horizontal overflow.
    await page.setViewportSize({width:390,height:844});
    const dragPhoto=demo;
    await page.evaluate(async filename=>{
      const blob=await (await fetch('/cases/'+filename)).blob();
      const transfer=new DataTransfer();transfer.items.add(new File([blob],filename,{type:'image/png'}));
      document.getElementById('drop-zone').dispatchEvent(new DragEvent('drop',{bubbles:true,dataTransfer:transfer}));
    },dragPhoto.image);
    await page.locator('#result').waitFor({state:'visible',timeout:120000});
    assert.equal(Number(await page.locator('#count').textContent()),dragPhoto.pt_count);
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    await page.screenshot({path:path.join(evidence,'website-mobile.png'),fullPage:true});
    const download=page.waitForEvent('download');await page.locator('#download').click();
    assert.equal((await download).suggestedFilename(),'roadcheck-result.png');
    const sorted=rows.map(r=>r.inferenceMs).sort((a,b)=>a-b);
    const median=sorted.length%2?sorted[(sorted.length-1)/2]:(sorted[sorted.length/2-1]+sorted[sorted.length/2])/2;
    const report={browser:browser.version(),runtime:'ONNX Runtime Web WASM, one thread',warmups:1,
      model_sha256:python.model_sha256,onnx_bytes:python.onnx_bytes,rows,
      medianInferenceMs:median,p95InferenceMs:sorted[Math.ceil(sorted.length*.95)-1],
      images:rows.length,zeroDetectionTested:rows.some(r=>r.detectionCount===0),
      invalidRejected:true,dragDrop:true,mobile:true,download:true,externalRequests:external,pageErrors:errors,
      passed:rows.every(r=>r.passed)&&rows.some(r=>r.detectionCount===0)&&external.length===0&&errors.length===0};
    await writeFile(path.join(evidence,'browser-parity.json'),JSON.stringify(report,null,2));
    console.log(JSON.stringify({passed:report.passed,images:report.images,medianInferenceMs:median,p95InferenceMs:report.p95InferenceMs}));
    if (!report.passed) process.exitCode=1;
  } finally {await browser.close();server.close();}
})().catch(error=>{console.error(error);server.close();process.exitCode=1;});
