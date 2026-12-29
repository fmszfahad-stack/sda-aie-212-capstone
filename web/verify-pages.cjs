// Verify the production build at a repository subpath or a deployed Pages URL.
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const { createServer } = require('node:http');
const { readFile, mkdir, writeFile } = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');

const root = path.resolve(__dirname, 'dist');
const examples = path.resolve(__dirname, '../examples');
const prefix = '/sda-aie-212-capstone/';
const mime = { '.html':'text/html', '.js':'application/javascript', '.mjs':'application/javascript',
  '.css':'text/css', '.wasm':'application/wasm', '.json':'application/json', '.txt':'text/plain' };
const server = createServer(async (req,res) => {
  const pathname = new URL(req.url,'http://localhost').pathname;
  if (!pathname.startsWith(prefix)) {res.writeHead(404).end();return;}
  const target = path.resolve(root, pathname.slice(prefix.length) || 'index.html');
  if (!target.startsWith(root + path.sep)) {res.writeHead(403).end();return;}
  try { const bytes=await readFile(target);res.setHeader('Content-Type',mime[path.extname(target)] || 'application/octet-stream');res.end(bytes); }
  catch {res.writeHead(404).end();}
});

(async () => {
  const hosted=process.argv[2];
  if (!hosted) await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  const url=hosted || `http://127.0.0.1:${server.address().port}${prefix}`;
  const origin=new URL(url).origin;
  const browser=await chromium.launch({executablePath:process.env.CHROME_PATH || undefined, headless:true});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1000}});
    const external=[], errors=[], missing=[];
    page.on('pageerror',error=>errors.push(error.message));
    page.on('response',response=>{if(response.status()>=400) missing.push(response.url());});
    await page.route('**/*',route=>{
      if (!route.request().url().startsWith(origin+'/')) {external.push(route.request().url());return route.abort();}
      return route.continue();
    });
    await page.goto(url);
    await page.waitForFunction(()=>document.getElementById('model-state').textContent.includes('Model 1 ready'),{},{timeout:90000});
    const rows=[];
    for (const name of ['pothole-road','clear-road-false-positive','clear-road-zero']) {
      const expected=JSON.parse(await readFile(path.join(examples,name+'-prediction.json'),'utf8'));
      await page.locator('#photo').setInputFiles(path.join(examples,name+'.jpg'));
      await page.locator('#result').waitFor({state:'visible',timeout:120000});
      const count=Number(await page.locator('#count').textContent());
      const coverage=parseFloat(await page.locator('#coverage').textContent());
      const confidence=(await page.locator('#detections li').allTextContents()).map(s=>parseFloat(s.split('confidence ')[1])/100).sort((a,b)=>b-a);
      const scores=expected.detections.map(d=>d.confidence).sort((a,b)=>b-a);
      const maxScoreDelta=count===expected.count ? Math.max(0,...confidence.map((c,i)=>Math.abs(c-scores[i]))) : null;
      const result={name,count,expectedCount:expected.count,coverage,expectedCoverage:expected.image_pixel_coverage_pct,
        maxScoreDelta,inferenceMs:parseFloat(await page.locator('#duration').textContent())};
      result.passed=count===expected.count && Math.abs(coverage-expected.image_pixel_coverage_pct)<=.3 && maxScoreDelta!==null && maxScoreDelta<=.01;
      rows.push(result);
      console.log(JSON.stringify(result));
      await page.locator('#reset').click();
    }
    const report={url,hosted:!!hosted,browser:browser.version(),rows,externalRequests:external,pageErrors:errors,missing,
      passed:rows.every(r=>r.passed)&&external.length===0&&errors.length===0&&missing.length===0};
    const output=path.resolve(__dirname,'../artifacts/pages-verification');
    await mkdir(output,{recursive:true});
    await writeFile(path.join(output,hosted?'hosted.json':'subpath.json'),JSON.stringify(report,null,2));
    console.log(JSON.stringify({passed:report.passed,url,externalRequests:external,missing,pageErrors:errors}));
    assert(report.passed,'Pages verification failed');
  } finally { await browser.close(); if (!hosted) server.close(); }
})().catch(error=>{console.error(error);server.close();process.exitCode=1;});
