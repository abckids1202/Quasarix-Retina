import {test,expect} from '@playwright/test';
import path from 'node:path';
import fs from 'node:fs';
import {deflateSync} from 'node:zlib';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';

test.setTimeout(90000);
const shots=path.resolve('../docs/screenshots/quasarix-passport');
fs.mkdirSync(shots,{recursive:true});
function synthetic(seed){
 function crc(b){let c=0xffffffff;for(const x of b){c^=x;for(let k=0;k<8;k++)c=(c>>>1)^((c&1)?0xedb88320:0)}return (c^0xffffffff)>>>0}
 function chunk(type,data){const t=Buffer.from(type),len=Buffer.alloc(4),sum=Buffer.alloc(4);len.writeUInt32BE(data.length);sum.writeUInt32BE(crc(Buffer.concat([t,data])));return Buffer.concat([len,t,data,sum])}
 const ih=Buffer.alloc(13);ih.writeUInt32BE(64,0);ih.writeUInt32BE(64,4);ih[8]=8;ih[9]=2;
 const raw=Buffer.alloc(64*193);for(let y=0;y<64;y++)for(let x=0;x<64;x++)for(let c=0;c<3;c++)raw[y*193+1+x*3+c]=(x*7+y*3+c*31+seed*19)%256;
 return Buffer.concat([Buffer.from([137,80,78,71,13,10,26,10]),chunk('IHDR',ih),chunk('IDAT',deflateSync(raw)),chunk('IEND',Buffer.alloc(0))]);
}
test('desktop dashboard and evidence at two resolutions',async({page})=>{
 const external=[],errors=[];page.on('pageerror',e=>errors.push(e.message));
 page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 page.on('request',r=>{if(!r.url().startsWith('http://127.0.0.1:8123/')&&!r.url().startsWith('blob:'))external.push(r.url())});
 await page.route('**/*',r=>r.request().url().startsWith('http://127.0.0.1:8123/')?r.continue():r.abort());
 await page.setViewportSize({width:1440,height:900});await page.goto('/');
 await expect(page).toHaveTitle('Quasarix Retina · Research workstation');
 await expect(page.getByRole('heading',{name:'AI That Can Be Audited'})).toBeVisible();
 await expect(page.getByRole('region',{name:'Evidence Passport'})).toBeVisible();
 await expect(page.getByText('Reused development',{exact:true})).toBeVisible();
 await expect(page.getByText('Independent evaluation: not verified')).toBeVisible();
 await expect(page.locator('.passport-alert strong')).toHaveText('347');
 await expect(page.getByText('91.67%',{exact:true})).toBeVisible();
 await page.screenshot({path:path.join(shots,'after-overview-1440.png')});
 await page.setViewportSize({width:1920,height:1080});
 await page.screenshot({path:path.join(shots,'after-overview-1920.png')});
 await page.getByRole('button',{name:'Development evidence',exact:true}).click();
 for(const title of ['ROC curve','Precision–recall curve','Score distribution','Score reliability','Recall by reference grade','Dataset distribution','Experiment comparison','D6 training history'])
   await expect(page.getByRole('heading',{name:title,exact:true})).toBeVisible();
 await page.screenshot({path:path.join(shots,'development-evidence.png'),fullPage:true});
 expect(external).toEqual([]);expect(errors).toEqual([]);
});
test('all confusion cells open exact development cases and filters work',async({page,request})=>{
 await page.goto('/');
 for(const [name,count] of [['True negative',4784],['False positive',204],['False negative',347],['True positive',1281]]){
   await page.getByRole('button',{name:new RegExp('^'+name+' '+count+'$')}).click();
   await expect(page.getByRole('heading',{name:'Error explorer'})).toBeVisible();
   await expect(page.getByText(count.toLocaleString()+' cases',{exact:true})).toBeVisible();
   await expect(page.getByAltText('Fundus image')).toBeVisible();
   await expect.poll(()=>page.getByAltText('Fundus image').evaluate(img=>img.naturalWidth)).toBeGreaterThan(0);
   await page.getByRole('button',{name:'Overview',exact:true}).click();
 }
 await page.getByRole('button',{name:/Grade 2 misses/}).click();
 await expect(page.getByText('315 cases',{exact:true})).toBeVisible();
 await page.getByLabel('Dataset source').selectOption('MMRDR_CFP');
 await expect(page.getByText('49 cases',{exact:true})).toBeVisible();
 const r=await request.get('/api/development/cases?kind=fn&grade=2&source=MMRDR_CFP&limit=1');
 expect((await r.json()).total).toBe(49);
 const bounded=await (await request.get('/api/development/cases?kind=fn&grade=2&low=0.2&high=0.4&limit=10')).json();
 expect(bounded.cases.every(c=>c.score>=0.2&&c.score<=0.4)).toBeTruthy();
 await page.getByRole('button',{name:'Model input'}).click();
 await expect(page.getByAltText('Resized RGB model input')).toBeVisible();
 await page.getByRole('button',{name:'Zoom in'}).click();
 await expect(page.getByText('150%')).toBeVisible();
});
test('single image runs real ONNX with technical status',async({page})=>{
 await page.goto('/');await page.getByRole('button',{name:'Image Studio',exact:true}).click();
 await page.locator('input[type=file]').first().setInputFiles(path.resolve('../mobile/app/src/main/assets/cases/normal.png'));
 await page.getByRole('checkbox').check();await page.getByRole('button',{name:'Validate input'}).click();
 await expect(page.getByRole('heading',{name:'Preflight review'})).toBeVisible();
 await page.getByRole('button',{name:'Confirm and analyze'}).click();
 await expect(page.getByRole('heading',{name:'Model output'})).toBeVisible();
 await page.getByRole('button',{name:'Reveal reference'}).click();
 await expect(page.getByText('Reference grade not supplied')).toBeVisible();
 await page.getByRole('button',{name:'Model input'}).click();
 await expect(page.getByAltText('Resized RGB model input')).toBeVisible();
});
test('labeled batch, export and saved error exploration',async({page,request})=>{
 await page.goto('/');await page.getByRole('button',{name:'Batch evaluation',exact:true}).click();
 await page.locator('input[type=file]').first().setInputFiles([0,1,2,3].map(i=>({name:'sample'+i+'.png',mimeType:'image/png',buffer:synthetic(i)})));
 await page.locator('input[type=file]').nth(2).setInputFiles({name:'labels.csv',mimeType:'text/csv',buffer:Buffer.from('image_path,reference_grade,source_id,patient_group\nsample0.png,0,synthetic,g0\nsample1.png,1,synthetic,g1\nsample2.png,2,synthetic,g2\nsample3.png,4,synthetic,g3\n')});
 await page.getByRole('checkbox').check();await page.getByRole('button',{name:'Validate input'}).click();
 await expect(page.getByRole('heading',{name:'Preflight review'})).toBeVisible();
 await page.getByRole('button',{name:'Confirm and analyze'}).click();
 await page.getByRole('button',{name:'View results'}).click();
 await expect(page.getByRole('heading',{name:'Evaluation results'})).toBeVisible();
 await expect(page.getByRole('region',{name:'Evidence Passport'})).toBeVisible();
 await expect(page.getByText('Curated demonstration',{exact:true})).toBeVisible();
 await expect(page.locator('.passport-counts')).toContainText('Scored + labeled');
 for(const f of ['CSV','JSON','HTML','METRICS','MANIFEST']){
   const href=await page.getByRole('link',{name:f,exact:true}).getAttribute('href');
   const r=await request.get(href);expect(r.ok()).toBeTruthy();
 }
 await page.screenshot({path:path.join(shots,'synthetic-batch-results.png'),fullPage:true});
 await page.locator('.matrix-tile').first().click();
 await expect(page.getByRole('heading',{name:'Error explorer'})).toBeVisible();
 await page.getByRole('button',{name:'History',exact:true}).click();
 await expect(page.getByRole('heading',{name:'Run history'})).toBeVisible();
});
test('build identity identifies the served local release',async({request})=>{
 const response=await request.get('/api/build');expect(response.ok()).toBeTruthy();
 const build=await response.json();
 expect(build.build_id).toMatch(/^[a-f0-9]{64}$/);
 expect(build.ui_sha256).toMatch(/^[a-f0-9]{64}$/);
 expect(build.api_sha256['server.py']).toMatch(/^[a-f0-9]{64}$/);
 expect(build.model_sha256).toBe('123e475bd447cbde4aba58cf47f6dd49851521d4c6a5f3e504163f401001eda7');
 expect(build.threshold).toBe(0.5);
});
test('reject malformed labels, locked roles, cross-site requests and unconfirmed deletion',async({request})=>{
 const file={name:'sample.png',mimeType:'image/png',buffer:synthetic(8)};
 expect((await request.post('/api/validate',{multipart:{files:file,labels:'image_path,reference_grade\nsample.png,5'}})).status()).toBe(400);
 expect((await request.post('/api/validate',{multipart:{files:file,role:'test'}})).status()).toBe(400);
 expect((await request.post('/api/validate',{headers:{Origin:'https://example.com'},multipart:{files:file}})).status()).toBe(403);
 const r=await request.post('/api/validate',{multipart:{files:file,single_grade:'2'}});const job=await r.json();
 expect(job.cases[0].grade).toBe(2);
 expect((await request.delete('/api/runs/'+job.id)).status()).toBe(400);
 expect((await request.delete('/api/runs/'+job.id+'?confirm='+job.id)).ok()).toBeTruthy();
 expect((await request.get('/api/runs/'+job.id)).status()).toBe(404);
});
test('preflight reports unmatched labels and duplicate images',async({request})=>{
 const data=new FormData(),bytes=synthetic(11);
 data.append('files',new Blob([bytes],{type:'image/png'}),'a.png');
 data.append('files',new Blob([bytes],{type:'image/png'}),'b.png');
 data.append('labels','image_path,reference_grade,source_id\na.png,2,synthetic\nb.png,2,synthetic\nmissing.png,1,synthetic');
 const response=await request.post('/api/validate',{multipart:data});expect(response.ok()).toBeTruthy();
 const job=await response.json();
 expect(job.preflight.eligible).toBe(1);expect(job.preflight.rejected).toBe(1);
 expect(job.unmatched_labels).toBe(1);expect(job.cases[1].reason).toContain('duplicate');
 expect((await request.delete('/api/runs/'+job.id+'?confirm='+job.id)).ok()).toBeTruthy();
});
test('exports contain reproducibility metadata and escape spreadsheet formulas',async({request})=>{
 const file={name:'a.png',mimeType:'image/png',buffer:synthetic(14)};
 const response=await request.post('/api/validate',{multipart:{files:file,labels:'image_path,reference_grade,source_id\na.png,2,=formula'}});
 const job=await response.json();
 await request.post('/api/runs/'+job.id+'/start');
 await expect.poll(async()=>((await (await request.get('/api/runs/'+job.id)).json()).status),{timeout:30000}).toBe('complete');
 const csv=await (await request.get('/api/runs/'+job.id+'/export?format=csv')).text();
 expect(csv).toContain('dataset_sha256');expect(csv).toContain("'=formula");
 const html=await (await request.get('/api/runs/'+job.id+'/export?format=html')).text();
 expect(html).toContain(job.dataset_sha256);expect(html).toContain('Scored cases');
 expect((await request.delete('/api/runs/'+job.id+'?confirm='+job.id)).ok()).toBeTruthy();
});
test('cancellation preserves an explicitly partial run',async({request})=>{
 const data=new FormData();
 for(let i=0;i<80;i++)data.append('files',new Blob([synthetic(i)],{type:'image/png'}),'sample'+i+'.png');
 const response=await request.post('/api/validate',{multipart:data});expect(response.ok()).toBeTruthy();
 const job=await response.json();
 await request.post('/api/runs/'+job.id+'/start');
 await request.post('/api/runs/'+job.id+'/cancel');
 await expect.poll(async()=>(await (await request.get('/api/runs/'+job.id)).json()).status,{timeout:30000}).toBe('cancelled');
 const saved=await (await request.get('/api/runs/'+job.id)).json();
 expect(saved.metrics.scored).toBeLessThan(80);
 expect((await request.delete('/api/runs/'+job.id+'?confirm='+job.id)).ok()).toBeTruthy();
});
test('compact viewport navigation remains usable',async({page})=>{
 await page.setViewportSize({width:390,height:844});await page.goto('/');
 await expect(page.getByRole('heading',{name:'AI That Can Be Audited'})).toBeVisible();
 await expect(page.getByText('91.67%',{exact:true})).toBeVisible();
 expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
 await page.screenshot({path:path.join(shots,'mobile-overview.png')});
 await page.getByRole('button',{name:'Toggle navigation'}).click();
 await page.getByRole('button',{name:'Batch evaluation',exact:true}).click();
 await expect(page.getByRole('heading',{name:'Batch evaluation'})).toBeVisible();
});
test('filtered development export matches the case drilldown',async({page,request})=>{
 await page.goto('/');await page.getByRole('button',{name:/False negative 347/}).click();
 await page.getByLabel('Reference grade').selectOption('2');
 await expect(page.getByText('315 cases',{exact:true})).toBeVisible();
 const response=await request.get(await page.getByRole('link',{name:'Export filtered CSV'}).getAttribute('href'));
 const lines=(await response.text()).trim().split(/\r?\n/);
 expect(lines).toHaveLength(316);
 expect(new Set(lines.slice(1).map(l=>l.split(',')[0])).size).toBe(315);
 expect(lines[0]).not.toContain('path');
 await page.getByRole('button',{name:'% of cohort'}).click();
 await page.addStyleTag({content:'.viewer-stage img{visibility:hidden}.viewer-stage:after{content:"Private development image hidden";position:absolute;color:white}'});
 await page.screenshot({path:path.join(shots,'error-explorer.png')});
});
test('source inventory, thresholds and report provenance',async({page,request})=>{
 const inventory=await (await request.get('/api/development/datasets')).json();
 const total=Object.values(inventory.sources).reduce((n,s)=>n+s.val.reduce((a,b)=>a+b,0),0);
 expect(total).toBe(6616);expect(inventory.locked_test_rows).toBe(6615);
 const analysis=await (await request.get('/api/development/analysis')).json();
 expect(analysis.thresholds[50].confusion).toEqual([[4784,204],[347,1281]]);
 expect(analysis.thresholds[50].grade2_recall).toBeCloseTo(788/1103);
 await page.goto('/');await page.getByRole('button',{name:'Dataset explorer',exact:true}).click();
 await expect(page.getByRole('heading',{name:'Source inventory'})).toBeVisible();
 await page.getByLabel('Search source').fill('MMRDR');
 await expect(page.getByRole('row').filter({hasText:'MMRDR_CFP'})).toBeVisible();
 await page.screenshot({path:path.join(shots,'dataset-explorer.png')});
 await page.getByRole('button',{name:'Development evidence',exact:true}).click();
 await expect(page.getByRole('heading',{name:'Threshold trade-offs'})).toBeVisible();
 await page.getByLabel('Exploration threshold').fill('70');
 await expect(page.getByText('0.70',{exact:true})).toBeVisible();
 await page.getByRole('button',{name:'Reports',exact:true}).click();
 const report=await request.get('/api/development/report?format=html');
 expect(await report.text()).toContain('4784');
 await expect(page.getByRole('heading',{name:'D6-B1 development report'})).toBeVisible();
});
test('cancelled jobs can resume without rescoring completed cases',async({request})=>{
 const data=new FormData();
 for(let i=0;i<100;i++)data.append('files',new Blob([synthetic(i)],{type:'image/png'}),'sample'+i+'.png');
 const job=await (await request.post('/api/validate',{multipart:data})).json();
 await request.post('/api/runs/'+job.id+'/start');await request.post('/api/runs/'+job.id+'/cancel');
 await expect.poll(async()=>(await (await request.get('/api/runs/'+job.id)).json()).status,{timeout:30000}).toBe('cancelled');
 const stopped=await (await request.get('/api/runs/'+job.id)).json();
 const prior=stopped.cases.filter(c=>c.status==='scored');
 expect((await request.post('/api/runs/'+job.id+'/resume')).ok()).toBeTruthy();
 await expect.poll(async()=>(await (await request.get('/api/runs/'+job.id)).json()).status,{timeout:60000}).toBe('complete');
 const done=await (await request.get('/api/runs/'+job.id)).json();
 expect(done.cases.filter(c=>c.status==='scored').length).toBe(100);
 for(const c of prior)expect(done.cases.find(x=>x.case_id===c.case_id).score).toBe(c.score);
 expect((await request.delete('/api/runs/'+job.id+'?confirm='+job.id)).ok()).toBeTruthy();
});
test('real labeled development batch reproduces saved scores',async({page,request})=>{
 test.setTimeout(90000);
 const code=[
  'import json',
  'from quasarix.development import index',
  'rows=index()',
  'chosen=[next(r for r in rows if r["grade"]==g and r["source"]==s) for g in range(5) for s in sorted({r["source"] for r in rows if r["grade"]==g})[:2]]',
  'print(json.dumps([{**{k:r[k] for k in ("grade","source","score","prediction","_sha")},"path":str(r["_path"])} for r in chosen]))'
 ].join(';');
 const rows=JSON.parse(execFileSync(path.resolve('../.venv-gpu/Scripts/python.exe'),['-c',code],{cwd:path.resolve('..'),encoding:'utf8'}));
 const files=rows.map((r,i)=>{const buffer=fs.readFileSync(r.path);
   expect(createHash('sha256').update(buffer).digest('hex')).toBe(r._sha);
   return {name:'case'+i+'.jpg',mimeType:'image/jpeg',buffer}});
 const labels='image_path,reference_grade,source_id\n'+rows.map((r,i)=>'case'+i+'.jpg,'+r.grade+','+r.source).join('\n');
 await page.goto('/');await page.getByRole('button',{name:'Batch evaluation',exact:true}).click();
 await page.locator('input[type=file]').first().setInputFiles(files);
 await page.locator('input[type=file]').nth(2).setInputFiles({name:'labels.csv',mimeType:'text/csv',buffer:Buffer.from(labels)});
 await page.getByLabel('Dataset role').selectOption('development');await page.getByRole('checkbox').check();
 const validated=page.waitForResponse(r=>r.url().endsWith('/api/validate')&&r.request().method()==='POST');
 await page.getByRole('button',{name:'Validate input'}).click();const job=await (await validated).json();
 await page.getByRole('button',{name:'Confirm and analyze'}).click();
 await page.getByRole('button',{name:'View results'}).waitFor({timeout:60000});
 const done=await (await request.get('/api/runs/'+job.id)).json();
 expect(done.status).toBe('complete');expect(done.metrics.labeled_scored).toBe(rows.length);
 done.cases.forEach((c,i)=>{expect(Math.abs(c.score-rows[i].score)).toBeLessThan(0.0001);expect(c.prediction).toBe(rows[i].prediction)});
 expect((await request.delete('/api/runs/'+job.id+'?confirm='+job.id)).ok()).toBeTruthy();
});
