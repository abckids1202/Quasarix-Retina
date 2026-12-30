import {test,expect} from '@playwright/test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {deflateSync} from 'node:zlib';

test.setTimeout(90000);
test.use({viewport:{width:1280,height:800}});

function synthetic(seed,width=64,height=64){
 function crc(b){let c=0xffffffff;for(const x of b){c^=x;for(let k=0;k<8;k++)c=(c>>>1)^((c&1)?0xedb88320:0)}return (c^0xffffffff)>>>0}
 function chunk(type,data){const t=Buffer.from(type),len=Buffer.alloc(4),sum=Buffer.alloc(4);len.writeUInt32BE(data.length);sum.writeUInt32BE(crc(Buffer.concat([t,data])));return Buffer.concat([len,t,data,sum])}
 const ih=Buffer.alloc(13);ih.writeUInt32BE(width,0);ih.writeUInt32BE(height,4);ih[8]=8;ih[9]=2;
 const stride=1+width*3,raw=Buffer.alloc(height*stride);for(let y=0;y<height;y++)for(let x=0;x<width;x++)for(let c=0;c<3;c++)raw[y*stride+1+x*3+c]=(x*7+y*3+c*31+seed*19)%256;
 return Buffer.concat([Buffer.from([137,80,78,71,13,10,26,10]),chunk('IHDR',ih),chunk('IDAT',deflateSync(raw)),chunk('IEND',Buffer.alloc(0))]);
}

const image=(name,seed,width=64,height=64)=>({name,mimeType:'image/png',buffer:synthetic(seed,width,height)});
async function localOnly(page){
 await page.route('**/*',route=>{
  const url=route.request().url();
  return url.startsWith('http://127.0.0.1:8123/')||url.startsWith('blob:')?route.continue():route.abort();
 });
}
async function openBatch(page){
 await localOnly(page);await page.goto('/');
 await page.getByRole('button',{name:'Batch evaluation',exact:true}).click();
}
async function selectCsv(page,csv){
 await page.locator('input[type=file]').nth(2).setInputFiles({name:'references.csv',mimeType:'text/csv',buffer:Buffer.from(csv)});
}
async function validate(page){
 const response=page.waitForResponse(r=>r.url().endsWith('/api/validate')&&r.request().method()==='POST');
 await page.getByRole('checkbox').check();
 await page.getByRole('button',{name:'Validate input'}).click();
 await expect(page.getByRole('heading',{name:'Preflight review'})).toBeVisible();
 return (await response).json();
}
async function stat(page,label,value){
 const card=page.getByText(label,{exact:true}).locator('xpath=..');
 await expect(card).toHaveText(new RegExp(label+'\\s*'+value+'$'));
}

test('preflight thumbnails stay bounded at a normal desktop viewport',async({page})=>{
 await openBatch(page);
 await page.locator('input[type=file]').first().setInputFiles(Array.from({length:14},(_,i)=>image(`sample-${i}.png`,i+1)));
 await validate(page);
 const previews=page.getByAltText('Preflight preview');
 await expect(previews).toHaveCount(12);
 for(const preview of await previews.all()){
  await expect(preview).toBeVisible();
  const box=await preview.boundingBox();
  expect(box).not.toBeNull();expect(box.width).toBeLessThanOrEqual(180);expect(box.height).toBeLessThanOrEqual(180);
 }
 expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(1280);
});

test('unsupported file feedback is explicit and clears after valid reselection',async({page})=>{
 await openBatch(page);
 const picker=page.locator('input[type=file]').first();
 await picker.setInputFiles({name:'notes.txt',mimeType:'text/plain',buffer:Buffer.from('synthetic fixture')});
 await expect(page.getByRole('alert')).toContainText('Rejected 1 unsupported file: notes.txt');
 await expect(page.getByRole('alert')).toContainText('Choose JPEG or PNG images or one CSV.');
 await picker.setInputFiles(image('valid.png',21));
 await expect(page.getByRole('alert')).toHaveCount(0);
 await expect(page.getByText('1 image selected',{exact:true})).toBeVisible();
});

test('direct and folder CSV paths match predictably while ambiguous basenames stay unlabeled',async({page})=>{
 await openBatch(page);
 await page.locator('input[type=file]').first().setInputFiles(image('direct.png',30));
 await selectCsv(page,'image_path,reference_grade\ndirect.png,0\n');
 const direct=await validate(page);
 expect(direct.cases[0].label_match).toBe('exact_path');
 expect(direct.cases[0].grade).toBe(0);
 expect(direct.preflight.unlabeled).toBe(0);expect(direct.unmatched_labels).toBe(0);
 await stat(page,'Eligible',1);await stat(page,'Unlabeled',0);await stat(page,'Unmatched labels',0);

 await page.getByRole('button',{name:'Start over'}).click();
 const tempRoot=fs.mkdtempSync(path.join(os.tmpdir(),'quasarix-remediation-'));
 try{
  const folder=path.join(tempRoot,'selected-folder');
  for(const sub of ['left','right'])fs.mkdirSync(path.join(folder,sub),{recursive:true});
  fs.writeFileSync(path.join(folder,'left','case.png'),synthetic(31));
  fs.writeFileSync(path.join(folder,'right','case.png'),synthetic(32));
  fs.writeFileSync(path.join(folder,'left','rooted.png'),synthetic(33));
  fs.writeFileSync(path.join(folder,'right','fallback.png'),synthetic(34));
  await page.locator('input[type=file]').nth(1).setInputFiles(folder);
  await selectCsv(page,'image_path,reference_grade\nselected-folder/left/rooted.png,2\nfallback.png,1\ncase.png,4\n');
  const folderJob=await validate(page);
  expect(folderJob.cases.some(c=>c.label_match==='exact_path'&&c.grade===2)).toBeTruthy();
  expect(folderJob.cases.some(c=>c.label_match==='unique_basename'&&c.grade===1)).toBeTruthy();
  expect(folderJob.cases.filter(c=>c.label_match==='ambiguous'&&c.grade==null)).toHaveLength(2);
  expect(folderJob.preflight.unlabeled).toBe(2);expect(folderJob.unmatched_labels).toBe(1);
  expect(folderJob.ambiguous_labels).toBe(1);
  await stat(page,'Unlabeled',2);
  await stat(page,'Unmatched labels',1);
 }finally{
  fs.rmSync(tempRoot,{recursive:true,force:true});
 }
});

test('scoring and label coverage use different denominators and ROC axes render numeric ticks',async({page})=>{
 await openBatch(page);
 await page.locator('input[type=file]').first().setInputFiles([
  image('grade-zero.png',40),image('grade-two.png',41),image('unlabeled.png',42)
 ]);
 await selectCsv(page,'image_path,reference_grade\ngrade-zero.png,0\ngrade-two.png,2\n');
 await validate(page);
 await page.getByRole('button',{name:'Confirm and analyze'}).click();
 await expect(page.getByRole('button',{name:'View results'})).toBeVisible({timeout:60000});
 await page.getByRole('button',{name:'View results'}).click();
 await expect(page.getByRole('heading',{name:'Evaluation results'})).toBeVisible();
 await expect(page.getByText(/3 of 3 inputs scored \(100\.00%\)/)).toBeVisible();
 await expect(page.getByText(/2 of 3 scored inputs have reference grades \(66\.67%\)/)).toBeVisible();

 const chart=page.locator('svg[role="img"][aria-label^="ROC curve"]');
 await expect(chart).toBeVisible();
 for(const tick of ['0%','25%','50%','75%','100%'])await expect(chart.getByText(tick,{exact:true}).first()).toBeVisible();
 await expect(chart.getByText('False positive rate',{exact:true})).toBeVisible();
 await expect(chart.getByText('True positive rate',{exact:true})).toBeVisible();
});

test('Image Studio preflight preview stays within 520 by 300 and preserves aspect ratio',async({page})=>{
 await page.setViewportSize({width:1024,height:576});
 await localOnly(page);await page.goto('/');
 await page.getByRole('button',{name:'Image Studio',exact:true}).click();
 await page.locator('input[type=file]').first().setInputFiles(image('studio-preview.png',51,160,80));
 await page.getByRole('checkbox').check();
 await page.getByRole('button',{name:'Validate input'}).click();
 await expect(page.getByRole('heading',{name:'Preflight review'})).toBeVisible();
 await expect(page.getByRole('heading',{name:'Image preview'})).toBeVisible();
 const preview=page.getByAltText('Preflight preview');
 await expect(preview).toBeVisible();
 await expect.poll(()=>preview.evaluate(img=>img.naturalWidth)).toBe(160);
 const box=await preview.boundingBox();
 expect(box).not.toBeNull();expect(box.width).toBeLessThanOrEqual(520);expect(box.height).toBeLessThanOrEqual(300);
 expect(box.width/box.height).toBeCloseTo(2,1);
});
