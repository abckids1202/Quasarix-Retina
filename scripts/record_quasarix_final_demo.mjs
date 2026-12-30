// Record a local, research-only walkthrough using bundled illustrations and synthetic labels.
import {chromium} from '../workstation/node_modules/playwright/index.mjs';
import {spawn} from 'node:child_process';
import {mkdtemp,mkdir,rm} from 'node:fs/promises';
import {existsSync,constants} from 'node:fs';
import os from 'node:os';
import net from 'node:net';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {deflateSync} from 'node:zlib';

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const destination=process.argv[2]?path.resolve(process.argv[2]):path.join(root,'docs','videos','quasarix-final-demo.webm');
if(existsSync(destination))throw Error('Recording exists. Supply a new output path as the first argument.');
const temp=await mkdtemp(path.join(os.tmpdir(),'quasarix-video-'));
const out=path.join(root,'docs','videos');await mkdir(out,{recursive:true});
const python=path.join(root,'.venv-gpu','Scripts','python.exe');
const edge='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const probe=net.createServer();await new Promise(r=>probe.listen(0,'127.0.0.1',r));
const port=probe.address().port;await new Promise(r=>probe.close(r));const url='http://127.0.0.1:'+port;
const server=spawn(python,['-m','uvicorn','quasarix.server:app','--host','127.0.0.1','--port',String(port)],
 {cwd:root,windowsHide:true,env:{...process.env,QUASARIX_DATA:path.join(temp,'runs')},stdio:'ignore'});
let browser,context;
function image(seed){
 function crc(b){let c=0xffffffff;for(const x of b){c^=x;for(let k=0;k<8;k++)c=(c>>>1)^((c&1)?0xedb88320:0)}return (c^0xffffffff)>>>0}
 function chunk(t,d){const a=Buffer.from(t),l=Buffer.alloc(4),s=Buffer.alloc(4);l.writeUInt32BE(d.length);s.writeUInt32BE(crc(Buffer.concat([a,d])));return Buffer.concat([l,a,d,s])}
 const h=Buffer.alloc(13);h.writeUInt32BE(64);h.writeUInt32BE(64,4);h[8]=8;h[9]=2;
 const raw=Buffer.alloc(64*193);for(let y=0;y<64;y++)for(let x=0;x<64;x++)for(let c=0;c<3;c++)raw[y*193+1+x*3+c]=(x*7+y*3+c*31+seed*19)%256;
 return Buffer.concat([Buffer.from([137,80,78,71,13,10,26,10]),chunk('IHDR',h),chunk('IDAT',deflateSync(raw)),chunk('IEND',Buffer.alloc(0))]);
}
try{
 for(let i=0;i<100;i++){if(server.exitCode!==null)throw Error('Local server exited');try{if((await fetch(url+'/api/health')).ok)break}catch{}await new Promise(r=>setTimeout(r,200))}
 browser=await chromium.launch(existsSync(edge)?{executablePath:edge,headless:true}:{headless:true});
 context=await browser.newContext({viewport:{width:1280,height:800},recordVideo:{dir:temp,size:{width:1280,height:800}}});
 const page=await context.newPage();await page.goto(url+'/');
 await page.route(u=>u.pathname.startsWith('/api/development/cases/')&&u.pathname.endsWith('/image'),r=>r.abort());
 async function caption(text){
  await page.evaluate(t=>{let el=document.getElementById('recording-caption');if(!el){el=document.createElement('div');el.id='recording-caption';document.body.appendChild(el);
   Object.assign(el.style,{position:'fixed',bottom:'14px',right:'18px',zIndex:'100',background:'#302c27',color:'#fff8eb',borderLeft:'4px solid #be7254',padding:'10px 16px',borderRadius:'7px',font:'14px Segoe UI, sans-serif',maxWidth:'510px',boxShadow:'0 3px 12px #0003',pointerEvents:'none'})}el.textContent=t},text);
  await page.waitForTimeout(2800);
 }
 await page.getByText('91.67%',{exact:true}).waitFor();
 await caption('Quasarix Retina · Local research workstation · Reused development evidence');
 // Never record private development images. The overlay explicitly marks the redaction.
 const mask=await page.addStyleTag({content:'.viewer-stage img{visibility:hidden}.viewer-stage:after{content:"Private development image hidden for recording";position:absolute;color:#f7f3eb;font:16px Segoe UI,sans-serif}'});
 await page.getByRole('button',{name:/False negative 347/}).click();
 await page.getByLabel('Reference grade').selectOption('2');
 await page.getByText('315 cases',{exact:true}).waitFor();
 await caption('Error explorer · 347 false negatives, including 315 grade 2 cases');
 await caption('Filtered CSV export retains the reference grade, score and model');
 await page.getByRole('button',{name:'Dataset explorer',exact:true}).click();
 await page.getByRole('heading',{name:'Source inventory'}).waitFor();
 await caption('Dataset explorer · Training and development counts · Reserved test excluded');
 await page.getByRole('button',{name:'Development evidence',exact:true}).click();
 await mask.evaluate(el=>el.remove());
 await caption('Evidence · Curves, grade-level agreement and source distribution');
 await page.getByRole('button',{name:'Image Studio',exact:true}).click();
 await page.locator('input[type=file]').first().setInputFiles(path.join(root,'mobile/app/src/main/assets/cases/normal.png'));
 await page.getByRole('checkbox').check();await page.getByRole('button',{name:'Validate input'}).click();
 await page.getByRole('button',{name:'Confirm and analyze'}).click();await page.getByRole('heading',{name:'Model output'}).waitFor();
 await caption('Bundled permission-cleared illustration · Real ONNX inference · Research only');
 await page.getByRole('button',{name:'Model input'}).click();
 await caption('Model input · RGB resize preview · Raw scores are uncalibrated');
 await page.getByRole('button',{name:'Batch evaluation',exact:true}).click();
 await page.locator('input[type=file]').first().setInputFiles([0,1,2,3].map(i=>({name:'sample'+i+'.png',mimeType:'image/png',buffer:image(i)})));
 await page.locator('input[type=file]').nth(2).setInputFiles({name:'labels.csv',mimeType:'text/csv',buffer:Buffer.from('image_path,reference_grade,source_id\nsample0.png,0,synthetic\nsample1.png,1,synthetic\nsample2.png,2,synthetic\nsample3.png,4,synthetic\n')});
 await page.getByRole('checkbox').check();await page.getByRole('button',{name:'Validate input'}).click();
 await page.getByRole('heading',{name:'Preflight review'}).waitFor();
 await caption('Synthetic labeled batch · Review matching and reference-grade distribution');
 await page.getByRole('button',{name:'Confirm and analyze'}).click();await page.getByRole('button',{name:'View results'}).click();
 await page.getByRole('heading',{name:'Evaluation results'}).waitFor();
 await caption('Batch results · Inspect errors and export CSV, JSON or a printable report');
 await page.getByRole('button',{name:'Reports',exact:true}).click();
 await page.getByRole('heading',{name:'D6-B1 development report'}).waitFor();
 await caption('Reports · Reproducible local exports · Research use only');
 await context.close();context=null;
 const video=await page.video().path();
 const {copyFile}=await import('node:fs/promises');await copyFile(video,destination,constants.COPYFILE_EXCL);
 console.log('Saved '+destination);
}finally{
 if(context)await context.close();if(browser)await browser.close();server.kill();
 await rm(temp,{recursive:true,force:true,maxRetries:5,retryDelay:200});
}
