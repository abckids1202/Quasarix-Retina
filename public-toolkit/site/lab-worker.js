importScripts('lab-engine.js');
self.onmessage=async event=>{
 try{
  const {bytes,threshold,role,model,modelHash}=event.data;
  if(!['exploratory','reused_development','curated_demo','independent'].includes(role)||!model||model.length>100||
   (modelHash&&!/^[0-9a-f]{64}$/.test(modelHash)))throw Error('Invalid report metadata');
  const text=new TextDecoder('utf-8',{fatal:true}).decode(bytes);
  const hash=await crypto.subtle.digest('SHA-256',bytes);
  const sha256=Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('');
  const result=QuasarixLab.evaluate(text,threshold);
  const rows=QuasarixLab.csv(text);
  const sweep=Array.from({length:21},(_,i)=>{
   const cm=[[0,0],[0,0]],t=i/20;
   for(const r of rows)if(r.grade!==null&&r.score!==null)cm[Number(r.grade>=2)][Number(r.score>=t)]++;
   return {threshold:t,confusion:cm};
  });
  self.postMessage({ok:true,report:{schema:'quasarix-evaluation/1.2',tool_version:'1.2.0',
   input_sha256:sha256,role,model,model_sha256:modelHash||null,verification:'User-supplied labels, scores and role are unverified',
   threshold,threshold_kind:'declared',seed:42,threshold_sweep_kind:'exploratory',threshold_sweep:sweep,...result}});
 }catch(error){self.postMessage({ok:false,error:error.message})}
};
