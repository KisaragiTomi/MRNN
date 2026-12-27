import {createHash} from 'node:crypto';
import {existsSync,writeFileSync,readFileSync,mkdirSync,renameSync} from 'node:fs';
import {resolve} from 'node:path';
import {Worker,isMainThread,parentPort,workerData} from 'node:worker_threads';
import assert from 'node:assert/strict';
export const range=n=>Array.from({length:n},(_,i)=>i);
export const seedOf=s=>createHash('sha256').update(s).digest().readUInt32BE(0);
export function shuffle(a,rng){
  a=a.slice();
  for(let i=a.length-1;i>0;i--){
    const j=Math.floor(rng()*(i+1));[a[i],a[j]]=[a[j],a[i]];
  }
  return a;
}
export function csv(rows) {
  const keys=Object.keys(rows[0]);
  return [keys.join(','), ...rows.map(r=>{
    assert.equal(Object.keys(r).length,keys.length);
    return keys.map(k=>{
      assert.ok(r[k]!==undefined && !(typeof r[k]==='number'&&!Number.isFinite(r[k])));
      assert.ok(!/[,"\r\n]/.test(String(r[k])));
      return r[k];
    }).join(',');
  })].join('\n')+'\n';
}
export async function pool(url,task,counts) {
  if(!isMainThread){
    parentPort.on('message',i=>parentPort.postMessage({i,data:task(workerData.name,i)}));
    return;
  }
  const [name,threads='4',dir='reproduced']=process.argv.slice(2);
  assert.ok(Object.hasOwn(counts,name),'Expected '+Object.keys(counts));
  assert.ok(Number.isInteger(+threads)&&+threads>=1&&+threads<=16);
  const n=counts[name], slots=Array(n), files=[];
  mkdirSync(dir,{recursive:true});
  let index=0,done=0;
  await Promise.all(range(Math.min(+threads,n)).map(()=>new Promise((ok,bad)=>{
    const w=new Worker(new URL(url),{workerData:{name}});
    w.on('error',e=>{console.error(e);process.exit(1)});
    w.on('message',({i,data})=>{
      slots[i]=data;done++;
      if(done%6===0||done===n) console.error(name,done,'/',n);
      if(index<n) w.postMessage(index++);
      else w.terminate().then(ok,bad);
    });
    w.postMessage(index++);
  })));
  for(const kind of Object.keys(slots[0])){
    const rows=slots.flatMap(d=>d[kind]),content=csv(rows);
    const path=resolve(dir,name+'-'+kind+'.csv');
    if(existsSync(path))assert.ok(readFileSync(path,'utf8')===content,'Different existing data: '+path);
    else{writeFileSync(path+'.part',content);renameSync(path+'.part',path);}
    files.push([path,rows.length]);
  }
  console.log(files);
}
