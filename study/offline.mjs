import {horizon,clear,count,seam,n} from './design.mjs';
import {range,seedOf,shuffle} from './shared.mjs';
import {randomStream} from '../Tools/MemoryReplay/field.mjs';
import assert from 'node:assert/strict';
const warm=40;
export const cutoffs=[5,40,100,200,500,1000,4500];
export function runOffline(m,d,mode='keep',snapshot=null,trace=false){
  const initial=m.w.slice();
  const lag=17, delayed=mode==='lag17';
  const queue=new Float64Array(lag*n),saved=new Float64Array(n);
  const left=trace?new Float64Array(n*horizon):null,right=trace?left.slice():null;
  if(mode==='jitter')m.skipRandom=randomStream(seedOf('jitter:'+d.seed));
  if(mode==='weakH')m.cfg.gain*=.9;
  if(mode==='strongH')m.cfg.gain*=1.1;
  if(mode==='noH'){m.cfg.gain=0;m.h.fill(0);}
  if(mode==='noD')m.d.fill(0);
  let total=0,late=0,silent=0,tailSilent=0,tailHot=0;
  const rowStats=range(3).map(()=>({events:0,first:0,latest:0,lateEvents:0,strongFrames:0,
    off:0,armed:false,streak:0}));
  const events=[];
  for(let t=1;t<=horizon;t++){
    if(delayed)for(let s=0;s<n;s++)saved[s]=m.w[seam[s]];
    const active=m.step();
    total+=active;
    if(active===0)silent++;
    if(t>3500){
      late+=active;
      if(!active)tailSilent++;
      if(active>=192)tailHot++;
    }
    if(mode==='noD')m.d.fill(0);
    if(mode==='delay40'&&t<=warm)m.w.set(initial);
    if(mode==='reset40'&&t===warm)clear(m);
    if(trace||delayed){
      for(let s=0;s<n;s++){
        const k=seam[s],x=m.z[m.a[k]],y=m.z[m.b[k]];
        if(trace){
          left[(t-1)*n+s]=x;right[(t-1)*n+s]=y;
        }
        if(delayed){
          const at=((t-1)%lag)*n+s;
          if(t>warm)m.w[k]=.99995*saved[s]+.12*x*queue[at]*(1-saved[s]);
          queue[at]=y;
        }
      }
    }
    // An event requires 3 consecutive low-coverage steps in BOTH halves,
    // followed by 2 consecutive high-coverage steps. Other rows can be active.
    for(let j=0;j<3;j++){
      const s=rowStats[j],x=count(m.f,d.ids[j]),y=count(m.f,d.ids[j+3]);
      const high=x>=29&&y>=29;
      s.off=(x<=3&&y<=3)?s.off+1:0;
      if(s.off>=3)s.armed=true;
      if(high)s.strongFrames++;
      s.streak=high?s.streak+1:0;
      if(s.armed&&s.streak===2){
        s.events++;s.armed=false;
        if(t>3501)s.lateEvents++;
        if(!s.first)s.first=t-1;
        s.latest=t-1;
        if(trace){s.current={row:j,start:t-1,end:t};events.push(s.current);}
      }
      if(trace&&s.streak>2&&s.current&&s.current.end===t-1)s.current.end=t;
    }
    if(snapshot&&cutoffs.includes(t))snapshot(t,m);
  }
  m.skipRandom=null;
  return {total,late,silent,tailSilent,tailHot,rowStats,events,left,right,initial};
}
// Open loop, change Hebbian pairing only. All non-seam parameters and the
// timeseries driving learning stay identical. Verify unshifted weight equality.
export function replayWeights(m,trace,offset){
  const {initial,left,right}=trace;
  const w=m.w.slice();
  for(const k of seam)w[k]=initial[k];
  for(let t=0;t<horizon;t++){
    const j=t<warm?t:warm+(t-warm+offset)%(horizon-warm);
    for(let s=0;s<n;s++){
      const k=seam[s],v=w[k];
      w[k]=.99995*v+.12*left[t*n+s]*right[j*n+s]*(1-v);
    }
  }
  if(offset===0)assert.deepEqual(w,m.w);
  return w;
}
export function offsets(seed){
  return shuffle(range(horizon-warm-199).map(x=>x+100),randomStream(seedOf('shift:'+seed))).slice(0,8);
}
export const meanSeam=(m,row)=>seam.slice(2+13*row,12+13*row).reduce((s,k)=>s+m.w[k],0)/10;
