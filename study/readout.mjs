import {Field,randomStream,lattice} from '../Tools/MemoryReplay/field.mjs';
import {range,shuffle,seedOf} from './shared.mjs';
import {n,N,count,partner} from './design.mjs';
import assert from 'node:assert/strict';
const pairs=['aligned','trained','other'];
export function score(d,q,next) {
  const a=(q+3)%6,b=partner(d.assignment,q),c=(q<3?12:3)-a-b;
  const mates=[a,b,c];
  assert.equal(new Set(mates).size,3);
  const metrics=mates.map(()=>({hit:0,stable:0,near:0,nine:0,dice:0}));
  const prev=[0,0,0],prevNear=[0,0,0];
  for(let t=1;t<=50;t++){
    const {f,total}=next();
    const x=count(f,d.ids[q]);
    for(const j of [0,1,2]){
      const y=count(f,d.ids[mates[j]]), z=metrics[j];
      const exact=x===32&&y===32&&total===64,near=x>=29&&y>=29&&total-x-y<=6;
      if(exact&&z.hit===0) z.hit=t;
      if(exact&&prev[j])z.stable=1;
      if(near&&prevNear[j])z.near=1;
      if(t===9&&exact)z.nine=1;
      z.dice=Math.max(z.dice,2*(x+y)/(64+total));
      prev[j]=exact;prevNear[j]=near;
    }
  }
  const row={q,row:q%3,k:d.shapeInfo[q%3].k};
  metrics.forEach((m,i)=>{
    for(const [k,v] of Object.entries(m))row[pairs[i]+'_'+k]=k==='dice'?+v.toFixed(8):v;
  });
  return row;
}
export function probe(d,src,{w=src.w,links=false,threshold=.2}={}) {
  return range(6).map(q=>{
    const m=new Field({...src.cfg,readThreshold:threshold},'fixed',{w});
    if(links)for(const {i,j} of src.links.values())m.change(i,j,true);
    for(const i of d.ids[q])m.c[i]=1;
    return score(d,q,()=>{
      const total=m.step();m.w.set(w);
      return {f:m.f,total};
    });
  });
}
// Symmetric outer-product memory, W_ii=0. Factor the dense matrix into
// three pattern overlaps. Each sweep uses a random permutation of all units.
// Repeated storage of all 3 patterns equally rescales W by a common factor.
export function hopfield(d,sparse) {
  const masks=range(3).map(a=>{
    const x=new Uint8Array(N);
    for(const p of [...d.ids[a],...d.ids[partner(d.assignment,a)]])x[p]=1;
    return x;
  });
  const rho=64/N;
  const patterns=masks.map(mask=>Float64Array.from(mask,v=>sparse?v-rho:2*v-1));
  const threshold=sparse?.25*N*rho*(1-rho):0;
  return range(6).map(q=>{
    const f=new Uint8Array(N);
    for(const p of d.ids[q])f[p]=1;
    const state=v=>sparse?v:2*v-1;
    const sums=patterns.map(p=>p.reduce((sum,v,i)=>sum+v*state(f[i]),0));
    const rng=randomStream(seedOf('hop:'+d.seed+':'+q)),units=range(N);
    let total=32,converged=false;
    return score(d,q,()=>{
      if(converged)return {f,total};
      let flips=0;
      for(const j of shuffle(units,rng)){
        const old=state(f[j]);
        let h=-threshold;
        for(let k=0;k<3;k++){
          const v=patterns[k][j];
          h+=v*(sums[k]-v*old);
        }
        if(Math.abs(h)<1e-8||+(h>0)===f[j])continue;
        const after=+(h>0),diff=state(after)-old;
        for(let k=0;k<3;k++)sums[k]+=patterns[k][j]*diff;
        total+=after-f[j];f[j]=after;flips++;
      }
      converged=flips===0;
      return {f,total};
    });
  });
}
export function diffusion(d) {
  const {a,b}=lattice(n);
  return range(6).map(q=>{
    const x=new Float64Array(N),u=x.slice(),f=new Uint8Array(N);
    for(const p of d.ids[q])x[p]=1;
    return score(d,q,()=>{
      let total=0;
      u.set(x);
      for(let k=0;k<a.length;k++){
        const flux=.1*(x[a[k]]-x[b[k]]);
        u[a[k]]-=flux;u[b[k]]+=flux;
      }
      for(let i=0;i<N;i++){x[i]=.9*u[i];f[i]=+(x[i]>=.2);total+=f[i];}
      return {f,total};
    });
  });
}
