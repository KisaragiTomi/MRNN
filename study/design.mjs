import assert from 'node:assert/strict';
import {Field,defaults,randomStream} from '../Tools/MemoryReplay/field.mjs';
import {range,seedOf,shuffle} from './shared.mjs';
export const n=40,N=n*n, horizon=4500;
const orders=['012','021','102','120','201','210'];
export const count=(v,pixels)=>pixels.reduce((s,p)=>s+v[p],0);
export const seam=range(n).map(r=>r*(2*n-1)+(r===n-1?19:38));
export const key=(a,b)=>Math.min(a,b)*N+Math.max(a,b);
export const length=(a,b)=>Math.abs(a%n-b%n)+Math.abs(Math.floor(a/n)-Math.floor(b/n));
const nbrs=p=>[p-n,p-1,p+1,p+n];

function makeHalf(rows,rng,slot,side,gap) {
  // A vertical spine and a random connected outer frontier. Only the designated
  // seam cells touch the opposite half, even when the outer shape varies.
  const cells=new Set([...range(10).map(y=>y*5+1), ...rows.map(y=>y*5)]);
  while(cells.size<32) {
    const allowed=range(50).filter(p=>p%5>=2&&!cells.has(p)&&
       [p-5,p+5,p-1,p%5<4?p+1:-1].some(q=>cells.has(q)));
    cells.add(allowed[Math.floor(rng()*allowed.length)]);
  }
  const anchor=(2+slot*13)*n+(side?20+gap:19-gap);
  return [...cells].map(p=>anchor+Math.floor(p/5)*n+(side?1:-1)*(p%5)).sort((a,b)=>a-b);
}
export function design(split,i,gap=0) {
  const seed=seedOf(split+':'+i), rng=randomStream(seedOf('shape:'+seed));
  const assignment=3+Math.floor(i/6)%2;
  const ids=Array(6), shapeInfo=[];
  for(const row of range(3)){
    const k=[1,3,6][Number(orders[i%6][row])];
    const contacts=shuffle(range(10),rng).slice(0,k).sort((a,b)=>a-b);
    for(const side of [0,1])ids[row+3*side]=makeHalf(contacts,rng,row,side,gap);
    const all=new Set([...ids[row],...ids[row+3]]);
    assert.equal(all.size,64);
    const perimeter=[...all].reduce((s,p)=>s+nbrs(p).filter(q=>!all.has(q)).length,0);
    const distinct=new Set([...all].map(p=>p%n)).size;
    const channels=contacts.filter(y=>!contacts.includes(y-1)).length;
    shapeInfo.push({row,k,channels,perimeter,width:distinct,contacts:contacts.join('-'),
      shape:[...all].map(p=>p-(2+row*13)*n).sort((a,b)=>a-b).join('.')});
  }
  assert.equal(new Set(ids.flat()).size,192);
  return {i,seed,assignment,ids,shapeInfo};
}
export function partner(assignment,q) {
  const perm=orders[assignment];
  return q<3?3+Number(perm[q]):perm.indexOf(String(q-3));
}
export function clear(m){for(const k of ['c','d','h','f','run']) m[k].fill(0);}
export function train(d,opts={}) {
  const {seed,ids,assignment}=d;
  const order=randomStream(seed),intervals=randomStream(seed ^ 0x76a931d);
  const m=new Field({...defaults,n,seed,boot:0},opts.local?'fixed':'grow',{w:new Float64Array(2*n*(n-1))});
  const prior=[0,0,0], last=Array(6).fill(0), schedule=[];
  function step(){
    const total=m.step();
    if(total>=58) for(const a of range(3)){
      if(!prior[a]&&count(m.f,ids[a])>=29&&count(m.f,ids[a+3])>=29)prior[a]=m.t;
    }
  }
  for(let r=0;r<24;r++){
    const seq=shuffle([0,1,2],order);
    for(const a of seq){
      const wait=27+Math.floor(intervals()*21);
      if(m.t)for(let t=1;t<wait;t++)step();
      if(!opts.continuous&&(opts.resetAll||r<23||a===seq[0])) clear(m);
      const right=partner(assignment,a);
      last[a]=last[right]=m.t+1;
      schedule.push([m.t+1,a,right].join('-'));
      for(const p of ids[a])m.c[p]+=1;
      for(const p of ids[right])m.c[p]+=1;
      step();
    }
  }
  assert.ok(seam.every(k=>m.a[k]%n===19&&m.b[k]===m.a[k]+1));
  return {m,prior,ages:last.map(t=>m.t-t),schedule:schedule.join('/')};
}
export function copy(src,links=src.links) {
  const m=new Field({...src.cfg},'fixed',src);
  m.t=src.t;
  for(const k of ['c','d','h','f','run']) m[k].set(src[k]);
  for(const {i,j} of links.values())m.change(i,j,true);
  return m;
}
// Double-edge swaps keep each neuron's number of nonlocal synapses and the
// entire Manhattan length histogram. Orient every edge for both pairings.
export function rewire(src,seed,lockCross=false) {
  const rng=randomStream(seedOf('rewire:'+seed));
  const edges=[...src.links.values()].map(({i,j})=>[i,j]);
  const keys=new Set(src.links.keys()),size=edges.length;
  let swaps=0;
  for(let t=0;t<size*180;t++){
    const a=Math.floor(rng()*size),b=Math.floor(rng()*size);
    if(a===b)continue;
    const [u,v]=edges[a], [x,y]=rng()<.5?edges[b]:[edges[b][1],edges[b][0]];
    if(lockCross && ((u%n<20)!==(y%n<20)||(v%n<20)!==(x%n<20))) continue;
    if(u===x||v===y||keys.has(key(u,x))||keys.has(key(v,y)))continue;
    const p=length(u,x),q=length(v,y);
    if(p<2||p>5||q<2||q>5)continue;
    const l=length(u,v),r=length(x,y);
    if(!(p===l&&q===r||p===r&&q===l)) continue;
    keys.delete(key(u,v));keys.delete(key(x,y));keys.add(key(u,x));keys.add(key(v,y));
    edges[a]=[u,x];edges[b]=[v,y];swaps++;
  }
  const m=copy(src,[]);
  for(const [a,b] of edges)m.change(a,b,true);
  const lengths=model=>[...model.links.values()].map(e=>length(e.i,e.j)).sort();
  assert.deepEqual(m.used,src.used);
  assert.deepEqual(lengths(m),lengths(src));
  assert.equal(m.links.size,size);
  return {m,swaps,changed:[...m.links.keys()].filter(k=>!src.links.has(k)).length};
}
