// No training labels or preconnected assemblies. Undirected edges, open boundaries.
export function randomStream(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
}

export function lattice(n) {
  const a = [], b = [];
  for (let i = 0; i < n * n; i++) {
    if (i % n < n - 1) { a.push(i); b.push(i + 1); }
    if (i + n < n * n) { a.push(i); b.push(i + n); }
  }
  return {a: Int32Array.from(a), b: Int32Array.from(b)};
}

export function expose(n, seed, steps, rate, pulse) {
  const {a,b} = lattice(n), size = n*n, w = new Float64Array(a.length);
  const rng = randomStream(seed), c = new Float64Array(size), u = c.slice();
  let hits = 0;
  for (let t = 0; t < steps; t++) {
    u.set(c);
    for (let k=0; k<w.length; k++) {
      const i=a[k], j=b[k], flux=(.10+.14*w[k])*(c[i]-c[j]);
      u[i]-=flux; u[j]+=flux;
    }
    for (let i=0; i<size; i++) c[i]=.9*u[i];
    for (let k=0; k<w.length; k++) if (rng()<rate) {
      c[a[k]]+=pulse; c[b[k]]+=pulse; hits++;
    }
    for (let i=0; i<size; i++) u[i]=Math.min(1,Math.max(0,c[i]-.2));
    for (let k=0; k<w.length; k++)
      w[k]=.99995*w[k]+.12*u[a[k]]*u[b[k]]*(1-w[k]);
  }
  return {w,hits};
}

export class Field {
  constructor(cfg, mode, trained, schedule = []) {
    const {n,seed}=cfg, size=n*n, {a,b}=lattice(n);
    this.cfg=cfg; this.mode=mode; this.rng=randomStream(seed ^ 0x9e3779b9);
    this.a=a; this.b=b; this.w=trained.w.slice();
    const vector=()=>new Float64Array(size);
    this.c=vector(); this.d=vector(); this.h=vector(); this.z=vector();
    this.s=vector(); this.u=vector(); this.row=vector();
    this.f=new Uint8Array(size); this.run=new Uint32Array(size);
    this.links=new Map(); this.history=[]; this.schedule=schedule; this.cursor=0;
    this.used=new Uint8Array(size); this.t=0; this.births=0;
    this.candidates=new Map(); this.hot=[];
    this.turns=1+(seed%3);
    if (mode==='shuffle') {
      const random=randomStream(seed ^ 0x7f4a7c15);
      this.permutation=Int32Array.from({length:size},(_,i)=>i);
      const p=this.permutation;
      for(let i=size-1;i>0;i--) {
        const j=Math.floor(random()*(i+1));
        [p[i],p[j]]=[p[j],p[i]];
      }
    }
  }

  rotate(i) {
    if (this.permutation) return this.permutation[i];
    const n=this.cfg.n;
    for (let k=0;k<this.turns;k++) i=(i%n)*n+(n-1-Math.floor(i/n));
    return i;
  }

  change(i,j,on) {
    const key=Math.min(i,j)*this.c.length+Math.max(i,j);
    if (on) {
      this.used[i]++; this.used[j]++; this.births++;
      this.links.set(key,{i,j,last:this.t,created:this.t});
    } else {
      this.used[i]--; this.used[j]--;
      this.links.delete(key);
    }
    if (this.mode==='grow') this.history.push([this.t,i,j,on]);
  }

  rewire() {
    const {n,cap,reach,ttl,repeats}=this.cfg, now=this.t;
    if (this.mode==='rotate' || this.mode==='shuffle') {
      while (this.cursor<this.schedule.length && this.schedule[this.cursor][0]===now) {
        const [,i,j,on]=this.schedule[this.cursor++];
        this.change(this.rotate(i),this.rotate(j),on);
      }
      return;
    }
    if (this.mode!=='grow') return;
    for (const e of this.links.values()) {
      if (this.f[e.i] && this.f[e.j]) e.last=now;
      if (now-e.last>=ttl) this.change(e.i,e.j,false);
    }
    // Count separated co-firing bouts, not the duration of one uninterrupted burst.
    const hot=this.hot, N=this.c.length;
    for (let p=0;p<hot.length;p++) {
      const i=hot[p];
      if (this.used[i]>=cap) continue;
      for (let q=p+1;q<hot.length && this.used[i]<cap;q++) {
        const j=hot[q];
        if (this.used[j]>=cap || (this.run[i]!==2 && this.run[j]!==2)) continue;
        if (j-i>reach*n) break;
        const dist=Math.abs(i%n-j%n)+Math.floor(j/n)-Math.floor(i/n);
        if (dist<2 || dist>reach) continue;
        const key=i*N+j;
        if (this.links.has(key)) continue;
        let item=this.candidates.get(key);
        if (!item || now-item.last>=ttl) {
          item={last:-100,count:0}; this.candidates.set(key,item);
        }
        if (now-item.last>=5) item.count++;
        item.last=now;
        if (item.count>=repeats) {
          this.change(i,j,true); this.candidates.delete(key);
        }
      }
    }
    if (now%128===0) for (const [k,x] of this.candidates)
      if (now-x.last>=ttl) this.candidates.delete(k);
  }

  step() {
    this.t++;
    const {a,b,c,d,h,f,w,u,s,z,row,run,hot,cfg}=this;
    const {n,inhibition,boot,strength,noise,gain}=cfg, N=c.length;
    u.set(c); s.fill(0);
    for (let k=0;k<w.length;k++) {
      const i=a[k],j=b[k],v=w[k],flux=(.10+.14*v)*(c[i]-c[j]);
      u[i]-=flux; u[j]+=flux;
      s[i]+=v*f[j]; s[j]+=v*f[i];
    }
    for (const {i,j} of this.links.values()) {
      s[i]+=strength*f[j]; s[j]+=strength*f[i];
    }
    let active=0;
    hot.length=0;
    for (let i=0;i<N;i++) {
      const hit=this.t<=boot && this.rng()<noise ? 1 : 0;
      // Optional clock perturbation only in the follow-up, after rewiring has stopped.
      if (!this.skipRandom || this.skipRandom()>=.05)
        c[i]=Math.max(0,Math.min(1.5,.9*u[i]+.25*s[i]+.35*d[i]-h[i]+hit));
      z[i]=Math.min(1,Math.max(0,c[i]-.2));
      f[i]=+(c[i]>=(cfg.readThreshold??.2)); active+=f[i];
      d[i]+=(f[i]-d[i])/64;
      run[i]=f[i]?run[i]+1:0;
      if (run[i]>=2) hot.push(i);
    }
    if (inhibition==='local') {
      // Each cell sees its own 3x3 neighbourhood, clipped at the physical boundary.
      for (let i=0;i<N;i++) row[i]=f[i]+(i%n?f[i-1]:0)+(i%n<n-1?f[i+1]:0);
      for (let i=0;i<N;i++) h[i]=.9*h[i]+gain*(row[i]+(i>=n?row[i-n]:0)+(i+n<N?row[i+n]:0));
    } else {
      const scale=inhibition==='global'?1:9/N;
      h.fill(.9*h[0]+gain*active*scale);
    }
    for (let k=0;k<w.length;k++)
      w[k]=.99995*w[k]+.12*z[a[k]]*z[b[k]]*(1-w[k]);
    this.rewire();
    return active;
  }
}

export const defaults={n:12,seed:47,train:1200,rate:.003,pulse:1,boot:500,noise:.01,
  gain:.02,inhibition:'local',cap:2,reach:5,repeats:3,ttl:400,strength:.3};
