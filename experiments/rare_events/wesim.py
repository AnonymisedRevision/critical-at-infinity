"""Weighted-ensemble (splitting/merging, Huber-Kim) steady-state sampler for the radial tail of online SGD, on the GPU.

Dynamics. Exactly the chain of experiments/lib/gpusim.py in its 2-d reduction (u, v) = (W_1, |W_perp|).  The only difference is how
the orthogonal noise is drawn: given g = (g_1..g_b), sum_i g_i xi_i ~ N(0, |g|^2 I_{d-2}), hence
|sum_i g_i xi_i|^2 = |g|^2 chi2_{d-2}; one chi-square replaces the Bartlett factor of gpusim.py (same law, faster).

Sampler. R_ independent replicates x B bins in log|W| x M walkers per bin.  Every tau steps the walkers found in a bin are
replaced by M equally weighted copies, chosen by systematic resampling with probabilities proportional to the weights; the
total weight of the bin is preserved.  E[number of copies of walker i] = M w_i / W_bin, therefore at every fixed time the
weighted ensemble is an unbiased sample of the law of the chain (Zhang, Jasnow, Zuckerman 2010), whatever the bins are.
Nothing about the tail (no tilting, no kappa) enters the sampler.  The stationary law is the time average after a burn-in.
The start is "cold": all the mass at |W| = u0, so that tail probabilities are approached from below.

Log-weights are float64 (one per bin, because the M walkers of a bin share the same weight).  Random numbers are Philox
counters and the resampling arithmetic is int64 fixed point, so the trajectories are bit-reproducible; only the summation
order of the output histogram (float64 atomics) can change the last digits.

One iteration = 3 kernels: we_move (tau SGD steps, bin index, histogram, rank inside the group "origin bin -> new bin"),
we_offs (weight of every new bin, cumulative offsets of the groups), we_copy (systematic resampling).
"""
import sys as _sys, pathlib as _pl
_R = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_R), str(_R / 'experiments' / 'lib')]
import ctypes
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import repo_paths as _rp

SRC = Path(__file__).resolve().parent
HERE = _rp.base(SRC)                       # results/ and logs/ of this experiment
EXP = _rp.base("gaussian")                 # stored Gaussian-input results (read only)

import numpy as np
import torch

import gpusim as gs
from cudart import compile_kernels

NPD = 40                      # fine histogram: bins per decade (same grid as experiments/lib/gpusim.py)
LMIN, LMAX = gs.LMIN, gs.LMAX
NBF = gs.nb_of(NPD)
BLOCK = 256

_STEP = r"""
#define MAPT @MAPT@
// SGD step on (u,v); same law as sgd_step of gpusim.py, the Bartlett factor replaced by |g|^2 chi2_{d-2}
__device__ __forceinline__ void sgd_fast(Rng &g, real &u, real &v, real c, real a, real vs, real tpar, int ndof){
#if DIM1
  real su=R(0);
  #pragma unroll
  for(int i=0;i<BB;i++){
    real x=(real)nrm(g), e=(real)nrm(g);
    real z=u*x; real y=teacher(x,tpar)+vs*e;
    su += (ACT_S(z)-y)*ACT_D(z)*x;
  }
  u = c*u - a*su;
#else
  real gg=R(0), su=R(0), sv=R(0);
  #pragma unroll
  for(int i=0;i<BB;i++){
    real x=(real)nrm(g), zp=(real)nrm(g), e=(real)nrm(g);
    real z=u*x+v*zp; real y=teacher(x,tpar)+vs*e;
    real gi=(ACT_S(z)-y)*ACT_D(z); gg+=gi*gi; su+=gi*x; sv+=gi*zp;
  }
  real r2 = ndof>0 ? gg*chi2(g,ndof) : R(0);
  u = c*u - a*su;
  real vp = c*v - a*sv;
  v = SQRT(vp*vp + a*a*r2);
#endif
}
struct Par { real c, a, vs, tpar, p1, p2, p3; int ndof; };
__device__ __forceinline__ void onestep(Rng &g, real &u, real &v, const Par &q){
#if MAPT==0
  sgd_fast(g,u,v,q.c,q.a,q.vs,q.tpar,q.ndof);
#elif MAPT==1
  // affine recursion X' = Y(1+X), Y = chi2_{p1}/chi2_{p2}, p1=2p, p2=2(p+q): stationary law BetaPrime(p,q), exact
  real y = chi2(g,(int)q.p1)/chi2(g,(int)q.p2); u = y*(R(1)+u);
#else
  // Metropolis walk on x=log r >= 0 with stationary density f(x) ~ exp(-p1 x + p2 exp(-x)), proposals N(0,p3^2)
  real x0 = LOG(u), x1 = x0 + q.p3*(real)nrm(g), un = (real)unif(g);
  if(x1>=R(0)){ real dl = -q.p1*(x1-x0) + q.p2*(EXP(-x1)-EXP(-x0)); if(LOG(un) < dl) u = EXP(x1); }
#endif
}
#define PARGS real c, real a, real vs, real tpar, int ndof, real p1, real p2, real p3
#define PSET Par q; q.c=c; q.a=a; q.vs=vs; q.tpar=tpar; q.ndof=ndof; q.p1=p1; q.p2=p2; q.p3=p3;
// plain simulation: advance every walker K steps
extern "C" __global__ void adv(real* U, real* V, int N, int K, u64 step0, u32 seed, PARGS){
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if(i>=N) return;
  PSET
  real u=U[i], v=V[i];
  Rng g; rng_init(g,(u32)i,seed,step0);
  for(int k=0;k<K;k++){ rng_step(g); onestep(g,u,v,q); }
  U[i]=u; V[i]=v;
}
// chain with the radius put back to `rad` after every step (angle keeps evolving): sums for the growth factor
// G(k) = E (r'/r)^k at frozen radius, its derivative in k, and the mean/variance of log(r'/r)
extern "C" __global__ void frozen(real* U, real* V, int N, int K, int warm, u64 step0, u32 seed, real rad, double k0,
                                  double* out, PARGS){
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if(i>=N) return;
  PSET
  real u=U[i], v=V[i];
  Rng g; rng_init(g,(u32)i,seed,step0);
  double s0=0, s1=0, m1=0, m2=0;
  for(int k=0;k<K;k++){
    rng_step(g); onestep(g,u,v,q);
    real r1 = SQRT(u*u+v*v), h = r1/rad;
    u /= h; v /= h;
    if(k>=warm){ double dl=(double)LOG(FMAX(h,R(1e-30))), e=exp(k0*dl); s0+=e; s1+=dl*e; m1+=dl; m2+=dl*dl; }
  }
  U[i]=u; V[i]=v;
  double* o = out + 4*(blockIdx.x % 16);
  atomicAdd(o,s0); atomicAdd(o+1,s1); atomicAdd(o+2,m1); atomicAdd(o+3,m2);
}
"""

_WE = r"""
#define MW @MW@
#define NBW @NBW@
#define NRB @NRB@
#define NA @NA@
#define NREP @NREP@
#define INV 0xFFFF
#define FPS 17179869184.0
#define DEAD (-1e300)
typedef unsigned short u16;
typedef long long i64;
// one block per (replicate, origin bin), one thread per walker
extern "C" __global__ void we_move(real* U, real* V, const double* lw, const float* edges, u16* key, u16* rk, int* cnt,
                                   double* H, int K, u64 step0, u32 seed, PARGS){
  __shared__ u16 sk[MW];
  int t=threadIdx.x, blk=blockIdx.x, rep=blk/NBW;
  i64 i=(i64)blk*MW+t;
  for(int k=t;k<NBW;k+=MW) cnt[(i64)blk*NBW+k]=0;
  int ky=INV;
  double l=lw[blk];
  if(l>DEAD){
    PSET
    real u=U[i], v=V[i];
    Rng g; rng_init(g,(u32)i,seed,step0);
    for(int k=0;k<K;k++){ rng_step(g); onestep(g,u,v,q); }
    U[i]=u; V[i]=v;
    float lr = logf((float)hypot((double)u,(double)v));
    int lo=0, hi=NRB-1;                       // number of edges <= lr
    while(lo<hi){ int m=(lo+hi)>>1; if(edges[m]<=lr) lo=m+1; else hi=m; }
    ky=lo;
#if NA>1
    // optional angular cells: a = u/r in [-1,1], mapped by sign(a) sqrt|a| (finer near a=0), NA equal cells
    { float rr=(float)hypot((double)u,(double)v), a = rr>0.f ? (float)u/rr : 0.f, bq = copysignf(sqrtf(fabsf(a)),a);
      int ab=(int)floorf((bq+1.0f)*0.5f*(float)NA); if(ab<0) ab=0; if(ab>NA-1) ab=NA-1; ky=lo*NA+ab; }
#endif
    int fb=(int)floorf((lr*0.4342944819032518f-(float)LMIN)*(float)NPD)+1;
    if(fb<0) fb=0; if(fb>NB-1) fb=NB-1;
    atomicAdd(&H[(i64)rep*NB+fb], exp(l));
  }
  sk[t]=(u16)ky;
  __syncthreads();
  int r=0, tot=0;
  if(ky!=INV) for(int s=0;s<MW;s++) if(sk[s]==ky){ tot++; if(s<t) r++; }
  key[i]=(u16)ky; rk[i]=(u16)r;
  if(ky!=INV && r==tot-1) cnt[(i64)blk*NBW+ky]=tot;
}
// one thread per (replicate, new bin)
extern "C" __global__ void we_offs(const double* lw, const int* cnt, i64* base, i64* qq, i64* Q, double* un, double* lwn,
                                   u64 iter, u32 seed){
  int idx=blockIdx.x*blockDim.x+threadIdx.x;
  if(idx>=NREP*NBW) return;
  int rep=idx/NBW, k=idx%%NBW;
  i64 r0=(i64)rep*NBW;
  double mx=-1e308;
  #pragma unroll 8
  for(int o=0;o<NBW;o++) if(cnt[(r0+o)*NBW+k]>0){ double l=lw[r0+o]; if(l>mx) mx=l; }
  i64 acc=0;
  if(mx>DEAD) for(int o=0;o<NBW;o++){
    i64 e=(r0+o)*NBW+k; int c=cnt[e];
    if(c>0){ i64 w=llrint(exp(lw[r0+o]-mx)*FPS); base[e]=acc; qq[e]=w; acc+=(i64)c*w; }
  }
  Q[idx]=acc;
  Rng g; rng_init(g,(u32)idx,seed^0x5A5A5A5Au,iter);
  uint4 z=rng_raw(g);
  un[idx]=((double)z.x+0.5)*2.3283064365386963e-10;
  lwn[idx]= acc>0 ? mx+log((double)acc/FPS)-log((double)MW) : -1e308;
}
extern "C" __global__ void we_copy(const real* U, const real* V, real* U2, real* V2, const u16* key, const u16* rk,
                                   const i64* base, const i64* qq, const i64* Q, const double* un){
  int blk=blockIdx.x; i64 i=(i64)blk*MW+threadIdx.x;
  int ky=key[i]; if(ky==INV) return;
  i64 e=(i64)blk*NBW+ky, w=qq[e], c0=base[e]+(i64)rk[i]*w, c1=c0+w;
  i64 d=(i64)(blk/NBW)*NBW+ky;
  double s=(double)MW/(double)Q[d], un_=un[d];
  int j0=(int)ceil((double)c0*s-un_), j1=(int)ceil((double)c1*s-un_);
  if(j0<0) j0=0; if(j1>MW || c1==Q[d]) j1=MW;
  real u=U[i], v=V[i];
  for(int j=j0;j<j1;j++){ U2[d*MW+j]=u; V2[d*MW+j]=v; }
}
"""


def _pre(act, b, d, teach, dbl):
    A = gs.ACT[act]
    return gs._PRE % dict(NB=NBF, NPD=NPD, LMIN=LMIN, G=gs.G, B=b, DIM1=int(d == 1), TEACH=gs.TEACH[teach], MECH=0,
                          DBL=int(dbl), S=A["s"], D=A["ds"])


class Chain:
    """The Markov chain (parameters + kernels).  mapt = 0: SGD; 1: exactly solvable affine recursion; 2: Metropolis."""

    def __init__(self, act="relu", d=1, b=1, eta=1.0, lam=0.0, vs=0.5, teach="default", tnorm=1.0, dbl=False, mapt=0,
                 p=(0.0, 0.0, 0.0)):
        self.src = _pre(act, b, d, teach, dbl) + _STEP.replace("@MAPT@", str(mapt))
        self.rt = ctypes.c_double if dbl else ctypes.c_float
        self.dt = torch.float64 if dbl else torch.float32
        rt = self.rt
        self.args = [rt(1.0 - eta * lam), rt(eta / b), rt(vs), rt(tnorm), ctypes.c_int(max(d - 2, 0))] + [rt(x) for x in p]
        self.info = dict(act=act, d=d, b=b, eta=eta, lam=lam, vs=vs, teach=teach, tnorm=tnorm, dbl=dbl, mapt=mapt,
                         p=list(p))

    def advance(self, U, V, K, step0, seed):
        k = compile_kernels(self.src, ["adv"])["adv"]
        N = U.numel()
        k((N + BLOCK - 1) // BLOCK, BLOCK, [U, V, ctypes.c_int(N), ctypes.c_int(K), ctypes.c_ulonglong(step0),
                                            ctypes.c_uint(seed)] + self.args)


def frozen_exponent(chain, rad, N=2 ** 17, K=2000, warm=50, seed=11):
    """Local exponent at frozen radius: root k of E (r'/r)^k = 1 for the full chain (labels and activation included) whose
    radius is reset to `rad` after every step.  Returns (k, se, E log(r'/r), var log(r'/r)).  Used only as a cross-check
    of the weighted ensemble: -dlog f/dlog r equals this exponent up to corrections from its change within one step."""
    fk = compile_kernels(chain.src, ["frozen"])["frozen"]
    U = torch.full((N,), float(rad), device="cuda", dtype=chain.dt)
    V = torch.zeros(N, device="cuda", dtype=chain.dt)
    st = [0]

    def ev(k, Kc):
        out = torch.zeros(64, dtype=torch.float64, device="cuda")
        fk((N + BLOCK - 1) // BLOCK, BLOCK, [U, V, ctypes.c_int(N), ctypes.c_int(Kc + warm), ctypes.c_int(warm),
                                             ctypes.c_ulonglong(st[0]), ctypes.c_uint(seed), chain.rt(rad),
                                             ctypes.c_double(k), out] + chain.args)
        st[0] += Kc + warm
        o = out.cpu().numpy().reshape(16, 4) / (N * Kc / 16)
        return o, math.log(o[:, 0].mean()), o[:, 1].mean() / o[:, 0].mean()

    k = 1.0
    while ev(k, 100)[1] <= 0:       # log G is convex with log G(0) = 0: go to the right of the root, then Newton
        k *= 1.5
        if k > 400:
            return float("nan"), float("nan"), float("nan"), float("nan")
    for _ in range(6):
        o, lg, dg = ev(k, 300)
        k -= lg / dg
    o, lg, dg = ev(k, K)
    se = float(np.std(o[:, 0], ddof=1) / 4 / abs(o[:, 1].mean()))
    m1, m2 = o[:, 2].mean(), o[:, 3].mean()
    return float(k - lg / dg), se, float(m1), float(m2 - m1 * m1)


def make_edges(segments):
    """segments: [(r0, r1, dlog), ...] -> increasing bin edges in log r (first log r0, last log r1)."""
    e = [math.log(segments[0][0])]
    for r0, r1, dl in segments:
        n = max(1, int(round((math.log(r1) - e[-1]) / dl)))
        e += list(np.linspace(e[-1], math.log(r1), n + 1)[1:])
    return np.array(e)


class Ensemble:
    def __init__(self, chain, edges, M, R_, seed, u0=1.0, na=1):
        assert M in (32, 64, 128, 256, 512, 1024)
        self.ch, self.M, self.R, self.B, self.na = chain, M, R_, len(edges) + 1, na
        self.NBW = self.B * na                      # cells per replicate = radius bins x angular cells
        assert self.NBW < 65535
        self.nb, self.N = self.R * self.NBW, self.R * self.NBW * M
        src = chain.src + _WE.replace("%%", "%").replace("@MW@", str(M)).replace("@NBW@", str(self.NBW)) \
            .replace("@NREP@", str(self.R)).replace("@NRB@", str(self.B)).replace("@NA@", str(na))
        K = compile_kernels(src, ["we_move", "we_offs", "we_copy"])
        self.k1, self.k2, self.k3 = K["we_move"], K["we_offs"], K["we_copy"]
        z = lambda n, t: torch.zeros(n, dtype=t, device="cuda")
        self.U = torch.full((self.N,), float(u0), device="cuda", dtype=chain.dt)
        self.V = z(self.N, chain.dt)
        self.U2, self.V2 = self.U.clone(), self.V.clone()
        self.lw = torch.full((self.nb,), -math.log(self.NBW * M), device="cuda", dtype=torch.float64)
        self.lwn = self.lw.clone()
        self.edges = torch.tensor(np.asarray(edges), dtype=torch.float32, device="cuda")
        self.key, self.rk = z(self.N, torch.int16), z(self.N, torch.int16)
        n2 = self.nb * self.NBW
        self.cnt, self.base, self.qq = z(n2, torch.int32), z(n2, torch.int64), z(n2, torch.int64)
        self.Q, self.un = z(self.nb, torch.int64), z(self.nb, torch.float64)
        self.H = z(self.R * NBF, torch.float64)
        self.seed, self.step, self.iter = seed, 0, 0

    def iterate(self, n, tau):
        ui, ul, ci = ctypes.c_uint, ctypes.c_ulonglong, ctypes.c_int
        for _ in range(n):
            self.k1(self.nb, self.M, [self.U, self.V, self.lw, self.edges, self.key, self.rk, self.cnt, self.H, ci(tau),
                                      ul(self.step), ui(self.seed)] + self.ch.args)
            self.k2((self.nb + 63) // 64, 64, [self.lw, self.cnt, self.base, self.qq, self.Q, self.un, self.lwn,
                                               ul(self.iter), ui(self.seed)])
            self.k3(self.nb, self.M, [self.U, self.V, self.U2, self.V2, self.key, self.rk, self.base, self.qq, self.Q,
                                      self.un])
            self.U, self.U2 = self.U2, self.U
            self.V, self.V2 = self.V2, self.V
            self.lw, self.lwn = self.lwn, self.lw
            self.step += tau
            self.iter += 1
            if self.iter % 64 == 0:
                torch.cuda.synchronize()

    def flush(self, n):
        h = (self.H.view(self.R, NBF) / n).cpu().numpy()
        self.H.zero_()
        return h


def run_we(chain, edges, M=128, R_=8, tau=4, burn=20_000, steps=50_000, nblk=10, seed=0, u0=1.0, label="",
           max_sec=1100.0, verbose=True, na=1):
    """Returns dict with H (R_, nblocks, NBF): block-averaged weighted histograms on the fine grid; blocks have equal
    length, the first nburn blocks are the burn-in."""
    ens = Ensemble(chain, edges, M, R_, seed, u0=u0, na=na)
    it = max(1, int(round(steps / nblk / tau)))     # resampling periods per block
    nburn = int(math.ceil(burn / (it * tau)))
    tot = nburn + nblk
    Hs, t0 = [], time.time()
    complete = True
    for ib in range(tot):
        ens.iterate(it, tau)
        Hs.append(ens.flush(it))
        if verbose and ((ib + 1) % max(1, tot // 5) == 0 or ib == 0):
            print(f"    {label} block {ib + 1}/{tot} {time.time() - t0:.0f}s", flush=True)
        if time.time() - t0 > max_sec:
            print(f"    {label} TIME LIMIT after block {ib + 1}/{tot}", flush=True)
            complete = False
            break
    H = np.stack(Hs, 1)
    return dict(H=H, nburn=min(nburn, H.shape[1] - 1), blk_steps=it * tau, wall=time.time() - t0, N=ens.N, B=ens.B, na=na, M=M,
                R=R_, tau=tau, edges=np.asarray(edges), chain_steps=float(ens.N) * it * tau * H.shape[1],
                complete=complete, seed=seed)
