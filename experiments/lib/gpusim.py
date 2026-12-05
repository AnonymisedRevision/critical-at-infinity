"""Fused-CUDA simulator of online SGD on a single neuron .

Model (exact):  W' = (1-eta*lam) W - (eta/b) sum_i (s(W.x_i) - y_i) s'(W.x_i) x_i,  x_i ~ N(0,I_d) fresh,
                y_i = phi(x_i) + vs*eps_i,  teacher phi depends on x only through x_1 (w* = e_1 direction).

d = 1 : scalar state.
d >= 2: EXACT distributional reduction to the 2-d state (u, v) = (W_1, |W_perp|): by rotation invariance of
        N(0, I_{d-1}) in the orthogonal complement of e_1, x_i = (x_i1, z_i e_perp + xi_i) with z_i ~ N(0,1) and
        xi_i ~ N(0, I_{d-2}) on the complement of span(e_1, e_perp). Then
        u' = c u - a sum g_i x_i1,  v' = sqrt( (c v - a sum g_i z_i)^2 + a^2 g^T G g ),  G = Xi Xi^T ~ Wishart_b(d-2),
        sampled by the Bartlett decomposition (exact).  This is validated against the full d-dimensional torch
        simulator in run_validate.py.
Random numbers: Philox4x32-10 (key = (chain, seed), counter = (step, call)), Box-Muller with 32-bit uniforms
(|N(0,1)| capped at 6.77, i.e. tail mass 1.3e-11 ignored).
Histogram of |W|: bins uniform in log10 with NPD bins per decade on [1e-4, 1e30], plus under/overflow bins,
kept separately for G=16 groups of chains (block-interleaved) and for the two halves of the run.
"""
import ctypes
import math
import time

import numpy as np
import torch

from cudart import compile_kernels

NPD = 40
LMIN, LMAX = -4.0, 30.0
NB = int(round((LMAX - LMIN) * NPD)) + 2  # + under/overflow
G = 16
BLOCK = 256

LAMBDA_SELU = 1.0507009873554805
ALPHA_SELU = 1.6732632423543772

# ----------------------------------------------------------------------------------------------- activations
# name -> dict(code for s and ds in terms of z (type real), a_minus, a_plus, cls)
ACT = {}


def _reg(name, s, ds, am, ap, cls, family):
    ACT[name] = dict(s=s, ds=ds, am=am, ap=ap, cls=cls, family=family)


_reg("relu", "(z>=R(0)?z:R(0))", "(z>=R(0)?R(1):R(0))", 0.0, 1.0, "critical", "relu")
_reg("gelu", "(z*R(0.5)*ERFC(-z*R(0.7071067811865476)))",
     "(R(0.5)*ERFC(-z*R(0.7071067811865476)) + z*R(0.3989422804014327)*EXP(R(-0.5)*z*z))", 0.0, 1.0, "critical", "relu")
_reg("silu", "(z*SIG(z))", "(SIG(z)*(R(1)+z*(R(1)-SIG(z))))", 0.0, 1.0, "critical", "relu")
_reg("softplus", "(FMAX(z,R(0))+LOG1P(EXP(-FABS(z))))", "SIG(z)", 0.0, 1.0, "critical", "relu")
_reg("elu", "(z>R(0)?z:EXPM1(z))", "(z>R(0)?R(1):EXP(z))", 0.0, 1.0, "critical", "relu")
_reg("mish", "(z*TANH(FMAX(z,R(0))+LOG1P(EXP(-FABS(z)))))",
     "(TANH(FMAX(z,R(0))+LOG1P(EXP(-FABS(z)))) + z*SIG(z)*(R(1)-TANH(FMAX(z,R(0))+LOG1P(EXP(-FABS(z))))*TANH(FMAX(z,R(0))+LOG1P(EXP(-FABS(z))))))",
     0.0, 1.0, "critical", "relu")
_reg("hardswish", "(z<=R(-3)?R(0):(z>=R(3)?z:z*(z+R(3))/R(6)))", "(z<R(-3)?R(0):(z>R(3)?R(1):(R(2)*z+R(3))/R(6)))",
     0.0, 1.0, "critical", "relu")
_reg("selu", f"(z>R(0)?R({LAMBDA_SELU})*z:R({LAMBDA_SELU * ALPHA_SELU})*EXPM1(z))",
     f"(z>R(0)?R({LAMBDA_SELU}):R({LAMBDA_SELU * ALPHA_SELU})*EXP(z))", 0.0, LAMBDA_SELU, "critical", "selu")
_reg("identity", "z", "R(1)", 1.0, 1.0, "critical", "linear")
_reg("abs", "FABS(z)", "(z>=R(0)?R(1):R(-1))", -1.0, 1.0, "critical", "linear")
_reg("tanh", "TANH(z)", "(R(1)-TANH(z)*TANH(z))", None, None, "sub", "sub")
_reg("sigmoid", "SIG(z)", "(SIG(z)*(R(1)-SIG(z)))", None, None, "sub", "sub")
_reg("softsign", "(z/(R(1)+FABS(z)))", "(R(1)/((R(1)+FABS(z))*(R(1)+FABS(z))))", None, None, "sub", "sub")
_reg("zabsz", "(z*FABS(z))", "(R(2)*FABS(z))", None, None, "super", "super")
_reg("sq", "(z*z)", "(R(2)*z)", None, None, "super", "super")
_reg("repu2", "(z>R(0)?z*z:R(0))", "(z>R(0)?R(2)*z:R(0))", None, None, "super", "super")


def leaky(al):
    nm = f"leaky{al:g}"
    if nm not in ACT:
        _reg(nm, f"(z>=R(0)?z:R({al!r})*z)", f"(z>=R(0)?R(1):R({al!r}))", float(al), 1.0, "critical",
             "leaky")
    return nm


def sp(rho):
    nm = f"sp{rho:g}"
    if nm not in ACT:
        cls = "sub" if rho < 1 else ("super" if rho > 1 else "critical")
        _reg(nm, f"((z>=R(0)?R(1):R(-1))*(POW(R(1)+FABS(z),R({rho!r}))-R(1)))",
             f"(R({rho!r})*POW(R(1)+FABS(z),R({rho - 1!r})))", None, None, cls, cls)
    return nm


def tempered(T):
    nm = f"temp{T:g}"
    if nm not in ACT:
        _reg(nm, f"(R({T!r})*TANH(z/R({T!r})))", f"(R(1)-TANH(z/R({T!r}))*TANH(z/R({T!r})))", None, None, "sub",
             "temp")
    return nm


for _a in (0.2, 0.5):
    leaky(_a)
for _r in (0.5, 0.6, 0.75, 0.9, 1.5):
    sp(_r)

# teachers: 0 = s(tnorm * x1) (default, tnorm=1); 1 = pure noise; 2 = sin(3x1)+0.5x1; 3 = tanh(x1)
TEACH = {"default": 0, "noise": 1, "misspec": 2, "tanh": 3}

# ----------------------------------------------------------------------------------------------- CUDA source
_PRE = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
#define NB %(NB)d
#define NPD %(NPD)d
#define LMIN %(LMIN)r
#define GRP %(G)d
#define BB %(B)d
#define DIM1 %(DIM1)d
#define TEACHER %(TEACH)d
#define MECH %(MECH)d
#if %(DBL)d
typedef double real;
#define R(x) ((double)(x))
#define EXP exp
#define EXPM1 expm1
#define LOG log
#define LOG1P log1p
#define TANH tanh
#define ERFC erfc
#define SQRT sqrt
#define POW pow
#define FABS fabs
#define FMAX fmax
#define SIN sin
#define LOG10 log10
#define ISFIN(x) isfinite(x)
#else
typedef float real;
#define R(x) ((float)(x))
#define EXP expf
#define EXPM1 expm1f
#define LOG logf
#define LOG1P log1pf
#define TANH tanhf
#define ERFC erfcf
#define SQRT sqrtf
#define POW powf
#define FABS fabsf
#define FMAX fmaxf
#define SIN sinf
#define LOG10 log10f
#define ISFIN(x) isfinite(x)
#endif
__device__ __forceinline__ real SIG(real z){ return R(1)/(R(1)+EXP(-z)); }
__device__ __forceinline__ real ACT_S(real z){ return %(S)s; }
__device__ __forceinline__ real ACT_D(real z){ return %(D)s; }

struct Rng { uint2 key; u32 c0, c1, j; float buf; int have; };
__device__ __forceinline__ uint4 philox(uint4 c, uint2 k){
  #pragma unroll
  for(int r=0;r<10;r++){
    u32 hi0=__umulhi(0xD2511F53u,c.x), lo0=0xD2511F53u*c.x;
    u32 hi1=__umulhi(0xCD9E8D57u,c.z), lo1=0xCD9E8D57u*c.z;
    c=make_uint4(hi1^c.y^k.x, lo1, hi0^c.w^k.y, lo0);
    k.x+=0x9E3779B9u; k.y+=0xBB67AE85u;
  }
  return c;
}
__device__ __forceinline__ void rng_init(Rng &g, u32 chain, u32 seed, u64 step){
  g.key=make_uint2(chain,seed); g.c0=(u32)step; g.c1=(u32)(step>>32); g.j=0; g.have=0;
}
__device__ __forceinline__ void rng_step(Rng &g){ g.c0++; if(g.c0==0) g.c1++; g.j=0; g.have=0; }
__device__ __forceinline__ uint4 rng_raw(Rng &g){ return philox(make_uint4(g.c0,g.c1,g.j++,0x5bd1e995u), g.key); }
__device__ __forceinline__ float bm(u32 a, u32 b, float &other){
  float u1 = (float)a*2.3283064365386963e-10f + 1.1641532182693481e-10f;
  float r = sqrtf(-2.0f*__logf(u1));
  float s, c; __sincosf(6.283185307179586f*((float)b*2.3283064365386963e-10f) - 3.141592653589793f, &s, &c);
  other = r*s; return r*c;
}
__device__ __forceinline__ float nrm(Rng &g){
  if(g.have){ g.have=0; return g.buf; }
  uint4 q = rng_raw(g); float o; float n = bm(q.x,q.y,o); g.buf=o; g.have=1; return n;
}
__device__ __forceinline__ float unif(Rng &g){
  uint4 q = rng_raw(g); return (float)q.x*2.3283064365386963e-10f + 1.1641532182693481e-10f;
}
// chi-square with k (>=1) degrees of freedom
__device__ real chi2(Rng &g, int k){
  if(k<=6){ real s=R(0); for(int i=0;i<k;i++){ real n=(real)nrm(g); s+=n*n; } return s; }
  float a = 0.5f*(float)k; float d=a-1.0f/3.0f, c=1.0f/sqrtf(9.0f*d);
  for(int it=0; it<64; it++){
    float x=nrm(g); float v=1.0f+c*x; if(v<=0.f) continue; v=v*v*v; float u=unif(g);
    if(logf(u) < 0.5f*x*x + d - d*v + d*logf(v)) return (real)(2.0f*d*v);
  }
  return (real)k;
}
__device__ __forceinline__ real teacher(real x1, real tpar){
#if TEACHER==0
  real z = tpar*x1; return ACT_S(z);
#elif TEACHER==1
  return R(0);
#elif TEACHER==2
  return SIN(R(3)*x1) + R(0.5)*x1;
#else
  return TANH(x1);
#endif
}
// one SGD step on (u,v); ndof = d-2 (ignored if DIM1)
__device__ __forceinline__ void sgd_step(Rng &g, real &u, real &v, real c, real a, real vs, real tpar, int ndof){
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
  real gs[BB]; real su=R(0), sv=R(0);
  #pragma unroll
  for(int i=0;i<BB;i++){
    real x=(real)nrm(g), zp=(real)nrm(g), e=(real)nrm(g);
    real z=u*x+v*zp; real y=teacher(x,tpar)+vs*e;
    real gi=(ACT_S(z)-y)*ACT_D(z); gs[i]=gi; su+=gi*x; sv+=gi*zp;
  }
  real r2=R(0);
  if(ndof>0){
    if(ndof>=BB){
      for(int j=0;j<BB;j++){
        real acc = SQRT(chi2(g, ndof-j))*gs[j];
        for(int i=j+1;i<BB;i++) acc += (real)nrm(g)*gs[i];
        r2 += acc*acc;
      }
    } else {
      for(int k=0;k<ndof;k++){ real acc=R(0); for(int i=0;i<BB;i++) acc += (real)nrm(g)*gs[i]; r2+=acc*acc; }
    }
  }
  u = c*u - a*su;
  real vp = c*v - a*sv;
  v = SQRT(vp*vp + a*a*r2);
#endif
}
__device__ __forceinline__ int binidx(real r){
  if(!(r==r) || !ISFIN(r)) return NB-1;
  if(r<=R(0)) return 0;
  float lb = (float)LOG10(r);
  int k = (int)floorf((lb - (float)LMIN)*(float)NPD) + 1;
  if(k<0) k=0; if(k>NB-1) k=NB-1;
  return k;
}
"""

_SIM = r"""
extern "C" __global__ void sim(real* U, real* V, u64* hist, int N, int K, u64 step0, int record, u32 seed,
                               real c, real a, real vs, real tpar, int ndof,
                               real recthr, float* rec, u32* reccnt, int reccap){
  __shared__ u32 sh[NB];
  for(int t=threadIdx.x;t<NB;t+=blockDim.x) sh[t]=0;
  __syncthreads();
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if(i<N){
    real u=U[i], v=V[i];
    Rng g; rng_init(g, (u32)i, seed, step0);
    for(int k=0;k<K;k++){
      rng_step(g);
#if MECH
      real r0 = SQRT(u*u+v*v);
#endif
      sgd_step(g,u,v,c,a,vs,tpar,ndof);
      real r = SQRT(u*u+v*v);
#if MECH
      if(r0>recthr){ u32 idx=atomicAdd(reccnt,1u); if(idx<(u32)reccap) rec[idx]=(float)(r/r0); }
#endif
      if(record) atomicAdd(&sh[binidx(r)],1u);
    }
    U[i]=u; V[i]=v;
  }
  __syncthreads();
  if(record){
    int grp = blockIdx.x %% GRP;
    for(int t=threadIdx.x;t<NB;t+=blockDim.x) if(sh[t]) atomicAdd(&hist[(u64)grp*NB+t],(u64)sh[t]);
  }
}
// first-passage times of levels 2^j (j=0..J-1), d=1 or reduced; tau initialised to -1
extern "C" __global__ void escape(real* U, real* V, int* nextlev, int* tau, int J, int N, int K, u64 step0, u32 seed,
                                  real c, real a, real vs, real tpar, int ndof){
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if(i>=N) return;
  int nl = nextlev[i]; if(nl>=J) return;
  real u=U[i], v=V[i];
  Rng g; rng_init(g,(u32)i,seed,step0);
  for(int k=0;k<K;k++){
    rng_step(g);
    sgd_step(g,u,v,c,a,vs,tpar,ndof);
    real r=SQRT(u*u+v*v);
    while(nl<J && r > (real)ldexp(1.0,nl)){ tau[(long long)i*J+nl]=(int)(step0+k+1); nl++; }
    if(nl>=J) break;
  }
  U[i]=u; V[i]=v; nextlev[i]=nl;
}
// supercritical explosion: record first step with |W|>thr or non-finite, keep simulating (double) until |W|>stopthr
// or non-finite, storing the last L values of log10|W| in a ring buffer.
#define RINGL 24
extern "C" __global__ void explode(real* U, real* V, int* tex, int* tstop, float* ring, int* ringpos,
                                   int N, int K, u64 step0, u32 seed, real c, real a, real vs, real tpar, int ndof,
                                   real thr, real stopthr){
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if(i>=N) return;
  if(tstop[i]>=0) return;
  real u=U[i], v=V[i];
  int te=tex[i], rp=ringpos[i];
  Rng g; rng_init(g,(u32)i,seed,step0);
  for(int k=0;k<K;k++){
    rng_step(g);
    sgd_step(g,u,v,c,a,vs,tpar,ndof);
    real r=SQRT(u*u+v*v);
    int fin = (r==r) && ISFIN(r);
    if(te<0 && (!fin || r>thr)) te=(int)(step0+k+1);
    if(fin && r>R(0)) { ring[(long long)i*RINGL + (rp%%RINGL)] = (float)LOG10(r); rp++; }
    if(!fin || r>stopthr){ tstop[i]=(int)(step0+k+1); break; }
  }
  U[i]=u; V[i]=v; tex[i]=te; ringpos[i]=rp;
}
"""


def nb_of(npd):
    return int(round((LMAX - LMIN) * npd)) + 2


def _source(act, b, d, teach, dbl=False, mech=False, npd=NPD):
    A = ACT[act]
    return (_PRE + _SIM) % dict(NB=nb_of(npd), NPD=npd, LMIN=LMIN, G=G, B=b, DIM1=int(d == 1), TEACH=TEACH[teach],
                                MECH=int(mech), DBL=int(dbl), S=A["s"], D=A["ds"])


def kernels(act, b, d, teach="default", dbl=False, mech=False, npd=NPD):
    return compile_kernels(_source(act, b, d, teach, dbl, mech, npd), ["sim", "escape", "explode"])


def bin_edges():
    """Left edges (in |W|) of bins 1..NB-2; bin k covers [10^(LMIN+(k-1)/NPD), 10^(LMIN+k/NPD))."""
    return 10.0 ** (LMIN + np.arange(NB - 1) / NPD)  # NB-1 edges: edge j is lower edge of bin j+1


def _rt(dbl):
    return (ctypes.c_double if dbl else ctypes.c_float), (torch.float64 if dbl else torch.float32)


def _init_state(N, d, seed, dt, w0=None):
    gen = torch.Generator(device="cuda").manual_seed(10_000 + seed)
    if w0 is not None:
        U = torch.full((N,), float(w0), device="cuda", dtype=dt)
        V = torch.zeros(N, device="cuda", dtype=dt)
        return U, V
    U = torch.randn(N, generator=gen, device="cuda", dtype=torch.float64)
    if d >= 2:
        V = torch.randn(N, d - 1, generator=gen, device="cuda", dtype=torch.float64).norm(dim=1)
    else:
        V = torch.zeros(N, device="cuda", dtype=torch.float64)
    return U.to(dt).contiguous(), V.to(dt).contiguous()


def _pad(N):
    m = BLOCK * G
    return ((N + m - 1) // m) * m


def run_hist(act, d=1, b=1, eta=1.0, lam=0.0, vs=0.5, teach="default", tnorm=1.0, N=2 ** 20, burn=5000,
             steps=100_000, seed=0, dbl=False, mech=False, mech_thr=1e3, mech_cap=2_000_000, target_ms=150,
             verbose=True, npd=NPD):
    """Stationary-histogram run. Returns dict with hist (2,G,NB) int64 (two halves of the sampling period)."""
    N = _pad(N)
    rt, dt = _rt(dbl)
    K_ = kernels(act, b, d, teach, dbl, mech, npd)["sim"]
    U, V = _init_state(N, d, seed, dt)
    hist = torch.zeros(2, G, nb_of(npd), dtype=torch.int64, device="cuda")
    rec = torch.zeros(mech_cap if mech else 1, dtype=torch.float32, device="cuda")
    cnt = torch.zeros(1, dtype=torch.int32, device="cuda")
    c, a = 1.0 - eta * lam, eta / b
    ndof = max(d - 2, 0)
    grid = N // BLOCK
    step = 0
    Kc = 20
    t0 = time.time()
    total = burn + steps
    half = burn + steps // 2
    while step < total:
        rec_on = step >= burn
        # do not cross burn / half boundaries inside a launch
        lim = total
        if step < burn:
            lim = burn
        elif step < half:
            lim = half
        k = int(min(Kc, lim - step))
        hptr = hist[1 if step >= half else 0].data_ptr()
        ts = time.time()
        K_(grid, BLOCK, [U, V, ("ptr", hptr), ctypes.c_int(N), ctypes.c_int(k), ctypes.c_ulonglong(step),
                         ctypes.c_int(int(rec_on)), ctypes.c_uint(seed), rt(c), rt(a), rt(vs), rt(tnorm),
                         ctypes.c_int(ndof), rt(mech_thr), rec, cnt, ctypes.c_int(mech_cap if mech else 0)])
        torch.cuda.synchronize()
        el = (time.time() - ts) * 1000
        step += k
        # adapt launch length (stay far below the 2 s WDDM watchdog)
        if el > 0:
            Kc = int(max(1, min(Kc * min(4.0, max(0.25, target_ms / el)), 200_000)))
    torch.cuda.synchronize()
    wall = time.time() - t0
    hn = hist.cpu().numpy()
    out = dict(act=act, d=d, b=b, eta=eta, lam=lam, vs=vs, teach=teach, tnorm=tnorm, N=N, burn=burn, steps=steps,
               seed=seed, dbl=dbl, chain_steps=float(N) * steps, wall=wall, hist=hn, npd=npd,
               rate=float(N) * total / wall)
    fin = torch.isfinite(U) & torch.isfinite(V)
    out["n_nonfinite_final"] = int((~fin).sum())
    if mech:
        n = int(min(int(cnt.item()), mech_cap))
        out["mech_ratios"] = rec[:n].cpu().numpy()
        out["mech_count"] = int(cnt.item())
    if verbose:
        print(f"  [{act} d={d} b={b} eta={eta:g} lam={lam:g} {teach}] N={N} steps={steps} "
              f"{out['chain_steps']:.2e} chain-steps in {wall:.1f}s ({out['rate']:.2e}/s)", flush=True)
    return out


def run_escape(act, J, d=1, b=1, eta=1.0, lam=0.0, vs=0.5, teach="default", tnorm=1.0, N=2 ** 18, cap=10_000_000,
               frac_stop=0.99, seed=0, target_ms=150, verbose=True):
    """First passage times of r_j = 2^j, j=0..J-1, from W_0 = 0. tau = -1 means censored at `steps_done`."""
    N = _pad(N)
    rt, dt = _rt(False)
    K_ = kernels(act, b, d, teach)["escape"]
    U, V = _init_state(N, d, seed, dt, w0=0.0)
    nl = torch.zeros(N, dtype=torch.int32, device="cuda")
    tau = torch.full((N, J), -1, dtype=torch.int32, device="cuda")
    c, a = 1.0 - eta * lam, eta / b
    grid = N // BLOCK
    step, Kc = 0, 100
    t0 = time.time()
    while step < cap:
        k = int(min(Kc, cap - step))
        ts = time.time()
        K_(grid, BLOCK, [U, V, nl, tau, ctypes.c_int(J), ctypes.c_int(N), ctypes.c_int(k), ctypes.c_ulonglong(step),
                         ctypes.c_uint(seed), rt(c), rt(a), rt(vs), rt(tnorm), ctypes.c_int(max(d - 2, 0))])
        torch.cuda.synchronize()
        el = (time.time() - ts) * 1000
        step += k
        if el > 0:
            Kc = int(max(1, min(Kc * min(4.0, max(0.25, target_ms / el)), 1_000_000)))
        done = float((nl >= J).float().mean())
        if done >= frac_stop:
            break
    wall = time.time() - t0
    if verbose:
        print(f"  [escape {act} eta={eta:g}] N={N} steps={step} wall={wall:.1f}s frac(all levels)={done:.4f}",
              flush=True)
    return dict(act=act, d=d, b=b, eta=eta, lam=lam, N=N, J=J, steps_done=step, wall=wall,
                tau=tau.cpu().numpy(), frac_all=done)


def run_explode(act, d=1, b=1, eta=1.0, lam=0.0, vs=0.5, teach="default", N=100_000, steps=20_000, thr=1e30,
                stopthr=1e250, seed=0, target_ms=150, verbose=True):
    N = _pad(N)
    rt, dt = _rt(True)
    K_ = kernels(act, b, d, teach, dbl=True)["explode"]
    U, V = _init_state(N, d, seed, dt)
    tex = torch.full((N,), -1, dtype=torch.int32, device="cuda")
    tstop = torch.full((N,), -1, dtype=torch.int32, device="cuda")
    ring = torch.full((N, 24), float("nan"), dtype=torch.float32, device="cuda")
    rp = torch.zeros(N, dtype=torch.int32, device="cuda")
    c, a = 1.0 - eta * lam, eta / b
    grid = N // BLOCK
    step, Kc = 0, 20
    t0 = time.time()
    while step < steps:
        k = int(min(Kc, steps - step))
        ts = time.time()
        K_(grid, BLOCK, [U, V, tex, tstop, ring, rp, ctypes.c_int(N), ctypes.c_int(k), ctypes.c_ulonglong(step),
                         ctypes.c_uint(seed), rt(c), rt(a), rt(vs), rt(1.0), ctypes.c_int(max(d - 2, 0)), rt(thr),
                         rt(stopthr)])
        torch.cuda.synchronize()
        el = (time.time() - ts) * 1000
        step += k
        if el > 0:
            Kc = int(max(1, min(Kc * min(4.0, max(0.25, target_ms / el)), 1_000_000)))
        if bool((tstop >= 0).all()):
            break
    wall = time.time() - t0
    if verbose:
        print(f"  [explode {act} eta={eta:g}] N={N} steps={step} wall={wall:.1f}s "
              f"frac exploded={float((tex >= 0).float().mean()):.4f}", flush=True)
    rfin = torch.sqrt(U * U + V * V)
    rfin[tstop >= 0] = float("inf")
    return dict(act=act, eta=eta, N=N, steps=steps, steps_done=step, tex=tex.cpu().numpy(), rfinal=rfin.cpu().numpy(),
                tstop=tstop.cpu().numpy(), ring=ring.cpu().numpy(), ringpos=rp.cpu().numpy(), wall=wall)
