"""1D Bloch analysis of GAMER's GramFE row update (tables read from the source header)."""
import re,sys,math,numpy as np
from mpmath import mp, mpf
mp.dps=40
PS2,G,ND=16,8,32; F=PS2+2*G; N=F+ND
def ext(path):
    s=open(path).read()
    # pick FLU_NXT==32 section: the block for PS2=16
    i=s.index('GramFE_Extend[2 * GRAMFE_FLU_NXT * FLU_NXT] = {'); j=s.index('};',i)
    v=[x.strip().rstrip('q') for x in s[i+len('GramFE_Extend[2 * GRAMFE_FLU_NXT * FLU_NXT] = {'):j].replace('\n',' ').split(',') if x.strip()]
    assert len(v)==2*N*F,(len(v),2*N*F)
    M=np.array([mpf(x) for x in v[0::2]],dtype=object).reshape(N,F)
    return M
def dft():
    w=[mp.expjpi(mpf(-2*k)/N) for k in range(N)]
    A=np.array([[w[(i*j)%N] for j in range(N)] for i in range(N)],dtype=object)
    return A
DFT=dft(); IDFT=np.array([[mp.conj(DFT[i,j])/N for j in range(N)] for i in range(N)],dtype=object)
_c={}
def spec(path):
    if path not in _c: _c[path]=DFT.dot(ext(path))
    return _c[path]
def evo(path,theta,filt,taylor=True):
    """theta=dt/(2 eta dh^2); phase = -(k dh)^2 theta ; returns PS2 x F complex128"""
    S=spec(path); d=[]
    for i in range(N):
        n=i if i<=N//2 else i-N
        x=abs(mpf(n))/(N//2); c=-(mp.pi*x)**2*mpf(theta)
        if taylor:
            C=sum((-1)**m*c**(2*m)/mp.factorial(2*m) for m in range(4)); s=sum((-1)**m*c**(2*m+1)/mp.factorial(2*m+1) for m in range(3))
        else: C,s=mp.cos(c),mp.sin(c)
        d.append(mp.mpc(C,s)*filt(x,mpf(theta)))
    D=np.array(d,dtype=object)[:,None]*S
    # interior index G..G+PS2-1
    E=IDFT[G:G+PS2].dot(D)
    return np.array([[complex(z) for z in r] for r in E])
L10=mp.log(10)
stockf=lambda x,t: mp.exp(-16*L10*x**100)
fftf  =lambda x,t: mp.exp(-32*L10*x**200)
k1f   =lambda x,t: mp.exp(-max(mpf('1.17e-4'),min(16*L10,mpf('10.5')*t**mpf('2.72')))*x**16-mpf('0.0089')*x**32)
def bloch(E,q):
    """PS2xPS2 one-step matrix for Bloch phase q per patch group"""
    B=E[:,G:G+PS2].copy(); e=np.exp(1j*q)
    B[:,PS2-G:]+=E[:,:G]/e; B[:,:G]+=E[:,G+PS2:]*e
    return B
def rho(E,nq=65):
    return max(np.abs(np.linalg.eigvals(bloch(E,q))).max() for q in np.linspace(0,2*np.pi,nq,endpoint=False))
def loss(E,ppw,nstep,nq=None):
    """relative mass loss of a plane wave with given PPW after nstep steps"""
    k=2*np.pi/ppw; q=k*PS2; B=bloch(E,q); v=np.exp(1j*k*np.arange(PS2)); m=(abs(v)**2).sum()
    for _ in range(nstep): v=B@v
    return 1-(abs(v)**2).sum()/m
TH=0.2*4/math.pi/2   # DT__FLUID=0.2
if __name__=='__main__':
    print('spectral radius -1 per step')
    for f in (1,1/2,1/4,1/8,1/16,1/32,1/64):
        r=[rho(evo(p,TH*f,g))-1 for p,g in (('stock.h',stockf),('k1.h',k1f),('k1.h',fftf),('stock.h',fftf))]
        print(f'dt/dt_cfl={f:<8.4f} stock/MATMUL {r[0]:+.2e}  K1/MATMUL {r[1]:+.2e}  K1 table+FFT filter {r[2]:+.2e}  stock/FFT {r[3]:+.2e}',flush=True)
    print('mass loss over the same physical time (64 CFL steps)')
    for ppw in (2.5,3,3.5,4,5,6,8):
        out=[]
        for f in (1,1/4,1/16):
            for p,g in (('stock.h',stockf),('k1.h',k1f)): out.append(loss(evo(p,TH*f,g),ppw,round(64/f)))
        print(f'ppw {ppw:<4}'+' | '.join(f'dt x{f}: stock {a:+.2e} K1 {b:+.2e}' for f,a,b in zip(('1','1/4','1/16'),out[0::2],out[1::2])),flush=True)
