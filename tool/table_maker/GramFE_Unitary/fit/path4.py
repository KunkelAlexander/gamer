"""Table 0..3x with capped rotation above ~1.4x: continue path3, then smooth in f."""
from path3 import smooth; from path2 import align,polar; from capfit import *; import time,sys
k,v=grid(); z=np.load('path3.npz'); g0=z['g']; g=np.round(np.arange(0,3.0001,.05),10); n0=len(g0)
def LMf(f):
    s=np.clip((f-1.2)/.6,0,1); s=s*s*(3-2*s); t=np.minimum(tol(k,3e-6,6,1e-9,18),10**(-3*s)) if s>0 else tol(k,3e-6,6,1e-9,18)
    w=v/t**2; w/=w.max(); return LMc(k,w,1.88,16) if s>0 else LM(k,w)
S=[LMf(f) for f in g]; W=np.zeros((len(g),16,16),complex); V=W.copy(); i1=int(round(1.2/.05)); W[:i1+1],V[:i1+1]=z['W'][:i1+1],z['V'][:i1+1]; t=time.time()
for i in range(i1+1,len(g)):
    a,b=polar(2*W[i-1]-W[i-2]),polar(2*V[i-1]-V[i-2]); W[i],V[i],c=S[i](g[i],a,b,12); W[i],V[i]=align(W[i],V[i],W[i-1])
print(f'continued {time.time()-t:.0f}s',flush=True)
def nint(T,f,n=8):
    i=int(np.clip(np.searchsorted(g,f)-n//2,0,len(g)-n)); x=g[i:i+n]; L=np.array([np.prod([(f-x[m])/(x[j]-x[m]) for m in range(n) if m!=j]) for j in range(n)]); return polar(np.tensordot(L,T[i:i+n],1))
FT=(.077,.377,.777,1.013,1.237,1.337,1.463,1.575,1.677,1.763,1.974,2.225,2.525,2.777,2.975)
for it,(d,n) in enumerate([(10,8),(12,6),(12,6),(12,5),(14,5),(14,5)]):
    Ws,Vs=smooth(g/1.5,W,d)[0],smooth(g/1.5,V,d)[0]
    for i in range(1,len(g)): W[i],V[i],c=S[i](g[i],polar(Ws[i]),polar(Vs[i]),n)
    for i in range(1,len(g)): W[i],V[i]=align(W[i],V[i],W[i-1])
    np.savez('path4.npz',g=g,W=W,V=V); print(f'pass {it} {time.time()-t:.0f}s',flush=True)
    if it in (2,5):
        for f in FT: E=mat(nint(W,f),nint(V,f)); print(f'{f:6.3f}',' '.join(f'{e/f:.0e}' for e in err(E,f,(3,4,5,6,8,12))),'spread %.2f'%phases(E)[0],flush=True)
np.concatenate([np.array([len(g),8,TH]),g]).astype('f8').tofile('gramfe_unitary_cap.tab')
with open('gramfe_unitary_cap.tab','ab') as F: F.write(W.astype('c16').tobytes()); F.write(V.astype('c16').tobytes())
