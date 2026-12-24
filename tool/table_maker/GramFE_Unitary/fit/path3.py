"""Smooth the path in f so that it can be interpolated: alternate (low-order Chebyshev fit in f + polar) and a few damped LM steps."""
from path2 import *
from numpy.polynomial import chebyshev as Ch
from lmf import LM
def smooth(g,T,deg):
    x=g/1.-1; A=Ch.chebvander(x,deg); C=np.linalg.lstsq(A,T.reshape(len(g),-1),rcond=None)[0]; return (A@C).reshape(T.shape),C
if __name__=='__main__':
    z=np.load('path2.npz'); sel=slice(0,None,1); g,W,V=z['g'],z['W'],z['V']
    for d in (6,8,10,12,16): print(d,'rms misfit V',np.sqrt((abs(smooth(g,V,d)[0]-V)**2).sum((1,2)).mean()),'W',np.sqrt((abs(smooth(g,W,d)[0]-W)**2).sum((1,2)).mean()))
    print('node jumps V',' '.join(f'{np.linalg.norm(a-b):.3f}' for a,b in zip(V[1:],V[:-1])))
    print('2nd diff V',' '.join(f'{np.linalg.norm(a-2*b+c):.3f}' for a,b,c in zip(V[2:],V[1:-1],V[:-2])))
    k,v=grid(); w=v/tol(k,3e-6,6,1e-9,18)**2; w/=w.max(); g=g; W=W.copy(); V=V.copy(); t=time.time(); L=LM(k,w)
    def nint(g,T,f,n=8):
        i=int(np.clip(np.searchsorted(g,f)-n//2,0,len(g)-n)); x=g[i:i+n]; L=np.array([np.prod([(f-x[m])/(x[j]-x[m]) for m in range(n) if m!=j]) for j in range(n)]); return polar(np.tensordot(L,T[i:i+n],1))
    FT=(.003,.012,.03,.077,.123,.225,.377,.525,.777,1.013,1.337,1.763,1.974)
    def rep(lab):
        E=np.array([[e/f for e in err(mat(nint(g,W,f),nint(g,V,f)),f,(3,4,5,6,8,12))] for f in FT]); print(f'{lab} {time.time()-t:.0f}s misfit {np.sqrt((abs(smooth(g,V,8)[0]-V)**2).sum((1,2)).mean()):.1e}; max over f of err/f:',' '.join(f'{x:.0e}' for x in E.max(0)),'| median',' '.join(f'{x:.0e}' for x in np.median(E,0)),flush=True); return E
    rep('start')
    for it,(d,n) in enumerate([(6,8),(6,8),(7,6),(7,6),(8,5),(8,5),(8,5),(8,5),(8,5),(9,5),(9,5),(10,5)]):
        Ws,Vs=smooth(g,W,d)[0],smooth(g,V,d)[0]
        for i in range(1,len(g)): W[i],V[i],c=L(g[i],polar(Ws[i]),polar(Vs[i]),n); 
        for i in range(1,len(g)): W[i],V[i]=align(W[i],V[i],W[i-1])
        E=rep(f'pass {it} deg {d}'); np.savez('path3.npz',g=g,W=W,V=V)
    for f,e in zip(FT,E): print(f'{f:6.3f}',' '.join(f'{x:.0e}' for x in e))
