"""Table of the conserving propagator for step sizes f = dt/dt_CFL(0.2) in [0,2]: nodes every 0.05, gauge-aligned, cubic interpolation + re-orthogonalisation"""
from fit4 import *
def align(W,V,W0):
    """W -> diag(Qu,Ql) W, V -> V diag(Ql^+,Qu^+) leaves the update unchanged; pick the gauge closest to the previous node"""
    Ql=polar(W0[8:]@W[8:].conj().T); Qu=polar(W0[:8]@W[:8].conj().T); W=np.vstack([Qu@W[:8],Ql@W[8:]]); V=np.hstack([V[:,:8]@Ql.conj().T,V[:,8:]@Qu.conj().T]); return W,V
def build(g,it=60):
    k,v=grid(); w=v/tol(k,3e-6,6,1e-9,18)**2; w/=w.max(); T=[(np.eye(16,dtype=complex),)*2]; C=[0]
    for f in g[1:]:
        i=T[-1]
        if len(T)>2: i=tuple(polar(2*a-b) for a,b in zip(T[-1],T[-2]))
        W,V,c=lm(f,k,w,it=it,init=i); W,V=align(W,V,T[-1][0]); T.append((W,V)); C.append(c)
        if len(T)%5==1: print(f'  node {f:.2f}  node-to-node change {np.linalg.norm(W-T[-2][0]):.2f} {np.linalg.norm(V-T[-2][1]):.2f}',' '.join(f'{e:.0e}' for e in err(mat(W,V),f,(3,4,5,6,8,12))),flush=True)
    return np.array([t[0] for t in T]),np.array([t[1] for t in T])
def interp(g,Wt,Vt,f):
    i=int(np.clip(np.searchsorted(g,f)-2,0,len(g)-4)); x=g[i:i+4]; L=np.array([np.prod([(f-x[m])/(x[j]-x[m]) for m in range(4) if m!=j]) for j in range(4)])
    return polar(np.tensordot(L,Wt[i:i+4],1)),polar(np.tensordot(L,Vt[i:i+4],1))
if __name__=='__main__':
    t=time.time(); g=np.linspace(0,2,41); Wt,Vt=build(g); np.savez('path2.npz',g=g,W=Wt,V=Vt); print(f'{time.time()-t:.0f}s')
    print('interpolated: error / f at 3,4,5,6,8,12 PPW'); 
    for f in (.003,.0125,.03,.07,.123,.25,.377,.52,.777,1.,1.013,1.337,1.76,1.99): W,V=interp(g,Wt,Vt,f); print(f'{f:6.3f}',' '.join(f'{e/f:.0e}' for e in err(mat(W,V),f,(3,4,5,6,8,12))),flush=True)
