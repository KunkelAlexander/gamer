"""Levenberg-Marquardt refinement of the unitary propagator (generators of V and W)."""
from uni import *
from scipy.linalg import expm
def basis():
    B=[]
    for a in range(16):
        for b in range(a,16):
            H=np.zeros((16,16),complex)
            if a==b: H[a,a]=1; B.append(H)
            else:
                H[a,b]=H[b,a]=1; B.append(H.copy()); H[a,b]=1j; H[b,a]=-1j; B.append(H.copy())
    return np.array(B)
HB=basis()
def lm(f,kn,wn,it=60,init=None,mu=1e-3,verbose=False):
    """kn: sample k>0 ; wn: weight on the squared error at k (both signs used)"""
    k=np.concatenate([kn,-kn]); sw=np.sqrt(np.concatenate([wn,wn])); th=TH*f
    X=np.exp(1j*np.outer(np.arange(-8,24),k)); T=np.exp(1j*np.outer(np.arange(16),k)-1j*k**2*th)
    XL,XR=X[:16],X[16:]; W,V=init if init else (np.eye(16,dtype=complex),)*2
    def res(W,V): return ((V@np.vstack([(W@XL)[8:],(W@XR)[:8]])-T)*sw)
    r=res(W,V); c=(abs(r)**2).sum()
    for i in range(it):
        WL,WR=W@XL,W@XR; Y=np.vstack([WL[8:],WR[:8]])
        # V -> V exp(iH): dr = iV H Y ; W -> exp(iH) W : dr = i V P H W X
        HY=np.einsum('nab,bk->nak',HB,Y); J1=1j*np.einsum('ab,nbk->nak',V,HY)*sw
        a=np.einsum('nab,bk->nak',HB[:,8:],WL); b=np.einsum('nab,bk->nak',HB[:,:8],WR)
        J2=1j*np.einsum('ab,nbk->nak',V,np.concatenate([a,b],1))*sw
        J=np.concatenate([J1,J2]).reshape(512,-1); J=np.hstack([J.real,J.imag]); g=np.concatenate([r.real.ravel(),r.imag.ravel()])
        A=J@J.T; gr=J@g; ok=False
        for _ in range(12):
            d=-np.linalg.solve(A+mu*np.diag(np.diag(A)+1e-14*np.trace(A)),gr)
            Vn=polar(V@expm(1j*np.tensordot(d[:256],HB,1))); Wn=polar(expm(1j*np.tensordot(d[256:],HB,1))@W)
            rn=res(Wn,Vn); cn=(abs(rn)**2).sum()
            if cn<c: ok=True; break
            mu*=4
        if not ok: break
        done=(c-cn)<1e-7*c; W,V,r,c=Wn,Vn,rn,cn; mu=max(mu/5,1e-14)
        if done and i>15: break
    return W,V,c
def wset(kc,soft,n=40,tail=1e-10):
    x,w=np.polynomial.legendre.leggauss(n); kk=kc*(x+1)/2; ww=w*kc/2
    y,v=np.polynomial.legendre.leggauss(24); k2=kc+(np.pi-kc)*(y+1)/2; w2=v*(np.pi-kc)/2*np.maximum(tail,soft*np.exp(-((k2-kc)/.15)**2))
    return np.concatenate([kk,k2]),np.concatenate([ww,w2])
if __name__=='__main__':
    import time
    for f in (1,2,3,4):
        for ppw in (4,4.5,5,6,8):
            t=time.time(); best=None
            for init in (None,fit(f,((2*np.pi/ppw,1.),(np.pi,1e-8)),it=300)):
                kn,wn=wset(2*np.pi/ppw,1e-6); W,V,c=lm(f,kn,wn,it=80,init=init)
                if best is None or c<best[2]: best=(W,V,c)
            W,V,c=best; E=mat(W,V); print(f'{f}x band to {ppw} PPW: cost {c:.1e} err @4,4.3,5,6,8,12:',' '.join(f'{e:.0e}' for e in err(E,f)),f'{time.time()-t:.0f}s',flush=True)
            np.savez(f'U_{f}_{ppw}.npz',W=W,V=V)
