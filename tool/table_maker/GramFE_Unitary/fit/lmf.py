"""fast LM (same problem as uni2.lm)"""
import numpy as np,time
from uni import *
from scipy.linalg import expm,cho_factor,cho_solve
iu=np.array([(a,b) for a in range(16) for b in range(a+1,16)]); A_,B_=iu.T; D_=np.arange(16)
def gens(E): # E[a,b] : derivative along the elementary matrix e_ab ; returns rows for Hermitian generators (times i)
    return np.concatenate([1j*E[D_,D_],1j*(E[A_,B_]+E[B_,A_]),E[B_,A_]-E[A_,B_]])
def herm(d):
    H=np.zeros((16,16),complex); H[D_,D_]=d[:16]; H[A_,B_]=d[16:136]+1j*d[136:]; H[B_,A_]=d[16:136]-1j*d[136:]; return H
class LM:
    def __init__(s,kn,wn):
        s.k=np.concatenate([kn,-kn]); s.sw=np.sqrt(np.concatenate([wn,wn])); s.X=np.exp(1j*np.outer(np.arange(-8,24),s.k)); s.x=np.exp(1j*np.outer(np.arange(16),s.k))
    def __call__(s,f,W,V,it,mu=1e-6,tol=1e-7):
        T=s.x*np.exp(-1j*s.k**2*TH*f); XL,XR=s.X[:16],s.X[16:]; sw=s.sw
        res=lambda W,V:(V@np.vstack([W[8:]@XL,W[:8]@XR])-T)*sw
        r=res(W,V); c=(abs(r)**2).sum()
        for i in range(it):
            WL,WR=W@XL*sw,W@XR*sw; Y=np.vstack([WL[8:],WR[:8]])
            E1=V.T[:,None,:,None]*Y[None,:,None,:]                       # dV = V e_ab
            c1=np.zeros((16,16),complex); c1[8:]=V.T[:8]; c1[:8]=V.T[8:]  # row a of W feeds column (a-8 | a+8) of V
            E2=c1[:,None,:,None]*np.concatenate([np.broadcast_to(WR,(8,)+WR.shape),np.broadcast_to(WL,(8,)+WL.shape)])[:,:,None,:]
            J=np.concatenate([gens(E1),gens(E2)]).reshape(512,-1); J=np.hstack([J.real,J.imag]); g=J@np.concatenate([r.real.ravel(),r.imag.ravel()]); A=J@J.T; ok=False; dg=np.diag(A)+1e-14*np.trace(A)
            for _ in range(12):
                try: d=-cho_solve(cho_factor(A+mu*np.diag(dg)),g)
                except Exception: mu*=10; continue
                Vn=polar(V@expm(1j*herm(d[:256]))); Wn=polar(expm(1j*herm(d[256:]))@W); rn=res(Wn,Vn); cn=(abs(rn)**2).sum()
                if cn<c: ok=True; break
                mu*=5
            if not ok: break
            done=(c-cn)<tol*c; W,V,r,c=Wn,Vn,rn,cn; mu=max(mu/5,1e-13)
            if done: break
        return W,V,c
if __name__=='__main__':
    from fit4 import grid,tol; from uni2 import lm
    k,v=grid(); w=v/tol(k,3e-6,6,1e-9,18)**2; w/=w.max(); z=np.load('path2.npz'); a=z['W'][5],z['V'][5]
    t=time.time(); o=lm(.27,k,w,it=5,init=a,mu=1e-6); print(o[2],time.time()-t); L=LM(k,w); t=time.time(); o=L(.27,*a,5); print(o[2],time.time()-t)
