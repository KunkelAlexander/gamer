"""Exactly norm-preserving local propagator with 8 ghost cells: B = (+)V on [0,16) * (+)W on [-8,8).  V,W 16x16 unitary.
Fitted to exp(-i (k dh)^2 theta) for |k dh|<=kc by alternating Procrustes (closed form)."""
import numpy as np
from gram import TH
def polar(M):
    u,s,v=np.linalg.svd(M); return u@v
def modes(kcs,wts,n=240):
    K,Wt=[],[]
    lo=0
    x,w=np.polynomial.legendre.leggauss(n)
    for kc,wt in zip(kcs,wts):
        k=lo+(kc-lo)*(x+1)/2; ww=w*(kc-lo)/2*wt; K+= [k,-k]; Wt+=[ww,ww]; lo=kc
    return np.concatenate(K),np.concatenate(Wt)
def fit(f,bands=((np.pi/2,1.),(np.pi*.75,1e-4),(np.pi,1e-8)),it=3000,init=None,P=16,seed=0,layers=2):
    k,w=modes([b[0] for b in bands],[b[1] for b in bands]); th=TH*f; sw=np.sqrt(w)
    x=np.arange(-8,24); X=np.exp(1j*np.outer(x,k))*sw          # input on [-8,24)
    T=np.exp(1j*np.outer(np.arange(16),k)-1j*k**2*th)*sw        # target on [0,16)
    XL,XR=X[:16],X[16:]
    W,V=init if init else (np.eye(16,dtype=complex),np.eye(16,dtype=complex))
    def E(W,V):
        Y=np.vstack([(W@XL)[8:],(W@XR)[:8]]); return Y
    for i in range(it):
        Y=E(W,V); V=polar(T@Y.conj().T)
        R=V.conj().T@T             # want: lower half of W XL = R[:8], upper half of W XR = R[8:]
        # majorise: min |P_lo W XL - R0|^2 + |P_up W XR - R1|^2 over unitary W  (rows split => direct Procrustes on rows, coupled by unitarity)
        A=np.zeros((16,16),complex); A[8:]=R[:8]@XL.conj().T; A[:8]=R[8:]@XR.conj().T
        # minorise-maximise step handles the quadratic term |P W X|^2 (not constant)
        GL,GR=XL@XL.conj().T,XR@XR.conj().T; L=max(np.linalg.eigvalsh(GL)[-1],np.linalg.eigvalsh(GR)[-1])
        for _ in range(3):
            Q=np.empty_like(W); Q[8:]=W[8:]@GL; Q[:8]=W[:8]@GR; W=polar(A-Q+L*W)
    return W,V
def mat(W,V):
    M=np.zeros((16,32),complex); M[:8,0:16]=W[8:]; M[8:,16:32]=W[:8]; return V@M
def err(E,f,ppws=(4,4.3,5,6,8,12)):
    r=[]
    for p in ppws:
        k=2*np.pi/p; r.append(np.sqrt((abs(E@np.exp(1j*k*np.arange(-8,24))-np.exp(1j*k*np.arange(16)-1j*k*k*TH*f))**2).mean()))
    return r
if __name__=='__main__':
    from lib import tab,glob
    for f in (1,2,3,4):
        for nm in ('stock','K1'): print(f'{f}x {nm:6s} err/step @4,4.3,5,6,8,12:',' '.join(f'{e:.0e}' for e in err(tab(nm,f),f)))
        for lab,b in (('band4',((np.pi/2,1.),(np.pi,1e-8))),('band5',((2*np.pi/5,1.),(np.pi/2,1e-3),(np.pi,1e-8))),('band6',((2*np.pi/6,1.),(np.pi/2,1e-4),(np.pi,1e-8)))):
            W,V=fit(f,b); E=mat(W,V); B=glob(E,64); print(f'{f}x unitary {lab}: ',' '.join(f'{e:.0e}' for e in err(E,f)),f' |B+B-1| {abs(B.conj().T@B-np.eye(64)).max():.0e}',flush=True)
