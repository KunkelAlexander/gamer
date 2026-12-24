"""Fit with a resolution-dependent target: tol(PPW) per step; weight = 1/tol^2, so smooth waves are fitted much harder."""
from fit3 import ws
from uni2 import *
import time,sys
def grid(edges=(0,2*np.pi/16,2*np.pi/8,2*np.pi/5.5,np.pi/2,2*np.pi/3.2,np.pi),n=(10,12,16,20,16,20)):
    K,W=[],[]
    for a,b,m in zip(edges[:-1],edges[1:],n):
        x,v=np.polynomial.legendre.leggauss(m); K.append(a+(b-a)*(x+1)/2); W.append(v*(b-a)/2)
    return np.concatenate(K),np.concatenate(W)
def tol(k,t4,p,tmin,p2):
    q=2*np.pi/k; r=np.where(q>=4,t4*(4/q)**p,t4*(4/q)**p2); return np.clip(r,tmin,1e4)
def multi(f,t4,p,tmin,p2,init,stages=4,it=80):
    k,v=grid(); W,V=init
    for s in np.linspace(1/stages,1,stages):          # tighten smooth-wave demand gradually
        w=v/tol(k,t4,p*s,tmin**s*t4**(1-s) if tmin<t4 else tmin,p2)**2; w/=w.max()/1e0
        W,V,c=lm(f,k,w,it=it,init=(W,V))
    return W,V
if __name__=='__main__':
    z=np.load('Sa_1.npz'); i0=(z['W'],z['V']); i1=fit(1,((np.pi/2,1.),(np.pi,1e-4)),it=200)
    print('per-step error at 3,3.5,4,4.5,5,6,8,12,24 PPW')
    for lab,a in (('p6',(3e-6,6,1e-9,18)),('p10',(3e-6,10,1e-10,18)),('p10b',(1e-5,12,1e-10,14)),('p14',(1e-5,14,1e-11,16)),('p20',(3e-5,20,1e-11,12))):
        for nm,i in (('Sa',i0),('new',i1)):
            t=time.time(); W,V=multi(1,*a,init=i); E=mat(W,V); e=err(E,1,(3,3.5,4,4.5,5,6,8,12,24)); print(f'{lab:5s}{nm:4s}',' '.join(f'{x:.0e}' for x in e),f'{time.time()-t:.0f}s',flush=True); np.savez(f'T_{lab}_{nm}.npz',W=W,V=V)
