from lmf import *; from fit4 import grid,tol; from mktab import at; from lib import glob
def sat(k,f,cap=1.88,p=16): u=k**2*TH*f; return u/(1+(u/cap)**p)**(1/p)
class LMc(LM):
    def __init__(s,kn,wn,cap,p): super().__init__(kn,wn); s.cap,s.p=cap,p
    def __call__(s,f,W,V,it,**a):
        # reuse LM with a modified target: temporarily change k so that k^2 TH f = capped phase
        k=s.k; s.k=np.sign(k)*np.sqrt(sat(k,f,s.cap,s.p)/(TH*f)); r=super().__call__(f,W,V,it,**a); s.k=k; return r
def phases(E,N=64):
    a=-np.angle(np.linalg.eigvals(glob(E,N))); a=np.sort(a); g=np.diff(np.r_[a,a[0]+2*np.pi]); i=g.argmax(); lo=a[(i+1)%len(a)]; return 2*np.pi-g[i],lo   # spread of eigenphases on the circle
if __name__=='__main__':
    print('today table: spread of eigenphases'); 
    for f in (1.,1.5,2.): print(f,'%.2f from %.2f'%phases(mat(*at(f))),'ideal %.2f'%(np.pi**2*TH*f))
    k,v=grid()
    for f in (2.,3.):
        for tail in (1e-3,1e-2,5e-2,.2):
            t=np.minimum(tol(k,3e-6,6,1e-9,18),tail); w=v/t**2; w/=w.max(); L=LMc(k,w,1.88,16); W,V=at(min(f,2.)); 
            W,V,c=L(f,W,V,150,tol=1e-6); E=mat(W,V); print(f'f {f} tail {tail}: spread %.2f from %.2f'%phases(E),'err/f 3,3.5,4,5,6,8,12:',' '.join(f'{e/f:.0e}' for e in err(E,f,(3,3.5,4,5,6,8,12))),flush=True); np.savez(f'cap_{f}_{tail}.npz',W=W,V=V)
