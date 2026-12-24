from uni2 import *
import time
def ws(edges):
    K,Wt=[],[]; lo=0
    for kc,w,n in edges:
        x,v=np.polynomial.legendre.leggauss(n); K.append(lo+(kc-lo)*(x+1)/2); Wt.append(v*(kc-lo)/2*w); lo=kc
    return np.concatenate(K),np.concatenate(Wt)
P4=np.pi/2
if __name__=='__main__':
  for lab,ed in (('a',((P4,1,40),(2*np.pi/3.2,1e-3,16),(np.pi,1e-7,20))),('b',((P4,1,40),(2*np.pi/3,1e-2,16),(2*np.pi/2.5,1e-4,12),(np.pi,1e-6,16))),('c',((2*np.pi/3,1,48),(np.pi,1e-4,20)))):
      for f in (1,2):
          t=time.time(); W,V,c=lm(f,*ws(ed),it=140,init=fit(f,((P4,1.),(np.pi,1e-4)),it=200)); E=mat(W,V); np.savez(f'S{lab}_{f}.npz',W=W,V=V)
          print(lab,f'{f}x err @2.2,2.5,3,3.5,4,5,6,8,12:',' '.join(f'{e:.0e}' for e in err(E,f,(2.2,2.5,3,3.5,4,5,6,8,12))),f'{time.time()-t:.0f}s',flush=True)
