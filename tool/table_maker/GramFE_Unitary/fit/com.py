import numpy as np,scipy.fft as sf
tp=2*np.pi; eta=50.
class SP:
    def __init__(s,N,G):
        s.N,s.G=N,G; k=tp*sf.fftfreq(N,1/N); s.k=k; s.K2=k[:,None,None]**2+k[None,:,None]**2+k[None,None,:]**2
        s.iK=np.where(s.K2>0,-1/np.where(s.K2>0,s.K2,1),0); s.dtc=.2*4/np.pi*eta/N**2
        a=abs(k); s.km=np.maximum(np.maximum(a[:,None,None],a[None,:,None]),a[None,None,:])/N
    def phi(s,p): return sf.ifftn(4*np.pi*s.G*s.iK*sf.fftn(abs(p)**2)).real
    def run(s,p,dt,n,snap=None):
        F=s.phi(p); D=np.exp(-.5j*s.K2*dt/eta); out=[]
        for i in range(n):
            p=np.exp(-.5j*eta*dt*F)*p; p=sf.ifftn(D*sf.fftn(p)); F=s.phi(p); p=np.exp(-.5j*eta*dt*F)*p
            if snap and (i+1)%snap==0: out.append(p.copy())
        return p,out
    def diag(s,p):
        h=abs(sf.fftn(p))**2/p.size; M=(abs(p)**2).sum(); K=(h*s.K2).sum()/(2*eta**2); W=.5*(abs(p)**2*s.phi(p)).sum()
        return M,K,W,h[s.km>tp/3].sum()/M,h[s.km>tp/4].sum()/M,(abs(p)**2).max()
def ic(N):
    x=(np.arange(N)+.5)/N; Z,Y,X=np.meshgrid(x,x,x,indexing='ij'); p=np.full((N,)*3,.3+0j)
    for c,w,v,a in [((.35,.5,.5),.09,(2,0,0),2.),((.65,.45,.55),.09,(-2,1,0),1.8),((.5,.7,.42),.08,(0,-2,1),1.7),((.45,.3,.62),.09,(1,1,-1),1.7),((.5,.5,.5),.09,(0,0,1),2.)]:
        d=[(A-q+.5)%1-.5 for A,q in zip((X,Y,Z),c)]; p+=a*np.exp(-sum(q*q for q in d)/(2*w*w))*np.exp(1j*tp*sum(n*q for n,q in zip(v,d)))
    return p
