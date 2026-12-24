import numpy as np,scipy.fft as sf,sys,time
from gram import evo,TH,stockf,k1f
from com import SP,ic,eta
nof=lambda x,t:1
def tab(name,f):
    """16x32 one-step matrix"""
    if name=='stock': return evo('stock.h',TH*f,stockf)
    if name=='stock_nofilter': return evo('stock.h',TH*f,nof)
    if name=='K1': return evo('k1.h',TH*f,k1f,taylor=False)
    if name=='K1_nofilter': return evo('k1.h',TH*f,nof,taylor=False)
def glob(E,N,G=8,P=16):
    B=np.zeros((N,N),complex)
    for g in range(N//P):
        for j in range(P+2*G): B[g*P:(g+1)*P,(g*P-G+j)%N]+=E[:,j]
    return B
def app(B,p,order):
    for a in order:
        if a==2: p=p@B.T
        elif a==1: p=np.einsum('ij,kjl->kil',B,p,optimize=True) if 0 else np.matmul(B,p)
        else: p=(B@p.reshape(p.shape[0],-1)).reshape(p.shape)
    return p
def run(s,p,B,dt,n,snap,grav=True,hook=None):
    out=[]; F=s.phi(p) if grav else 0
    for i in range(n):
        if grav: p=np.exp(-.5j*eta*dt*F)*p
        q=app(B,p,(2,1,0) if i%2==0 else (0,1,2))
        if hook: q=hook(p,q,i)
        p=q
        if grav: F=s.phi(p); p=np.exp(-.5j*eta*dt*F)*p
        if (i+1)%snap==0: out.append(p.copy())
    return out
