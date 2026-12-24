from path2 import *; from lib import tab,glob
z=np.load('path3.npz'); g,W,V=z['g'],z['W'],z['V']; n=8
np.concatenate([np.array([len(g),n,TH]),g]).astype('f8').tofile('gramfe_unitary.tab')
with open('gramfe_unitary.tab','ab') as F: F.write(W.astype('c16').tobytes()); F.write(V.astype('c16').tobytes())
def at(f):
    i=int(np.clip(np.searchsorted(g,f)-n//2,0,len(g)-n)); x=g[i:i+n]; L=np.array([np.prod([(f-x[m])/(x[j]-x[m]) for m in range(n) if m!=j]) for j in range(n)]); return tuple(polar(np.tensordot(L,T[i:i+n],1)) for T in (W,V))
I=lambda f:mat(*at(f))
if __name__=='__main__':
    def sv(nm,fs,mk): open(nm,'wb').write(b''.join(np.concatenate([[f],np.stack([(B:=glob(mk(f),32)).real,B.imag],-1).ravel()]).astype('f8').tobytes() for f in fs))
    for f in (1.,1.5,2.,.5): sv(f'p3_{f}.bin',[f],I)
    sv('p3_rand.bin',np.random.default_rng(1).uniform(.05,1.,200),I); sv('p3_rand15.bin',np.random.default_rng(0).uniform(.05,1.5,200),I); sv('ls_K1.bin',[1.],lambda f:tab('K1',f))
    print('err/f: PPW 3 4 5 6 8 12')
    for f in (.05,.125,.25,.5,1.): print(f,'| new',' '.join(f'{e/f:.0e}' for e in err(I(f),f,(3,4,5,6,8,12))),'| stock',' '.join(f'{e/f:.0e}' for e in err(tab('stock',f),f,(3,4,5,6,8,12))),'| K1',' '.join(f'{e/f:.0e}' for e in err(tab('K1',f),f,(3,4,5,6,8,12))),flush=True)
