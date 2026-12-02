import json, os, glob, sys
import analyze as A
R = sys.argv[1] if len(sys.argv) > 1 else "runs_ten_c0"
V=["prod_DK","prod_KDK","rec_gb4","rec_gb2","rec_nopot","rec_nospec"]
def last(d,v,m,step=-1):
    f=f"{d}/{v}/errors.json"
    if not os.path.exists(f): return None
    r=json.load(open(f)); return r[step][m] if r else None
for m,lab in [("fine_psiL2","psi"),("fine_rhoL2","density"),("fine_psiL2_dephased","psi dephased"),("dmass","|dmass|")]:
    print(f"\n== {lab} at step 10: prod_DK absolute, others / prod_DK  [step 4]")
    print(f"{'case':24s}"+"".join(f"{v:>15s}" for v in V))
    for d in sorted(glob.glob(f"{R}/A_*")):
        b=abs(last(d,"prod_DK",m)); b4=abs(last(d,"prod_DK",m,4))
        row=f"{os.path.basename(d)[2:].replace('_L2_n10_dt1',''):24s}{b:15.2e}"
        for v in V[1:]:
            x=last(d,v,m)
            row+= f"{'-':>15s}" if x is None else f"{abs(x)/b:8.2f} [{abs(last(d,v,m,4))/b4:4.2f}]"
        print(row)
print("\n== B: KDK Shapley shares over steps (psi | density)")
for d in sorted(glob.glob(f"{R}/B_*")):
    print(os.path.basename(d))
    for st in (1,2,4,7,10):
        out=[]
        for m in ("fine_psiL2","fine_rhoL2"):
            b=A.shapley(A.load_case(d,m,st),"KDK",A.COMP); s=sum(max(b[c],0) for c in A.COMP)
            out.append(f"tot {b['total']:.1e} floor {b['floor']:.1e} "+" ".join(f"{c[:4]} {100*b[c]/s:4.0f}%" for c in A.COMP))
        print(f"  step {st:2d}: "+"  ||  ".join(out))
    e=A.load_case(d,"fine_psiL2",10)
    print("  step10 psi: "+" ".join(f"{k[4:]}={v:.2e}" for k,v in sorted(e.items())))
