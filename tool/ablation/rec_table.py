"""Recommended set vs production per case and k (fine-level errors at the last step)."""
import json, os, glob, sys
ks = sys.argv[1].split(",") if len(sys.argv) > 1 else ["4", "8", "12"]
def g(d, v, m):
    f = os.path.join("runs_recommended", d, v, "errors.json")
    if not os.path.exists(f): return None
    r = json.load(open(f)); return r[-1].get(m) if r else None
print(f"{'case':28s} {'prodDK ψ':>9s} {'rec4 ψ':>9s} {'gain ψ':>7s} {'gain ρ':>7s} {'gain ψdeph':>10s} {'prodDK dm':>9s} {'rec4 dm':>9s} {'floor ψ':>9s}")
for kind in ("wave", "packet", "granule"):
    for d in sorted(os.listdir("runs_recommended")):
        if not d.startswith(kind + "_k") or d.split("_")[1][1:] not in ks: continue
        p, r = g(d, "prod_DK", "fine_psiL2"), g(d, "rec_gb4", "fine_psiL2")
        if p is None or r is None: continue
        pr, rr = g(d, "prod_DK", "fine_rhoL2"), g(d, "rec_gb4", "fine_rhoL2")
        pd, rd = g(d, "prod_DK", "fine_psiL2_dephased"), g(d, "rec_gb4", "fine_psiL2_dephased")
        pm, rm = g(d, "prod_DK", "dmass"), g(d, "rec_gb4", "dmass")
        fl = g(d, "floor_KDK", "fine_psiL2")
        print(f"{d[:-4]:28s} {p:9.2e} {r:9.2e} {p/r:6.1f}x {pr/rr:6.1f}x {pd/rd:9.1f}x {abs(pm):9.1e} {abs(rm):9.1e} {fl if fl else float('nan'):9.2e}")
