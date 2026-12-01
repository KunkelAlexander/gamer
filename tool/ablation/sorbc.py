"""Interpolation vs SOR discretisation in the fine-level potential solve (one base step, KDK, adaptive ratio 4, nlev 2).
ABL_POT_PARTS: 3 = coarse potential (L0 + input to fine solves) exact; 32 = fine SOR boundary/initial guess exact
(removes the coarse->fine potential interpolation); 31 = all potential exact. Options: ord4, pi5, best (sym1+ord4+pi5)."""
import os, sys, json, time, glob, shutil
import abl, problems as P, tcouple as T, cascade_fix as CF
from quick import DEFAULT

OUT = os.path.join(abl.HERE, "runs_sorbc")
OPT = {"": {}, "ord4": {"POT_STENCIL_ORDER": 4}, "pi5": {"OPT__POT_INT_SCHEME": 5},
       "best": {"POT_FFT_SYMBOL": 1, "POT_STENCIL_ORDER": 4, "OPT__POT_INT_SCHEME": 5}}
GRID = {"": (0, 3, 32, 35, 31), "ord4": (0, 3, 32, 35), "pi5": (0, 3), "best": (0, 3, 32, 35)}

def variants(case):
    dt0 = case["dt0"]; nlev = case["nlev"]; out = []
    for mode in ("iso", "ctx"):
        for o, parts in GRID.items():
            for p in parts:
                if mode == "ctx" and p not in (0, 32, 31): continue
                par = dict(DEFAULT, OPT__ELBDM_KDK=1, ABL_DT_TABLE=dt0 / 4**nlev, ABL_POT_PARTS=p,
                           ABL_ORACLE_GHOST=int(mode == "iso"), ABL_ORACLE_RESTRICT=int(mode == "iso"), **OPT[o])
                out.append(dict(name=f"{mode}_{o or 'def'}_p{p:02d}", binary="wave_mm_sor", par=par, part="A", ratio=4, mode=mode,
                                label=f"{o or 'def'}_p{p:02d}", integ="KDK"))
    return out

if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    for kind, k, th in (("granule", 4, 0.785), ("granule", 12, 0.785), ("packet", 4, 0.785), ("packet", 12, 0.785), ("wave", 4, 0.1), ("wave", 12, 0.1)):
        c = P.make_case(kind, k, th, nsteps=1, nlev=2); c["nsub"] = 2
        cdir = os.path.join(OUT, c["name"]); t0 = time.time()
        abl.NWORK = 4; T.prepare(c, cdir, psi_tables=True); abl.NWORK = 1
        nf = CF.run(c, cdir, variants(c), nproc)
        shutil.rmtree(os.path.join(cdir, "abl_tables"), ignore_errors=True)
        print(f"== {c['name']}: {nf} failed, {time.time()-t0:.0f}s", flush=True)
