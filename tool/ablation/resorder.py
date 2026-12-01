"""Fourth-order point-value restriction (OPT__RESTRICT_ORDER) vs averaging, alone and with spectral ghosts."""
import os, sys, json, time, glob, shutil
from multiprocessing import Pool
import abl, quick, specgb
from quick import DEFAULT
OUT = os.path.join(abl.HERE, "runs_resorder")
OPTS = [("avg", {}), ("r3", {"OPT__RESTRICT_ORDER": 3}), ("r4", {"OPT__RESTRICT_ORDER": 4}),
        ("spec", {"OPT__FLU_INT_SCHEME": 8, "SPEC_INT_GHOST_BOUNDARY": 4}),
        ("spec_r3", {"OPT__FLU_INT_SCHEME": 8, "SPEC_INT_GHOST_BOUNDARY": 4, "OPT__RESTRICT_ORDER": 3}),
        ("spec_r4", {"OPT__FLU_INT_SCHEME": 8, "SPEC_INT_GHOST_BOUNDARY": 4, "OPT__RESTRICT_ORDER": 4}),
        ("spec2_r4", {"OPT__FLU_INT_SCHEME": 8, "SPEC_INT_GHOST_BOUNDARY": 2, "OPT__RESTRICT_ORDER": 4}),
        ("quar_r4", {"OPT__FLU_INT_SCHEME": 7, "OPT__RESTRICT_ORDER": 4})]
def variants(case):
    out = []
    for mode in ("iso", "ctx"):
        for lab, ov in OPTS:
            if mode == "iso" and lab not in ("avg", "r3", "r4"): continue
            par = dict(DEFAULT, OPT__ELBDM_KDK=1, ABL_ORACLE_RESTRICT=0, ABL_ORACLE_GHOST=int(mode == "iso"),
                       ABL_ORACLE_POT=int(mode == "iso" and case["G"] != 0), **ov)
            out.append(dict(name=f"{mode}_{lab}", binary="wave_mm_sor", par=par))
    return out
if __name__ == "__main__":
    specgb.OUT = OUT
    for c in quick.cases(1):
        if c["kind"] == "wave" and c["theta"] > 0.5: continue
        cdir = os.path.join(OUT, c["name"]); t0 = time.time()
        abl.NWORK = 4; abl.prepare_case(c, cdir); abl.NWORK = 1
        nf = 0
        with Pool(8) as pool:
            for name, res in pool.imap_unordered(specgb.job, [(c, v, cdir) for v in variants(c)]):
                if "FAILED" in res: nf += 1; print("   ", name, res, flush=True)
        shutil.rmtree(os.path.join(cdir, "abl_tables"), ignore_errors=True)
        print(f"== {c['name']}: {nf} failed, {time.time()-t0:.0f}s", flush=True)
