"""Why does the all-oracle floor jump at step 2? Floor variants on 3-step versions of the 10-step cases."""
import os, json, sys, glob
from multiprocessing import Pool
import abl, quick, problems as P, ten
from quick import DEFAULT
OUT = os.path.join(abl.HERE, "runs_dbgfloor")
FL = dict(DEFAULT, OPT__ELBDM_KDK=1, ABL_ORACLE_GHOST=1, ABL_ORACLE_RESTRICT=1)
def vs(G):
    p = int(G != 0)
    out = [("base", dict(FL, ABL_ORACLE_POT=p)), ("corr0", dict(FL, ABL_ORACLE_POT=p, OPT__CORR_AFTER_ALL_SYNC=0)),
           ("out3", dict(FL, ABL_ORACLE_POT=p, OUTPUT_STEP=3)), ("DK", dict(FL, ABL_ORACLE_POT=p, OPT__ELBDM_KDK=0)),
           ("nofix", dict(FL, ABL_ORACLE_POT=p, OPT__FIXUP_FLUX=0, OPT__FIXUP_RESTRICT=0))]
    return [dict(name=n, binary="wave_mm_sor", par=p_) for n, p_ in out]
_H = {}
def job(a):
    c, v, cdir = a
    if c["name"] not in _H: _H.clear(); _H[c["name"]] = abl.load_hats(os.path.join(cdir, "reference.npz"), c["Nref"], c["nsteps"] + 1)
    h = _H[c["name"]]; rdir = abl.run_gamer(c, v, cdir, h[0], force=True)
    if not os.path.exists(os.path.join(rdir, "DONE")): return v["name"], "FAILED"
    rows = abl.evaluate(c, rdir, h); json.dump(rows, open(os.path.join(rdir, "errors.json"), "w"))
    return v["name"], " | ".join(f"s{r['step']} L0 {r['L0_psiL2']:.1e} L1 {r['L1_psiL2']:.1e} L2 {r['L2_psiL2']:.1e}" for r in rows[1:])
if __name__ == "__main__":
    for kind, k, th in [("packet", 8, 0.0), ("packet", 8, 0.785)]:
        c = ten.case_of(kind, k, th); c["nsteps"] = 3; c["name"] = c["name"].replace("n10", "n3")
        cdir = os.path.join(OUT, c["name"]); abl.NWORK = 4; abl.prepare_case(c, cdir, tables=True); abl.NWORK = 1
        print("==", c["name"], flush=True)
        with Pool(5) as pool:
            for n, r in pool.imap_unordered(job, [(c, v, cdir) for v in vs(c["G"])]): print(f"  {n:6s} {r}", flush=True)
