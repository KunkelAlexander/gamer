"""Quick suite: oracle factorial x DK/KDK for 3 problems x 2 k x 2 gravity, N base steps (nlev=2).
Cases are processed one at a time (disk): reference + tables -> runs (pool) -> evaluation -> cleanup."""
import os, sys, json, time, itertools, shutil, glob
from multiprocessing import Pool
import abl, problems as P

OUT = os.path.join(abl.HERE, "runs_quick")
DEFAULT = {"OPT__INT_PHASE": 0, "OPT__FLU_INT_SCHEME": 6, "OPT__REF_FLU_INT_SCHEME": 8, "OPT__INT_TIME": 1,
           "OPT__CORR_AFTER_ALL_SYNC": 2}   # production-C runtime choices
KEEP = ("KDK_g0r0p0", "DK_g0r0p0", "KDK_g1r1p1", "KDK_g1r1p0")   # dumps kept for plots

def variants(G):
    out = []
    for kdk in (0, 1):
        for g, r, p in itertools.product((0, 1), repeat=3):
            if p and G == 0:
                continue
            par = dict(DEFAULT, OPT__ELBDM_KDK=kdk, ABL_ORACLE_GHOST=g, ABL_ORACLE_RESTRICT=r, ABL_ORACLE_POT=p)
            out.append(dict(name=f"{'KDK' if kdk else 'DK'}_g{g}r{r}p{p}", binary="wave_mm_sor", par=par))
    return out

KS = tuple(int(x) for x in os.environ.get("ABL_KS", "4,12").split(","))   # k = 8 added 2026-12-02: ~4 PPW on L0, ~8 on L1

def cases(nsteps, ks=None):
    return [P.make_case(kind, k, th, nsteps=nsteps) for kind in ("wave", "packet", "granule") for k in (ks or KS) for th in (0.0, 0.1, 0.785)]

_H = {}
def job(arg):
    case, v, cdir = arg
    if case["name"] not in _H:
        _H.clear(); _H[case["name"]] = abl.prepare_case(case, cdir)[0]
    hats = _H[case["name"]]
    t0 = time.time()
    rdir = abl.run_gamer(case, v, cdir, hats[0])
    if not os.path.exists(os.path.join(rdir, "DONE")):
        return v["name"], "FAILED"
    rows = abl.evaluate(case, rdir, hats)
    json.dump(rows, open(os.path.join(rdir, "errors.json"), "w"))
    if v["name"] not in KEEP:
        for f in glob.glob(os.path.join(rdir, "Data_*")): os.remove(f)
    return v["name"], f"{time.time()-t0:.1f}s psiL2={rows[-1]['psiL2']:.3e} fine={rows[-1]['fine_psiL2']:.3e}"

def run_case(case, nproc, variant_list):
    cdir = os.path.join(OUT, case["name"])
    t0 = time.time(); abl.NWORK = 4
    abl.prepare_case(case, cdir)
    print(f"== {case['name']} G={case['G']:.4g} ref {time.time()-t0:.1f}s", flush=True)
    abl.NWORK = 1
    with Pool(nproc) as pool:
        for res in pool.imap_unordered(job, [(case, v, cdir) for v in variant_list]):
            print("  ", *res, flush=True)
    shutil.rmtree(os.path.join(cdir, "abl_tables"), ignore_errors=True)

if __name__ == "__main__":
    nsteps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    only = sys.argv[3] if len(sys.argv) > 3 else None
    for c in cases(nsteps):
        if only and only not in c["name"]:
            continue
        run_case(c, nproc, variants(c["G"]))
