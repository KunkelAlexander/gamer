"""Split the potential error into parts (ghost and restriction exact, so only the potential varies).

ABL_POT_PARTS bits (exact reference replaces):
  1  base-level (L0) FFT potential
  2  coarse potential handed to each fine-level SOR solve, at the fine time (coarse error + its temporal interpolation)
  8  coarse-interpolated potential ghost cells used by the KDK first half-kick
  4  the fine-level potential solution itself (removes in-solver POT_INT interpolation + SOR discretisation)
Full factorial over the 4 bits x DK/KDK, plus POT_INT_SCHEME 5 at parts {0, 1|2, 1|2|8}.
"""
import os, sys, json, time, glob, shutil, itertools
from multiprocessing import Pool
import abl, problems as P
from quick import DEFAULT

OUT = os.path.join(abl.HERE, "runs_potsplit")
PARTS = {1: "coarse", 2: "coarse_in_time", 8: "kick_ghost", 4: "fine_solve"}

def cases():
    out = []
    for kind in ("wave", "packet", "granule"):
        for k in (4, 12):
            for th in (0.1, 0.785):
                if kind == "wave" and th > 0.5:
                    continue
                out.append(P.make_case(kind, k, th, nsteps=1))
    return out

def variants():
    out = []
    for kdk in (0, 1):
        I = "KDK" if kdk else "DK"
        for bits in range(16):
            par = dict(DEFAULT, OPT__ELBDM_KDK=kdk, ABL_ORACLE_GHOST=1, ABL_ORACLE_RESTRICT=1, ABL_ORACLE_POT=0, ABL_POT_PARTS=bits)
            out.append(dict(name=f"{I}_p{bits:02d}", binary="wave_mm_sor", par=par, integ=I, bits=bits, potint=4))
        for bits in (0, 3, 11):
            par = dict(DEFAULT, OPT__ELBDM_KDK=kdk, ABL_ORACLE_GHOST=1, ABL_ORACLE_RESTRICT=1, ABL_ORACLE_POT=0, ABL_POT_PARTS=bits,
                       OPT__POT_INT_SCHEME=5)
            out.append(dict(name=f"{I}_p{bits:02d}_potint5", binary="wave_mm_sor", par=par, integ=I, bits=bits, potint=5))
    return out

_H = {}
def job(arg):
    case, v, cdir = arg
    if case["name"] not in _H:
        _H.clear(); _H[case["name"]] = abl.prepare_case(case, cdir)[0]
    hats = _H[case["name"]]
    ej = os.path.join(cdir, v["name"], "errors.json")
    if os.path.exists(ej) and json.load(open(ej)):
        return v["name"], "cached"
    rdir = abl.run_gamer(case, v, cdir, hats[0], force=True)
    if not os.path.exists(os.path.join(rdir, "DONE")):
        tail = open(os.path.join(rdir, "log")).read().strip().splitlines()[-3:]
        return v["name"], "FAILED " + " | ".join(tail)[:200]
    rows = abl.evaluate(case, rdir, hats)
    json.dump(rows, open(os.path.join(rdir, "errors.json"), "w"))
    for f in glob.glob(os.path.join(rdir, "Data_*")): os.remove(f)
    return v["name"], f"fine={rows[-1]['fine_psiL2']:.3e}"

if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    only = sys.argv[2] if len(sys.argv) > 2 else None
    for c in cases():
        if only and only not in c["name"]:
            continue
        cdir = os.path.join(OUT, c["name"]); t0 = time.time()
        abl.NWORK = 4; abl.prepare_case(c, cdir); abl.NWORK = 1
        vs = variants(); nf = 0
        json.dump([{k: v[k] for k in ("name", "integ", "bits", "potint")} for v in vs], open(os.path.join(cdir, "plan.json"), "w"))
        with Pool(nproc) as pool:
            for name, res in pool.imap_unordered(job, [(c, v, cdir) for v in vs]):
                if "FAILED" in res: nf += 1; print("   ", name, res, flush=True)
        shutil.rmtree(os.path.join(cdir, "abl_tables"), ignore_errors=True)
        print(f"== {c['name']}: {len(vs)} runs, {nf} failed, {time.time()-t0:.0f}s", flush=True)
