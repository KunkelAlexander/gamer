"""Spectral ghost-zone interpolation of the wave function vs its coarse ghost boundary (SPEC_INT_GHOST_BOUNDARY)."""
import os, sys, json, time, glob, shutil
from multiprocessing import Pool
import abl, quick, cascade_fix as CF
from quick import DEFAULT

OUT = os.path.join(abl.HERE, "runs_specgb")
OPTS = [("cquar", {"OPT__FLU_INT_SCHEME": 6}), ("quar", {"OPT__FLU_INT_SCHEME": 7})] + \
       [(f"spec_gb{g}", {"OPT__FLU_INT_SCHEME": 8, "SPEC_INT_GHOST_BOUNDARY": g}) for g in (1, 2, 3, 4, 6)] + \
       [(f"ph1_spec_gb{g}", {"OPT__FLU_INT_SCHEME": 8, "SPEC_INT_GHOST_BOUNDARY": g, "OPT__INT_PHASE": 1}) for g in (2, 4)]

def variants(case):
    out = []
    for mode in ("iso", "ctx"):
        for lab, ov in OPTS:
            par = dict(DEFAULT, OPT__ELBDM_KDK=1, ABL_ORACLE_GHOST=0, ABL_ORACLE_RESTRICT=int(mode == "iso"),
                       ABL_ORACLE_POT=int(mode == "iso" and case["G"] != 0), **ov)
            out.append(dict(name=f"{mode}_{lab}", binary="wave_mm_sor", par=par, part="S", ratio=4, mode=mode, label=lab, integ="KDK"))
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
        return v["name"], "FAILED " + " | ".join(tail)[:220]
    rows = abl.evaluate(case, rdir, hats)
    json.dump(rows, open(ej, "w"))
    for f in glob.glob(os.path.join(rdir, "Data_*")): os.remove(f)
    return v["name"], "ok"

if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    for c in quick.cases(1):
        if c["kind"] == "wave" and c["theta"] > 0.5: continue
        cdir = os.path.join(OUT, c["name"]); t0 = time.time()
        abl.NWORK = 4; abl.prepare_case(c, cdir); abl.NWORK = 1
        vs = variants(c); nf = 0
        json.dump([{k: v[k] for k in ("name", "mode", "label")} for v in vs], open(os.path.join(cdir, "plan.json"), "w"))
        with Pool(nproc) as pool:
            for name, res in pool.imap_unordered(job, [(c, v, cdir) for v in vs]):
                if "FAILED" in res: nf += 1; print("   ", name, res, flush=True)
        shutil.rmtree(os.path.join(cdir, "abl_tables"), ignore_errors=True)
        print(f"== {c['name']}: {nf} failed, {time.time()-t0:.0f}s", flush=True)
