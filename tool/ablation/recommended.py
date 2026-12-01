"""All recommended settings together vs production (DK and KDK), one-step quick cases and 4-step strong-gravity cases."""
import os, sys, json, time, glob, shutil
from multiprocessing import Pool
import abl, quick, problems as P, specgb
from quick import DEFAULT
OUT = os.path.join(abl.HERE, "runs_recommended")
REC = {"OPT__ELBDM_KDK": 1, "OPT__FLU_INT_SCHEME": 8, "OPT__RESTRICT_ORDER": 4,
       "POT_FFT_SYMBOL": 1, "POT_STENCIL_ORDER": 4, "OPT__POT_INT_SCHEME": 5, "OPT__INT_PHASE": 0, "OPT__INT_TIME": 1}
VARS = [("prod_DK", {"OPT__ELBDM_KDK": 0}), ("prod_KDK", {"OPT__ELBDM_KDK": 1}),
        ("rec_gb4", dict(REC, SPEC_INT_GHOST_BOUNDARY=4)), ("rec_gb2", dict(REC, SPEC_INT_GHOST_BOUNDARY=2))]
def variants(case, floor):
    out = [dict(name=lab, binary="wave_mm_sor", par=dict(DEFAULT, **ov)) for lab, ov in VARS]
    if floor:
        out.append(dict(name="floor_KDK", binary="wave_mm_sor", par=dict(DEFAULT, OPT__ELBDM_KDK=1, ABL_ORACLE_GHOST=1, ABL_ORACLE_RESTRICT=1,
                                                                      ABL_ORACLE_POT=int(case["G"] != 0))))
    return out
_H = {}
def job4(arg):
    case, v, cdir = arg
    if case["name"] not in _H:
        _H.clear(); _H[case["name"]] = abl.load_hats(os.path.join(cdir, "reference.npz"), case["Nref"], case["nsteps"] + 1)
    hats = _H[case["name"]]
    ej = os.path.join(cdir, v["name"], "errors.json")
    if os.path.exists(ej) and json.load(open(ej)): return v["name"], "cached"
    rdir = abl.run_gamer(case, v, cdir, hats[0], force=True)
    if not os.path.exists(os.path.join(rdir, "DONE")): return v["name"], "FAILED"
    rows = abl.evaluate(case, rdir, hats); json.dump(rows, open(ej, "w"))
    for f in glob.glob(os.path.join(rdir, "Data_*")): os.remove(f)
    return v["name"], "ok"
def run(c, cdir, floor):
    t0 = time.time(); abl.NWORK = 4; abl.prepare_case(c, cdir, tables=floor); abl.NWORK = 1
    nf = 0
    with Pool(8) as pool:
        for name, res in pool.imap_unordered(specgb.job if floor else job4, [(c, v, cdir) for v in variants(c, floor)]):
            if "FAILED" in res: nf += 1; print("   ", name, res, flush=True)
    shutil.rmtree(os.path.join(cdir, "abl_tables"), ignore_errors=True)
    print(f"== {c['name']}: {nf} failed, {time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__":
    for c in quick.cases(1):
        if c["kind"] == "wave" and c["theta"] > 0.5: continue
        if os.path.exists(os.path.join(OUT, c["name"], "rec_gb2", "errors.json")): continue
        run(c, os.path.join(OUT, c["name"]), floor=True)
    for kind, k, th in (("granule", 4, 0.785), ("packet", 4, 0.785), ("packet", 12, 0.785), ("granule", 12, 0.785)):
        for nlev in (2, 3):
            c = P.make_case(kind, k, th, nsteps=4, nlev=nlev); c["nsub"] = 2
            run(c, os.path.join(OUT, c["name"]), floor=False)
