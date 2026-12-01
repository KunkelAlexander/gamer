"""What helps against the cascaded coarse-potential error?

Part A (one base step, oracle tables on the common fine time grid, KDK, ratio 4 and 1, ctx and iso):
  base                       production default (2nd-order FFT symbol, 2nd-order SOR, POT_INT 4 = CQuad)
  sym1                       exact -k^2 symbol in the base-level FFT          (POT_FFT_SYMBOL 1)
  ord4                       4th-order Laplacian in SOR + matching FFT symbol (POT_STENCIL_ORDER 4)
  pi5                        quadratic potential interpolation                 (OPT__POT_INT_SCHEME 5)
  best                       sym1 + ord4 + pi5
  rho1 / rho3                exact density into the L0 FFT / into every Poisson solve (oracle: perfect density input,
                             i.e. the upper bound of a sync-corrected or composite coarse density)
  rho3_best                  rho3 + best
  phi_parents / phi_all      ABL_POT_PARTS 17 / 31 (reference bounds from section 6c)
Part B (4 base steps, adaptive ratio 4, ctx, KDK and DK, no oracles): base, corr1 (OPT__CORR_AFTER_ALL_SYNC 1: restrict
  and re-solve the potential on all levels after every base step), pi5, ord4, sym1, best, best_corr1.
"""
import os, sys, json, time, glob, shutil
from multiprocessing import Pool
import abl, problems as P, tcouple as T
from quick import DEFAULT

OUT = os.path.join(abl.HERE, "runs_cascadefix")
OPTS = {
    "base": {}, "sym1": {"POT_FFT_SYMBOL": 1}, "ord4": {"POT_STENCIL_ORDER": 4}, "pi5": {"OPT__POT_INT_SCHEME": 5},
    "best": {"POT_FFT_SYMBOL": 1, "POT_STENCIL_ORDER": 4, "OPT__POT_INT_SCHEME": 5},
    "rho1": {"ABL_ORACLE_RHO": 1}, "rho3": {"ABL_ORACLE_RHO": 3},
    "rho3_best": {"ABL_ORACLE_RHO": 3, "POT_FFT_SYMBOL": 1, "POT_STENCIL_ORDER": 4, "OPT__POT_INT_SCHEME": 5},
    "phi_parents": {"ABL_POT_PARTS": 17}, "phi_all": {"ABL_POT_PARTS": 31},
}
OPTS_B = {
    "base": {}, "corr1": {"OPT__CORR_AFTER_ALL_SYNC": 1}, "pi5": {"OPT__POT_INT_SCHEME": 5}, "ord4": {"POT_STENCIL_ORDER": 4},
    "sym1": {"POT_FFT_SYMBOL": 1}, "best": {"POT_FFT_SYMBOL": 1, "POT_STENCIL_ORDER": 4, "OPT__POT_INT_SCHEME": 5},
    "best_corr1": {"POT_FFT_SYMBOL": 1, "POT_STENCIL_ORDER": 4, "OPT__POT_INT_SCHEME": 5, "OPT__CORR_AFTER_ALL_SYNC": 1},
}

def variants_A(case):
    nlev, dt0 = case["nlev"], case["dt0"]; out = []
    for ratio in (4, 1):
        base = dt0 * (ratio / 4.0)**nlev; nl0 = int(round(dt0 / base))
        for mode in ("ctx", "iso"):
            for lab, ov in OPTS.items():
                par = dict(DEFAULT, OPT__ELBDM_KDK=1, ABL_DT_BASE=base, ABL_DT_RATIO=ratio, ABL_DT_TABLE=dt0 / 4**nlev,
                           END_STEP=100000, OUTPUT_STEP=nl0, ABL_ORACLE_GHOST=int(mode == "iso"), ABL_ORACLE_RESTRICT=int(mode == "iso"), **ov)
                out.append(dict(name=f"A_r{ratio}_{mode}_{lab}", binary="wave_mm_sor", par=par, part="A", ratio=ratio, mode=mode, label=lab, integ="KDK"))
    return out

def variants_B(case):
    out = []
    for kdk in (1, 0):
        for lab, ov in OPTS_B.items():
            # dump only at the end: OPT__CORR_AFTER_ALL_SYNC 2 (production) then acts only before that final dump
            par = dict(DEFAULT, OPT__ELBDM_KDK=kdk, OUTPUT_STEP=case["nsteps"], **ov)
            out.append(dict(name=f"B_{'KDK' if kdk else 'DK'}_{lab}", binary="wave_mm_sor", par=par, part="B", ratio=4, mode="ctx",
                            label=lab, integ="KDK" if kdk else "DK"))
    return out

_H = {}
def job(arg):
    case, v, cdir = arg
    key = case["name"]
    if key not in _H:
        _H.clear(); _H[key] = abl.load_hats(os.path.join(cdir, "reference.npz"), case["Nref"], case["nsteps"] + 1)
    hats = _H[key]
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
    return v["name"], f"fine={rows[-1]['fine_psiL2']:.3e}"

def run(case, cdir, vs, nproc):
    json.dump([{k: v[k] for k in ("name", "part", "ratio", "mode", "label", "integ")} for v in vs], open(os.path.join(cdir, "plan.json"), "w"))
    nf = 0
    with Pool(nproc) as pool:
        for name, res in pool.imap_unordered(job, [(case, v, cdir) for v in vs]):
            if "FAILED" in res: nf += 1; print("   ", name, res, flush=True)
    return nf

PROBS = (("granule", 4, 0.785), ("packet", 4, 0.785), ("packet", 12, 0.785), ("granule", 12, 0.785))

if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    which = sys.argv[2] if len(sys.argv) > 2 else "AB"
    only = sys.argv[3] if len(sys.argv) > 3 else None
    for kind, k, th in PROBS:
        for nlev in (2, 3):
            if only and only != f"{kind}{k}_L{nlev}":
                continue
            if "A" in which:
                c = P.make_case(kind, k, th, nsteps=1, nlev=nlev); c["nsub"] = 2
                cdir = os.path.join(OUT, "A_" + c["name"]); t0 = time.time()
                abl.NWORK = 4; T.prepare(c, cdir, psi_tables=True); abl.NWORK = 1
                nf = run(c, cdir, variants_A(c), nproc)
                shutil.rmtree(os.path.join(cdir, "abl_tables"), ignore_errors=True)
                print(f"== A {c['name']}: {nf} failed, {time.time()-t0:.0f}s", flush=True)
            if "B" in which:
                c = P.make_case(kind, k, th, nsteps=4, nlev=nlev); c["nsub"] = 2
                cdir = os.path.join(OUT, "B_" + c["name"]); t0 = time.time()
                abl.NWORK = 4; abl.prepare_case(c, cdir, tables=False); abl.NWORK = 1
                nf = run(c, cdir, variants_B(c), nproc)
                print(f"== B {c['name']}: {nf} failed, {time.time()-t0:.0f}s", flush=True)
