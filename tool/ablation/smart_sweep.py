"""Smart one-at-a-time sweep: per case, only the option groups of the components that dominate its one-step budget.

For each selected group and each option we run two variants, for DK and KDK:
  ctx : no oracles                       -> effect of the option on the real (total) error
  iso : every OTHER component by oracle  -> effect of the option on its own component only
Selection: a component is selected when its Shapley share >= SHARE of the total (DK or KDK, metric fine_psiL2);
'floor' selects the propagator group. Packet buffer study: packet moved 0/4/8/16 L2 cells inward from the L1/L2 interface.
"""
import os, sys, json, time, glob, shutil
from multiprocessing import Pool
import abl, problems as P, analyze as A
from quick import DEFAULT, OUT as QOUT, cases as quick_cases

OUT = os.path.join(abl.HERE, "runs_smart")
SHARE = 0.15

GROUPS = {   # component -> list of (label, binary, overrides)
    "ghost": [("base", "wave_mm_sor", {})] +
             [(f"ph{ph}_int{s}", "wave_mm_sor", {"OPT__INT_PHASE": ph, "OPT__FLU_INT_SCHEME": s})
              for ph in (0, 1) for s in (4, 5, 6, 7, 8) if not (ph == 0 and s == 6)] +
             [("int_time0", "wave_mm_sor", {"OPT__INT_TIME": 0})],
    "restrict": [("base", "wave_mm_sor", {}), ("res_phase1", "wave_mm_sor", {"OPT__RES_PHASE": 1}),
                 ("fixup_restrict0", "wave_mm_sor", {"OPT__FIXUP_RESTRICT": 0}), ("fixup_flux0", "wave_mm_sor", {"OPT__FIXUP_FLUX": 0}),
                 ("corr_sync0", "wave_mm_sor", {"OPT__CORR_AFTER_ALL_SYNC": 0})],
    "pot": [("base", "wave_mm_sor", {}), ("pot_int5", "wave_mm_sor", {"OPT__POT_INT_SCHEME": 5}),
            ("rho_int5", "wave_mm_sor", {"OPT__RHO_INT_SCHEME": 5}), ("sor_iter10x", "wave_mm_sor", {"SOR_MIN_ITER": 100, "SOR_MAX_ITER": 1000}),
            ("poisson_MG", "wave_mm_mg", {}), ("kick_removal1", "wave_mm_sor", {"OPT__INT_KICK_REMOVAL": 1})],
    "floor": [("base", "wave_mm_sor", {}), ("GramFE_FFT", "wave_fft_sor", {}), ("FD2", "wave_fd2_sor", {}), ("FD4", "wave_fd4_sor", {})],
}
GROUPS["ghost_buf"] = [("base", "wave_mm_sor", {}), ("ph0_int8", "wave_mm_sor", {"OPT__FLU_INT_SCHEME": 8}),
                       ("ph1_int6", "wave_mm_sor", {"OPT__INT_PHASE": 1}), ("ph1_int8", "wave_mm_sor", {"OPT__INT_PHASE": 1, "OPT__FLU_INT_SCHEME": 8})]
ORACLE_KEY = {"ghost": "ABL_ORACLE_GHOST", "restrict": "ABL_ORACLE_RESTRICT", "pot": "ABL_ORACLE_POT"}

def select(case):
    B = A.budget(os.path.join(QOUT, case["name"]), case["G"])
    sel = set()
    for integ in ("DK", "KDK"):
        b = B[integ]
        for comp in ("ghost", "restrict", "pot", "floor"):
            if comp in b and b[comp] is not None and b[comp] >= SHARE * b["total"]:
                sel.add(comp)
    return sorted(sel), B

def variants(case, groups):
    out = []
    comps = ("ghost", "restrict", "pot") if case["G"] else ("ghost", "restrict")
    for grp in groups:
        for mode in ("ctx", "iso"):
            for kdk in (0, 1):
                for lab, binary, ov in GROUPS[grp]:
                    par = dict(DEFAULT, OPT__ELBDM_KDK=kdk, **ov)
                    for c in comps:
                        par[ORACLE_KEY[c]] = 1 if (mode == "iso" and c != grp.replace("_buf", "")) else 0
                    if grp == "floor" and mode == "iso":     # isolate the propagator: all three oracles on
                        for c in comps: par[ORACLE_KEY[c]] = 1
                    out.append(dict(name=f"{grp}_{mode}_{'KDK' if kdk else 'DK'}_{lab}", binary=binary, par=par,
                                    group=grp, mode=mode, integ="KDK" if kdk else "DK", label=lab))
    # de-duplicate (identical parameter sets share a run)
    seen = {}; uniq = []
    for v in out:
        key = (v["binary"], json.dumps(v["par"], sort_keys=True))
        if key not in seen:
            seen[key] = v["name"]; uniq.append(v)
        else:
            v["alias"] = seen[key]
    return uniq, out

_H = {}
def job(arg):
    case, v, cdir = arg
    if case["name"] not in _H:
        _H.clear(); _H[case["name"]] = abl.prepare_case(case, cdir)[0]
    hats = _H[case["name"]]
    ej = os.path.join(cdir, v["name"], "errors.json")
    if os.path.exists(ej) and os.path.exists(os.path.join(cdir, v["name"], "DONE")):
        return v["name"], f"cached fine={json.load(open(ej))[-1]['fine_psiL2']:.3e}"
    rdir = abl.run_gamer(case, v, cdir, hats[0])
    if not os.path.exists(os.path.join(rdir, "DONE")):
        tail = open(os.path.join(rdir, "log")).read().strip().splitlines()[-2:]
        return v["name"], "FAILED " + " | ".join(tail)[:160]
    rows = abl.evaluate(case, rdir, hats)
    json.dump(rows, open(os.path.join(rdir, "errors.json"), "w"))
    keep = v["name"] in ("ghost_ctx_KDK_base", "ghost_ctx_KDK_ph0_int8", "ghost_ctx_KDK_ph1_int8")
    if not keep:
        for f in glob.glob(os.path.join(rdir, "Data_*")): os.remove(f)
    return v["name"], f"fine={rows[-1]['fine_psiL2']:.3e}"

def run_case(case, groups, nproc):
    cdir = os.path.join(OUT, case["name"])
    uniq, allv = variants(case, groups)
    json.dump({"groups": groups, "variants": [{k: v[k] for k in ("name", "group", "mode", "integ", "label")} | {"alias": v.get("alias", v["name"])} for v in allv]},
              open(os.path.join(cdir, "plan.json") if os.path.isdir(cdir) else (os.makedirs(cdir) or os.path.join(cdir, "plan.json")), "w"))
    t0 = time.time(); abl.NWORK = 4
    abl.prepare_case(case, cdir)
    abl.NWORK = 1
    nf = 0
    with Pool(nproc) as pool:
        for name, res in pool.imap_unordered(job, [(case, v, cdir) for v in uniq]):
            if "FAILED" in res: nf += 1; print("   ", name, res, flush=True)
    shutil.rmtree(os.path.join(cdir, "abl_tables"), ignore_errors=True)
    print(f"== {case['name']}: groups {groups}, {len(uniq)} runs, {nf} failed, {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    for c in quick_cases(1):
        if c["kind"] == "wave" and c["theta"] > 0.5:
            continue                                   # unconverged stress case
        groups, _ = select(c)
        run_case(c, groups, nproc)
    # buffer study: packet moved away from the L1/L2 interface, ghost group only
    for k in (4, 12):
        for th in (0.0, 0.785):
            for off in (0, 4, 8, 16):
                c = P.make_case("packet", k, th, nsteps=1, offset=off, tag="_buf")
                run_case(c, ["ghost_buf"], nproc)
