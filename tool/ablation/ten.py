"""10-step validation of the key one-step findings (nlev = 2, dumps and errors after every base step).

A  recommended set vs production, 10 cases x 6 variants, no oracle tables
B  oracle factorial (KDK only) for packet k8, granule k8, granule k12 at strong gravity
C  reference convergence after 10 steps (k12, strong gravity): Nref -> 2 Nref and nsub 2 -> 4

usage: python ten.py A|B|C [only-substring] [nproc]
"""
import os, sys, json, time, glob, shutil
from multiprocessing import Pool
import abl, quick, problems as P
from quick import DEFAULT
from recommended import REC

OUT = os.path.join(abl.HERE, os.environ.get("ABL_TEN_OUT", "runs_ten_c0"))
# production corrects only before (rare) dumps; we dump every step, so switch the correction off to match production
DEFAULT = dict(DEFAULT, OPT__CORR_AFTER_ALL_SYNC=int(os.environ.get("ABL_TEN_CORR", "0")))
NSTEPS = 10
KEEP = ("prod_DK", "rec_gb4", "KDK_g0r0p0", "KDK_g1r1p1")   # dumps kept for check plots

POT_OPTS = ("POT_FFT_SYMBOL", "POT_STENCIL_ORDER", "OPT__POT_INT_SCHEME")
VARS_A = [
    ("prod_DK", dict(DEFAULT, OPT__ELBDM_KDK=0)),
    ("prod_KDK", dict(DEFAULT, OPT__ELBDM_KDK=1)),
    ("rec_gb4", dict(DEFAULT, **REC, SPEC_INT_GHOST_BOUNDARY=4)),
    ("rec_gb2", dict(DEFAULT, **REC, SPEC_INT_GHOST_BOUNDARY=2)),
    # recommended without the three potential options (KDK + spectral ghosts + order-4 restriction)
    ("rec_nopot", dict(DEFAULT, **{k: v for k, v in REC.items() if k not in POT_OPTS}, SPEC_INT_GHOST_BOUNDARY=4)),
    # recommended without spectral ghosts and order-4 restriction (KDK + potential options, CQuar ghosts, averaging)
    ("rec_nospec", dict(DEFAULT, **{k: v for k, v in REC.items() if k not in ("OPT__FLU_INT_SCHEME", "OPT__RESTRICT_ORDER")})),
]

CASES_A = [("wave", 8, 0.0), ("wave", 8, 0.1), ("packet", 8, 0.0), ("packet", 8, 0.785), ("granule", 8, 0.0),
           ("granule", 8, 0.785), ("packet", 4, 0.785), ("granule", 4, 0.785), ("packet", 12, 0.785), ("granule", 12, 0.785)]
CASES_B = [("packet", 8, 0.785), ("granule", 8, 0.785), ("granule", 12, 0.785)]

CAL = os.path.join(OUT, "G_cal.json")

def theta_max(case, Nref, G):
    """max over the 10 base steps of theta = eta * max|Phi(t)| * dt0 (cheap reference at Nref)."""
    import numpy as np, scipy.fft as sfft
    psi0 = abl.make_psi(case["prob"], Nref); R = abl.Reference(psi0, case["eta"], G)
    nsub = case["ratio"]**case["nlev"]; h = case["dt0"] / nsub; th = []
    for n in range(case["nsteps"] + 1):
        if n:
            for _ in range(nsub): R.step(h)
        ph = sfft.fftn(R.psi, workers=8) / psi0.size
        pot = np.real(sfft.ifftn(abl.pot_hat(ph, case["eta"], G) * psi0.size, workers=8))
        th.append(case["eta"] * np.abs(pot).max() * case["dt0"])
    return max(th), th

def calibrate(case):
    """Largest G with theta_max <= nominal theta over all 10 steps (bisection in log G; GAMER would shrink dt beyond)."""
    import math
    cal = json.load(open(CAL)) if os.path.exists(CAL) else {}
    if case["name"] in cal:
        return cal[case["name"]]["G"]
    tgt, N = case["theta"], case["Nref"] // 2
    hi = case["G"]; lo = hi / 64; hist = []
    m_lo, _ = theta_max(case, N, lo); hist.append((lo, m_lo))
    while m_lo > tgt: lo /= 4; m_lo, _ = theta_max(case, N, lo); hist.append((lo, m_lo))
    for _ in range(9):
        mid = math.sqrt(lo * hi); m, _ = theta_max(case, N, mid); hist.append((mid, m))
        if m > tgt: hi = mid
        else: lo = mid
        if hi / lo < 1.03: break
    G = lo; m, th = theta_max(case, N, G)
    cal[case["name"]] = dict(G=G, G_nominal=case["G"], theta_max=m, theta_steps=th, hist=hist)
    json.dump(cal, open(CAL, "w"), indent=1)
    print(f"   calibrated {case['name']}: G {case['G']:.4g} -> {G:.4g}, theta_max {m:.3f} (theta at t=0 {th[0]:.3f})", flush=True)
    return G

def case_of(kind, k, th, cal=True):
    c = P.make_case(kind, k, th, nsteps=NSTEPS, nlev=2)
    if cal and c["G"] != 0:
        c["G"] = calibrate(c); c["name"] += "_cal"
    return c

_H = {}
def job(arg):
    case, v, cdir = arg
    if case["name"] not in _H:
        _H.clear(); _H[case["name"]] = abl.load_hats(os.path.join(cdir, "reference.npz"), case["Nref"], case["nsteps"] + 1)
    hats = _H[case["name"]]
    ej = os.path.join(cdir, v["name"], "errors.json")
    if os.path.exists(ej) and json.load(open(ej)):
        return v["name"], "cached"
    t0 = time.time()
    rdir = abl.run_gamer(case, v, cdir, hats[0], force=True)
    if not os.path.exists(os.path.join(rdir, "DONE")):
        tail = open(os.path.join(rdir, "log")).read().strip().splitlines()[-3:]
        return v["name"], "FAILED " + " | ".join(tail)[:200]
    rows = abl.evaluate(case, rdir, hats)
    if not rows:
        return v["name"], "FAILED no dumps evaluated"
    json.dump(rows, open(ej, "w"))
    if v["name"] not in KEEP:
        for f in glob.glob(os.path.join(rdir, "Data_*")): os.remove(f)
    return v["name"], f"{time.time()-t0:.0f}s n={len(rows)} fine={rows[-1]['fine_psiL2']:.3e} dmass={rows[-1]['dmass']:.1e}"

def run_case(case, vs, tables, nproc):
    cdir = os.path.join(OUT, ("B_" if tables else "A_") + case["name"])
    t0 = time.time(); abl.NWORK = 4
    abl.prepare_case(case, cdir, tables=tables); abl.NWORK = 1
    print(f"== {os.path.basename(cdir)} G={case['G']:.4g} ref {time.time()-t0:.0f}s", flush=True)
    json.dump([v["name"] for v in vs], open(os.path.join(cdir, "plan.json"), "w"))
    with Pool(nproc) as pool:
        for res in pool.imap_unordered(job, [(case, v, cdir) for v in vs]):
            print("   ", *res, flush=True)
    shutil.rmtree(os.path.join(cdir, "abl_tables"), ignore_errors=True)
    print(f"   done {time.time()-t0:.0f}s, disk free {shutil.disk_usage(OUT).free/1e9:.1f} GB", flush=True)

if __name__ == "__main__":
    part = sys.argv[1]
    only = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    os.makedirs(OUT, exist_ok=True)
    if part == "A":
        for kind, k, th in CASES_A:
            c = case_of(kind, k, th)
            if only and only not in c["name"]: continue
            vs = [dict(name=n, binary="wave_mm_sor", par=dict(p)) for n, p in VARS_A if not (c["G"] == 0 and n == "rec_nopot")]
            run_case(c, vs, tables=False, nproc=nproc)
    elif part == "B":
        for kind, k, th in CASES_B:
            c = case_of(kind, k, th)
            if only and only not in c["name"]: continue
            vs = [v for v in quick.variants(c["G"]) if v["name"].startswith("KDK")]
            for v in vs: v["par"]["OPT__CORR_AFTER_ALL_SYNC"] = DEFAULT["OPT__CORR_AFTER_ALL_SYNC"]
            run_case(c, vs, tables=True, nproc=nproc)
    elif part == "D":
        # potential split over 10 steps on top of the recommended set: how much could a better (quartic/spectral) SOR
        # boundary interpolation gain, compared with the cascaded coarse potential?
        import tcouple as T
        PARTS = {"p00": 0, "p03": 3, "p32": 32, "p35": 35, "p31": 31}
        for kind, k, th in CASES_B:
            c = case_of(kind, k, th)
            if only and only not in c["name"]: continue
            cdir = os.path.join(OUT, "D_" + c["name"]); t0 = time.time()
            abl.NWORK = 4; T.prepare(c, cdir, psi_tables=False); abl.NWORK = 1
            print(f"== {os.path.basename(cdir)} G={c['G']:.4g} tables {time.time()-t0:.0f}s", flush=True)
            vs = [dict(name=f"rec_{n}", binary="wave_mm_sor",
                       par=dict(DEFAULT, **REC, SPEC_INT_GHOST_BOUNDARY=4, ABL_DT_TABLE=c["dt0"] / 4**c["nlev"], ABL_POT_PARTS=p))
                  for n, p in PARTS.items()]
            with Pool(nproc) as pool:
                for res in pool.imap_unordered(job, [(c, v, cdir) for v in vs]):
                    print("   ", *res, flush=True)
            shutil.rmtree(os.path.join(cdir, "abl_tables"), ignore_errors=True)
            print(f"   done {time.time()-t0:.0f}s, disk free {shutil.disk_usage(OUT).free/1e9:.1f} GB", flush=True)
    elif part == "C":
        import numpy as np, scipy.fft as F
        def ref_final(case, Nref, nsub):
            psi0 = abl.make_psi(case["prob"], Nref); Rf = abl.Reference(psi0, case["eta"], case["G"])
            nfin = case["nsteps"] * case["ratio"]**case["nlev"]; h = case["dt0"] / case["ratio"]**case["nlev"] / nsub
            for _ in range(nfin * nsub): Rf.step(h)
            return F.fftn(Rf.psi, workers=8) / psi0.size
        def on_levels(hat, case):
            abl.use_case(case)
            return [abl.eval_box(hat, abl.nlev_cells(l), abl.region(l)[0], abl.region(l)[1] - abl.region(l)[0]) for l in range(case["nlev"] + 1)]
        def rel(A, B):
            return max(np.sqrt(np.sum(np.abs(a - b)**2) / np.sum(np.abs(b)**2)) for a, b in zip(A, B))
        for kind, k, th in [("packet", 12, 0.785), ("granule", 12, 0.785), ("granule", 8, 0.785)]:
            c = case_of(kind, k, th); N = c["Nref"]; t0 = time.time()
            h0, hN, hs = ref_final(c, N, 2), ref_final(c, 2 * N, 2), ref_final(c, N, 4)
            L0, LN, Ls = on_levels(h0, c), on_levels(hN, c), on_levels(hs, c)
            print(f"{c['name']:34s} |ref(N)-ref(2N)| {rel(L0, LN):.1e}  |nsub2-nsub4| {rel(L0, Ls):.1e}  ({time.time()-t0:.0f}s)", flush=True)
