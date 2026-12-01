"""Coarse-potential time coupling under adaptive time stepping.

Per problem and depth (nlev = 1, 2, 3 refined levels), one base step dt0, the same finest dt = dt0/4^nlev, and three
subcycling ratios: 4 (adaptive, default), 2, 1 (shared dt: L0 takes the finest dt, no temporal interpolation).
Potential parts made exact (ABL_POT_PARTS):
   0  none
  17  every parent level's potential exact at its own solve times (L0 FFT + all non-finest fine solves)
      -> removes the coarse-evolution / cascade error, keeps GAMER's temporal interpolation of the parent potential
  19  + coarse potential handed to the fine solves exact at the fine time -> removes the temporal interpolation
  31  all exact (incl. finest-level solve)
Modes: ctx (ghost/restriction real) and iso (ghost/restriction exact; nlev <= 2 only, needs psi tables).
"""
import os, sys, json, time, glob, shutil
from multiprocessing import Pool
import numpy as np, scipy.fft as sfft
import abl, problems as P
from quick import DEFAULT

OUT = os.path.join(abl.HERE, "runs_tcouple")
PARTS = (0, 17, 19, 31)

def prepare(case, cdir, psi_tables):
    """reference + oracle tables of every level at every finest-grid time (common table grid)."""
    abl.use_case(case)
    os.makedirs(cdir, exist_ok=True)
    fn = os.path.join(cdir, "reference.npz"); tdir = os.path.join(cdir, "abl_tables")
    nlev, dt0, nsteps = case["nlev"], case["dt0"], case["nsteps"]
    nfin = nsteps * 4**nlev
    if os.path.exists(fn) and os.path.exists(os.path.join(tdir, "DONE")):
        return abl.load_hats(fn, case["Nref"], nsteps + 1)
    shutil.rmtree(tdir, ignore_errors=True); os.makedirs(tdir)
    psi0 = abl.make_psi(case["prob"], case["Nref"]); R = abl.Reference(psi0, case["eta"], case["G"])
    hdt = dt0 / 4**nlev / case["nsub"]; hats = []
    for n in range(nfin + 1):
        if n > 0:
            for _ in range(case["nsub"]): R.step(hdt)
        ph = sfft.fftn(R.psi, workers=abl.NWORK) / psi0.size
        pph = abl.pot_hat(ph, case["eta"], case["G"])
        for l in range(nlev + 1):
            st, sz = abl.table_box(l, 10)
            hdr = np.array([st, st, st, sz, sz, sz], dtype=np.int64)
            p = np.transpose(abl.eval_box(pph, abl.nlev_cells(l), st, sz), (2, 1, 0)).real
            f = os.path.join(tdir, f"L{l}_pot_{n:05d}.bin")
            with open(f, "wb") as fh: fh.write(hdr.tobytes()); fh.write(np.ascontiguousarray(p).tobytes())
            os.link(f, os.path.join(tdir, f"L{l}_potf_{n:05d}.bin"))
            if psi_tables:
                v = np.transpose(abl.eval_box(ph, abl.nlev_cells(l), st, sz), (2, 1, 0))
                buf = np.empty(v.shape + (2,)); buf[..., 0] = v.real; buf[..., 1] = v.imag
                with open(os.path.join(tdir, f"L{l}_psi_{n:05d}.bin"), "wb") as fh: fh.write(hdr.tobytes()); fh.write(buf.tobytes())
        if n % 4**nlev == 0:
            hats.append(ph)
    abl.save_hats(fn, hats)
    open(os.path.join(tdir, "DONE"), "w").write("")
    return hats

def variants(case):
    nlev, dt0 = case["nlev"], case["dt0"]
    out = []
    for ratio in (4, 2, 1):
        base = dt0 * (ratio / 4.0)**nlev                     # finest dt stays dt0/4^nlev
        nl0 = int(round(dt0 / base))                          # L0 steps per dt0
        for kdk in (1, 0):
            for mode in (("ctx", "iso") if nlev <= 2 else ("ctx",)):
                for parts in PARTS:
                    par = dict(DEFAULT, OPT__ELBDM_KDK=kdk, ABL_DT_BASE=base, ABL_DT_RATIO=ratio, ABL_DT_TABLE=dt0 / 4**nlev,
                               END_STEP=100000, OUTPUT_STEP=nl0, ABL_ORACLE_POT=0, ABL_POT_PARTS=parts,
                               ABL_ORACLE_GHOST=int(mode == "iso"), ABL_ORACLE_RESTRICT=int(mode == "iso"))
                    out.append(dict(name=f"r{ratio}_{'KDK' if kdk else 'DK'}_{mode}_p{parts:02d}", binary="wave_mm_sor", par=par,
                                    ratio=ratio, integ="KDK" if kdk else "DK", mode=mode, parts=parts))
    return out

_H = {}
def job(arg):
    case, v, cdir = arg
    if case["name"] not in _H:
        _H.clear(); _H[case["name"]] = abl.load_hats(os.path.join(cdir, "reference.npz"), case["Nref"], case["nsteps"] + 1)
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
    return v["name"], f"fine={rows[-1]['fine_psiL2']:.3e}"

def cases():
    out = []
    for kind, k, th in (("granule", 4, 0.785), ("granule", 12, 0.785), ("packet", 4, 0.785), ("packet", 12, 0.785), ("granule", 4, 0.1)):
        for nlev in (1, 2, 3):
            c = P.make_case(kind, k, th, nsteps=1, nlev=nlev); c["nsub"] = 2
            out.append(c)
    return out

if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    only = sys.argv[2] if len(sys.argv) > 2 else None
    for c in cases():
        if only and only not in c["name"]:
            continue
        cdir = os.path.join(OUT, c["name"]); t0 = time.time()
        abl.NWORK = 4; prepare(c, cdir, psi_tables=c["nlev"] <= 2); abl.NWORK = 1
        vs = variants(c); nf = 0
        json.dump([{k: v[k] for k in ("name", "ratio", "integ", "mode", "parts")} for v in vs], open(os.path.join(cdir, "plan.json"), "w"))
        with Pool(nproc) as pool:
            for name, res in pool.imap_unordered(job, [(c, v, cdir) for v in vs]):
                if "FAILED" in res: nf += 1; print("   ", name, res, flush=True)
        shutil.rmtree(os.path.join(cdir, "abl_tables"), ignore_errors=True)
        print(f"== {c['name']}: {len(vs)} runs, {nf} failed, {time.time()-t0:.0f}s", flush=True)
