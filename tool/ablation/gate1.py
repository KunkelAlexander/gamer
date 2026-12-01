"""Gate 1: all-oracle AMR == uniform-grid propagator error per level (no gravity and gravity+oracle pot)."""
import numpy as np, abl, os, json, time
CFL = 0.2546479089 * 10.0 / 32**2      # eta=10, h=1/32
def show(tag, rows, keys=("psiL2", "L0_psiL2", "L1_psiL2", "band_psiL2", "int_psiL2", "dmass")):
    r = rows[-1]; print(f"{tag:<28}" + " ".join(f"{k}={r.get(k, np.nan):.3e}" for k in keys))
for G in (0.0, 20.0):
    prob = {"a0": 1.0, "waves": [{"A": 0.3, "m": (3, -2, 1), "ph": 0.4}], "gauss": [{"A": 0.8, "c": (0.5, 0.5, 0.5), "s": 0.07}]}
    base = dict(eta=10.0, G=G, ratio=4, Nref=64, nsub=2, prob=prob)
    orc = {"ABL_ORACLE_GHOST": 1, "ABL_ORACLE_RESTRICT": 1, "ABL_ORACLE_POT": 1 if G else 0}
    amr = dict(base, name=f"g1_amr_G{G:g}", nlev=1, dt0=CFL, nsteps=1)
    hats, times = abl.setup_case_reference(amr, os.path.join(abl.HERE, "runs_gate", amr["name"]))
    for v in [dict(name="default", binary="wave_mm_sor"), dict(name="oracle", binary="wave_mm_sor", par=orc)]:
        t0 = time.time(); r = abl.run_gamer(amr, v, os.path.join(abl.HERE, "runs_gate", amr["name"]), hats, times)
        show(f"G={G:g} AMR {v['name']} ({time.time()-t0:.1f}s)", abl.evaluate(amr, r, hats, times))
    for N, nst, dt in ((32, 1, CFL), (64, 4, CFL / 4)):
        u = dict(base, name=f"g1_uni{N}_G{G:g}", nlev=0, N0=N, dt0=dt, nsteps=nst)
        h2, t2 = abl.setup_case_reference(u, os.path.join(abl.HERE, "runs_gate", u["name"]))
        for v in [dict(name="plain", binary="wave_mm_sor"), dict(name="oraclepot", binary="wave_mm_sor", par={"ABL_ORACLE_POT": 1 if G else 0})]:
            r = abl.run_gamer(u, v, os.path.join(abl.HERE, "runs_gate", u["name"]), h2, t2)
            show(f"G={G:g} uniform {N} {v['name']}", abl.evaluate(u, r, h2, t2), keys=("psiL2", "dmass"))
