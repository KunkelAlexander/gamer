"""Error budget from the oracle factorial: exact Shapley decomposition over {ghost, restrict, pot}.

e(S) = psi L2 error with the components in S replaced by the oracle.
phi_f = sum_{S without f} |S|!(n-|S|-1)!/n! * ( e(S) - e(S u {f}) )     (error removed by making f exact)
e(empty) = floor + sum_f phi_f, floor = e(all oracles) = propagator + time-splitting error.
"""
import os, json, glob, itertools, math
import numpy as np

COMP = ("ghost", "restrict", "pot")
KEY = {"ghost": "g", "restrict": "r", "pot": "p"}

def load_case(cdir, metric="psiL2", step=-1):
    out = {}
    for f in glob.glob(os.path.join(cdir, "*", "errors.json")):
        name = os.path.basename(os.path.dirname(f))
        rows = json.load(open(f))
        r = rows[step] if step == -1 else next((x for x in rows if x["step"] == step), None)
        if r is not None:
            out[name] = r[metric]
    return out

def shapley(errs, integ, comps):
    """errs: {variant name: error}; comps: tuple of component names that vary (pot omitted without gravity)."""
    def e(S):
        bits = {c: (1 if c in S else 0) for c in COMP}
        return errs.get(f"{integ}_g{bits['ghost']}r{bits['restrict']}p{bits['pot']}")
    n = len(comps)
    phi = {}
    for f in comps:
        others = [c for c in comps if c != f]
        tot = 0.0
        for k in range(len(others) + 1):
            for S in itertools.combinations(others, k):
                w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                a, b = e(S), e(S + (f,))
                if a is None or b is None:
                    return None
                tot += w * (a - b)
        phi[f] = tot
    phi["floor"] = e(tuple(comps))
    phi["total"] = e(())
    return phi

def budget(cdir, G, metric="fine_psiL2", step=-1):
    errs = load_case(cdir, metric, step)
    comps = COMP if G != 0 else ("ghost", "restrict")
    return {integ: shapley(errs, integ, comps) for integ in ("DK", "KDK")}
