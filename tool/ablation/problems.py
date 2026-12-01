"""Test problems of the one-step ablation campaign (all band-limited, periodic unit box, eta = 10)."""
import numpy as np, scipy.fft as sfft, abl

ETA = 10.0
CFL_FAC = 0.2 * 4.0 / np.pi          # GramFE dt = DT__FLUID(0.2) * 4/pi * eta * h^2  (production DT__FLUID)
OBLIQUE = {2: (2, 1, 0), 4: (3, 2, 1), 8: (6, 4, 2), 12: (10, 6, 3), 16: (13, 8, 4)}

def dt_cfl(N0=32, eta=ETA):
    return CFL_FAC * eta / N0**2

def prob_def(kind, k, seed=1):
    if kind == "wave":       # constant + one oblique plane wave filling the box
        return {"a0": 1.0, "waves": [{"A": 0.5, "m": OBLIQUE[k], "ph": 0.3}]}
    if kind == "packet":     # constant + Gaussian packet straddling the L1/L2 boundary (x = 0.375), moving inward
        m = OBLIQUE[k]
        return {"a0": 1.0, "gauss": [{"A": 1.0, "c": (0.375, 0.5, 0.5), "s": 0.045, "m": m}]}
    if kind == "granule":    # halo-like: core + localised random-wave interference field (vortices allowed)
        return {"a0": 1.0, "waves": abl.random_waves(seed, k, 12, 1.0), "env": {"c": (0.5, 0.5, 0.5), "s": 0.08},
                "gauss": [{"A": 1.5, "c": (0.5, 0.5, 0.5), "s": 0.06}]}
    raise ValueError(kind)

def nref_for(k):
    return 64 if k <= 4 else 128

def max_pot_G1(prob, Nref):
    psi = abl.make_psi(prob, Nref)
    ph = sfft.fftn(psi) / psi.size
    pot = np.real(sfft.ifftn(abl.pot_hat(ph, ETA, 1.0) * psi.size))
    return np.abs(pot).max()

def make_case(kind, k, theta, nsteps=1, nlev=2, dtfac=1.0, ratio=4, seed=1, tag="", offset=0):
    prob = prob_def(kind, k, seed)
    if offset:   # move the packet inward (+x) by `offset` L2 cells: distance of the feature from the L1/L2 interface
        g = dict(prob["gauss"][0]); g["c"] = (g["c"][0] + offset / (32 * 4), g["c"][1], g["c"][2]); prob["gauss"] = [g]
        tag = tag + f"_off{offset}"
    Nref = nref_for(k)
    dt0 = dt_cfl() * dtfac
    G = 0.0 if theta == 0 else theta / (ETA * max_pot_G1(prob, Nref) * dt0)
    name = f"{kind}_k{k}_th{theta:g}_L{nlev}_n{nsteps}_dt{dtfac:g}{tag}"
    return dict(name=name, kind=kind, k=k, theta=theta, nlev=nlev, eta=ETA, G=G, dt0=dt0, ratio=ratio,
                nsteps=nsteps, Nref=Nref, nsub=2, prob=prob)
