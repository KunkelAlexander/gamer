"""Convergence of the spectral reference: Nref -> 2 Nref and nsub -> 2 nsub, compared at GAMER cell centres of all levels."""
import numpy as np, scipy.fft as F, time, sys, abl, problems as P

def ref_final(case, Nref, nsub):
    psi0 = abl.make_psi(case["prob"], Nref)
    R = abl.Reference(psi0, case["eta"], case["G"])
    nfin = case["nsteps"] * case["ratio"]**case["nlev"]; h = case["dt0"] / case["ratio"]**case["nlev"] / nsub
    for _ in range(nfin * nsub): R.step(h)
    return F.fftn(R.psi, workers=4) / psi0.size

def on_levels(hat, case):
    abl.use_case(case); out = []
    for l in range(case["nlev"] + 1):
        a, b = abl.region(l)
        out.append(abl.eval_box(hat, abl.nlev_cells(l), a, b - a))
    return out

def rel(A, B):
    return max(np.sqrt(np.sum(np.abs(a - b)**2) / np.sum(np.abs(b)**2)) for a, b in zip(A, B))

def tail(hat, frac=0.75):
    N = hat.shape[0]; m = np.abs(F.fftfreq(N) * N); M = np.maximum.reduce(np.meshgrid(m, m, m, indexing="ij"))
    return np.abs(hat[M >= frac * N / 2]).max() / np.abs(hat).max()

for kind, k, th in [("wave", 12, 0.785), ("granule", 12, 0.785), ("packet", 12, 0.785), ("granule", 4, 0.785), ("wave", 4, 0.1)]:
    c = P.make_case(kind, k, th, nsteps=1); N = c["Nref"]
    t0 = time.time()
    h0 = ref_final(c, N, 2); hN = ref_final(c, 2 * N, 2); hs = ref_final(c, N, 4)
    L0, LN, Ls = on_levels(h0, c), on_levels(hN, c), on_levels(hs, c)
    print(f"{c['name']:32s} Nref {N}: |ref(N)-ref(2N)| {rel(L0, LN):.1e}  |nsub2-nsub4| {rel(L0, Ls):.1e}  "
          f"spectral tail(|m|>3N/8) t=0 {tail(F.fftn(abl.make_psi(c['prob'], N))/N**3):.1e} t=end {tail(h0):.1e}  ({time.time()-t0:.0f}s)", flush=True)
