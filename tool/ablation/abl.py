"""One-step error-budget campaign for GAMER ELBDM (AMR + self-gravity).

Pieces:
  * problems      : band-limited 3D ICs (constant + plane waves + Gaussians) on a periodic unit box
  * Reference     : double-precision spectral solver (4th-order Yoshida composition of Strang K/2 D K/2,
                    exact kinetic propagator, FFT Poisson, zero-mean potential gauge) with states at every
                    finest-level time; exact Fourier evaluation at any level's cell centres
  * GAMER I/O     : UM_IC + Input__UM_IC_RefineRegion (static nested boxes), oracle tables, Input__Parameter
  * metrics       : per-level leaf errors vs the reference, interface band vs interior

Geometry: base N0^3 (N0 = 32), level l covers the centred cube of 32 level-l cells (UM_IC "skip 1 patch" nesting),
i.e. [0.25,0.75]^3 on L1, [0.375,0.625]^3 on L2, ... Equation (GAMER ELBDM, eta = ELBDM_MASS/ELBDM_PLANCK_CONST):
  i dpsi/dt = -1/(2 eta) lap psi + eta Phi psi,   lap Phi = 4 pi G (|psi|^2 - mean)
"""
import os, json, shutil, subprocess, time, glob
import numpy as np
import scipy.fft as sfft

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BIN = os.environ.get("GAMER_ABL_BIN", os.path.join(ROOT, "gamer_wt_abl", "binabl"))     # GAMER binaries
SPEC_TABLES = os.environ.get("GAMER_ABL_SPECTABLES", os.path.join(ROOT, "toy_models", "gamer_accuracy", "tables"))  # spectral-interp tables
N0 = 32          # base resolution
REG = 32         # cells per dimension of every refined level's region
NWORK = 4        # FFT threads

# ----------------------------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------------------------
def use_case(case):
    """set the module geometry from a case (base resolution N0)"""
    global N0
    N0 = case.get("N0", 32)

def nlev_cells(l):
    return N0 << l

def region(l):
    """[start, stop) in level-l cell indices of the refined region of level l (same in x, y, z)."""
    if l == 0:
        return 0, N0
    c = nlev_cells(l) // 2 - REG // 2
    return c, c + REG

def table_box(l, margin=16):
    if l == 0:
        return 0, N0
    a, b = region(l)
    return a - margin, b - a + 2 * margin   # start, size

# ----------------------------------------------------------------------------------------------------------------
# problems: return psi sampled on the Nref^3 reference grid (band-limited by construction / resolution)
# ----------------------------------------------------------------------------------------------------------------
def grid(Nref):
    x = np.arange(Nref) / Nref            # FFT nodes: fhat[m] then represents sum_m fhat[m] exp(2 pi i m x)
    return np.meshgrid(x, x, x, indexing="ij")   # X[i,j,k] with i<->x ; arrays are stored [x,y,z] internally

def periodic_gauss(X, c, s):
    """sum over nearest periodic images of exp(-|x-c|^2/(2 s^2))"""
    g = 1.0
    for d, Xd in enumerate(X):
        dd = (Xd - c[d] + 0.5) % 1.0 - 0.5
        g = g * np.exp(-dd**2 / (2 * s * s))
    return g

def make_psi(prob, Nref):
    X = grid(Nref)
    psi = np.full(X[0].shape, prob.get("a0", 1.0), dtype=np.complex128)
    wsum = np.zeros(X[0].shape, dtype=np.complex128)
    for pw in prob.get("waves", []):                       # {"A":..., "m":(mx,my,mz) integer, "ph":...}
        m = pw["m"]
        wsum += pw["A"] * np.exp(1j * (2 * np.pi * (m[0] * X[0] + m[1] * X[1] + m[2] * X[2]) + pw.get("ph", 0.0)))
    if "env" in prob:                                      # localise the wave field: {"c":(x,y,z), "s":...}
        wsum *= periodic_gauss(X, prob["env"]["c"], prob["env"]["s"])
    psi += wsum
    for g in prob.get("gauss", []):                        # {"A":..., "c":(x,y,z), "s":..., "m":(kx,ky,kz) momentum in modes}
        env = g["A"] * periodic_gauss(X, g["c"], g["s"])
        m = g.get("m", (0, 0, 0))
        psi += env * np.exp(1j * 2 * np.pi * (m[0] * X[0] + m[1] * X[1] + m[2] * X[2]))
    return psi

def random_waves(seed, kmag, n, A, spread=0.15):
    """n random plane waves with |m| ~ kmag (integer vectors), random phases."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        v = rng.normal(size=3); v /= np.linalg.norm(v)
        m = np.round(v * kmag * (1 + spread * rng.normal())).astype(int)
        if np.any(m != 0):
            out.append({"A": A / np.sqrt(n), "m": tuple(int(t) for t in m), "ph": float(rng.uniform(0, 2 * np.pi))})
    return out

# ----------------------------------------------------------------------------------------------------------------
# spectral reference
# ----------------------------------------------------------------------------------------------------------------
class Reference:
    def __init__(self, psi0, eta, G, Lbox=1.0):
        self.N = psi0.shape[0]; self.eta = eta; self.G = G
        m = sfft.fftfreq(self.N) * self.N
        kx, ky, kz = np.meshgrid(*(2 * np.pi * m / Lbox,) * 3, indexing="ij")
        self.k2 = kx**2 + ky**2 + kz**2
        self.k2inv = np.where(self.k2 > 0, 1.0 / np.where(self.k2 > 0, self.k2, 1.0), 0.0)
        self.psi = psi0.copy()
        self.t = 0.0

    def potential(self, psi=None):
        psi = self.psi if psi is None else psi
        if self.G == 0.0:
            return np.zeros(psi.shape)
        rho = np.abs(psi)**2
        rhok = sfft.fftn(rho - rho.mean(), workers=NWORK)
        return np.real(sfft.ifftn(-4 * np.pi * self.G * rhok * self.k2inv, workers=NWORK))

    def _strang(self, h):
        if self.G != 0.0:
            self.psi *= np.exp(-1j * self.eta * self.potential() * (0.5 * h))
        pk = sfft.fftn(self.psi, workers=NWORK)
        pk *= np.exp(-1j * self.k2 * h / (2 * self.eta))
        self.psi = sfft.ifftn(pk, workers=NWORK)
        if self.G != 0.0:
            self.psi *= np.exp(-1j * self.eta * self.potential() * (0.5 * h))

    def step(self, h):
        """4th-order Yoshida composition of Strang steps (exact without gravity)."""
        if self.G == 0.0:
            self._strang(h)
        else:
            w1 = 1.0 / (2 - 2**(1 / 3)); w0 = 1 - 2 * w1
            self._strang(w1 * h); self._strang(w0 * h); self._strang(w1 * h)
        self.t += h

def run_reference(psi0, eta, G, times, nsub):
    """Advance through the sorted list `times` (multiples of the finest dt) with nsub substeps per finest dt.
    Returns {round(t,15): psi_hat (normalised FFT)}."""
    ref = Reference(psi0, eta, G)
    out = {}
    N3 = psi0.size
    out[0] = sfft.fftn(ref.psi, workers=NWORK) / N3
    for i in range(1, len(times)):
        h = (times[i] - times[i - 1]) / nsub
        for _ in range(nsub):
            ref.step(h)
        out[i] = sfft.fftn(ref.psi, workers=NWORK) / N3
    return out

def pot_hat(psi_hat, eta, G):
    if G == 0.0:
        return np.zeros_like(psi_hat)
    N = psi_hat.shape[0]
    psi = sfft.ifftn(psi_hat * psi_hat.size, workers=NWORK)
    rho = np.abs(psi)**2
    m = sfft.fftfreq(N) * N
    kx, ky, kz = np.meshgrid(*(2 * np.pi * m,) * 3, indexing="ij")
    k2 = kx**2 + ky**2 + kz**2
    rhok = sfft.fftn(rho - rho.mean(), workers=NWORK) / rho.size
    return np.where(k2 > 0, -4 * np.pi * G * rhok / np.where(k2 > 0, k2, 1.0), 0.0)

def fourier_eval_box(fhat, Nl, start, size):
    """Exact band-limited evaluation of sum_m fhat[m] exp(2 pi i m.x) at the level cell centres
    x = (start + i + 0.5)/Nl, i in [0,size) for every dimension (fhat stored [mx,my,mz]).
    Returns array [x,y,z]. The Nyquist plane is dropped (must be negligible)."""
    N = fhat.shape[0]
    m = sfft.fftfreq(N) * N
    keep = np.abs(m) < N // 2
    E = []
    for d in range(3):
        st, sz = (start[d], size[d]) if np.ndim(start) else (start, size)
        x = (st + np.arange(sz) + 0.5) / Nl
        E.append(np.exp(2j * np.pi * np.outer(x, m[keep])))
    A = fhat[np.ix_(keep, keep, keep)]
    A = np.tensordot(A, E[2], axes=([2], [1]))           # [mx,my,z]
    A = np.tensordot(A, E[1], axes=([1], [1]))           # [mx,z,y]
    A = np.tensordot(A, E[0], axes=([0], [1]))           # [z,y,x]
    return np.transpose(A, (2, 1, 0))                    # [x,y,z]

# ----------------------------------------------------------------------------------------------------------------
# GAMER inputs
# ----------------------------------------------------------------------------------------------------------------
BASE_PAR = {
    "BOX_SIZE": 1.0, "NX0_TOT_X": N0, "NX0_TOT_Y": N0, "NX0_TOT_Z": N0, "OMP_NTHREAD": 1,
    "TESTPROB_ID": 0, "OPT__UNIT": 0,
    **{f"OPT__BC_FLU_{s}": 1 for s in ("XM", "XP", "YM", "YP", "ZM", "ZP")}, "OPT__BC_POT": 1,
    "ELBDM_PLANCK_CONST": 1.0, "ELBDM_LAMBDA": 0.0, "ELBDM_BASE_SPECTRAL": 0,
    "OPT__DT_LEVEL": 3, "DT__SYNC_PARENT_LV": 0.0, "DT__SYNC_CHILDREN_LV": 0.0, "AUTO_REDUCE_DT": 0,
    "OPT__RECORD_DT": 1, "REGRID_COUNT": 100000000, "FLAG_BUFFER_SIZE": -1,
    "OPT__FLAG_RHO": 0, "OPT__FLAG_INTERFERENCE": 0, "OPT__FLAG_SPECTRAL": 0, "OPT__FLAG_USER": 0,
    "OPT__INIT": 3, "OPT__UM_IC_LEVEL": 0, "OPT__UM_IC_FORMAT": 1, "OPT__UM_IC_FLOAT8": 1,
    "OPT__UM_IC_DOWNGRADE": 0, "OPT__UM_IC_REFINE": 0, "OPT__UM_IC_LOAD_NRANK": 1, "OPT__INIT_RESTRICT": 1,
    "OPT__FIXUP_FLUX": 1, "OPT__FIXUP_RESTRICT": 1, "OPT__CORR_AFTER_ALL_SYNC": 0, "OPT__NORMALIZE_PASSIVE": 0,
    "OPT__INT_TIME": 1, "OPT__INT_PHASE": 1, "OPT__RES_PHASE": 0, "OPT__FLU_INT_SCHEME": 6, "OPT__REF_FLU_INT_SCHEME": 6,
    "OPT__POT_INT_SCHEME": 4, "OPT__RHO_INT_SCHEME": 4, "OPT__GRA_INT_SCHEME": 4, "OPT__REF_POT_INT_SCHEME": 4,
    "INT_MONO_COEFF": 2.0, "SPEC_INT_TABLE_PATH": "./",
    "OPT__ELBDM_KDK": 1, "OPT__INT_KICK_REMOVAL": 0,
    "OPT__SELF_GRAVITY": 1, "OPT__EXT_POT": 0, "OPT__EXT_ACC": 0, "NEWTON_G": 1.0,
    "SOR_OMEGA": -1.0, "SOR_MAX_ITER": -1, "SOR_MIN_ITER": -1, "MG_MAX_ITER": -1, "MG_NPRE_SMOOTH": -1,
    "MG_NPOST_SMOOTH": -1, "MG_TOLERATED_ERROR": -1.0, "OPT__GRA_P5_GRADIENT": 0,
    "OPT__OUTPUT_TOTAL": 1, "OPT__OUTPUT_PART": 0, "OPT__OUTPUT_USER": 0, "OPT__OUTPUT_BASEPS": 0,
    "OPT__OUTPUT_POT": 1, "OPT__OUTPUT_MODE": 1, "OUTPUT_STEP": 1, "OUTPUT_DT": 1.0, "OUTPUT_DIR": ".",
    "OPT__VERBOSE": 0, "OPT__RECORD_NOTE": 1, "OPT__RECORD_UNPHY": 0, "OPT__RECORD_MEMORY": 0,
    "OPT__RECORD_PERFORMANCE": 0, "OPT__MANUAL_CONTROL": 0, "OPT__CK_CONSERVATION": 1, "OPT__CK_MEMFREE": 0,
    "OPT__TIMING_BARRIER": 0, "OPT__PATCH_COUNT": 1, "OPT__REUSE_MEMORY": 0, "OPT__MEMORY_POOL": 0,
}

def write_par(path, par):
    with open(path, "w") as f:
        for k, v in par.items():
            f.write(f"{k:<32}{v}\n")

def write_umic(rundir, psi_hat, nlev, hybrid_fluid_levels=0):
    """UM_IC (float64, [var][z][y][x] per level, levels 0..nlev concatenated) + refine region."""
    with open(os.path.join(rundir, "UM_IC"), "wb") as f:
        for l in range(nlev + 1):
            a, b = region(l)
            v = fourier_eval_box(psi_hat, nlev_cells(l), a, b - a)        # [x,y,z]
            v = np.transpose(v, (2, 1, 0))                                # [z,y,x]
            if l < hybrid_fluid_levels:
                arrs = [np.abs(v)**2, np.unwrap(np.angle(v), axis=2)]     # density, phase (vortex-free ICs only)
            else:
                arrs = [v.real, v.imag]
            for a_ in arrs:
                f.write(np.ascontiguousarray(a_, dtype=np.float64).tobytes())
    with open(os.path.join(rundir, "Input__UM_IC_RefineRegion"), "w") as f:
        f.write("# dLv NP_Skip_xL NP_Skip_xR NP_Skip_yL NP_Skip_yR NP_Skip_zL NP_Skip_zR\n")
        for l in range(1, nlev + 1):
            f.write(f"{l} 1 1 1 1 1 1\n")

def write_tables(tdir, ref_hats, times, eta, G, nlev, dt0, ratio):
    """Oracle tables L<l>_<psi|pot>_<n>.bin for every level-l time n*dt_l."""
    os.makedirs(tdir, exist_ok=True)
    tindex = {round(t / dt0 * ratio**nlev): i for i, t in enumerate(times)}   # finest-step index -> list index
    for l in range(nlev + 1):
        st, sz = table_box(l)
        stride = ratio**(nlev - l)
        nmax = (len(times) - 1) // stride
        for n in range(nmax + 1):
            ph = ref_hats[tindex[n * stride]]
            hdr = np.array([st, st, st, sz, sz, sz], dtype=np.int64)
            v = np.transpose(fourier_eval_box(ph, nlev_cells(l), st, sz), (2, 1, 0))
            buf = np.empty(v.shape + (2,)); buf[..., 0] = v.real; buf[..., 1] = v.imag
            with open(os.path.join(tdir, f"L{l}_psi_{n:05d}.bin"), "wb") as f:
                f.write(hdr.tobytes()); f.write(buf.tobytes())
            if G != 0.0:
                p = np.transpose(fourier_eval_box(pot_hat(ph, eta, G), nlev_cells(l), st, sz), (2, 1, 0)).real
                with open(os.path.join(tdir, f"L{l}_pot_{n:05d}.bin"), "wb") as f:
                    f.write(hdr.tobytes()); f.write(np.ascontiguousarray(p).tobytes())

# ----------------------------------------------------------------------------------------------------------------
# reading GAMER dumps
# ----------------------------------------------------------------------------------------------------------------
def load_dump(path):
    import h5py
    f = h5py.File(path, "r")
    ki = f["Info/KeyInfo"][()]
    nlev = int(ki["NLevel"]); npatch = np.array(ki["NPatch"])[:nlev]
    t = float(np.array(ki["Time"])[0])
    cs = np.array(ki["CellScale"], int)
    corner = f["Tree/Corner"][()]; son = f["Tree/Son"][()]
    gd = f["GridData"]
    if "Real" in gd:
        psi = gd["Real"][()] + 1j * gd["Imag"][()]
    else:   # hybrid: dens / phase on fluid levels, real / imag stored as Dens/Phase? (handled by caller)
        psi = np.sqrt(np.maximum(gd["Dens"][()], 0)) * np.exp(1j * gd["Phase"][()])
    pot = gd["Pote"][()] if "Pote" in gd else None
    lv = np.repeat(np.arange(nlev), npatch)
    out = dict(t=t, lv=lv, corner=corner, son=son, psi=psi, pot=pot, cs=cs, npatch=npatch)
    f.close()
    return out

def level_arrays(d, l):
    """Assemble level-l data on its bounding box: returns start(3), psi[x,y,z], pot, leafmask, have."""
    sel = np.where(d["lv"] == l)[0]
    if sel.size == 0:
        return None
    ijk = d["corner"][sel] // d["cs"][l]                      # cell index of patch corner (x,y,z)
    st = ijk.min(0); en = ijk.max(0) + 8
    sz = en - st
    psi = np.zeros(sz, complex); pot = np.zeros(sz); leaf = np.zeros(sz, bool); have = np.zeros(sz, bool)
    for p, c in zip(sel, ijk):
        s = tuple(slice(c[q] - st[q], c[q] - st[q] + 8) for q in range(3))
        psi[s] = np.transpose(d["psi"][p], (2, 1, 0))
        if d["pot"] is not None:
            pot[s] = np.transpose(d["pot"][p], (2, 1, 0))
        leaf[s] = d["son"][p] == -1
        have[s] = True
    return dict(start=st, size=sz, psi=psi, pot=pot, leaf=leaf, have=have)

def interface_distance(l, nlev, st, sz):
    """For level-l cells of the box: distance (in level-l cells) to the nearest coarse-fine boundary
    (outer boundary of region l if l>0, inner boundary of region l+1 if l<nlev)."""
    idx = [st[q] + np.arange(sz[q]) + 0.5 for q in range(3)]
    I = np.meshgrid(*idx, indexing="ij")
    big = 1e9
    dist = np.full(sz, big)
    if l > 0:
        a, b = region(l)
        din = np.minimum.reduce([np.minimum(I[q] - a, b - I[q]) for q in range(3)])   # >0 inside
        dist = np.minimum(dist, np.abs(din))
    if l < nlev:
        a, b = region(l + 1); a, b = a / 2, b / 2
        dout = np.minimum.reduce([np.minimum(I[q] - a, b - I[q]) for q in range(3)])
        dist = np.minimum(dist, np.abs(dout))
    return dist

def errors(d, psi_hat, eta, G, nlev, band=4, align=False):
    """Leaf errors of a GAMER dump vs the reference spectrum at the same time."""
    rows = {}
    num = den = 0.0; numI = denI = 0.0; numB = denB = 0.0
    fnum = fden = 0.0; fnumB = fdenB = 0.0; fnumI = fdenI = 0.0   # fine levels (l >= 1) only
    frn = frd = 0.0; fdn = 0.0                                     # fine density; fine psi with per-level mean phase removed
    mass = mass_ref = 0.0; numrho = denrho = 0.0
    cache = {}; ecache = {}
    for l in range(nlev + 1):
        A = level_arrays(d, l)
        if A is None:
            continue
        ref = eval_box(psi_hat, nlev_cells(l), A["start"], A["size"], cache=ecache)
        cache[l] = (A, ref)
    # global phase alignment (gauge) using all leaves
    zc = 0.0
    for l, (A, ref) in cache.items():
        w = (1.0 / nlev_cells(l))**3
        m = A["leaf"]
        zc += w * np.sum(np.conj(A["psi"][m]) * ref[m])
    rot = np.exp(1j * np.angle(zc)) if align else 1.0
    for l, (A, ref) in cache.items():
        w = (1.0 / nlev_cells(l))**3
        m = A["leaf"]
        g = A["psi"] * rot
        e2 = np.abs(g - ref)**2; r2 = np.abs(ref)**2
        dist = interface_distance(l, nlev, A["start"], A["size"])
        mb = m & (dist <= band); mi = m & (dist > band)
        rows[f"L{l}_psiL2"] = float(np.sqrt(e2[m].sum() / max(r2[m].sum(), 1e-300)))
        rows[f"L{l}_band_psiL2"] = float(np.sqrt(e2[mb].sum() / max(r2[mb].sum(), 1e-300))) if mb.any() else np.nan
        rows[f"L{l}_int_psiL2"] = float(np.sqrt(e2[mi].sum() / max(r2[mi].sum(), 1e-300))) if mi.any() else np.nan
        rows[f"L{l}_maxabs"] = float(np.sqrt(e2[m].max())) if m.any() else np.nan
        num += w * e2[m].sum(); den += w * r2[m].sum()
        numB += w * e2[mb].sum(); denB += w * r2[mb].sum()
        numI += w * e2[mi].sum(); denI += w * r2[mi].sum()
        if l >= 1:
            rr_ = np.abs(ref[m])**2; rg_ = np.abs(g[m])**2
            frn += w * ((rg_ - rr_)**2).sum(); frd += w * (rr_**2).sum()
            zl = np.sum(np.conj(g[m]) * ref[m]); gl = g[m] * np.exp(1j * np.angle(zl))
            fdn += w * (np.abs(gl - ref[m])**2).sum()
            fnum += w * e2[m].sum(); fden += w * r2[m].sum()
            fnumB += w * e2[mb].sum(); fdenB += w * r2[mb].sum()
            fnumI += w * e2[mi].sum(); fdenI += w * r2[mi].sum()
        rho = np.abs(A["psi"])**2; rr = np.abs(ref)**2
        mass += w * rho[m].sum(); mass_ref += w * rr[m].sum()
        numrho += w * ((rho - rr)**2)[m].sum(); denrho += w * (rr**2)[m].sum()
    rows.update(psiL2=float(np.sqrt(num / den)), band_psiL2=float(np.sqrt(numB / max(denB, 1e-300))),
                int_psiL2=float(np.sqrt(numI / max(denI, 1e-300))), rhoL2=float(np.sqrt(numrho / denrho)),
                dmass=float(mass / mass_ref - 1.0), gauge_phase=float(np.angle(zc)),
                fine_psiL2=float(np.sqrt(fnum / max(fden, 1e-300))), fine_band_psiL2=float(np.sqrt(fnumB / max(fdenB, 1e-300))),
                fine_int_psiL2=float(np.sqrt(fnumI / max(fdenI, 1e-300))),
                fine_rhoL2=float(np.sqrt(frn / max(frd, 1e-300))), fine_psiL2_dephased=float(np.sqrt(fdn / max(fden, 1e-300))))
    return rows, cache

# ----------------------------------------------------------------------------------------------------------------
# fast evaluation of the reference on a whole level grid (cell centres (i+0.5)/Nl)
# ----------------------------------------------------------------------------------------------------------------
def eval_level(fhat, Nl):
    N = fhat.shape[0]
    M = max(N, Nl)
    m = (sfft.fftfreq(N) * N).astype(int)
    keep = np.abs(m) < N // 2
    mk = m[keep]
    sh = np.exp(2j * np.pi * mk * 0.5 / Nl)
    H = np.zeros((M, M, M), complex)
    ix = np.ix_(mk % M, mk % M, mk % M)
    H[ix] = fhat[np.ix_(keep, keep, keep)] * sh[:, None, None] * sh[None, :, None] * sh[None, None, :]
    g = sfft.ifftn(H, workers=NWORK) * M**3
    st = M // Nl
    return g[::st, ::st, ::st]

def eval_box(fhat, Nl, start, size, cache=None):
    """reference on the box start..start+size (level-l cell indices, periodic wrap)."""
    if Nl <= 256:
        key = (id(fhat), Nl)
        if cache is not None and key in cache:
            full = cache[key]
        else:
            full = eval_level(fhat, Nl)
            if cache is not None:
                cache[key] = full
        st = np.broadcast_to(np.asarray(start), (3,)); sz = np.broadcast_to(np.asarray(size), (3,))
        idx = [(st[q] + np.arange(sz[q])) % Nl for q in range(3)]
        return full[np.ix_(*idx)]
    return fourier_eval_box(fhat, Nl, start, size)

def write_tables_at(tdir, l, n, psi_hat, G, eta, margin=10):
    st, sz = table_box(l, margin)
    hdr = np.array([st, st, st, sz, sz, sz], dtype=np.int64)
    v = np.transpose(eval_box(psi_hat, nlev_cells(l), st, sz), (2, 1, 0))
    buf = np.empty(v.shape + (2,)); buf[..., 0] = v.real; buf[..., 1] = v.imag
    with open(os.path.join(tdir, f"L{l}_psi_{n:05d}.bin"), "wb") as f:
        f.write(hdr.tobytes()); f.write(buf.tobytes())
    if G != 0.0:
        p = np.transpose(eval_box(pot_hat(psi_hat, eta, G), nlev_cells(l), st, sz), (2, 1, 0)).real
        with open(os.path.join(tdir, f"L{l}_pot_{n:05d}.bin"), "wb") as f:
            f.write(hdr.tobytes()); f.write(np.ascontiguousarray(p).tobytes())

def write_pot_fine(tdir, l, n, psi_hat, G, eta, margin=10):
    st, sz = table_box(l, margin)
    hdr = np.array([st, st, st, sz, sz, sz], dtype=np.int64)
    p = np.transpose(eval_box(pot_hat(psi_hat, eta, G), nlev_cells(l), st, sz), (2, 1, 0)).real
    with open(os.path.join(tdir, f"L{l}_potf_{n:05d}.bin"), "wb") as f:
        f.write(hdr.tobytes()); f.write(np.ascontiguousarray(p).tobytes())

# ----------------------------------------------------------------------------------------------------------------
# running a case
# ----------------------------------------------------------------------------------------------------------------
def prepare_case(case, cdir, force=False, tables=True):
    """Run the reference once: oracle tables for every level time (streamed to disk) and the spectra at
    every base-step time (reference.npz). Returns (hats_base, base_times)."""
    use_case(case)
    os.makedirs(cdir, exist_ok=True)
    fn = os.path.join(cdir, "reference.npz")
    nlev, dt0, r, nsteps = case["nlev"], case["dt0"], case["ratio"], case["nsteps"]
    btimes = [n * dt0 for n in range(nsteps + 1)]
    tdir = os.path.join(cdir, "abl_tables")
    need_tables = tables and not os.path.exists(os.path.join(tdir, "DONE"))
    if os.path.exists(fn) and not force and not need_tables:
        return load_hats(fn, case["Nref"], nsteps + 1), btimes
    t0 = time.time()
    psi0 = make_psi(case["prob"], case["Nref"])
    ref = Reference(psi0, case["eta"], case["G"])
    N3 = psi0.size
    nfin = nsteps * r**nlev
    hdt = dt0 / r**nlev / case.get("nsub", 2)
    if need_tables:
        shutil.rmtree(tdir, ignore_errors=True); os.makedirs(tdir)
    hats = []
    for n in range(nfin + 1):
        if n > 0:
            for _ in range(case.get("nsub", 2)):
                ref.step(hdt)
        ph = sfft.fftn(ref.psi, workers=NWORK) / N3
        if need_tables:
            for l in range(nlev + 1):
                stride = r**(nlev - l)
                if n % stride == 0:
                    write_tables_at(tdir, l, n // stride, ph, case["G"], case["eta"])
                if l < nlev and case["G"] != 0:      # coarse potential on the finest time grid (ABL_POT_PARTS bit 2)
                    write_pot_fine(tdir, l, n, ph, case["G"], case["eta"])
        if n % r**nlev == 0:
            hats.append(ph)
    if need_tables:
        open(os.path.join(tdir, "DONE"), "w").write("")
    save_hats(fn, hats)
    json.dump({"wall": time.time() - t0, "case": case}, open(os.path.join(cdir, "reference.json"), "w"), default=str)
    return hats, btimes

def save_hats(fn, hats, rel=1e-15):
    """store spectra truncated to |m| <= mc (all coefficients beyond are below rel * max)"""
    N = hats[0].shape[0]
    m = np.abs(sfft.fftfreq(N) * N).astype(int)
    mc = 0
    for h in hats:
        a = np.abs(h); big = a > rel * a.max()
        M = np.maximum.reduce(np.meshgrid(m, m, m, indexing="ij"))
        mc = max(mc, int(M[big].max()))
    sel = np.where(m <= mc)[0]
    np.savez(fn, mc=mc, N=N, **{f"h{i}": h[np.ix_(sel, sel, sel)] for i, h in enumerate(hats)})

def load_hats(fn, N, n):
    z = np.load(fn)
    m = np.abs(sfft.fftfreq(N) * N).astype(int)
    sel = np.where(m <= int(z["mc"]))[0]
    out = []
    for i in range(n):
        h = np.zeros((N, N, N), complex); h[np.ix_(sel, sel, sel)] = z[f"h{i}"]; out.append(h)
    return out

def gamer_par(case, variant):
    nlev = case["nlev"]
    par = dict(BASE_PAR, NX0_TOT_X=N0, NX0_TOT_Y=N0, NX0_TOT_Z=N0)
    par.update(MAX_LEVEL=nlev, OPT__UM_IC_NLEVEL=nlev + 1, OPT__UM_IC_NVAR=2,
               ELBDM_MASS=case["eta"], NEWTON_G=case["G"] if case["G"] != 0 else 1.0,
               OPT__SELF_GRAVITY=1 if case["G"] != 0 else 0,
               ABL_DT_BASE=case["dt0"], ABL_DT_RATIO=case["ratio"],
               END_T=case["nsteps"] * case["dt0"], END_STEP=case["nsteps"])
    par.update(variant.get("par", {}))
    return par

def run_gamer(case, variant, cdir, hat0, force=False, timeout=1800):
    """variant: {"name":..., "binary":..., "par": {...overrides}} ; returns run directory."""
    use_case(case)
    rdir = os.path.join(cdir, variant["name"])
    if os.path.exists(os.path.join(rdir, "DONE")) and not force:
        return rdir
    shutil.rmtree(rdir, ignore_errors=True); os.makedirs(rdir)
    par = gamer_par(case, variant)
    write_par(os.path.join(rdir, "Input__Parameter"), par)
    open(os.path.join(rdir, "Input__TestProb"), "w").write("# none\n")
    write_umic(rdir, hat0, case["nlev"], hybrid_fluid_levels=variant.get("fluid_levels", 0))
    os.symlink(SPEC_TABLES, os.path.join(rdir, "interpolation_tables"))
    if any(par.get(k, 0) for k in ("ABL_ORACLE_POT", "ABL_ORACLE_GHOST", "ABL_ORACLE_RESTRICT", "ABL_POT_PARTS", "ABL_ORACLE_RHO")):
        os.symlink(os.path.join(cdir, "abl_tables"), os.path.join(rdir, "abl_tables"))
    env = dict(os.environ, OMP_NUM_THREADS="1")
    t0 = time.time()
    with open(os.path.join(rdir, "log"), "w") as log:
        rc = subprocess.run([os.path.join(BIN, variant["binary"])], cwd=rdir, env=env, stdout=log,
                            stderr=subprocess.STDOUT, timeout=timeout).returncode
    json.dump({"rc": rc, "wall": time.time() - t0, "variant": variant}, open(os.path.join(rdir, "meta.json"), "w"))
    os.remove(os.path.join(rdir, "UM_IC"))
    if rc == 0:
        open(os.path.join(rdir, "DONE"), "w").write("")
    return rdir

def evaluate(case, rdir, hats, dumps=None):
    use_case(case)
    rows = []
    for fn in sorted(glob.glob(os.path.join(rdir, "Data_??????"))):
        d = load_dump(fn)
        i = int(round(d["t"] / case["dt0"]))
        if dumps is not None and i not in dumps:
            continue
        r, _ = errors(d, hats[i], case["eta"], case["G"], case["nlev"])
        r.update(t=d["t"], step=i, npatch=[int(x) for x in d["npatch"]])
        rows.append(r)
    return rows
