# Oracle-ablation hooks for GAMER ELBDM (branch `ablation-hooks`)

Diagnostic patch for measuring **where GAMER's FDM (ELBDM wave scheme) error comes from** in AMR runs with self-gravity.
Each hook replaces one numerical component by the exact answer from an external spectral reference ("oracle").
The error then drops by exactly that component's contribution. All hooks are **off by default**. With every `ABL_*`
parameter at its default, the code behaves like the parent commit.

- Parent: `production-c` (`2ccaa1fc5`), which is on top of `accuracy-campaign` (`1371dbd45`, KDK, normalised spectral flag).
- Driver and analysis scripts: `tool/ablation/` (snapshot; the working copy lives in `fix-the-halo/toy_models/gamer_ablation`).
- Results (2026-12-01): HTML report published from `fix-the-halo/toy_models/gamer_ablation/report/`
  (private artifact https://claude.ai/artifact/M4pQu54xb45kB6445umpMk). Summary at the end of this file.

---

## 1. Build

Serial, OpenMP on, FLOAT8 (needed: the float32 floor of 1e-5 is above most one-step errors).

```bash
cd src
python3 configure.py --machine=mac_arm64_local --mpi=false --gpu=false --openmp=true --hdf5=true --fftw=FFTW3 \
   --model=ELBDM --gravity=true --gsl=true --spectral_interpolation=true --double=true \
   --elbdm_scheme=WAVE --wave_scheme=GRAMFE --gramfe_scheme=MATMUL --pot_scheme=SOR
make -j10
```

`tool/ablation/build_all.sh` builds all variants used in the campaign into `binabl/`:
`wave_mm_sor` (main), `wave_fft_sor`, `wave_fd2_sor`, `wave_fd4_sor`, `wave_mm_mg`, `hyb_mm_sor`, `wave_mm_sor_f4` (FLOAT4).
**Rebuild every binary after changing a hook.** In the campaign, only `wave_mm_sor` received the later hooks
(`ABL_POT_PARTS` ≥ 16, `ABL_ORACLE_RHO`, `ABL_DT_TABLE`).
Run with `OMP_NUM_THREADS=1`. More threads is about 25× slower on the Mac, and the table cache is not thread-safe.

## 2. Runtime parameters (Input__Parameter)

| parameter | default | meaning |
|---|---|---|
| `ABL_DT_BASE` | 0 (off) | prescribed time step: dt(lv) = `ABL_DT_BASE` / `ABL_DT_RATIO`^lv. Overrides every dt criterion except END_T, dump time and parent synchronisation. Logs `ABL_DT lv t dt dt_crit ratio` (dt_crit = what the physical criteria would allow). Required by all oracles. |
| `ABL_DT_RATIO` | 4 | subcycling ratio per level (4 matches GramFE's CFL ∝ h²; 1 = shared time step). Use OPT__DT_LEVEL 3 and DT__SYNC_*_LV 0. |
| `ABL_DT_TABLE` | 0 | if > 0: common time spacing of the oracle tables of **all** levels (needed when ratio ≠ 4 or for bits 2/16/32). Otherwise level lv's tables are on its own dt(lv) grid. |
| `ABL_ORACLE_GHOST` | 0 | coarse-interpolated ghost cells of fine patches (Re/Im, spatial **and** temporal interpolation) are replaced by the exact ψ. Hook: `Prepare_PatchData` step b2-4. |
| `ABL_ORACLE_RESTRICT` | 0 | after every fine→coarse restriction (and at init), coarse cells covered by sons are set to the exact ψ (point values). Hooks: `EvolveLevel` after `Flu_FixUp_Restrict`, `Init_ByFile`. |
| `ABL_ORACLE_POT` | 0 | 1 = full potential oracle (= `ABL_POT_PARTS` 15). |
| `ABL_POT_PARTS` | 0 | bitmask of potential parts made exact (used when `ABL_ORACLE_POT` = 0): **1** L0 FFT potential; **2** coarse potential handed to each fine SOR solve (`h_Pot_Array_P_In`) at the fine time, which removes the coarse error and its temporal interpolation; **4** the fine-level solution (after the solve, before the kick; split Poisson / gravity call); **8** coarse-interpolated potential ghosts used by the KDK first half-kick (`_POTE` in `Prepare_PatchData`); **16** the fine-level solution only on levels < MAX_LEVEL (every *parent* level exact at its own times); **32** the interpolated fine SOR boundary and initial guess (`Pot_Array_Int`) inside `CPU_PoissonSolver_SOR`, leaving only the SOR discretisation. |
| `ABL_ORACLE_RHO` | 0 | bitmask: **1** exact |ψ|² into the base-level FFT slab (serial, periodic only); **2** exact |ψ|² − `AveDensity_Init` into every fine-level `h_Rho_Array_P` (ghosts included). |

Existing (not new) parameters that matter for this work: `POT_FFT_SYMBOL` (0 = second-order discrete symbol, the
**default**; 1 = exact −k²), `POT_STENCIL_ORDER` (2/4, fourth-order SOR by deferred correction),
`OPT__POT_INT_SCHEME` (4 CQuad / 5 Quad only, hard-coded in the SOR kernel), `SPEC_INT_GHOST_BOUNDARY` (spectral
ghost interpolation, default 4, max 4 because 6 gives Flu_ParaBuf > PATCH_SIZE), `OPT__CORR_AFTER_ALL_SYNC`,
`OPT__RESTRICT_ORDER` (2 = averaging, the default; 4 = fourth-order point-value restriction of wave function and density,
one-sided at patch-group edges, from commit `1a3b60d17`; 3 = wave function only, 5 = density only, diagnostics).

## 3. Oracle tables (`./abl_tables/` in the run directory)

Written by the Python harness. File name `L<lv>_<field>_<n>.bin`:

- `field` = `psi` (complex, re/im interleaved), `pot` (real), `potf` (coarse-level potential on the finest time grid, bit 2).
- `n` = round(t / dt_table), where dt_table = `ABL_DT_TABLE` if set, else dt(lv).
- Header: 6 × int64 `i0 j0 k0 nx ny nz` (global cell indices on level lv; the box may wrap periodically).
- Data: float64, x fastest.
- Margin: 10 cells around each level's refined region (≥ GramFE ghost 8, `GRA_GHOST_SIZE`, SOR window 6).

Lookups abort with a clear error if a time is not on the table grid or a cell is outside the box.

## 4. Where each hook lives

| file | change |
|---|---|
| `src/Auxiliary/Abl_Oracle.cpp` | all oracle functions + table cache |
| `src/Miscellaneous/Mis_GetTimeStep.cpp` | prescribed dt; gravity dt criterion skipped when self-gravity is off (GAMER otherwise aborts with "MaxPot == 0") |
| `src/Main/Prepare_PatchData.cpp` | ghost ψ / ghost potential oracle (coarse-interpolated sides only) |
| `src/Main/InvokeSolver.cpp` | coarse-input (bit 2), fine-solution (4/16) and density (rho 2) oracles; the Poisson+gravity call is split when the fine solution is replaced |
| `src/SelfGravity/Gra_AdvanceDt.cpp` | L0 potential oracle (bit 1) |
| `src/SelfGravity/CPU_Poisson/CPU_PoissonSolver_FFT.cpp` | L0 density oracle (rho 1) |
| `src/SelfGravity/CPU_Poisson/CPU_PoissonSolver_SOR.cpp` | fine SOR boundary oracle (bit 32) |
| `src/Main/EvolveLevel.cpp`, `src/Init/Init_ByFile.cpp` | restriction oracle |
| `include/Global.h`, `Prototype.h`, `Main.cpp`, `Init_Load_Parameter.cpp`, `Aux_TakeNote.cpp`, `Makefile_base` | declarations, parameters, notes |

## 5. Test set-up used by the harness (`tool/ablation/abl.py`)

- 3D periodic unit box, η = 10, base 32³, static nested refined boxes of 32 cells per level via `OPT__INIT 3` (UM_IC,
  `Input__UM_IC_RefineRegion` with 1 patch skipped per side); `REGRID_COUNT` huge, no flags, so the grid never changes.
- ICs: band-limited superpositions (constant + plane waves + Gaussians), point-sampled exactly on every level
  (wave scheme: `OPT__UM_IC_NVAR 2`, Re/Im, float64).
- Reference: double-precision spectral solver (4th-order Yoshida composition of Strang K/2 D K/2, exact kinetic
  propagator, FFT Poisson, zero-mean gauge). Spectra are evaluated exactly at GAMER cell centres (padded FFT with a
  half-cell shift). Convergence was checked by Nref → 2Nref and nsub → 2nsub (`refconv.py`).
- Error metric: ψ at the cell centre of each leaf cell vs the reference (point values), volume-weighted relative L2.
  The headline is L1+L2 leaves (`fine_psiL2`). Also stored: per level, interface band (≤ 4 cells) vs interior,
  density (`fine_rhoL2`), ψ with each level's mean phase removed (`fine_psiL2_dephased`), mass.
- dt = production GramFE CFL: `DT__FLUID 0.2` × 4/π × η h² on L0, ÷ ratio per level.
- θ = η·max|Φ|·dt₀ (0.785 = GAMER's cap for `DT__GRAVITY 0.125`), set via NEWTON_G.
- Production-C runtime defaults in the harness: `OPT__INT_PHASE 0`, `OPT__FLU_INT_SCHEME 6`,
  `OPT__REF_FLU_INT_SCHEME 8`, `OPT__INT_TIME 1`, `OPT__CORR_AFTER_ALL_SYNC 2`; KDK and DK both run.

Scripts: `quick.py` (oracle 2³ factorial × DK/KDK), `smart_sweep.py` (option groups chosen by Shapley share; in
context vs isolated), `pot_split.py` (bits 1/2/4/8), `tcouple.py` (subcycling ratio × depth), `cascade_fix.py`
(remedies, 1 and 4 steps), `sorbc.py` (bit 32), `specgb.py` (spectral ghost boundary), `resorder.py` (`OPT__RESTRICT_ORDER` alone and with spectral ghosts), `analyze.py` (Shapley),
`collect.py` (report data), `plots.py` (IC/output slices), `gate1.py` (validation), `refconv.py` (reference convergence).
Run with `uv run --project pinn-tensorflow python <script>` from the harness directory. Override paths with
`GAMER_ABL_BIN` (binaries) and `GAMER_ABL_SPECTABLES` (spectral interpolation tables).

## 6. Validation (re-run after any change)

1. **Gate 1 (`gate1.py`)**: all oracles on, AMR == uniform-grid GAMER at each level's resolution
   (no gravity: L0 1.72e-8 vs 1.79e-8, L1 2.14e-8 vs 2.12e-8; with gravity L1 field vs uniform-64 field rms 4e-8).
2. `ABL_POT_PARTS 0` must equal the ghost+restrict-only run, and 13/15 the full potential oracle (bitwise in the campaign).
3. Density oracle: wave k4 with `ABL_ORACLE_RHO 1` + `POT_FFT_SYMBOL 1` gives L0 potential exact to 8e-15.
4. SOR boundary oracle: exact density + bit 32 + `POT_STENCIL_ORDER 4` gives L1 potential error 2.3e-4 (from 3.5e-2).
5. Initial condition loads exactly (leaf error ~1e-15 at step 0, visible in `plots.check_figure`).

## 7. Pitfalls found on the way

- `OPT__OUTPUT_MODE 2` is **constant dt** in this version; use 1 (constant step) to dump every base step.
- `END_STEP` must be ≥ 0. Use a large number when steps per dt₀ vary.
- `SPEC_INT_TABLE_PATH` must be the directory **containing** `interpolation_tables/` (GAMER appends it).
- Oracle runs need the tables linked (the harness links them when any `ABL_*` oracle parameter is set).
- Cache bug in drivers: never re-evaluate a cached run whose dumps were deleted (it writes empty `errors.json`).
- Without gravity, GAMER aborts in the gravity dt criterion (MaxPot == 0) unless the patch in `Mis_GetTimeStep` is present.
- Disk: oracle tables cost ~76 MB per base step at Nref 128 with two levels (≈ 500 MB for three levels). The drivers
  delete tables and dumps after each case.
- The wave problem at θ = 0.785 develops grid-scale structure in one step; its reference is not converged (excluded).
- Fix G (`OPT__INT_KICK_REMOVAL`) is silently inactive with `OPT__INT_PHASE 1` or without self-gravity (see the
  accuracy-campaign notes).

- **Multi-step oracle runs and `OPT__CORR_AFTER_ALL_SYNC`**: the after-sync correction restricts again before every
  dump. Until commit after 30829f8ba it had no restriction-oracle hook, so the averaging restriction leaked back in at
  every dump and the all-exact floor jumped 20-50x after step 1. Hook added in `Flu_CorrAfterAllSync.cpp`.
- **Strong gravity over many steps**: the potential deepens while dt is prescribed; check the `ABL_DT ... ratio`
  log lines (prescribed / GAMER criterion) and recalibrate G (see `ten.py calibrate`).

## 8. Main results (one to four base steps, pure wave scheme, FLOAT8, 32³ + 2–3 static levels)

1. **Without gravity, coarse-fine coupling sets the error.** GramFE is at 2e-8 to 1e-6; ghost interpolation and
   restriction (1e-4 to 2e-2) **co-limit**. Fixing either alone gains ≤ 6×; both together reach the floor.
2. **KDK moves the bottleneck.** It removes the DK splitting error (10–100×), after which the potential limits. The
   one-step ψ error barely improves (density does: 2.6×).
3. **Ghost:** spectral is best (17–50× isolated at ≥ 8 PPW). `SPEC_INT_GHOST_BOUNDARY 2` is enough at ≥ 8 PPW on the
   coarse side; at about 5 PPW use 3–4 (2 gives only half the gain, 1 is worse than CQuar). Same footprint as Quar (2):
   spectral 2 beats Quar except for an irregular interference field at about 5 PPW. `INT_PHASE 1` never helps.
4. **Restriction:** averaging 2³ fine cells gives a cell average, while GramFE (and FD) treat values as cell-centre point
   values. `RES_PHASE` and the fix-up switches do not help, but **`OPT__RESTRICT_ORDER 4` does**: it cuts the restriction
   error 17–100× at ≥ 8 PPW and 3–20× at about 5 PPW. Order 3 (density still averaged) gains only 1.2–1.6×. Alone, order 4
   often slightly raises the in-context error, because CQuar ghost interpolation (itself averaging) was partly cancelling
   the restriction error. **Spectral ghosts + order 4 together** give the largest gain found: total error 2.5–30× lower
   without gravity and 2–3× with weak gravity (ψ and density). Spectral boundary 2 is as good as 4 at k4 and worse at k12;
   quartic + order 4 is close at k4. With strong gravity the potential dominates, so these two alone do not help there.
   One-step mass change is comparable to averaging (1e-7 to 4e-4); long runs are not checked.
5. **Potential:** convergence (SOR iterations, MG) and density input are not the problem. With several levels the
   **cascaded coarse potential** dominates (70–90 % isolated at 2+ levels). Adaptive subcycling adds 1.4–3.4× (moving
   structure). The time interpolation itself is small at depth.
6. **Remedies for the potential:** `POT_FFT_SYMBOL 1` + `POT_STENCIL_ORDER 4` + `OPT__POT_INT_SCHEME 5` (KDK only;
   with DK they hurt) cut it 3–5× isolated and 1.5–3× over 4 steps. Interpolation and stencil co-limit: an exact
   SOR boundary plus fourth-order SOR reaches the all-exact bound for resolved structure. A quartic or spectral
   **potential** interpolation (not available in GAMER: CQuad/Quad are hard-coded in the SOR kernel) could gain
   another 3–9×. Unresolved or moving structure needs a coupled multilevel Poisson solve.

7. **All recommended settings together** (`tool/ablation/recommended.py`): KDK + `OPT__FLU_INT_SCHEME 8` +
   `OPT__RESTRICT_ORDER 4` + `POT_FFT_SYMBOL 1` + `POT_STENCIL_ORDER 4` + `OPT__POT_INT_SCHEME 5` (`INT_PHASE 0`,
   `INT_TIME 1`), against production DK on 16 one-step cases and 8 four-step strong-gravity cases:
   - no or weak gravity: error 2.4–35× lower (ψ and density);
   - strong gravity: density 2–11× lower; ψ mixed (smooth well up to 1.4× worse, mostly a level-wide phase offset,
     0.45–0.68× once removed); the 4-step mass change is 4–100× smaller;
   - exception: granule k12 with strong gravity over 4 steps, no gain (1.0–1.1×);
   - still 10–100× above the one-step all-exact floor; the rest is mostly the cascaded potential (needs new code);
   - spectral boundary 2 is equal to 4 at k4 and loses about half the gain at k12.
8. **Middle case k8** (OBLIQUE (6,4,2), 4.3/8.6/17 PPW on L0/L1/L2; `ABL_KS=8` for `quick.py` / `recommended.py`):
   - no gravity: ghost and restriction share the error as at k4/k12; totals 2–4× above k4, about half of k12;
   - strong gravity, KDK: the potential dominates again (63–80 %, k12: 37–60 %); exact potential alone gains 1.8× (granule) and 3× (packet), against 1.15× and 1.7× at k12;
   - recommended set: 5.5–11.5× without or with weak gravity; 4 strong-gravity steps: packet 4.9× ψ, 9.9× density; granule 2.8× density,
     1.6–2.1× dephased ψ, 50× smaller mass change, raw ψ 0.9–1.0×; spectral boundary 2 = 4;
   - conclusion: with ~8 PPW on the coarse side of a border the coarse-level operators work; at ~5 PPW (k12) nothing helps much.

### 10-step suite (2026-12-02, `tool/ablation/ten.py`, results in `toy_models/gamer_ablation/runs_ten_c0`)

- Set-up: nlev 2, dumps every base step, `OPT__CORR_AFTER_ALL_SYNC 0` (production corrects only before rare dumps;
  correcting every step changes results < 5 %, production DK up to 25 %). Gravity recalibrated per case (`G_cal.json`,
  bisection in G) so that theta = eta max|Phi| dt0 peaks at 0.76-0.77 over the 10 steps: with the one-step G the granule
  collapsed (peak density 9 -> 300) and dt ended 2.8x above GAMER's limit. Reference converged to 3e-11 after 10 steps.
- A (recommended vs production, 10 cases x 6 variants): full recommended set better than production DK in every case
  at step 10 (psi 0.08-0.87x, density 0.13-0.85x, mass change 0-0.36x), no instability; but gains shrink over time
  (e.g. packet k8 no gravity 0.25x at step 4 -> 0.53x at step 10). Each half alone hurts some cases (no potential
  options: granules 1.3-2.5x worse; no spectral/order-4: packets 1.4-1.7x worse). KDK alone is worse than DK in psi for
  most strong-gravity cases (1.1-1.9x), better in mass (3-10x). Boundary 2 = 4 at k4/k8, worse at k12.
- B (KDK oracle factorial over 10 steps): at k8 the potential share grows from 23-56 % (step 1) to 63-95 % (step 10);
  exact potential alone cuts the step-10 error 9x (packet) and 3.6x (granule). At k12 ghost stays largest (63 %), exact
  potential alone 1.2x. Floor (all exact) 3e-5..1e-4 at step 10.
- D (`ten.py D`, recommended set + ABL_POT_PARTS 0/3/32/35/31, ABL_DT_TABLE = dt0/16, 10 steps): exact SOR boundary
  alone (32) recovers ~all of the potential error, so 4th-order SOR is adequate and everything enters via the boundary.
  Split at step 10 (psi): granule k8 coarse exact 4.5x, then perfect interpolation +1.22x; packet k8 coarse 1.8x,
  interpolation +2.64x (density 2.2x); granule k12 1.1x total. => quartic/spectral SOR boundary interpolation is a
  modest gain for halo-like structure; a coupled multilevel solve (better coarse potential) is the larger lever.

## 9. Next steps

10-step suite and a short halo restart with KDK + spectral ghosts + `OPT__RESTRICT_ORDER 4` + the three potential options
(the full combination is untested, including mass conservation over long runs);
quartic or spectral potential interpolation in `Poi_Prepare_Pot` via the generic `Interpolate()`; hybrid
(fluid L0) tranche with vortex-free ICs; FLOAT4 tranche; a run with a real refinement criterion and regridding.
