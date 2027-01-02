
## Compilation Options

Related options:
[[--model=ELBDM | [Installation]-Option-List#--model]] &nbsp;

## Runtime Parameters

Parameters described on this page:
[ELBDM_MASS](#ELBDM_MASS), &nbsp;
[ELBDM_PLANCK_CONST](#ELBDM_PLANCK_CONST), &nbsp;
[ELBDM_LAMBDA](#ELBDM_LAMBDA), &nbsp;
[ELBDM_TAYLOR3_COEFF](#ELBDM_TAYLOR3_COEFF), &nbsp;
[ELBDM_TAYLOR3_AUTO](#ELBDM_TAYLOR3_AUTO), &nbsp;
[ELBDM_REMOVE_MOTION_CM](#ELBDM_REMOVE_MOTION_CM), &nbsp;
[ELBDM_BASE_SPECTRAL](#ELBDM_BASE_SPECTRAL), &nbsp;
[OPT__DT_GRAVITY_LEAF](#OPT__DT_GRAVITY_LEAF), &nbsp;
[OPT__MASS_LEDGER](#OPT__MASS_LEDGER), &nbsp;
[MASS_LEDGER_NSTEP](#MASS_LEDGER_NSTEP), &nbsp;
[MASS_LEDGER_MAX_RATE](#MASS_LEDGER_MAX_RATE), &nbsp;
[OPT__ELBDM_KICK_CORR](#OPT__ELBDM_KICK_CORR), &nbsp;
[OPT__ELBDM_KICK_CORR_SKIP](#OPT__ELBDM_KICK_CORR_SKIP), &nbsp;
[OPT__GRAMFE_UNITARY](#OPT__GRAMFE_UNITARY), &nbsp;
[GRAMFE_UNITARY_TABLE](#GRAMFE_UNITARY_TABLE), &nbsp;
[ELBDM_MATCH_PHASE](#ELBDM_MATCH_PHASE), &nbsp;
[ELBDM_FIRST_WAVE_LEVEL](#ELBDM_FIRST_WAVE_LEVEL), &nbsp;
[ELBDM_RESCALE_MASS_ERROR](#ELBDM_RESCALE_MASS_ERROR), &nbsp;
[ELBDM_RESCALE_MASS_STEPS](#ELBDM_RESCALE_MASS_STEPS), &nbsp;
[OPT__INT_PHASE](#OPT__INT_PHASE), &nbsp;
[OPT__RES_PHASE](#OPT__RES_PHASE), &nbsp;
[OPT__RESTRICT_GHOST](#OPT__RESTRICT_GHOST), &nbsp;
[OPT__RESCALE_REFINE_MASS](#OPT__RESCALE_REFINE_MASS), &nbsp;
[OPT__REF_WAVE_DENS](#OPT__REF_WAVE_DENS), &nbsp;
[OPT__RHO_GHOST_WAVE](#OPT__RHO_GHOST_WAVE), &nbsp;
[OPT__UNFOLD_DENS](#OPT__UNFOLD_DENS), &nbsp;
[OPT__GHOST_BLOCK](#OPT__GHOST_BLOCK), &nbsp;
[OPT__INT_TIME_HERMITE](#OPT__INT_TIME_HERMITE), &nbsp;
[OPT__RES_PHASE_VORTEX](#OPT__RES_PHASE_VORTEX), &nbsp;
[SPEC_INT_FITTED_TABLE_PATH](#SPEC_INT_FITTED_TABLE_PATH), &nbsp;
[SPEC_INT_TABLE_PATH](#SPEC_INT_TABLE_PATH), &nbsp;
[SPEC_INT_XY_INSTEAD_DEPHA](#SPEC_INT_XY_INSTEAD_DEPHA), &nbsp;
[SPEC_INT_VORTEX_THRESHOLD](#SPEC_INT_VORTEX_THRESHOLD), &nbsp;
[SPEC_INT_GHOST_BOUNDARY](#SPEC_INT_GHOST_BOUNDARY) &nbsp;

Parameters below are shown in the format: &ensp; **`Name` &ensp; (Valid Values) &ensp; [Default Value]**

<a name="ELBDM_MASS"></a>
* #### `ELBDM_MASS` &ensp; (>0.0) &ensp; [none]
    * **Description:**
Particle mass in $eV/c^2$.
Note that the input unit is fixed regardless of whether
[[OPT__UNIT | [Runtime-Parameters]-Units#OPT__UNIT]]
or
[[--comoving | [Installation]-Option-List#--comoving]]
is enabled.
    * **Restriction:**

<a name="ELBDM_PLANCK_CONST"></a>
* #### `ELBDM_PLANCK_CONST` &ensp; (>0.0) &ensp; [conform to the unit system set by [[OPT__UNIT | [Runtime-Parameters]-Units#OPT__UNIT]] or [[--comoving | [Installation]-Option-List#--comoving]]]
    * **Description:**
Reduced Planck constant in $g\ cm^2/s$.
    * **Restriction:**
The input value will be overwritten by the default value when
[[OPT__UNIT | [Runtime-Parameters]-Units#OPT__UNIT]]
or
[[--comoving | [Installation]-Option-List#--comoving]]
is enabled.

<a name="ELBDM_LAMBDA"></a>
* #### `ELBDM_LAMBDA` &ensp; (any floating value) &ensp; [1.0]
    * **Description:**
Quartic self-interaction coefficient in ELBDM.
    * **Restriction:**
Only applicable when the compilation option
[[--self_interaction | [Installation]-Option-List#--self_interaction]] is enabled.

<a name="ELBDM_TAYLOR3_COEFF"></a>
* #### `ELBDM_TAYLOR3_COEFF` &ensp; (&#8805;0.125) &ensp; [1.0/6.0]
    * **Description:**
Coefficient of the 3rd-order term in the Taylor expansion for the finite-difference wave solver.
    * **Restriction:**
Only applicable when the compilation option
[[--wave_scheme | [Installation]-Option-List#--wave_scheme]]=`FD`
is enabled.
Ignored if [ELBDM_TAYLOR3_AUTO](#ELBDM_TAYLOR3_AUTO) is enabled.
Values &#8804; 0.125 are always unstable.
Values &#8804; 1/6 are unstable if
[[DT__FLUID | [Runtime-Parameters]-Timestep#DT__FLUID]] > $\sqrt{27}\pi/32$
(or $\sqrt{3}\pi/8$)
when [[--laplacian_four | [Installation]-Option-List#--laplacian_four]]
is enabled (or disabled), respectively.

<a name="ELBDM_TAYLOR3_AUTO"></a>
* #### `ELBDM_TAYLOR3_AUTO` &ensp; (0=off, 1=on) &ensp; [0]
    * **Description:**
Automatically determine
[ELBDM_TAYLOR3_COEFF](#ELBDM_TAYLOR3_COEFF) to minimize the amplitude error
at the smallest wavelength.
    * **Restriction:**
Useless if [[OPT__FREEZE_FLUID | [Runtime-Parameters]-Hydro#OPT__FREEZE_FLUID]] is on.

<a name="ELBDM_REMOVE_MOTION_CM"></a>
* #### `ELBDM_REMOVE_MOTION_CM` &ensp; (0=none, 1=init, 2=every step) &ensp; [0]
    * **Description:**
Remove the center-of-mass velocity.
    * **Restriction:**
Only applicable when
[[OPT__CK_CONSERVATION | [Runtime-Parameters]-Miscellaneous#OPT__CK_CONSERVATION]]
is enabled.
Not supported when
[[--bitwise_reproducibility | [Installation]-Option-List#--bitwise_reproducibility]]=true.

<a name="ELBDM_BASE_SPECTRAL"></a>
* #### `ELBDM_BASE_SPECTRAL` &ensp; (0=off, 1=on) &ensp; [0]
    * **Description:**
Adopt the spectral method to evolve the base-level wave function.
    * **Restriction:**
Requires [[--fftw | [Installation]-Option-List#--fftw]]=FFTW2/FFTW3
and periodic boundary conditions in all directions:
[[OPT__BC_FLU | [Runtime-Parameters]-Hydro#OPT__BC_FLU_XM]]=1.

<a name="OPT__GRAMFE_UNITARY"></a>
* #### `OPT__GRAMFE_UNITARY` &ensp; (0=off, 1=on) &ensp; [0]
    * **Description:**
Replace the evolution matrix of the local spectral solver by one that conserves mass to machine precision for any timestep.
It is the product of two layers of unitary 16x16 matrices, loaded from [GRAMFE_UNITARY_TABLE](#GRAMFE_UNITARY_TABLE)
and interpolated to the current timestep. It has the same cost as the original matrix and needs no filter.
It also gives the exact mass transfer across patch boundaries, so
[[OPT__FIXUP_FLUX | [Runtime-Parameters]-Hydro#OPT__FIXUP_FLUX]] works at all coarse-fine boundaries of wave levels,
including those between a fluid level and a wave level, and should be enabled.
The correction is spread over the eight cells normal to each coarse-fine face without changing the phase.
[[DT__FLUID | [Runtime-Parameters]-Timestep#DT__FLUID]] up to 0.35 is stable in long runs.
    * **Restriction:**
Only applicable when adopting the compilation options
[[--wave_scheme | [Installation]-Option-List#--wave_scheme]]=`GRAMFE` and
[[--gramfe_scheme | [Installation]-Option-List#--gramfe_scheme]]=`MATMUL`.
Requires `PATCH_SIZE=8`.

<a name="GRAMFE_UNITARY_TABLE"></a>
* #### `GRAMFE_UNITARY_TABLE` &ensp; (string) &ensp; [none]
    * **Description:**
Path of the table for [OPT__GRAMFE_UNITARY](#OPT__GRAMFE_UNITARY),
e.g., `tool/table_maker/GramFE_Unitary/gramfe_unitary.tab`.
    * **Restriction:**

<a name="ELBDM_MATCH_PHASE"></a>
* #### `ELBDM_MATCH_PHASE` &ensp; (0=off, 1=on) &ensp; [1]
    * **Description:**
During data restriction, unwrap the average phases of child patches on a wave level
to match the phases of their corresponding parent patches on a fluid level.
    * **Restriction:**
Only applicable when enabling the compilation option
[[ --elbdm_scheme | [Installation]-Option-List#--elbdm_scheme]]=`HYBRID`.
Requires [[ OPT__UM_IC_LEVEL | [Runtime-Parameters]-Initial-Conditions#OPT__UM_IC_LEVEL ]]
< [ELBDM_FIRST_WAVE_LEVEL](#ELBDM_FIRST_WAVE_LEVEL).

<a name="ELBDM_FIRST_WAVE_LEVEL"></a>
* #### `ELBDM_FIRST_WAVE_LEVEL` &ensp; (1 &#8804; input &#8804; [[ MAX_LEVEL | [Runtime-Parameters]-Refinement#MAX_LEVEL]]) &ensp; [none]
    * **Description:**
Level at which to switch to the wave solver.
    * **Restriction:**
Only applicable when enabling the compilation option
[[ --elbdm_scheme | [Installation]-Option-List#--elbdm_scheme]]=`HYBRID`.

<a name="ELBDM_RESCALE_MASS_ERROR"></a>
* #### `ELBDM_RESCALE_MASS_ERROR` &ensp; (0=off, 1=on) &ensp; [0]
    * **Description:**
Rescale the total ELBDM mass to its initial value every [ELBDM_RESCALE_MASS_STEPS](#ELBDM_RESCALE_MASS_STEPS) steps
to ensure mass conservation.
    * **Restriction:**
Only applicable when enabling
[[ OPT__CK_CONSERVATION | [Runtime-Parameters]-Miscellaneous#OPT__CK_CONSERVATION ]].

<a name="ELBDM_RESCALE_MASS_STEPS"></a>
* #### `ELBDM_RESCALE_MASS_STEPS` &ensp; (&#8805;1) &ensp; [100]
    * **Description:**
See [ELBDM_RESCALE_MASS_ERROR](#ELBDM_RESCALE_MASS_ERROR).
    * **Restriction:**
Only applicable when enabling [ELBDM_RESCALE_MASS_ERROR](#ELBDM_RESCALE_MASS_ERROR).

<a name="OPT__INT_PHASE"></a>
* #### `OPT__INT_PHASE` &ensp; (0=off, 1=on) &ensp; [1]
    * **Description:**
Perform data interpolation on the phase field rather than the wave function itself
when both the parent and child patches are on wave levels.
The interpolation scheme is determined by
[[OPT__FLU_INT_SCHEME | [Runtime-Parameters]-Interpolation#OPT__FLU_INT_SCHEME]] and
[[OPT__REF_FLU_INT_SCHEME | [Runtime-Parameters]-Interpolation#OPT__REF_FLU_INT_SCHEME]].
See also [OPT__RES_PHASE](#OPT__RES_PHASE).
    * **Restriction:**
The "1D MinMod limiter" interpolation scheme is not supported.

<a name="OPT__RES_PHASE"></a>
* #### `OPT__RES_PHASE` &ensp; (0=off, 1=on) &ensp; [0]
    * **Description:**
Perform data restriction on the phase field rather than the wave function itself
when both the parent and child patches are on wave levels.
See also [OPT__INT_PHASE](#OPT__INT_PHASE).
    * **Restriction:**

<a name="OPT__RES_PHASE_VORTEX"></a>
* #### `OPT__RES_PHASE_VORTEX` &ensp; (0=off, 1=on) &ensp; [0]
    * **Description:**
Vortex switch for the phase restriction (fourth-order, `OPT__RESTRICT_ORDER` 3 or 4, with phase restriction active).
For each coarse cell, the second difference of the continuously unwrapped child phase along x, y, or z
is compared with [SPEC_INT_VORTEX_THRESHOLD](#SPEC_INT_VORTEX_THRESHOLD) (same criterion as the spectral interpolation)
at the child cells its stencil is centered on.
If exceeded, the restricted phase is replaced by the phase of the box-averaged wave function, atan2(<Im>,<Re>).
The restricted density is not changed.
    * **Restriction:**
Requires `OPT__RESTRICT_ORDER` >= 3.

<a name="OPT__RESTRICT_GHOST"></a>
* #### `OPT__RESTRICT_GHOST` &ensp; (0=off, 1=conservative density, 2=wave function only) &ensp; [0]
    * **Description:**
Restrict data from wave levels with centred sixth-order stencils that use two ghost cells around each child patch group.
Vortices need no special treatment. Works for parent patches on both wave and fluid levels and does not add any MPI communication.
Replaces `OPT__RESTRICT_ORDER`, [OPT__RES_PHASE](#OPT__RES_PHASE), and [OPT__RES_PHASE_VORTEX](#OPT__RES_PHASE_VORTEX)
whenever the child patches are on a wave level.
        * `1`: The density is the average over eight child cells plus a fourth-order correction in flux form, which conserves mass exactly.
The wave function is rescaled to this density.
        * `2`: Do not rescale the wave function to the restricted density (recommended).
The density varies on half the wavelength of the wave function, so rescaling the wave function to a restricted density
causes errors at coarse-fine boundaries when the coarse level resolves the wave function by only about four cells per wavelength.
The density of refined parent cells is the same as in `1` and thus differs slightly from the square of the wave function.
It serves as the source of gravity on the parent level, which would otherwise miss the mass of structures that are only resolved on finer levels.
[OPT__RESCALE_REFINE_MASS](#OPT__RESCALE_REFINE_MASS) must be enabled to conserve mass when removing patches.
The wave function is restricted with a 12-point stencil, whose amplitude error is below 2e-6 for more than 2.5 coarse cells per wavelength
(sixth-order stencil: 5e-3 for 3 cells). Otherwise waves leaving the refined region lose kinetic energy in every step.
    * **Restriction:**
Child patches on fluid levels still use `OPT__RESTRICT_ORDER`. Does not support passive scalars.

<a name="OPT__RESCALE_REFINE_MASS"></a>
* #### `OPT__RESCALE_REFINE_MASS` &ensp; (0=off, 1=on) &ensp; [1]
    * **Description:**
Conserve mass when patches are created or removed.
Rescale the eight new child patches by one factor so that they carry the mass of their parent patch,
and rescale a parent patch by one factor to the mass of its removed child patches. The phase does not change.
Statistics are recorded in the file `Record__RefineMass`.
    * **Restriction:**
Not applied during initialization.

<a name="OPT__REF_WAVE_DENS"></a>
* #### `OPT__REF_WAVE_DENS` &ensp; (0=off, 1=on) &ensp; [1]
    * **Description:**
Compute the density of new patches from the interpolated wave function.
When disabled, the density is interpolated separately and the wave function is rescaled to it, which causes large errors
when the wave function is resolved by only about four cells per wavelength, since the density varies on half that length.
Enable [OPT__RESCALE_REFINE_MASS](#OPT__RESCALE_REFINE_MASS) to conserve mass.
    * **Restriction:**
Only for patches created on wave levels from a wave level when [OPT__INT_PHASE](#OPT__INT_PHASE)=0.

<a name="OPT__RHO_GHOST_WAVE"></a>
* #### `OPT__RHO_GHOST_WAVE` &ensp; (0=off, 1=on) &ensp; [0]
    * **Description:**
Compute the density in the ghost zones of the Poisson solver across coarse-fine boundaries from the interpolated wave function
instead of interpolating the density with [[OPT__RHO_INT_SCHEME | [Runtime-Parameters]-Interpolation#OPT__RHO_INT_SCHEME]].
Only matters when refinement boundaries are within a few cells of a dense core, and increases the cost of preparing ghost zones.
    * **Restriction:**
Only between two wave levels. Not used when compiling with particles.

<a name="OPT__UNFOLD_DENS"></a>
* #### `OPT__UNFOLD_DENS` &ensp; (0=off, 1=on) &ensp; [0]
    * **Description:**
Compute the density for the Poisson solver on wave levels without its leading aliasing error. The density varies on half the
wavelength of the wave function. It cannot be represented on the same grid when the wave function has only about four cells per
wavelength, and its unresolved part appears as spurious large-scale structure. This option averages the density of the original
grid with that of a grid shifted by half a cell, for which most of the unresolved part cancels.
It helps close to the minimum resolution of the wave solver. When the wave function is well resolved, it reduces the accuracy
slightly (relative density error of the order of 0.1%). It requires one additional MPI exchange and
about doubles the time for preparing the input data of the Poisson solver.
    * **Restriction:**
Only for [[POT_STENCIL_ORDER | [Runtime-Parameters]-Gravity#POT_STENCIL_ORDER]]=6.

<a name="OPT__ELBDM_KICK_CORR"></a>
* #### `OPT__ELBDM_KICK_CORR` &ensp; (0=off, 1=on) &ensp; [0]
    * **Description:**
Corrected kick for the KDK scheme. The leading timestep error of KDK consists of a small oscillating part and a part that
accumulates. This option removes the latter by using &Phi; &minus; dt<sup>2</sup>/24 &middot; (|&nabla;&Phi;|<sup>2</sup> + &Phi;<sub>2</sub>)
instead of &Phi; in both half-kicks, where &nabla;<sup>2</sup>&Phi;<sub>2</sub> = &minus;8&pi;G &nabla;&middot;(&rho;&nabla;&Phi;).
It is still a pure phase rotation and therefore conserves mass. It does not allow for a larger timestep of the wave solver
([[DT__FLUID | [Runtime-Parameters]-Timestep#DT__FLUID]]), whose limit is set by a resonance of the splitting scheme.
It requires a second solution of the Poisson equation and one additional MPI exchange of the potential in each step,
and memory for two more cell-centered fields.
The potential in the output files includes the correction.
Results with different numbers of MPI processes agree to about 1e-9 instead of machine precision.
    * **Restriction:**
Must work with `OPT__ELBDM_KDK=1`, self-gravity, periodic boundary conditions, and
[[POT_STENCIL_ORDER | [Runtime-Parameters]-Gravity#POT_STENCIL_ORDER]]=6. Does not support `OPT__MINIMIZE_MPI_BARRIER`.

<a name="OPT__ELBDM_KICK_CORR_SKIP"></a>
* #### `OPT__ELBDM_KICK_CORR_SKIP` &ensp; (0=off, 1=on) &ensp; [1]
    * **Description:**
Only solve the correction term of [OPT__ELBDM_KICK_CORR](#OPT__ELBDM_KICK_CORR) in about every second step, and extrapolate it linearly in time
from the last two solutions otherwise. The original potential is still solved in every step. It saves the second solution of the Poisson
equation and the second MPI exchange of the potential in the skipped steps. The first two steps after a grid refinement
are never skipped. It temporarily requires memory for one more cell-centered field.
Only applied to levels &#8805; [[OPT__POT_SYNC_LV | [Runtime-Parameters]-Gravity#OPT__POT_SYNC_LV]] and never to the base level.
    * **Restriction:**
Only for [OPT__ELBDM_KICK_CORR](#OPT__ELBDM_KICK_CORR)=1.

<a name="OPT__DT_GRAVITY_LEAF"></a>
* #### `OPT__DT_GRAVITY_LEAF` &ensp; (0=off, 1=on) &ensp; [0]
    * **Description:**
Relax the gravity timestep `DT__GRAVITY` on levels with refined patches. By default, it takes into account all cells
of the refined patches adjacent to a coarse-fine boundary. If the refined region is small, these patches include the deepest part of
the potential although their data are overwritten by the next level afterwards. This option only considers the cells up to
four cells inside the boundary, which are required by the ghost zones of the next level.
Recommended only together with [OPT__ELBDM_KICK_CORR](#OPT__ELBDM_KICK_CORR), since the larger timestep otherwise increases the error
on the finest level.
    * **Restriction:**
Has no effect without `OPT__FIXUP_RESTRICT`.

<a name="OPT__MASS_LEDGER"></a>
* #### `OPT__MASS_LEDGER` &ensp; (0=off, 1=on) &ensp; [0]
    * **Description:**
Do not correct the mass mismatch at the coarse-fine boundaries of wave levels immediately, but collect it in a ledger.
The mass of a grid is the sum of its cell values. Two grids holding exactly the same wave function therefore have slightly different masses
next to the edge of a refined region. This difference dominates the mismatch of the fluxes. Correcting it in every step with
`OPT__FIXUP_FLUX` alone changes the wave function although it was correct, and becomes the largest error of well-resolved waves
at the boundary. The difference is bounded, while real errors accumulate. This option adds up the mismatch of all faces on a level, and
returns a fraction 1/[MASS_LEDGER_NSTEP](#MASS_LEDGER_NSTEP) of it in each root-level step to all coarse patches next to the boundary,
using one common factor.
It also replaces [OPT__RESCALE_REFINE_MASS](#OPT__RESCALE_REFINE_MASS) for patches created or removed between two wave levels.
Mass in the cells plus the ledger is conserved to machine precision. The mass in `Record__Conservation` fluctuates.
The ledger is recorded in `Record__MassLedger` and stored in the HDF5 output for restart.
The fluxes on wave levels no longer have to be exchanged between MPI processes, which leaves a single reduction per root-level step.
    * **Restriction:**
Must work with [OPT__GRAMFE_UNITARY](#OPT__GRAMFE_UNITARY), `OPT__FIXUP_FLUX`, and `OPT__FIXUP_RESTRICT`.
Does not support [ELBDM_RESCALE_MASS_ERROR](#ELBDM_RESCALE_MASS_ERROR).
Has no effect on the boundaries next to fluid levels, which still use the immediate correction.

<a name="MASS_LEDGER_NSTEP"></a>
* #### `MASS_LEDGER_NSTEP` &ensp; (&#8805;1) &ensp; [200]
    * **Description:**
Number of root-level steps over which the ledger of [OPT__MASS_LEDGER](#OPT__MASS_LEDGER) is returned.
It should be longer than the time in which the wave function changes at the boundary.
    * **Restriction:**

<a name="MASS_LEDGER_MAX_RATE"></a>
* #### `MASS_LEDGER_MAX_RATE` &ensp; (0.0 &#8804; input &#8804; 0.1) &ensp; [1.0e-4]
    * **Description:**
Maximum relative change of the mass of a coarse patch in one root-level step when returning the ledger of [OPT__MASS_LEDGER](#OPT__MASS_LEDGER).
If `Factor-1` in `Record__MassLedger` stays at this limit while the ledger keeps growing, real errors are made faster than they are returned
(for example in fast infall with fewer than about four cells per wavelength next to the boundary).
    * **Restriction:**

<a name="OPT__GHOST_BLOCK"></a>
* #### `OPT__GHOST_BLOCK` &ensp; (0=off, 1=on, 2=on and use GPU, 3=2 + entire Poisson solver on GPU) &ensp; [0]
    * **Description:**
Faster preparation of the ghost zones on wave levels. The ghost zones of a patch group consist of 56 blocks of 8^3 cells.
By default, a block next to a coarse-fine boundary is interpolated separately for every adjacent patch group (up to nine times
at a flat boundary). This option computes each block only once.
Adjacent patch groups then use identical ghost cells, so that mass is conserved to machine precision.
Results differ slightly from `OPT__GHOST_BLOCK=0` since a block is always interpolated from 12^3 coarse cells.
2: send each patch to GPU only once per step, and collect and interpolate the ghost zones there. This also applies to
the source term of the Poisson solver for [[POT_STENCIL_ORDER | [Runtime-Parameters]-Gravity#POT_STENCIL_ORDER]]=6 with
[OPT__UNFOLD_DENS](#OPT__UNFOLD_DENS)=0. It requires GPU memory for about 4 cell-centered fields of the largest wave level.
CPU is used instead if there is not enough GPU memory and for ghost blocks next to fluid levels.
3 (recommended with GPU): same as 2, and prepare all input data of the Poisson solver for
[[POT_STENCIL_ORDER | [Runtime-Parameters]-Gravity#POT_STENCIL_ORDER]]=6 on the GPU on all refined levels including fluid levels,
both for the potential and for the correction computed by `OPT__ELBDM_KICK_CORR`. It requires about 40 KB of GPU memory per patch on the
largest refined level in each MPI process. Falls back to 2 if there is not enough GPU memory.
Results agree with 2 to ~1e-6 (round-off errors in single precision).
With a single MPI process, 3 also keeps the wave function and the potential on the GPU between the steps.
Only the patches required by CPU are then copied back. The data on CPU are complete again whenever they are written to disk.
When less than 1/16 of the GPU memory is left at the beginning of a base-level step, all data are also stored on CPU from then on,
which is slower but requires less GPU memory.
    * **Environment variables:**
Set the following variables to 0 to switch off individual parts of 3 for debugging. Results should agree to round-off errors,
except for `GAMER_FLUID_GPU`, which changes the interpolation of the ghost zones on fluid levels.
With several MPI processes, pass them on with `mpirun -x NAME=0`.

      | Variable              | Operations on GPU to be switched off                                          |
      |:---                   |:---                                                                           |
      | `GAMER_SKIP_HOST`     | keep the data on the GPU between the steps (1: only on the finest wave level) |
      | `GAMER_SKIP_COVERED`  | skip refined patches that are not adjacent to any evolved patch               |
      | `GAMER_DEV_COARSE`    | collect the data of the coarser level                                         |
      | `GAMER_DEV_MID`       | synchronized gravity in the middle of a step                                  |
      | `GAMER_REGRID_GPU`    | move patches when the grid changes                                            |
      | `GAMER_ROOT_GPU`      | keep the data on the GPU at the end of a base-level step                      |
      | `GAMER_FLUID_GPU`     | prepare the ghost zones of fluid levels                                       |
      | `GAMER_FLAG_GPU`      | evaluate `OPT__FLAG_WAVE_ERROR`                                               |

      `GAMER_CHECK_GHOST_BLOCK=1` compares all input data on the GPU with those prepared by CPU and prints the largest differences (slow).
      `GAMER_GPU_BLOCKING_WAIT=1` lets CPU threads sleep instead of spin while waiting for the GPU.
    * **Source files:**
`src/Model_ELBDM/ELBDM_GhostBlock*.cpp`, shared definitions in `include/ELBDM_GhostBlock.h`, GPU arrays in `src/GPU_API/CUAPI_GhostBlock.cu`,
and kernels in `src/Model_ELBDM/GPU_ELBDM/CUFLU_ELBDM_GhostBlock.cu`.
    * **Restriction:**
Only for wave levels with `--wave_scheme=GRAMFE`, periodic boundary conditions, self-gravity,
[OPT__INT_TIME_HERMITE](#OPT__INT_TIME_HERMITE)=1, [OPT__INT_PHASE](#OPT__INT_PHASE)=0,
and either `OPT__ELBDM_KDK` or `OPT__INT_KICK_REMOVAL`. Has no effect otherwise.
2 also requires spectral interpolation for [[OPT__FLU_INT_SCHEME | [Runtime-Parameters]-Interpolation#OPT__FLU_INT_SCHEME]].

<a name="OPT__INT_TIME_HERMITE"></a>
* #### `OPT__INT_TIME_HERMITE` &ensp; (0=off, 1=on) &ensp; [1]
    * **Description:**
Interpolate the wave function of the coarse level in time with cubic Hermite polynomials instead of linearly
when preparing ghost zones for a finer level. The time derivatives come from the Schroedinger equation
after removing the phase rotation due to the potential, and require no additional ghost zones or MPI communication.
    * **Restriction:**
Requires self-gravity, [[OPT__INT_TIME | [Runtime-Parameters]-Interpolation#OPT__INT_TIME]]=1,
[OPT__INT_PHASE](#OPT__INT_PHASE)=0,
and either `OPT__ELBDM_KDK` or `OPT__INT_KICK_REMOVAL`.
Falls back to linear interpolation next to non-periodic boundaries of the simulation domain.

<a name="SPEC_INT_FITTED_TABLE_PATH"></a>
* #### `SPEC_INT_FITTED_TABLE_PATH` &ensp; (none=off) &ensp; [none]
    * **Description:**
Path to more accurate tables for the spectral interpolation with up to 32 input cells, for example the ghost zones of the wave
function. The tables are in `tool/table_maker/Spectral_Interpolation_Fitted/tables`. The error for waves with 3-6 coarse cells per
wavelength is 4-40 times smaller for the same cost. This strongly reduces the loss of kinetic energy when waves cross coarse-fine boundaries.
    * **Restriction:**
Same as [SPEC_INT_TABLE_PATH](#SPEC_INT_TABLE_PATH), which must be set as well.

<a name="SPEC_INT_TABLE_PATH"></a>
* #### `SPEC_INT_TABLE_PATH` &ensp; (none) &ensp; [none]
    * **Description:**
Path to the spectral interpolation table.
See [[ELBDM Spectral Interpolation | [ELBDM]-Spectral-Interpolation]] for details.
A script for downloading the table is available at
`example/test_problem/ELBDM/LSS_Hybrid/download_spectral_interpolation_tables.sh`.
    * **Restriction:**
Only applicable when enabling the compilation option
[[--spectral_interpolation | [Installation]-Option-List#--spectral_interpolation]]
and adopting [[Interpolation Scheme | [Runtime-Parameters]-Interpolation]]=8.

<a name="SPEC_INT_XY_INSTEAD_DEPHA"></a>
* #### `SPEC_INT_XY_INSTEAD_DEPHA` &ensp; (0=off, 1=on) &ensp; [1]
    * **Description:**
Interpolate x and y (real and imaginary parts in current implementation) around vortices
instead of density and phase for the spectral interpolation,
which has the advantage of being well-defined across vortices.
    * **Restriction:**
Only applicable when enabling the compilation option
[[--spectral_interpolation | [Installation]-Option-List#--spectral_interpolation]]
and adopting [[Interpolation Scheme | [Runtime-Parameters]-Interpolation]]=8.

<a name="SPEC_INT_VORTEX_THRESHOLD"></a>
* #### `SPEC_INT_VORTEX_THRESHOLD` &ensp; (&#8805;0.0) &ensp; [0.1]
    * **Description:**
Vortex detection threshold for [SPEC_INT_XY_INSTEAD_DEPHA](#SPEC_INT_XY_INSTEAD_DEPHA),
triggered when $\nabla^2 S\ dx^2 > \rm threshold$, indicating a significant phase jump.
    * **Restriction:**
Only applicable when enabling the compilation option
[[--spectral_interpolation | [Installation]-Option-List#--spectral_interpolation]]
and adopting [[Interpolation Scheme | [Runtime-Parameters]-Interpolation]]=8.

<a name="SPEC_INT_GHOST_BOUNDARY"></a>
* #### `SPEC_INT_GHOST_BOUNDARY` &ensp; (&#8805;1) &ensp; [4]
    * **Description:**
Ghost boundary size for the spectral interpolation.
    * **Restriction:**
Only applicable when enabling the compilation option
[[--spectral_interpolation | [Installation]-Option-List#--spectral_interpolation]]
and adopting [[Interpolation Scheme | [Runtime-Parameters]-Interpolation]]=8.

## Remarks


<br>

## Links
* [[Main page of Runtime Parameters | Runtime Parameters]]
* [[Main page of ELBDM | ELBDM]]