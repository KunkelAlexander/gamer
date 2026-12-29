Parameters described on this page:
[OPT__BC_POT](#OPT__BC_POT), &nbsp;
[GFUNC_COEFF0](#GFUNC_COEFF0), &nbsp;
[NEWTON_G](#NEWTON_G), &nbsp;
[SOR_OMEGA](#SOR_OMEGA), &nbsp;
[SOR_MAX_ITER](#SOR_MAX_ITER), &nbsp;
[SOR_MIN_ITER](#SOR_MIN_ITER), &nbsp;
[POT_STENCIL_ORDER](#POT_STENCIL_ORDER), &nbsp;
[POT_NEIGHBOR_ITER](#POT_NEIGHBOR_ITER), &nbsp;
[OPT__POT_SYNC_LV](#OPT__POT_SYNC_LV), &nbsp;
[OPT__POT_SYNC_SKIP](#OPT__POT_SYNC_SKIP), &nbsp;
[MG_MAX_ITER](#MG_MAX_ITER), &nbsp;
[MG_NPRE_SMOOTH](#MG_NPRE_SMOOTH), &nbsp;
[MG_NPOST_SMOOTH](#MG_NPOST_SMOOTH), &nbsp;
[MG_TOLERATED_ERROR](#MG_TOLERATED_ERROR), &nbsp;
[OPT__GRA_P5_GRADIENT](#OPT__GRA_P5_GRADIENT), &nbsp;
[OPT__SELF_GRAVITY](#OPT__SELF_GRAVITY), &nbsp;
[OPT__EXT_ACC](#OPT__EXT_ACC), &nbsp;
[OPT__EXT_POT](#OPT__EXT_POT), &nbsp;
[EXT_POT_TABLE_NAME](#EXT_POT_TABLE_NAME), &nbsp;
[EXT_POT_TABLE_NPOINT_X](#EXT_POT_TABLE_NPOINT_X), &nbsp;
[EXT_POT_TABLE_NPOINT_Y](#EXT_POT_TABLE_NPOINT_Y), &nbsp;
[EXT_POT_TABLE_NPOINT_Z](#EXT_POT_TABLE_NPOINT_Z), &nbsp;
[EXT_POT_TABLE_DH_X](#EXT_POT_TABLE_DH_X), &nbsp;
[EXT_POT_TABLE_DH_Y](#EXT_POT_TABLE_DH_Y), &nbsp;
[EXT_POT_TABLE_DH_Z](#EXT_POT_TABLE_DH_Z), &nbsp;
[EXT_POT_TABLE_EDGEL_X](#EXT_POT_TABLE_EDGEL_X), &nbsp;
[EXT_POT_TABLE_EDGEL_Y](#EXT_POT_TABLE_EDGEL_Y), &nbsp;
[EXT_POT_TABLE_EDGEL_Z](#EXT_POT_TABLE_EDGEL_Z), &nbsp;
[EXT_POT_TABLE_FLOAT8](#EXT_POT_TABLE_FLOAT8), &nbsp;
[OPT__GRAVITY_EXTRA_MASS](#OPT__GRAVITY_EXTRA_MASS) &nbsp;



Parameters below are shown in the format: &ensp; **`Name` &ensp; (Valid Values) &ensp; [Default Value]**

 <a name="OPT__BC_POT"></a>
* #### `OPT__BC_POT` &ensp; (1=periodic, 2=isolated) &ensp; [none]
    * **Description:**
Gravity boundary condition. See also
[[Potential Outside the Isolated Boundaries | [Runtime-Parameters]-Refinement#potential-outside-the-isolated-boundaries]].
    * **Restriction:**

<a name="GFUNC_COEFF0"></a>
* #### `GFUNC_COEFF0` &ensp; (&#8805;0.0; <0.0 &#8594; set to default) &ensp; [depend]
    * **Description:**
Green's function coefficient for calculating the "self"
gravitational potential of each cell (i.e., the gravitational
potential contribution from the mass within the same cell).
The default value depends on the particle interpolation scheme
(`PAR_INTERP`). Set GFUNC_COEFF0=0.0 to exclude the self-potential.
    * **Restriction:**
Only applicable to the isolated boundary condition.

<a name="NEWTON_G"></a>
* #### `NEWTON_G` &ensp; (>0.0) &ensp; [conform to the unit system set by [[OPT__UNIT | [Runtime-Parameters]-Units#OPT__UNIT]]]
    * **Description:**
Gravitational constant.
    * **Restriction:**
It will be overwritten by the default value when [[OPT__UNIT | [Runtime-Parameters]-Units#OPT__UNIT]]
is on; no default when [[OPT__UNIT | [Runtime-Parameters]-Units#OPT__UNIT]] is off.

<a name="SOR_OMEGA"></a>
* #### `SOR_OMEGA` &ensp; (&#8805;0.0; <0.0 &#8594; set to default) &ensp; [1.69]
    * **Description:**
Parameter of the SOR Poisson solver for optimizing the convergence rate.
    * **Restriction:**
Only applicable when adopting the compilation option
[[--pot_scheme | [Installation]-Option-List#--pot_scheme]]=SOR.

<a name="SOR_MAX_ITER"></a>
* #### `SOR_MAX_ITER` &ensp; (&#8805;0; <0 &#8594; set to default) &ensp; [single precision=60, double precision=110]
    * **Description:**
Maximum number of iterations in the SOR Poisson solver.
The default value depends on the adopted floating-point accuracy (`FLOAT8`).
    * **Restriction:**
Only applicable when adopting the compilation option
[[--pot_scheme | [Installation]-Option-List#--pot_scheme]]=SOR.

<a name="SOR_MIN_ITER"></a>
* #### `SOR_MIN_ITER` &ensp; (&#8805;3; <0 &#8594; set to default) &ensp; [10]
    * **Description:**
Minimum number of iterations in the SOR Poisson solver.
    * **Restriction:**
Only applicable when adopting the compilation option
[[--pot_scheme | [Installation]-Option-List#--pot_scheme]]=SOR.

<a name="POT_STENCIL_ORDER"></a>
* #### `POT_STENCIL_ORDER` &ensp; (2, 4, 6) &ensp; [2]
    * **Description:**
Order of accuracy of the Laplacian in the Poisson solver on the refined levels.
2: SOR; 4: SOR with a fourth-order correction;
6: direct solver for a compact sixth-order Laplacian. It diagonalizes the Laplacian of each patch with six sets of
16x16 matrix multiplications and requires no iterations. The boundary potential of a patch is interpolated from the parent level and
corrected by the difference between the sibling patches and the parent level in the previous step, which requires no additional MPI
communication. For ELBDM wave levels, the buffer patches are kicked locally, which saves one MPI exchange per step.
Set `POT_FFT_SYMBOL`=1 for a base-level Poisson solver of similar accuracy.
    * **Restriction:**
Only applicable when adopting the compilation option
[[--pot_scheme | [Installation]-Option-List#--pot_scheme]]=SOR.
4: not supported on GPU with double precision.
6: only supports a patch size of 8; does not support particles, unsplit gravity, [OPT__EXT_POT](#OPT__EXT_POT), and
`OPT__GRAVITY_EXTRA_MASS`.

<a name="POT_NEIGHBOR_ITER"></a>
* #### `POT_NEIGHBOR_ITER` &ensp; (&#8805;0) &ensp; [0]
    * **Description:**
Number of additional iterations per step in which the boundary potential of a patch is replaced by the latest solution of its
sibling patches. Each iteration requires one MPI exchange of the potential. It is usually unnecessary with
[OPT__POT_SYNC_LV](#OPT__POT_SYNC_LV)=`MAX_LEVEL`-1 since the correction of the
boundary potential from the previous step already acts as an iteration. With unsynchronized gravity, zero iterations can leave errors of
a few percent in a fast changing potential (e.g., mergers). At least two iterations are always performed without a previous step
(e.g., during initialization).
    * **Restriction:**
Only for [POT_STENCIL_ORDER](#POT_STENCIL_ORDER)=6.

<a name="OPT__POT_SYNC_LV"></a>
* #### `OPT__POT_SYNC_LV` &ensp; (0=off, 1 &#8804; input < NLEVEL) &ensp; [0]
    * **Description:**
Synchronize gravity on levels 0 to `OPT__POT_SYNC_LV` but not the time-steps of the wave function (ELBDM only). Levels below `OPT__POT_SYNC_LV`
still take their own large steps. Their potential is solved at every step of level `OPT__POT_SYNC_LV`, using the density of the
finer levels in the refined regions and the wave function interpolated in time elsewhere. Without this option, the potential
at the end of a coarse step relies on the density predicted by the coarse level in the refined regions. This delays the motion of halos and
leads to errors of a few percent in a fast changing potential (e.g., mergers).
The recommended value is `MAX_LEVEL`-1. It is as accurate as sharing the time-step among all these levels
([[OPT__DT_SYNC_LV | [Runtime-Parameters]-Timestep#OPT__DT_SYNC_LV]]) but much cheaper, especially for large simulation domains: each coarse level
requires one additional solution of the Poisson equation and the MPI exchange of the density and potential per step
of level `OPT__POT_SYNC_LV`, but no additional steps of the wave function. The wave function is only exchanged next to the coarse-fine
boundaries. This option also reduces the MPI traffic after the fix-up operations since only the changed patches are exchanged.
It works best together with [[OPT__ELBDM_KICK_CORR | [Runtime-Parameters]-ELBDM#OPT__ELBDM_KICK_CORR]]=1,
[[OPT__DT_GRAVITY_LEAF | [Runtime-Parameters]-ELBDM#OPT__DT_GRAVITY_LEAF]]=1, and [[DT__GRAVITY | [Runtime-Parameters]-Timestep#DT__GRAVITY]]=0.25,
which reduce the number of steps on level `OPT__POT_SYNC_LV` and thus the number of synchronized Poisson solvers.
Set [[OPT__DT_SYNC_LV | [Runtime-Parameters]-Timestep#OPT__DT_SYNC_LV]]=0 when using this option. If the highest populated level is lower than
`OPT__POT_SYNC_LV`, that level is used instead.
    * **Restriction:**
Only for [POT_STENCIL_ORDER](#POT_STENCIL_ORDER)=6, [[OPT__ELBDM_KDK | [Runtime-Parameters]-ELBDM#OPT__ELBDM_KDK]]=1, and
[[OPT__FIXUP_RESTRICT | [Runtime-Parameters]-Hydro#OPT__FIXUP_RESTRICT]]=1. For `ELBDM_HYBRID`, it must not be lower than the first wave level.
Does not support OPT__UNFOLD_DENS, OPT__MINIMIZE_MPI_BARRIER, OPT__EXT_POT, OPT__EXT_ACC, source terms, OPT__RESET_FLUID, and particles.

<a name="OPT__POT_SYNC_SKIP"></a>
* #### `OPT__POT_SYNC_SKIP` &ensp; (0=off, 1=on) &ensp; [1]
    * **Description:**
Skip the patches far from the refined regions when solving the potential of a coarse level in the middle of its step for
[OPT__POT_SYNC_LV](#OPT__POT_SYNC_LV). Finer levels only need the potential around the refined regions at these times.
The Poisson equation is thus only solved in the patch groups containing or next to the father patches of refined regions.
The potential in their siblings is estimated by adding the change of the parent-level potential to the previous potential.
All patches are solved at the end of the step. The base level is always solved everywhere with FFT.
    * **Restriction:**
Only for [OPT__POT_SYNC_LV](#OPT__POT_SYNC_LV)>0. Has no effect for [POT_NEIGHBOR_ITER](#POT_NEIGHBOR_ITER)>0.

<a name="MG_MAX_ITER"></a>
* #### `MG_MAX_ITER` &ensp; (&#8805;0; <0 &#8594; set to default) &ensp; [single precision=10, double precision=20]
    * **Description:**
Maximum number of iterations in the multigrid Poisson solver.
The default value depends on the adopted floating-point accuracy ([[--double | [Installation]-Option-List#--double]]).
    * **Restriction:**
Only applicable when adopting the compilation option
[[--pot_scheme | [Installation]-Option-List#--pot_scheme]]=MG.

<a name="MG_NPRE_SMOOTH"></a>
* #### `MG_NPRE_SMOOTH` &ensp; (&#8805;0; <0 &#8594; set to default) &ensp; [3]
    * **Description:**
Number of pre-smoothing steps in the multigrid Poisson solver.
    * **Restriction:**
Only applicable when adopting the compilation option
[[--pot_scheme | [Installation]-Option-List#--pot_scheme]]=MG.

<a name="MG_NPOST_SMOOTH"></a>
* #### `MG_NPOST_SMOOTH` &ensp; (&#8805;0; <0 &#8594; set to default) &ensp; [3]
    * **Description:**
Number of post-smoothing steps in the multigrid Poisson solver.
    * **Restriction:**
Only applicable when adopting the compilation option
[[--pot_scheme | [Installation]-Option-List#--pot_scheme]]=MG.

<a name="MG_TOLERATED_ERROR"></a>
* #### `MG_TOLERATED_ERROR` &ensp; (&#8805;0.0; <0.0 &#8594; set to default) &ensp; [single precision=1e-6, double precision=1e-15]
    * **Description:**
Maximum tolerable error in the multigrid Poisson solver.
    * **Restriction:**
Only applicable when adopting the compilation option
[[--pot_scheme | [Installation]-Option-List#--pot_scheme]]=MG.

<a name="OPT__GRA_P5_GRADIENT"></a>
* #### `OPT__GRA_P5_GRADIENT` &ensp; (0=off, 1=on) &ensp; [0]
    * **Description:**
Use 5-point instead of 3-point gradient for calculating the
gravitational acceleration from potential.
*This functionality is only experimental.*
    * **Restriction:**
Must manually set `#define GRA_GHOST_SIZE 2` (and `#define USG_GHOST_SIZE 2`
as well when adopting the compilation option
[[--unsplit_gravity | [Installation]-Option-List#--unsplit_gravity]])
in the header file `Macro.h`. Unsupported for particle update.

<a name="OPT__SELF_GRAVITY"></a>
* #### `OPT__SELF_GRAVITY` &ensp; (0=off, 1=on) &ensp; [1]
    * **Description:**
Enable self-gravity.
    * **Restriction:**

<a name="OPT__EXT_ACC"></a>
* #### `OPT__EXT_ACC` &ensp; (0=off, 1=on) &ensp; [0]
    * **Description:**
Add external acceleration. See
[[ External Acceleration/Potential | Gravity#external-accelerationpotential]]
for how to specify external acceleration.
    * **Restriction:**
Not applicable to the wave dark matter simulations
([[--model | [Installation]-Option-List#--model]]=ELBDM).

<a name="OPT__EXT_POT"></a>
* #### `OPT__EXT_POT` &ensp; (0=off, 1=function, 2=table) &ensp; [0]
    * **Description:**
Add external potential. See
[[ External Acceleration/Potential | Gravity#external-accelerationpotential]]
for how to specify external potential.
    * **Restriction:**

<a name="EXT_POT_TABLE_NAME"></a>
* #### `EXT_POT_TABLE_NAME` &ensp; (string) &ensp; [none]
    * **Description:**
For [OPT__EXT_POT](#OPT__EXT_POT)`=2`: table name.
    * **Restriction:**

<a name="EXT_POT_TABLE_NPOINT_X"></a>
* #### `EXT_POT_TABLE_NPOINT_X` &ensp; (>1) &ensp; [none]
    * **Description:**
For [OPT__EXT_POT](#OPT__EXT_POT)`=2`: table size (i.e., number of data points) along the x direction.
    * **Restriction:**

<a name="EXT_POT_TABLE_NPOINT_Y"></a>
* #### `EXT_POT_TABLE_NPOINT_Y` &ensp; (>1) &ensp; [none]
    * **Description:**
See [EXT_POT_TABLE_NPOINT_X](#EXT_POT_TABLE_NPOINT_X).
    * **Restriction:**

<a name="EXT_POT_TABLE_NPOINT_Z"></a>
* #### `EXT_POT_TABLE_NPOINT_Z` &ensp; (>1) &ensp; [none]
    * **Description:**
See [EXT_POT_TABLE_NPOINT_X](#EXT_POT_TABLE_NPOINT_X).
    * **Restriction:**

<a name="EXT_POT_TABLE_DH_X"></a>
* #### `EXT_POT_TABLE_DH_X` &ensp; (>0.0) &ensp; [none]
    * **Description:**
For [OPT__EXT_POT](#OPT__EXT_POT)`=2`: spatial interval along the x direction between adjacent tabular data.
    * **Restriction:**

<a name="EXT_POT_TABLE_DH_Y"></a>
* #### `EXT_POT_TABLE_DH_Y` &ensp; (>0.0) &ensp; [none]
    * **Description:**
See [EXT_POT_TABLE_DH_X](#EXT_POT_TABLE_DH_X).
    * **Restriction:**

<a name="EXT_POT_TABLE_DH_Z"></a>
* #### `EXT_POT_TABLE_DH_Z` &ensp; (>0.0) &ensp; [none]
    * **Description:**
See [EXT_POT_TABLE_DH_X](#EXT_POT_TABLE_DH_X).
    * **Restriction:**

<a name="EXT_POT_TABLE_EDGEL_X"></a>
* #### `EXT_POT_TABLE_EDGEL_X` &ensp; (cover the simulation domain plus ghost zones) &ensp; [none]
    * **Description:**
For [OPT__EXT_POT](#OPT__EXT_POT)`=2`: starting x coordinate of the tabular data.
    * **Restriction:**
Must cover the simulation domain plus gravity ghost zones. Specifically, `EXT_POT_TABLE_EDGEL_X` must be
smaller or equal to `DomainLeftEdge - 1*RootLevelCell` and
`EXT_POT_TABLE_EDGEL_X + (EXT_POT_TABLE_NPOINT_X-1)*EXT_POT_TABLE_DH`
must be larger or equal to `DomainRightEdge + 1*RootLevelCell`.

<a name="EXT_POT_TABLE_EDGEL_Y"></a>
* #### `EXT_POT_TABLE_EDGEL_Y` &ensp; (cover the simulation domain) &ensp; [none]
    * **Description:**
See [EXT_POT_TABLE_EDGEL_X](#EXT_POT_TABLE_EDGEL_X).
    * **Restriction:**

<a name="EXT_POT_TABLE_EDGEL_Z"></a>
* #### `EXT_POT_TABLE_EDGEL_Z` &ensp; (cover the simulation domain) &ensp; [none]
    * **Description:**
See [EXT_POT_TABLE_EDGEL_X](#EXT_POT_TABLE_EDGEL_X).
    * **Restriction:**

<a name="EXT_POT_TABLE_FLOAT8"></a>
* #### `EXT_POT_TABLE_FLOAT8` &ensp; (0=single precision, 1=double precision; <0 &#8594; set to default) &ensp; [-1]
    * **Description:**
For [OPT__EXT_POT](#OPT__EXT_POT)`=2`: floating-point accuracy of the tabular data.
**NOT SUPPORTED YET!!** The code currently only supports the default setting,
which matches the floating-point accuracy specified by
[[--double | [Installation]-Option-List#--double]] during compilation.
    * **Restriction:**

<a name="OPT__GRAVITY_EXTRA_MASS"></a>
* #### `OPT__GRAVITY_EXTRA_MASS` &ensp; (0=off, 1=on) &ensp; [0]
    * **Description:**
Enable extra mass in the gravity solver.
Mass introduced here is only used for gravity (e.g., Poisson equation) and
is excluded from other equations (e.g., hydro/MHD/Schrödinger) and output data.
Refer to [[Extra Mass | Gravity#extra-mass]] for details.
    * **Restriction:**


## Remarks


<br>

## Links
* [[Main page of Runtime Parameters | Runtime Parameters]]
* [[Main page of Gravity | Gravity]]
