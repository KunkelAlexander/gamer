# Table for `OPT__GRAMFE_UNITARY`

`gramfe_unitary.tab` holds the mass-conserving evolution matrix of the local spectral solver
(`WAVE_GRAMFE` with `GRAMFE_MATMUL`, `PATCH_SIZE=8`) at 61 timesteps, 0 to 3 times the step for `DT__FLUID=0.2`.

## Usage

```
OPT__GRAMFE_UNITARY     1
GRAMFE_UNITARY_TABLE    /path/to/gramfe_unitary.tab
OPT__FIXUP_FLUX         1
```

## Method

One step on a patch group is the product of two layers of unitary 16x16 matrices:

* `W` mixes the 16 cells centred on each patch-group boundary (cells -8 to 7 and 8 to 23)
* `V` mixes the 16 cells of the patch group (cells 0 to 15)

Unitary matrices conserve mass for any step, and the mass each layer moves across a face is the exact flux
used by `OPT__FIXUP_FLUX`. `W` and `V` were fitted so that `V*W` follows the exact free evolution of resolved waves.
Above about 1.3 times the reference step, the phase of unresolved waves is limited to 1.88 rad per axis and step,
which avoids their resonance with the gravity kicks.

GAMER interpolates the table to the current step (8-point Lagrange) and restores unitarity to machine precision.

## Limits

* `DT__FLUID <= 0.35`: energy drift below 1% over 100,000 steps in a uniform-grid test. At 0.4, halos heat slowly.
* Below about 0.4 times the reference step, the original matrix is more accurate.
* Abrupt changes of the step heat halos slowly. Use `OPT__DT_EQUAL_SUBSTEP`.

## Format

Binary, little-endian, `float64`: number of nodes `N`, number of interpolation points, `0.5*dt/(ELBDM_ETA*dh^2)` of the reference step,
steps `[N]`, `W[N][16][16][2]`, `V[N][16][16][2]` (the last index is real/imaginary).

## Fit

`fit/` has the scripts that produced the table, for reference: `path2.py`, `path3.py`, then `path4.py`.
They are research scripts, and `path4.py` calls the final table `gramfe_unitary_cap.tab`.
