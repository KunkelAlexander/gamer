# Tables for `SPEC_INT_FITTED_TABLE_PATH`

More accurate coefficients for the spectral interpolation (`OPT__FLU_INT_SCHEME = OPT__REF_FLU_INT_SCHEME = 8`) with up to 32 input cells.
They replace the files `interpolation_tables/N=*.bin` in `SPEC_INT_TABLE_PATH`, which are based on the Gram-Fourier continuation.
Both use the same number of coarse cells and cost the same.

Set `SPEC_INT_FITTED_TABLE_PATH` to the directory `tables` in this folder. `SPEC_INT_TABLE_PATH` is still required.

Error of the ghost zones of the wave function (12 coarse cells --> 8 fine cells):

| coarse cells per wavelength | 3 | 3.5 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|
| original | 2e-2 | 2e-2 | 8e-3 | 1e-3 | 3e-4 | 2e-5 |
| fitted   | 5e-3 | 2e-3 | 2e-4 | 2e-4 | 2e-5 | 2e-5 |

`make_tables.py` computes the tables in about a minute.
