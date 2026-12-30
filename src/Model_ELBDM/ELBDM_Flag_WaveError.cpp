#include "GAMER.h"

#if ( MODEL == ELBDM )


// 15-point stencil whose transfer function approximates the error per Fourier mode when evolving the wave function on this level
// instead of the next finer level
// --> fitted to the error of a halo with self-gravity, i.e., it includes the errors due to unresolved waves and the time-step
//     and not only the (much smaller) error of the local spectral solver
// --> transfer function: ~0.7, 0.15, 5e-3 at 2, 2.5, 3 cells per wavelength along x/y/z; < 7e-3 above 3
static const int    NTap1 = 8;
static const double Tap1[NTap1] = {  0.1004, -0.0946,  0.0775, -0.0549,
                                     0.0349, -0.0186,  0.0066, -0.0010 };

// OPT__FLAG_WAVE_ERROR == 2: 17-point stencil whose transfer function is an upper bound of the error of the wave solver itself
// --> error after four steps with OPT__GRAMFE_UNITARY and DT__FLUID = 0.35, computed for plane waves from the evolution matrices
//     --> no simulation data is involved --> see tool/table_maker/Flag_WaveError
// --> transfer function: 1.1, 1.1e-1, 5.5e-3, 1.8e-3 at 2, 2.6, 3, 3.5 cells per wavelength along x/y/z; < 3e-4 above 4
static const int    NTap2 = 9;
static const double Tap2[NTap2] = { +0.151036, -0.142546, +0.119715,
                                    -0.089249, +0.058555, -0.033181,
                                    +0.015549, -0.005526, +0.001166 };




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_WaveError_Prepare
// Description :  Predict the resolution error of the wave function for all eight patches in a patch group
//
// Note        :  1. Invoked by Flag_Real() for OPT__FLAG_WAVE_ERROR
//                2. Error[] = sum over all cells and x/y/z of |h*psi|^2, where h is a high-pass stencil weighted by the
//                   error caused by insufficient resolution at each wavelength
//                   --> error energy in the same units as Mass[] (sum of density over all cells)
//                   --> sqrt( Error/Mass ) estimates the relative error of the wave function per regrid interval
//                3. The solver is applied along x, y, z separately --> the error depends on the wavelength along each axis
//
// Parameter   :  Var   : Real and imaginary parts of a patch group with WAVE_ERROR_NGHOST ghost cells on each side
//                Error : Predicted error energy of each patch (to be returned)
//                Mass  : Sum of |psi|^2 over all cells of each patch (to be returned)
//                CellError : Contribution of each cell to Error[] (to be returned)
//
// Return      :  Error[], Mass[], CellError[]
//-------------------------------------------------------------------------------------------------------
void ELBDM_WaveError_Prepare( const real *Var, double Error[], double Mass[], double CellError[][PS1][PS1][PS1] )
{

   const int NG   = WAVE_ERROR_NGHOST;
   const int Size = PS2 + 2*NG;
   const int Stride[3] = { 1, Size, SQR(Size) };

   const int     NTap = ( OPT__FLAG_WAVE_ERROR == 2 ) ? NTap2 : NTap1;
   const double *Tap  = ( OPT__FLAG_WAVE_ERROR == 2 ) ? Tap2  : Tap1;

   for (int t=0; t<8; t++)    Error[t] = Mass[t] = 0.0;

// work on one row of cells along x at a time so that the loops over cells can be vectorized
   for (int k=0; k<PS2; k++)
   for (int j=0; j<PS2; j++)
   {
      const int Idx = ( (k+NG)*Size + j+NG )*Size + NG;
      double CellErr[PS2], CellMass[PS2], Sum[PS2];

      for (int i=0; i<PS2; i++)  CellErr[i] = CellMass[i] = 0.0;

      for (int v=0; v<2; v++)
      {
         const real *Psi = Var + (long)v*CUBE(Size) + Idx;

#        pragma omp simd
         for (int i=0; i<PS2; i++)  CellMass[i] += SQR( (double)Psi[i] );

         for (int d=0; d<3; d++)
         {
#           pragma omp simd
            for (int i=0; i<PS2; i++)  Sum[i] = Tap[0]*Psi[i];

            for (int t=1; t<NTap; t++)
            {
               const double  W = Tap[t];
               const real   *R = Psi + t*Stride[d];
               const real   *L = Psi - t*Stride[d];

#              pragma omp simd
               for (int i=0; i<PS2; i++)  Sum[i] += W*( (double)R[i] + (double)L[i] );
            }

#           pragma omp simd
            for (int i=0; i<PS2; i++)  CellErr[i] += SQR( Sum[i] );
         }
      }

      for (int s=0; s<2; s++)
      {
//       convert the position within the patch group to LocalID
         const int Octant  = ( k/PS1 )*4 + ( j/PS1 )*2 + s;
         const int LocalID = ( Octant == 3 ) ? 4 : ( Octant == 4 ) ? 3 : ( Octant == 5 ) ? 6 : ( Octant == 6 ) ? 5 : Octant;

         for (int i=0; i<PS1; i++)
         {
            Error[LocalID] += CellErr [ s*PS1+i ];
            Mass [LocalID] += CellMass[ s*PS1+i ];
            CellError[LocalID][k%PS1][j%PS1][i] = CellErr[ s*PS1+i ];
         }
      }
   } // j,k

} // FUNCTION : ELBDM_WaveError_Prepare



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_WaveError_GPU
// Description :  Same as ELBDM_WaveError_Prepare() and ELBDM_WaveError_Sibling() but for all patches on the target level with GPU
//
// Note        :  Environment variable GAMER_FLAG_GPU=0 disables it (for tests)
//
// Return      :  true/false: success/must use CPU for any rank
//-------------------------------------------------------------------------------------------------------
bool ELBDM_WaveError_GPU( const int lv, const int Buffer, const float (*&Result)[28] )
{

#  ifdef GRAVITY
   static const bool Disabled = (  getenv( "GAMER_FLAG_GPU" ) != NULL  &&  atoi( getenv( "GAMER_FLAG_GPU" ) ) == 0  );

   if ( Disabled )   return false;

   return ELBDM_GhostBlock_WaveError( lv, Time[lv], ( OPT__FLAG_WAVE_ERROR == 2 ) ? NTap2 : NTap1,
                                      ( OPT__FLAG_WAVE_ERROR == 2 ) ? Tap2 : Tap1, MIN( MAX( Buffer, 0 ), PS1 ), Result );
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_WaveError_GPU



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_Flag_WaveError
// Description :  Flag a patch if its predicted error exceeds the threshold
//
// Note        :  1. Flag if Error > Threshold^2*( Mass + DensFloor*PS1^3 )
//                2. Patches that are already refined use the lower threshold FlagTable_WaveError[lv][1] to avoid
//                   refining and derefining the same patch repeatedly
//                   --> set it to a negative value to use a quarter of the refinement threshold
//                3. Negative refinement threshold disables this criterion on the target level
//
// Parameter   :  lv     : Target refinement level
//                HasSon : Whether the target patch has son patches (on any rank)
//                Error  : Error energy   returned by ELBDM_WaveError_Prepare()
//                Mass   : Sum of density returned by ELBDM_WaveError_Prepare()
//
// Return      :  "true"  if the flag criterion is     fulfilled
//                "false" if the flag criterion is NOT fulfilled
//-------------------------------------------------------------------------------------------------------
bool ELBDM_Flag_WaveError( const int lv, const bool HasSon, const double Error, const double Mass )
{

   const double Refine = FlagTable_WaveError[lv][0];
   const double Keep   = ( FlagTable_WaveError[lv][1] < 0.0 ) ? 0.25*Refine : FlagTable_WaveError[lv][1];
   const double Floor  = fmax( FlagTable_WaveError[lv][2], 0.0 );

   if ( Refine < 0.0 )  return false;

   return (  Error > SQR( (HasSon)?Keep:Refine )*( Mass + Floor*CUBE(PS1) )  );

} // FUNCTION : ELBDM_Flag_WaveError



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_WaveError_Sibling
// Description :  Sum up the predicted error in the cells close to a given sibling patch
//
// Note        :  1. Invoked by Flag_Real() to decide whether a sibling patch should be flagged as well
//                   --> only flag siblings close to unresolved waves instead of all 26 siblings
//
// Parameter   :  CellError : Error of each cell in the target patch returned by ELBDM_WaveError_Prepare()
//                Sib       : Sibling direction (0 ~ 25)
//                Buffer    : Consider cells within this distance to the face/edge/corner shared with the sibling patch
//
// Return      :  Error energy
//-------------------------------------------------------------------------------------------------------
double ELBDM_WaveError_Sibling( const double CellError[PS1][PS1][PS1], const int Sib, const int Buffer )
{

   int Start[3], End[3];

   for (int d=0; d<3; d++)
   {
      const int Dir = TABLE_01( Sib, 'x'+d, -1, 0, 1 );
      const int Buf = MIN( MAX( Buffer, 0 ), PS1 );

      Start[d] = ( Dir == 1 ) ? PS1-Buf : 0;
      End  [d] = ( Dir == -1 ) ? Buf : PS1;
   }

   double Sum = 0.0;

   for (int k=Start[2]; k<End[2]; k++)
   for (int j=Start[1]; j<End[1]; j++)
   for (int i=Start[0]; i<End[0]; i++)    Sum += CellError[k][j][i];

   return Sum;

} // FUNCTION : ELBDM_WaveError_Sibling



#endif // #if ( MODEL == ELBDM )
