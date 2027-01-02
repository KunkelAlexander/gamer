#include "GAMER.h"

#ifdef GRAVITY


#define PMAT_SRC_GHOST  2                                         // ghost zones required by the source filter of the compact stencil
#define PMAT_RHO_GHOST  ( RHO_GHOST_SIZE + PMAT_SRC_GHOST )       // ghost zones of the density
#define PMAT_RHO_NXT    ( PS1 + 2*PMAT_RHO_GHOST )
#define PMAT_CFD_NXT    ( PS2 + 2*PMAT_RHO_GHOST )
#define PMAT_POT_GHOST  ( RHO_GHOST_SIZE + 1 )                    // ghost zones of the potential (one layer of boundary cells)
#define PMAT_POT_NXT    ( PS1 + 2*PMAT_POT_GHOST )
#define PMAT_PSI_GHOST  8                                         // ghost zones of the wave function for the unfolded density
#define PMAT_PSI_NXT    ( PS2 + 2*PMAT_PSI_GHOST )
#define PMAT_NBATCH     64                                        // number of patch groups prepared at a time


#if ( MODEL == ELBDM )
// corrected kick (see ELBDM_KickCorr.cpp)
extern int  ELBDM_KickCorr_Mode;                                  // potential to be used
extern real (*ELBDM_KickCorr_Block)[ CUBE(PS1) ];                 // source term in all patches and ghost blocks
#endif

// data shared by the functions in this file and Poi_Close() during Poi_MatrixSolver()
static int    Iteration = 0;                                      // 0: boundary potential from the coarse level
static bool   WarmStart = false;                                  // iteration 0: add the correction of the previous step
static double WarmTime  = NULL_REAL;                              // time of the potential in the previous step
static real   Const     = 0.0;                                      // (coefficient in front of the RHS in the Poisson eq.)*dh^2
static bool   Unfold    = false;                                  // use the unfolded density
static bool   UseBlock  = false;                                  // use the ghost blocks (OPT__GHOST_BLOCK)
static int    DensSg    = NULL_INT;                               // sandglass storing the unfolded density in pot[]
static real **CFDens    = NULL;                                   // density around the patch groups next to coarse-fine boundaries
static real (*Source)[RHO_NXT][RHO_NXT][RHO_NXT] = NULL;          // source term of all real patches (only for neighbor iterations)
real (*Poi_Matrix_NewPot)[PS1][PS1][PS1]         = NULL;          // new potential of all real patches (see Poi_Close)
bool Poi_Matrix_UseGPU                           = false;         // prepare the source term on GPU (see InvokeSolver)

// sibling index of a cell region (z,y,x = 0/1/2 --> left/center/right)
static const int SibID[3][3][3] = {  { {18, 10, 19}, {14,   4, 16}, {20, 11, 21} },
                                     { { 6,  2,  7}, { 0, 999,  1}, { 8,  3,  9} },
                                     { {22, 12, 23}, {15,   5, 17}, {24, 13, 25} }  };




//-------------------------------------------------------------------------------------------------------
// Function    :  UseUnfoldedDensity
// Description :  Check whether the Poisson solver on the target level uses the unfolded density
//-------------------------------------------------------------------------------------------------------
static bool UseUnfoldedDensity( const int lv )
{

#  if   ( MODEL != ELBDM )
   return false;
#  elif ( ELBDM_SCHEME == ELBDM_HYBRID )
   return ( lv > 0  &&  POT_STENCIL_ORDER == 6  &&  OPT__UNFOLD_DENS  &&  amr->use_wave_flag[lv] );
#  else
   return ( lv > 0  &&  POT_STENCIL_ORDER == 6  &&  OPT__UNFOLD_DENS );
#  endif

} // FUNCTION : UseUnfoldedDensity




//-------------------------------------------------------------------------------------------------------
// Function    :  UseBufferKick
// Description :  Check whether the wave function of the buffer patches can be updated by Poi_KickBufferPatch()
//-------------------------------------------------------------------------------------------------------
static bool UseBufferKick( const int lv )
{

#  if ( MODEL == ELBDM  &&  defined LOAD_BALANCE  &&  NCOMP_PASSIVE == 0  &&  !defined QUARTIC_SELF_INTERACTION  && \
        !defined FEEDBACK  &&  !defined STAR_FORMATION  &&  !defined SUPPORT_GRACKLE )

   if ( lv == 0  ||  POT_STENCIL_ORDER != 6  ||  MPI_NRank == 1  ||  OPT__MINIMIZE_MPI_BARRIER )   return false;

#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   if ( !amr->use_wave_flag[lv] )   return false;
#  endif

// all ghost zones must include complete patches since the MPI lists of the fluid data and potential are different
   if ( Flu_ParaBuf != PS1  ||  Pot_ParaBuf != PS1 )  return false;

// no other operation is allowed to change the data after the gravity solver
   if ( SrcTerms.Any  ||  OPT__RESET_FLUID  ||  OPT__EXT_ACC )   return false;

   return true;

#  else

   return false;

#  endif

} // FUNCTION : UseBufferKick




//-------------------------------------------------------------------------------------------------------
// Function    :  Poi_GetBufferDensity
// Description :  Update the fluid data of the buffer patches required by the Poisson solver
//
// Note        :  1. Exchange the wave function instead of the density if (i) using the unfolded density or (ii) the buffer
//                   patches will be updated by Poi_KickBufferPatch() afterwards
//                2. (i) without (ii) does not update the density of the buffer patches
//
// Parameter   :  lv       : Target refinement level
//                FluSg    : Sandglass of the fluid data
//                WithKick : Followed by the gravity solver
//-------------------------------------------------------------------------------------------------------
void Poi_GetBufferDensity( const int lv, const int FluSg, const bool WithKick )
{

#  if ( MODEL == ELBDM )
   const bool Kick = WithKick  &&  UseBufferKick( lv );

   if ( UseUnfoldedDensity( lv )  ||  Kick )
   {
//    Poi_KickBufferPatch() requires the complete ghost zones of the fluid solver
      const int ParaBuf = MAX( PMAT_PSI_GHOST, Flu_ParaBuf );

      Buf_GetBufferData( lv, FluSg, NULL_INT, NULL_INT, DATA_GENERAL, _REAL|_IMAG, _NONE, ParaBuf, USELB_YES );

      if ( Kick )
      {
#        pragma omp parallel for schedule( runtime )
         for (int PID=amr->NPatchComma[lv][1]; PID<amr->NPatchComma[lv][3]; PID++)
         {
            real (*Fluid)[PS1][PS1][PS1] = amr->patch[FluSg][lv][PID]->fluid;

            if ( Fluid == NULL )    continue;

            for (int k=0; k<PS1; k++)
            for (int j=0; j<PS1; j++)
            for (int i=0; i<PS1; i++)
               Fluid[DENS][k][j][i] = SQR( Fluid[REAL][k][j][i] ) + SQR( Fluid[IMAG][k][j][i] );
         }

//       same correction as for the real patches
         ELBDM_CoveredDensity( lv, FluSg, 1-FluSg, true );
      }

      return;
   }
#  endif

   Buf_GetBufferData( lv, FluSg, NULL_INT, NULL_INT, DATA_GENERAL, _DENS, _NONE, Rho_ParaBuf, USELB_YES );

} // FUNCTION : Poi_GetBufferDensity




//-------------------------------------------------------------------------------------------------------
// Function    :  Poi_KickBufferPatch
// Description :  Update the wave function of the buffer patches after the gravity solver without MPI communication
//
// Note        :  1. Poi_GetBufferDensity() has already sent the wave function before the kick to all buffer patches, and the
//                   potential has been exchanged as well
//                   --> Apply the same kick to the buffer patches instead of exchanging the wave function again
//                2. Identical to exchanging the data after the kick except for the round-off errors of the kick on GPU
//                3. Must be invoked after exchanging the potential
//
// Parameter   :  lv       : Target refinement level
//                SaveSg_* : Sandglasses of the fluid data and potential
//                dt       : Time interval of the gravity solver
//
// Return      :  true/false --> buffer patches have/haven't been updated
//-------------------------------------------------------------------------------------------------------
bool Poi_KickBufferPatch( const int lv, const int SaveSg_Flu, const int SaveSg_Pot, const double dt )
{

   if (  !UseBufferKick( lv )  )    return false;

#  if ( MODEL == ELBDM )
   const real EtaDt = (real)ELBDM_ETA*(real)dt;

#  pragma omp parallel for schedule( runtime )
   for (int PID=amr->NPatchComma[lv][1]; PID<amr->NPatchComma[lv][3]; PID++)
   {
      real (*Fluid)[PS1][PS1][PS1] = amr->patch[SaveSg_Flu][lv][PID]->fluid;
      real (*Pot  )[PS1][PS1]      = amr->patch[SaveSg_Pot][lv][PID]->pot;

      if ( Fluid == NULL  ||  Pot == NULL )  continue;

      for (int k=0; k<PS1; k++)
      for (int j=0; j<PS1; j++)
      for (int i=0; i<PS1; i++)
      {
         const real Re        = Fluid[REAL][k][j][i];
         const real Im        = Fluid[IMAG][k][j][i];
         const real Phase     = EtaDt*Pot[k][j][i];
         const real Cos_Phase = COS( Phase );
         const real Sin_Phase = SIN( Phase );

         Fluid[REAL][k][j][i] = Cos_Phase*Re + Sin_Phase*Im;
         Fluid[IMAG][k][j][i] = Cos_Phase*Im - Sin_Phase*Re;
      }
   }
#  endif

   return true;

} // FUNCTION : Poi_KickBufferPatch




//-------------------------------------------------------------------------------------------------------
// Function    :  HasCoarseNeighbor
// Description :  Check whether any patch in a patch group has a missing sibling patch
//-------------------------------------------------------------------------------------------------------
static bool HasCoarseNeighbor( const int lv, const int PID0 )
{

   for (int PID=PID0; PID<PID0+8; PID++)
   for (int s=0; s<26; s++)
      if ( amr->patch[0][lv][PID]->sibling[s] < 0 )   return true;

   return false;

} // FUNCTION : HasCoarseNeighbor



#if ( MODEL == ELBDM )
//-------------------------------------------------------------------------------------------------------
// Function    :  UnfoldDensity
// Description :  Compute the density without the leading aliasing error and store it in pot[] of the target sandglass
//
// Note        :  1. |psi|^2 has twice the wavenumber of psi and is under-resolved on the same grid when psi has fewer than
//                   about four cells per wavelength. The unresolved part is folded back to longer wavelengths
//                2. The density is computed a second time on the grid shifted by half a cell in all directions, interpolated
//                   back, and averaged with the original one. The folded parts of an odd number of directions have opposite
//                   signs on the two grids and cancel
//                3. The filter is exact for constants. The total mass is unchanged except for the ghost zones filled by
//                   interpolation next to coarse-fine boundaries
//                4. pot[] of the target sandglass will be overwritten by the potential afterwards
//                5. Also store the density in the ghost zones of all patch groups next to coarse-fine boundaries (CFDens)
//-------------------------------------------------------------------------------------------------------
static void UnfoldDensity( const int lv, const double PrepTime, const int SaveSg_Pot )
{

// filters to shift the wave function and the density by half a cell
// --> exact for polynomials up to the third order; remaining coefficients minimize the maximum error above three cells per wavelength
   const real FilP[4]           = { (real)+0.61400903, (real)-0.14911684, (real)+0.04134334, (real)-0.00623553 };
   const real Fil [4]           = { (real)+0.61724716, (real)-0.15938792, (real)+0.05198555, (real)-0.00984479 };
   const bool IntPhase_No       = false;
   const bool DE_Consistency_No = false;
   const real MinDens_No        = -1.0;
   const real MinPres_No        = -1.0;
   const real MinTemp_No        = -1.0;
   const real MinEntr_No        = -1.0;
   const int  N                 = PMAT_PSI_NXT;
   const int  NPG_Total         = amr->NPatchComma[lv][1]/8;

// allocate memory only once
   static real (*Psi)[2][PMAT_PSI_NXT][PMAT_PSI_NXT][PMAT_PSI_NXT] = NULL;
   if ( Psi == NULL )   Psi = new real [PMAT_NBATCH][2][PMAT_PSI_NXT][PMAT_PSI_NXT][PMAT_PSI_NXT];

// the fluid solver will require the same ghost zones in the next step if this level is not synchronized with its parent level yet
   const bool Reuse = ( PMAT_PSI_GHOST == FLU_GHOST_SIZE  &&  PrepTime < Time[lv-1]  &&
                        !Mis_CompareRealValue( PrepTime, Time[lv-1], NULL, false ) );

   if ( Reuse  &&  !UseBlock )   Prepare_PatchData_ReuseGhostZone( lv, true, _REAL|_IMAG, PrepTime, PMAT_PSI_GHOST, OPT__FLU_INT_SCHEME );

   for (int Start=0; Start<NPG_Total; Start+=PMAT_NBATCH)
   {
      const int NPG = MIN( PMAT_NBATCH, NPG_Total-Start );
      int PID0_List[PMAT_NBATCH];

      for (int t=0; t<NPG; t++)  PID0_List[t] = 8*(Start+t);

      if ( UseBlock )
         ELBDM_GhostBlock_Assemble( lv, PrepTime, NPG, PID0_List, (real (*)[2][ CUBE(PS2+2*PS1) ])Psi, NULL );
      else
      Prepare_PatchData( lv, PrepTime, Psi[0][0][0][0], NULL, PMAT_PSI_GHOST, NPG, PID0_List, _REAL|_IMAG, _NONE,
                         OPT__FLU_INT_SCHEME, INT_NONE, UNIT_PATCHGROUP, NSIDE_26, IntPhase_No, OPT__BC_FLU, BC_POT_NONE,
                         MinDens_No, MinPres_No, MinTemp_No, MinEntr_No, DE_Consistency_No );

#     pragma omp parallel
      {
         real *A = new real [ CUBE(PMAT_PSI_NXT) ];
         real *B = new real [ CUBE(PMAT_PSI_NXT) ];
         real *D = new real [ CUBE(PMAT_PSI_NXT) ];

#        pragma omp for schedule( runtime )
         for (int t=0; t<NPG; t++)
         {
            const int Str[3] = { 1, N, N*N };

            for (int n=0; n<CUBE(N); n++)    D[n] = (real)0.0;

//          a. density on the shifted grid; cell i of the shifted grid is located at i+1/2
            for (int v=0; v<2; v++)
            {
               const real *In = Psi[t][v][0][0];

               for (int d=0; d<3; d++)
               {
//                range of the output cells along x/y/z: reduced in the directions already interpolated
                  int Lo[3], Hi[3];
                  for (int e=0; e<3; e++)
                  {
                     Lo[e] = ( e <= d ) ? 3   : 0;
                     Hi[e] = ( e <= d ) ? N-4 : N;
                  }

                  real *Out = ( d == 1 ) ? B : A;
                  const real *InD = ( d == 0 ) ? In : ( d == 1 ) ? A : B;
                  const int s = Str[d];

                  for (int k=Lo[2]; k<Hi[2]; k++)
                  for (int j=Lo[1]; j<Hi[1]; j++)
                  {
                     const int Idx0 = ( k*N + j )*N;

#                    pragma omp simd
                     for (int n=Idx0+Lo[0]; n<Idx0+Hi[0]; n++)
                        Out[n] = FilP[0]*( InD[n    ] + InD[n+  s] ) + FilP[1]*( InD[n-  s] + InD[n+2*s] )
                               + FilP[2]*( InD[n-2*s] + InD[n+3*s] ) + FilP[3]*( InD[n-3*s] + InD[n+4*s] );
                  }
               } // for (int d=0; d<3; d++)

               for (int k=3; k<N-4; k++)
               for (int j=3; j<N-4; j++)
#              pragma omp simd
               for (int n=(k*N+j)*N+3; n<(k*N+j)*N+N-4; n++)   D[n] += SQR( A[n] );
            } // for (int v=0; v<2; v++)


//          b. interpolate it back to the original grid
            for (int d=0; d<3; d++)
            {
               int Lo[3], Hi[3];
               for (int e=0; e<3; e++)
               {
                  Lo[e] = ( e <= d ) ? PMAT_PSI_GHOST     : 3;
                  Hi[e] = ( e <= d ) ? PMAT_PSI_GHOST+PS2 : N-4;
               }

               real *Out = ( d == 1 ) ? B : A;
               const real *InD = ( d == 0 ) ? D : ( d == 1 ) ? A : B;
               const int s = Str[d];

               for (int k=Lo[2]; k<Hi[2]; k++)
               for (int j=Lo[1]; j<Hi[1]; j++)
               {
                  const int Idx0 = ( k*N + j )*N;

#                 pragma omp simd
                  for (int n=Idx0+Lo[0]; n<Idx0+Hi[0]; n++)
                     Out[n] = Fil[0]*( InD[n-  s] + InD[n    ] ) + Fil[1]*( InD[n-2*s] + InD[n+  s] )
                            + Fil[2]*( InD[n-3*s] + InD[n+2*s] ) + Fil[3]*( InD[n-4*s] + InD[n+3*s] );
               }
            } // for (int d=0; d<3; d++)


//          c. density in the ghost zones without sibling patches: from the interpolated wave function
            if (  HasCoarseNeighbor( lv, PID0_List[t] )  )
            {
               const int   Off  = PMAT_PSI_GHOST - PMAT_RHO_GHOST;
               real       *Dens = new real [ CUBE(PMAT_CFD_NXT) ];

               for (int k=0, n=0; k<PMAT_CFD_NXT; k++)
               for (int j=0;      j<PMAT_CFD_NXT; j++)
               for (int i=0;      i<PMAT_CFD_NXT; i++, n++)
                  Dens[n] = SQR( Psi[t][0][k+Off][j+Off][i+Off] ) + SQR( Psi[t][1][k+Off][j+Off][i+Off] );

               CFDens[Start+t] = Dens;
            }


//          d. average the two estimates
            for (int LocalID=0; LocalID<8; LocalID++)
            {
               const int PID = PID0_List[t] + LocalID;
               const int i0  = PMAT_PSI_GHOST + TABLE_02( LocalID, 'x', 0, PS1 );
               const int j0  = PMAT_PSI_GHOST + TABLE_02( LocalID, 'y', 0, PS1 );
               const int k0  = PMAT_PSI_GHOST + TABLE_02( LocalID, 'z', 0, PS1 );

               for (int k=0; k<PS1; k++)
               for (int j=0; j<PS1; j++)
               for (int i=0; i<PS1; i++)
               {
                  const int  n    = ( (k0+k)*N + j0+j )*N + i0+i;
                  const real Dens = SQR( Psi[t][0][k0+k][j0+j][i0+i] ) + SQR( Psi[t][1][k0+k][j0+j][i0+i] );

                  amr->patch[SaveSg_Pot][lv][PID]->pot[k][j][i] = (real)0.5*( Dens + A[n] );
               }
            }
         } // for (int t=0; t<NPG; t++)

         delete [] A;
         delete [] B;
         delete [] D;
      } // OpenMP parallel region
   } // for (int Start=0; Start<NPG_Total; Start+=PMAT_NBATCH)

   if ( Reuse  &&  !UseBlock )   Prepare_PatchData_ReuseGhostZone( lv, false, _NONE, NULL_REAL, NULL_INT, INT_NONE );

} // FUNCTION : UnfoldDensity
#endif // #if ( MODEL == ELBDM )




//-------------------------------------------------------------------------------------------------------
// Function    :  PrepareSource
// Description :  Prepare the source term of the compact 6th-order Laplacian (without the boundary potential)
//
// Note        :  1. Source = Rho + D4(Rho)/12 + Bi(Rho)/360 + Mixed(Rho)/180, where D4 is the 4th-order Laplacian, and Bi and Mixed
//                   are 2nd-order discretizations of the biharmonic operator and the sum of the mixed 4th derivatives (dh=1)
//
// Parameter   :  lv        : Target refinement level
//                PrepTime  : Target physical time
//                Src       : Array to store the results
//                NPG       : Number of patch groups
//                PID0_List : List recording the patch indices with LocalID==0 to be prepared
//-------------------------------------------------------------------------------------------------------
static void PrepareSource( const int lv, const double PrepTime, real Src[][RHO_NXT][RHO_NXT][RHO_NXT], const int NPG,
                           const int *PID0_List )
{

#  if ( MODEL == ELBDM )
// second Poisson equation of the corrected kick
   if ( ELBDM_KickCorr_Mode == 2  &&  !UseBlock )
   {
      ELBDM_KickCorr_PrepareSource( lv, PrepTime, Const, Src, NPG, PID0_List );
      return;
   }
#  endif

   const int  M           = PMAT_RHO_NXT;
#  ifdef COMOVING
   const bool Comoving    = true;
#  else
   const bool Comoving    = false;
#  endif
   const real RhoSubtract = ( OPT__BC_POT == BC_POT_PERIODIC ) ? (real)AveDensity_Init : ( Comoving ) ? (real)1.0 : (real)0.0;

   const int FluSg = (  Mis_CompareRealValue( PrepTime, amr->FluSgTime[lv][ amr->FluSg[lv] ], NULL, false )  )
                     ? amr->FluSg[lv] : 1-amr->FluSg[lv];

   static real (*Dens)[PMAT_RHO_NXT][PMAT_RHO_NXT][PMAT_RHO_NXT] = NULL;
   static int  NPG_Max = 0;

// original density
   if ( !Unfold  &&  !UseBlock )
   {
      const bool IntPhase_No       = false;
      const bool DE_Consistency_No = false;
      const real Min_No            = -1.0;

      if ( NPG > NPG_Max )
      {
         delete [] Dens;
         Dens    = new real [8*NPG][PMAT_RHO_NXT][PMAT_RHO_NXT][PMAT_RHO_NXT];
         NPG_Max = NPG;
      }

      Prepare_PatchData( lv, PrepTime, Dens[0][0][0], NULL, PMAT_RHO_GHOST, NPG, PID0_List, _TOTAL_DENS, _NONE,
                         OPT__RHO_INT_SCHEME, INT_NONE, UNIT_PATCH, NSIDE_26, IntPhase_No, OPT__BC_FLU, BC_POT_NONE,
                         MIN_DENS, Min_No, Min_No, Min_No, DE_Consistency_No );
   }


#  pragma omp parallel
   {
      real (*Work)[PMAT_RHO_NXT][PMAT_RHO_NXT] = ( Unfold  ||  UseBlock ) ? new real [PMAT_RHO_NXT][PMAT_RHO_NXT][PMAT_RHO_NXT]
                                                                          : NULL;

#     pragma omp for schedule( runtime )
      for (int p=0; p<8*NPG; p++)
      {
         const int PID = PID0_List[p/8] + p%8;

         real (*Rho)[PMAT_RHO_NXT][PMAT_RHO_NXT] = ( Unfold  ||  UseBlock ) ? Work : Dens[p];

//       a. original density of the target and sibling patches and the ghost blocks
#        if ( MODEL == ELBDM )
         if ( UseBlock  &&  !Unfold )
         {
            int  NPatch;
            real (*BlockPsi)[2][ CUBE(PS1) ] = NULL;
            const int *Table = ELBDM_GhostBlock_GetTable( lv, PID0_List[p/8], NPatch, BlockPsi );
            const int  i0    = TABLE_02( p%8, 'x', 0, 1 );
            const int  j0    = TABLE_02( p%8, 'y', 0, 1 );
            const int  k0    = TABLE_02( p%8, 'z', 0, 1 );

            for (int c=0; c<27; c++)
            {
               const int c3[3] = { c%3, c/3%3, c/9 };
               const int Block = Table[ ( (k0+c3[2])*4 + j0+c3[1] )*4 + i0+c3[0] ];
               int Lo[3], Hi[3], Off[3];

               for (int d=0; d<3; d++)
               {
                  Lo [d] = ( c3[d] == 0 ) ? 0              : ( c3[d] == 1 ) ? PMAT_RHO_GHOST       : PMAT_RHO_GHOST+PS1;
                  Hi [d] = ( c3[d] == 0 ) ? PMAT_RHO_GHOST : ( c3[d] == 1 ) ? PMAT_RHO_GHOST+PS1   : M;
                  Off[d] = PMAT_RHO_GHOST + ( c3[d]-1 )*PS1;
               }

               for (int k=Lo[2]; k<Hi[2]; k++)
               for (int j=Lo[1]; j<Hi[1]; j++)
               {
                  if ( Block < NPatch  ||  ELBDM_KickCorr_Mode == 2 )
                  {
                     const real *In = ( ELBDM_KickCorr_Mode == 2 )
                                      ? ELBDM_KickCorr_Block[Block] + ( ( k-Off[2] )*PS1 + j-Off[1] )*PS1
                                      : amr->patch[FluSg][lv][Block]->fluid[DENS][ k-Off[2] ][ j-Off[1] ];

                     for (int i=Lo[0]; i<Hi[0]; i++)  Rho[k][j][i] = In[ i-Off[0] ];
                  }

                  else
                  {
                     const real *Re = BlockPsi[Block-NPatch][0] + ( ( k-Off[2] )*PS1 + j-Off[1] )*PS1;
                     const real *Im = Re + CUBE(PS1);

                     for (int i=Lo[0]; i<Hi[0]; i++)  Rho[k][j][i] = SQR( Re[ i-Off[0] ] ) + SQR( Im[ i-Off[0] ] );
                  }
               }
            } // for (int c=0; c<27; c++)
         } // if ( UseBlock  &&  !Unfold )
#        endif // #if ( MODEL == ELBDM )


//       b. unfolded density of the target and sibling patches
         if ( Unfold )
         for (int c=0; c<27; c++)
         {
            const int c3[3]  = { c%3, c/3%3, c/9 };
            const int SibPID = ( c == 13 ) ? PID : amr->patch[0][lv][PID]->sibling[ SibID[ c3[2] ][ c3[1] ][ c3[0] ] ];

            int Lo[3], Hi[3], Off[3];
            for (int d=0; d<3; d++)
            {
               Lo [d] = ( c3[d] == 0 ) ? 0              : ( c3[d] == 1 ) ? PMAT_RHO_GHOST       : PMAT_RHO_GHOST+PS1;
               Hi [d] = ( c3[d] == 0 ) ? PMAT_RHO_GHOST : ( c3[d] == 1 ) ? PMAT_RHO_GHOST+PS1   : M;
               Off[d] = PMAT_RHO_GHOST + ( c3[d]-1 )*PS1;
            }

            if ( SibPID >= 0 )
            {
               const real (*Den)[PS1][PS1] = amr->patch[DensSg][lv][SibPID]->pot;

               for (int k=Lo[2]; k<Hi[2]; k++)
               for (int j=Lo[1]; j<Hi[1]; j++)
               for (int i=Lo[0]; i<Hi[0]; i++)
                  Rho[k][j][i] = Den[ k-Off[2] ][ j-Off[1] ][ i-Off[0] ];
            }

            else
            {
               const real *Den = CFDens[PID/8];
               const int   i0  = TABLE_02( p%8, 'x', 0, PS1 );
               const int   j0  = TABLE_02( p%8, 'y', 0, PS1 );
               const int   k0  = TABLE_02( p%8, 'z', 0, PS1 );

               for (int k=Lo[2]; k<Hi[2]; k++)
               for (int j=Lo[1]; j<Hi[1]; j++)
               for (int i=Lo[0]; i<Hi[0]; i++)
                  Rho[k][j][i] = Den[ ( (k0+k)*PMAT_CFD_NXT + j0+j )*PMAT_CFD_NXT + i0+i ];
            }
         } // for (int c=0; c<27; c++)


//       c. apply the source filter
         const int dx = 1, dy = M, dz = M*M;

         for (int k=0; k<RHO_NXT; k++)
         for (int j=0; j<RHO_NXT; j++)
#        pragma omp simd
         for (int i=0; i<RHO_NXT; i++)
         {
            const real *R  = &Rho[k+PMAT_SRC_GHOST][j+PMAT_SRC_GHOST][i+PMAT_SRC_GHOST];
            const real  C  = R[0];
            const real  F1 = R[-dx] + R[dx] + R[-dy] + R[dy] + R[-dz] + R[dz];
            const real  F2 = R[-2*dx] + R[2*dx] + R[-2*dy] + R[2*dy] + R[-2*dz] + R[2*dz];
            const real  E  = R[-dx-dy] + R[dx-dy] + R[-dx+dy] + R[dx+dy]
                           + R[-dy-dz] + R[dy-dz] + R[-dy+dz] + R[dy+dz]
                           + R[-dx-dz] + R[dx-dz] + R[-dx+dz] + R[dx+dz];
            const real  Lap   = (real)(  4.0/3.0 )*F1 - (real)( 1.0/12.0 )*F2 - (real)7.5*C;
            const real  Quad  = F2 - (real)4.0*F1 + (real)18.0*C;
            const real  Mixed = E  - (real)4.0*F1 + (real)12.0*C;

            Src[p][k][j][i] = C - RhoSubtract + (real)( 1.0/12.0 )*Lap + (real)( 1.0/360.0 )*Quad
                            + (real)( 2.0/360.0 + 1.0/180.0 )*Mixed;
         }
      } // for (int p=0; p<8*NPG; p++)

      delete [] Work;
   } // OpenMP parallel region

} // FUNCTION : PrepareSource




//-------------------------------------------------------------------------------------------------------
// Function    :  InterpolateShell
// Description :  Quadratic interpolation of the coarse-grid potential in the layer of cells around the 16^3 cells of a patch
//
// Note        :  1. The other cells of the output array are undefined
//                2. Fine cell n (n=0 is the outermost ghost cell) belongs to the coarse cell nc of the input array
//
// Parameter   :  In  : Coarse-grid potential prepared by Poi_Prepare_Pot() [POT_NXT^3]
//                Out : Array to store the results [PMAT_POT_NXT^3]
//-------------------------------------------------------------------------------------------------------
static void InterpolateShell( const real In[], real Out[] )
{

   const int  B         = PMAT_POT_NXT;
   const int  C         = POT_NXT;
   const int  Shift     = POT_GHOST_SIZE % 2;
   const real Wgt[2][3] = { { (real)+5.0/32.0, (real)+30.0/32.0, (real)-3.0/32.0 },
                            { (real)-3.0/32.0, (real)+30.0/32.0, (real)+5.0/32.0 } };
   real Tz[ SQR(POT_NXT) ], Ty[POT_NXT];

   for (int k=0; k<B; k++)
   {
      const real *Wz = Wgt[ ( k + Shift ) % 2 ];
      const real *Iz = In + ( ( k + Shift )/2 + 1 )*SQR(C);

#     pragma omp simd
      for (int n=0; n<SQR(C); n++)  Tz[n] = Wz[0]*Iz[ n - SQR(C) ] + Wz[1]*Iz[n] + Wz[2]*Iz[ n + SQR(C) ];

      for (int j=0; j<B; j++)
      {
         const real *Wy  = Wgt[ ( j + Shift ) % 2 ];
         const real *Iy  = Tz + ( ( j + Shift )/2 + 1 )*C;
         real       *Row = Out + ( k*B + j )*B;

#        pragma omp simd
         for (int n=0; n<C; n++)    Ty[n] = Wy[0]*Iy[ n - C ] + Wy[1]*Iy[n] + Wy[2]*Iy[ n + C ];

         const int di = ( k > 0  &&  k < B-1  &&  j > 0  &&  j < B-1 ) ? B-1 : 1;   // skip the interior cells

         for (int i=0; i<B; i+=di)
         {
            const real *Wx = Wgt[ ( i + Shift ) % 2 ];
            const real *Ix = Ty + ( i + Shift )/2 + 1;

            Row[i] = Wx[0]*Ix[-1] + Wx[1]*Ix[0] + Wx[2]*Ix[1];
         }
      }
   } // for (int k=0; k<B; k++)

} // FUNCTION : InterpolateShell




//-------------------------------------------------------------------------------------------------------
// Function    :  Poi_Matrix_PrepareRHS
// Description :  Prepare the input array of CPU/CUPOT_PoissonSolver_Matrix()
//
// Note        :  1. Invoked by InvokeSolver() for POT_STENCIL_ORDER = 6
//                2. RHS = Source - L(boundary potential)/Const, for which the solver can assume zero potential outside the
//                   16^3 cells
//                3. Boundary potential: Iteration 0  --> interpolated from the parent level (h_Pot_Array_P_In)
//                                                        + the difference between the sibling patches and the parent level in
//                                                          the previous step (WarmStart; requires no MPI communication)
//                                       Iteration >0 --> sibling patches in the previous iteration; interpolated from the
//                                                        parent level only outside coarse-fine boundaries
//
// Parameter   :  h_Rho_Array_P    : Array to store the results
//                h_Pot_Array_P_In : Coarse-grid potential prepared by Poi_Prepare_Pot()
//-------------------------------------------------------------------------------------------------------
void Poi_Matrix_PrepareRHS( const int lv, const double PrepTime, real h_Rho_Array_P[][RHO_NXT][RHO_NXT][RHO_NXT],
                            const real h_Pot_Array_P_In[][POT_NXT][POT_NXT][POT_NXT], const int NPG, const int *PID0_List )
{

   if ( NPG == 0 )   return;

   const int B     = PMAT_POT_NXT;
   const int C     = POT_NXT;
   const int PotSg = amr->PotSg[lv];   // sandglass of the previous step (iteration = 0) or the previous iteration (iteration > 0)

// coarse-grid potential in the previous step
   static real (*PotC)[POT_NXT][POT_NXT][POT_NXT] = NULL;
   static int NPG_Max = 0;

   if ( WarmStart  &&  Iteration == 0 )
   {
      if ( NPG > NPG_Max )
      {
         delete [] PotC;
         PotC    = new real [8*NPG][POT_NXT][POT_NXT][POT_NXT];
         NPG_Max = NPG;
      }

      Poi_Prepare_Pot( lv, WarmTime, PotC, NPG, PID0_List );
   }


// source term
   if ( Source == NULL )    PrepareSource( lv, PrepTime, h_Rho_Array_P, NPG, PID0_List );


#  pragma omp parallel
   {
      real Bnd[ CUBE(PMAT_POT_NXT) ], Cor[ CUBE(PMAT_POT_NXT) ], Crs[ CUBE(POT_NXT) ];
#     if ( MODEL == ELBDM )
      real Work[ CUBE(PS1) ];
#     endif

#     pragma omp for schedule( static )
      for (int p=0; p<8*NPG; p++)
      {
         const int PID = PID0_List[p/8] + p%8;

//       a. boundary potential in the outermost layer
//       --> with sibling patches   : iteration = 0 --> sibling patch in the previous step + change of the parent level since then
//                                    iteration > 0 --> sibling patch in the previous iteration
//           without sibling patches: parent level
         bool AllSib = true;
         for (int s=0; s<26; s++)
            if ( amr->patch[0][lv][PID]->sibling[s] < 0 )   AllSib = false;

         const bool UseSib = ( Iteration > 0  ||  WarmStart );
         const bool AddCor = ( Iteration == 0  &&  WarmStart );

         if ( !UseSib  ||  !AllSib )   InterpolateShell( h_Pot_Array_P_In[p][0][0], Bnd );

         if ( AddCor )
         {
            const real *New = h_Pot_Array_P_In[p][0][0];
            const real *Old = PotC[p][0][0];

            for (int n=0; n<CUBE(C); n++)    Crs[n] = New[n] - Old[n];

            InterpolateShell( Crs, Cor );
         }

         if ( UseSib )
         for (int s=0; s<26; s++)
         {
            const int SibPID = amr->patch[0][lv][PID]->sibling[s];

            if ( SibPID < 0 )    continue;

#           if ( MODEL == ELBDM )
            const real (*SibPot)[PS1][PS1] = ( Iteration > 0 ) ? amr->patch[PotSg][lv][SibPID]->pot
                                                               : ( const real (*)[PS1][PS1] )ELBDM_KickCorr_GetPot( lv, PotSg, SibPID, Work );
#           else
            const real (*SibPot)[PS1][PS1] = amr->patch[PotSg][lv][SibPID]->pot;
#           endif

            int Lo[3], Hi[3], Off[3], Lyr[3];
            for (int d=0; d<3; d++)
            {
               Lo [d] = TABLE_01( s, 'x'+d, 0,              PMAT_POT_GHOST,     PMAT_POT_GHOST+PS1 );
               Hi [d] = TABLE_01( s, 'x'+d, PMAT_POT_GHOST, PMAT_POT_GHOST+PS1, B                  );
               Off[d] = TABLE_01( s, 'x'+d, PS1-PMAT_POT_GHOST, -PMAT_POT_GHOST, -PMAT_POT_GHOST-PS1 );
               Lyr[d] = TABLE_01( s, 'x'+d, 0,              -1,                 B-1                );  // boundary layer
            }

            for (int k=Lo[2]; k<Hi[2]; k++)
            for (int j=Lo[1]; j<Hi[1]; j++)
            {
               const bool  Full = ( k == Lyr[2]  ||  j == Lyr[1] );
               const int   i0   = ( Full ) ? Lo[0] : Lyr[0];
               const int   i1   = ( Full ) ? Hi[0] : Lyr[0]+1;
               const long  Row  = ( k*B + j )*B;
               const real *In   = SibPot[ k+Off[2] ][ j+Off[1] ];

               if ( i0 < 0 )  continue;

               for (int i=i0; i<i1; i++)
                  Bnd[ Row + i ] = In[ i+Off[0] ] + ( ( AddCor ) ? Cor[ Row + i ] : (real)0.0 );
            }
         } // for (int s=0; s<26; s++)


//       b. move the boundary potential to the right-hand side
//       --> L = X + Y + Z + (XY + YZ + XZ)/6 + XYZ/30 = (14*F + 3*E + V - 128*C)/30
//           (F/E/V: sum of the 6/12/8 nearest cells along the faces/edges/corners)
         real (*RHS)[RHO_NXT][RHO_NXT] = h_Rho_Array_P[p];

         if ( Source != NULL )   memcpy( RHS, Source[PID], CUBE(RHO_NXT)*sizeof(real) );

//       --> set the potential in the cells next to the boundary layer to zero, and apply the stencil to the outermost cells
         for (int k=1; k<B-1; k++)
         for (int j=1; j<B-1; j++)
         {
            real      *Row  = Bnd + ( k*B + j )*B;
            const bool Near = ( k <= 2  ||  k >= B-3  ||  j <= 2  ||  j >= B-3 );

            if ( Near )    for (int i=1; i<B-1; i++)  Row[i] = (real)0.0;
            else           Row[1] = Row[2] = Row[B-3] = Row[B-2] = (real)0.0;
         }

         const int  dy = B, dz = B*B;
         const real WF = (real)( -14.0/30.0 )/Const,  WE = (real)( -3.0/30.0 )/Const,  WV = (real)( -1.0/30.0 )/Const;

         for (int k=0; k<RHO_NXT; k++)
         for (int j=0; j<RHO_NXT; j++)
         {
            const real *U    = Bnd + ( (k+1)*B + j+1 )*B + 1;
            real       *R    = RHS[k][j];
            const bool  Full = ( k == 0  ||  k == RHO_NXT-1  ||  j == 0  ||  j == RHO_NXT-1 );

            if ( Full )
            {
//             sum over the four rows along the edges (E), four nearest rows (F), and the central row (C)
               real F[PMAT_POT_NXT], E[PMAT_POT_NXT];

#              pragma omp simd
               for (int i=-1; i<=RHO_NXT; i++)
               {
                  F[i+1] = U[i-dy] + U[i+dy] + U[i-dz] + U[i+dz];
                  E[i+1] = U[i-dy-dz] + U[i+dy-dz] + U[i-dy+dz] + U[i+dy+dz];
               }

#              pragma omp simd
               for (int i=0; i<RHO_NXT; i++)
                  R[i] += WF*( U[i-1] + U[i+1] + F[i+1] ) + WE*( F[i] + F[i+2] + E[i+1] ) + WV*( E[i] + E[i+2] );
            }

            else
            {
//             only the planes at i=-1 and i=RHO_NXT are non-zero
               for (int Side=0; Side<2; Side++)
               {
                  const real *P = ( Side == 0 ) ? U-1 : U+RHO_NXT;

                  R[ ( Side == 0 ) ? 0 : RHO_NXT-1 ] += WF*P[0] + WE*( P[-dy] + P[dy] + P[-dz] + P[dz] )
                                                      + WV*( P[-dy-dz] + P[dy-dz] + P[-dy+dz] + P[dy+dz] );
               }
            }
         } // k,j
      } // for (int p=0; p<8*NPG; p++)

   } // OpenMP parallel region

} // FUNCTION : Poi_Matrix_PrepareRHS




//-------------------------------------------------------------------------------------------------------
// Function    :  Poi_MatrixSolver
// Description :  Compute the self-gravity potential on a refined level with the compact 6th-order Laplacian
//
// Note        :  1. Invoked by Gra_AdvanceDt() for POT_STENCIL_ORDER = 6
//                2. Each patch is solved directly (see CPU_PoissonSolver_Matrix.cpp). The boundary potential is interpolated
//                   from the parent level and corrected by the difference between the sibling patches and the parent level in
//                   the previous step
//                   --> Equivalent to one Jacobi iteration per step without additional MPI communication
//                   --> POT_NEIGHBOR_ITER additional iterations, each of which requires one exchange of the potential
//                   --> At least two iterations without a previous step (e.g., initialization)
//                   --> The results do not depend on the number of MPI processes
//                3. The potential is stored in SaveSg_Pot, and PotSg and PotSgTime are updated here
//                   --> The buffer patches must be updated by the caller
//
// Parameter   :  lv         : Target refinement level (> 0)
//                TimeNew    : Physical time of the potential
//                SaveSg_Pot : Sandglass to store the potential
//                Poi_Coeff  : Coefficient in front of the RHS in the Poisson eq.
//-------------------------------------------------------------------------------------------------------
void Poi_MatrixSolver( const int lv, const double TimeNew, const int SaveSg_Pot, const double Poi_Coeff )
{

   const int    NPatch    = amr->NPatchComma[lv][1];
   const int    NPG       = NPatch/8;
   const double TimeOld   = amr->PotSgTime[lv][ amr->PotSg[lv] ];
   const double TimeC_Min = MIN( amr->PotSgTime[lv-1][0], amr->PotSgTime[lv-1][1] );
   const double TimeC_Max = MAX( amr->PotSgTime[lv-1][0], amr->PotSgTime[lv-1][1] );

   Iteration = 0;
   Const     = Poi_Coeff*SQR( amr->dh[lv] );
   WarmTime  = TimeOld;
   WarmStart = ( amr->PotSg[lv] != SaveSg_Pot  &&  TimeOld < TimeNew  &&  TimeOld >= TimeC_Min  &&  TimeOld <= TimeC_Max );
   Unfold    = UseUnfoldedDensity( lv );
#  if ( MODEL == ELBDM )
   if ( ELBDM_KickCorr_Mode == 2 )  Unfold = false;
#  endif
   DensSg    = SaveSg_Pot;

   const int NIter = ( WarmStart ) ? POT_NEIGHBOR_ITER : MAX( POT_NEIGHBOR_ITER, 2 );


// everything on GPU (OPT__GHOST_BLOCK = 3)
#  if ( MODEL == ELBDM )
   if ( WarmStart  &&  NIter == 0  &&  !Unfold  &&  ELBDM_GhostBlock_Poisson( lv, TimeNew, WarmTime, SaveSg_Pot, Const ) )
   {
      amr->PotSg    [lv]             = SaveSg_Pot;
      amr->PotSgTime[lv][SaveSg_Pot] = TimeNew;

      if (  ELBDM_KickCorr_Mode != 1  &&
            ( TimeNew >= Time[lv-1]  ||  Mis_CompareRealValue( TimeNew, Time[lv-1], NULL, false ) )  )
         ELBDM_GhostBlock_Invalidate( lv );

      WarmStart = false;

      return;
   }

// CPU requires the data only stored on GPU
   if ( ELBDM_GhostBlock_MidState( lv ) == 1  ||  ( lv > 0 && ELBDM_GhostBlock_MidState( lv-1 ) == 1 ) )
      Aux_Error( ERROR_INFO, "not enough GPU memory (lv %d) --> set the environment variable GAMER_DEV_MID to 0 !!\n", lv );

   ELBDM_GhostBlock_CheckParent( lv );
   ELBDM_GhostBlock_CancelSkip( lv, SaveSg_Pot );
#  endif


// 1. unfolded density
#  if ( MODEL == ELBDM )
// ghost blocks: also replace the interpolation of the density by that of the wave function
   UseBlock          = ELBDM_GhostBlock_Enabled( lv );

// corrected kick: compute the source term of the correction in all patches and ghost blocks
   if ( ELBDM_KickCorr_Mode == 2  &&  UseBlock )   ELBDM_GhostBlock_PrepareKickCorr( lv, TimeNew, Const );

   Poi_Matrix_UseGPU = ( UseBlock  &&  WarmStart  &&  NIter == 0  &&  !Unfold  &&
                         ELBDM_GhostBlock_SendDensityToGPU( lv, TimeNew, WarmTime ) );

   if ( UseBlock  &&  !Poi_Matrix_UseGPU  &&  ELBDM_KickCorr_Mode != 2 )
   {
      ELBDM_GhostBlock_SetTable( lv );

      UseBlock = ELBDM_GhostBlock_PreparePsi( lv, TimeNew );
   }

   if ( Unfold )
   {
      CFDens = new real* [NPG];
      for (int t=0; t<NPG; t++)  CFDens[t] = NULL;

      UnfoldDensity( lv, TimeNew, SaveSg_Pot );

      Buf_GetBufferData( lv, NULL_INT, NULL_INT, SaveSg_Pot, POT_FOR_POISSON, _POTE, _NONE, PMAT_RHO_GHOST, USELB_YES );
   }
#  endif


// 2. source term: prepared in Poi_Matrix_PrepareRHS() if it is used only once, and stored for all patches otherwise
   if ( NIter > 0 )
   {
      Source = new real [NPatch][RHO_NXT][RHO_NXT][RHO_NXT];

      for (int t=0; t<NPG; t+=PMAT_NBATCH)
      {
         const int NPG_Now = MIN( PMAT_NBATCH, NPG-t );
         int PID0_List[PMAT_NBATCH];

         for (int n=0; n<NPG_Now; n++)    PID0_List[n] = 8*(t+n);

         PrepareSource( lv, TimeNew, Source+8*t, NPG_Now, PID0_List );
      }
   }


// 3. solution with the boundary potential of the parent level
// --> do not overwrite the unfolded density in pot[] if it is still required by other patches
   const bool KeepDens = Unfold  &&  NIter == 0;

   if ( KeepDens  ||  NIter > 0 )   Poi_Matrix_NewPot = new real [NPatch][PS1][PS1][PS1];

   for (Iteration=0; Iteration<=NIter; Iteration++)
   {
      if ( Iteration > 0 )
      Buf_GetBufferData( lv, NULL_INT, NULL_INT, SaveSg_Pot, POT_FOR_POISSON, _POTE, _NONE, PMAT_POT_GHOST, USELB_YES );

      InvokeSolver( POISSON_SOLVER, lv, TimeNew, NULL_REAL, NULL_REAL, Poi_Coeff, NULL_INT, NULL_INT, SaveSg_Pot, false, false );

      if ( Poi_Matrix_NewPot != NULL )
      {
#        pragma omp parallel for schedule( static )
         for (int PID=0; PID<NPatch; PID++)
            memcpy( amr->patch[SaveSg_Pot][lv][PID]->pot, Poi_Matrix_NewPot[PID], CUBE(PS1)*sizeof(real) );
      }

      amr->PotSg    [lv]             = SaveSg_Pot;
      amr->PotSgTime[lv][SaveSg_Pot] = TimeNew;
   }


// 4. free memory
// --> the fluid solver can reuse the ghost blocks in the next step if this level is not synchronized with its parent level yet
#  if ( MODEL == ELBDM )
// --> still required by the second Poisson equation of the corrected kick
   if (  ELBDM_KickCorr_Mode != 1  &&
         ( TimeNew >= Time[lv-1]  ||  Mis_CompareRealValue( TimeNew, Time[lv-1], NULL, false ) )  )
      ELBDM_GhostBlock_Invalidate( lv );

   if ( ELBDM_KickCorr_Mode == 2 )
   {
      delete [] ELBDM_KickCorr_Block;
      ELBDM_KickCorr_Block = NULL;
   }
#  endif

   if ( Unfold )
   {
      for (int t=0; t<NPG; t++)  delete [] CFDens[t];
      delete [] CFDens;
   }

   delete [] Source;
   delete [] Poi_Matrix_NewPot;

   CFDens            = NULL;
   Source            = NULL;
   Poi_Matrix_NewPot = NULL;
   Iteration         = 0;
   Poi_Matrix_UseGPU = false;
   WarmStart         = false;

} // FUNCTION : Poi_MatrixSolver



#endif // #ifdef GRAVITY
