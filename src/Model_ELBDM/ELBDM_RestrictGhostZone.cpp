#include "GAMER.h"

#if ( MODEL == ELBDM )


#define RG_NGHOST  5                      // number of fine ghost cells: fixed by the 12-point stencil in ELBDM_RestrictGhostZone()
#define RG_NFINE   ( PS2 + 2*RG_NGHOST )



#if ( defined GRAVITY  &&  RG_NGHOST <= PS1 )
//-------------------------------------------------------------------------------------------------------
// Function    :  AssembleBlock
// Description :  Collect the wave function and density of a patch group with ghost zones from the patches and ghost blocks
//
// Note        :  1. For OPT__GHOST_BLOCK. ELBDM_GhostBlock_PreparePsi() must have been invoked for the target level
//                2. Density of the ghost blocks: square of the wave function
//
// Parameter   :  lv, PID0 : Target level and patch with LocalID==0
//                FluSg    : Sandglass
//                UseDens  : Whether to collect the density
//                Psi/Dens : Arrays to store the results
//-------------------------------------------------------------------------------------------------------
static void AssembleBlock( const int lv, const int PID0, const int FluSg, const bool UseDens,
                           real Psi[2][RG_NFINE][RG_NFINE][RG_NFINE], real Dens[RG_NFINE][RG_NFINE][RG_NFINE] )
{

   int NPatch;
   real (*BlockPsi)[2][ CUBE(PS1) ] = NULL;
   const int *Table = ELBDM_GhostBlock_GetTable( lv, PID0, NPatch, BlockPsi );

// range of the target cells in each of the four blocks along each direction
   const int Lo [4] = { 0,             RG_NGHOST,     RG_NGHOST+PS1, RG_NGHOST+PS2 };
   const int Hi [4] = { RG_NGHOST,     RG_NGHOST+PS1, RG_NGHOST+PS2, RG_NFINE      };
   const int Off[4] = { PS1-RG_NGHOST, 0,             0,             0             };   // first cell in the block

   for (int bk=0; bk<4; bk++)
   for (int bj=0; bj<4; bj++)
   for (int bi=0; bi<4; bi++)
   {
      const int  Block = Table[ (bk*4+bj)*4+bi ];
      const bool IsCF  = ( Block >= NPatch );
      const real *R    = ( IsCF ) ? BlockPsi[Block-NPatch][0] : amr->patch[FluSg][lv][Block]->fluid[REAL][0][0];
      const real *I    = ( IsCF ) ? BlockPsi[Block-NPatch][1] : amr->patch[FluSg][lv][Block]->fluid[IMAG][0][0];
      const real *D    = ( IsCF ) ? NULL                      : amr->patch[FluSg][lv][Block]->fluid[DENS][0][0];
      const int   Size = Hi[bi] - Lo[bi];

      for (int k=Lo[bk]; k<Hi[bk]; k++)
      for (int j=Lo[bj]; j<Hi[bj]; j++)
      {
         const int In = ( ( k-Lo[bk]+Off[bk] )*PS1 + j-Lo[bj]+Off[bj] )*PS1 + Off[bi];

         real *OutR = &Psi[0][k][j][ Lo[bi] ];
         real *OutI = &Psi[1][k][j][ Lo[bi] ];

         for (int i=0; i<Size; i++)    OutR[i] = R[In+i];
         for (int i=0; i<Size; i++)    OutI[i] = I[In+i];

         if ( UseDens )
         {
            real *OutD = &Dens[k][j][ Lo[bi] ];

            if ( IsCF )    for (int i=0; i<Size; i++)    OutD[i] = SQR( R[In+i] ) + SQR( I[In+i] );
            else           for (int i=0; i<Size; i++)    OutD[i] = D[In+i];
         }
      }
   } // bi, bj, bk

} // FUNCTION : AssembleBlock
#endif // #if ( defined GRAVITY  &&  RG_NGHOST <= PS1 )



//-------------------------------------------------------------------------------------------------------
// Function    :  StoreFather
// Description :  Store the results of the restriction in the father patches
//
// Parameter   :  FaOut : Results of all patch groups
//                        --> wave level : density, real part, imaginary part
//                            fluid level: density, phase
//-------------------------------------------------------------------------------------------------------
static void StoreFather( const int FaLv, const int FaFluSg, const real (*FaOut)[3][ CUBE(PS1) ] )
{

   const int  SonLv  = FaLv + 1;
   const int  NPG    = amr->NPatchComma[SonLv][1]/8;
   const bool FaWave = amr->use_wave_flag[FaLv];

#  pragma omp parallel for schedule( dynamic, 32 )
   for (int t=0; t<NPG; t++)
   {
      const int FaPID = amr->patch[0][SonLv][ 8*t ]->father;

      memcpy( amr->patch[FaFluSg][FaLv][FaPID]->fluid[DENS], FaOut[t][0], CUBE(PS1)*sizeof(real) );

      if ( FaWave )
      {
         memcpy( amr->patch[FaFluSg][FaLv][FaPID]->fluid[REAL], FaOut[t][1], CUBE(PS1)*sizeof(real) );
         memcpy( amr->patch[FaFluSg][FaLv][FaPID]->fluid[IMAG], FaOut[t][2], CUBE(PS1)*sizeof(real) );
      }

#     if ( ELBDM_SCHEME == ELBDM_HYBRID )
      else
      {
//       same phase matching as in Flu_FixUp_Restrict()
         real (*NewPha)[PS1][PS1] = amr->patch[  FaFluSg][FaLv][FaPID]->fluid[PHAS];
         real (*OldPha)[PS1][PS1] = amr->patch[1-FaFluSg][FaLv][FaPID]->fluid[PHAS];
         const bool OldValid      = ( amr->FluSgTime[FaLv][1-FaFluSg] >= 0.0 );

         for (int k=0; k<PS1; k++)
         for (int j=0; j<PS1; j++)
         for (int i=0; i<PS1; i++)
         {
            real Phase = FaOut[t][1][ ( k*PS1 + j )*PS1 + i ];

            if ( ELBDM_MATCH_PHASE )
            {
//             the phase of the previous sandglass can be invalid on newly created patches
//             --> use the current phase instead; do not match anything if that is invalid too (e.g., during initialisation)
               Phase = ELBDM_MatchPhase( ( OldValid ) ? OldPha[k][j][i] : (real)HUGE_NUMBER, NewPha[k][j][i], Phase );
            }

            NewPha[k][j][i] = Phase;
         }
      }
#     endif
   } // for (int t=0; t<NPG; t++)

} // FUNCTION : StoreFather



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_RestrictGhostZone
// Description :  Restrict density and wave function from the wave level "FaLv+1" to level "FaLv" with centred
//                stencils that use two ghost cells around each patch group
//
// Note        :  1. Invoked by Flu_FixUp_Restrict() when OPT__RESTRICT_GHOST is on
//                2. Density: average of the 2^3 fine cells plus a fourth-order correction in flux form
//                      rho_c = <rho> - sum_{x,y,z}( F_{i+1/2} - F_{i-1/2} ),   F_{i+1/2} = ( <rho>_{2i+2} - <rho>_{2i+1} )/16
//                   where <rho>_{2i+1} and <rho>_{2i+2} are the fine cells on both sides of the coarse face,
//                   averaged over the 2x2 cells of the face
//                   --> neighbouring father cells exchange equal and opposite amounts of mass
//                   --> mass is conserved exactly, also between different patch groups
//                   --> F is limited by the averages in the two adjacent father cells to keep the density positive.
//                       The limit is the same when computed from either side.
//                   --> On coarse-fine faces the exchange with the unrefined neighbour cannot be carried out.
//                       It is compensated by one factor per father patch, which stays very close to unity.
//                3. Phase: always taken from the sixth-order restriction of the real and imaginary parts
//                   --> never restrict the unwrapped phase, since it is discontinuous when there are vortices
//                   --> father on a wave level : rescale the restricted wave function to the restricted density
//                       father on a fluid level: store the phase, matched to the previous phase if ELBDM_MATCH_PHASE is on
//                4. Ghost zones are filled by Prepare_PatchData() or by the ghost blocks (OPT__GHOST_BLOCK) without additional MPI
//                   communication, since Flu_ParaBuf always covers FLU_GHOST_SIZE >= 5 cells
//                5. Patch groups are processed in batches to limit the memory consumption
//                   --> The results are written back only after all batches are done, because the ghost zones across
//                       coarse-fine boundaries are interpolated from the father level
//                6. Sons must use the wave scheme
//                7. OPT__RESTRICT_GHOST == 2: do not rescale the wave function to the restricted density on wave levels
//                   --> density varies on half the wavelength of the wave function and cannot be represented accurately when the
//                       wave function is only resolved by ~4 cells per wavelength on the father level
//                       --> rescaling the wave function would introduce errors, which enter the coarse cells next to
//                           coarse-fine boundaries when evolving the father level
//                   --> The stored density is still the conservative one in note 2 and thus differs from the square of the
//                       wave function. It is only used as the source of gravity on the father level.
//                       --> Otherwise gravity on the father level would miss the mass of the structures that are only
//                           resolved on finer levels. See also ELBDM_CoveredDensity().
//                   --> Enable OPT__RESCALE_REFINE_MASS to conserve mass when removing sons.
//                8. If the sons have sons themselves, average the density stored on level "FaLv+1" instead of the square of the
//                   wave function for the same reason
//                9. OPT__RESTRICT_GHOST == 2: use a 12-point stencil for the wave function, whose coefficients minimize the error for
//                   more than 2.5 father cells per wavelength (amplitude error < 2e-6)
//                   --> The amplitude error of the sixth-order stencil is 0.5% (0.1%) for 3 (4) father cells per wavelength. It is
//                       applied in every step and reduces the kinetic energy of waves leaving the refined region
//
// Parameter   :  FaLv     : Father level to be corrected
//                SonFluSg : Fluid sandglass at level "FaLv+1"
//                FaFluSg  : Fluid sandglass at level "FaLv"
//
// Return      :  fluid[] on level "FaLv" of all father patches with real sons
//-------------------------------------------------------------------------------------------------------
void ELBDM_RestrictGhostZone( const int FaLv, const int SonFluSg, const int FaFluSg )
{

   const int  SonLv    = FaLv + 1;
   const bool Wide     = ( OPT__RESTRICT_GHOST == 2 );   // see note 9
   const int  NPt      = ( Wide ) ? 12 : 6;              // number of points of the stencil for the wave function
   const int  NGhost   = RG_NGHOST;                      // number of fine ghost cells
   const int  DisR     = NGhost - 2;                     // offset of the density array, which only requires two ghost cells
   const int  DisP     = NGhost + 1 - NPt/2;             // offset of the first point of the stencil for the wave function
   const int  NFine    = PS2 + 2*NGhost;
   const int  NPG      = amr->NPatchComma[SonLv][1]/8;
   const int  NPGBatch = 64;
   const bool FaWave   = amr->use_wave_flag[FaLv];
   const bool WaveOnly = ( FaWave  &&  OPT__RESTRICT_GHOST == 2 );  // see note 7

   const double C06[ 6] = { 3.0/256.0, -25.0/256.0, 150.0/256.0, 150.0/256.0, -25.0/256.0, 3.0/256.0 };
   const double C12[12] = { -3.0318872401063516e-04, +2.9949508511511410e-03, -1.5063784451419458e-02,
                            +5.2697006644247917e-02, -1.5561100851759005e-01, +6.1528602423093059e-01,
                            +6.1528602410705502e-01, -1.5561100842444936e-01, +5.2697006592704508e-02,
                            -1.5063784431492189e-02, +2.9949508463431953e-03, -3.0318872347066432e-04 };
   const double *CPt    = ( Wide ) ? C12 : C06;

#  ifdef GAMER_DEBUG
   if ( !amr->use_wave_flag[SonLv] )   Aux_Error( ERROR_INFO, "level %d does not use the wave scheme !!\n", SonLv );
#  endif

   if ( NPG == 0 )   return;


// interpolate each ghost block only once
// --> for all OPT__GHOST_BLOCK > 0 to get the same results: the density next to coarse-fine boundaries is the square of the interpolated
//     wave function, which is more accurate than interpolating the density with INT_CQUAD (OPT__GHOST_BLOCK = 0)
#  if ( defined GRAVITY  &&  RG_NGHOST <= PS1 )
   bool UseBlock = ( OPT__GHOST_BLOCK  &&  ELBDM_GhostBlock_Enabled( SonLv ) );

   if ( UseBlock )
   {
      ELBDM_GhostBlock_Invalidate( SonLv );
      ELBDM_GhostBlock_SetTable( SonLv );

//    use GPU
      const bool  UseDens = ( SonLv < TOP_LEVEL  &&  NPatchTotal[SonLv+1] > 0 );      // see note 8
      const real *Result  = NULL;

      if ( Wide  &&  ELBDM_GhostBlock_Restrict( SonLv, amr->FluSgTime[SonLv][SonFluSg], UseDens, FaWave, Result ) )
      {
         StoreFather( FaLv, FaFluSg, (const real (*)[3][ CUBE(PS1) ])Result );

         ELBDM_GhostBlock_Invalidate( SonLv );
         return;
      }

      UseBlock = ELBDM_GhostBlock_PreparePsi( SonLv, amr->FluSgTime[SonLv][SonFluSg] );
   }
#  else
   const bool UseBlock = false;
#  endif


   int  *PID0 = new int [NPG];
   real (*FluIn)[2][RG_NFINE][RG_NFINE][RG_NFINE] = ( UseBlock ) ? NULL : new real [ MIN(NPG,NPGBatch) ][2][RG_NFINE][RG_NFINE][RG_NFINE];
   real (*FaOut)[3][PS1][PS1][PS1]       = new real [ NPG               ][3][PS1][PS1][PS1];

// density stored on level "FaLv+1" (see note 8)
   const bool UseSonDens = ( OPT__RESTRICT_GHOST == 2  &&  SonLv < TOP_LEVEL  &&  NPatchTotal[SonLv+1] > 0 );
   real (*DensIn)[RG_NFINE][RG_NFINE][RG_NFINE] = ( UseSonDens  &&  !UseBlock ) ? new real [ MIN(NPG,NPGBatch) ][RG_NFINE][RG_NFINE][RG_NFINE]
                                                                                 : NULL;

   for (int t=0; t<NPG; t++)  PID0[t] = 8*t;


   for (int Disp=0; Disp<NPG; Disp+=NPGBatch)
   {
      const int NPGNow = MIN( NPGBatch, NPG-Disp );

//    1. prepare the wave function with ghost zones
//    --> only load the real and imaginary parts since the hybrid scheme does not support preparing the density with them
      const bool IntPhase_No       = false;
      const bool DE_Consistency_No = false;
      const real NoFloor           = -1.0;

      if ( !UseBlock )
      Prepare_PatchData( SonLv, amr->FluSgTime[SonLv][SonFluSg], FluIn[0][0][0][0], NULL, NGhost, NPGNow, PID0+Disp,
                         _REAL|_IMAG, _NONE, OPT__FLU_INT_SCHEME, INT_NONE, UNIT_PATCHGROUP, NSIDE_26, IntPhase_No,
                         OPT__BC_FLU, BC_POT_NONE, NoFloor, NoFloor, NoFloor, NoFloor, DE_Consistency_No );

//    --> the interpolation scheme is irrelevant since the exchange across coarse-fine faces will be compensated
      if ( UseSonDens  &&  !UseBlock )
      Prepare_PatchData( SonLv, amr->FluSgTime[SonLv][SonFluSg], DensIn[0][0][0], NULL, NGhost, NPGNow, PID0+Disp,
                         _DENS, _NONE, INT_CQUAD, INT_NONE, UNIT_PATCHGROUP, NSIDE_26, IntPhase_No,
                         OPT__BC_FLU, BC_POT_NONE, NoFloor, NoFloor, NoFloor, NoFloor, DE_Consistency_No );


#     pragma omp parallel
      {
//    use double precision for all intermediate results
      double (*Rho )[NFine][NFine]       = new double [NFine][NFine][NFine];
      real   (*WorkPsi )[RG_NFINE][RG_NFINE][RG_NFINE] = ( UseBlock ) ? new real [2][RG_NFINE][RG_NFINE][RG_NFINE] : NULL;
      real   (*WorkDens)[RG_NFINE][RG_NFINE]           = ( UseBlock ) ? new real [RG_NFINE][RG_NFINE][RG_NFINE]    : NULL;
      double (*Lyr )[PS2+4][PS1][PS1]    = new double [3][PS2+4][PS1][PS1];
      double (*Flx )[PS1+1][PS1][PS1]    = new double [3][PS1+1][PS1][PS1];
      double (*New )[PS1][PS1]           = new double [PS1][PS1][PS1];
      double (*Psi )[PS1][PS1][PS1]      = new double [2][PS1][PS1][PS1];

#     pragma omp for schedule( runtime )
      for (int t=0; t<NPGNow; t++)
      {
#        if ( defined GRAVITY  &&  RG_NGHOST <= PS1 )
         if ( UseBlock )   AssembleBlock( SonLv, PID0[Disp+t], SonFluSg, UseSonDens, WorkPsi, WorkDens );
#        endif

         const real (*PsiIn)[RG_NFINE][RG_NFINE][RG_NFINE] = ( UseBlock ) ? WorkPsi  : FluIn[t];
         const real (*DenIn)[RG_NFINE][RG_NFINE]           = ( UseBlock ) ? WorkDens : ( UseSonDens ) ? DensIn[t] : NULL;
         const real (*Re)[RG_NFINE][RG_NFINE]              = PsiIn[0];
         const real (*Im)[RG_NFINE][RG_NFINE]              = PsiIn[1];

//       2. coarse-fine faces of this patch group (-x,+x,-y,+y,-z,+z)
//       --> LocalID 0 touches all left faces; LocalID 1, 2, 3 touch the +x, +y, +z face, respectively
         const int LocalID[6] = { 0, 1, 0, 2, 0, 3 };
         bool CoarseFine[6];

         for (int f=0; f<6; f++)
            CoarseFine[f] = ( amr->patch[0][SonLv][ PID0[Disp+t]+LocalID[f] ]->sibling[f] < 0 );


//       3. density
//       --> outer cells are not required
         for (int k=DisR; k<NFine-DisR; k++)
         for (int j=DisR; j<NFine-DisR; j++)
         {
            if ( UseSonDens )
               for (int i=DisR; i<NFine-DisR; i++)    Rho[k][j][i] = DenIn[k][j][i];
            else
#              pragma omp simd
               for (int i=DisR; i<NFine-DisR; i++)    Rho[k][j][i] = (real)( Re[k][j][i]*Re[k][j][i] + Im[k][j][i]*Im[k][j][i] );
         }

//       3-1. sum over the 2x2 transverse cells in the 20 layers of fine cells normal to each direction
//            --> Lyr[d][n][b][a] : n = 0 ... PS2+3 = layer index including two ghost layers
//                                  a/b = transverse father cells along the first/second direction other than d
         for (int b=0; b<PS1; b++)
         for (int a=0; a<PS1; a++)
         {
            const double *Rx[4] = { &Rho[NGhost+2*b][NGhost+2*a  ][DisR], &Rho[NGhost+2*b+1][NGhost+2*a  ][DisR],
                                    &Rho[NGhost+2*b][NGhost+2*a+1][DisR], &Rho[NGhost+2*b+1][NGhost+2*a+1][DisR] };

            for (int n=0; n<PS2+4; n++)   Lyr[0][n][b][a] = Rx[0][n] + Rx[1][n] + Rx[2][n] + Rx[3][n];
         }

         for (int n=0; n<PS2+4; n++)
         for (int b=0; b<PS1; b++)
         {
            const double *Ry0 = &Rho[NGhost+2*b][DisR+n     ][NGhost], *Ry1 = &Rho[NGhost+2*b+1][DisR+n       ][NGhost];
            const double *Rz0 = &Rho[DisR+n    ][NGhost+2*b ][NGhost], *Rz1 = &Rho[DisR+n      ][NGhost+2*b+1 ][NGhost];

            for (int a=0; a<PS1; a++)
            {
               Lyr[1][n][b][a] = Ry0[2*a] + Ry0[2*a+1] + Ry1[2*a] + Ry1[2*a+1];
               Lyr[2][n][b][a] = Rz0[2*a] + Rz0[2*a+1] + Rz1[2*a] + Rz1[2*a+1];
            }
         }

//       3-2. exchange across the coarse faces: Flx[d][f][b][a], f = face index along d, a/b = transverse father cells
//            --> Box = average over 2^3 cells on both sides
         for (int d=0; d<3; d++)
         for (int f=0; f<PS1+1; f++)
         {
            const double *L0 = Lyr[d][2*f  ][0], *L1 = Lyr[d][2*f+1][0];
            const double *R0 = Lyr[d][2*f+2][0], *R1 = Lyr[d][2*f+3][0];
            double       *F  = Flx[d][f][0];

#           pragma omp simd
            for (int n=0; n<SQR(PS1); n++)
            {
//             six faces with at most 15% each keep the density positive
               const double BoxL  = 0.125*( L0[n] + L1[n] );
               const double BoxR  = 0.125*( R0[n] + R1[n] );
               const double Limit = 0.15*( ( BoxL < BoxR ) ? BoxL : BoxR );
               const double Diff  = 0.25*( R0[n] - L1[n] )/16.0;

               F[n] = ( Diff > Limit ) ? Limit : ( Diff < -Limit ) ? -Limit : Diff;
            }
         }

//       3-3. corrected density
         double Mass = 0.0;

         for (int k=0; k<PS1; k++)
         for (int j=0; j<PS1; j++)
         for (int i=0; i<PS1; i++)
         {
            const double Box = 0.125*( Lyr[2][2*k+2][j][i] + Lyr[2][2*k+3][j][i] );

            New[k][j][i] = Box - ( Flx[0][i+1][k][j] - Flx[0][i][k][j] )
                               - ( Flx[1][j+1][k][i] - Flx[1][j][k][i] )
                               - ( Flx[2][k+1][j][i] - Flx[2][k][j][i] );
            Mass += New[k][j][i];
         }

//       3-4. compensate the exchange across coarse-fine faces
         double Gain = 0.0;

         for (int d=0; d<3; d++)
         for (int b=0; b<PS1; b++)
         for (int a=0; a<PS1; a++)
         {
            if ( CoarseFine[2*d  ] )   Gain += Flx[d][0  ][b][a];
            if ( CoarseFine[2*d+1] )   Gain -= Flx[d][PS1][b][a];
         }

         const double Rescale = ( Mass > 0.0 ) ? ( Mass - Gain )/Mass : 1.0;


//       4. restriction of the wave function along z, y, and x
//       --> in this order so that the innermost loops over x can be vectorized
         for (int v=0; v<2; v++)
         {
            const real (*In)[RG_NFINE][RG_NFINE] = PsiIn[v];
            real TmpZ[RG_NFINE][RG_NFINE], TmpY[RG_NFINE];

            for (int k=0; k<PS1; k++)
            {
               for (int j=0; j<NFine; j++)
               {
                  for (int i=0; i<NFine; i++)   TmpZ[j][i] = (real)0.0;

                  for (int c=0; c<NPt; c++)
                  {
                     const real  W   = CPt[c];
                     const real *Row = In[ DisP+2*k+c ][j];

#                    pragma omp simd
                     for (int i=0; i<RG_NFINE; i++)   TmpZ[j][i] += W*Row[i];
                  }
               }

               for (int j=0; j<PS1; j++)
               {
                  for (int i=0; i<NFine; i++)   TmpY[i] = (real)0.0;

                  for (int c=0; c<NPt; c++)
                  {
                     const real  W   = CPt[c];
                     const real *Row = TmpZ[ DisP+2*j+c ];

#                    pragma omp simd
                     for (int i=0; i<RG_NFINE; i++)   TmpY[i] += W*Row[i];
                  }

                  for (int i=0; i<PS1; i++)
                  {
                     real Sum = (real)0.0;
                     for (int c=0; c<NPt; c++)  Sum += (real)CPt[c]*TmpY[ DisP+2*i+c ];
                     Psi[v][k][j][i] = Sum;
                  }
               }
            } // for (int k=0; k<PS1; k++)
         } // for (int v=0; v<2; v++)


//       5. store the results in a temporary array
//       --> wave level : density, real part, imaginary part
//           fluid level: density, phase
         for (int k=0; k<PS1; k++)
         for (int j=0; j<PS1; j++)
         for (int i=0; i<PS1; i++)
         {
            const double R    = Psi[0][k][j][i];
            const double I    = Psi[1][k][j][i];
            const double Dens = New[k][j][i]*Rescale;

            FaOut[Disp+t][0][k][j][i] = (real)Dens;

            if ( FaWave )
            {
               const double Dens0 = R*R + I*I;
               const double Amp   = ( WaveOnly ) ? 1.0 : ( Dens0 > 0.0  &&  Dens > 0.0 ) ? sqrt( Dens/Dens0 ) : 0.0;

               FaOut[Disp+t][1][k][j][i] = (real)( Amp*R );
               FaOut[Disp+t][2][k][j][i] = (real)( Amp*I );
            }

            else
               FaOut[Disp+t][1][k][j][i] = SATAN2( (real)I, (real)R );
         }
      } // for (int t=0; t<NPGNow; t++)

      delete [] Rho;
      delete [] WorkPsi;
      delete [] WorkDens;
      delete [] Lyr;
      delete [] Flx;
      delete [] New;
      delete [] Psi;
      } // OpenMP parallel region
   } // for (int Disp=0; Disp<NPG; Disp+=NPGBatch)


// 6. write back to the father patches
   StoreFather( FaLv, FaFluSg, (const real (*)[3][ CUBE(PS1) ])FaOut );


// the ghost blocks have been interpolated from the father level before the correction
#  ifdef GRAVITY
   if ( UseBlock )   ELBDM_GhostBlock_Invalidate( SonLv );
#  endif

   delete [] PID0;
   delete [] FluIn;
   delete [] DensIn;
   delete [] FaOut;

} // FUNCTION : ELBDM_RestrictGhostZone



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_CoveredDensity
// Description :  Correct the density of refined patches after evolving the wave function, so that the source of gravity
//                includes the mass that is only resolved on finer levels
//
// Note        :  1. For OPT__RESTRICT_GHOST == 2 on wave levels
//                   --> ELBDM_RestrictGhostZone() stores the conservative density of the finer level, which differs from the
//                       square of the restricted wave function
//                   --> Add this difference at the previous time to the density at the current time
//                2. Refined patches only; does not change the wave function
//                3. No MPI communication. For buffer patches, whether or not they are refined is determined by the data.
//
// Parameter   :  lv       : Target refinement level
//                FluSgNew : Sandglass of the evolved data
//                FluSgOld : Sandglass of the data at the previous time
//                Buffer   : true/false --> work on the sibling-buffer/real patches
//-------------------------------------------------------------------------------------------------------
void ELBDM_CoveredDensity( const int lv, const int FluSgNew, const int FluSgOld, const bool Buffer )
{

   if ( OPT__RESTRICT_GHOST != 2  ||  !OPT__FIXUP_RESTRICT  ||  !amr->use_wave_flag[lv]  ||  lv == TOP_LEVEL )   return;
   if ( NPatchTotal[lv+1] == 0 )    return;

// done by GPU for the patches not stored on CPU --> see GB_StoreCoveredDens()
#  ifdef GRAVITY
   const char *HostNeed = ( Buffer ) ? NULL : ELBDM_GhostBlock_HostNeed( lv, 0 );
#  else
   const char *HostNeed = NULL;
#  endif

   const int  PID_Start = ( Buffer ) ? amr->NPatchComma[lv][1] : 0;
   const int  PID_End   = ( Buffer ) ? amr->NPatchComma[lv][3] : amr->NPatchComma[lv][1];
#  ifdef FLOAT8
   const real RoundOff  = 1.0e-11;
#  else
   const real RoundOff  = 1.0e-5;
#  endif

#  pragma omp parallel for schedule( dynamic, 32 )
   for (int PID=PID_Start; PID<PID_End; PID++)
   {
      if ( !Buffer  &&  amr->patch[0][lv][PID]->son == -1 )    continue;
      if ( HostNeed != NULL  &&  !HostNeed[PID] )              continue;

      if ( amr->patch[FluSgNew][lv][PID]->fluid == NULL  ||  amr->patch[FluSgOld][lv][PID]->fluid == NULL )    continue;

            real *New_D = amr->patch[FluSgNew][lv][PID]->fluid[DENS][0][0];
      const real *New_R = amr->patch[FluSgNew][lv][PID]->fluid[REAL][0][0];
      const real *New_I = amr->patch[FluSgNew][lv][PID]->fluid[IMAG][0][0];
      const real *Old_D = amr->patch[FluSgOld][lv][PID]->fluid[DENS][0][0];
      const real *Old_R = amr->patch[FluSgOld][lv][PID]->fluid[REAL][0][0];
      const real *Old_I = amr->patch[FluSgOld][lv][PID]->fluid[IMAG][0][0];

      real Diff[ CUBE(PS1) ];
      bool Refined = !Buffer;

      for (int t=0; t<CUBE(PS1); t++)
      {
         Diff[t] = Old_D[t] - ( SQR(Old_R[t]) + SQR(Old_I[t]) );

         if ( FABS(Diff[t]) > RoundOff*Old_D[t] )  Refined = true;
      }

      if ( !Refined )   continue;

      for (int t=0; t<CUBE(PS1); t++)
      {
         const real Dens = SQR(New_R[t]) + SQR(New_I[t]);

//       keep the density positive
         New_D[t] = MAX( Dens + Diff[t], (real)0.1*Dens );
      }
   } // for (int PID=PID_Start; PID<PID_End; PID++)

} // FUNCTION : ELBDM_CoveredDensity



#endif // #if ( MODEL == ELBDM )
