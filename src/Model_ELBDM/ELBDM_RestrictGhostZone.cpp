#include "GAMER.h"

#if ( MODEL == ELBDM )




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
//                4. Ghost zones are filled by Prepare_PatchData() without additional MPI communication, since
//                   Flu_ParaBuf always covers FLU_GHOST_SIZE >= 5 cells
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
   const int  NGhost   = 5;                              // number of fine ghost cells: fixed by the 12-point stencil below
   const int  DisR     = NGhost - 2;                     // offset of the density array, which only requires two ghost cells
   const int  DisP     = NGhost + 1 - NPt/2;             // offset of the first point of the stencil for the wave function
   const int  NFine    = PS2 + 2*NGhost;
   const int  NBox     = PS1 + 2;                        // father cells including one layer of ghost cells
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


   int  *PID0 = new int [NPG];
   real (*FluIn)[2][NFine][NFine][NFine] = new real [ MIN(NPG,NPGBatch) ][2][NFine][NFine][NFine];
   real (*FaOut)[3][PS1][PS1][PS1]       = new real [ NPG               ][3][PS1][PS1][PS1];

// density stored on level "FaLv+1" (see note 8)
   const bool UseSonDens = ( OPT__RESTRICT_GHOST == 2  &&  SonLv < TOP_LEVEL  &&  NPatchTotal[SonLv+1] > 0 );
   real (*DensIn)[NFine][NFine][NFine]   = ( UseSonDens ) ? new real [ MIN(NPG,NPGBatch) ][NFine][NFine][NFine] : NULL;

   for (int t=0; t<NPG; t++)  PID0[t] = 8*t;


   for (int Disp=0; Disp<NPG; Disp+=NPGBatch)
   {
      const int NPGNow = MIN( NPGBatch, NPG-Disp );

//    1. prepare the wave function with ghost zones
//    --> only load the real and imaginary parts since the hybrid scheme does not support preparing the density with them
      const bool IntPhase_No       = false;
      const bool DE_Consistency_No = false;
      const real NoFloor           = -1.0;

      Prepare_PatchData( SonLv, amr->FluSgTime[SonLv][SonFluSg], FluIn[0][0][0][0], NULL, NGhost, NPGNow, PID0+Disp,
                         _REAL|_IMAG, _NONE, OPT__FLU_INT_SCHEME, INT_NONE, UNIT_PATCHGROUP, NSIDE_26, IntPhase_No,
                         OPT__BC_FLU, BC_POT_NONE, NoFloor, NoFloor, NoFloor, NoFloor, DE_Consistency_No );

//    --> the interpolation scheme is irrelevant since the exchange across coarse-fine faces will be compensated
      if ( UseSonDens )
      Prepare_PatchData( SonLv, amr->FluSgTime[SonLv][SonFluSg], DensIn[0][0][0], NULL, NGhost, NPGNow, PID0+Disp,
                         _DENS, _NONE, INT_CQUAD, INT_NONE, UNIT_PATCHGROUP, NSIDE_26, IntPhase_No,
                         OPT__BC_FLU, BC_POT_NONE, NoFloor, NoFloor, NoFloor, NoFloor, DE_Consistency_No );


#     pragma omp parallel
      {
//    use double precision for all intermediate results
      double (*Rho )[NFine][NFine]       = new double [NFine][NFine][NFine];
      double (*Tmp )[NFine][NFine]       = new double [NFine][NFine][NFine];
      double (*Box )[NBox][NBox]         = new double [NBox][NBox][NBox];
      double (*Flx )[PS1][PS1][PS1+1]    = new double [3][PS1][PS1][PS1+1];
      double (*New )[PS1][PS1]           = new double [PS1][PS1][PS1];
      double (*Psi )[PS1][PS1][PS1]      = new double [2][PS1][PS1][PS1];

#     pragma omp for schedule( runtime )
      for (int t=0; t<NPGNow; t++)
      {
         const real (*Re)[NFine][NFine] = FluIn[t][0];
         const real (*Im)[NFine][NFine] = FluIn[t][1];

//       2. coarse-fine faces of this patch group (-x,+x,-y,+y,-z,+z)
//       --> LocalID 0 touches all left faces; LocalID 1, 2, 3 touch the +x, +y, +z face, respectively
         const int LocalID[6] = { 0, 1, 0, 2, 0, 3 };
         bool CoarseFine[6];

         for (int f=0; f<6; f++)
            CoarseFine[f] = ( amr->patch[0][SonLv][ PID0[Disp+t]+LocalID[f] ]->sibling[f] < 0 );


//       3. density
         for (int k=0; k<NFine; k++)
         for (int j=0; j<NFine; j++)
         for (int i=0; i<NFine; i++)
            Rho[k][j][i] = ( UseSonDens ) ? DensIn[t][k][j][i]
                                          : (real)( Re[k][j][i]*Re[k][j][i] + Im[k][j][i]*Im[k][j][i] );

//       3-1. average over 2^3 cells
         for (int k=0; k<NBox; k++)
         for (int j=0; j<NBox; j++)
         for (int i=0; i<NBox; i++)
         {
            double Sum = 0.0;
            for (int dk=0; dk<2; dk++)
            for (int dj=0; dj<2; dj++)
            for (int di=0; di<2; di++)    Sum += Rho[ DisR+2*k+dk ][ DisR+2*j+dj ][ DisR+2*i+di ];

            Box[k][j][i] = 0.125*Sum;
         }

//       3-2. exchange across the coarse faces: Flx[d][b][a][f], f = face index along d, a/b = transverse father cells
         for (int d=0; d<3; d++)
         for (int b=0; b<PS1; b++)
         for (int a=0; a<PS1; a++)
         for (int f=0; f<PS1+1; f++)
         {
            const int fL = NGhost + 2*f - 1;
            const int fR = fL + 1;
            double L=0.0, R=0.0, BoxL, BoxR;

            for (int db=0; db<2; db++)
            for (int da=0; da<2; da++)
            {
               const int fa = NGhost + 2*a + da;
               const int fb = NGhost + 2*b + db;

               switch ( d )
               {
                  case 0 : L += Rho[fb][fa][fL];   R += Rho[fb][fa][fR];   break;
                  case 1 : L += Rho[fb][fL][fa];   R += Rho[fb][fR][fa];   break;
                  case 2 : L += Rho[fL][fb][fa];   R += Rho[fR][fb][fa];   break;
               }
            }

            switch ( d )
            {
               case 0 :  BoxL = Box[b+1][a+1][f];   BoxR = Box[b+1][a+1][f+1];   break;
               case 1 :  BoxL = Box[b+1][f][a+1];   BoxR = Box[b+1][f+1][a+1];   break;
               default:  BoxL = Box[f][b+1][a+1];   BoxR = Box[f+1][b+1][a+1];   break;
            }

//          six faces with at most 15% each keep the density positive
            const double Limit = 0.15*fmin( BoxL, BoxR );
            Flx[d][b][a][f] = fmax( -Limit, fmin( Limit, 0.25*(R-L)/16.0 ) );
         }

//       3-3. corrected density
         double Mass = 0.0;

         for (int k=0; k<PS1; k++)
         for (int j=0; j<PS1; j++)
         for (int i=0; i<PS1; i++)
         {
            New[k][j][i] = Box[k+1][j+1][i+1] - ( Flx[0][k][j][i+1] - Flx[0][k][j][i] )
                                              - ( Flx[1][k][i][j+1] - Flx[1][k][i][j] )
                                              - ( Flx[2][j][i][k+1] - Flx[2][j][i][k] );
            Mass += New[k][j][i];
         }

//       3-4. compensate the exchange across coarse-fine faces
         double Gain = 0.0;

         for (int d=0; d<3; d++)
         for (int b=0; b<PS1; b++)
         for (int a=0; a<PS1; a++)
         {
            if ( CoarseFine[2*d  ] )   Gain += Flx[d][b][a][0  ];
            if ( CoarseFine[2*d+1] )   Gain -= Flx[d][b][a][PS1];
         }

         const double Rescale = ( Mass > 0.0 ) ? ( Mass - Gain )/Mass : 1.0;


//       4. sixth-order restriction of the wave function along x, y, and z
         for (int v=0; v<2; v++)
         {
            const real (*In)[NFine][NFine] = FluIn[t][v];

            for (int k=0; k<NFine; k++)
            for (int j=0; j<NFine; j++)
            for (int i=0; i<PS1; i++)
            {
               double Sum = 0.0;
               for (int c=0; c<NPt; c++)  Sum += CPt[c]*In[k][j][ DisP+2*i+c ];
               Tmp[k][j][i] = Sum;
            }

//          updating Tmp[] in place is safe since the target index never exceeds the source indices still to be read
            for (int k=0; k<NFine; k++)
            for (int i=0; i<PS1; i++)
            for (int j=0; j<PS1; j++)
            {
               double Sum = 0.0;
               for (int c=0; c<NPt; c++)  Sum += CPt[c]*Tmp[k][ DisP+2*j+c ][i];
               Tmp[k][j][i] = Sum;
            }

            for (int j=0; j<PS1; j++)
            for (int i=0; i<PS1; i++)
            for (int k=0; k<PS1; k++)
            {
               double Sum = 0.0;
               for (int c=0; c<NPt; c++)  Sum += CPt[c]*Tmp[ DisP+2*k+c ][j][i];
               Psi[v][k][j][i] = Sum;
            }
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
      delete [] Tmp;
      delete [] Box;
      delete [] Flx;
      delete [] New;
      delete [] Psi;
      } // OpenMP parallel region
   } // for (int Disp=0; Disp<NPG; Disp+=NPGBatch)


// 6. write back to the father patches
#  pragma omp parallel for schedule( runtime )
   for (int t=0; t<NPG; t++)
   {
      const int FaPID = amr->patch[0][SonLv][ PID0[t] ]->father;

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
            real Phase = FaOut[t][1][k][j][i];

            if ( ELBDM_MATCH_PHASE )
            {
//             the phase of the previous sandglass can be invalid on newly created patches
//             --> use the current phase instead; do not match anything if that is invalid too (e.g., during initialisation)
               const bool UseOld = ( OldValid  &&  FABS(OldPha[k][j][i]) < (real)1.0e30 );
               const real Ref    = ( UseOld ) ? OldPha[k][j][i] : NewPha[k][j][i];
               if ( FABS(Ref) < (real)1.0e30 )   Phase = ELBDM_UnwrapPhase( Ref, Phase );
            }

            NewPha[k][j][i] = Phase;
         }
      }
#     endif
   } // for (int t=0; t<NPG; t++)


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

   const int  PID_Start = ( Buffer ) ? amr->NPatchComma[lv][1] : 0;
   const int  PID_End   = ( Buffer ) ? amr->NPatchComma[lv][3] : amr->NPatchComma[lv][1];
#  ifdef FLOAT8
   const real RoundOff  = 1.0e-11;
#  else
   const real RoundOff  = 1.0e-5;
#  endif

#  pragma omp parallel for schedule( runtime )
   for (int PID=PID_Start; PID<PID_End; PID++)
   {
      if ( !Buffer  &&  amr->patch[0][lv][PID]->son == -1 )    continue;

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
