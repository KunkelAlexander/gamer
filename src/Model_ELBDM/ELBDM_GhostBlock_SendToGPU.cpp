#include "GAMER.h"

#if ( MODEL == ELBDM  &&  defined GRAVITY )

#include "ELBDM_GhostBlock.h"

// Set up the input data of the wave, fluid, and Poisson solvers on GPU (OPT__GHOST_BLOCK >= 2)
//    --> also used by the restriction and the refinement criterion, which require the same ghost zones


#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
GhostBlockGPU_t GB_Dev = { false, false, false, -1, 0.0, {0.0, 0.0}, false, false, 0.0, 0.0, {-1, -1}, {-1, -1}, -1, 0.0 };



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_GetWeight
// Description :  Weights of the coarse data at the old and new times
//
// Return      :  0/1 --> target time = old/new time; 2 --> interpolation in time; -1 --> target time is not available
//-------------------------------------------------------------------------------------------------------
int GB_GetWeight( const double Time, real &WO, real &WN )
{

   if (  Mis_CompareRealValue( Time, GB_Dev.CrsTime[0], NULL, false )  )   {  WO = 1.0;  WN = 0.0;  return 0;  }
   if (  Mis_CompareRealValue( Time, GB_Dev.CrsTime[1], NULL, false )  )   {  WO = 0.0;  WN = 1.0;  return 1;  }
   if ( Time < GB_Dev.CrsTime[0]  ||  Time > GB_Dev.CrsTime[1] )              return -1;

   const double dt = GB_Dev.CrsTime[1] - GB_Dev.CrsTime[0];

   WO = (real)(  ( GB_Dev.CrsTime[1] - Time )/dt  );
   WN = (real)(  ( Time - GB_Dev.CrsTime[0] )/dt  );

   return 2;

} // FUNCTION : GB_GetWeight



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_FixBadBlock
// Description :  Compute the ghost blocks next to a fluid level with unphysical results on GPU again by CPU
//
// Note        :  1. Must be invoked right after CUAPI_GhostBlock_Interpolate()
//                2. Very rare --> send the results block by block
//
// Parameter   :  CrsFluSg : Sandglasses on the parent level at the old and new times
//                WO/WN    : Weights of the old/new times
//                Dens     : Only set the density in GB_DENS instead of the wave function in GB_BLK
//-------------------------------------------------------------------------------------------------------
void GB_FixBadBlock( const int lv, const int CrsFluSg[2], const real WO, const real WN, const bool Dens )
{

#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   const GhostBlock_t &GB  = GhostBlock[lv];
   const int   *h_Bad      = (int *)CUAPI_GhostBlock_Host( GB_BAD );
   const size_t BlockSize  = CUBE(PS1)*sizeof(real);
   bool Any = false;

   bool Filled = false;

   for (int t=0; t<GB.NCF; t++)
   {
      if ( !h_Bad[t] )  continue;

//    the parent level may only be stored on GPU
      if ( !Filled )
      {
         ELBDM_PotSync_FillHost( lv-1 );
         CUAPI_GhostBlock_SetLevel( lv );

         Filled = true;
      }

      real Out[ 2*CUBE(PS1) ];
      const int B = GB.NPatch + t;

      GB_FluidBlock( lv-1, GB.CF_PID[t], GB.CF_Oct[t], CrsFluSg[ ( WN != (real)0.0 ) ? 1 : 0 ],
                     ( WO != (real)0.0  &&  WN != (real)0.0 ) ? CrsFluSg[0] : -1, WN, WO, ( Dens || amr->use_wave_flag[lv] ), Out );

      if ( Dens )
      {
         GB_PackAndSend( GB_DENS, BlockSize, B, B+1, [&]( const int, real *Data )
            {
               for (int n=0; n<CUBE(PS1); n++)  Data[n] = SQR( Out[n] ) + SQR( Out[ n + CUBE(PS1) ] );
            } );
      }

      else
         GB_PackAndSend( GB_BLK, 2*BlockSize, B, B+1, [&]( const int, real *Data )
            {
               memcpy( Data, Out, 2*BlockSize );
            }, 0, 3*BlockSize );

      Any = true;
   }

   if ( Any )  CUAPI_Synchronize();
#  endif

} // FUNCTION : GB_FixBadBlock



//-------------------------------------------------------------------------------------------------------
// Function    :  CheckBlock
// Description :  Compare GB_BLK with the data on CPU (for debugging only)
//
// Note        :  1. Enabled by the environment variable GAMER_CHECK_GHOST_BLOCK=1. Very slow
//                2. Print the maximum relative L2 errors among all patches and ghost blocks. The second numbers are for the potential
//                   (or for the density in ELBDM_GhostBlock_Restrict())
//                   --> Differences of ~1e-6 are due to rounding errors
//-------------------------------------------------------------------------------------------------------
static void CheckBlock( const int lv, const double PrepTime, const int FluSg, const int PotSg, const bool UsePot, const bool Restrict,
                        const std::vector< std::pair<int,int> > &Range )
{

   static const bool Enabled = ELBDM_EnvSwitch( "GAMER_CHECK_GHOST_BLOCK", false );

   if ( !Enabled )   return;

   GhostBlock_t &GB = GhostBlock[lv];
   const int  NReal    = amr->NPatchComma[lv][1];
   const bool CheckCF  = ( GB_Dev.FaWave || GB_Dev.FaFluid );
   const int  NBlock   = GB.NPatch + GB.NCF;
   real (*Blk)[3][ CUBE(PS1) ] = new real [NBlock][3][ CUBE(PS1) ];

   CUAPI_GhostBlock_Receive( GB_BLK, NBlock*sizeof(Blk[0]), Blk );

   if ( CheckCF )
   {
      ELBDM_GhostBlock_PreparePsi( lv, PrepTime );
      if ( UsePot )  ELBDM_GhostBlock_PreparePot( lv, PrepTime );
   }

   std::vector<char> Sent( NBlock, 0 );
   for (size_t r=0; r<Range.size(); r++)
   for (int B=Range[r].first; B<Range[r].second; B++)    Sent[B] = 1;

// 0/1/2/3 : real patches kept on GPU/real patches sent/buffer patches/ghost blocks
   const char  *Name[4] = { "kept", "sent", "buffer", "ghost" };
   int    N     [4]    = { 0, 0, 0, 0 }, Worst[4] = { -1, -1, -1, -1 };
   double Max[4][2]    = { {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0} };
   double Tot[4][2][2] = { };

   for (int B=0; B<NBlock; B++)
   {
      const int T = ( B < NReal ) ? Sent[B] : ( B < GB.NPatch ) ? 2 : 3;

      if ( T == 3  &&  !CheckCF )   continue;
      if ( T == 0  &&  !Restrict  &&  GB_SkipCoveredPatch( lv )  &&  GB_GetHostPatch( lv ).Unused[B] )   continue;
      if ( T == 2  &&  ( amr->patch[FluSg][lv][B]->fluid == NULL || ( UsePot && amr->patch[PotSg][lv][B]->pot == NULL ) ) )  continue;

      double Err[2] = { 0.0, 0.0 }, Ref[2] = { 0.0, 0.0 };

      for (int v=0; v<3; v++)
      {
         const real *Cpu = NULL;

         if ( v < 2 )         Cpu = ( T == 3 ) ? GB.Psi[ B-GB.NPatch ][v] : amr->patch[FluSg][lv][B]->fluid[ REAL+v ][0][0];
         else if ( UsePot )   Cpu = ( T == 3 ) ? GB.Pot[ B-GB.NPatch ]    : amr->patch[PotSg][lv][B]->pot[0][0];
         else if ( Restrict  &&  T != 3 )
                              Cpu = amr->patch[FluSg][lv][B]->fluid[DENS][0][0];

         if ( Cpu == NULL )   continue;

         for (int t=0; t<CUBE(PS1); t++)
         {
            Err[v/2] += SQR( (double)Blk[B][v][t] - (double)Cpu[t] );
            Ref[v/2] += SQR( (double)Cpu[t] );
         }
      }

      N[T] ++;

      for (int m=0; m<2; m++)
      {
         const double E = ( Ref[m] > 0.0 ) ? sqrt( Err[m]/Ref[m] ) : 0.0;

         Tot[T][m][0] += Err[m];
         Tot[T][m][1] += Ref[m];

         if ( !( E <= Max[T][m] ) )
         {
            Max[T][m] = E;
            if ( m == 0 )  Worst[T] = B;
         }
      }
   } // for (int B=0; B<NBlock; B++)

   for (int T=0; T<4; T++)
   {
      if ( N[T] == 0 )  continue;

      const int B = Worst[T];

      fprintf( stderr, "CHECK rank %d lv %d %s %-6s N %7d | psi: max %.1e total %.1e | %s: max %.1e total %.1e | worst %d son %d flux %d\n",
               MPI_Rank, lv, ( Restrict ) ? "restrict" : "wave", Name[T], N[T],
               Max[T][0], ( Tot[T][0][1] > 0.0 ) ? sqrt( Tot[T][0][0]/Tot[T][0][1] ) : 0.0, ( Restrict ) ? "dens" : "pot",
               Max[T][1], ( Tot[T][1][1] > 0.0 ) ? sqrt( Tot[T][1][0]/Tot[T][1][1] ) : 0.0, B,
               ( B >= 0  &&  B < NReal ) ? amr->patch[0][lv][B]->son : -1, ( B >= 0  &&  B < NReal ) ? (int)GB_GetFlag( lv ).Dirty[B] : -1 );
   }

   if ( CheckCF )    ELBDM_GhostBlock_Invalidate( lv );

   delete [] Blk;

} // FUNCTION : CheckBlock



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_SendToGPU
// Description :  Send all patches on the target level and the coarse patches around them to GPU, and compute the ghost blocks there
//
// Note        :  1. For OPT__GHOST_BLOCK = 2
//                2. Each patch is only sent once. CUAPI_Asyn_FluidSolver() then collects the input data of all patch groups
//                   including ghost zones on GPU
//                3. Ghost blocks next to a fluid level are still computed on CPU
//                4. ELBDM_GhostBlock_SetTable() must be invoked in advance
//
// Parameter   :  lv       : Target level
//                PrepTime : Target time
//                UsePot   : Also send the potential
//                Restrict : Send the density instead of the potential for ELBDM_GhostBlock_Restrict()
//
// Return      :  false --> use CPU instead, for example, when there is not enough GPU memory
//-------------------------------------------------------------------------------------------------------
bool GB_SendToGPU( const int lv, const double PrepTime, const bool UsePot, const double PoiTimeOld, const bool Restrict,
                   const bool Flag )
{


   GB_Dev.Ready    = false;
   GB_Dev.NewPotLv = -1;

   if ( OPT__GHOST_BLOCK < 2 )   return false;

   GhostBlock_t     &GB = GhostBlock[lv];
   GhostBlockSlot_t &SL = GB_Slot   [lv];

   CUAPI_GhostBlock_SetLevel( ( OPT__GHOST_BLOCK >= 3 ) ? lv : -1 );

   if ( !GB.TableReady )   Aux_Error( ERROR_INFO, "block tables have not been set (lv %d) !!\n", lv );


// 1. time of the coarse data
   const int FaLv = lv - 1;
#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   GB_Dev.FaWave = amr->use_wave_flag[FaLv];
#  else
   GB_Dev.FaWave = true;
#  endif

   const int FluSgN = ( amr->FluSgTime[FaLv][1] > amr->FluSgTime[FaLv][0] ) ? 1 : 0;
   int       CrsFluSg[2] = { 1-FluSgN, FluSgN };
   int       CrsPotSg[2] = { -1, -1 };

// Poisson solver only: wave function at the new time, and potential at the old and new times
   const bool PoiOnly = ( PoiTimeOld != NULL_REAL );

   if ( PoiOnly )
   {
      int Sg = -1;
      for (int s=0; s<2; s++)
         if (  amr->FluSgTime[FaLv][s] >= 0.0  &&  Mis_CompareRealValue( amr->FluSgTime[FaLv][s], PrepTime, NULL, false )  )   Sg = s;

      if ( Sg < 0 )  return false;

      CrsFluSg[0] = CrsFluSg[1] = Sg;
   }

// OPT__POT_SYNC_LV: the wave function on the parent level is always available at the target time, and there are no data at other times
   else if ( amr->FluSgTime[FaLv][ CrsFluSg[0] ] < 0.0 )
      CrsFluSg[0] = CrsFluSg[1];

   for (int t=0; t<2; t++)
   {
      GB_Dev.CrsTime[t] = ( PoiOnly ) ? ( ( t == 0 ) ? PoiTimeOld : PrepTime ) : amr->FluSgTime[FaLv][ CrsFluSg[t] ];

      if ( GB_Dev.CrsTime[t] < 0.0 )   return false;

      for (int s=0; s<2; s++)
         if (  amr->PotSgTime[FaLv][s] >= 0.0  &&  Mis_CompareRealValue( amr->PotSgTime[FaLv][s], GB_Dev.CrsTime[t], NULL, false )  )
            CrsPotSg[t] = s;

      if ( CrsPotSg[t] < 0  &&  !Restrict )  return false;
   }

   real WO, WN;
   const int IntTime = GB_GetWeight( PrepTime, WO, WN );

   if ( IntTime < 0 )   return false;

// refinement criterion in the middle of a step on the parent level: also interpolate in time
   const bool TwoTime = ( Restrict  &&  IntTime == 2 );

   if (  TwoTime  &&  ( !Flag || !GB_Dev.FaWave || CrsPotSg[0] < 0 || CrsPotSg[1] < 0 )  )  return false;

   if ( GB_Dev.CrsTime[0] == GB_Dev.CrsTime[1] )
      GB_Dev.EtaDt = 0.0;
   else
   GB_Dev.EtaDt = (real)( ELBDM_ETA*Mis_dTime2dt( GB_Dev.CrsTime[0], GB_Dev.CrsTime[1]-GB_Dev.CrsTime[0] ) );
   GB_Dev.Kin   = 0.5*GB_Dev.EtaDt/SQR( ELBDM_ETA*amr->dh[FaLv] );


// 2. interpolation matrix
   const real *Matrix = NULL;

#  ifdef SUPPORT_SPECTRAL_INT
   if ( OPT__FLU_INT_SCHEME == INT_SPECTRAL  &&  SPEC_INT_GHOST_BOUNDARY == GB_CRS_GHOST )
   {
      Int_InterpolationHandler.AddInterpolationContext( GB_CRS_NXT, GB_CRS_GHOST );
      Matrix = Int_InterpolationHandler.GetPrecomputedMatrix( GB_CRS_NXT );
   }
#  endif

   if ( GB_Dev.FaWave  &&  Matrix == NULL )  return false;

// ghost blocks next to a fluid level: also use GPU unless only a few patch groups are required
#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   GB_Dev.FaFluid = (  OPT__GHOST_BLOCK >= 3  &&  !GB_Dev.FaWave  &&  ( amr->use_wave_flag[lv] || !PoiOnly )  &&  Matrix != NULL  &&
                       ( ELBDM_GhostBlock_Subset == NULL || 4*ELBDM_GhostBlock_Subset->size() > (size_t)GB.NPG )  );

// input of the fluid solver: density and phase
   const bool Wave = amr->use_wave_flag[lv];

   if ( !Wave  &&  !PoiOnly  &&  !GB_Dev.FaFluid )   return false;
#  else
   GB_Dev.FaFluid = false;

   const bool Wave = true;
#  endif

   GhostBlock_BlkWave = Wave;

// first of the two fields sent to GPU, assuming IMAG = REAL + 1 and PHAS = DENS + 1
   const int Field0   = ( Wave          ) ? REAL : DENS;
   const int FaField0 = ( GB_Dev.FaWave ) ? REAL : DENS;


// 3. slots of the coarse patches
//    --> reuse the previous ones if no patches have changed
   const int  NCoarse = amr->num[FaLv];
   const bool NewSlot = ( OPT__GHOST_BLOCK < 3  ||  SL.Version != GB_GridVersion );

   GB_SetSlot( lv );

   const int *Slot   = SL.Slot  .data();   // coarse patch --> slot
   const int *Center = SL.Center.data();   // coarse patch --> center

   const int NSlotPsi = SL.NSlotPsi, NSlot = SL.NSlot, NCenter = SL.NCenter;


// 4. allocate memory
   const int    NBlock    = GB.NPatch + GB.NCF;
   const size_t BlockSize = CUBE(PS1)*sizeof(real);
   const bool   NoPsi     = !( GB_Dev.FaWave || GB_Dev.FaFluid );

// do not try again if there was not enough memory for the same or a smaller number of blocks
// --> try again if the memory is occupied by the data that are not stored on CPU
   static int NBlock_Failed = __INT_MAX__;

   const int    CrsPsi  = GB_CrsPsiID( lv );
   const size_t CrsSize = GB_FIELD_SIZE( CrsPsi )*sizeof(real);

   const bool Success = (  NBlock < NBlock_Failed  &&
                           CUAPI_GhostBlock_Allocate( GB_BLK,      ( PoiOnly ) ? 0 : 3*NBlock*BlockSize        )  &&
                           CUAPI_GhostBlock_Allocate( GB_DENS,       NBlock*BlockSize                          )  &&
                           CUAPI_GhostBlock_Allocate( GB_TABLE,    (size_t)GB.NPG*GB_NTABLE*sizeof(int)        )  &&
                           CUAPI_GhostBlock_Allocate( CrsPsi,      ( NoPsi ) ? 0 : 4*NSlotPsi*CrsSize          )  &&
                           CUAPI_GhostBlock_Allocate( GB_CRSPOT,   2*NSlot*BlockSize                           )  &&
                           CUAPI_GhostBlock_Allocate( GB_NBR,      (size_t)NCenter*27*sizeof(int)              )  &&
                           CUAPI_GhostBlock_Allocate( GB_CF,       (size_t)GB.NCF*2*sizeof(int)                )  &&
                           CUAPI_GhostBlock_Allocate( GB_MATRIX,   PS1*GB_CRS_NXT*sizeof(real)                 )  &&
                           CUAPI_GhostBlock_Allocate( GB_BAD,      ( GB_Dev.FaFluid ) ? GB.NCF*sizeof(int) : 0 )  &&
                           CUAPI_GhostBlock_Allocate( GB_LOCALPOS, 8*sizeof(int)                               )  );

   if ( !Success )
   {
      GB_WarnMemory( lv, NBlock );

      if ( !GhostBlock_KeepCache )
      NBlock_Failed = MIN( NBlock_Failed, NBlock );

      SL.Version = -1;

      return false;
   }

   int   *h_Table    = (int  *     )CUAPI_GhostBlock_Host( GB_TABLE    );
   int  (*h_Nbr)[27] = (int (*)[27])CUAPI_GhostBlock_Host( GB_NBR      );
   int  (*h_CF )[2]  = (int (*)[2] )CUAPI_GhostBlock_Host( GB_CF       );
   real  *h_Matrix   = (real *     )CUAPI_GhostBlock_Host( GB_MATRIX   );
   int   *h_LocalPos = (int  *     )CUAPI_GhostBlock_Host( GB_LOCALPOS );


// 5. ghost blocks next to a fluid level
   if ( !GB_Dev.FaWave  &&  !GB_Dev.FaFluid  &&  !PoiOnly )
   {
      if (  !ELBDM_GhostBlock_PreparePsi( lv, PrepTime )  )    Aux_Error( ERROR_INFO, "cannot prepare the ghost blocks !!\n" );
      if ( UsePot )   ELBDM_GhostBlock_PreparePot( lv, PrepTime );
   }


// 6. collect data
   const int FluSg = (  Mis_CompareRealValue( PrepTime, amr->FluSgTime[lv][ amr->FluSg[lv] ], NULL, false )  )
                     ? amr->FluSg[lv] : 1-amr->FluSg[lv];
   const int PotSg = (  Mis_CompareRealValue( PrepTime, amr->PotSgTime[lv][ amr->PotSg[lv] ], NULL, false )  )
                     ? amr->PotSg[lv] : 1-amr->PotSg[lv];

// only send the patches changed by CPU if the wave function in the previous step is on GPU
   const int NBlockSend = ( GB_Dev.FaWave || GB_Dev.FaFluid ) ? GB.NPatch : NBlock;
   std::vector< std::pair<int,int> > BlkRange( 1, std::make_pair( 0, NBlockSend ) );

   if ( !PoiOnly )
   {
      const bool Loaded = (  ( UsePot || Restrict )  &&  GB_LoadPsi( lv, PrepTime, PotSg, NBlockSend, Restrict, BlkRange )  );

      if ( GB_SkipStale[lv]  &&  !Loaded )
         Aux_Error( ERROR_INFO, "wave function on GPU has been lost (lv %d) !!\n", lv );

      GB_Psi[lv].State = 0;
   }

   if ( !PoiOnly )
   GB_PackAndSendRange( GB_BLK, 3, BlkRange, 0, INT_MAX, [&]( const int B, real *Data )
      {
         if ( B < GB.NPatch )
         {
            if ( amr->patch[FluSg][lv][B]->fluid != NULL )
               memcpy( Data, amr->patch[FluSg][lv][B]->fluid[Field0], 2*BlockSize );

            if ( UsePot  &&  amr->patch[PotSg][lv][B]->pot != NULL )
               memcpy( Data + 2*CUBE(PS1), amr->patch[PotSg][lv][B]->pot, BlockSize );

            if ( Restrict  &&  amr->patch[FluSg][lv][B]->fluid != NULL )
               memcpy( Data + 2*CUBE(PS1), amr->patch[FluSg][lv][B]->fluid[DENS], BlockSize );
         }

         else
         {
            memcpy( Data, GB.Psi[ B-GB.NPatch ], 2*BlockSize );

            if ( UsePot )
            memcpy( Data + 2*CUBE(PS1), GB.Pot[ B-GB.NPatch ],   BlockSize );
         }
      } );

// wave function of the coarse patches: does not change during a step on the parent level
   static std::vector<int> CrsPsi_Version( NLEVEL, -1 );
   static long   CrsPsi_Counter[NLEVEL];
   static double CrsPsi_Time   [NLEVEL][2];

   const bool SameCrsPsi = (  OPT__GHOST_BLOCK >= 3  &&  !NewSlot  &&  !PoiOnly  &&  !ELBDM_PotSync_IsCoarse( FaLv )  &&
                              CrsPsi_Version[lv] == SL.Version  &&  CrsPsi_Counter[lv] == AdvanceCounter[FaLv]  &&
                              CrsPsi_Time[lv][0] == GB_Dev.CrsTime[0]  &&  CrsPsi_Time[lv][1] == GB_Dev.CrsTime[1]  );

// only send one of the two times if the other is the same (synchronized levels) or not required (restriction)
   const bool OneCrsPsi  = (  CrsFluSg[0] == CrsFluSg[1]  ||  ( Restrict && !TwoTime )  );

// data collected by GPU
   bool DevCrsPsi = false;

   if ( !NoPsi  &&  ( !ELBDM_PotSync_IsCoarse( FaLv ) || GB_Mid[FaLv].State != 0 )  &&  GB_UseDevCoarse( lv ) )
   {
      DevCrsPsi = true;

//    the flux correction on the parent level has been applied by GPU --> collect the data again
      const bool FixUpGPU = GB_GetFlag( FaLv ).FixUp;

      if ( FixUpGPU  &&  Restrict  &&  !Flag )  SL.PsiTime[0] = SL.PsiTime[1] = NULL_REAL;

      for (int t=0; t<2; t++)
         if ( !OneCrsPsi  ||  t == IntTime )
            if (  !GB_GatherPsi( lv, t, amr->FluSgTime[FaLv][ CrsFluSg[t] ] )  )    DevCrsPsi = false;

//    the parent level has been changed by the flux correction
      if ( DevCrsPsi  &&  Restrict  &&  !Flag  &&  !FixUpGPU )
      {
         std::vector<int> List;

         for (int n=0; n<NSlotPsi; n++)
            for (int s=0; s<6; s++)
               if ( amr->patch[0][FaLv][ SL.RealPID[n] ]->flux[s] != NULL )
               {
                  List.push_back( n );
                  break;
               }

         DevCrsPsi = GB_SendBlock( CrsPsi, List, 2*IntTime, 4, 2, [&]( const int n, real *Data )
            {
               memcpy( Data, amr->patch[ CrsFluSg[IntTime] ][FaLv][ SL.RealPID[n] ]->fluid[REAL], 2*BlockSize );
            }  );

         SL.PsiTime[0] = SL.PsiTime[1] = NULL_REAL;
      }

      if ( !DevCrsPsi  &&  ELBDM_GhostBlock_HostNeed( FaLv, 2 ) != NULL  &&  !GB_HostSlotValid( lv )  )
         Aux_Error( ERROR_INFO, "wave function on GPU has been lost (lv %d, restrict %d, flag %d, time %20.14e, stored %20.14e %20.14e) !!\n",
                    FaLv, Restrict, Flag, PrepTime, SL.PsiTime[0], SL.PsiTime[1] );
   }

   const bool SendCrsPsi = ( !NoPsi  &&  !SameCrsPsi  &&  !DevCrsPsi );

   if ( SendCrsPsi )
   {
      SL.PsiTime[0] = SL.PsiTime[1] = NULL_REAL;

      for (int t=0; t<2; t++)
         if ( !OneCrsPsi  ||  t == IntTime )
         GB_PackAndSend( CrsPsi, 2*BlockSize, 0, NSlotPsi, [&]( const int n, real *Data )
            {
               memcpy( Data, amr->patch[ CrsFluSg[t] ][FaLv][ SL.PID[n] ]->fluid[FaField0], 2*BlockSize );
            }, 2*t*CrsSize, 4*CrsSize );
   }

   if ( NewSlot )
#  pragma omp parallel
   {
#     pragma omp for schedule( static ) nowait
      for (int t=0; t<GB.NPG; t++)
      {
         const int PID = amr->patch[0][lv][8*t]->father;

         for (int s=0; s<27; s++)
         {
            const int Sib = GB_SibID[s/9][s/3%3][s%3];

            h_Nbr[t][s] = Slot[ ( Sib == 999 ) ? PID : amr->patch[0][FaLv][PID]->sibling[Sib] ];
         }

         memcpy( h_Table + (size_t)t*GB_NTABLE, GB.Table + (size_t)t*GB_NTABLE, GB_NTABLE*sizeof(int) );
      }

#     pragma omp for schedule( static )
      for (int t=0; t<GB.NCF; t++)
      {
         const int PID = GB.CF_PID[t];

         h_CF[t][0] = Center[PID];
         h_CF[t][1] = GB.CF_Oct[t];
      }

#     pragma omp for schedule( static )
      for (int PID=0; PID<NCoarse; PID++)
      {
         if ( Center[PID] < 0 )  continue;

         for (int s=0; s<27; s++)
         {
            const int Sib    = GB_SibID[s/9][s/3%3][s%3];
            const int SibPID = ( Sib == 999 ) ? PID : amr->patch[0][FaLv][PID]->sibling[Sib];

            h_Nbr[ Center[PID] ][s] = ( SibPID < 0 ) ? -1 : Slot[SibPID];   // unnecessary siblings may not exist
         }
      }
   } // OpenMP parallel region

   if ( Matrix != NULL )
   for (int n=0; n<PS1*GB_CRS_NXT; n++)   h_Matrix[n] = Matrix[n];

   for (int LocalID=0; LocalID<8; LocalID++)
      h_LocalPos[LocalID] =   TABLE_02( LocalID, 'x', 0, 1 ) + 2*TABLE_02( LocalID, 'y', 0, 1 )
                            + 4*TABLE_02( LocalID, 'z', 0, 1 );

// record the sandglasses for ELBDM_GhostBlock_SendDensityToGPU()
   for (int t=0; t<2; t++)    GB_Dev.CrsPotSg[t] = CrsPotSg[t];


// 7. send tables and compute the ghost blocks on GPU
   if ( NewSlot )
   {
      CUAPI_GhostBlock_Send( GB_TABLE, 0, (size_t)GB.NPG*GB_NTABLE*sizeof(int) );
      CUAPI_GhostBlock_Send( GB_NBR,   0, (size_t)NCenter*27*sizeof(int) );
      CUAPI_GhostBlock_Send( GB_CF,    0, (size_t)GB.NCF*2*sizeof(int) );

      SL.Version = GB_GridVersion;
   }

   CrsPsi_Version[lv]    = ( NoPsi  ||  PoiOnly  ||  OneCrsPsi  ||  DevCrsPsi ) ? -1 : SL.Version;
   CrsPsi_Counter[lv]    = AdvanceCounter[FaLv];
   CrsPsi_Time   [lv][0] = GB_Dev.CrsTime[0];
   CrsPsi_Time   [lv][1] = GB_Dev.CrsTime[1];

// the potential is only required by the ghost blocks computed on GPU
// --> the potential without the correction of the kick will be sent separately
   if ( !PoiOnly  &&  ( GB_Dev.FaWave || GB_Dev.FaFluid )  &&  ( !Restrict || TwoTime )  )  GB_SendCoarsePot( lv, 0 );

   CUAPI_GhostBlock_Send( GB_LOCALPOS, 0, 8*sizeof(int) );

   if ( !PoiOnly )
   CUAPI_GhostBlock_Interpolate( GB.NCF, GB.NPatch, IntTime, WN, GB_Dev.EtaDt, GB_Dev.Kin, OPT__ELBDM_KDK, WO, WN,
                                 ( OPT__POT_INT_SCHEME == INT_QUAD ), !NoPsi, false, !NoPsi && UsePot, GB_Dev.FaFluid );

   if ( !PoiOnly  &&  GB_Dev.FaFluid )    GB_FixBadBlock( lv, CrsFluSg, WO, WN, false );

   GB_Dev.CrsFluSg[0] = CrsFluSg[0];
   GB_Dev.CrsFluSg[1] = CrsFluSg[1];

   if ( !PoiOnly  &&  !GB_SkipStale[lv]  &&  Wave )  CheckBlock( lv, PrepTime, FluSg, PotSg, UsePot, Restrict, BlkRange );

// the results of ELBDM_GhostBlock_Restrict() are not used by the Poisson solver
   if ( Restrict )   return true;

// store the density computed by the wave solver on GPU
   if ( !PoiOnly )
   {
      const bool NeedDens  = ( Wave  &&  OPT__GHOST_BLOCK >= 3  &&  OPT__SELF_GRAVITY );

//    also keep the wave function for the next step
      GhostBlock_StorePsi  = (  NeedDens  &&  UsePot  &&  OPT__ELBDM_KICK_CORR  &&  !ELBDM_REMOVE_MOTION_CM  &&
                                CUAPI_GhostBlock_Allocate( GB_WAVEPSI, 2*(size_t)amr->NPatchComma[lv][1]*BlockSize )  );

//    no need to store the density separately if the wave function is available
      GhostBlock_StoreDens = (  NeedDens  &&  ( GhostBlock_StorePsi  ||
                                CUAPI_GhostBlock_Allocate( GB_WAVEDENS, amr->NPatchComma[lv][1]*BlockSize ) )  );
      SL.NWaveDens         = ( GhostBlock_StoreDens ) ? amr->NPatchComma[lv][1] : -1;
      SL.DensFromPsi       = GhostBlock_StorePsi;
      SL.DensCache         = CUAPI_GhostBlock_CacheVersion();

      if ( GhostBlock_StorePsi )
      {
         GhostBlockPsi_t &W = GB_Psi[lv];

         W.State = 1;
         W.N     = amr->NPatchComma[lv][1];
         W.Hash  = GB_GetFlag( lv ).Hash;
         W.Cache = CUAPI_GhostBlock_CacheVersion();
         W.Dirty = GB_GetFlag( lv ).Dirty;

         W.SonOnHost = false;
         W.DensReady = false;
      }
   }

// store the results of the fluid solver for ELBDM_GhostBlock_MidBegin()
   if ( !PoiOnly  &&  !Wave )
   {
      GhostBlock_StoreFluid = (  GB_UseDevSlot( lv )  &&
                                 CUAPI_GhostBlock_Allocate( GB_WAVEPSI, 2*(size_t)amr->NPatchComma[lv][1]*BlockSize )  );
      GB_Mid[lv].NewOnGPU      = GhostBlock_StoreFluid;
   }

// data of this level at the beginning of the step required by the finer level
   if ( !PoiOnly )   GB_KeepOldCoarse( lv, PrepTime, FluSg );

   GB_Dev.Ready    = true;
   GB_Dev.PotReady = UsePot;
   GB_Dev.PoiOnly  = PoiOnly;
   GB_Dev.lv       = lv;
   GB_Dev.Time     = ( PoiOnly ) ? PoiTimeOld : PrepTime;

   return true;

} // FUNCTION : GB_SendToGPU
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_FluidInput
// Description :  Whether to collect the input data of the fluid solver on GPU
//
// Note        :  1. Same ghost blocks as on wave levels but for the density and phase
//                   --> The data next to the parent level are interpolated from blocks of 12^3 cells for any location
//                       --> Slightly different from Prepare_PatchData(), for which the size depends on the location
//                2. Environment variable GAMER_FLUID_GPU=0 disables it (for tests)
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_FluidInput( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK  &&  ELBDM_SCHEME == ELBDM_HYBRID  &&  FLU_GHOST_SIZE == PS1 )
   static const bool Enabled = ELBDM_EnvSwitch( "GAMER_FLUID_GPU", true );

   return (  Enabled  &&  OPT__GHOST_BLOCK >= 3  &&  lv > 0  &&  !amr->use_wave_flag[lv]  &&  OPT__ELBDM_KDK  &&
             GB_IsEnabled( lv, true )  );
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_FluidInput



bool ELBDM_GhostBlock_SendToGPU( const int lv, const double PrepTime, const bool UsePot )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
// allocate all other arrays required during this step in advance since it is not possible to go back afterwards
   if ( GB_SkipNow[lv]  ||  GB_SkipStale[lv] )
   {
      const size_t NReal = amr->NPatchComma[lv][1];
      const size_t NFar  = ( ELBDM_PotSync_IsCoarse( lv ) ) ? amr->num[lv-1] : 0;
      const size_t NMid  = ( ELBDM_PotSync_IsCoarse( lv )  &&  GB_UseDevSlot( lv ) ) ? amr->num[lv] : 0;

//    see CUFLU_ELBDM_GhostBlock_MidStore()
#     if ( ELBDM_SCHEME == ELBDM_HYBRID )
      const size_t MidSize = ( amr->use_wave_flag[lv] ) ? GB_PACKED_SIZE : CUBE(PS1);
#     else
      const size_t MidSize = GB_PACKED_SIZE;
#     endif

      CUAPI_GhostBlock_SetLevel( lv );

      if (  !CUAPI_GhostBlock_Allocate( GB_AVERAGE, NReal*2*CUBE(PS1/2)*sizeof(real) )  ||
            !CUAPI_GhostBlock_Allocate( GB_LIST,    NReal*10*sizeof(int)             )  ||
            !CUAPI_GhostBlock_Allocate( GB_MAXPOT,  NReal*sizeof(real)               )  ||
            !CUAPI_GhostBlock_Allocate( GB_DELTA,   NFar*CUBE(PS1)*sizeof(real)      )  ||
            !CUAPI_GhostBlock_Allocate( GB_MIDPSI,  2*NMid*MidSize*sizeof(real)      )  ||
            !CUAPI_GhostBlock_Allocate( GB_OLDPOT,  NMid*CUBE(PS1)*sizeof(real)      )  ||
            !CUAPI_GhostBlock_Allocate( GB_NEWPOT,  NMid*CUBE(PS1)*sizeof(real)      )  )
      {
         ELBDM_GhostBlock_SyncHost( lv );
         GB_SkipNow[lv]  = false;
         GB_SkipDisabled = true;
      }
   }

   bool Success = GB_SendToGPU( lv, PrepTime, UsePot, NULL_REAL );

   if ( !Success )   GB_Mid[lv].NewOnGPU = false;

   if ( !Success  &&  lv > 0  &&  GB_Mid[lv-1].State == 1 )
      Aux_Error( ERROR_INFO, "not enough GPU memory (lv %d) --> set the environment variable GAMER_DEV_MID to 0 !!\n", lv );

   if ( !Success )   ELBDM_GhostBlock_CheckHost( lv, false );

   if ( !Success  &&  GB_SkipStale[lv] )
   {
      ELBDM_GhostBlock_SyncHost( lv );
      GB_SkipDisabled = true;
   }

// store the results of the wave solver on CPU if GPU cannot keep them
   if ( !Success  ||  !GhostBlock_StorePsi  ||  !GhostBlock_StoreDens )
   {
      GB_SkipNow[lv] = false;
      GB_SetKeepCache();
   }

   return Success;

#  else

   return false;

#  endif

} // FUNCTION : ELBDM_GhostBlock_SendToGPU



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_Restrict
// Description :  Restrict all patch groups on the target level to their father patches on GPU
//
// Note        :  1. For OPT__GHOST_BLOCK = 3 and OPT__RESTRICT_GHOST = 2. See ELBDM_RestrictGhostZone()
//                2. ELBDM_GhostBlock_SetTable() must be invoked in advance
//                3. The wave function sent here will be reused by the next step on this level
//
// Parameter   :  lv       : Target level (sons)
//                PrepTime : Target time
//                UseDens  : Use the density stored in the patches instead of the square of the wave function
//                FaWave   : Whether the father level uses the wave scheme
//                Result   : Results [patch group][3][8^3]; see CUFLU_ELBDM_GhostBlock_Restrict()
//
// Return      :  false --> use CPU instead
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_Restrict( const int lv, const double PrepTime, const bool UseDens, const bool FaWave, const real *&Result )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( OPT__GHOST_BLOCK < 3 )   return false;

   const int    NPG       = GhostBlock[lv].NPG;
   const int    NReal     = amr->NPatchComma[lv][1];
   const size_t BlockSize = CUBE(PS1)*sizeof(real);

   if (  !CUAPI_GhostBlock_Allocate( GB_RESTRICT, (size_t)3*NPG*BlockSize )  )      return false;
   if (  !GB_SendToGPU( lv, PrepTime, false, NULL_REAL, true )  )                      return false;

   if (  OPT__ELBDM_KICK_CORR  &&  !ELBDM_REMOVE_MOTION_CM  &&
         CUAPI_GhostBlock_Allocate( GB_WAVEPSI, 2*(size_t)NReal*BlockSize )  )
   {
      GhostBlockPsi_t &W = GB_Psi[lv];

      CUAPI_GhostBlock_StorePsi( NReal );

      W.State = 3;
      W.N     = NReal;
      W.Hash  = GB_GetFlag( lv ).Hash;
      W.Cache = CUAPI_GhostBlock_CacheVersion();
      W.Time  = PrepTime;
   }

   CUAPI_GhostBlock_Restrict( NPG, GhostBlock[lv].NPatch, UseDens, FaWave );

   Result = (real*)CUAPI_GhostBlock_Host( GB_RESTRICT );

   return true;

#  else

   return false;

#  endif

} // FUNCTION : ELBDM_GhostBlock_Restrict



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_WaveError
// Description :  Predict the resolution error of the wave function in all patches with GPU
//
// Note        :  1. Invoked by ELBDM_WaveError_GPU()
//                2. Prepare the same blocks as ELBDM_GhostBlock_Restrict()
//
// Parameter   :  lv       : Target refinement level
//                PrepTime : Target physical time
//                NTap/Tap : Stencil
//                Buffer   : See ELBDM_WaveError_Sibling()
//                Result   : Results of all real patches (to be returned) --> see CUFLU_ELBDM_GhostBlock_WaveError()
//
// Return      :  true/false: success/must use CPU
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_WaveError( const int lv, const double PrepTime, const int NTap, const double Tap[], const int Buffer,
                                 const float (*&Result)[28] )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( OPT__GHOST_BLOCK < 3  ||  NTap > 9  ||  !ELBDM_GhostBlock_Enabled( lv ) )    return false;

   ELBDM_GhostBlock_Invalidate( lv );
   ELBDM_GhostBlock_SetTable( lv );

   const int    NPG       = GhostBlock[lv].NPG;
   const int    NReal     = amr->NPatchComma[lv][1];
   const size_t BlockSize = CUBE(PS1)*sizeof(real);

   if (  !CUAPI_GhostBlock_Allocate( GB_WAVEERR, (size_t)NReal*28*sizeof(float) )  )     return false;
   if (  !GB_SendToGPU( lv, PrepTime, false, NULL_REAL, true, true )  )                     return false;

// the wave function now includes all changes on CPU
   if (  OPT__ELBDM_KICK_CORR  &&  !ELBDM_REMOVE_MOTION_CM  &&
         CUAPI_GhostBlock_Allocate( GB_WAVEPSI, 2*(size_t)NReal*BlockSize )  )
   {
      GhostBlockPsi_t &W = GB_Psi[lv];

      CUAPI_GhostBlock_StorePsi( NReal );

      W.State = 3;
      W.N     = NReal;
      W.Hash  = GB_GetFlag( lv ).Hash;
      W.Cache = CUAPI_GhostBlock_CacheVersion();
      W.Time  = PrepTime;
   }

   CUAPI_GhostBlock_WaveError( NPG, NTap, Tap, Buffer );

   Result = (const float (*)[28])CUAPI_GhostBlock_Host( GB_WAVEERR );

   ELBDM_GhostBlock_Invalidate( lv );

   return true;
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_WaveError



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_OnGPU
// Description :  Check whether the data of the target level and time are available on GPU
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_OnGPU( const int lv, const double PrepTime )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   return ( GB_Dev.Ready  &&  GB_Dev.lv == lv  &&  GB_Dev.Time == PrepTime );
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_OnGPU



#endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )
