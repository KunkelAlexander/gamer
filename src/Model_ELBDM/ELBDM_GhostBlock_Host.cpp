#include "GAMER.h"

#if ( MODEL == ELBDM  &&  defined GRAVITY )

#include "ELBDM_GhostBlock.h"

// Decide which patches are copied from GPU to CPU after each step, and restore the others when they are required (single rank)


#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
bool GB_SkipNow  [NLEVEL] = { false };
bool GB_SkipStale[NLEVEL] = { false };
bool GB_SkipDisabled      = false;

static HostPatch_t HostPatch[NLEVEL];
static int         NPlane[2] = { -1, -1 };    // number of flux planes in the two batches (see ELBDM_GhostBlock_SetOutput())



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_GetHostPatch
// Description :  Find the patches whose data are required by CPU in the middle of a series of steps
//
// Note        :  1. All other patches are only updated on GPU (see ELBDM_GhostBlock_BeginStep()). CPU requires the patches
//                   (a) refined or next to refined patches, which provide the boundary conditions of the finer level and
//                       are changed by the fix-up operations
//                   (b) next to a patch group that includes (a), for which ELBDM_PotSync_Solve() solves or estimates the potential in
//                       the middle of a step (levels below OPT__POT_SYNC_LV only)
//                       --> not required if this is done by GPU too (see ELBDM_GhostBlock_MidBegin())
//                   (c) copied to the buffer patches at the periodic boundaries
//                   --> Only (c) if GPU also takes part in the fix-up operations. The refined patches are then only stored on CPU after
//                       the restriction --> see GB_UseFixUpGPU()
//                2. Always check entire patch groups
//                3. Fixed as long as no patches change --> the data in all patches must be stored on CPU before that
//-------------------------------------------------------------------------------------------------------
const HostPatch_t &GB_GetHostPatch( const int lv )
{

   HostPatch_t &H  = HostPatch[lv];
   const int NReal = amr->NPatchComma[lv][1];

   if ( H.Version == GB_GridVersion  &&  H.N == NReal )  return H;

   H.Need   .assign( NReal,   0 );
   H.Flux   .assign( NReal/8, 0 );
   H.Covered.assign( NReal/8, 0 );
   H.Range  .clear();
   H.Other  .clear();

   std::vector<char> &Need = H.Need;

// the finer level only relies on the data on GPU --> only the patches changed by the fix-up operations are required
   const bool SlotOnGPU = GB_UseDevSlot( lv );
   const bool FixUpGPU  = GB_GetFlag( lv ).FixUp;

// different threads only write the same value
#  pragma omp parallel for schedule( static )
   for (int PID=0; PID<NReal; PID++)
   {
      const patch_t *Patch = amr->patch[0][lv][PID];

      for (int s=0; s<6; s++)
      {
         if ( Patch->flux[s] != NULL  &&  !FixUpGPU )
#        pragma omp atomic write
         Need[PID] = 1;

         if ( Patch->sibling[s] < 0 )
#        pragma omp atomic write
         H.Flux[PID/8] = 1;
      }

      if ( Patch->son == -1  ||  FixUpGPU )    continue;

#     pragma omp atomic write
      Need[PID] = 1;

      if ( SlotOnGPU )  continue;

      for (int s=0; s<26; s++)
         if ( Patch->sibling[s] >= 0  &&  Patch->sibling[s] < NReal )
#           pragma omp atomic write
            Need[ Patch->sibling[s] ] = 1;
   }

#  ifdef LOAD_BALANCE
   for (int r=0; r<MPI_NRank; r++)
   {
      for (int t=0; t<amr->LB->SendH_NList[lv][r]; t++)  Need[ amr->LB->SendH_IDList[lv][r][t] ] = 1;
      for (int t=0; t<amr->LB->SendG_NList[lv][r]; t++)  Need[ amr->LB->SendG_IDList[lv][r][t] ] = 1;
   }
#  endif

   for (int Iter=0; Iter<2; Iter++)
   {
#     pragma omp parallel for schedule( static )
      for (int PID0=0; PID0<NReal; PID0+=8)
      {
         char Any = 0;
         for (int PID=PID0; PID<PID0+8; PID++)  Any |= Need[PID];
         for (int PID=PID0; PID<PID0+8; PID++)  Need[PID] = Any;
      }

      if ( Iter == 1  ||  !ELBDM_PotSync_IsCoarse( lv )  ||  SlotOnGPU )   break;

      const std::vector<char> Active = Need;

#     pragma omp parallel for schedule( static )
      for (int PID=0; PID<NReal; PID++)
      {
         if ( !Active[PID] )  continue;

         for (int s=0; s<26; s++)
         {
            const int SibPID = amr->patch[0][lv][PID]->sibling[s];

            if ( SibPID >= 0  &&  SibPID < NReal )
#              pragma omp atomic write
               Need[SibPID] = 1;
         }
      }
   }

// flux planes --> same as StoreFlux() and CorrectFlux() in Flu_Close.cpp
   H.Plane.assign( NReal/8, 0 );

#  pragma omp parallel for schedule( static )
   for (int PID0=0; PID0<NReal; PID0+=8)
   {
      const int Mapping  [6] = { 0, 2, 3, 5, 6, 8 };
      const int MirrorSib[6] = { 1, 0, 3, 2, 5, 4 };
      const int FaPID        = amr->patch[0][lv][PID0]->father;
      int Mask = 0;

      for (int LocalID=0; LocalID<8; LocalID++)
      for (int s=0; s<6; s++)
         if ( amr->patch[0][lv][ PID0+LocalID ]->flux[s] != NULL )   Mask |= 1<<( TABLE_02( LocalID, 'x'+s/2, s/2, s/2+1 ) + s );

      if ( lv > 0 )
      for (int s=0; s<6; s++)
      {
         const int FaSibPID = amr->patch[0][lv-1][FaPID]->sibling[s];

         if ( FaSibPID >= 0  &&  amr->patch[0][lv-1][FaSibPID]->flux[ MirrorSib[s] ] != NULL )   Mask |= 1<<Mapping[s];
      }

      H.Plane[PID0/8] = Mask;
   }

// patch groups completely covered by the finer level, including all sibling patches
#  pragma omp parallel for schedule( static )
   for (int PID0=0; PID0<NReal; PID0+=8)
   {
      bool Covered = true;

      for (int PID=PID0; PID<PID0+8 && Covered; PID++)
      {
         if ( amr->patch[0][lv][PID]->son == -1 )  Covered = false;

         for (int s=0; s<26 && Covered; s++)
         {
            const int SibPID = amr->patch[0][lv][PID]->sibling[s];

            if ( SibPID < 0  ||  SibPID >= NReal  ||  amr->patch[0][lv][SibPID]->son == -1 )    Covered = false;
         }
      }

      H.Covered[PID0/8] = Covered;
   }

   H.Unused.assign( NReal, 0 );

#  pragma omp parallel for schedule( static )
   for (int PID=0; PID<NReal; PID++)
   {
      bool Unused = H.Covered[PID/8];

      for (int s=0; s<26 && Unused; s++)  Unused = H.Covered[ amr->patch[0][lv][PID]->sibling[s]/8 ];

      H.Unused[PID] = Unused;
   }

   for (int PID0=0; PID0<NReal; PID0+=8)
   {
      std::vector< std::pair<int,int> > &L = ( Need[PID0] ) ? H.Range : H.Other;

      GB_AddRange( L, PID0, PID0+8, ( Need[PID0] ) ? 32 : 0 );
   }

   H.List.clear();

   for (int PID=0; PID<amr->num[lv]; PID++)  if ( PID >= NReal  ||  Need[PID] )   H.List.push_back( PID );

   H.Version = GB_GridVersion;
   H.N       = NReal;

   return H;

} // FUNCTION : GB_GetHostPatch



// do not release the GPU memory storing the only copy of any data
void GB_SetKeepCache()
{

   GhostBlock_KeepCache = false;

   for (int lv=0; lv<NLEVEL; lv++)  GhostBlock_KeepCache |= ( GB_SkipNow[lv]  ||  GB_SkipStale[lv] );

} // FUNCTION : GB_SetKeepCache



// whether to skip the patches completely covered by the finer level (see ELBDM_GhostBlock_GetFluidList())
bool GB_SkipCoveredPatch( const int lv )
{

   static const bool Enabled = ELBDM_EnvSwitch( "GAMER_SKIP_COVERED", true );

   return ( Enabled  &&  ELBDM_PotSync_IsCoarse( lv )  &&  ELBDM_GhostBlock_Enabled( lv )  &&  OPT__FIXUP_RESTRICT  &&
            OPT__RESTRICT_GHOST == 2 );

} // FUNCTION : GB_SkipCoveredPatch



//-------------------------------------------------------------------------------------------------------
// Function    :  RestoreHost
// Description :  Copy the data only stored on GPU back to CPU
//
// Parameter   :  lv       : Target refinement level
//                Psi      : Whether the wave function is out of date on CPU
//                PotSgNew : Sandglass of the potential being solved (-1 --> none)
//                NoOldPhi : Phi at the previous time is not available but also not required anymore
//-------------------------------------------------------------------------------------------------------
static void RestoreHost( const int lv, const bool Psi, const int PotSgNew, const bool NoOldPhi )
{

   const GhostBlockPsi_t   &W     = GB_Psi[lv];
   const std::vector< std::pair<int,int> > &Range = GB_GetHostPatch( lv ).Other;
   const int  FluSg = amr->FluSg[lv];
   const bool Kick  = ( Psi  &&  W.State == 2 );
   std::vector<int> List;

// Phi on CPU has been freed after changing patches (see ELBDM_GhostBlock_RegridUpdate())
   if ( GB_SkipStale[lv] )    ELBDM_KickCorr_EnsurePhi( lv, amr->PotSg[lv] );

   for (size_t t=0; t<Range.size(); t++)
   for (int PID=Range[t].first; PID<Range[t].second; PID++)    List.push_back( PID );

   CUAPI_GhostBlock_SetLevel( lv );


// 1. potential
   for (int Sg=0; Sg<2; Sg++)
   {
      for (int Mode=1; Mode<=2; Mode++)
      {
         if (  ( Mode == 1  &&  Sg != PotSgNew  &&  NoOldPhi )  ||  ELBDM_KickCorr_HostValid( lv, Sg, Mode )  )  continue;

         real *Host = const_cast<real*>( ELBDM_KickCorr_GetArray( lv, Sg, Mode ) );

//       the older potential may not be available anymore, but it will not be used either
         const bool Required = ( PotSgNew >= 0 ) ? ( Sg != PotSgNew ) : ( Sg == amr->PotSg[lv] );

         if (  Host != NULL  &&
               !ELBDM_GhostBlock_Download( lv, Mode, ELBDM_KickCorr_GetRealEpoch( lv, Sg, Mode ), Host )  &&  Required  )
            Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d, Sg %d, Mode %d) !!\n", lv, Sg, Mode );
      }

//    pot[] at the new time will be set by ELBDM_KickCorr_Solve()
      const real *Phi = ELBDM_KickCorr_GetArray( lv, Sg, 1 );
      const real *Cor = ELBDM_KickCorr_GetArray( lv, Sg, 2 );

      if ( Sg == PotSgNew  ||  !GB_SkipStale[lv]  ||  NoOldPhi  ||  Phi == NULL  ||  Cor == NULL )  continue;

      const real C = (real)ELBDM_KickCorr_GetCoeff( lv, Sg );

#     pragma omp parallel for schedule( static )
      for (size_t n=0; n<List.size(); n++)
      {
         const int PID = List[n];
         real     *Pot = amr->patch[Sg][lv][PID]->pot[0][0];

         for (int t=0; t<CUBE(PS1); t++)
            Pot[t] = Phi[ (size_t)PID*CUBE(PS1) + t ] - C*Cor[ (size_t)PID*CUBE(PS1) + t ];
      }
   }


// 2. wave function and density
   if ( Psi )
   {
      real (*Buf)[2][ CUBE(PS1) ] = new real [ MAX( amr->NPatchComma[lv][1], 1 ) ][2][ CUBE(PS1) ];

      CUAPI_GhostBlock_Receive( GB_WAVEPSI, amr->NPatchComma[lv][1]*sizeof(Buf[0]), Buf );

//    the second half-kick is only applied by GPU at the beginning of the next step
      const real *Phi   = ( Kick ) ? ELBDM_KickCorr_GetArray( lv, amr->PotSg[lv], 1 ) : NULL;
      const real *Cor   = ( Kick ) ? ELBDM_KickCorr_GetArray( lv, amr->PotSg[lv], 2 ) : NULL;
      const real  EtaDt = (real)( ELBDM_ETA*W.KickDt );
      const real  C     = (real)W.KickC;

      if (  Kick  &&  ( Phi == NULL || Cor == NULL )  )
         Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d) !!\n", lv );

//    refined patches: already updated by the restriction, or also correct the density (see ELBDM_CoveredDensity())
      const GhostBlockFlag_t &F = GB_GetFlag( lv );

#     pragma omp parallel for schedule( static )
      for (size_t n=0; n<List.size(); n++)
      {
         const int PID = List[n];
         real *Fluid[3], Diff[ CUBE(PS1) ] = { (real)0.0 };
         const bool Refined = ( F.FixUp  &&  F.Son[PID] );

         if ( Refined  &&  W.SonOnHost )  continue;
         if ( Refined )                   GB_CoveredDiff( lv, PID, Diff );

         for (int v=0; v<3; v++)    Fluid[v] = amr->patch[FluSg][lv][PID]->fluid[v][0][0];

         for (int t=0; t<CUBE(PS1); t++)
         {
            real Re = Buf[PID][0][t];
            real Im = Buf[PID][1][t];

            Fluid[DENS][t] = SQR( Re ) + SQR( Im );

            if ( Refined )
            Fluid[DENS][t] = MAX( Fluid[DENS][t] + Diff[t], (real)0.1*Fluid[DENS][t] );

            if ( Kick )
            {
               const real Phase = EtaDt*( Phi[ (size_t)PID*CUBE(PS1) + t ] - C*Cor[ (size_t)PID*CUBE(PS1) + t ] );
               const real Cos   = COS( Phase );
               const real Sin   = SIN( Phase );
               const real R     = Re;

               Re = Cos*R  + Sin*Im;
               Im = Cos*Im - Sin*R;
            }

            Fluid[REAL][t] = Re;
            Fluid[IMAG][t] = Im;
         }
      }

      delete [] Buf;
   }

   ELBDM_KickCorr_SetHostValid( lv );

} // FUNCTION : RestoreHost
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_BeginStep / EndStep / SkipHost / HostStale
// Description :  Keep the results of a step on GPU except for the patches required by CPU
//
// Note        :  1. CPU requires the data in all patches only for the output and some auxiliary functions
//                   --> Otherwise the wave function, density, and potential of most patches never leave GPU
//                       --> See GB_GetHostPatch() for the patches always stored on CPU
//                       --> The kicks and time-step are computed on GPU too
//                2. Only for a single MPI rank since the buffer patches are sent by CPU
//                3. SkipHost()  : the results of the current step are not stored on CPU
//                   HostStale() : the results of the previous step have not been stored on CPU
//                4. A step on a level below OPT__POT_SYNC_LV is only completed after ELBDM_PotSync_Solve() has solved the potential
//                   --> EndStep() is invoked by ELBDM_PotSync_Solve()
//                5. Environment variable GAMER_SKIP_HOST=0 disables it (for tests); 1 --> only levels without any finer level
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_BeginStep( const int lv, const double TimeNew )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   static const int Option = ( getenv( "GAMER_SKIP_HOST" ) == NULL ) ? 2 : atoi( getenv( "GAMER_SKIP_HOST" ) );

// end of a base-level step: data are only copied to CPU when required (see ELBDM_GhostBlock_SyncAll())
   static const bool KeepAtRoot = ELBDM_EnvSwitch( "GAMER_ROOT_GPU", true );

   GB_SkipNow[lv] = false;
   GB_SetKeepCache();

// not enough GPU memory --> store all data on CPU from now on
//    --> must be done at the beginning of a base-level step since it is not always possible in the middle of a step
   if ( lv == 0  &&  !GB_SkipDisabled  &&  MPI_NRank == 1  &&  OPT__GHOST_BLOCK >= 3  &&  CUAPI_GhostBlock_LowMemory() )
   {
      Aux_Message( stderr, "WARNING : GPU memory is almost full (step %ld) --> also store all data on CPU from now on (slower) !!\n",
                   Step );

      ELBDM_GhostBlock_SyncAll();

      GB_SkipDisabled = true;

      CUAPI_GhostBlock_FreeMemory();
   }

   if ( Option == 0  ||  GB_SkipDisabled  ||  lv == 0  ||  MPI_NRank != 1  ||  OPT__GHOST_BLOCK < 3  ||  !OPT__ELBDM_KICK_CORR  ||
        !OPT__ELBDM_KDK  ||  !OPT__SELF_GRAVITY  ||  !ELBDM_GhostBlock_Enabled( lv )  ||  ELBDM_REMOVE_MOTION_CM  ||  OPT__RESET_FLUID  ||
        ELBDM_POT_OFFSET != 0.0  ||  OPT__EXT_POT  ||  Poi_UserWorkBeforePoisson_Ptr != NULL  ||  CUAPI_GhostBlock_CacheVersion() != 0  ||
        Mis_UserWorkBeforeNextLevel_Ptr != NULL  ||  Mis_UserWorkBeforeNextSubstep_Ptr != NULL )   return;

   const bool HasSon = ( lv != TOP_LEVEL  &&  NPatchTotal[lv+1] > 0 );

   if ( Option == 1  &&  HasSon )   return;

// levels below OPT__POT_SYNC_LV: the potential must be known only around the refined patches in the middle of a step
   if (  ELBDM_PotSync_IsCoarse( lv )  &&  !( OPT__POT_SYNC_SKIP && POT_NEIGHBOR_ITER == 0 )  )  return;

// create or remove finer patches after this step
// --> only store the patches required by CPU if possible (see ELBDM_GhostBlock_RegridBegin())
   if ( lv != TOP_LEVEL  &&  lv < MAX_LEVEL  &&  ( AdvanceCounter[lv] + 1 ) % REGRID_COUNT == 0  &&  !GB_RegridOnGPU( lv ) )  return;

// synchronized with the parent levels after this step
   for (int l=lv-1; l>=0; l--)
   {
      if ( TimeNew < Time[l]  &&  !Mis_CompareRealValue( TimeNew, Time[l], NULL, false )  )    break;

//    patches change or the data for correcting the parent level are not computed by GPU
//    --> AdvanceCounter[] has already been updated on all parent levels
      if (  ( l == 0  &&  !KeepAtRoot )  ||  ( AdvanceCounter[l] % REGRID_COUNT == 0  &&  !GB_RegridOnGPU( l ) )  ||
           !OPT__FIXUP_RESTRICT  ||  OPT__RESTRICT_GHOST != 2 )  return;
   }

// allocate the arrays for the data required by the finer level in advance
   if ( HasSon  &&  GB_UseDevSlot( lv )  &&  !GB_PrepareSlot( lv+1 ) )     return;

   GB_SkipNow[lv] = true;
   GB_SetKeepCache();
#  endif

} // FUNCTION : ELBDM_GhostBlock_BeginStep



void ELBDM_GhostBlock_EndStep( const int lv, const bool Final )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( !Final  &&  ELBDM_PotSync_IsCoarse( lv ) )    return;

   GB_SkipStale[lv] = GB_SkipNow[lv];
   GB_SkipNow  [lv] = false;
   GB_SetKeepCache();
#  endif

} // FUNCTION : ELBDM_GhostBlock_EndStep



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_SkipHost / ELBDM_GhostBlock_HostStale
// Description :  Whether the results of the current step are only stored in the patches required by CPU /
//                Whether the data on CPU are out of date in all other patches
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_SkipHost( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   return GB_SkipNow[lv];
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_SkipHost



bool ELBDM_GhostBlock_HostStale( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   return GB_SkipStale[lv];
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_HostStale



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_HostNeed
// Description :  Return whether each real patch is stored on CPU (NULL --> all patches)
//
// Parameter   :  lv   : Target refinement level
//                Step : 0/1/2 --> results of the current step/the previous step/any of both
//-------------------------------------------------------------------------------------------------------
const char *ELBDM_GhostBlock_HostNeed( const int lv, const int Step )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   const bool Skip = (  ( Step != 1  &&  GB_SkipNow[lv] )  ||  ( Step != 0  &&  GB_SkipStale[lv] )  );

   return ( Skip  &&  amr->NPatchComma[lv][1] > 0 ) ? &GB_GetHostPatch( lv ).Need[0] : NULL;
#  else
   return NULL;
#  endif

} // FUNCTION : ELBDM_GhostBlock_HostNeed



// same as ELBDM_GhostBlock_HostNeed() but return the indices of these patches and all buffer patches (NULL --> all patches)
// --> checking all patches takes longer than the calculation itself if most data are only stored on GPU
const std::vector<int> *ELBDM_GhostBlock_HostList( const int lv, const int Step )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   return ( ELBDM_GhostBlock_HostNeed( lv, Step ) != NULL ) ? &GB_GetHostPatch( lv ).List : NULL;
#  else
   return NULL;
#  endif

} // FUNCTION : ELBDM_GhostBlock_HostList



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_GetFluidList / SetOutput
// Description :  Set the patch groups to be evolved by the fluid solver and the results to be sent back to CPU
//
// Note        :  1. Levels below OPT__POT_SYNC_LV: patch groups covered by the finer level together with all their siblings do not
//                   have to be evolved since (a) the restriction overwrites their wave function, (b) the Poisson solver uses the
//                   density of the finer level, and (c) the ghost zones of the finer level are at least one patch away
//                   --> Their potential still provides the boundary conditions of all patches on the finer level
//                   --> Not on level OPT__POT_SYNC_LV, on which their density is predicted by the wave solver
//                   --> Not on fluid levels, on which the restricted phase follows the evolved phase (see ELBDM_MatchPhase())
//                2. Sort the patch groups so that the ones required by CPU are stored continuously in each batch
//
// Return      :  GetFluidList() : number of patch groups
//-------------------------------------------------------------------------------------------------------
int ELBDM_GhostBlock_GetFluidList( const int lv, int *PID0_List )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   const int  NPG         = amr->NPatchComma[lv][1]/8;
   const bool SkipCovered = GB_SkipCoveredPatch( lv );

   if ( NPG == 0  ||  ( !SkipCovered && !GB_SkipNow[lv] ) )
   {
      for (int t=0; t<NPG; t++)  PID0_List[t] = 8*t;
      return NPG;
   }

   const HostPatch_t &H = GB_GetHostPatch( lv );
   int N = 0;

   for (int Type=0; Type<3; Type++)
   for (int t=0; t<NPG; t++)
   {
      const int Type_t = ( !GB_SkipNow[lv]  ||  H.Need[8*t] ) ? 0 : ( H.Flux[t] ) ? 1 : 2;

      if (  Type == Type_t  &&  !( SkipCovered && H.Covered[t] )  )  PID0_List[ N++ ] = 8*t;
   }

   return N;
#  else
   const int NPG = amr->NPatchComma[lv][1]/8;

   for (int t=0; t<NPG; t++)  PID0_List[t] = 8*t;

   return NPG;
#  endif

} // FUNCTION : ELBDM_GhostBlock_GetFluidList



void ELBDM_GhostBlock_SetOutput( const int lv, const int NPG, const int *PID0_List, const int ArrayID )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   GhostBlock_NPsiOut  = -1;
   GhostBlock_NFluxOut = -1;
   GhostBlock_NPlane   = -1;

   if ( OPT__GHOST_BLOCK < 3 )   return;

   const HostPatch_t &H = GB_GetHostPatch( lv );

// fluxes at the coarse-fine boundaries
   if ( OPT__FIXUP_FLUX )
   {
      int N = 0;
      for (int t=0; t<NPG; t++)
      for (int f=0; f<9; f++)    if ( H.Plane[ PID0_List[t]/8 ] & (1<<f) )   N ++;

      if (  CUAPI_GhostBlock_Allocate( GB_PLANE+ArrayID, (size_t)MAX( N, 1 )*NFLUX_TOTAL*SQR(PS2)*sizeof(real) )  &&
            CUAPI_GhostBlock_Allocate( GB_PLANEIDX+ArrayID, MAX( N, 1 )*sizeof(int) )  )
      {
         int *h_Idx = (int *)CUAPI_GhostBlock_Host( GB_PLANEIDX+ArrayID );

         N = 0;
         for (int t=0; t<NPG; t++)
         for (int f=0; f<9; f++)    if ( H.Plane[ PID0_List[t]/8 ] & (1<<f) )   h_Idx[ N ++ ] = 9*t + f;

         GhostBlock_NPlane = N;
      }
   }

   GhostBlock_PlaneArray = ArrayID;
   NPlane[ArrayID]       = GhostBlock_NPlane;

   if ( !GB_SkipNow[lv] )  return;

   GhostBlock_NPsiOut  = 0;
   GhostBlock_NFluxOut = 0;

   for (int t=0; t<NPG; t++)
   {
      const bool Need = H.Need[ PID0_List[t] ];

      if ( Need )                                  GhostBlock_NPsiOut  = t + 1;
      if ( Need  ||  H.Flux[ PID0_List[t]/8 ] )    GhostBlock_NFluxOut = t + 1;
   }
#  endif

} // FUNCTION : ELBDM_GhostBlock_SetOutput



// whether any flux of a patch group is required at the coarse-fine boundaries
bool ELBDM_GhostBlock_HasFlux( const int lv, const int PID0 )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   const HostPatch_t &H = HostPatch[lv];

   return ( H.Version != GB_GridVersion  ||  H.N != amr->NPatchComma[lv][1]  ||  H.Plane[PID0/8] != 0 );
#  else
   return true;
#  endif

} // FUNCTION : ELBDM_GhostBlock_HasFlux



// store the fluxes sent back from GPU in the array used by Flu_Close()
void ELBDM_GhostBlock_UnpackFlux( const int ArrayID, real h_Flux_Array[][9][NFLUX_TOTAL][ SQR(PS2) ] )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( NPlane[ArrayID] <= 0 )   return;

   const int *h_Idx = (int *)CUAPI_GhostBlock_Host( GB_PLANEIDX+ArrayID );
   const real (*h_Plane)[NFLUX_TOTAL][ SQR(PS2) ] = (const real (*)[NFLUX_TOTAL][ SQR(PS2) ])CUAPI_GhostBlock_Host( GB_PLANE+ArrayID );

#  pragma omp parallel for schedule( static )
   for (int t=0; t<NPlane[ArrayID]; t++)
      memcpy( h_Flux_Array[ h_Idx[t]/9 ][ h_Idx[t]%9 ], h_Plane[t], NFLUX_TOTAL*SQR(PS2)*sizeof(real) );
#  endif

} // FUNCTION : ELBDM_GhostBlock_UnpackFlux



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_CancelSkip
// Description :  Copy the results of the current step to CPU if the Poisson equation cannot be solved by GPU
//
// Note        :  1. See ELBDM_GhostBlock_BeginStep()
//                2. Invoked after the wave solver and before solving the potential in the sandglass PotSgNew
//                3. The potential in the previous step, which is the initial guess of the Poisson solver, is also restored
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_CancelSkip( const int lv, const int PotSgNew )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( !GB_SkipNow[lv]  &&  !GB_SkipStale[lv] )  return;

   RestoreHost( lv, GB_SkipNow[lv], PotSgNew, ELBDM_KickCorr_Mode == 2 );

   GB_SkipNow  [lv] = false;
   GB_SkipStale[lv] = false;
   GB_SetKeepCache();
#  endif

} // FUNCTION : ELBDM_GhostBlock_CancelSkip



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_SyncHost
// Description :  Copy the results of the previous step to CPU
//
// Note        :  Must be invoked between two steps on level "lv"
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_SyncHost( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( !GB_SkipStale[lv] )   return;

   RestoreHost( lv, true, -1, false );

   GB_SkipStale[lv] = false;
   GB_SetKeepCache();
#  endif

} // FUNCTION : ELBDM_GhostBlock_SyncHost



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_SyncAll
// Description :  Same as ELBDM_GhostBlock_SyncHost() but for all levels
//
// Note        :  Must be invoked by all routines outside EvolveLevel() that access the data in all patches
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_SyncAll()
{

   for (int lv=0; lv<NLEVEL; lv++)  ELBDM_GhostBlock_SyncHost( lv );

} // FUNCTION : ELBDM_GhostBlock_SyncAll



#endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )
