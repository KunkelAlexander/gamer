#include "GAMER.h"

#if ( MODEL == ELBDM  &&  defined GRAVITY )

#include "ELBDM_GhostBlock.h"

// Synchronize the levels below OPT__POT_SYNC_LV in the middle of their steps on GPU (single rank)


#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
GhostBlockMid_t GB_Mid[NLEVEL];



//-------------------------------------------------------------------------------------------------------
// Function    :  SendMidList
// Description :  Send the lists of patches to be interpolated in time
//
// Note        :  1. Wave function: coarse patches around the ghost blocks of the finer level
//                   Density      : all patches for which the density is required except for the refined patches
//                   Far          : linear interpolation of the density; only required if the parent level is also updated by GPU
//                   Refined      : replace the density by the average density of the finer level
//                2. Use one-sided derivatives if any sibling patch does not exist --> see Interpolate() in ELBDM_PotSync.cpp
//                3. Sibling patches that are not evolved: -1 --> see GB_GetHostPatch().Covered
//                   --> Only adjacent to refined patches. The affected cells are not required but must not affect the range of values in
//                       the patch, which determines the precision (see GB_IS_PACKED() in Macro.h)
//-------------------------------------------------------------------------------------------------------
static bool SendMidList( const int lv )
{

   GhostBlockMid_t        &M  = GB_Mid[lv];
   const GhostBlockSlot_t &SL = GB_Slot[lv+1];
   const int NReal            = amr->NPatchComma[lv][1];

   if ( M.Version == GB_GridVersion )  return true;

   std::vector<int> Target( SL.RealPID.begin(), SL.RealPID.begin()+SL.NSlotPsi ), Cov, Far;

   M.NPsi = Target.size();

   for (int PID=0; PID<NReal; PID++)
   {
      if      ( amr->patch[0][lv][PID]->son != -1 )   Cov   .push_back( PID );
      else if ( M.Type[PID] != 0 )                    Target.push_back( PID );
      else                                            Far   .push_back( PID );
   }

   M.NDens = Target.size() - M.NPsi;
   M.NFar  = Far.size();

   Target.insert( Target.end(), Far.begin(), Far.end() );
   M.NCov  = Cov.size();

   const size_t Size = ( Target.size()*8 + Cov.size()*17 )*sizeof(int);

   CUAPI_GhostBlock_SetLevel( lv );

   if (  !CUAPI_GhostBlock_Allocate( GB_MIDLIST, Size )  )  return false;

// the previous transfer may not be finished yet
   CUAPI_Synchronize();

   int (*h_List)[8] = (int (*)[8])CUAPI_GhostBlock_Host( GB_MIDLIST );
   int (*h_Cov )[17] = (int (*)[17])( h_List + Target.size() );
   bool Success     = true;

   const std::vector<char> *Covered = ( GB_SkipCoveredPatch( lv ) ) ? &GB_GetHostPatch( lv ).Covered : NULL;

#  pragma omp parallel for schedule( static ) reduction( &&:Success )
   for (int t=0; t<(int)Target.size(); t++)
   {
      const int PID = Target[t];
      bool AllSib   = true;

      for (int s=0; s<26; s++)   if ( amr->patch[0][lv][PID]->sibling[s] < 0 )  AllSib = false;

      h_List[t][0] = PID;
      h_List[t][7] = ( !ELBDM_GhostBlock_Enabled( lv )  ||  ( t >= M.NPsi  &&  M.Type[PID] != 1 )  ) ? 2 : ( AllSib ) ? 0 : 1;

      for (int s=0; s<6; s++)
      {
         h_List[t][1+s] = ( h_List[t][7] == 0 ) ? GB_FindReal( lv, amr->patch[0][lv][PID]->sibling[s] ) : -1;

         if ( h_List[t][7] == 0  &&  h_List[t][1+s] < 0 )   Success = false;

         else if ( h_List[t][7] == 0  &&  Covered != NULL  &&  (*Covered)[ h_List[t][1+s]/8 ] )   h_List[t][1+s] = -1;
      }
   }

// indices of the refined patches on the finer level in GB_WAVEDENS --> see ELBDM_GhostBlock_MidUpdate()
   const std::vector<char> &SonFlag = GB_GetFlag( lv+1 ).Son;
   std::vector<int> SonIdx( SonFlag.size(), -1 );
   int NIdx = 0;

   for (size_t PID=0; PID<SonFlag.size(); PID++)   if ( SonFlag[PID] )   SonIdx[PID] = NIdx ++;

#  pragma omp parallel for schedule( static )
   for (int t=0; t<(int)Cov.size(); t++)
   {
      h_Cov[t][0] = Cov[t];

      for (int LocalID=0; LocalID<8; LocalID++)
      {
         const int Pos    = TABLE_02( LocalID, 'x', 0, 1 ) + 2*TABLE_02( LocalID, 'y', 0, 1 ) + 4*TABLE_02( LocalID, 'z', 0, 1 );
         const int SonPID = amr->patch[0][lv][ Cov[t] ]->son + LocalID;

         h_Cov[t][1+Pos] = SonPID;
         h_Cov[t][9+Pos] = SonIdx[SonPID];
      }
   }

   if ( !Success )   return false;

   CUAPI_GhostBlock_Send( GB_MIDLIST, 0, Size );

   M.Version = GB_GridVersion;

   return true;

} // FUNCTION : SendMidList



// weights of the interpolation in time --> see ELBDM_HermiteInTime()
static void MidWeight( const int lv, real H[2], real DK[2] )
{

   const double h   = GB_Mid[lv].Weight;
   const double Kin = 0.5*ELBDM_ETA*GB_Mid[lv].dt/SQR( ELBDM_ETA*amr->dh[lv] );

   H [0] = (real)( 1.0 - h*h*( 3.0 - 2.0*h ) );
   H [1] = (real)(       h*h*( 3.0 - 2.0*h ) );
   DK[0] = (real)(  h*SQR( 1.0 - h )*Kin );
   DK[1] = (real)( -h*h*( 1.0 - h )*Kin );

} // FUNCTION : MidWeight



//-------------------------------------------------------------------------------------------------------
// Function    :  HasDensPsi / GB_HasWaveDens / GB_LoadWaveDens
// Description :  Whether the density of all real patches computed by the wave solver is on GPU / Copy it to GB_DENS
//
// Note        :  It is either stored in GB_WAVEDENS or the square of GB_WAVEPSI. The latter does not change until the restriction
//-------------------------------------------------------------------------------------------------------
static bool HasDensPsi( const int lv )
{

   const GhostBlockPsi_t &W = GB_Psi[lv];

   return (  ( W.State == 1 || W.State == 2 )  &&  W.N == amr->NPatchComma[lv][1]  &&  W.Cache == CUAPI_GhostBlock_CacheVersion()  );

} // FUNCTION : HasDensPsi



bool GB_HasWaveDens( const int lv )
{

   const GhostBlockSlot_t &SL = GB_Slot[lv];

   return (  SL.NWaveDens == amr->NPatchComma[lv][1]  &&  SL.DensCache == CUAPI_GhostBlock_CacheVersion()  &&
             ( !SL.DensFromPsi  ||  HasDensPsi( lv ) )  );

} // FUNCTION : GB_HasWaveDens



void GB_LoadWaveDens( const int lv )
{

   const int NReal = amr->NPatchComma[lv][1];

   if ( GB_Slot[lv].DensFromPsi )
   {
      if ( !HasDensPsi( lv ) )   Aux_Error( ERROR_INFO, "density on GPU has been lost (lv %d) !!\n", lv );

      CUAPI_GhostBlock_PsiToDens( NReal );
   }

   else
      CUAPI_GhostBlock_Copy( GB_DENS, GB_WAVEDENS, 0, 1, NReal, CUBE(PS1)*sizeof(real) );

} // FUNCTION : GB_LoadWaveDens



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_MidDens / GB_MidPsi
// Description :  Compute the density/wave function required by the Poisson solver/finer level at the target time
//
// Note        :  1. GB_MidDens() : results are stored in GB_DENS
//                               --> The density in the far patches is only set if Far is on or at the end of a step
//                2. GB_MidPsi()  : results are stored in GB_CRSPSI of the finer level and include the kick up to the target time
//                               --> The wave function at the beginning of the step already includes the first half-kick
//-------------------------------------------------------------------------------------------------------
void GB_MidDens( const int lv, const bool Far )
{

   GhostBlockMid_t &M = GB_Mid[lv];
   real H[2], DK[2];

// fluid level: the finer level is computed in the same array
   if ( !ELBDM_GhostBlock_Enabled( lv ) )
   {
      if ( M.DensTime != M.Time )
      {
         GB_MidDens( lv+1, true );

         CUAPI_GhostBlock_SetLevel( lv );

         if ( !SendMidList( lv ) )
            Aux_Error( ERROR_INFO, "not enough GPU memory (lv %d) --> set the environment variable GAMER_DEV_MID to 0 !!\n", lv );

         CUAPI_GhostBlock_MidFluid( M.NDens, lv, 8*M.NPsi, (real)M.Weight, false, GB_LVCORR, (real)0.0, (real)0.0 );
         CUAPI_GhostBlock_MidRestrict( M.NCov, lv, 8*( M.NPsi + M.NDens + M.NFar ), GB_MIDDENS, GB_DENS, false );

         M.DensTime = M.Time;
      }

      if ( M.Weight == 1.0 )
      CUAPI_GhostBlock_MidFluid( M.NFar, lv, 8*( M.NPsi + M.NDens ), (real)M.Weight, false, GB_LVCORR, (real)0.0, (real)0.0 );

      CUAPI_GhostBlock_SetLevel( lv );
      CUAPI_GhostBlock_Copy( GB_DENS, GB_MIDDENS, 0, 1, amr->NPatchComma[lv][1], CUBE(PS1)*sizeof(real) );

      return;
   }

   CUAPI_GhostBlock_SetLevel( lv );

   if ( !SendMidList( lv ) )
      Aux_Error( ERROR_INFO, "not enough GPU memory (lv %d) --> set the environment variable GAMER_DEV_MID to 0 !!\n", lv );

   MidWeight( lv, H, DK );

   if ( M.Weight == 1.0 )
      GB_LoadWaveDens( lv );
   else
      CUAPI_GhostBlock_MidWave( M.NDens + ( ( Far ) ? M.NFar : 0 ), lv, 8*M.NPsi, H, DK, (real)M.Weight, false, GB_LVCORR,
                                (real)0.0, (real)0.0 );

   CUAPI_GhostBlock_MidRestrict( M.NCov, lv, 8*( M.NPsi + M.NDens + M.NFar ), GB_DENS, GB_WAVEDENS, M.SonPsi );

} // FUNCTION : GB_MidDens



bool GB_MidPsi( const int lv, const double Time )
{

   const GhostBlockMid_t &M  = GB_Mid[lv];
   GhostBlockSlot_t      &SL = GB_Slot[lv+1];
   const int PotSg           = amr->PotSg[lv];
   const int SlotP           = GB_FindPotSg( lv, PotSg, 1 );
   const int SlotC           = GB_FindPotSg( lv, PotSg, 2 );
   real H[2], DK[2];

// the density on fluid levels is computed together with the wave function
   const bool Success = (  Time == M.Time  &&  SlotP >= 0  &&  SlotC >= 0  &&
                           ( ELBDM_GhostBlock_Enabled( lv ) || M.Weight == 0.0 || M.DensTime == Time )  &&
                           GB_PrepareSlot( lv+1 )  &&  SendMidList( lv )  );

   if ( Success )
   {
      const real EtaDt = (real)( ELBDM_ETA*( M.Weight - 0.5 )*M.dt );
      const real C     = (real)ELBDM_KickCorr_GetCoeff( lv, PotSg );

      if ( ELBDM_GhostBlock_Enabled( lv ) )
      {
         MidWeight( lv, H, DK );

         CUAPI_GhostBlock_MidWave( M.NPsi, lv, 0, H, DK, (real)M.Weight, true, GB_LVPHI+SlotC, EtaDt, C );
      }

      else
         CUAPI_GhostBlock_MidFluid( M.NPsi, lv, 0, (real)M.Weight, true, GB_LVPHI+SlotC, EtaDt, C );

      SL.PsiTime[0] = SL.PsiTime[1] = Time;
   }

   CUAPI_GhostBlock_SetLevel( lv+1 );

   return Success;

} // FUNCTION : GB_MidPsi
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_MidBegin / MidUpdate / MidState / MidEnd
// Description :  Synchronize the potential on a level below OPT__POT_SYNC_LV in the middle of its step entirely on GPU
//
// Note        :  1. See the note at the beginning of ELBDM_PotSync.cpp. The following operations are done by GPU instead of CPU:
//                   (a) interpolation of the wave function in time   (Interpolate())
//                   (b) density of the finer level                   (RestrictDensity())
//                   (c) Poisson equation in the active patches
//                   (d) potential in the estimated and far patches   (FillInactive() and UpdateFar())
//                   (e) wave function, potential, and density required by the finer level (see GB_UseDevCoarse())
//                   --> CPU only receives the average density required by the parent level
//                2. MidBegin()  : invoked at the beginning of a step after the wave solver
//                   MidUpdate() : set the target time; invoked after the wave solver on the finer level
//                   MidState()  : 0/1/2 --> not used/in the middle of a step/completed
//                3. Only for a single rank and the wave level right below OPT__POT_SYNC_LV and the fluid level below it, which are the
//                   most expensive ones
//                   --> Fluid level: density and phase at the beginning and end of the step are sent once per step
//                4. The data on CPU do not correspond to the current time in the middle of a step
//                   --> See ELBDM_PotSync_FillHost() for the wave function required by the refinement criteria of the finer level
//                5. Environment variable GAMER_DEV_MID=0 disables it (for tests)
//
// Parameter   :  lv     : Target refinement level
//                dt     : Time-step
//                Type   : 0/1/2 --> far patches/Hermite interpolation/linear interpolation of the density
//                Weight : Target time normalized to 0/1 at the beginning/end of the step
//                Time   : Target physical time
//
// Return      :  MidBegin() : true/false --> success/must use CPU
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_MidBegin( const int lv, const double dt, const std::vector<char> &Type )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   GhostBlockMid_t       &M         = GB_Mid[lv];
   const GhostBlockPsi_t &W         = GB_Psi[lv];
   const int              NReal     = amr->NPatchComma[lv][1];
   const size_t           BlockSize = CUBE(PS1)*sizeof(real);

   M.State    = 0;
   M.DensTime = NULL_REAL;

   if ( !GB_UseDevSlot( lv )  ||  NReal == 0 )   return false;

   const bool Wave = ELBDM_GhostBlock_Enabled( lv );

// data of the wave solver
   if (  Wave  &&  ( !GB_Dev.Ready  ||  !GB_Dev.PotReady  ||  GB_Dev.PoiOnly  ||  GB_Dev.lv != lv  ||  W.State != 1  ||  W.N != NReal  ||
        W.Cache != CUAPI_GhostBlock_CacheVersion()  ||  !GB_HasWaveDens( lv ) )  )  return false;

   if ( !Wave )   ELBDM_GhostBlock_SetTable( lv );

   const int NPatch = GhostBlock[lv].NPatch;

   CUAPI_GhostBlock_SetLevel( lv );

// allocate all arrays in advance since it is not possible to go back afterwards
   if (  !CUAPI_GhostBlock_Allocate( GB_MIDPSI,  (size_t)2*NReal*( ( Wave ) ? GB_PACKED_SIZE : CUBE(PS1) )*sizeof(real) )  ||
         ( !Wave  &&  !CUAPI_GhostBlock_Allocate( GB_WAVEPSI, 2*NReal*BlockSize ) )  ||
         ( !Wave  &&  !CUAPI_GhostBlock_Allocate( GB_MIDDENS, NReal*BlockSize ) )  ||
         !CUAPI_GhostBlock_Allocate( GB_AVERAGE, (size_t)NReal*2*CUBE(PS1/2)*sizeof(real) )  ||
         !CUAPI_GhostBlock_Allocate( GB_LIST,    (size_t)NReal*10*sizeof(int) )  ||
         !CUAPI_GhostBlock_Allocate( GB_DELTA,   amr->num[lv-1]*BlockSize )  ||
         !CUAPI_GhostBlock_Allocate( GB_OLDPOT,  NPatch*BlockSize )  ||
         !CUAPI_GhostBlock_Allocate( GB_NEWPOT,  NPatch*BlockSize )  )    return false;

// potential at the beginning of the step
   if (  !ELBDM_GhostBlock_PrepareFar( lv )  ||  GB_LoadPot( lv, amr->PotSg[lv], 2 ) < 0  )    return false;

   if (  NPatch > NReal  &&  !GB_FillBuffer( lv, GB_LVPHI, 0, 1, 1 )  )    return false;

   M.Type = Type;

   if (  !GB_PrepareSlot( lv+1 )  ||  !SendMidList( lv )  )    return false;

   CUAPI_GhostBlock_SetLevel( lv );

// parent-level potential at the beginning of the step --> see ELBDM_GhostBlock_MidAddParent()
   int Loc[2];

   GB_SetSlot( lv );

   for (int t=0; t<2; t++)    GB_Dev.CrsPotSg[t] = amr->PotSg[lv-1];

   if (  !CUAPI_GhostBlock_Allocate( GB_CRSPOT, 2*GB_Slot[lv].NSlot*BlockSize )  ||
         !CUAPI_GhostBlock_Allocate( GB_FARPHI, (size_t)GB_Slot[lv].NSlot*GB_PACKED_SIZE*sizeof(real) )  ||
         !GB_LoadCoarse( lv, 1, Loc )  )    return false;

   CUAPI_GhostBlock_Copy( GB_FARPHI, GB_CRSPHI+Loc[0], 0, 1, GB_Slot[lv].NSlot, BlockSize );
   CUAPI_Synchronize();

   if ( Wave )
   CUAPI_GhostBlock_MidStore( NReal, lv, (real)( ELBDM_ETA*0.5*dt ), false );

// fluid level: density and phase are sent by CPU
#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   else
   {
      const int  FluSg = amr->FluSg[lv];
      const int  PotSg = amr->PotSg[lv];
      const real EtaDt = (real)( ELBDM_ETA*0.5*dt );

//    not required if the fluid solver has adopted the data on GPU
      const bool OldOnGPU = ( GB_Dev.Ready  &&  GB_Dev.PotReady  &&  !GB_Dev.PoiOnly  &&  GB_Dev.lv == lv );
      const bool NewOnGPU = ( OldOnGPU  &&  M.NewOnGPU );

      M.NewOnGPU = false;

      if ( OldOnGPU )   CUAPI_GhostBlock_MidStore( NReal, lv, EtaDt, true );

      if ( !NewOnGPU )
      GB_PackAndSend( GB_WAVEPSI, 2*BlockSize, 0, NReal, [&]( const int PID, real *Data )
         {
            memcpy( Data, amr->patch[FluSg][lv][PID]->fluid[DENS], 2*BlockSize );    // assuming PHAS = DENS + 1
         } );

      if ( !OldOnGPU )
      GB_PackAndSend( GB_MIDPSI, 2*BlockSize, 0, NReal, [&]( const int PID, real *Data )
         {
            real       *Phase = Data + CUBE(PS1);
            const real *Pot   = amr->patch[PotSg][lv][PID]->pot[0][0];

            memcpy( Data, amr->patch[1-FluSg][lv][PID]->fluid[DENS], 2*BlockSize );

            for (int t=0; t<CUBE(PS1); t++)  Phase[t] -= EtaDt*Pot[t];
         } );
   }
#  endif

   for (int t=0; t<2; t++)    GB_Slot[lv+1].PsiTime[t] = GB_Slot[lv+1].DensTime[t] = NULL_REAL;

   M.State  = 1;
   M.dt     = dt;
   M.Weight = 0.0;
   M.Time   = ( Wave ) ? GB_Dev.Time : amr->FluSgTime[lv][ 1-amr->FluSg[lv] ];

   return true;
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_MidBegin



void ELBDM_GhostBlock_MidUpdate( const int lv, const double Weight, const double Time )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   GhostBlockMid_t &M = GB_Mid[lv];
   const int SonLv    = lv + 1;
   const int NSon     = amr->NPatchComma[SonLv][1];
   const int SonSg    = amr->FluSg[SonLv];

   M.Weight = Weight;
   M.Time   = Time;

// the finer level is also updated by this routine
   if ( GB_Mid[SonLv].State == 1 )  return;

   CUAPI_GhostBlock_SetLevel( SonLv );

// density of the finer level: already on GPU except for the refined patches (see ELBDM_CoveredDensity())
// --> only store the density of these patches if the density of the others can be computed from the wave function
   const size_t BlockSize = CUBE(PS1)*sizeof(real);
   const bool OnGPU       = GB_HasWaveDens( SonLv );
   const std::vector<char> &Son = GB_GetFlag( SonLv ).Son;
   std::vector<int> List;

   M.SonPsi = ( OnGPU  &&  GB_Slot[SonLv].DensFromPsi );

   for (int PID=0; PID<NSon; PID++)    if ( !OnGPU  ||  Son[PID] )   List.push_back( PID );

   if ( M.SonPsi  &&  GB_SkipNow[SonLv]  &&  GB_GetFlag( SonLv ).FixUp )
   {
      GB_StoreCoveredDens( SonLv );

      CUAPI_GhostBlock_SetLevel( lv );
      return;
   }

   const auto Pack = [&]( const int PID, real *Data )
   {
      memcpy( Data, amr->patch[SonSg][SonLv][PID]->fluid[DENS], BlockSize );
   };

   if (  !CUAPI_GhostBlock_Allocate( GB_WAVEDENS, ( ( M.SonPsi ) ? List.size() : (size_t)NSon )*BlockSize )  ||
         ( !M.SonPsi  &&  !GB_SendBlock( GB_WAVEDENS, List, 0, 1, 1, Pack ) )  )
      Aux_Error( ERROR_INFO, "not enough GPU memory (lv %d) --> set the environment variable GAMER_DEV_MID to 0 !!\n", SonLv );

   if ( M.SonPsi )
      GB_PackAndSend( GB_WAVEDENS, BlockSize, 0, List.size(), [&]( const int n, real *Data ) {  Pack( List[n], Data );  } );

   CUAPI_GhostBlock_SetLevel( lv );
#  endif

} // FUNCTION : ELBDM_GhostBlock_MidUpdate



int ELBDM_GhostBlock_MidState( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   return GB_Mid[lv].State;
#  else
   return 0;
#  endif

} // FUNCTION : ELBDM_GhostBlock_MidState



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_MidAddParent
// Description :  Add the change of the parent-level potential between two different times to the target patches
//
// Note        :  1. Same as UpdateFar() and FillInactive() in ELBDM_PotSync.cpp
//                2. The parent-level potential around all patches on this level has been collected by GB_LoadCoarse()
//
// Parameter   :  lv   : Target refinement level
//                List : Target patches
//                Far  : true  --> change since the beginning of the step; invoked before solving the potential at the end of the step
//                       false --> change since the previous solution   ; invoked after  solving the potential
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_MidAddParent( const int lv, const std::vector<int> &List, const bool Far )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   const GhostBlockSlot_t &SL = GB_Slot[lv];
   const int N                = List.size();

   CUAPI_GhostBlock_SetLevel( lv );

   if (  SL.CrsVersion != SL.SlotVersion  ||  !CUAPI_GhostBlock_Allocate( GB_LIST, (size_t)N*10*sizeof(int) )  )
      Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d) !!\n", lv );

// the previous transfer may not be finished yet
   CUAPI_Synchronize();

   GB_SetFarList( lv, List, SL.Slot );

   CUAPI_GhostBlock_Send( GB_LIST, 0, (size_t)N*10*sizeof(int) );
   CUAPI_GhostBlock_UpdateFar( N, GB_CRSPHI+SL.PhiLoc[1], ( Far ) ? GB_FARPHI : GB_CRSPHI+SL.PhiLoc[0] );
#  endif

} // FUNCTION : ELBDM_GhostBlock_MidAddParent



// whether the parent level is also updated by GPU in the middle of its step
bool ELBDM_GhostBlock_MidParent( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   return ( lv > 0  &&  GB_Mid[lv-1].State == 1 );
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_MidParent



void ELBDM_GhostBlock_MidEnd( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( GB_Mid[lv].State == 1 )   GB_Mid[lv].State = 2;
#  endif

} // FUNCTION : ELBDM_GhostBlock_MidEnd



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_MidAverage
// Description :  Density of the target patches at the target time averaged over 2^3 cells
//
// Return      :  Same format as ELBDM_GhostBlock_AverageDensity()
//-------------------------------------------------------------------------------------------------------
const real *ELBDM_GhostBlock_MidAverage( const int lv, const std::vector<int> &List )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   const int N = List.size();

   GB_MidDens( lv, false );

   if ( N > 0 )
   {
      memcpy( CUAPI_GhostBlock_Host( GB_LIST ), &List[0], N*sizeof(int) );
      CUAPI_GhostBlock_Send( GB_LIST, 0, N*sizeof(int) );
   }

   CUAPI_GhostBlock_AverageDens( N );

   return (const real *)CUAPI_GhostBlock_Host( GB_AVERAGE );
#  else
   return NULL;
#  endif

} // FUNCTION : ELBDM_GhostBlock_MidAverage



#endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )
