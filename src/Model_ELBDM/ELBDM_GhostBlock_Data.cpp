#include "GAMER.h"

#if ( MODEL == ELBDM  &&  defined GRAVITY )

#include "ELBDM_GhostBlock.h"

// Data of each level that stay on GPU between different solvers (OPT__GHOST_BLOCK = 3)
//    --> wave function and potential of all patches, and the data of the parent level around the patches of each level


#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
GhostBlockPsi_t  GB_Psi [NLEVEL];
GhostBlockPot_t  GB_Pot [NLEVEL];
GhostBlockSlot_t GB_Slot[NLEVEL];

static GhostBlockFlag_t GB_Flag[NLEVEL];



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_WarnMemory
// Description :  Print a warning message when there is not enough GPU memory for the first time
//-------------------------------------------------------------------------------------------------------
void GB_WarnMemory( const int lv, const int NBlock )
{

   static bool Done = false;

   if ( !Done )
      Aux_Message( stderr, "WARNING : not enough GPU memory for OPT__GHOST_BLOCK = %d (Rank %d, lv %d, %d blocks) --> use CPU instead !!\n",
                   OPT__GHOST_BLOCK, MPI_Rank, lv, NBlock );

   Done = true;

} // FUNCTION : GB_WarnMemory



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_GetFlag
// Description :  Labels and hash value of the positions of all real patches
//
// Note        :  CPU may change the refined patches and, unless GPU does the same (see GB_UseFixUpGPU()), the patches adjacent to them
//-------------------------------------------------------------------------------------------------------
const GhostBlockFlag_t &GB_GetFlag( const int lv )
{

   GhostBlockFlag_t &F = GB_Flag[lv];
   const int NReal     = amr->NPatchComma[lv][1];

   if ( F.Version == GB_GridVersion  &&  F.N == NReal )  return F;

   F.FixUp = GB_UseFixUpGPU( lv );
   F.Son  .resize( NReal );
   F.Dirty.resize( NReal );

   unsigned long Sum = 0;

#  pragma omp parallel for schedule( static ) reduction( +:Sum )
   for (int PID=0; PID<NReal; PID++)
   {
      F.Son  [PID] = ( amr->patch[0][lv][PID]->son != -1 );
      F.Dirty[PID] = F.Son[PID];

      for (int s=0; s<6 && !F.FixUp; s++)    if ( amr->patch[0][lv][PID]->flux[s] != NULL )  F.Dirty[PID] = 1;

//    depends on both the index and position of the patch
      unsigned long H = ( (unsigned long)amr->patch[0][lv][PID]->PaddedCr1D ^ ( (unsigned long)PID << 40 ) ) + 0x9E3779B97F4A7C15UL;
      H    = ( H ^ (H>>30) )*0xBF58476D1CE4E5B9UL;
      H    = ( H ^ (H>>27) )*0x94D049BB133111EBUL;
      Sum += H ^ (H>>31);
   }

   F.Version = GB_GridVersion;
   F.N       = NReal;
   F.Hash    = Sum;

   return F;

} // FUNCTION : GB_GetFlag



// whether all data are stored on the same GPU
static bool OneRank()
{

   return ( MPI_NRank == 1  &&  OPT__GHOST_BLOCK >= 3  &&  !GB_SkipDisabled );

} // FUNCTION : OneRank



//-------------------------------------------------------------------------------------------------------
// Function    :  AllocatePot / FindPot / GB_FindPotSg / FreeSlot
// Description :  Allocate the target slot / Find the slot storing the target version / Find an unused slot for Psi
//
// Return      :  AllocatePot(): false --> not available
//                FindPot()    : -1    --> not found
//-------------------------------------------------------------------------------------------------------
static bool AllocatePot( const int lv, const int Slot )
{

   GhostBlockPot_t &P     = GB_Pot[lv];
   const int AllocVersion = CUAPI_GhostBlock_AllocVersion();
   const bool Success     = CUAPI_GhostBlock_Allocate( GB_LVPHI + Slot,
                                                            (size_t)GhostBlock[lv].NPatch*GB_FIELD_SIZE( GB_LVPHI + Slot )*sizeof(real) );
   const bool Lost        = ( P.Cache != CUAPI_GhostBlock_CacheVersion() );
   const bool LostSlot    = ( !Success  ||  CUAPI_GhostBlock_AllocVersion() != AllocVersion );

   for (int m=0; m<GB_NSLOT; m++)
   {
      if ( !Lost  &&  !( m == Slot && LostSlot ) )    continue;

      P.Epoch    [m] = 0;
      P.RealEpoch[m] = 0;
      P.Pending  [m] = false;
   }

   P.Cache = CUAPI_GhostBlock_CacheVersion();

   return Success;

} // FUNCTION : AllocatePot



static int FindPot( const int lv, const int Mode, const long RealEpoch )
{

   const GhostBlockPot_t &P = GB_Pot[lv];

   if ( RealEpoch == 0  ||  P.Cache != CUAPI_GhostBlock_CacheVersion() )   return -1;

   for (int m=( Mode == 1 )?0:1; m<( ( Mode == 1 )?1:GB_NSLOT ); m++)
      if ( P.RealEpoch[m] == RealEpoch )  return m;

   return -1;

} // FUNCTION : FindPot



int GB_FindPotSg( const int lv, const int Sg, const int Mode )
{

   return FindPot( lv, Mode, ELBDM_KickCorr_GetRealEpoch( lv, Sg, Mode ) );

} // FUNCTION : GB_FindPotSg



static int FreeSlot( const int lv )
{

   const GhostBlockPot_t &P = GB_Pot[lv];

   for (int m=1; m<GB_NSLOT; m++)
      if (  P.RealEpoch[m] == 0  ||  ( P.RealEpoch[m] != P.Keep[0] && P.RealEpoch[m] != P.Keep[1] )  )  return m;

   return GB_NSLOT-1;   // not possible

} // FUNCTION : FreeSlot



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_UseDevSlot
// Description :  Whether the next finer level collects all data of this level from the arrays on GPU
//
// Note        :  1. Levels at and above OPT__POT_SYNC_LV: see GB_UseDevCoarse()
//                   Level right below it                : see ELBDM_GhostBlock_MidBegin()
//                2. CPU then only has to store the patches changed by the fix-up operations (see GB_GetHostPatch())
//-------------------------------------------------------------------------------------------------------
bool GB_UseDevSlot( const int lv )
{

   static const bool UseMid = ELBDM_EnvSwitch( "GAMER_DEV_MID", true );

   if ( lv == TOP_LEVEL  ||  NPatchTotal[lv+1] == 0  ||  !GB_UseDevCoarse( lv+1 ) )    return false;

   if ( !ELBDM_PotSync_IsCoarse( lv ) )   return ELBDM_GhostBlock_Enabled( lv );

   if ( !UseMid  ||  !OPT__POT_SYNC_SKIP  ||  POT_NEIGHBOR_ITER != 0  ||  OPT__EXT_POT )    return false;

// wave level right below OPT__POT_SYNC_LV and the fluid level below it
   if ( lv == OPT__POT_SYNC_LV-1 )  return ELBDM_GhostBlock_Enabled( lv );
   if ( lv == OPT__POT_SYNC_LV-2 )  return ( lv > 0  &&  !ELBDM_GhostBlock_Enabled( lv )  &&  GB_UseDevSlot( lv+1 ) );

   return false;

} // FUNCTION : GB_UseDevSlot



// send the target patches; the indices must be in ascending order
static void SendPatch( const int ID, const std::vector<int> &List, const real *Data )
{

   std::vector< std::pair<int,int> > Range;

   for (size_t t=0; t<List.size(); t++)   GB_AddRange( Range, List[t], List[t]+1, 0 );

   GB_PackAndSendRange( ID, 1, Range, 0, INT_MAX, [&]( const int PID, real *Block )
      {
         memcpy( Block, Data + (size_t)PID*CUBE(PS1), CUBE(PS1)*sizeof(real) );
      } );

} // FUNCTION : SendPatch



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_FillUnset
// Description :  Replace the potential in all cells that have not been set by the value of another cell in the same patch
//
// Note        :  1. Only the cells close to the real patches are exchanged for the buffer patches. The other cells are never used, but
//                   must not affect the range of values in the patch, which determines the precision (see GB_IS_PACKED() in Macro.h)
//                2. These cells are zero --> see patch_t::gnew() and ELBDM_KickCorr_Solve()
//-------------------------------------------------------------------------------------------------------
static void GB_FillUnset( real Pot[] )
{

   int First = 0;

   while ( First < CUBE(PS1)  &&  Pot[First] == (real)0.0 )    First ++;

   if ( First == CUBE(PS1) )  return;

   for (int t=0; t<CUBE(PS1); t++)  if ( Pot[t] == (real)0.0 )    Pot[t] = Pot[First];

} // FUNCTION : GB_FillUnset



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_LoadPot / GB_StorePot
// Description :  Make sure that a slot stores Phi (Mode = 1) or Psi (Mode = 2) of all patches in the target sandglass /
//                Copy the results of the Poisson solver to a slot
//
// Note        :  1. For OPT__GHOST_BLOCK = 3 with OPT__ELBDM_KICK_CORR
//                2. GB_LoadPot(): only send the buffer patches if the real patches are on GPU already
//                3. GB_StorePot(): the version of the data will be set by ELBDM_GhostBlock_RecordPot()
//
// Return      :  GB_LoadPot(): slot; -1 --> not available
//-------------------------------------------------------------------------------------------------------
int GB_LoadPot( const int lv, const int Sg, const int Mode )
{

   GhostBlockPot_t &P         = GB_Pot[lv];
   const int        NPatch    = GhostBlock[lv].NPatch;
   const int        NReal     = amr->NPatchComma[lv][1];
   const size_t     BlockSize = CUBE(PS1)*sizeof(real);
   const real      *Pot       = ELBDM_KickCorr_GetArray( lv, Sg, Mode );
   const long       Epoch     = ELBDM_KickCorr_GetEpoch    ( lv, Sg, Mode );
   const long       RealEpoch = ELBDM_KickCorr_GetRealEpoch( lv, Sg, Mode );

   if ( Pot == NULL )   return -1;

   int Slot = FindPot( lv, Mode, RealEpoch );
   if ( Slot < 0 )   Slot = ( Mode == 1 ) ? 0 : FreeSlot( lv );

   if ( !AllocatePot( lv, Slot ) )  return -1;

   if ( Epoch != 0  &&  Epoch == P.Epoch[Slot] )   return Slot;

   const bool OnGPU = ( RealEpoch != 0  &&  RealEpoch == P.RealEpoch[Slot] );

   if (  !OnGPU  &&  !ELBDM_KickCorr_HostValid( lv, Sg, Mode )  )
      Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d, Sg %d, Mode %d) !!\n", lv, Sg, Mode );

// send the target range of patches
   const auto SendRange = [&]( const int Begin, const int End )
   {
      GB_PackAndSend( GB_LVPHI+Slot, BlockSize, Begin, End, [&]( const int PID, real *Data )
         {
            memcpy( Data, Pot + (size_t)PID*CUBE(PS1), BlockSize );

            if ( Mode == 1  &&  PID >= NReal )  GB_FillUnset( Data );
         } );
   };

   if ( !OnGPU )  SendRange( 0, NReal );
   if ( OnGPU )   SendPatch( GB_LVPHI+Slot, P.Extra[Slot], Pot );

   if (  NPatch > NReal  &&  !GB_FillBuffer( lv, GB_LVPHI+Slot, 0, 1, 1 )  )    SendRange( NReal, NPatch );

   P.Extra    [Slot].clear();
   P.Epoch    [Slot] = Epoch;
   P.RealEpoch[Slot] = RealEpoch;
   P.Pending  [Slot] = false;

   return Slot;

} // FUNCTION : GB_LoadPot



void GB_StorePot( const int lv, const int Mode, const int NPG )
{

   GhostBlockPot_t &P = GB_Pot[lv];
   const int Slot     = ( Mode == 1 ) ? 0 : FreeSlot( lv );

   P.Epoch    [Slot] = 0;
   P.RealEpoch[Slot] = 0;
   P.Pending  [Slot] = false;

   if ( !AllocatePot( lv, Slot ) )  return;

   CUAPI_GhostBlock_StorePot( GB_LVPHI+Slot, NPG );

   P.Pending[Slot] = true;

} // FUNCTION : GB_StorePot



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_LoadPsi
// Description :  Set GB_BLK from the data on GPU
//
// Note        :  1. OPT__GHOST_BLOCK = 3 with OPT__ELBDM_KICK_CORR
//                2. Phi and Psi of all patches are transferred directly from the page-locked host arrays. They will also be used by
//                   the Poisson solver as the old potential
//
// Parameter   :  Dens  : Set the density instead of the potential
//                Range : Ranges of the patches to be sent from CPU (including all buffer patches and ghost blocks)
//
// Return      :  false --> not available; must send everything
//-------------------------------------------------------------------------------------------------------
bool GB_LoadPsi( const int lv, const double PrepTime, const int PotSg, const int NBlock, const bool Dens,
                 std::vector< std::pair<int,int> > &Range )
{

   GhostBlockPsi_t &W = GB_Psi[lv];
   const int    NPatch    = GhostBlock[lv].NPatch;
   const int    NReal     = amr->NPatchComma[lv][1];
   const size_t BlockSize = CUBE(PS1)*sizeof(real);

   const bool   Kick      = ( W.State == 2 );
   const bool   UsePhi    = ( Kick || !Dens );

   if ( W.State < 2  ||  W.N != NReal  ||  W.Cache != CUAPI_GhostBlock_CacheVersion()  ||
        !Mis_CompareRealValue( PrepTime, W.Time, NULL, false )  ||  W.Hash != GB_GetFlag( lv ).Hash  )
      return false;

   if (  UsePhi  &&
         ( !Mis_CompareRealValue( PrepTime, amr->PotSgTime[lv][PotSg], NULL, false ) || !ELBDM_KickCorr_EnsurePhi( lv, PotSg ) )  )
      return false;

   int SlotPsi = 1;

   if (  UsePhi  &&  ( GB_LoadPot( lv, PotSg, 1 ) < 0 || ( SlotPsi = GB_LoadPot( lv, PotSg, 2 ) ) < 0 )  )  return false;

   CUAPI_GhostBlock_LoadBlock( ( Dens ) ? NReal : NPatch, NReal, ( Kick ) ? (real)( ELBDM_ETA*W.KickDt ) : (real)0.0, (real)W.KickC,
                               ( Dens ) ? (real)0.0 : (real)ELBDM_KickCorr_GetCoeff( lv, PotSg ), Dens, GB_LVPHI+SlotPsi );

   Range.clear();

   const std::vector<char> &Dirty = GB_GetFlag( lv ).Dirty;
   const int MaxGap = ( GB_SkipStale[lv] ) ? 0 : 4;    // the patches in between are out of date on CPU
   const std::vector<char> *Unused = ( !Dens  &&  GB_SkipCoveredPatch( lv ) ) ? &GB_GetHostPatch( lv ).Unused : NULL;

// density: must send the refined patches even if their wave function is up to date since they store the conservative density of the
// finer level instead of the square of the wave function (see ELBDM_RestrictGhostZone())
   if ( Kick  ||  Dens )
   for (int PID=0; PID<NReal; PID++)
   {
      if (  !Dirty[PID]  &&  !( Kick && W.Dirty[PID] )  )   continue;

//    refined patches that are neither evolved nor adjacent to any evolved patch
      if ( Unused != NULL  &&  (*Unused)[PID] )    continue;

      GB_AddRange( Range, PID, PID+1, MaxGap );
   }

// the potential in these patches is not stored on CPU and has already been set by CUAPI_GhostBlock_LoadBlock()
   if ( GB_SkipStale[lv]  &&  GB_GetFlag( lv ).FixUp )
   {
      const int FluSg = amr->FluSg[lv];

      if ( !W.SonOnHost )  Aux_Error( ERROR_INFO, "refined patches have not been updated on CPU (lv %d) !!\n", lv );

      if ( !Dens )
      {
         GB_PackAndSendRange( GB_BLK, 2, Range, 0, NReal, [&]( const int PID, real *Data )
            {
               memcpy( Data, amr->patch[FluSg][lv][PID]->fluid[REAL], 2*BlockSize );
            }, 3 );

         Range.clear();
      }
   }

   Range.push_back( std::make_pair( NReal, NBlock ) );

   return true;

} // FUNCTION : GB_LoadPsi



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_SendOldPot
// Description :  Set GB_OLDPOT to Phi (Mode = 1) or Psi (Mode = 2) in the target range of patches
//
// Return      :  false --> these data are not stored in a single array
//-------------------------------------------------------------------------------------------------------
bool GB_SendOldPot( const int lv, const int Sg, const int Mode, const std::vector< std::pair<int,int> > &Range )
{

   const int    NPatch    = GhostBlock[lv].NPatch;
   const size_t BlockSize = CUBE(PS1)*sizeof(real);
   const real  *Pot       = ELBDM_KickCorr_GetArray( lv, Sg, Mode );

   if ( Pot == NULL )   return false;

// already on GPU except for the buffer patches, or all patches are required
   const int  Slot  = GB_FindPotSg( lv, Sg, Mode );
   const bool All   = ( Range.size() == 1  &&  Range[0].first == 0  &&  Range[0].second >= NPatch );
   const int  NReal = amr->NPatchComma[lv][1];

// only send the required buffer patches
   if ( Slot >= 0  &&  !All )
   {
      CUAPI_GhostBlock_Copy( GB_OLDPOT, GB_LVPHI+Slot, 0, 1, NReal, BlockSize );

      SendPatch( GB_OLDPOT, GB_Pot[lv].Extra[Slot], Pot );

      if (  NPatch == NReal  ||  !GB_FillBuffer( lv, GB_OLDPOT, 0, 1, 1 )  )
      for (size_t t=0; t<Range.size(); t++)
      {
         const int B0 = MAX( Range[t].first, NReal );
         const int B1 = MIN( Range[t].second, NPatch );

         if ( B0 < B1 )    CUAPI_GhostBlock_Send( GB_OLDPOT, B0*BlockSize, ( B1 - B0 )*BlockSize, Pot );
      }

      return true;
   }

   if ( Slot >= 0  ||  All )
   {
      const int LoadSlot = GB_LoadPot( lv, Sg, Mode );

      if ( LoadSlot >= 0 )
      {
         CUAPI_GhostBlock_Copy( GB_OLDPOT, GB_LVPHI+LoadSlot, 0, 1, NPatch, BlockSize );

         return true;
      }
   }

   if (  !ELBDM_KickCorr_HostValid( lv, Sg, Mode )  )
      Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d, Sg %d, Mode %d) !!\n", lv, Sg, Mode );

   for (size_t t=0; t<Range.size(); t++)
   {
      const int B0 = MIN( Range[t].first,  NPatch );
      const int B1 = MIN( Range[t].second, NPatch );

      CUAPI_GhostBlock_Send( GB_OLDPOT, B0*BlockSize, ( B1 - B0 )*BlockSize, Pot );
   }

   return true;

} // FUNCTION : GB_SendOldPot



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_UseDevCoarse
// Description :  Whether to collect the data of the parent level from its arrays on GPU instead of sending them from CPU
//
// Note        :  1. Only for a single rank: other ranks cannot access these arrays
//                2. The wave function is only collected if it is stored on GPU --> see GB_GatherPsi()
//-------------------------------------------------------------------------------------------------------
bool GB_UseDevCoarse( const int lv )
{

   if ( lv > TOP_LEVEL )   return false;

   static const bool Enabled = ELBDM_EnvSwitch( "GAMER_DEV_COARSE", true );

   return (  Enabled  &&  MPI_NRank == 1  &&  OPT__GHOST_BLOCK >= 3  &&  OPT__ELBDM_KICK_CORR  &&  OPT__ELBDM_KDK  &&  lv > 1  &&
             CUAPI_GhostBlock_CacheVersion() == 0  &&  !GB_SkipDisabled  &&  ELBDM_GhostBlock_Enabled( lv )  );

} // FUNCTION : GB_UseDevCoarse



// whether CPU also stores all coarse patches required by a level even though the parent level is mostly stored on GPU
bool GB_HostSlotValid( const int lv )
{

   return (  GB_Mid[lv-1].State != 1  &&  !( GB_UseDevSlot( lv-1 )  &&  ELBDM_GhostBlock_HostNeed( lv-1, 2 ) != NULL )  );

} // FUNCTION : GB_HostSlotValid



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_SetSlot
// Description :  Find the coarse patches required by a level
//
// Note        :  First the ones around ghost blocks (wave function and potential) and then the others around father patches
//                (potential only)
//-------------------------------------------------------------------------------------------------------
void GB_SetSlot( const int lv )
{

   const GhostBlock_t &GB = GhostBlock[lv];
   GhostBlockSlot_t   &SL = GB_Slot   [lv];
   const int FaLv    = lv - 1;
   const int NCoarse = amr->num[FaLv];

   if ( OPT__GHOST_BLOCK >= 3  &&  SL.HostVersion == GB_GridVersion )   return;

// keep all data on GPU if the coarse patches do not change
   const std::vector<int> OldPID = SL.PID;
   const int              OldPsi = SL.NSlotPsi;

   SL.Slot  .resize( NCoarse );
   SL.Center.resize( NCoarse );

   int *Slot   = SL.Slot  .data();
   int *Center = SL.Center.data();

#  pragma omp parallel
   {
#     pragma omp for schedule( static )
      for (int t=0; t<NCoarse; t++)
      {
         Slot  [t] = 0;
         Center[t] = -1;
      }

#     pragma omp for schedule( static )
      for (int t=0; t<GB.NPG; t++)
      {
         const int FaPID = amr->patch[0][lv][8*t]->father;

         for (int s=0; s<27; s++)
         {
            const int PID = ( s == 26 ) ? FaPID : amr->patch[0][FaLv][FaPID]->sibling[s];

#           pragma omp atomic
            Slot[PID] |= 1;
         }
      }

#     pragma omp for schedule( static )
      for (int t=0; t<GB.NCF; t++)
      {
         const int PID = GB.CF_PID[t];
         const int Oct = GB.CF_Oct[t];

         for (int c=0; c<8; c++)
         {
            int Dir[3];
            for (int d=0; d<3; d++)    Dir[d] = ( (c>>d)&1 ) ? 1 : ( (Oct>>d)&1 ) ? 2 : 0;

            const int s      = GB_SibID[ Dir[2] ][ Dir[1] ][ Dir[0] ];
            const int SibPID = ( s == 999 ) ? PID : amr->patch[0][FaLv][PID]->sibling[s];

#           pragma omp atomic
            Slot[SibPID] |= 2;
         }
      }
   } // OpenMP parallel region

   int NSlotPsi = 0, NSlot, NCenter;

   NCenter  = GB.NPG;

   for (int t=0; t<NCoarse; t++)    if ( Slot[t] & 2 )   NSlotPsi ++;

   NSlot = NSlotPsi;

   for (int t=0, n=0; t<NCoarse; t++)
   {
      if      ( Slot[t] & 2 )    Slot[t] = n ++;
      else if ( Slot[t] & 1 )    Slot[t] = NSlot ++;
      else                       Slot[t] = -1;
   }

   for (int t=0; t<GB.NCF; t++)
      if ( Center[ GB.CF_PID[t] ] < 0 )   Center[ GB.CF_PID[t] ] = NCenter ++;

   SL.NSlotPsi = NSlotPsi;
   SL.NSlot    = NSlot;
   SL.NCenter  = NCenter;
   SL.PID.resize( NSlot );

   for (int PID=0; PID<NCoarse; PID++)
      if ( Slot[PID] >= 0 )   SL.PID[ Slot[PID] ] = PID;

   if ( SL.PID != OldPID  ||  SL.NSlotPsi != OldPsi  ||  SL.FaHash != GB_GetFlag( FaLv ).Hash )   SL.SlotVersion ++;

   SL.FaHash      = GB_GetFlag( FaLv ).Hash;
   SL.HostVersion = GB_GridVersion;

} // FUNCTION : GB_SetSlot



// real patch corresponding to a buffer patch at the periodic boundaries (single rank; -1 --> not found)
int GB_FindReal( const int lv, const int PID )
{

   const int NReal = amr->NPatchComma[lv][1];

   if ( PID < NReal )   return PID;

#  ifdef LOAD_BALANCE
   const long  LBIdx = amr->patch[0][lv][PID]->LB_Idx;
   const long *List  = amr->LB->IdxList_Real[lv];
   const long *Pos   = std::lower_bound( List, List+NReal, LBIdx );

   if ( Pos < List+NReal  &&  *Pos == LBIdx )   return amr->LB->IdxList_Real_IdxTable[lv][ Pos-List ];
#  endif

   return -1;

} // FUNCTION : GB_FindReal



//-------------------------------------------------------------------------------------------------------
// Function    :  SendSlotPID
// Description :  Send the indices of the coarse patches required by a level
//
// Note        :  Buffer patches are replaced by the corresponding real patches at the other side of the periodic box
//
// Return      :  true/false: success/failure
//-------------------------------------------------------------------------------------------------------
static bool SendSlotPID( const int lv )
{

   GhostBlockSlot_t &SL = GB_Slot[lv];
   const int FaLv = lv - 1;
   bool Success   = true;

   if ( SL.PIDVersion == SL.SlotVersion )  return true;

   SL.RealPID.resize( SL.NSlot );

   for (int n=0; n<SL.NSlot; n++)
   {
      SL.RealPID[n] = GB_FindReal( FaLv, SL.PID[n] );

      if ( SL.RealPID[n] < 0 )   Success = false;
   }

   if (  !Success  ||  !CUAPI_GhostBlock_Allocate( GB_SLOTPID, SL.NSlot*sizeof(int) )  )  return false;

// the previous transfer may not be finished yet
   CUAPI_Synchronize();

   if ( SL.NSlot > 0 )
   memcpy( CUAPI_GhostBlock_Host( GB_SLOTPID ), &SL.RealPID[0], SL.NSlot*sizeof(int) );

   CUAPI_GhostBlock_Send( GB_SLOTPID, 0, SL.NSlot*sizeof(int) );

   SL.PIDVersion = SL.SlotVersion;

   return true;

} // FUNCTION : SendSlotPID



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_FillBuffer
// Description :  Copy the data of the real patches to the buffer patches at the periodic boundaries on GPU
//
// Note        :  Only for a single rank
//
// Parameter   :  lv             : Target refinement level
//                ID             : Target array
//                Offset, Stride : Location of the target data (in units of PS1^3 cells)
//                NField         : Number of fields
//
// Return      :  true/false: success/CPU must send the data in the buffer patches
//-------------------------------------------------------------------------------------------------------
bool GB_FillBuffer( const int lv, const int ID, const int Offset, const int Stride, const int NField )
{

   static std::vector<int> Version( NLEVEL, -1 );
   static int  NBuf [NLEVEL];
   static bool Valid[NLEVEL];

   if ( !OneRank() )    return false;

   CUAPI_GhostBlock_SetLevel( lv );

   if ( Version[lv] != GB_GridVersion )
   {
      const int NReal = amr->NPatchComma[lv][1];
      const int NAll  = amr->num[lv];

      NBuf [lv] = NAll - NReal;
      Valid[lv] = CUAPI_GhostBlock_Allocate( GB_BUFPID, NBuf[lv]*sizeof(int) );

      CUAPI_Synchronize();

      int *h_List = (int *)CUAPI_GhostBlock_Host( GB_BUFPID );

      for (int t=0; t<NBuf[lv] && Valid[lv]; t++)
      {
         h_List[t] = GB_FindReal( lv, NReal+t );

         if ( h_List[t] < 0 )    Valid[lv] = false;
      }

      if ( Valid[lv] )  CUAPI_GhostBlock_Send( GB_BUFPID, 0, NBuf[lv]*sizeof(int) );

      Version[lv] = GB_GridVersion;
   }

   if ( !Valid[lv] )    return false;

   CUAPI_GhostBlock_Gather( NBuf[lv], GB_BUFPID, ID, lv, amr->NPatchComma[lv][1]*Stride+Offset, Stride, ID, lv, Offset,
                            Stride, NField );

   return true;

} // FUNCTION : GB_FillBuffer



// whether any coarse patch required by a level is out of date in the specific array on GPU
static bool IsExtra( const int lv, const int Slot )
{

   const std::vector<int> &Extra = GB_Pot[lv-1].Extra[Slot];

   if ( Extra.empty() )    return false;

   for (size_t t=0; t<Extra.size(); t++)
      if ( GB_Slot[lv].Slot[ Extra[t] ] >= 0 )  return true;

   return false;

} // FUNCTION : IsExtra



// hash value of the potential in the coarse patches on CPU (for debugging only)
static unsigned long HashCoarse( const int lv, const int Sg, const int Mode )
{

   const std::vector<int> &PID = GB_Slot[lv].PID;
   const int FaLv        = lv - 1;
   const int Mode_Backup = ELBDM_KickCorr_Mode;
   unsigned long H = 1469598103934665603UL;
   real Work[ CUBE(PS1) ];

   ELBDM_KickCorr_Mode = Mode;

   for (size_t n=0; n<PID.size(); n++)
   {
      if ( amr->patch[Sg][FaLv][ PID[n] ]->pot == NULL )    continue;

      const real *Data = ELBDM_KickCorr_GetPot( FaLv, Sg, PID[n], Work );

      for (int c=0; c<CUBE(PS1); c++)
      {
         unsigned int Bits = 0;
         memcpy( &Bits, Data+c, MIN( sizeof(real), sizeof(Bits) ) );
         H  = ( H ^ Bits )*1099511628211UL;
         H ^= H >> 32;
      }
   }

   ELBDM_KickCorr_Mode = Mode_Backup;

   return H;

} // FUNCTION : HashCoarse



//-------------------------------------------------------------------------------------------------------
// Function    :  CheckHostCoarse
// Description :  Terminate the program if the parent-level potential around the patches on level lv is out of date on CPU
//
// Note        :  Must be invoked before every transfer of the parent-level potential from CPU
//-------------------------------------------------------------------------------------------------------
static void CheckHostCoarse( const int lv, const int Sg, const int Mode )
{

   if (  !ELBDM_KickCorr_HostValid( lv-1, Sg, Mode )  &&  !GB_HostSlotValid( lv )  )
      Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d, Sg %d, Mode %d) !!\n", lv-1, Sg, Mode );

} // FUNCTION : CheckHostCoarse



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_LoadCoarse
// Description :  Make sure that Phi (Mode = 1) or Psi (Mode = 2) of the coarse patches at the old and new times are on GPU
//
// Note        :  1. For OPT__GHOST_BLOCK = 3. Keep the last two of them on GPU. The potential at the old time was usually the potential
//                   at the new time in the previous step, and several steps can share the same parent-level data
//                2. All previous transfers from the host array GB_CRSPOT must have been completed
//
// Parameter   :  Loc : Locations of the data at the old and new times (0/1)
//
// Return      :  false --> not available
//-------------------------------------------------------------------------------------------------------
bool GB_LoadCoarse( const int lv, const int Mode, int Loc[2] )
{

   GhostBlockSlot_t &SL = GB_Slot[lv];
   const int    FaLv      = lv - 1;
   const int    NSlot     = SL.NSlot;
   const int    ID        = ( Mode == 2 ) ? GB_CRSCORR : GB_CRSPHI;
   const size_t BlockSize = CUBE(PS1)*sizeof(real);

   long Target[2];

   for (int t=0; t<2; t++)
   {
      const int Sg = GB_Dev.CrsPotSg[t];

//    Phi has not been computed yet after rearranging all patches (e.g., when dumping data)
      if (  Mode == 1  &&  ELBDM_KickCorr_GetEpoch( FaLv, Sg, 1 ) == 0  &&  ELBDM_KickCorr_HostValid( FaLv, Sg, 2 )  )
         ELBDM_KickCorr_EnsurePhi( FaLv, Sg );

      Target[t] = ELBDM_KickCorr_GetEpoch( FaLv, Sg, Mode );
   }

   if (  OPT__GHOST_BLOCK < 3  ||
         !CUAPI_GhostBlock_Allocate( ID,   (size_t)NSlot*GB_FIELD_SIZE( ID )*sizeof(real) )  ||
         !CUAPI_GhostBlock_Allocate( ID+1, (size_t)NSlot*GB_FIELD_SIZE( ID )*sizeof(real) )  )  return false;


   if ( SL.CrsVersion != SL.SlotVersion  ||  SL.CrsCache != CUAPI_GhostBlock_CacheVersion() )
   {
      for (int m=0; m<2; m++)
      for (int t=0; t<2; t++)    SL.CrsEpoch[m][t] = 0;

      SL.CrsVersion = SL.SlotVersion;
      SL.CrsCache   = CUAPI_GhostBlock_CacheVersion();
   }

   long *Stored = SL.CrsEpoch[ Mode-1 ];

// for debugging only (see CheckBlock()): the data on CPU must not change without changing the version
   static unsigned long CheckHash[NLEVEL][2][2];
   static const bool    Check = ELBDM_EnvSwitch( "GAMER_CHECK_GHOST_BLOCK", false );

// version 0 --> unknown: always send the data again
   for (int t=0; t<2; t++)
      Loc[t] = ( Target[t] == 0 ) ? -1 : ( Stored[0] == Target[t] ) ? 0 : ( Stored[1] == Target[t] ) ? 1 : -1;

   for (int t=0; t<2; t++)
   {
      if ( Loc[t] >= 0 )
      {
         if ( Check  &&  HashCoarse( lv, GB_Dev.CrsPotSg[t], Mode ) != CheckHash[lv][ Mode-1 ][ Loc[t] ] )
            fprintf( stderr, "CHECK rank %d lv %d coarse %s at the %s time: CHANGED without a new version !!\n",
                     MPI_Rank, lv, ( Mode == 1 ) ? "Phi" : "Psi", ( t == 0 ) ? "old" : "new" );
         continue;
      }

      if ( t == 1  &&  Target[1] != 0  &&  Target[1] == Target[0] )
      {
         Loc[1] = Loc[0];
         continue;
      }

      Loc[t] = ( Loc[1-t] == 0 ) ? 1 : 0;

//    the parent level has been solved by GPU
      if ( GB_UseDevCoarse( lv ) )
      {
         const int Slot = GB_FindPotSg( FaLv, GB_Dev.CrsPotSg[t], Mode );

         if (  Slot >= 0  &&  !IsExtra( lv, Slot )  &&  SendSlotPID( lv )  )
         {
            CUAPI_GhostBlock_Gather( NSlot, GB_SLOTPID, ID+Loc[t], lv, 0, 1, GB_LVPHI+Slot, FaLv, 0, 1, 1 );

            Stored[ Loc[t] ] = Target[t];

            if ( Check )   CheckHash[lv][ Mode-1 ][ Loc[t] ] = HashCoarse( lv, GB_Dev.CrsPotSg[t], Mode );
            continue;
         }
      }

      CheckHostCoarse( lv, GB_Dev.CrsPotSg[t], Mode );

      const int Mode_Backup = ELBDM_KickCorr_Mode;

      ELBDM_KickCorr_Mode = Mode;

      GB_PackAndSend( ID+Loc[t], BlockSize, 0, NSlot, [&]( const int n, real *Data )
         {
            real Work[ CUBE(PS1) ];

            if ( amr->patch[ GB_Dev.CrsPotSg[t] ][FaLv][ SL.PID[n] ]->pot != NULL )
               memcpy( Data, ELBDM_KickCorr_GetPot( FaLv, GB_Dev.CrsPotSg[t], SL.PID[n], Work ), BlockSize );

            if ( Mode == 1  &&  SL.PID[n] >= amr->NPatchComma[FaLv][1] )   GB_FillUnset( Data );
         } );

      ELBDM_KickCorr_Mode = Mode_Backup;

      Stored[ Loc[t] ] = Target[t];

      if ( Check )   CheckHash[lv][ Mode-1 ][ Loc[t] ] = HashCoarse( lv, GB_Dev.CrsPotSg[t], Mode );
   }

   if ( Mode == 1 )
      for (int t=0; t<2; t++)    SL.PhiLoc[t] = Loc[t];

   return true;

} // FUNCTION : GB_LoadCoarse



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_SendCoarsePot
// Description :  Set GB_CRSPOT to the potential of the coarse patches at the old and new times
//
// Note        :  See GB_LoadCoarse()
//
// Parameter   :  Mode : 0/1/2 --> pot[]/Phi/Psi
//-------------------------------------------------------------------------------------------------------
void GB_SendCoarsePot( const int lv, const int Mode )
{

   GhostBlockSlot_t &SL = GB_Slot[lv];
   const int    FaLv      = lv - 1;
   const int    NSlot     = SL.NSlot;
   const size_t BlockSize = CUBE(PS1)*sizeof(real);
   int Loc[2], LocC[2];

   if ( Mode > 0  &&  GB_LoadCoarse( lv, Mode, Loc ) )
   {
      for (int t=0; t<2; t++)
         CUAPI_GhostBlock_Copy( GB_CRSPOT, ( ( Mode == 2 ) ? GB_CRSCORR : GB_CRSPHI ) + Loc[t], t, 2, NSlot, BlockSize );

      return;
   }

// pot[] = Phi - Coeff*Psi
   if ( Mode == 0  &&  OPT__ELBDM_KICK_CORR  &&  GB_LoadCoarse( lv, 1, Loc )  &&  GB_LoadCoarse( lv, 2, LocC ) )
   {
      CUAPI_GhostBlock_CombinePot( NSlot, Loc, LocC, (real)ELBDM_KickCorr_GetCoeff( FaLv, GB_Dev.CrsPotSg[0] ),
                                   (real)ELBDM_KickCorr_GetCoeff( FaLv, GB_Dev.CrsPotSg[1] ) );
      return;
   }

   for (int t=0; t<2; t++)    CheckHostCoarse( lv, GB_Dev.CrsPotSg[t], Mode );

   const int Mode_Backup = ELBDM_KickCorr_Mode;

   ELBDM_KickCorr_Mode = Mode;

   GB_PackAndSend( GB_CRSPOT, 2*BlockSize, 0, NSlot, [&]( const int n, real *Data )
      {
         real Work[ CUBE(PS1) ];

         for (int t=0; t<2; t++)
            memcpy( Data + t*CUBE(PS1), ELBDM_KickCorr_GetPot( FaLv, GB_Dev.CrsPotSg[t], SL.PID[n], Work ), BlockSize );
      } );

   ELBDM_KickCorr_Mode = Mode_Backup;

} // FUNCTION : GB_SendCoarsePot



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_PrepareSlot
// Description :  Allocate the arrays storing the data of the parent level collected by GPU
//
// Note        :  See GB_UseDevCoarse()
//
// Return      :  true/false: success/failure
//-------------------------------------------------------------------------------------------------------
bool GB_PrepareSlot( const int lv )
{

   const int CrsPsi = GB_CrsPsiID( lv );

   ELBDM_GhostBlock_SetTable( lv );
   GB_SetSlot( lv );

   GhostBlockSlot_t &SL = GB_Slot[lv];

   CUAPI_GhostBlock_SetLevel( lv );

   const bool Success = (  SendSlotPID( lv )  &&
                           CUAPI_GhostBlock_Allocate( CrsPsi,     (size_t)4*SL.NSlotPsi*GB_FIELD_SIZE( CrsPsi )*sizeof(real) )  &&
                           CUAPI_GhostBlock_Allocate( GB_DEVDENS, (size_t)2*SL.NSlot*GB_FIELD_SIZE( GB_DEVDENS )*sizeof(real) )  );

   CUAPI_GhostBlock_SetLevel( lv-1 );

   if ( SL.DevVersion != SL.SlotVersion  ||  !Success )
   {
      for (int t=0; t<2; t++)    SL.PsiTime[t] = SL.DensTime[t] = NULL_REAL;

      SL.DevVersion = SL.SlotVersion;
   }

   return Success;

} // FUNCTION : GB_PrepareSlot



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_GatherPsi / GB_KeepOldCoarse / GB_KeepNewDens
// Description :  Collect the wave function and density of the parent level required by a level from the arrays on GPU
//
// Note        :  1. See GB_UseDevCoarse()
//                2. GB_KeepOldCoarse() : store the data of this level at the beginning of a step for the next finer level
//                                     --> Invoked by GB_SendToGPU(), at which they are stored in GB_BLK
//                   GB_KeepNewDens()   : store the density at the end of the step
//                                     --> Invoked by ELBDM_GhostBlock_SendDensityToGPU(), at which it is stored in GB_DENS
//                   GB_GatherPsi()     : wave function at the end of the step including the second half-kick
//                                     --> Invoked by GB_SendToGPU() on the finer level
//                3. The density in the refined patches differs from the square of their wave function --> sent by CPU
//
// Return      :  GB_GatherPsi() : true/false --> available/not available
//-------------------------------------------------------------------------------------------------------
// whether the wave function of the parent level including the kick can be computed from GB_WAVEPSI
static bool FindKickedPsi( const int lv, const double Time, int &SlotC )
{

   const int            FaLv = lv - 1;
   const GhostBlockPsi_t &W  = GB_Psi[FaLv];

   if ( W.State != 2  ||  W.N != amr->NPatchComma[FaLv][1]  ||  W.Cache != CUAPI_GhostBlock_CacheVersion()  ||
        !Mis_CompareRealValue( Time, W.Time, NULL, false )  ||  W.Hash != GB_GetFlag( FaLv ).Hash  )    return false;

   const int PotSg = amr->PotSg[FaLv];
   const int SlotP = GB_FindPotSg( FaLv, PotSg, 1 );

   SlotC = GB_FindPotSg( FaLv, PotSg, 2 );

   return !( SlotP < 0  ||  SlotC < 0  ||  IsExtra( lv, SlotP )  ||  IsExtra( lv, SlotC ) );

} // FUNCTION : FindKickedPsi



bool GB_GatherPsi( const int lv, const int Loc, const double Time )
{

   GhostBlockSlot_t      &SL = GB_Slot[lv];
   const int            FaLv = lv - 1;
   const GhostBlockPsi_t &W  = GB_Psi[FaLv];

   if ( !SendSlotPID( lv ) )  return false;

   if ( SL.DevVersion != SL.SlotVersion )
   {
      for (int t=0; t<2; t++)    SL.PsiTime[t] = SL.DensTime[t] = NULL_REAL;

      SL.DevVersion = SL.SlotVersion;
   }

   if ( SL.PsiTime[Loc] == Time )   return true;

// middle of a step on the parent level
   if ( GB_Mid[FaLv].State == 1 )      return GB_MidPsi( FaLv, Time );

   int SlotC;

   if ( !FindKickedPsi( lv, Time, SlotC ) )  return false;

   CUAPI_GhostBlock_GatherPsi( SL.NSlotPsi, FaLv, 0, GB_CRSWAVE, 2*Loc, 4, GB_LVPHI+SlotC, (real)( ELBDM_ETA*W.KickDt ), (real)W.KickC );

   SL.PsiTime[Loc] = Time;

   return true;

} // FUNCTION : GB_GatherPsi



void GB_KeepOldCoarse( const int lv, const double Time, const int FluSg )
{

   if ( lv == TOP_LEVEL  ||  NPatchTotal[lv+1] == 0  ||  ELBDM_PotSync_IsCoarse( lv )  ||  !GB_UseDevCoarse( lv+1 )  ||
        !ELBDM_GhostBlock_Enabled( lv ) )  return;

   const int    SonLv     = lv + 1;
   const size_t BlockSize = CUBE(PS1)*sizeof(real);

   ELBDM_GhostBlock_SetTable( SonLv );
   GB_SetSlot( SonLv );

   GhostBlockSlot_t &SL = GB_Slot[SonLv];

   CUAPI_GhostBlock_SetLevel( SonLv );

   for (int t=0; t<2; t++)    SL.PsiTime[t] = SL.DensTime[t] = NULL_REAL;

   if (  SendSlotPID( SonLv )  &&
         CUAPI_GhostBlock_Allocate( GB_CrsPsiID( SonLv ), (size_t)4*SL.NSlotPsi*GB_FIELD_SIZE( GB_CrsPsiID( SonLv ) )*sizeof(real) )  &&
         CUAPI_GhostBlock_Allocate( GB_DEVDENS, (size_t)2*SL.NSlot*GB_FIELD_SIZE( GB_DEVDENS )*sizeof(real) )  )
   {
      SL.DevVersion = SL.SlotVersion;

      CUAPI_GhostBlock_Gather( SL.NSlotPsi, GB_SLOTPID, GB_CrsPsiID( SonLv ), SonLv, 0, 4, GB_BLK, lv, 0, 3, 2 );
      CUAPI_GhostBlock_GatherDens( SL.NSlot, lv );

      std::vector<int> List;
      const std::vector<char> &Dirty = GB_GetFlag( lv ).Dirty;

      for (int n=0; n<SL.NSlot; n++)   if ( Dirty[ SL.RealPID[n] ] )   List.push_back( n );

      SL.PsiTime[0] = Time;

      if (  GB_SendBlock( GB_DEVDENS, List, 0, 2, 1, [&]( const int n, real *Data )
                          {  memcpy( Data, amr->patch[FluSg][lv][ SL.RealPID[n] ]->fluid[DENS], BlockSize );  }  )  )
      SL.DensTime[0] = Time;

//    potential: only required if the coarse patches have changed after the previous step on this level. Otherwise it is already there
//    --> the potential on this level will be overwritten before the finer level uses it for the first time
      const int CrsPotSg[2] = { GB_Dev.CrsPotSg[0], GB_Dev.CrsPotSg[1] };
      int Loc[2];

      GB_Dev.CrsPotSg[0] = GB_Dev.CrsPotSg[1] = amr->PotSg[lv];

      for (int Mode=1; Mode<=2; Mode++)
         if (  GB_FindPotSg( lv, amr->PotSg[lv], Mode ) >= 0  )   GB_LoadCoarse( SonLv, Mode, Loc );

      GB_Dev.CrsPotSg[0] = CrsPotSg[0];
      GB_Dev.CrsPotSg[1] = CrsPotSg[1];
   }

   CUAPI_GhostBlock_SetLevel( lv );

} // FUNCTION : GB_KeepOldCoarse



void GB_KeepNewDens( const int lv, const double Time )
{

   if ( lv == TOP_LEVEL  ||  NPatchTotal[lv+1] == 0  ||  ( ELBDM_PotSync_IsCoarse( lv ) && GB_Mid[lv].State != 1 )  ||
        !GB_UseDevCoarse( lv+1 ) )   return;

   GhostBlockSlot_t &SL = GB_Slot[lv+1];

   if ( GB_Mid[lv].State == 1 )
   {
      if ( !GB_PrepareSlot( lv+1 ) )   Aux_Error( ERROR_INFO, "not enough GPU memory (lv %d) !!\n", lv+1 );
   }

   else if ( SL.DevVersion != SL.SlotVersion  ||  SL.DensTime[0] == NULL_REAL )    return;

   CUAPI_GhostBlock_Gather( SL.NSlot, GB_SLOTPID, GB_DEVDENS, lv+1, 1, 2, GB_DENS, lv, 0, 1, 1 );

   SL.DensTime[1] = Time;

} // FUNCTION : GB_KeepNewDens
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_DevSlot
// Description :  Whether the data of the parent level are collected on GPU (see GB_UseDevSlot())
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_DevSlot( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   return GB_UseDevSlot( lv );
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_DevSlot



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_GetSlotPsi
// Description :  Copy the wave function of the parent level around the ghost blocks of a level to CPU
//
// Note        :  1. Only return a part of all patches to reduce the memory consumption --> invoke it repeatedly
//                2. Middle of a step: the data have been stored on GPU as 16-bit integers (see GB_CRSWAVE in Macro.h).
//                   Otherwise return the original data since CPU keeps them
//
// Parameter   :  lv      : Target refinement level
//                Time    : Target physical time
//                Begin   : Index of the first patch to be returned
//                NSlot   : Number of patches returned by this call
//                NAll    : Number of all patches on the parent level
//                PID     : Patch indices
//                RealPID : Same as PID[] but replace the buffer patches by the corresponding real patches
//
// Return      :  Data in the format [NSlot][2][PS1^3]; NULL --> not available
//-------------------------------------------------------------------------------------------------------
const real *ELBDM_GhostBlock_GetSlotPsi( const int lv, const double Time, const int Begin, int &NSlot, int &NAll, const int *&PID,
                                         const int *&RealPID )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   const int NMax = 4096;

   if ( !GB_PrepareSlot( lv ) )  return NULL;

   CUAPI_GhostBlock_SetLevel( lv );

   const GhostBlockSlot_t &SL = GB_Slot[lv];
   const GhostBlockPsi_t  &W  = GB_Psi [lv-1];

   NAll    = SL.NSlotPsi;
   NSlot   = MIN( NMax, NAll-Begin );
   PID     = SL.PID    .data() + Begin;
   RealPID = SL.RealPID.data() + Begin;

   const size_t Size = (size_t)MAX( NSlot, 1 )*2*CUBE(PS1)*sizeof(real);

   if ( !CUAPI_GhostBlock_Allocate( GB_STAGE, Size ) )   return NULL;

   int SlotC;

   if (  GB_Mid[lv-1].State != 1  &&  GB_CrsPsiID( lv ) == GB_CRSWAVE  &&  SendSlotPID( lv )  &&  FindKickedPsi( lv, Time, SlotC )  )
      CUAPI_GhostBlock_GatherPsi( NSlot, lv-1, Begin, GB_STAGE, 0, 2, GB_LVPHI+SlotC, (real)( ELBDM_ETA*W.KickDt ), (real)W.KickC );

   else if ( GB_GatherPsi( lv, 0, Time ) )
      CUAPI_GhostBlock_Gather( NSlot, -1, GB_STAGE, lv, 0, 2, GB_CrsPsiID( lv ), lv, 4*Begin, 4, 2 );

   else
      return NULL;

   CUAPI_GhostBlock_Receive( GB_STAGE, Size, CUAPI_GhostBlock_Host( GB_STAGE ) );

   return (const real *)CUAPI_GhostBlock_Host( GB_STAGE );
#  else
   return NULL;
#  endif

} // FUNCTION : ELBDM_GhostBlock_GetSlotPsi



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_RecordKick
// Description :  Record the second half-kick applied by CPU to the wave function in all real patches
//
// Note        :  1. GPU will repeat it at the beginning of the next step (see GB_LoadPsi())
//                2. Must be invoked right after the kick
//
// Parameter   :  lv     : Target level
//                Time_t : Physical time of the wave function and potential
//                dt     : Time interval of the kick
//                PotSg  : Sandglass of the potential
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_RecordKick( const int lv, const double Time_t, const double dt, const int PotSg )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   GhostBlockPsi_t &W = GB_Psi[lv];

   if ( W.State == 1  &&  OPT__ELBDM_KICK_CORR )
   {
      W.State  = 2;
      W.Time   = Time_t;
      W.KickDt = dt;
      W.KickC  = ELBDM_KickCorr_GetCoeff( lv, PotSg );
   }

   else
      W.State  = 0;
#  endif

} // FUNCTION : ELBDM_GhostBlock_RecordKick



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_RecordPot
// Description :  Set the version of the results of the Poisson solver kept on GPU
//
// Note        :  1. Do nothing if the last solution is not on GPU
//                2. Version = 0 --> only forget the results without a version
//                3. Estimated: real patches set by CPU instead of the Poisson solver. Patches neither solved nor estimated are
//                   not required until their version changes again (see UpdateFar() in ELBDM_PotSync.cpp)
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_RecordPot( const int lv, const int Mode, const long Version, const std::vector<int> *Estimated )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   GhostBlockPot_t &P = GB_Pot[lv];

   for (int m=( Mode == 1 )?0:1; m<( ( Mode == 1 )?1:GB_NSLOT ); m++)
   {
      if ( !P.Pending[m] )    continue;

      P.Pending[m] = false;
      P.Extra  [m].clear();

      if ( Version != 0 )
      {
         P.RealEpoch[m] = Version;

         if ( Estimated != NULL )   P.Extra[m] = *Estimated;
      }
   }
#  endif

} // FUNCTION : ELBDM_GhostBlock_RecordPot



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_UpdatePot
// Description :  CPU has changed the potential in the target real patches
//
// Note        :  The other patches kept on GPU remain valid
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_UpdatePot( const int lv, const int Mode, const long OldVersion, const long NewVersion,
                                 const std::vector<int> &Changed )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   GhostBlockPot_t &P = GB_Pot[lv];
   const int Slot     = FindPot( lv, Mode, OldVersion );

   if ( Slot < 0 )   return;

   std::vector<int> All;

   std::set_union( P.Extra[Slot].begin(), P.Extra[Slot].end(), Changed.begin(), Changed.end(), std::back_inserter( All ) );

   P.Extra    [Slot].swap( All );
   P.RealEpoch[Slot] = NewVersion;
#  endif

} // FUNCTION : ELBDM_GhostBlock_UpdatePot



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_KeepPsi / Extrapolate / Download
// Description :  Set the versions of Psi that must be kept on GPU /
//                Compute Psi of all real patches from the solutions at two earlier times (see ELBDM_KickCorr_Solve()) /
//                Copy Phi (Mode = 1) or Psi (Mode = 2) in all real patches to CPU
//
// Return      :  Extrapolate/Download: false --> the data are not on GPU
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_KeepPsi( const int lv, const long Version0, const long Version1 )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   GB_Pot[lv].Keep[0] = Version0;
   GB_Pot[lv].Keep[1] = Version1;
#  endif

} // FUNCTION : ELBDM_GhostBlock_KeepPsi



bool ELBDM_GhostBlock_Extrapolate( const int lv, const long Version1, const long Version0, const real Weight,
                                   const long VersionNew, real *Host )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   GhostBlockPot_t &P = GB_Pot[lv];
   const int NReal    = amr->NPatchComma[lv][1];
   const int Slot1    = FindPot( lv, 2, Version1 );
   const int Slot0    = FindPot( lv, 2, Version0 );

   if ( OPT__GHOST_BLOCK < 3  ||  Slot1 < 0  ||  Slot0 < 0  ||  !P.Extra[Slot1].empty()  ||  !P.Extra[Slot0].empty() )  return false;

   CUAPI_GhostBlock_SetLevel( lv );

   ELBDM_GhostBlock_KeepPsi( lv, Version1, Version0 );

   const int Slot = FreeSlot( lv );

   if ( !AllocatePot( lv, Slot ) )  return false;

   CUAPI_GhostBlock_Extrapolate( GB_LVPHI+Slot, GB_LVPHI+Slot1, GB_LVPHI+Slot0, Weight, NReal );

   P.Extra    [Slot].clear();
   P.Epoch    [Slot] = 0;
   P.RealEpoch[Slot] = VersionNew;
   P.Pending  [Slot] = false;

   if ( Host != NULL )
      GB_ReceiveRange( GB_LVPHI+Slot, CUBE(PS1)*sizeof(real), std::vector< std::pair<int,int> >( 1, std::make_pair( 0, NReal ) ), Host );

   return true;

#  else

   return false;

#  endif

} // FUNCTION : ELBDM_GhostBlock_Extrapolate



bool ELBDM_GhostBlock_Download( const int lv, const int Mode, const long Version, real *Host )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   const int Slot = FindPot( lv, Mode, Version );

   if ( Slot < 0 )   return false;

   CUAPI_GhostBlock_SetLevel( lv );

// only the patches that are out of date on CPU
   GB_ReceiveRange( GB_LVPHI+Slot, CUBE(PS1)*sizeof(real), GB_GetHostPatch( lv ).Other, Host );

   return true;

#  else

   return false;

#  endif

} // FUNCTION : ELBDM_GhostBlock_Download



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_ResetPsi
// Description :  Do not reuse the wave function on GPU after it has been changed on CPU
//
// Note        :  1. After the restriction to the parent level, no patches on GPU are supposed to change until the next step
//                2. lv < 0 --> reset all levels no matter when their wave functions were stored
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_ResetPsi( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( lv < 0 )
      for (int l=0; l<NLEVEL; l++)     GB_Psi[l].State = 0;

   else if ( GB_Psi[lv].State == 3  &&  !ELBDM_GhostBlock_RegridActive( lv ) )   GB_Psi[lv].State = 0;
#  endif

} // FUNCTION : ELBDM_GhostBlock_ResetPsi



#endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )
