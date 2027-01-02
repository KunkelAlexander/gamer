#include "GAMER.h"

#if ( MODEL == ELBDM  &&  defined GRAVITY )

#include "ELBDM_GhostBlock.h"

// Create and remove patches while most data are only stored on GPU (single rank)


#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
// data for creating and removing patches while most data are only stored on GPU (see ELBDM_GhostBlock_RegridBegin())
static struct Regrid_t
{
   int  FaLv;                          // -1 --> not active
   bool Active[2];                     // parent and son levels
   std::vector<char>  Valid[2];        // real patches stored on CPU
   std::vector<char>  Son  [2];        // patches refined before the change whose wave function is always stored on CPU
   std::vector<ulong> Cr1D;            // coordinates of the patches on the son level before the change
   std::vector<int>   Old;             // indices of the patches on the son level before the change; -1 --> new patches
   std::vector<int>   RemovedFa;       // parent patches whose sons are removed

   Regrid_t() : FaLv(-1) {  Active[0] = Active[1] = false;  }
} Regrid;



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_RegridOnGPU
// Description :  Whether the patches on level lv+1 can be created and removed without storing all data on CPU
//
// Note        :  1. See ELBDM_GhostBlock_RegridBegin()
//                2. Environment variable GAMER_REGRID_GPU=0 disables it (for tests)
//-------------------------------------------------------------------------------------------------------
bool GB_RegridOnGPU( const int lv )
{

   static const bool Enabled = ELBDM_EnvSwitch( "GAMER_REGRID_GPU", true );

// CPU requires all data for other refinement criteria or to record the total mass
   static const bool MassLog  = ELBDM_EnvSwitch( "GAMER_REFINE_MASS_LOG", false );

   return ( Enabled  &&  OPT__FLAG_WAVE_ERROR  &&  !MassLog );

} // FUNCTION : GB_RegridOnGPU



//-------------------------------------------------------------------------------------------------------
// Function    :  RestorePatch
// Description :  Copy the wave function and potential of the target patches from GPU to CPU
//
// Note        :  1. Only when GB_WAVEPSI stores the final wave function of all patches (GB_Psi[].State == 3)
//
// Parameter   :  lv     : Target refinement level
//                List   : Target patches
//                Source : Indices of these patches on GPU
//                OnlyPot: Patches for which only the potential will be restored (with the indices on GPU; empty --> none)
//-------------------------------------------------------------------------------------------------------
static void RestorePatch( const int lv, const std::vector<int> &List, const std::vector<int> &Source, const std::vector<char> &OnlyPot )
{

   if ( List.empty() )  return;

   const int    NMax      = 4096;
   const int    FluSg     = amr->FluSg[lv];
   const int    PotSg     = amr->PotSg[lv];
   const int    SlotP     = GB_FindPotSg( lv, PotSg, 1 );
   const int    SlotC     = GB_FindPotSg( lv, PotSg, 2 );
   const size_t BlockSize = CUBE(PS1)*sizeof(real);
   const real   C         = (real)ELBDM_KickCorr_GetCoeff( lv, PotSg );
   real        *Phi       = const_cast<real*>( ELBDM_KickCorr_GetArray( lv, PotSg, 1 ) );
   real        *Cor       = const_cast<real*>( ELBDM_KickCorr_GetArray( lv, PotSg, 2 ) );

   CUAPI_GhostBlock_SetLevel( lv );

   if ( SlotP < 0  ||  SlotC < 0  ||  GB_Psi[lv].State != 3  ||  Cor == NULL )
      Aux_Error( ERROR_INFO, "data on GPU have been lost (lv %d, slots %d %d, state %d) !!\n", lv, SlotP, SlotC, GB_Psi[lv].State );

   for (size_t Begin=0; Begin<List.size(); Begin+=NMax)
   {
      const int N = MIN( List.size() - Begin, (size_t)NMax );

      if (  !CUAPI_GhostBlock_Allocate( GB_STAGE, 4*N*BlockSize )  ||  !CUAPI_GhostBlock_Allocate( GB_STAGEIDX, N*sizeof(int) )  )
         Aux_Error( ERROR_INFO, "not enough GPU memory (lv %d) --> set the environment variable GAMER_REGRID_GPU to 0 !!\n", lv );

      CUAPI_Synchronize();

      memcpy( CUAPI_GhostBlock_Host( GB_STAGEIDX ), &Source[Begin], N*sizeof(int) );

      CUAPI_GhostBlock_Send( GB_STAGEIDX, 0, N*sizeof(int) );
      CUAPI_GhostBlock_Gather( N, GB_STAGEIDX, GB_STAGE, lv, 0, 4, GB_WAVEPSI,     lv, 0, 2, 2 );
      CUAPI_GhostBlock_Gather( N, GB_STAGEIDX, GB_STAGE, lv, 2, 4, GB_LVPHI+SlotP, lv, 0, 1, 1 );
      CUAPI_GhostBlock_Gather( N, GB_STAGEIDX, GB_STAGE, lv, 3, 4, GB_LVPHI+SlotC, lv, 0, 1, 1 );
      CUAPI_GhostBlock_Receive( GB_STAGE, 4*N*BlockSize, CUAPI_GhostBlock_Host( GB_STAGE ) );

      const real (*Data)[4][ CUBE(PS1) ] = (const real (*)[4][ CUBE(PS1) ])CUAPI_GhostBlock_Host( GB_STAGE );

#     pragma omp parallel for schedule( static )
      for (int n=0; n<N; n++)
      {
         const int PID = List[Begin+n];
         real *Dens    = amr->patch[FluSg][lv][PID]->fluid[DENS][0][0];
         real *Pot     = amr->patch[PotSg][lv][PID]->pot[0][0];

         if ( OnlyPot.empty()  ||  !OnlyPot[ Source[Begin+n] ] )
         {
            memcpy( amr->patch[FluSg][lv][PID]->fluid[REAL], Data[n][0], BlockSize );
            memcpy( amr->patch[FluSg][lv][PID]->fluid[IMAG], Data[n][1], BlockSize );

            for (int t=0; t<CUBE(PS1); t++)  Dens[t] = SQR( Data[n][0][t] ) + SQR( Data[n][1][t] );
         }

         memcpy( Cor + (size_t)PID*CUBE(PS1),             Data[n][3], BlockSize );
         if ( Phi != NULL )
         memcpy( Phi + (size_t)PID*CUBE(PS1),             Data[n][2], BlockSize );

         for (int t=0; t<CUBE(PS1); t++)  Pot[t] = Data[n][2][t] - C*Data[n][3][t];
      }
   } // for (size_t Begin=0; Begin<List.size(); Begin+=NMax)

} // FUNCTION : RestorePatch
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_RegridBegin / RegridActive / RegridMap / RegridValid / RegridOldPID / RegridUpdate / RegridEnd
// Description :  Create and remove patches on level FaLv+1 while most data on both levels are only stored on GPU
//
// Note        :  1. See ELBDM_GhostBlock_BeginStep(). CPU requires the data of
//                   (a) the parents of new patches and their siblings for the interpolation
//                   (b) the patches to be removed for recording their mass
//                   (c) the patches returned by GB_GetHostPatch() for the new distribution of patches
//                2. The patches on the son level that are not changed mostly keep their indices. All others are moved on GPU, and only
//                   the new patches are sent to GPU
//                3. Steps:
//                   RegridBegin()  : after ELBDM_WaveError_GPU() and before changing any patch --> (a) and (b)
//                   RegridMap()    : find the previous indices of all patches on the son level
//                   RegridValid()  : whether each real patch is stored on CPU; NULL --> all of them
//                   RegridOldPID() : previous index on the son level
//                   RegridUpdate() : (c), move patches, and send new patches. Invoked by ELBDM_KickCorr_Refine_End() for each level
//                                    after reallocating the arrays of the corrected kick
//                                    --> false: all data on this level are stored on CPU now
//                   RegridEnd()    : send the patches changed by ELBDM_RefineMass_End()
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_RegridBegin( const int FaLv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   const int SonLv = FaLv + 1;

   Regrid.FaLv = -1;
   Regrid.Cr1D     .clear();
   Regrid.Old      .clear();
   Regrid.RemovedFa.clear();

// both the wave function and potential must be complete on GPU
   for (int s=0; s<2; s++)
   {
      const int lv    = FaLv + s;
      const int PotSg = amr->PotSg[lv];

      Regrid.Active[s] = GB_SkipStale[lv];

      if ( !Regrid.Active[s] )   continue;

      CUAPI_GhostBlock_SetLevel( lv );

      Regrid.Son[s].clear();
      if ( GB_GetFlag( lv ).FixUp )    Regrid.Son[s] = GB_GetFlag( lv ).Son;

//    patches set by CPU have not been sent to GPU yet
      bool Complete = true;

      for (int Mode=1; Mode<=2; Mode++)
      {
         const int Slot = GB_FindPotSg( lv, PotSg, Mode );

         if ( Slot < 0  ||  !GB_Pot[lv].Extra[Slot].empty() )  Complete = false;
      }

      if (  !Complete  ||  !GB_RegridOnGPU( FaLv )  ||  GB_Psi[lv].State != 3  ||
            GB_Psi[lv].Cache != CUAPI_GhostBlock_CacheVersion()  ||
            GB_Psi[lv].N != amr->NPatchComma[lv][1]  ||  GB_Psi[lv].Hash != GB_GetFlag( lv ).Hash  )
      {
         ELBDM_GhostBlock_SyncHost( lv );
         Regrid.Active[s] = false;
      }
   }

   if ( !Regrid.Active[0]  &&  !Regrid.Active[1] )    return;

   Regrid.FaLv = FaLv;

   const int NFa  = amr->NPatchComma[FaLv ][1];
   const int NSon = amr->NPatchComma[SonLv][1];

   for (int PID=0; PID<NFa; PID++)
      if ( !amr->patch[0][FaLv][PID]->flag  &&  amr->patch[0][FaLv][PID]->son != -1 )  Regrid.RemovedFa.push_back( PID );

   if ( Regrid.Active[0] )
   {
      std::vector<char> &Valid = Regrid.Valid[0];
      std::vector<int>   List;

      Valid = GB_GetHostPatch( FaLv ).Need;

      for (int PID=0; PID<NFa; PID++)
      {
         const patch_t *Patch = amr->patch[0][FaLv][PID];

         if ( !Patch->flag  ||  Patch->son != -1 )    continue;

         for (int t=-1; t<26; t++)
         {
            const int P = ( t < 0 ) ? PID : Patch->sibling[t];

            if ( P >= 0  &&  P < NFa  &&  !Valid[P] )
            {
               List.push_back( P );
               Valid[P] = 1;
            }
         }
      }

      RestorePatch( FaLv, List, List, Regrid.Son[0] );
   }

   if ( Regrid.Active[1] )
   {
      std::vector<char> &Valid = Regrid.Valid[1];
      std::vector<int>   List;

      Valid = GB_GetHostPatch( SonLv ).Need;

      for (size_t t=0; t<Regrid.RemovedFa.size(); t++)
      {
         const int SonPID0 = amr->patch[0][FaLv][ Regrid.RemovedFa[t] ]->son;

         for (int PID=SonPID0; PID<SonPID0+8; PID++)
            if ( PID < NSon  &&  !Valid[PID] )
            {
               List.push_back( PID );
               Valid[PID] = 1;
            }
      }

      RestorePatch( SonLv, List, List, Regrid.Son[1] );

      Regrid.Cr1D.resize( NSon );

#     pragma omp parallel for schedule( static )
      for (int PID=0; PID<NSon; PID++)    Regrid.Cr1D[PID] = amr->patch[0][SonLv][PID]->PaddedCr1D;
   }
#  endif

} // FUNCTION : ELBDM_GhostBlock_RegridBegin



bool ELBDM_GhostBlock_RegridActive( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   return (  Regrid.FaLv >= 0  &&  ( lv == Regrid.FaLv || lv == Regrid.FaLv+1 )  &&  Regrid.Active[ lv - Regrid.FaLv ]  );
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_RegridActive



void ELBDM_GhostBlock_RegridMap( const int SonLv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( !ELBDM_GhostBlock_RegridActive( SonLv )  ||  SonLv != Regrid.FaLv+1 )    return;

   const int NOld = Regrid.Cr1D.size();
   const int NNew = amr->NPatchComma[SonLv][1];
   std::vector< std::pair<ulong,int> > Lost;    // patches that do not have the same indices anymore

   Regrid.Old.assign( NNew, -1 );

   for (int PID=0; PID<NOld; PID++)
   {
      if ( PID < NNew  &&  amr->patch[0][SonLv][PID]->PaddedCr1D == Regrid.Cr1D[PID] )
         Regrid.Old[PID] = PID;
      else
         Lost.push_back( std::make_pair( Regrid.Cr1D[PID], PID ) );
   }

   std::sort( Lost.begin(), Lost.end() );

   std::vector<char> Valid( NNew, 1 );

#  pragma omp parallel for schedule( static )
   for (int PID=0; PID<NNew; PID++)
   {
      if ( Regrid.Old[PID] < 0 )
      {
         const ulong Key = amr->patch[0][SonLv][PID]->PaddedCr1D;
         const size_t t  = std::lower_bound( Lost.begin(), Lost.end(), std::make_pair( Key, -1 ) ) - Lost.begin();

         if ( t < Lost.size()  &&  Lost[t].first == Key )   Regrid.Old[PID] = Lost[t].second;
      }

      if ( Regrid.Old[PID] >= 0 )   Valid[PID] = Regrid.Valid[1][ Regrid.Old[PID] ];
   }

   Regrid.Valid[1].swap( Valid );
#  endif

} // FUNCTION : ELBDM_GhostBlock_RegridMap



const char *ELBDM_GhostBlock_RegridValid( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   return (  ELBDM_GhostBlock_RegridActive( lv )  &&  amr->NPatchComma[lv][1] > 0  ) ? &Regrid.Valid[ lv - Regrid.FaLv ][0] : NULL;
#  else
   return NULL;
#  endif

} // FUNCTION : ELBDM_GhostBlock_RegridValid



int ELBDM_GhostBlock_RegridOldPID( const int PID )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   return Regrid.Old[PID];
#  else
   return -1;
#  endif

} // FUNCTION : ELBDM_GhostBlock_RegridOldPID



bool ELBDM_GhostBlock_RegridUpdate( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( !ELBDM_GhostBlock_RegridActive( lv ) )  return false;

   const bool   Son       = ( lv != Regrid.FaLv );
   const int    NReal     = amr->NPatchComma[lv][1];
   const int    NPatch    = amr->num[lv];
   const int    PotSg     = amr->PotSg[lv];
   const int    FluSg     = amr->FluSg[lv];
   const size_t BlockSize = CUBE(PS1)*sizeof(real);
   const int    Slot[2]   = { GB_FindPotSg( lv, PotSg, 1 ),
                              GB_FindPotSg( lv, PotSg, 2 ) };
   GhostBlockPsi_t &W     = GB_Psi[lv];
   GhostBlockPot_t &P     = GB_Pot[lv];
   std::vector<char> &Valid = Regrid.Valid[Son];

// either refined before the change or restored by RegridBegin()
   W.SonOnHost = true;

   CUAPI_GhostBlock_SetLevel( lv );

   if ( NReal == 0 )
   {
      Regrid.Active[Son] = false;
      GB_SkipStale[lv]      = false;
      W.State            = 0;
      GB_SetKeepCache();
      return false;
   }

   if ( Slot[0] < 0  ||  Slot[1] < 0 )    Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d) !!\n", lv );


// 1. enlarge the arrays if necessary. Store all data on CPU if there is not enough memory
   const bool OnGPU = (  CUAPI_GhostBlock_Grow( GB_WAVEPSI,       2*NReal*BlockSize )  &&
                         CUAPI_GhostBlock_Grow( GB_LVPHI+Slot[0], NPatch*GB_PACKED_SIZE*sizeof(real) )  &&
                         CUAPI_GhostBlock_Grow( GB_LVPHI+Slot[1], NPatch*GB_PACKED_SIZE*sizeof(real) )  );


// 2. copy the patches required by CPU
   const std::vector<char> &Need = GB_GetHostPatch( lv ).Need;
   std::vector<int> List, Source;

   for (int PID=0; PID<NReal; PID++)
   {
      if ( Valid[PID]  ||  ( OnGPU && !Need[PID] ) )  continue;

      List  .push_back( PID );
      Source.push_back( ( Son ) ? Regrid.Old[PID] : PID );
      Valid[PID] = 1;
   }

   RestorePatch( lv, List, Source, Regrid.Son[Son] );

   if ( !OnGPU )
   {
      Regrid.Active[Son] = false;
      GB_SkipStale[lv]      = false;
      W.State            = 0;
      GB_SetKeepCache();
      return false;
   }


// 3. son level: move patches and send the new ones
   if ( Son )
   {
      std::vector<int> New;

      List.clear();

      for (int PID=0; PID<NReal; PID++)
      {
         const int Old = Regrid.Old[PID];

         if      ( Old < 0    )  New.push_back( PID );
         else if ( Old != PID )  {  List.push_back( PID );  List.push_back( Old );  }
      }

      if ( !List.empty() )
      {
         if (  !CUAPI_GhostBlock_Allocate( GB_STAGEIDX, List.size()*sizeof(int) )  )
            Aux_Error( ERROR_INFO, "not enough GPU memory (lv %d) --> set the environment variable GAMER_REGRID_GPU to 0 !!\n", lv );

         CUAPI_Synchronize();

         memcpy( CUAPI_GhostBlock_Host( GB_STAGEIDX ), &List[0], List.size()*sizeof(int) );

         CUAPI_GhostBlock_Send( GB_STAGEIDX, 0, List.size()*sizeof(int) );
         CUAPI_GhostBlock_Move( List.size()/2, GB_WAVEPSI,       2 );
         CUAPI_GhostBlock_Move( List.size()/2, GB_LVPHI+Slot[0], 1 );
         CUAPI_GhostBlock_Move( List.size()/2, GB_LVPHI+Slot[1], 1 );
      }

      const real *Cor = ELBDM_KickCorr_GetArray( lv, PotSg, 2 );
      const real  C   = (real)ELBDM_KickCorr_GetCoeff( lv, PotSg );
      const int   NMax = 4096;

      for (size_t Begin=0; Begin<New.size(); Begin+=NMax)
      {
         const std::vector<int> Part( New.begin()+Begin, New.begin()+MIN( Begin+NMax, New.size() ) );

         const bool Success = (
            GB_SendBlock( GB_WAVEPSI,       Part, 0, 2, 2, [&]( const int PID, real *Data )
                          {  memcpy( Data, amr->patch[FluSg][lv][PID]->fluid[REAL], 2*BlockSize );  } )  &&
            GB_SendBlock( GB_LVPHI+Slot[0], Part, 0, 1, 1, [&]( const int PID, real *Data )
                          {
                             const real *Pot = amr->patch[PotSg][lv][PID]->pot[0][0];
                             for (int t=0; t<CUBE(PS1); t++)  Data[t] = Pot[t] + C*Cor[ (size_t)PID*CUBE(PS1) + t ];
                          } )  &&
            GB_SendBlock( GB_LVPHI+Slot[1], Part, 0, 1, 1, [&]( const int PID, real *Data )
                          {  memcpy( Data, Cor + (size_t)PID*CUBE(PS1), BlockSize );  } )  );

         if ( !Success )
            Aux_Error( ERROR_INFO, "not enough GPU memory (lv %d) --> set the environment variable GAMER_REGRID_GPU to 0 !!\n", lv );
      }

      W.N    = NReal;
      W.Hash = GB_GetFlag( lv ).Hash;
      W.Dirty.assign( NReal, 0 );

      GB_Slot[lv].NWaveDens = -1;
   } // if ( Son )


// 4. only the data at the current time are still valid. The buffer patches must be updated
   for (int m=0; m<GB_NSLOT; m++)
   {
      P.Epoch[m] = 0;
      P.Extra[m].clear();

      if ( m != Slot[0]  &&  m != Slot[1] )  {  P.RealEpoch[m] = 0;  P.Pending[m] = false;  }
   }

   return true;

#  else

   return false;

#  endif

} // FUNCTION : ELBDM_GhostBlock_RegridUpdate



void ELBDM_GhostBlock_RegridEnd( const int FaLv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( Regrid.FaLv < 0 )  return;

   if ( Regrid.Active[0] )
   {
      const int FluSg = amr->FluSg[FaLv];

      CUAPI_GhostBlock_SetLevel( FaLv );

      if (  !GB_SendBlock( GB_WAVEPSI, Regrid.RemovedFa, 0, 2, 2, [&]( const int PID, real *Data )
                           {  memcpy( Data, amr->patch[FluSg][FaLv][PID]->fluid[REAL], 2*CUBE(PS1)*sizeof(real) );  } )  )
         Aux_Error( ERROR_INFO, "not enough GPU memory (lv %d) --> set the environment variable GAMER_REGRID_GPU to 0 !!\n", FaLv );
   }

   Regrid.FaLv = -1;
   CUAPI_Synchronize();
#  endif

} // FUNCTION : ELBDM_GhostBlock_RegridEnd



#endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )
