#include "GAMER.h"

#if ( MODEL == ELBDM  &&  defined GRAVITY )

#include "ELBDM_GhostBlock.h"

// Solve the Poisson equation and update the potential on GPU (OPT__GHOST_BLOCK >= 2)


#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
// copy the target patches from GPU to CPU
void GB_ReceiveRange( const int ID, const size_t BlockSize, const std::vector< std::pair<int,int> > &Range, void *Target )
{

// correction of the kick: GPU must convert it to the original values first
   const int NMax = 4096;

   if (  GB_IS_PACKED( ID )  &&  !CUAPI_GhostBlock_Allocate( GB_STAGE, NMax*BlockSize )  )
      Aux_Error( ERROR_INFO, "not enough GPU memory !!\n" );

   for (size_t t=0; t<Range.size(); t++)
   {
      if ( !GB_IS_PACKED( ID ) )
         CUAPI_GhostBlock_ReceiveRange( ID, Range[t].first*BlockSize, ( Range[t].second - Range[t].first )*BlockSize,
                                        (char*)Target + Range[t].first*BlockSize );
      else
         for (int B=Range[t].first; B<Range[t].second; B+=NMax)
         {
            const int N = MIN( NMax, Range[t].second - B );

            CUAPI_GhostBlock_Unpack( N, GB_STAGE, ID, B );
            CUAPI_GhostBlock_ReceiveRange( GB_STAGE, 0, N*BlockSize, (char*)Target + B*BlockSize );
         }
   }

   CUAPI_Synchronize();

} // FUNCTION : GB_ReceiveRange



// nearest parent patches of the target patches --> see CUFLU_ELBDM_GhostBlock_UpdateFar()
void GB_SetFarList( const int lv, const std::vector<int> &Far, const std::vector<int> &FaIdx )
{

   const int FaLv    = lv - 1;
   int (*h_List)[10] = (int (*)[10])CUAPI_GhostBlock_Host( GB_LIST );

#  pragma omp parallel for schedule( static )
   for (int t=0; t<(int)Far.size(); t++)
   {
      const int PID     = Far[t];
      const int LocalID = PID%8;
      const int FaPID   = amr->patch[0][lv][ PID-LocalID ]->father;
      const int Oct[3]  = { TABLE_02( LocalID, 'x', 0, 1 ), TABLE_02( LocalID, 'y', 0, 1 ), TABLE_02( LocalID, 'z', 0, 1 ) };

      h_List[t][0] = PID;
      h_List[t][1] = Oct[0] + 2*Oct[1] + 4*Oct[2];

//    eight nearest parent patches
      for (int n=0; n<8; n++)
      {
         int m[3];
         for (int d=0; d<3; d++)    m[d] = ( (n>>d)&1 ) ? 2*Oct[d] : 1;

         const int s = GB_SibID[ m[2] ][ m[1] ][ m[0] ];

         h_List[t][2+n] = FaIdx[ ( s == 999 ) ? FaPID : amr->patch[0][FaLv][FaPID]->sibling[s] ];
      }
   }

} // FUNCTION : GB_SetFarList



//-------------------------------------------------------------------------------------------------------
// Function    :  PrepareDensity
// Description :  Compute the density of all ghost blocks next to a fluid level
//
// Note        :  1. Only for the Poisson solver. Same interpolation scheme as in ELBDM_GhostBlock_PreparePsi() on wave levels and as
//                   in the Poisson solver without ghost blocks on fluid levels
//
// Parameter   :  lv      : Target level
//                Time_t  : Target time
//                FluidLv : Whether the target level uses the fluid scheme
//                Dens    : Array to store the results
//-------------------------------------------------------------------------------------------------------
static void PrepareDensity( const int lv, const double Time_t, const bool FluidLv, real Dens[][ CUBE(PS1) ] )
{

   const GhostBlock_t &GB = GhostBlock[lv];
   const int FaLv = lv - 1;
   const int Sg0  = amr->FluSg[FaLv];
   const IntScheme_t IntScheme = ( FluidLv ) ? OPT__RHO_INT_SCHEME : OPT__FLU_INT_SCHEME;
   bool IntTime;
   int  Sg, Sg_IntT;
   real Weighting, Weighting_IntT;

   SetTempIntPara( FaLv, Sg0, Time_t, amr->FluSgTime[FaLv][Sg0], amr->FluSgTime[FaLv][1-Sg0], IntTime, Sg, Sg_IntT,
                   Weighting, Weighting_IntT );

// OPT__POT_SYNC_SKIP: only prepare the blocks required by the target patch groups
   std::vector<char> Required;

   if ( ELBDM_GhostBlock_Subset != NULL )
   {
      Required.assign( GB.NCF, 0 );

      for (size_t t=0; t<ELBDM_GhostBlock_Subset->size(); t++)
      for (int n=0; n<GB_NTABLE; n++)
      {
         const int Block = GB.Table[ (long)( (*ELBDM_GhostBlock_Subset)[t]/8 )*GB_NTABLE + n ];
         if ( Block >= GB.NPatch )  Required[ Block-GB.NPatch ] = 1;
      }
   }

#  pragma omp parallel for schedule( runtime )
   for (int t=0; t<GB.NCF; t++)
   {
      if ( !Required.empty()  &&  !Required[t] )   continue;

      const bool Mono[1] = { true };
      real Crs[ CUBE(GB_CRS_NXT) ], Crs_IntT[ CUBE(GB_CRS_NXT) ], Safe[ CUBE(PS1) ];

      GB_GatherCoarse( FaLv, GB.CF_PID[t], GB.CF_Oct[t], Sg, DENS, Crs );

      if ( IntTime )
      {
         GB_GatherCoarse( FaLv, GB.CF_PID[t], GB.CF_Oct[t], Sg_IntT, DENS, Crs_IntT );

         for (int n=0; n<CUBE(GB_CRS_NXT); n++)    Crs[n] = Weighting*Crs[n] + Weighting_IntT*Crs_IntT[n];
      }

      GB_InterpolateBlock( Crs, Dens[t], 1, IntScheme, Mono );

//    replace unphysical results by monotonic interpolation (see InterpolateGhostZone())
      bool Bad = false;
      for (int n=0; n<CUBE(PS1); n++)  if (  !( Dens[t][n] >= (real)0.0 )  )   Bad = true;

      if ( Bad )
      {
         GB_InterpolateBlock( Crs, Safe, 1, INT_CQUAD, Mono );

         for (int n=0; n<CUBE(PS1); n++)
            if (  !( Dens[t][n] >= (real)0.0 )  )  Dens[t][n] = ( Safe[n] >= (real)0.0 ) ? Safe[n] : (real)0.0;
      }
   } // for (int t=0; t<GB.NCF; t++)

} // FUNCTION : PrepareDensity



//-------------------------------------------------------------------------------------------------------
// Function    :  FindRequired
// Description :  Find the patches and ghost blocks required for updating the patch groups in ELBDM_GhostBlock_Subset
//
// Note        :  1. Only the blocks in the block tables of these groups are accessed by the Poisson solver
//                2. Ghost block t is stored in the element NPatch+t
//
// Parameter   :  lv       : Target level
//                Required : Whether each block is required (output)
//                Range    : List of [first block, end block) covering all required blocks, for transferring data to GPU (output)
//                           --> Neighboring ranges are merged to reduce the number of transfers
//-------------------------------------------------------------------------------------------------------
static void FindRequired( const int lv, std::vector<char> &Required, std::vector< std::pair<int,int> > &Range )
{

   const GhostBlock_t &GB = GhostBlock[lv];
   const int MaxGap = 64;
   const int NBlock = GB.NPatch + GB.NCF;

   Required.assign( NBlock, 0 );
   Range.clear();

#  pragma omp parallel for schedule( static )
   for (int t=0; t<(int)ELBDM_GhostBlock_Subset->size(); t++)
   {
      const int *Table = GB.Table + (long)( (*ELBDM_GhostBlock_Subset)[t]/8 )*GB_NTABLE;

      for (int n=0; n<GB_NTABLE; n++)
         if ( Table[n] >= 0  &&  Table[n] < NBlock )
#           pragma omp atomic write
            Required[ Table[n] ] = 1;
   }

   for (int B=0; B<NBlock; B++)
   {
      if ( Required[B] )   GB_AddRange( Range, B, B+1, MaxGap );
   }

} // FUNCTION : FindRequired



//-------------------------------------------------------------------------------------------------------
// Function    :  SendCoarseDens
// Description :  Compute the density in the ghost blocks next to a fluid level with GPU
//
// Note        :  1. Same as PrepareDensity()
//                2. INT_CQUAD and synchronized levels only
//
// Return      :  true/false: success/must use CPU
//-------------------------------------------------------------------------------------------------------
static bool SendCoarseDens( const int lv, const double Time_t, const bool FluidLv )
{

   const GhostBlock_t     &GB = GhostBlock[lv];
   const GhostBlockSlot_t &SL = GB_Slot   [lv];
   const int    FaLv          = lv - 1;
   const int    FluSg         = amr->FluSg[FaLv];
   const size_t BlockSize     = CUBE(PS1)*sizeof(real);

   if ( ( ( FluidLv ) ? OPT__RHO_INT_SCHEME : OPT__FLU_INT_SCHEME ) != INT_CQUAD  ||  OPT__GHOST_BLOCK < 3  ||
        !Mis_CompareRealValue( Time_t, amr->FluSgTime[FaLv][FluSg], NULL, false )  ||  GB_Mid[FaLv].State == 1  ||
        !CUAPI_GhostBlock_Allocate( GB_CRSDENS, SL.NSlot*BlockSize )  )    return false;

   GB_PackAndSend( GB_CRSDENS, BlockSize, 0, SL.NSlotPsi, [&]( const int n, real *Data )
      {
         if ( amr->patch[FluSg][FaLv][ SL.PID[n] ]->fluid != NULL )
            memcpy( Data, amr->patch[FluSg][FaLv][ SL.PID[n] ]->fluid[DENS], BlockSize );
      } );

   CUAPI_GhostBlock_InterpolateDens( GB.NCF, GB.NPatch, (real)INT_MONO_COEFF );

   return true;

} // FUNCTION : SendCoarseDens
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_AverageDensity
// Description :  Compute the density averaged over 2^3 cells of the target patches with GPU
//
// Note        :  Must be invoked right after the wave solver
//
// Parameter   :  lv   : Target refinement level
//                List : Target patches
//                Old  : Also compute the density at the beginning of the step
//
// Return      :  Average density of each patch at the beginning and end of the step; NULL --> not available
//-------------------------------------------------------------------------------------------------------
const real *ELBDM_GhostBlock_AverageDensity( const int lv, const std::vector<int> &List, const bool Old )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   const int N = List.size();

   CUAPI_GhostBlock_SetLevel( lv );

   if (  !GB_HasWaveDens( lv )  ||
         !CUAPI_GhostBlock_Allocate( GB_AVERAGE, (size_t)N*2*CUBE(PS1/2)*sizeof(real) )  ||
         !CUAPI_GhostBlock_Allocate( GB_LIST,    N*sizeof(int) )  )   return NULL;

   if ( N > 0 )
   {
      memcpy( CUAPI_GhostBlock_Host( GB_LIST ), &List[0], N*sizeof(int) );
      CUAPI_GhostBlock_Send( GB_LIST, 0, N*sizeof(int) );
   }

   CUAPI_GhostBlock_Average( N, Old, GB_Slot[lv].DensFromPsi );

   return (const real *)CUAPI_GhostBlock_Host( GB_AVERAGE );
#  else
   return NULL;
#  endif

} // FUNCTION : ELBDM_GhostBlock_AverageDensity



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_PrepareFar / UpdateFar
// Description :  Update the potential in the far patches with GPU (see UpdateFar() in ELBDM_PotSync.cpp)
//
// Note        :  1. PrepareFar() : send the potential to GPU at the beginning of a step if it is not there yet
//                   --> The potential in the far patches does not change until UpdateFar() is invoked
//                2. Phi is only updated on CPU for the patches specified by GB_GetHostPatch()
//
// Parameter   :  lv    : Target refinement level
//                Far   : Far patches
//                FaIdx : Indices of the parent patches in Delta[]
//                NFa   : Number of parent patches in Delta[]
//                Delta : Change of the parent-level potential
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_PrepareFar( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   CUAPI_GhostBlock_SetLevel( lv );

   return (  ELBDM_KickCorr_EnsurePhi( lv, amr->PotSg[lv] )  &&  GB_LoadPot( lv, amr->PotSg[lv], 1 ) >= 0  );
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_PrepareFar



void ELBDM_GhostBlock_UpdateFar( const int lv, const std::vector<int> &Far, const std::vector<int> &FaIdx, const int NFa,
                                 const real *Delta )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   const int    N         = Far.size();
   const size_t BlockSize = CUBE(PS1)*sizeof(real);

   CUAPI_GhostBlock_SetLevel( lv );

   if (  GB_FindPotSg( lv, amr->PotSg[lv], 1 ) != 0  ||
         !CUAPI_GhostBlock_Allocate( GB_DELTA, NFa*BlockSize )  ||  !CUAPI_GhostBlock_Allocate( GB_LIST, (size_t)N*10*sizeof(int) )  )
      Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d) !!\n", lv );

   GB_SetFarList( lv, Far, FaIdx );

   if ( NFa > 0 )
   memcpy( CUAPI_GhostBlock_Host( GB_DELTA ), Delta, NFa*BlockSize );

   CUAPI_GhostBlock_Send( GB_DELTA, 0, NFa*BlockSize );
   CUAPI_GhostBlock_Send( GB_LIST,  0, (size_t)N*10*sizeof(int) );
   CUAPI_GhostBlock_UpdateFar( N, GB_DELTA, -1 );
#  endif

} // FUNCTION : ELBDM_GhostBlock_UpdateFar



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_MaxPot
// Description :  Compute the maximum potential in each real patch with GPU
//
// Note        :  Same cells as GetMaxPot() in ELBDM_GetTimeStep_Gravity.cpp
//
// Return      :  Maximum potential of all real patches; NULL --> must use CPU
//-------------------------------------------------------------------------------------------------------
const real *ELBDM_GhostBlock_MaxPot( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   const int NReal = amr->NPatchComma[lv][1];
   const int PotSg = amr->PotSg[lv];

   if ( OPT__GHOST_BLOCK < 3  ||  lv == 0  ||  NReal == 0  ||  PS1 != 8 )  return NULL;

   const int Slot0 = GB_FindPotSg( lv, PotSg, 1 );
   const int Slot  = GB_FindPotSg( lv, PotSg, 2 );

   if ( Slot0 < 0  ||  Slot < 0  ||  !GB_Pot[lv].Extra[Slot0].empty()  ||  !GB_Pot[lv].Extra[Slot].empty() )   return NULL;

   CUAPI_GhostBlock_SetLevel( lv );

   if (  !CUAPI_GhostBlock_Allocate( GB_MAXPOT,  NReal*sizeof(real) )  ||
         !CUAPI_GhostBlock_Allocate( GB_MAXMASK, NReal*sizeof(int)  )  )  return NULL;

// cells to be considered in units of 4^3 cells --> same criterion as GetMaxPot()
   static std::vector<int> Version( NLEVEL, -1 );

   if ( Version[lv] != GB_GridVersion )
   {
      CUAPI_Synchronize();

      int *h_Mask = (int *)CUAPI_GhostBlock_Host( GB_MAXMASK );

#     pragma omp parallel for schedule( static )
      for (int PID=0; PID<NReal; PID++)
      {
         int Mask = 0;

         if ( !OPT__FIXUP_RESTRICT  ||  amr->patch[0][lv][PID]->son == -1 )   Mask = 255;
         else
         for (int s=0; s<26; s++)
         {
            const int SibPID = amr->patch[0][lv][PID]->sibling[s];

            if ( SibPID < 0  ||  amr->patch[0][lv][SibPID]->son != -1 )    continue;

            if ( !OPT__DT_GRAVITY_LEAF )
            {
               Mask = 255;
               break;
            }

            for (int k=TABLE_01( s, 'z', 0, 0, 1 ); k<=TABLE_01( s, 'z', 0, 1, 1 ); k++)
            for (int j=TABLE_01( s, 'y', 0, 0, 1 ); j<=TABLE_01( s, 'y', 0, 1, 1 ); j++)
            for (int i=TABLE_01( s, 'x', 0, 0, 1 ); i<=TABLE_01( s, 'x', 0, 1, 1 ); i++)
               Mask |= 1<<( i + 2*j + 4*k );
         }

         h_Mask[PID] = Mask;
      }

      CUAPI_GhostBlock_Send( GB_MAXMASK, 0, NReal*sizeof(int) );

      Version[lv] = GB_GridVersion;
   }

   CUAPI_GhostBlock_MaxPot( GB_LVPHI+Slot, (real)ELBDM_KickCorr_GetCoeff( lv, PotSg ), NReal );

   return (const real *)CUAPI_GhostBlock_Host( GB_MAXPOT );
#  else
   return NULL;
#  endif

} // FUNCTION : ELBDM_GhostBlock_MaxPot



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_SendDensityToGPU
// Description :  Send the updated density to GPU for the matrix Poisson solver (POT_STENCIL_ORDER = 6)
//
// Note        :  1. The other required data, namely, the potential at the beginning of the step and the coarse patches, are on GPU
//                   already since ELBDM_GhostBlock_SendToGPU() has been invoked for the fluid solver in the same step
//
// Parameter   :  lv      : Target level
//                TimeNew : Time of the density
//                TimeOld : Beginning of the step
//
// Return      :  false --> data not available
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_SendDensityToGPU( const int lv, const double TimeNew, const double TimeOld )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )

   if ( OPT__GHOST_BLOCK < 2 )   return false;

   real WO0, WN0, WO1, WN1;
   int  IntTime;

// data sent for the fluid solver, or for the first Poisson equation of OPT__ELBDM_KICK_CORR
   if (  !ELBDM_GhostBlock_OnGPU( lv, TimeOld )  ||  !GB_Dev.PotReady  ||
         ( IntTime = GB_GetWeight( TimeNew, WO0, WN0 ) ) < 0  ||  GB_GetWeight( TimeOld, WO1, WN1 ) < 0  )
   {
//    OPT__POT_SYNC_LV: the data on the parent level at the new time were not available for the fluid solver
      if ( !GhostBlock[lv].TableReady )   ELBDM_GhostBlock_SetTable( lv );

      if (  !GB_SendToGPU( lv, TimeNew, true, TimeOld )  )  return false;

      IntTime = GB_GetWeight( TimeNew, WO0, WN0 );
      GB_GetWeight( TimeOld, WO1, WN1 );
   }

   const GhostBlock_t &GB = GhostBlock[lv];
   const size_t BlockSize = CUBE(PS1)*sizeof(real);
   const int    FluSg     = amr->FluSg[lv];

   if (  !Mis_CompareRealValue( TimeNew, amr->FluSgTime[lv][FluSg], NULL, false )  )    return false;

// ghost blocks next to a fluid level
// --> only the density is required on fluid levels and in the middle of a step on wave levels (OPT__POT_SYNC_SKIP)
#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   const bool FluidLv  = !amr->use_wave_flag[lv];
#  else
   const bool FluidLv  = false;
#  endif
   const bool OnGPU    = ( GB_Dev.FaWave  ||  ( GB_Dev.FaFluid && !FluidLv ) );
   const bool DensOnly = ( OPT__GHOST_BLOCK >= 3  &&  !OnGPU  &&  ( FluidLv || ELBDM_GhostBlock_Subset != NULL )  );

   if ( !OnGPU  &&  !DensOnly  &&  !ELBDM_GhostBlock_PreparePsi( lv, TimeNew ) )  return false;

// OPT__ELBDM_KICK_CORR: the potential includes the correction and must be sent again
//    PoiOnly  : the original potential has not been sent
//    ShareWork: the original potential will be overwritten
   const bool KickCorr = ( ELBDM_KickCorr_Mode != 0  ||  GB_Dev.PoiOnly  ||  CUAPI_GhostBlock_ShareWork() );
   const bool Correct  = ( ELBDM_KickCorr_Mode == 2 );

// --> same size as GB_KICKSRC, which may share the same memory and is allocated after storing the old potential
   if ( KickCorr  &&  !CUAPI_GhostBlock_Allocate( GB_OLDPOT, ( GB.NPatch + GB.NCF )*BlockSize ) )
   {
      GB_WarnMemory( lv, GB.NPatch+GB.NCF );
      return false;
   }

// only send the required patches when updating a part of all patch groups
   static std::vector<char> Required;
   static std::vector< std::pair<int,int> > Range;

   const bool UseSubset = ( OPT__GHOST_BLOCK >= 3  &&  ELBDM_GhostBlock_Subset != NULL  &&  !Correct );

   if ( UseSubset )  FindRequired( lv, Required, Range );
   else
   {
      Range.clear();
      Range.push_back( std::make_pair( 0, GB.NPatch+GB.NCF ) );
   }

   const bool DensGPU = ( DensOnly  &&  !Correct  &&  SendCoarseDens( lv, TimeNew, FluidLv ) );

// density of the ghost blocks computed by CPU
   real (*CFDens)[ CUBE(PS1) ] = NULL;

   if ( DensOnly  &&  !Correct  &&  !DensGPU )
   {
      CFDens = new real [ MAX( GB.NCF, 1 ) ][ CUBE(PS1) ];

      PrepareDensity( lv, TimeNew, FluidLv, CFDens );
   }

// --> density of the ghost blocks next to a wave level will be computed by GPU
   const int NBlockSend = ( ( OnGPU || DensGPU ) && !Correct ) ? GB.NPatch : GB.NPatch+GB.NCF;

// density computed by the wave solver is on GPU already except for the refined patches (see ELBDM_CoveredDensity() and
// ELBDM_PotSync_Solve()) and buffer patches
   GhostBlockSlot_t &SL = GB_Slot[lv];
   std::vector< std::pair<int,int> > DensRange = Range;
   bool HasDens = UseSubset;
   bool Covered = false;

   if ( ELBDM_GhostBlock_Subset == NULL  &&  !Correct )
   {
      const int NReal = amr->NPatchComma[lv][1];

      if ( OPT__GHOST_BLOCK >= 3  &&  GB_HasWaveDens( lv ) )
      {
         GB_LoadWaveDens( lv );

         DensRange.clear();

         const std::vector<char> &Son = GB_GetFlag( lv ).Son;

//       density of the refined patches is also computed by GPU
         Covered = ( GB_SkipNow[lv]  &&  GB_GetFlag( lv ).FixUp );

         for (int PID=0; PID<NReal && !Covered; PID++)
         {
            if ( Son[PID] )   GB_AddRange( DensRange, PID, PID+1, ( GB_SkipNow[lv] ) ? 0 : 8 );
         }

         DensRange.push_back( std::make_pair( NReal, GB.NPatch+GB.NCF ) );

         HasDens = true;
      }

      SL.NWaveDens = -1;
   }

// density of the real patches has not been stored on CPU
   if ( GB_SkipNow[lv]  &&  !Correct  &&  !HasDens  &&  GB_Mid[lv].State != 1 )   return false;

// interpolation in time on GPU: CPU only sends the ghost blocks
   const bool UseMid   = ( !Correct  &&  GB_Mid[lv].State == 1 );
   const int  DensSkip = ( UseMid ) ? GB.NPatch : 0;

   if ( UseMid )
   {
      GB_MidDens( lv, false );

      if (  GB.NPatch > amr->NPatchComma[lv][1]  &&  !GB_FillBuffer( lv, GB_DENS, 0, 1, 1 )  )
         Aux_Error( ERROR_INFO, "cannot fill the buffer patches on GPU (lv %d) !!\n", lv );
   }

   GB_PackAndSendRange( GB_DENS, 1, DensRange, DensSkip, NBlockSend, [&]( const int B, real *Data )
         {
            if ( Correct )
               memcpy( Data, ELBDM_KickCorr_Block[B], BlockSize );

            else if ( B < GB.NPatch )
            {
               if (  amr->patch[FluSg][lv][B]->fluid != NULL  &&  ( !UseSubset || Required[B] )  )
                  memcpy( Data, amr->patch[FluSg][lv][B]->fluid[DENS], BlockSize );
            }

            else if ( DensOnly )
               memcpy( Data, CFDens[ B - GB.NPatch ], BlockSize );

            else
            {
               const real *R = GB.Psi[ B-GB.NPatch ][0];
               const real *I = GB.Psi[ B-GB.NPatch ][1];

               for (int n=0; n<CUBE(PS1); n++)  Data[n] = SQR( R[n] ) + SQR( I[n] );
            }
         } );

   if ( Covered  &&  !UseMid )   GB_LoadCoveredDens( lv );

   delete [] CFDens;

   if ( !Correct  &&  ( !UseSubset || UseMid ) )   GB_KeepNewDens( lv, TimeNew );

   if ( !Correct )
   CUAPI_GhostBlock_Interpolate( GB.NCF, GB.NPatch, IntTime, WN0, GB_Dev.EtaDt, GB_Dev.Kin, OPT__ELBDM_KDK, WO0, WN0, false,
                                 false, OnGPU, false, GB_Dev.FaFluid );

   if ( !Correct  &&  OnGPU  &&  GB_Dev.FaFluid )  GB_FixBadBlock( lv, GB_Dev.CrsFluSg, WO0, WN0, true );

   if ( KickCorr )
   {
//    --> must be done after CUAPI_GhostBlock_Interpolate(), which has finished using the original potential
      const int PotSg = (  Mis_CompareRealValue( TimeOld, amr->PotSgTime[lv][ amr->PotSg[lv] ], NULL, false )  )
                        ? amr->PotSg[lv] : 1-amr->PotSg[lv];

//    --> transfer the data directly if they are stored in a single array
      const bool Sent = (  ELBDM_KickCorr_Mode != 0  &&  GB_SendOldPot( lv, PotSg, ELBDM_KickCorr_Mode, Range )  );

      if (  !Sent  &&  !ELBDM_KickCorr_HostValid( lv, PotSg, ELBDM_KickCorr_Mode )  )
         Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d, Sg %d, Mode %d) !!\n", lv, PotSg, ELBDM_KickCorr_Mode );

      if ( !Sent )
      GB_PackAndSendRange( GB_OLDPOT, 1, Range, 0, GB.NPatch, [&]( const int PID, real *Data )
            {
               real Work[ CUBE(PS1) ];

               if (  amr->patch[PotSg][lv][PID]->pot != NULL  &&  ( !UseSubset || Required[PID] )  )
                  memcpy( Data, ELBDM_KickCorr_GetPot( lv, PotSg, PID, Work ), BlockSize );
            } );

      GB_SendCoarsePot( lv, ELBDM_KickCorr_Mode );
   }

// all streams of the Poisson solver use the arrays sent above by a single stream
// --> must wait for the end of these transfers since different streams are not synchronized with each other
   CUAPI_Synchronize();

   GhostBlock_OldPot     = KickCorr;
   GhostBlock_NPatch     = GB.NPatch;
   GhostBlock_PotPara[0] = WO0;
   GhostBlock_PotPara[1] = WN0;
   GhostBlock_PotPara[2] = WO1;
   GhostBlock_PotPara[3] = WN1;
   GhostBlock_PotPara[4] = AveDensity_Init;

   return true;

#  else

   return false;

#  endif

} // FUNCTION : ELBDM_GhostBlock_SendDensityToGPU



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_Poisson
// Description :  Solve the Poisson equation with the matrix Poisson solver entirely on GPU
//
// Note        :  1. For OPT__GHOST_BLOCK = 3. Invoked by Poi_MatrixSolver()
//                2. Each patch is only sent once, and only the potential inside the patches is sent back
//                3. Also support fluid levels
//                4. OPT__ELBDM_KICK_CORR: the source term of the second Poisson equation (ELBDM_KickCorr_Mode = 2) is computed on
//                   GPU as well. It relies on the data sent for the first Poisson equation. The buffer patches must have been updated
//                   in between.
//                5. All ranks return the same value
//
// Parameter   :  lv         : Target level
//                TimeNew    : Target time
//                TimeOld    : Time of the potential in the previous step
//                SaveSg_Pot : Sandglass to store the potential
//                Const      : (Coefficient in front of the RHS in the Poisson eq.)*dh^2
//
// Return      :  false --> not applicable; nothing has been done
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_Poisson( const int lv, const double TimeNew, const double TimeOld, const int SaveSg_Pot, const double Const )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK  &&  RHO_NXT == 16  &&  !defined PARTICLE )

   if ( OPT__GHOST_BLOCK < 3  ||  !GB_IsEnabled( lv, true )  ||  OPT__EXT_POT )   return false;

   const bool   KickCorr  = ( ELBDM_KickCorr_Mode == 2 );
   const size_t BlockSize = CUBE(PS1)*sizeof(real);
   const int    NReal     = amr->NPatchComma[lv][1];
   const std::vector<int> *Subset = ELBDM_GhostBlock_Subset;

   GhostBlockSlot_t &SL = GB_Slot[lv];
   int Success, Success_AllRank;


// 1. send data to GPU
   if ( !KickCorr )
      Success = ELBDM_GhostBlock_SendDensityToGPU( lv, TimeNew, TimeOld );
   else
      Success = ( GB_Dev.Ready  &&  GB_Dev.lv == lv  &&  GB_Dev.NewPotLv == lv  &&  GB_Dev.NewPotTime == TimeNew  &&  Subset == NULL );

   const GhostBlock_t &GB = GhostBlock[lv];
   const int NPG = ( Subset == NULL ) ? NReal/8 : Subset->size();

   const int SendSuccess = Success;

   Success = Success  &&  CUAPI_GhostBlock_Allocate( GB_GROUP,  (size_t)NPG*sizeof(int) )
                      &&  CUAPI_GhostBlock_Allocate( GB_NEWPOT, GB.NPatch*BlockSize );
   if ( KickCorr )
   Success = Success  &&  CUAPI_GhostBlock_Allocate( GB_KICKSRC, ( GB.NPatch + GB.NCF )*BlockSize )
                      &&  CUAPI_GhostBlock_Allocate( GB_CRSDENS, SL.NSlot*BlockSize )
                      &&  CUAPI_GhostBlock_Allocate( GB_BLKNBR,  (size_t)GB.NPatch*27*sizeof(int) )
                      &&  CUAPI_GhostBlock_Allocate( GB_BLKLIST, (size_t)( GB.NPatch + GB.NCF )*sizeof(int) );

   if ( SendSuccess  &&  !Success )    GB_WarnMemory( lv, GB.NPatch+GB.NCF );

   MPI_Allreduce( &Success, &Success_AllRank, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD );

   if ( !Success_AllRank )
   {
      GB_Dev.Ready = false;
      return false;
   }

   int *h_Group = (int *)CUAPI_GhostBlock_Host( GB_GROUP );
   for (int t=0; t<NPG; t++)  h_Group[t] = ( Subset == NULL ) ? t : (*Subset)[t]/8;

   CUAPI_GhostBlock_Send( GB_GROUP, 0, (size_t)NPG*sizeof(int) );


// 2. source term of the correction
   if ( KickCorr )
   {
      const int FaLv = lv - 1;

//    2-1. sibling patches of all patches adjacent to real patches (including themselves)
//         --> see the note of ELBDM_KickCorr_PrepareBlock()
      if ( SL.BlkVersion != GB_GridVersion )
      {
         int  (*h_BlkNbr)[27] = (int (*)[27])CUAPI_GhostBlock_Host( GB_BLKNBR  );
         int   *h_BlkList     = (int  *     )CUAPI_GhostBlock_Host( GB_BLKLIST );
         char  *Valid         = new char [ MAX( GB.NPatch, 1 ) ];

#        pragma omp parallel
         {
#           pragma omp for schedule( static )
            for (int PID=0; PID<GB.NPatch; PID++)  Valid[PID] = ( PID < NReal );

#           pragma omp for schedule( static )
            for (int PID=0; PID<NReal; PID++)
            for (int s=0; s<26; s++)
            {
               const int SibPID = amr->patch[0][lv][PID]->sibling[s];

               if ( SibPID >= NReal )
#              pragma omp atomic write
               Valid[SibPID] = 1;
            }

#           pragma omp for schedule( static )
            for (int PID=0; PID<GB.NPatch; PID++)
            for (int c=0; c<27; c++)
            {
               const int Sib    = GB_SibID[c/9][c/3%3][c%3];
               const int SibPID = ( Sib == 999 ) ? PID : amr->patch[0][lv][PID]->sibling[Sib];

               h_BlkNbr[PID][c] = ( SibPID >= 0  &&  Valid[SibPID] ) ? SibPID : ( PID < NReal ) ? -1 : -2;
            }
         }

         SL.NBlkList = 0;
         for (int B=0; B<GB.NPatch+GB.NCF; B++)    if ( B >= GB.NPatch  ||  Valid[B] )   h_BlkList[ SL.NBlkList ++ ] = B;

         delete [] Valid;

         CUAPI_GhostBlock_Send( GB_BLKNBR,  0, (size_t)GB.NPatch*27*sizeof(int) );
         CUAPI_GhostBlock_Send( GB_BLKLIST, 0, (size_t)SL.NBlkList*sizeof(int) );

         SL.BlkVersion = GB_GridVersion;
      } // if ( SL.BlkVersion != GB_GridVersion )


//    2-2. potential of the buffer patches and density of the coarse patches
      const int Sg0 = amr->FluSg[FaLv];
      const int Sg1 = 1 - Sg0;
      const double T0 = amr->FluSgTime[FaLv][Sg0];
      const double T1 = amr->FluSgTime[FaLv][Sg1];
      const bool IntTime = ( T1 >= 0.0  &&  T0 != T1  &&  !Mis_CompareRealValue( TimeNew, T0, NULL, false ) );
      const real W1 = ( IntTime ) ? (real)( ( T0 - TimeNew )/( T0 - T1 ) ) : (real)0.0;
      const real W0 = (real)1.0 - W1;

      const bool DevDens = (  GB_UseDevCoarse( lv )  &&  SL.DevVersion == SL.SlotVersion  &&  SL.DensTime[1] == T0  &&
                              ( !IntTime || SL.DensTime[0] == T1 )  );

      if ( !DevDens  &&  ELBDM_GhostBlock_HostNeed( FaLv, 2 ) != NULL  &&  !GB_HostSlotValid( lv ) )
         Aux_Error( ERROR_INFO, "density on GPU has been lost (lv %d) !!\n", FaLv );

      if ( DevDens )
         CUAPI_GhostBlock_CombineDens( SL.NSlot, W1, W0 );

      else
         GB_PackAndSend( GB_CRSDENS, BlockSize, 0, SL.NSlot, [&]( const int n, real *Data )
            {
               const patch_t *P0 = amr->patch[Sg0][FaLv][ SL.PID[n] ];
               const patch_t *P1 = amr->patch[Sg1][FaLv][ SL.PID[n] ];

               if ( P0->fluid == NULL )   return;

               const real *D0 = P0->fluid[DENS][0][0];

               if ( !IntTime  ||  P1->fluid == NULL )
                  memcpy( Data, D0, BlockSize );
               else
               {
                  const real *D1 = P1->fluid[DENS][0][0];
                  for (int c=0; c<CUBE(PS1); c++)  Data[c] = W0*D0[c] + W1*D1[c];
               }
            } );

      CUAPI_GhostBlock_Send( GB_NEWPOT, NReal*BlockSize, ( GB.NPatch - NReal )*BlockSize,
                             ELBDM_KickCorr_GetArray( lv, SaveSg_Pot, 1 ) );

      CUAPI_GhostBlock_KickSource( SL.NBlkList, GB.NPatch, GhostBlock_PotPara[0], GhostBlock_PotPara[1], (real)AveDensity_Init,
                                   Const, amr->dh[lv] );


//    2-3. correction in the previous step and on the parent level
      const int PotSg = (  Mis_CompareRealValue( TimeOld, amr->PotSgTime[lv][ amr->PotSg[lv] ], NULL, false )  )
                        ? amr->PotSg[lv] : 1-amr->PotSg[lv];

      const std::vector< std::pair<int,int> > AllPatch( 1, std::make_pair( 0, GB.NPatch ) );

      const bool Sent = GB_SendOldPot( lv, PotSg, 2, AllPatch );

      if (  !Sent  &&  !ELBDM_KickCorr_HostValid( lv, PotSg, 2 )  )
         Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d, Sg %d, Mode 2) !!\n", lv, PotSg );

      if ( !Sent )
      GB_PackAndSend( GB_OLDPOT, BlockSize, 0, GB.NPatch, [&]( const int PID, real *Data )
         {
            real Work[ CUBE(PS1) ];

            if ( amr->patch[PotSg][lv][PID]->pot != NULL )
               memcpy( Data, ELBDM_KickCorr_GetPot( lv, PotSg, PID, Work ), BlockSize );
         } );

      GB_SendCoarsePot( lv, 2 );
   } // if ( KickCorr )


// 3. solve the Poisson equation and store the results
// --> transfer the results directly to the target array if it stores all patches
   real *Direct = ( Subset == NULL  &&  ELBDM_KickCorr_Result != NULL ) ? ELBDM_KickCorr_Result[0][0][0] : NULL;

   // --> only the patches required by CPU if the other results stay on GPU
   const bool SkipOut = (  ( GB_SkipNow[lv]  &&  Subset == NULL )  ||  ( Subset != NULL  &&  GB_Mid[lv].State == 1 )  );

   CUAPI_GhostBlock_Poisson( NPG, Const, KickCorr, Direct, !SkipOut );

// keep the results on GPU for the next step
   if ( ELBDM_KickCorr_Mode != 0  &&  ( GB_SkipNow[lv] || CUAPI_GhostBlock_CacheVersion() == 0 ) )
   {
      GB_StorePot( lv, ELBDM_KickCorr_Mode, NPG );

      if ( GB_SkipNow[lv] )
      {
         bool Stored = false;
         for (int m=0; m<GB_NSLOT; m++)   Stored |= GB_Pot[lv].Pending[m];

//       the array always exists in the middle of a step (see ELBDM_GhostBlock_PrepareFar())
         if ( !Stored  &&  Subset != NULL )
            Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d) !!\n", lv );

//       copy the results to CPU if there is not enough GPU memory
         if ( !Stored )
         {
            CUAPI_GhostBlock_Receive( GB_NEWPOT, NReal*BlockSize, ELBDM_KickCorr_Result[0][0][0] );
            ELBDM_GhostBlock_CancelSkip( lv, SaveSg_Pot );
         }
      }
   }

   if ( SkipOut )
   {
      if ( GB_SkipNow[lv]  &&  Subset == NULL )
      GB_ReceiveRange( GB_NEWPOT, BlockSize, GB_GetHostPatch( lv ).Range, ELBDM_KickCorr_Result[0][0][0] );

      GB_Dev.NewPotLv   = ( KickCorr  ||  Subset != NULL ) ? -1 : lv;
      GB_Dev.NewPotTime = TimeNew;

      return true;
   }

   if ( Direct == NULL )
   {
      const real (*Result)[ CUBE(PS1) ] = (real (*)[ CUBE(PS1) ])CUAPI_GhostBlock_Host( GB_NEWPOT );

#     pragma omp parallel for schedule( static )
      for (int t=0; t<8*NPG; t++)
      {
         const int PID = 8*h_Group[t/8] + t%8;

         memcpy( amr->patch[SaveSg_Pot][lv][PID]->pot, Result[t], BlockSize );
      }
   }

   GB_Dev.NewPotLv   = ( KickCorr  ||  Subset != NULL ) ? -1 : lv;
   GB_Dev.NewPotTime = TimeNew;

   return true;

#  else

   return false;

#  endif

} // FUNCTION : ELBDM_GhostBlock_Poisson



#endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )
