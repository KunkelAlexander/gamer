#include "GAMER.h"

#if ( MODEL == ELBDM  &&  defined GRAVITY )

#include "ELBDM_GhostBlock.h"

// Correct the data on a wave level with the finer level while its wave function is mostly stored on GPU (single rank)
//    --> CPU only stores the results of the restriction, which are sent to GPU when they are required for the first time


#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
//-------------------------------------------------------------------------------------------------------
// Function    :  GB_UseFixUpGPU
// Description :  Whether CPU does not require the results of the wave and Poisson solvers for the fix-up operations
//
// Note        :  1. Without it, CPU must store the data in all patches adjacent to the coarse-fine boundaries and apply the kick to them
//                2. Refined patches  : wave function and density are overwritten by the restriction
//                                      --> Their density before that is computed by GB_StoreCoveredDens()
//                   Adjacent patches : only rescaled by the mass ledger --> see ELBDM_GhostBlock_ScalePsi()
//                3. Use GB_GetFlag().FixUp instead, which does not change until any patch may have changed
//                4. Environment variable GAMER_FIXUP_GPU=0 disables it (for tests)
//-------------------------------------------------------------------------------------------------------
bool GB_UseFixUpGPU( const int lv )
{

   static const bool Enabled = ELBDM_EnvSwitch( "GAMER_FIXUP_GPU", true );

   return (  Enabled  &&  MPI_NRank == 1  &&  lv > 0  &&  lv < TOP_LEVEL  &&  NPatchTotal[lv+1] > 0  &&
             OPT__RESTRICT_GHOST == 2  &&  OPT__FIXUP_RESTRICT  &&  ELBDM_MassLedger_Active( lv )  &&  GB_UseDevSlot( lv )  &&
             ( !ELBDM_PotSync_IsCoarse( lv-1 )  ||  GB_UseDevSlot( lv-1 ) )  );

} // FUNCTION : GB_UseFixUpGPU



// list of all refined patches
static std::vector<int> GetSonList( const int lv )
{

   const std::vector<char> &Son = GB_GetFlag( lv ).Son;
   std::vector<int> List;

   for (int PID=0; PID<(int)Son.size(); PID++)    if ( Son[PID] )   List.push_back( PID );

   return List;

} // FUNCTION : GetSonList



// density only resolved on the finer level at the beginning of the step --> same as ELBDM_CoveredDensity()
void GB_CoveredDiff( const int lv, const int PID, real Diff[] )
{

   const real (*Old)[PS1][PS1][PS1] = amr->patch[ 1-amr->FluSg[lv] ][lv][PID]->fluid;
   const real *D = Old[DENS][0][0];
   const real *R = Old[REAL][0][0];
   const real *I = Old[IMAG][0][0];

   for (int t=0; t<CUBE(PS1); t++)  Diff[t] = D[t] - ( SQR(R[t]) + SQR(I[t]) );

} // FUNCTION : GB_CoveredDiff



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_StoreCoveredDens / GB_LoadCoveredDens
// Description :  Compute the density of all refined patches after the wave solver and store it in GB_WAVEDENS /
//                Copy it to GB_DENS
//
// Note        :  1. Same as ELBDM_CoveredDensity()
//                2. Patches are sorted by their indices
//-------------------------------------------------------------------------------------------------------
void GB_StoreCoveredDens( const int lv )
{

   GhostBlockPsi_t &W         = GB_Psi[lv];
   const size_t     BlockSize = CUBE(PS1)*sizeof(real);

   if ( W.DensReady )   return;

   const std::vector<int> List = GetSonList( lv );
   const int N                 = List.size();

   CUAPI_GhostBlock_SetLevel( lv );

   if (  !CUAPI_GhostBlock_Allocate( GB_WAVEDENS, N*BlockSize )  ||  !CUAPI_GhostBlock_Allocate( GB_STAGEIDX, N*sizeof(int) )  )
      Aux_Error( ERROR_INFO, "not enough GPU memory (lv %d) --> set the environment variable GAMER_FIXUP_GPU to 0 !!\n", lv );

   GB_PackAndSend( GB_WAVEDENS, BlockSize, 0, N, [&]( const int n, real *Data ) {  GB_CoveredDiff( lv, List[n], Data );  } );

// the previous transfer may not be finished yet
   CUAPI_Synchronize();

   if ( N > 0 )
   memcpy( CUAPI_GhostBlock_Host( GB_STAGEIDX ), &List[0], N*sizeof(int) );

   CUAPI_GhostBlock_Send( GB_STAGEIDX, 0, N*sizeof(int) );
   CUAPI_GhostBlock_CoveredDens( N );

   W.DensReady = true;

} // FUNCTION : GB_StoreCoveredDens



void GB_LoadCoveredDens( const int lv )
{

   GB_StoreCoveredDens( lv );

   const std::vector<int> List = GetSonList( lv );
   const int N                 = List.size();

   CUAPI_GhostBlock_SetLevel( lv );
   CUAPI_Synchronize();

   if ( N > 0 )
   memcpy( CUAPI_GhostBlock_Host( GB_STAGEIDX ), &List[0], N*sizeof(int) );

   CUAPI_GhostBlock_Send( GB_STAGEIDX, 0, N*sizeof(int) );
   CUAPI_GhostBlock_Scatter( N, GB_DENS, 0, 1, 1, GB_WAVEDENS );

} // FUNCTION : GB_LoadCoveredDens
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_ScalePsi
// Description :  Multiply the wave function of the target patches on GPU by a constant factor
//
// Note        :  1. Also valid if the second half-kick has not been applied yet, which does not change the modulus
//                2. CPU must do the same for the patches stored there
//
// Parameter   :  lv      : Target refinement level
//                List    : Target patches
//                Rescale : Factor; 1.0 --> do not change the wave function
//
// Return      :  Sum of the density of each patch before and after the operation: [patch][2]
//                NULL --> the wave function is not on GPU
//-------------------------------------------------------------------------------------------------------
const double (*ELBDM_GhostBlock_ScalePsi( const int lv, const std::vector<int> &List, const double Rescale ))[2]
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( !GB_GetFlag( lv ).FixUp )   return NULL;

   const GhostBlockPsi_t &W = GB_Psi[lv];
   const int N              = List.size();

   CUAPI_GhostBlock_SetLevel( lv );

   if (  W.State == 0  ||  W.N != amr->NPatchComma[lv][1]  ||  W.Cache != CUAPI_GhostBlock_CacheVersion()  ||
         W.Hash != GB_GetFlag( lv ).Hash  ||
         !CUAPI_GhostBlock_Allocate( GB_STAGE,    MAX( N, 1 )*2*sizeof(double) )  ||
         !CUAPI_GhostBlock_Allocate( GB_STAGEIDX, MAX( N, 1 )*sizeof(int)      )  )
   {
//    send all data again in the next step
      GB_Psi[lv].State = 0;
      return NULL;
   }

// the previous transfer may not be finished yet
   CUAPI_Synchronize();

   if ( N > 0 )
   memcpy( CUAPI_GhostBlock_Host( GB_STAGEIDX ), &List[0], N*sizeof(int) );

   CUAPI_GhostBlock_Send( GB_STAGEIDX, 0, N*sizeof(int) );
   CUAPI_GhostBlock_ScalePsi( N, Rescale );

   return (const double (*)[2])CUAPI_GhostBlock_Host( GB_STAGE );
#  else
   return NULL;
#  endif

} // FUNCTION : ELBDM_GhostBlock_ScalePsi



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_RecordRestrict
// Description :  The refined patches on level "lv" have been updated on CPU by the restriction
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_RecordRestrict( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   GB_Psi[lv].SonOnHost = true;
#  endif

} // FUNCTION : ELBDM_GhostBlock_RecordRestrict



// see GB_UseFixUpGPU()
bool ELBDM_GhostBlock_FixUpOnGPU( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   return GB_GetFlag( lv ).FixUp;
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_FixUpOnGPU



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_CheckHost
// Description :  Terminate the program if CPU must replace GPU in the middle of a step but does not store all required data
//
// Note        :  1. Only happens when GPU memory is full --> see CUAPI_GhostBlock_LowMemory() for how to avoid that
//                2. Poisson solver: also requires the data on this level, and the potential of the previous step is the initial guess
//                3. Parent level: without GB_UseFixUpGPU(), CPU always stores the data in the patches adjacent to the coarse-fine
//                   boundaries
//
// Parameter   :  lv      : Target refinement level
//                Poisson : true/false --> Poisson solver/only the ghost zones of the wave solver
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_CheckHost( const int lv, const bool Poisson )
{

   const bool LostHere   = ( Poisson  &&  (  ELBDM_GhostBlock_HostNeed( lv, 2 ) != NULL  ||  ELBDM_GhostBlock_MidState( lv ) == 1  )  );
   const bool LostParent = (  lv > 0  &&  (  ( Poisson  &&  ELBDM_GhostBlock_MidState( lv-1 ) == 1 )  ||
                                             ( ELBDM_GhostBlock_HostNeed( lv-1, 2 ) != NULL  &&  ELBDM_GhostBlock_FixUpOnGPU( lv-1 ) )  )  );

   if ( LostHere  ||  LostParent )
      Aux_Error( ERROR_INFO, "not enough GPU memory (lv %d) --> restart from the last dump with the environment variable GAMER_SKIP_HOST=0 !!\n", lv );

} // FUNCTION : ELBDM_GhostBlock_CheckHost



#endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )
