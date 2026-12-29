#include "GAMER.h"

#if ( ELBDM_SCHEME == ELBDM_HYBRID )


// whether each cell on the fluid levels has a wave counterpart on refined levels, for all real and buffer patches
static char (*Mask[NLEVEL])[ CUBE(PS1) ];
static long   MaskSize  [NLEVEL];        // number of patches in the allocated memory
static int    MaskNPatch[NLEVEL];
static bool   GridChanged = true;




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_WaveMask_GridChanged
// Description :  Ask ELBDM_WaveMask_Update() to compute the masks again
//
// Note        :  1. Invoked by the functions changing the distribution of patches
//                2. Patches above the first wave level are irrelevant
//
// Parameter   :  lv : Refinement level on which patches have changed
//-------------------------------------------------------------------------------------------------------
void ELBDM_WaveMask_GridChanged( const int lv )
{

   if ( lv <= ELBDM_FIRST_WAVE_LEVEL )    GridChanged = true;

} // FUNCTION : ELBDM_WaveMask_GridChanged




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_WaveMask_Update
// Description :  Determine which cells on the fluid levels have a wave counterpart on refined levels
//
// Note        :  1. A cell has a wave counterpart if its corner with the lowest coordinates is covered by a patch on a wave level
//                2. From the highest fluid level (cells of all refined patches have a wave counterpart) to the base level (copy the masks
//                   of the son patches)
//                3. Only exchange data between the ranks owning father and son patches and sibling patches, respectively
//                   --> does not require the global tree structure
//                4. Must be invoked by all ranks. Do nothing if no patches have changed since the last call.
//                5. Let fluid[] point to temporary arrays while exchanging data
//-------------------------------------------------------------------------------------------------------
void ELBDM_WaveMask_Update()
{

// all ranks must make the same decision
   int Update = GridChanged, Update_AllRank;

   for (int lv=0; lv<NLEVEL; lv++)
      if ( !amr->use_wave_flag[lv]  &&  lv < ELBDM_FIRST_WAVE_LEVEL  &&  MaskNPatch[lv] != amr->num[lv] )  Update = 1;

   MPI_Allreduce( &Update, &Update_AllRank, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD );

   if ( !Update_AllRank )  return;

   GridChanged = false;


// the highest fluid level
   int TopFluidLv = -1;
   for (int lv=0; lv<NLEVEL; lv++)
      if ( !amr->use_wave_flag[lv]  &&  NPatchTotal[lv] > 0 )  TopFluidLv = lv;

   const bool AnyWave = ( TopFluidLv >= 0  &&  TopFluidLv < TOP_LEVEL  &&  amr->use_wave_flag[TopFluidLv+1]  &&
                          NPatchTotal[TopFluidLv+1] > 0 );

   real (*Work[2])[ CUBE(PS1) ] = { NULL, NULL };     // 0/1: target level/son level

   for (int lv=TopFluidLv; lv>=0; lv--)
   {
      const int NReal  = amr->NPatchComma[lv][1];
      const int NPatch = amr->num[lv];
      const int Sg     = amr->FluSg[lv];

      MaskNPatch[lv] = NPatch;

      if ( NPatch > MaskSize[lv] )
      {
         delete [] Mask[lv];
         MaskSize[lv] = NPatch + NPatch/4;
         Mask    [lv] = new char [ MaskSize[lv] ][ CUBE(PS1) ];
      }

      if ( !AnyWave )
      {
#        pragma omp parallel for schedule( static )
         for (int PID=0; PID<NPatch; PID++)  memset( Mask[lv][PID], 0, CUBE(PS1) );

         continue;
      }


//    1. masks of the real patches
      Work[0] = new real [ MAX( NPatch, 1 ) ][ CUBE(PS1) ];

#     pragma omp parallel for schedule( static )
      for (int PID=0; PID<NPatch; PID++)
      {
//       refined patches living abroad have son < -1
         const real Value = ( lv == TopFluidLv  &&  PID < NReal  &&  amr->patch[0][lv][PID]->son != -1 ) ? (real)1.0 : (real)0.0;

         for (int t=0; t<CUBE(PS1); t++)  Work[0][PID][t] = Value;
      }

//    let fluid[] point to the temporary array; only the first field (density) will be accessed
      typedef real (*Fluid_t)[PS1][PS1][PS1];
      Fluid_t *Backup = new Fluid_t [ MAX( NPatch, 1 ) ];

      for (int PID=0; PID<NPatch; PID++)
      {
         Backup[PID] = amr->patch[Sg][lv][PID]->fluid;
         if ( Backup[PID] != NULL )    amr->patch[Sg][lv][PID]->fluid = (Fluid_t)Work[0][PID];
      }

      if ( lv < TopFluidLv )
      {
         const int SonLv = lv + 1;

#        pragma omp parallel for schedule( static )
         for (int SonPID=0; SonPID<amr->NPatchComma[SonLv][1]; SonPID++)
         {
            const int LocalID = SonPID%8;
            const int FaPID   = amr->patch[0][SonLv][ SonPID-LocalID ]->father;
            const int Disp_i  = TABLE_02( LocalID, 'x', 0, PS1/2 );
            const int Disp_j  = TABLE_02( LocalID, 'y', 0, PS1/2 );
            const int Disp_k  = TABLE_02( LocalID, 'z', 0, PS1/2 );

            for (int k=0; k<PS1/2; k++)
            for (int j=0; j<PS1/2; j++)
            for (int i=0; i<PS1/2; i++)
               Work[0][FaPID][ ( (Disp_k+k)*PS1 + Disp_j+j )*PS1 + Disp_i+i ] = Work[1][SonPID][ ( 2*k*PS1 + 2*j )*PS1 + 2*i ];
         }

//       send the results to the ranks owning the father patches
#        ifdef LOAD_BALANCE
         LB_GetBufferData( lv, Sg, NULL_INT, NULL_INT, DATA_RESTRICT, _DENS, _NONE, NULL_INT );
#        endif
      }


//    2. buffer patches
      Buf_GetBufferData( lv, Sg, NULL_INT, NULL_INT, DATA_GENERAL, _DENS, _NONE, HYB_GHOST_SIZE, USELB_YES );

      for (int PID=0; PID<NPatch; PID++)  amr->patch[Sg][lv][PID]->fluid = Backup[PID];

      delete [] Backup;


//    3. store the results
#     pragma omp parallel for schedule( static )
      for (int PID=0; PID<NPatch; PID++)
      for (int t=0; t<CUBE(PS1); t++)
         Mask[lv][PID][t] = ( Work[0][PID][t] > (real)0.5 ) ? 1 : 0;

      delete [] Work[1];
      Work[1] = Work[0];
      Work[0] = NULL;
   } // for (int lv=TopFluidLv; lv>=0; lv--)

   delete [] Work[1];

} // FUNCTION : ELBDM_WaveMask_Update




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_HasWaveCounterpart
// Description :  Return whether each cell in the target patch has a wave counterpart on refined levels
//
// Note        :  1. For fluid levels only
//                2. ELBDM_WaveMask_Update() must be invoked in advance
//                3. Buffer patches: only valid in the ghost zones of the fluid solver (HYB_GHOST_SIZE)
//
// Parameter   :  lv  : Target refinement level
//                PID : Target real or buffer patch
//
// Return      :  Array with PS1^3 elements
//-------------------------------------------------------------------------------------------------------
const char* ELBDM_HasWaveCounterpart( const int lv, const int PID )
{

#  ifdef GAMER_DEBUG
   if ( amr->use_wave_flag[lv]  ||  PID < 0  ||  PID >= MaskNPatch[lv] )
      Aux_Error( ERROR_INFO, "incorrect target patch (lv %d, PID %d, NPatch %d) !!\n", lv, PID, MaskNPatch[lv] );
#  endif

   return Mask[lv][PID];

} // FUNCTION : ELBDM_HasWaveCounterpart



#endif // #if ( ELBDM_SCHEME == ELBDM_HYBRID )
