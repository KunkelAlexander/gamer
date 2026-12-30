#include "GAMER.h"
#include <vector>




//-------------------------------------------------------------------------------------------------------
// Function    :  GetTempList
// Description :  Return the patches with any temporary flux (or electric field) array
//
// Note        :  1. Only a small fraction of patches are adjacent to the coarse-fine boundaries
//                2. ELBDM: only search for these patches again after any patches have changed
//-------------------------------------------------------------------------------------------------------
static const std::vector<int> &GetTempList( const int lv )
{

   static std::vector<int> List[NLEVEL];

#  if ( MODEL == ELBDM  &&  defined GRAVITY )
   static int Version[NLEVEL];
   static bool Init = false;

   if ( !Init )
   {
      for (int l=0; l<NLEVEL; l++)  Version[l] = -1;

      Init = true;
   }

   if ( Version[lv] == ELBDM_GhostBlock_GridVersion() )  return List[lv];

   Version[lv] = ELBDM_GhostBlock_GridVersion();
#  endif

   const int NPatch = amr->NPatchComma[lv][27];
   std::vector<char> Flag( NPatch, 0 );

#  pragma omp parallel for schedule( static )
   for (int PID=0; PID<NPatch; PID++)
   {
      for (int s=0; s<6; s++)
         if ( amr->patch[0][lv][PID]->flux_tmp[s] != NULL )       Flag[PID] = 1;

#     ifdef MHD
      for (int s=0; s<18; s++)
         if ( amr->patch[0][lv][PID]->electric_tmp[s] != NULL )   Flag[PID] = 1;
#     endif
   }

   List[lv].clear();

   for (int PID=0; PID<NPatch; PID++)  if ( Flag[PID] )  List[lv].push_back( PID );

   return List[lv];

} // FUNCTION : GetTempList




//-------------------------------------------------------------------------------------------------------
// Function    :  Flu_SwapFixUpTempArray
// Description :  Swap the flux and flux_tmp pointers (and electric and electric_tmp pointers in MHD)
//                for all patches on the target level
//
// Note        :  1. Work on both real and buffer patches
//                2. Work for the option "AUTO_REDUCE_DT"
//                   --> Flu_Close()->CorrectFlux() will store the updated (corrected) coarse-grid fluxes
//                       in the temporary array flux_tmp[] instead of flux[]
//                   --> For MHD, Flu_Close()->CorrectElectric() will store the updated (corrected) coarse-grid
//                       electric field in the temporary array electric_tmp[] instead of electric[]
//                3. Invoked by Flu_AdvanceDt()
//
// Parameter   :  lv : Target refinement level
//-------------------------------------------------------------------------------------------------------
void Flu_SwapFixUpTempArray( const int lv )
{

// check
#  ifdef GAMER_DEBUG
   if ( lv < 0  ||  lv >= NLEVEL )  Aux_Error( ERROR_INFO, "incorrect lv (%d) !!\n", lv );
#  endif


// nothing to do if all related fix-up operations are disabled
#  ifndef MHD
   const bool OPT__FIXUP_ELECTRIC = false;
#  endif
   if ( !OPT__FIXUP_FLUX  &&  !OPT__FIXUP_ELECTRIC )  return;


// swap pointers
   const std::vector<int> &List = GetTempList( lv );

#  pragma omp parallel for schedule( static )
   for (int t=0; t<(int)List.size(); t++)
   {
      const int PID = List[t];

      if ( OPT__FIXUP_FLUX )
      for (int s=0; s<6; s++)
      {
         if ( amr->patch[0][lv][PID]->flux_tmp[s] != NULL )
         {
            Aux_SwapPointer( (void**)&amr->patch[0][lv][PID]->flux    [s],
                             (void**)&amr->patch[0][lv][PID]->flux_tmp[s] );
         }
      }

#     ifdef MHD
      if ( OPT__FIXUP_ELECTRIC )
      for (int s=0; s<18; s++)
      {
         if ( amr->patch[0][lv][PID]->electric_tmp[s] != NULL )
         {
            Aux_SwapPointer( (void**)&amr->patch[0][lv][PID]->electric    [s],
                             (void**)&amr->patch[0][lv][PID]->electric_tmp[s] );
         }
      }
#     endif
   } // for (int t=0; t<(int)List.size(); t++)

} // FUNCTION : Flu_SwapFixUpTempArray



//-------------------------------------------------------------------------------------------------------
// Function    :  Flu_InitFixUpTempArray
// Description :  Initialize flux_tmp[] (and electric_tmp[] in MHD)
//
// Note        :  1. Copy flux[] to flux_tmp[] (and electric[] to electric_tmp[] in MHD)
//                2. Work for the option "AUTO_REDUCE_DT", for which Flu_SwapFixUpTempArray() will swap the
//                   flux and flux_tmp pointers (and electric and electric_tmp pointers in MHD)
//                3. Invoked by Flu_AdvanceDt()
//
// Parameter   :  lv : Target refinement level
//-------------------------------------------------------------------------------------------------------
void Flu_InitFixUpTempArray( const int lv )
{

// check
#  ifdef GAMER_DEBUG
   if ( lv < 0  ||  lv >= NLEVEL )  Aux_Error( ERROR_INFO, "incorrect lv (%d) !!\n", lv );
#  endif


// nothing to do if all related fix-up operations are disabled
#  ifndef MHD
   const bool OPT__FIXUP_ELECTRIC = false;
#  endif
   if ( !OPT__FIXUP_FLUX  &&  !OPT__FIXUP_ELECTRIC )  return;


// copy data
   const std::vector<int> &List = GetTempList( lv );

#  pragma omp parallel for schedule( static )
   for (int t=0; t<(int)List.size(); t++)
   {
      const int PID = List[t];

      if ( OPT__FIXUP_FLUX )
      for (int s=0; s<6; s++)
      {
         if ( amr->patch[0][lv][PID]->flux_tmp[s] != NULL )
            memcpy( amr->patch[0][lv][PID]->flux_tmp[s], amr->patch[0][lv][PID]->flux[s], SQR(PS1)*NFLUX_TOTAL*sizeof(real) );
      }

#     ifdef MHD
      if ( OPT__FIXUP_ELECTRIC )
      for (int s=0; s<18; s++)
      {
         if ( amr->patch[0][lv][PID]->electric_tmp[s] != NULL )
         {
            const int Size = ( s < 6 ) ? NCOMP_ELE*PS1M1*PS1*sizeof(real) : PS1*sizeof(real);
            memcpy( amr->patch[0][lv][PID]->electric_tmp[s], amr->patch[0][lv][PID]->electric[s], Size );
         }
      }
#     endif
   } // for (int t=0; t<(int)List.size(); t++)

} // FUNCTION : Flu_InitFixUpTempArray
