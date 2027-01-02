#include "GAMER.h"

#if ( MODEL == ELBDM  &&  defined GRAVITY )

#include "CUPOT.h"

static real GetMaxPot( const int lv );




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GetTimeStep_Gravity
// Description :  Estimate the evolution time-step from the ELBDM potential energy solver
//
// Note        :  1. This function should be applied to both physical and comoving coordinates and always
//                   return the evolution time-step (dt) actually used in various solvers
//                   --> Physical coordinates : dt = physical time interval
//                       Comoving coordinates : dt = delta(scale_factor) / ( Hubble_parameter*scale_factor^3 )
//                   --> We convert dt back to the physical time interval, which equals "delta(scale_factor)"
//                       in the comoving coordinates, in Mis_GetTimeStep()
//                2. OPT__DT_GRAVITY_LEAF: ignore the cells that will be overwritten by the next level and are not required by its
//                   ghost zones
//                3. Time-step is set to restrict the real-space rotation angle to be "DT__GRAVITY*2*pi"
//                   --> dt = DT__GRAVITY*2*pi/Eta/Max(Pot)
//                   --> Use DT__HYBRID_GRAVITY instead on levels adopting the fluid scheme, where a large rotation angle is not an issue
//                       since the phase is evolved and interpolated directly
//
// Parameter   :  lv : Target refinement level
//
// Return      :  dt
//-------------------------------------------------------------------------------------------------------
double ELBDM_GetTimeStep_Gravity( const int lv )
{

   real   MaxPot;
   double dt;

// get the maximum potential
   MaxPot = GetMaxPot( lv );

// get the time-step
#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   const double Coeff = ( amr->use_wave_flag[lv] ) ? DT__GRAVITY : DT__HYBRID_GRAVITY;
#  else
   const double Coeff = DT__GRAVITY;
#  endif

   dt = Coeff*2.0*M_PI/(ELBDM_ETA*MaxPot);

   return dt;

} // FUNCTION : ELBDM_GetTimeStep_Gravity



//-------------------------------------------------------------------------------------------------------
// Function    :  GetMaxPot
// Description :  Get the maximum potential at the target level among all MPI ranks
//
// Note        :  1. Invoked by ELBDM_GetTimeStep_Gravity()
//                2. Include gravitational and self-interaction potentials
//
// Parameter   :  lv : Target refinement level
//
// Return      :  MaxPot
//-------------------------------------------------------------------------------------------------------
real GetMaxPot( const int lv )
{

   real   PotG, PotS;            // PotG/S: gravitational (both self- and external gravity) / self-interaction potential
   real   Pot, MaxPot=0.0;       // Pot = PotG + PotS
   double x0, y0, z0, x, y, z;
   int    SibPID;
   bool   Skip, AnyCell=false;

// OPT__DT_GRAVITY_LEAF: refined patches adjacent to coarse-fine boundaries are only used for interpolating the ghost zones of the
// next level, which requires NEdge cells inside the boundary
   const int NEdge = 4;


// use the potential stored on GPU if possible
#  ifndef QUARTIC_SELF_INTERACTION
   const real *MaxGPU = ( ELBDM_POT_OFFSET == 0.0 ) ? ELBDM_GhostBlock_MaxPot( lv ) : NULL;
#  else
   const real *MaxGPU = NULL;
#  endif

   if ( MaxGPU == NULL  &&  ELBDM_GhostBlock_HostNeed( lv, 1 ) != NULL )
      Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d) !!\n", lv );


// get the maximum potential in this rank
   if ( MaxGPU != NULL )
   {
#     pragma omp parallel for reduction( max:MaxPot ) reduction( ||:AnyCell ) schedule( static )
      for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)
      {
         MaxPot  = MAX( MaxPot, MaxGPU[PID] );
         AnyCell = ( AnyCell  ||  MaxGPU[PID] > (real)0.0 );
      }
   }

   else
#  pragma omp parallel for private( PotG, PotS, Pot, x0, y0, z0, x, y, z, SibPID, Skip ) \
                           reduction( max:MaxPot ) reduction( ||:AnyCell ) schedule( runtime )
   for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)
   {
//    if OPT__FIXUP_RESTRICT is enabled, skip all non-leaf patches not adjacent to any coarse-fine boundaries
//    because their data is not used for providing ghost boundaries and they are later overwritten by the refined patches
//    we still need to update their mass density for the Poisson solver but their phase is irrelevant
//    so they need not be considered in the gravity time step calculation
//    note that this leads to the gravity timestep being "inf" when a level is completely refined
      if ( OPT__FIXUP_RESTRICT ) {
         Skip = true;

         if ( amr->patch[0][lv][PID]->son == -1 )  Skip = false;
         else
         {
            for (int s=0; s<26; s++)
            {
               SibPID = amr->patch[0][lv][PID]->sibling[s];

//             proper-nesting check
#              ifdef GAMER_DEBUG
               if ( SibPID == -1 )  Aux_Error( ERROR_INFO, "SibPID == -1 (Lv %d, PID %d) !!\n", lv, PID );
#              endif

//             non-periodic BC.
               if ( SibPID < -1 )   continue;

//             check whether this patch is adjacent to a coarse-fine boundary
               if ( amr->patch[0][lv][SibPID]->son == -1 )
               {
                  Skip = false;
                  break;
               }
            } // for (int s=0; s<26; s++)
         } // if ( amr->patch[0][lv][PID]->son == -1 ) ... else ...
      } else { // if ( OPT__FIXUP_RESTRICT ) {
         Skip = false;
      } // if ( OPT__FIXUP_RESTRICT ) { ... else

      if ( Skip )    continue;
      else           AnyCell = true;


//    mark the required cells of refined patches (in units of NEdge^3 cells --> [z][y][x])
      const bool CheckCell = ( OPT__DT_GRAVITY_LEAF  &&  OPT__FIXUP_RESTRICT  &&  amr->patch[0][lv][PID]->son != -1 );
      bool Need[2][2][2] = { { {false,false}, {false,false} }, { {false,false}, {false,false} } };

      if ( CheckCell )
      for (int s=0; s<26; s++)
      {
         SibPID = amr->patch[0][lv][PID]->sibling[s];

         if ( SibPID < 0  ||  amr->patch[0][lv][SibPID]->son != -1 )    continue;

         for (int k=TABLE_01( s, 'z', 0, 0, 1 ); k<=TABLE_01( s, 'z', 0, 1, 1 ); k++)
         for (int j=TABLE_01( s, 'y', 0, 0, 1 ); j<=TABLE_01( s, 'y', 0, 1, 1 ); j++)
         for (int i=TABLE_01( s, 'x', 0, 0, 1 ); i<=TABLE_01( s, 'x', 0, 1, 1 ); i++)
            Need[k][j][i] = true;
      }


//    calculate the potential
      const double dh = amr->dh[lv];

      x0 = amr->patch[0][lv][PID]->EdgeL[0] + 0.5*dh;
      y0 = amr->patch[0][lv][PID]->EdgeL[1] + 0.5*dh;
      z0 = amr->patch[0][lv][PID]->EdgeL[2] + 0.5*dh;

      for (int k=0; k<PATCH_SIZE; k++) {  z = z0 + (double)k*dh;
      for (int j=0; j<PATCH_SIZE; j++) {  y = y0 + (double)j*dh;
      for (int i=0; i<PATCH_SIZE; i++) {  x = x0 + (double)i*dh;

         if ( CheckCell  &&  !Need[ k/NEdge ][ j/NEdge ][ i/NEdge ] )   continue;

         PotG   = amr->patch[ amr->PotSg[lv] ][lv][PID]->pot[k][j][i];
#        ifdef QUARTIC_SELF_INTERACTION
         PotS   = ELBDM_LAMBDA*amr->patch[ amr->FluSg[lv] ][lv][PID]->fluid[DENS][k][j][i];
#        else
         PotS   = (real)0.0;
#        endif

         Pot    = FABS( PotG + PotS - (real)ELBDM_POT_OFFSET );    // remember to take the absolute value; the diagnostic gauge offset is excluded so dt is unchanged
         MaxPot = MAX( MaxPot, Pot );
      }}} // k,j,i
   } // for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)


// get the maximum potential in all ranks
   real MaxPot_AllRank;
   bool AnyCell_AllRank;

   MPI_Allreduce( &MaxPot, &MaxPot_AllRank, 1, MPI_GAMER_REAL, MPI_MAX, MPI_COMM_WORLD );
   MPI_Reduce( &AnyCell, &AnyCell_AllRank, 1, MPI_CXX_BOOL, MPI_LOR, 0, MPI_COMM_WORLD );


// check
   if ( MaxPot_AllRank == 0.0  &&  AnyCell_AllRank  &&  MPI_Rank == 0 )
      Aux_Error( ERROR_INFO, "MaxPot == 0.0 at lv %d !!\n", lv );


   return MaxPot_AllRank;

} // FUNCTION : GetMaxPot



#endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )
