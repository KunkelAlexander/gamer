#include "GAMER.h"

#ifdef GRAVITY

#ifdef TIMING
extern Timer_t *Timer_Gra_Advance[NLEVEL];
extern Timer_t *Timer_GetBuf     [NLEVEL][8];
extern Timer_t *Timer_Par_Collect[NLEVEL];
#endif




//-------------------------------------------------------------------------------------------------------
// Function    :  Gra_AdvanceDt
// Description :  Solve the Poisson equation and advance the fluid variables by the gravitational acceleration
//
// Note        :  1. Poisson solver : lv = 0 : invoke CPU_PoissonSolver_FFT()
//                                    lv > 0 : invoke InvokeSolver()
//                2. Gravity solver : invoke InvokeSolver()
//                3. The updated potential and fluid variables will be stored in the same sandglass
//                4. PotSg at lv=0 will be updated here, but PotSg at at lv>0 and FluSg at lv>=0 will NOT be updated
//                   (they will be updated in EvolveLevel instead)
//                   --> It is because the lv-0 Poisson and Gravity solvers are invoked separately, and Gravity solver
//                       needs to call Prepare_PatchData to get the updated potential
//
// Parameter   :  lv           : Target refinement level
//                TimeNew      : Target physical time to reach
//                TimeOld      : Physical time before update
//                               --> For Gravity solver, this function updates physical time from TimeOld to TimeNew
//                                   For Poisson solver, this function calculates potential at **TimeNew**
//                dt           : Time interval to advance solution (can be different from TimeNew-TimeOld if COMOVING is on)
//                SaveSg_Flu   : Sandglass to store the updated fluid data (for the gravity solver)
//                SaveSg_Pot   : Sandglass to store the updated potential data  (for the Poisson solver)
//                Poisson      : true --> invoke the Poisson solver to evaluate the gravitational potential
//                                        (including both self-gravity potential and external potential)
//                Gravity      : true --> invoke the Gravity solver to evolve fluid by the gravitational acceleration
//                                        (including self-gravity, external potentional, and external acceleration)
//                OverlapMPI   : true --> Overlap MPI time with CPU/GPU computation
//                Overlap_Sync : true  --> Advance the patches which cannot be overlapped with MPI communication
//                               false --> Advance the patches which can    be overlapped with MPI communication
//                               (useful only if "OverlapMPI == true")
//                Timing       : enable timing --> disable it in Flu_CorrAfterAllSync()
//-------------------------------------------------------------------------------------------------------
void Gra_AdvanceDt( const int lv, const double TimeNew, const double TimeOld, const double dt,
                    const int SaveSg_Flu, const int SaveSg_Pot, const bool Poisson, const bool Gravity,
                    const bool OverlapMPI, const bool Overlap_Sync, const bool Timing )
{

// check
   if ( Poisson  &&  ( SaveSg_Pot != 0 &&  SaveSg_Pot != 1 )  )
      Aux_Error( ERROR_INFO, "incorrect SaveSg_Pot (%d) !!\n", SaveSg_Pot );

   if ( Gravity  &&  ( SaveSg_Flu != 0 &&  SaveSg_Flu != 1 )  )
      Aux_Error( ERROR_INFO, "incorrect SaveSg_Flu (%d) !!\n", SaveSg_Flu );

   if ( !Poisson  &&  !Gravity )
   {
      Aux_Message( stderr, "WARNING : nothing to do in %s !!\n", __FUNCTION__ );
      return;
   }

   if (  !Poisson  &&  Gravity  &&  ( OPT__SELF_GRAVITY || OPT__EXT_POT )  )
      Aux_Message( stderr, "WARNING : Poisson=off but Gravity=on --> ARE YOU SURE ?!\n" );


// whether we actually need potential
   const bool UsePot = (  Poisson  &&  ( OPT__SELF_GRAVITY || OPT__EXT_POT )  );


// coefficient in front of the RHS in the Poisson eq.
#  ifdef COMOVING
   const double Poi_Coeff = 4.0*M_PI*NEWTON_G*TimeNew;   // use TimeNew for calculating potential
#  else
   const double Poi_Coeff = 4.0*M_PI*NEWTON_G;
#  endif


// initialize the particle density array (rho_ext) and collect particles to the target level
#  ifdef PARTICLE
   const bool TimingSendPar_Yes = Timing;
   const bool JustCountNPar_No  = false;
#  ifdef LOAD_BALANCE
   const bool PredictPos        = amr->Par->PredictPos;
   const bool SibBufPatch       = true;
   const bool FaSibBufPatch     = true;
#  else
   const bool PredictPos        = false;
   const bool SibBufPatch       = NULL_BOOL;
   const bool FaSibBufPatch     = NULL_BOOL;
#  endif

   if ( UsePot )
   {
      TIMING_FUNC(   Par_CollectParticle2OneLevel( lv, _PAR_MASS|_PAR_POSX|_PAR_POSY|_PAR_POSZ, _PAR_TYPE, PredictPos,
                                                   TimeNew, SibBufPatch, FaSibBufPatch, JustCountNPar_No, TimingSendPar_Yes ),
                     Timer_Par_Collect[lv],   Timing   );

      TIMING_FUNC(   Prepare_PatchData_InitParticleDensityArray( lv, TimeNew ),
                     Timer_Par_Collect[lv],   Timing   );
   }
#  endif // #ifdef PARTICLE


// user-specified work before invoking the Poisson/gravity solvers
// --> call it even when UsePot==false in order to support external acceleration (OPT__EXT_ACC)
   if ( Poi_UserWorkBeforePoisson_Ptr != NULL )
      TIMING_FUNC(   Poi_UserWorkBeforePoisson_Ptr( TimeNew, lv ),
                     Timer_Gra_Advance[lv],   ( Timing && lv == 0 )   );


// Fix for the in-step coarse potential (opt-in via environment variables, default OFF):
//   levels that have children advance before their children, so their density lacks the restricted child data and the in-step Poisson
//   solve gives a too shallow potential, which the finest level then inherits as boundary data (~5% kick deficit in the halo core).
//   GAMER_FREEZEPOT : skip that solve and reuse the last synchronised potential for the second half-kick and the children's boundary data
//   GAMER_EXTRAPOT  : same, but linearly extrapolate the last two synchronised potentials to TimeNew (falls back to the frozen
//                     value per patch when the previous potential is invalid or the extrapolation is implausibly large)
//   REQUIRES OPT__CORR_AFTER_ALL_SYNC = 1: Flu_CorrAfterAllSync then recomputes the potential from the restricted density every step.
//   EXTRAPOT caveat: on levels with several substeps per root step the older slot may hold an extrapolated value; prefer FREEZEPOT.
   if (  (getenv("GAMER_FREEZEPOT") != NULL || getenv("GAMER_EXTRAPOT") != NULL)  &&  UsePot  &&  Poisson  &&  Gravity  &&  OPT__SELF_GRAVITY  &&  lv < MAX_LEVEL
         &&  amr->NPatchComma[lv+1][1] > 0  )
   {
//    without a synchronised potential after EVERY step the levels with children would never solve Poisson between dumps (runaway)
      if ( OPT__CORR_AFTER_ALL_SYNC != CORR_AFTER_SYNC_EVERY_STEP )
         Aux_Error( ERROR_INFO, "GAMER_FREEZEPOT/GAMER_EXTRAPOT require OPT__CORR_AFTER_ALL_SYNC = 1 !!\n" );

      const int SgOld = amr->PotSg[lv];
//    EXTRAPOT: linear extrapolation of the two last synchronised potentials to TimeNew (falls back to the frozen value when the
//    previous potential is missing/invalid or the extrapolation is implausibly large)
      double ExtR = 0.0;
      if ( getenv("GAMER_EXTRAPOT") != NULL )
      {
         const double tL = amr->PotSgTime[lv][SgOld], tO = amr->PotSgTime[lv][SaveSg_Pot];
         const double dtp = tL - tO, dtn = TimeNew - tL;
         if ( dtp > 0.5*dtn  &&  dtp < 5.0*dtn  &&  dtn > 0.0 )  ExtR = dtn / dtp;   // extrapolate by at most 2x the last interval, else freeze
      }
      long nFall = 0, nExt = 0;
#     pragma omp parallel for schedule( dynamic, 32 ) reduction(+:nFall,nExt)
      for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)
      {
         if ( amr->patch[SgOld][lv][PID]->pot == NULL  ||  amr->patch[SaveSg_Pot][lv][PID]->pot == NULL )
            Aux_Error( ERROR_INFO, "FREEZEPOT: pot array missing (lv %d PID %d)\n", lv, PID );
         bool use = ( ExtR > 0.0 );
         if ( use )
         {
            real mx = 0.0, md = 0.0;
            for (int k=0; k<PS1; k++)  for (int j=0; j<PS1; j++)  for (int i=0; i<PS1; i++)
            {
               const real a = amr->patch[SgOld][lv][PID]->pot[k][j][i], b = amr->patch[SaveSg_Pot][lv][PID]->pot[k][j][i];
               const real d = a - b;
               if ( FABS(a) > mx )  mx = FABS(a);
               if ( FABS(d) > md )  md = FABS(d);
               if ( d != d )  md = (real)1e30;
            }
            if ( md > 0.25*mx )  use = false;   // implausible (e.g. newly refined patch)
         }
         if ( use )
         {
            nExt++;
            for (int k=0; k<PS1; k++)  for (int j=0; j<PS1; j++)  for (int i=0; i<PS1; i++)
            {
               const real a = amr->patch[SgOld][lv][PID]->pot[k][j][i], b = amr->patch[SaveSg_Pot][lv][PID]->pot[k][j][i];
               amr->patch[SaveSg_Pot][lv][PID]->pot[k][j][i] = a + (a-b)*(real)ExtR;
            }
         }
         else
         {
            nFall++;
            for (int k=0; k<PS1; k++)  for (int j=0; j<PS1; j++)  for (int i=0; i<PS1; i++)
               amr->patch[SaveSg_Pot][lv][PID]->pot[k][j][i] = amr->patch[SgOld][lv][PID]->pot[k][j][i];
         }
      }
      if ( getenv("GAMER_EXTRAPOT") != NULL  &&  MPI_Rank == 0 )
         fprintf( stderr, "EXTRAPOT lv %d r=%.4f patches: extrapolated %ld fallback %ld\n", lv, ExtR, nExt, nFall );
      amr->PotSg    [lv]             = SaveSg_Pot;
      amr->PotSgTime[lv][SaveSg_Pot] = TimeNew;
      Buf_GetBufferData( lv, NULL_INT, NULL_INT, SaveSg_Pot, POT_FOR_POISSON, _POTE, _NONE, Pot_ParaBuf, USELB_YES );
#     ifdef STORE_POT_GHOST
      Poi_StorePotWithGhostZone( lv, SaveSg_Pot, true );
#     endif
      InvokeSolver( GRAVITY_SOLVER, lv, TimeNew, TimeOld, dt, NULL_REAL, SaveSg_Flu, NULL_INT, NULL_INT, false, false );
      if ( lv == 0 )  amr->FluSg[0] = SaveSg_Flu;
      return;
   }

// corrected kick: also solve the correction of the potential
#  if ( MODEL == ELBDM )
   if ( OPT__ELBDM_KICK_CORR  &&  UsePot )
   {
      TIMING_FUNC(   ELBDM_KickCorr_Solve( lv, TimeNew, SaveSg_Pot, Poi_Coeff ),
                     Timer_Gra_Advance[lv],   ( Timing && lv == 0 )   );

      if ( Gravity )
      {
         bool Done;

         TIMING_FUNC(   Done = ELBDM_GravityKick( lv, dt, SaveSg_Flu ),
                        Timer_Gra_Advance[lv],   ( Timing && lv == 0 )   );

         if ( !Done )
         TIMING_FUNC(   InvokeSolver( GRAVITY_SOLVER, lv, TimeNew, TimeOld, dt, NULL_REAL, SaveSg_Flu, NULL_INT, NULL_INT,
                                      false, false ),
                        Timer_Gra_Advance[lv],   ( Timing && lv == 0 )   );

         if ( lv == 0 )    amr->FluSg[0] = SaveSg_Flu;
      }

      return;
   }
#  endif


// the base-level Poisson solver is implemented using the FFTW library (with CPUs only)
   if ( lv == 0 )
   {
//    do not need to calculate the gravitational potential if self-gravity is disabled
      if ( UsePot )
      {
#        ifdef SUPPORT_FFTW
         if ( OPT__SELF_GRAVITY )
         TIMING_FUNC(   CPU_PoissonSolver_FFT( Poi_Coeff, SaveSg_Pot, TimeNew ),
                        Timer_Gra_Advance[lv],   Timing   );
#        endif

#        if ( MODEL == ELBDM )
//       diagnostic gauge test: add a constant to the base-level potential; refined levels inherit it exactly through their
//       Dirichlet data, and ELBDM_GetTimeStep_Gravity() subtracts it, so only the gauge changes (default 0 = off)
         if ( OPT__SELF_GRAVITY  &&  ELBDM_POT_OFFSET != 0.0 )
         {
#           pragma omp parallel for schedule( runtime )
            for (int PID=0; PID<amr->NPatchComma[0][1]; PID++)
            for (int k=0; k<PS1; k++)
            for (int j=0; j<PS1; j++)
            for (int i=0; i<PS1; i++)
               amr->patch[SaveSg_Pot][0][PID]->pot[k][j][i] += (real)ELBDM_POT_OFFSET;
         }
#        endif

         if ( OPT__EXT_POT )
         TIMING_FUNC(   CPU_ExtPotSolver_BaseLevel( CPUExtPot_Ptr, ExtPot_AuxArray_Flt, ExtPot_AuxArray_Int,
                                                    h_ExtPotTable, h_ExtPotGenePtr,
                                                    TimeNew, OPT__SELF_GRAVITY, SaveSg_Pot ),
                        Timer_Gra_Advance[lv],   Timing   );

//       ABL: replace the base-level potential by the reference
         if ( ABL_POTMASK & 1 )  Abl_OraclePotPatches( lv, SaveSg_Pot, TimeNew );

         amr->PotSg    [lv]             = SaveSg_Pot;
         amr->PotSgTime[lv][SaveSg_Pot] = TimeNew;

//       note that the MPI bandwidth achieved in the following command may be much lower than normal
//       because of switching back from the MPI buffer used by FFTW
#        if ( MODEL == ELBDM )
         if (  !ELBDM_PotSync_GetBufferPot( lv, SaveSg_Pot )  )
#        endif
         TIMING_FUNC(   Buf_GetBufferData( lv, NULL_INT, NULL_INT, SaveSg_Pot, POT_FOR_POISSON, _POTE, _NONE, Pot_ParaBuf, USELB_YES ),
                        Timer_GetBuf[lv][1],   Timing  );

//       must call Poi_StorePotWithGhostZone AFTER collecting potential for buffer patches
#        ifdef STORE_POT_GHOST
         TIMING_FUNC(   Poi_StorePotWithGhostZone( lv, SaveSg_Pot, true ),
                        Timer_Gra_Advance[lv],   Timing   );
#        endif
      }

      if ( Gravity )
      {
//       TIMING_FUNC(   InvokeSolver( GRAVITY_SOLVER, lv, TimeNew, TimeOld, dt, NULL_REAL, SaveSg_Flu, NULL_INT, NULL_INT,
//                                    OverlapMPI, Overlap_Sync ),
//                      Timer_Gra_Advance[lv],   Timing  );

         TIMING_FUNC(   InvokeSolver( GRAVITY_SOLVER, lv, TimeNew, TimeOld, dt, NULL_REAL, SaveSg_Flu, NULL_INT, NULL_INT,
                                      false, false ),
                        Timer_Gra_Advance[lv],   Timing   );

         amr->FluSg[0] = SaveSg_Flu;
      } // if ( Gravity )
   } // if ( lv == 0 )


   else if ( Poisson  &&  OPT__SELF_GRAVITY  &&  POT_STENCIL_ORDER == 6 )
   {
      TIMING_FUNC(   Poi_MatrixSolver( lv, TimeNew, SaveSg_Pot, Poi_Coeff ),
                     Timer_Gra_Advance[lv],   false   );

#     if ( MODEL == ELBDM )
      if (  Gravity  &&  !ELBDM_GravityKick( lv, dt, SaveSg_Flu )  )
#     else
      if ( Gravity )
#     endif
         InvokeSolver( GRAVITY_SOLVER,             lv, TimeNew, TimeOld, dt,        NULL_REAL, SaveSg_Flu, NULL_INT, NULL_INT,
                       OverlapMPI, Overlap_Sync );
   }


   else // lv > 0
   {
      if      (  Poisson  &&  !Gravity )
         InvokeSolver( POISSON_SOLVER,             lv, TimeNew, TimeOld, NULL_REAL, Poi_Coeff, NULL_INT,   NULL_INT, SaveSg_Pot,
                       OverlapMPI, Overlap_Sync );

      else if ( !Poisson  &&   Gravity )
         InvokeSolver( GRAVITY_SOLVER,             lv, TimeNew, TimeOld, dt,        NULL_REAL, SaveSg_Flu, NULL_INT, NULL_INT,
                       OverlapMPI, Overlap_Sync );

      else if (  Poisson  &&   Gravity )
         InvokeSolver( POISSON_AND_GRAVITY_SOLVER, lv, TimeNew, TimeOld, dt,        Poi_Coeff, SaveSg_Flu, NULL_INT, SaveSg_Pot,
                       OverlapMPI, Overlap_Sync );
   }


// free memory for collecting particles from other ranks and levels, and free density arrays with ghost zones (rho_ext)
#  ifdef PARTICLE
   if ( UsePot )
   {
//    don't use the TIMING_FUNC macro since we don't want to call MPI_Barrier here even when OPT__TIMING_BARRIER is on
//    --> otherwise OPT__TIMING_BALANCE will fail because all ranks are synchronized before and after Gra_AdvanceDt
#     ifdef TIMING
      if ( Timing )  Timer_Par_Collect[lv]->Start();
#     endif

      Par_CollectParticle2OneLevel_FreeMemory( lv, SibBufPatch, FaSibBufPatch );
      Prepare_PatchData_FreeParticleDensityArray( lv );

#     ifdef TIMING
      if ( Timing )  Timer_Par_Collect[lv]->Stop();
#     endif
   }
#  endif

} // FUNCTION : Gra_AdvanceDt



#endif // #ifdef GRAVITY
