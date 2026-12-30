#include "GAMER.h"

extern double Mis_GetTimeStep_ExactCooling( const int lv, const double dTime_dt );

// OPT__DT_MIN_COST
static double SubStepPlan( const int lv, const int MaxLv, const double dTime, const double dTime_max[], const double Cost[],
                           int NSub[] );
static double MinCostStep( const double dTime_left, const double dTime_max0 );

static double dTime_Plan[NLEVEL];    // planned time-steps on all levels (<= 0.0 --> no plan)



//-------------------------------------------------------------------------------------------------------
// Function    :  Mis_GetTimeStep
// Description :  Estimate the evolution time-step (dt) and the physical time interval (dTime) at the target
//                refinement level
//
// Note        :  1. This function should be applied to both physical and comoving coordinates and always
//                   return the physical time interval (dTime) instead of the evolution time-step (dt)
//                   --> Physical coordinates : dt = physical time interval
//                       Comoving coordinates : dt = delta(scale_factor) / ( Hubble_parameter*scale_factor^3 )
//                   --> We convert dTime, the physical time interval == "delta(scale_factor)"
//                       in the comoving coordinates, back to dt in EvolveLevel()
//                2. OPT__DT_SYNC_LV: levels 0 ... OPT__DT_SYNC_LV share the same time-step
//                   --> The base level takes the minimum of the dt criteria on all these levels, and the other levels
//                       in this group always advance to the time of their parent level in a single step
//                   --> Levels above OPT__DT_SYNC_LV adopt their own time-steps as usual
//                3. For OPT__DT_USER, the function pointer "Mis_GetTimeStep_User_Ptr" must be set by a
//                   test problem initializer
//
// Parameter   :  lv                : Target refinement level
//                dTime_SyncFaLv    : dt to synchronize lv and lv-1
//                                    --> Only used for OPT__DT_LEVEL == DT_LEVEL_FLEXIBLE
//                AutoReduceDtCoeff : dt coefficient used by AUTO_REDUCE_DT
//                                    --> The final dt will be multiplied by this factor
//                CriteriaOnly      : Only return the minimum of the physical dt criteria of this level
//                                    --> No synchronization, no constraints from data dumps and the end time, and no records
//                                    --> Used for OPT__DT_SYNC_LV
//
// Return      :  dTime_min
//-------------------------------------------------------------------------------------------------------
double Mis_GetTimeStep( const int lv, const double dTime_SyncFaLv, const double AutoReduceDtCoeff, const bool CriteriaOnly )
{

   static bool FirstTime  = true;
   const int   NdTimeMax  = 20;
   char FileName[2*MAX_STRING];
   sprintf( FileName, "%s/Record__TimeStep", OUTPUT_DIR );

   char  (*dTime_Name)[MAX_STRING] = new char   [NdTimeMax][MAX_STRING];
   double *dTime                   = new double [NdTimeMax];

   int NdTime = 0;


// -1. return immediately if the target level has no patches
// =============================================================================================================
   if ( NPatchTotal[lv] == 0 )   return HUGE_NUMBER;



// 0. estimate the relation between the evolution time-step (dt) and the physical time interval (dTime)
// =============================================================================================================
   double dTime_dt;  // first derivative of dTime over dt
#  ifdef COMOVING
   dTime_dt = pow(  OMEGA_M0*pow( Time[lv], 3.0 ) + (1.0-OMEGA_M0)*pow( Time[lv], 6.0 ),  0.5  );
#  else
   dTime_dt = 1.0;
#  endif



// 1.1 CRITERION ONE : fluid solver
// =============================================================================================================
#  if   ( MODEL == HYDRO )
#  ifdef SRHD
   if ( DT__SPEED_OF_LIGHT ) dTime[NdTime] = ( (Step==0)?DT__FLUID_INIT:DT__FLUID ) * amr->dh[lv];
   else                      dTime[NdTime] = dt_InvokeSolver( DT_FLU_SOLVER, lv );
#  else
   dTime[NdTime] = dt_InvokeSolver( DT_FLU_SOLVER, lv );
#  endif
   dTime[NdTime] *= dTime_dt;
   sprintf( dTime_Name[NdTime++], "%s", "Hydro_CFL" );

#  elif ( MODEL == ELBDM )
#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   if ( amr->use_wave_flag[lv] ) {
#  endif
      dTime[NdTime] = dTime_dt * ELBDM_GetTimeStep_Fluid( lv );
#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   } else {
      dTime[NdTime] = HUGE_NUMBER;
   }
#  endif
   sprintf( dTime_Name[NdTime++], "%s", "ELBDM_CFL" );

#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   if ( amr->use_wave_flag[lv] ) {
      dTime[NdTime] = HUGE_NUMBER;
   } else {
      dTime[NdTime] = dTime_dt * ELBDM_GetTimeStep_Hybrid_CFL( lv );
   }
   sprintf( dTime_Name[NdTime++], "%s", "Hybrid_CFL" );
#  endif

#  else
#  error : ERROR : unsupported MODEL !!
#  endif // MODEL

// when fluid is freezed, disable this criterion by resetting it to a huge value
   if ( OPT__FREEZE_FLUID )   dTime[NdTime-1] = HUGE_NUMBER;


// 1.2 CRITERION TWO : gravitational acceleration
// =============================================================================================================
#  ifdef GRAVITY
#  if   ( MODEL == HYDRO )
   dTime[NdTime] = dTime_dt * dt_InvokeSolver( DT_GRA_SOLVER, lv );
   sprintf( dTime_Name[NdTime++], "%s", "Hydro_Acc" );

#  elif ( MODEL == ELBDM )
   dTime[NdTime] = ( OPT__SELF_GRAVITY || OPT__EXT_POT ) ? dTime_dt * ELBDM_GetTimeStep_Gravity( lv  ) : HUGE_NUMBER;
   sprintf( dTime_Name[NdTime++], "%s", "ELBDM_Pot" );

#  else
#  error : ERROR : unsupported MODEL !!
#  endif // MODEL

// when fluid is freezed, disable this criterion by resetting it to a huge value
   if ( OPT__FREEZE_FLUID )   dTime[NdTime-1] = HUGE_NUMBER;
#  endif // #ifdef GRAVITY


// 1.3 CRITERION THREE : maximum allowed variation of the expansion factor
// =============================================================================================================
#  ifdef COMOVING
   dTime[NdTime] = DT__MAX_DELTA_A * Time[lv];
   sprintf( dTime_Name[NdTime++], "%s", "Delta_A" );
#  endif


// 1.4 CRITERION FOUR : match the time of the next data dump
// =============================================================================================================
// DumpByTime : true --> dump data according to the physical time
#  ifdef PARTICLE
   const bool DumpData   = ( OPT__OUTPUT_TOTAL || OPT__OUTPUT_PART || OPT__OUTPUT_USER || OPT__OUTPUT_BASEPS ||
                             OPT__OUTPUT_PAR_MODE );
#  else
   const bool DumpData   = ( OPT__OUTPUT_TOTAL || OPT__OUTPUT_PART || OPT__OUTPUT_USER || OPT__OUTPUT_BASEPS );
#  endif
   const bool DumpByTime = (  DumpData  &&  ( OPT__OUTPUT_MODE == OUTPUT_CONST_DT || OPT__OUTPUT_MODE == OUTPUT_USE_TABLE )  )
                           ? true : false;

   if ( DumpByTime )
   {
      dTime[NdTime] = DumpTime - Time[lv];

      if ( dTime[NdTime] <= 0.0 )
      {
         Aux_Message( stderr, "********************************************************************************\n" );
         Aux_Message( stderr, "ERROR : dTime (%20.14e) <= 0.0, something is wrong !!\n", dTime[NdTime] );
         Aux_Message( stderr, "        (DumpTime %20.14e, Time %20.14e, lv %d)\n", DumpTime, Time[lv], lv );
         Aux_Message( stderr, "        Rank <%d>, file <%s>, line <%d>, function <%s>\n",
                      MPI_Rank, __FILE__, __LINE__, __FUNCTION__ );
         Aux_Message( stderr, "********************************************************************************\n" );
         MPI_Exit();
      }

      sprintf( dTime_Name[NdTime++], "%s", "Data_Dump" );
   }


// 1.5 CRITERION FIVE : match the program end time
// =============================================================================================================
   dTime[NdTime] = END_T - Time[lv];

   if ( dTime[NdTime] <= 0.0 )
   {
      Aux_Message( stderr, "********************************************************************************\n" );
      Aux_Message( stderr, "ERROR : dTime (%20.14e) <= 0.0, something is wrong !!\n", dTime[NdTime] );
      Aux_Message( stderr, "        (END_T %20.14e, Time %20.14e, lv %d)\n", END_T, Time[lv], lv );
      Aux_Message( stderr, "        Rank <%d>, file <%s>, line <%d>, function <%s>\n",
                   MPI_Rank, __FILE__, __LINE__, __FUNCTION__ );
      Aux_Message( stderr, "********************************************************************************\n" );
      MPI_Exit();
   }

   sprintf( dTime_Name[NdTime++], "%s", "End_Time" );


// 1.6 CRITERION SIX : user-defined criteria
// =============================================================================================================
   if ( OPT__DT_USER )
   {
      if ( Mis_GetTimeStep_User_Ptr != NULL )
      {
         dTime[NdTime] = dTime_dt * Mis_GetTimeStep_User_Ptr( lv, dTime_dt );
         sprintf( dTime_Name[NdTime++], "%s", "User" );
      }

      else
         Aux_Error( ERROR_INFO, "Mis_GetTimeStep_User_Ptr == NULL for OPT__DT_USER !!\n" );
   }


// 1.7 CRITERION SEVEN : phase rotation ##ELBDM ONLY##
// =============================================================================================================
#  if ( MODEL == ELBDM )
   if ( DT__PHASE != 0.0 )
   {
      dTime[NdTime] = dTime_dt * ELBDM_GetTimeStep_Phase( lv );
      sprintf( dTime_Name[NdTime++], "%s", "ELBDM_Phase" );

//    when fluid is freezed, disable this criterion by resetting it to a huge value
      if ( OPT__FREEZE_FLUID )   dTime[NdTime-1] = HUGE_NUMBER;
   }
#  endif


// 1.8 CRITERION EIGHT : particle evolution
// =============================================================================================================
#  ifdef PARTICLE
   Par_GetTimeStep_VelAcc( dTime[NdTime], dTime[NdTime+1], lv );

   dTime[NdTime] *= dTime_dt;
   sprintf( dTime_Name[NdTime++], "%s", "Par_Vel" );

#  ifdef MASSIVE_PARTICLES
   const bool  UseAcc = ( DT__PARACC > 0.0 );
#  else
   const bool  UseAcc = false;
#  endif

   if ( UseAcc ) {
   dTime[NdTime] *= dTime_dt;
   sprintf( dTime_Name[NdTime++], "%s", "Par_Acc" ); }
#  endif


// 1.9 CRITERION NINE : maximum velocity dS/dx ##ELBDM PHASE SOLVER ONLY##
// =============================================================================================================
#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   if ( amr->use_wave_flag[lv] ) {
      dTime[NdTime] = HUGE_NUMBER;
   } else {
      dTime[NdTime] = dTime_dt * ELBDM_GetTimeStep_Hybrid_Velocity( lv );
   }

   sprintf( dTime_Name[NdTime++], "%s", "Hybrid_Vel" );
#  endif


// 1.10 CRITERION TEN : Grackle cooling time
// =============================================================================================================
#  ifdef SUPPORT_GRACKLE
   if ( DT__GRACKLE_COOLING >= 0.0 ) {
      dTime[NdTime] = dTime_dt * Grackle_GetTimeStep_CoolingTime( lv );
      sprintf( dTime_Name[NdTime++], "%s", "Grackle_TCool" );

//    when fluid is frozen, disable this criterion by resetting it to a huge value
      if ( OPT__FREEZE_FLUID  &&  ! OPT__UNFREEZE_GRACKLE )   dTime[NdTime-1] = HUGE_NUMBER;
   }
#  endif


// 1.11 CRITERION ELEVEN : exact-cooling source term
// =============================================================================================================
#  ifdef EXACT_COOLING
   if ( SrcTerms.ExactCooling  &&  SrcTerms.EC_dtCoef >= 0.0 )
   {
      dTime[NdTime] = dTime_dt * Mis_GetTimeStep_ExactCooling( lv, dTime_dt );
      sprintf( dTime_Name[NdTime++], "%s", "ExactCooling" );
   }
#  endif



// 1.12 CRITERION TWELVE : levels sharing the same time-step as the base level
// =============================================================================================================
   const int SyncLv = ( OPT__DT_LEVEL == DT_LEVEL_FLEXIBLE ) ? OPT__DT_SYNC_LV : 0;

   if ( SyncLv > 0  &&  !CriteriaOnly )
   {
      dTime[NdTime] = HUGE_NUMBER;

      if ( lv == 0 )
      for (int TLv=1; TLv<=SyncLv; TLv++)
         dTime[NdTime] = fmin( dTime[NdTime], Mis_GetTimeStep( TLv, NULL_REAL, 1.0, true ) );

      sprintf( dTime_Name[NdTime++], "%s", "Sync_Lvs" );
   }



// 2. get the minimum time-step from all criteria
// =============================================================================================================
// 2.1 loop over all dt criteria
   double dTime_min = HUGE_NUMBER;

   for (int t=0; t<NdTime; t++)
   {
//    data dumps and the end time are considered on the base level
      if (  CriteriaOnly  &&  ( strcmp( dTime_Name[t], "End_Time" ) == 0  ||  strcmp( dTime_Name[t], "Data_Dump" ) == 0 )  )
         continue;

      dTime_min = fmin( dTime_min, dTime[t] );
   }

   if ( CriteriaOnly )
   {
      dTime_AllLv[lv] = dTime_min;

      delete [] dTime_Name;
      delete [] dTime;

      return dTime_min;
   }

// ABL: prescribed dt (diagnostic). Report when the prescribed dt exceeds what the criteria would allow.
   if ( ABL_DT_BASE > 0.0 )
   {
      double dTime_crit = HUGE_NUMBER;   // physical criteria only (exclude end time / dump time)
      for (int t=0; t<NdTime; t++)
         if ( strcmp( dTime_Name[t], "End_Time" ) != 0  &&  strcmp( dTime_Name[t], "Data_Dump" ) != 0 )
            dTime_crit = fmin( dTime_crit, dTime[t] );
      double dTime_abl = dTime_dt*Abl_PrescribedDt( lv );
      dTime_abl = fmin( dTime_abl, END_T - Time[lv] );
      if ( DumpByTime )   dTime_abl = fmin( dTime_abl, DumpTime - Time[lv] );
      if ( lv > 0 )       dTime_abl = fmin( dTime_abl, dTime_SyncFaLv );
      if ( MPI_Rank == 0 )
         Aux_Message( stdout, "ABL_DT lv %d t %.17e dt %.17e dt_crit %.17e ratio %.4f\n",
                      lv, Time[lv], dTime_abl, dTime_crit, dTime_dt*Abl_PrescribedDt( lv )/dTime_crit );
      dTime_AllLv[lv] = dTime_abl;
      delete [] dTime_Name;
      delete [] dTime;
      return dTime_abl;
   }


// 2.2 record the physical time interval
// --> here we do not consider the time-step required to synchronize with the parent level (i.e., dTime_SyncFaLv)
   dTime_AllLv[lv] = dTime_min;


// 2.3 synchronize with the parent level
// --> increase dt at the current level by a small factor in order to synchronize with the parent level
// --> levels sharing the same time-step always synchronize with the parent level
//     (the base level has already considered the dt criteria on all these levels)
   const bool SameAsFaLv = ( lv > 0  &&  lv <= SyncLv );

   if ( OPT__DT_LEVEL == DT_LEVEL_FLEXIBLE )
   {
      if ( lv > 0 )
      {
         if ( dTime_SyncFaLv <= 0.0 )
            Aux_Error( ERROR_INFO, "dTime_SyncFaLv (%20.14e) <= 0.0, something is wrong !!\n", dTime_SyncFaLv );

         if ( SameAsFaLv  ||  (1.0+DT__SYNC_PARENT_LV)*dTime_min >= dTime_SyncFaLv )    dTime_min = dTime_SyncFaLv;
      }

      dTime[NdTime] = dTime_SyncFaLv;
      sprintf( dTime_Name[NdTime++], "%s", "Sync_FaLv" );
   }


// 2.4 synchronize with the children level
// --> reduce dt at the current level by a small factor in order to synchronize with the children level easier
// --> assuming that dt at the children level is already known and won't change much in the next sub-step
// --> this could remove the additional sub-steps at the children level required to synchronize with this level
//     (these additional sub-steps usually have much smaller time-steps compared to the CFL condition)
// --> note that we do not apply this adjustment when this level is going to synchronize with its parent level
//     (i.e., dTime_min == dTime_SyncFaLv)
   if ( OPT__DT_LEVEL == DT_LEVEL_FLEXIBLE  &&  DT__SYNC_CHILDREN_LV > 0.0 )
   {
//    the base level represents all levels sharing the same time-step
      const int    SonLv           = ( lv == 0 ) ? SyncLv+1 : lv+1;
      const bool   Try2SyncSon     = ( SonLv <= TOP_LEVEL  &&  NPatchTotal[SonLv] > 0  &&  dTime_min != dTime_SyncFaLv );
      const double dTime_SyncSonLv = ( Try2SyncSon ) ? 2.0*dTime_AllLv[SonLv] : NULL_REAL;

      if ( Try2SyncSon  &&  dTime_min > dTime_SyncSonLv  &&  dTime_min*(1.0-DT__SYNC_CHILDREN_LV) < dTime_SyncSonLv )
         dTime_min = dTime_SyncSonLv;

      dTime[NdTime] = dTime_SyncSonLv;
      sprintf( dTime_Name[NdTime++], "%s", "Sync_SonLv" );
   }


// 2.5 apply a maximum allowed dt
   if ( DT__MAX >= 0.0 )    dTime_min = MIN( dTime_min, DT__MAX );


// 2.5b use equal sub-steps
// --> divide the time left on the parent level (lv > 0) or until the next data dump or the end of the simulation (lv = 0)
//     into equal steps instead of taking full steps followed by a short one
// --> dt criteria still determine the maximum step, which may be exceeded by at most DT__SYNC_PARENT_LV on lv > 0 as in 2.3
// --> replaces 2.3 and 2.4, except for levels sharing the same time-step
   if ( OPT__DT_EQUAL_SUBSTEP  &&  OPT__DT_LEVEL == DT_LEVEL_FLEXIBLE  &&  !SameAsFaLv )
   {
      double dTime_max = ( DT__MAX >= 0.0 ) ? DT__MAX : HUGE_NUMBER;

//    maximum step allowed by the dt criteria
      for (int t=0; t<NdTime; t++)
      {
         if (  strcmp( dTime_Name[t], "End_Time"  ) != 0  &&  strcmp( dTime_Name[t], "Data_Dump"  ) != 0  &&
               strcmp( dTime_Name[t], "Sync_FaLv" ) != 0  &&  strcmp( dTime_Name[t], "Sync_SonLv" ) != 0    )
            dTime_max = fmin( dTime_max, dTime[t] );
      }

//    time interval to be divided
      double dTime_left;

      if ( lv > 0 )
         dTime_left = dTime_SyncFaLv;
      else
      {
         dTime_left = END_T - Time[lv];
         if ( DumpByTime )    dTime_left = fmin( dTime_left, DumpTime - Time[lv] );
      }

//    subtract a tiny value to avoid an additional sub-step caused by round-off errors
      const double Tolerance = ( lv > 0 ) ? DT__SYNC_PARENT_LV : 0.0;
      const double NSubStep  = fmax( 1.0, ceil( dTime_left/( dTime_max*(1.0+Tolerance) ) - 1.0e-9 ) );

      dTime_min = ( NSubStep == 1.0 ) ? dTime_left : dTime_left/NSubStep;

//    OPT__DT_MIN_COST: take a smaller step if this reduces the total amount of work on all levels
//    --> all dt criteria are still evaluated in every sub-step and determine the minimum number of sub-steps
      if ( OPT__DT_MIN_COST )
      {
         if ( lv == 0 )
            dTime_min = MinCostStep( dTime_left, dTime_max );

         else if ( dTime_Plan[lv] > 0.0 )
         {
            const double NPlan = floor( dTime_left/dTime_Plan[lv] + 0.1 );

            if ( NPlan > NSubStep )    dTime_min = dTime_left/NPlan;
         }
      }
   } // if ( OPT__DT_EQUAL_SUBSTEP  &&  OPT__DT_LEVEL == DT_LEVEL_FLEXIBLE )


// 2.6 reduce dt for AUTO_REDUCE_DT
// --> must do this AFTER checking all other dt criteria
   if ( AUTO_REDUCE_DT )   dTime_min *= AutoReduceDtCoeff;



// 3. record the dt info
// =============================================================================================================
   if ( OPT__RECORD_DT  &&  MPI_Rank == 0 )
   {
      if ( FirstTime  &&  Aux_CheckFileExist(FileName) )
            Aux_Message( stderr, "WARNING : file \"%s\" already exists !!\n", FileName );

//    keep the file open and only flush it once per root step since opening a file may take tens of milliseconds on network disks
      static FILE *File      = NULL;
      static long  FlushStep = -1;

      if ( File == NULL )
      {
         File = fopen( FileName, "a" );
         if ( File == NULL )   Aux_Error( ERROR_INFO, "cannot open file \"%s\" !!\n", FileName );
         setvbuf( File, NULL, _IOFBF, 1<<20 );
      }

//    header
      if ( FirstTime )
      {
         fprintf( File, "#%3s  %8s  %8s  %13s  %13s  %13s", "Lv", "Step", "Counter", "TimeOld", "TimeNew", "dTime" );

#        ifdef COMOVING
         fprintf( File, "  %13s", "dTime_dt" );
#        endif

         for (int t=0; t<NdTime; t++)
         fprintf( File, "  %13s", dTime_Name[t] );

         if ( AUTO_REDUCE_DT )
         fprintf( File, "  %13s", "AutoRedDt" );

         fprintf( File, "\n" );
      }

//    dt info
      fprintf( File, "%4d  %8ld  %8ld  %13.7e  %13.7e  %13.7e",
               lv, Step, AdvanceCounter[lv], Time[lv], Time[lv]+dTime_min, dTime_min );

#     ifdef COMOVING
      fprintf( File, "  %13.7e", dTime_dt );
#     endif

      for (int t=0; t<NdTime; t++)
      fprintf( File, "  %13.7e", dTime[t] );

      if ( AUTO_REDUCE_DT )
      fprintf( File, "  %13.7e", AutoReduceDtCoeff );

      fprintf( File, "\n" );

      if ( Step != FlushStep )
      {
         fflush( File );
         FlushStep = Step;
      }
   } // if ( OPT__RECORD_DT  &&  MPI_Rank == 0 )



// 4. verify time-step
// =============================================================================================================
   if ( dTime_min <= 0.0  ||  !Aux_IsFinite(dTime_min) )
      Aux_Error( ERROR_INFO, "incorrect time-step (dTime_min = %20.14e) !!\n", dTime_min );

// time synchronization may fail if dt/t is close to the round-off error limit
// --> e.g., temporal interpolation in Prepare_PatchData() may fail
   if (  Mis_CompareRealValue( Time[lv]+dTime_min, Time[lv], NULL, false )  )
      Aux_Error( ERROR_INFO, "time-step is too small (lv=%d, dt=%20.14e, t=%20.14e, dt/t=%20.14e, max_error=%20.14e) !!\n",
                 lv, dTime_min, Time[lv], dTime_min/Time[lv], MAX_ERROR_DBL );



   delete [] dTime_Name;
   delete [] dTime;
   FirstTime = false;

   return dTime_min;

} // FUNCTION : Mis_GetTimeStep



//-------------------------------------------------------------------------------------------------------
// Function    :  SubStepPlan
// Description :  Find the numbers of sub-steps on levels lv ... MaxLv with the least work for a given parent step
//
// Note        :  1. For OPT__DT_MIN_COST
//                2. The number of sub-steps must be an integer on each level. Therefore, a slightly larger number on a coarse
//                   level can lead to fewer steps on the levels above, which usually hold most of the patches.
//                   --> Try the minimum number of sub-steps and up to two more on each level
//
// Parameter   :  lv        : Target level
//                MaxLv     : Maximum level with patches
//                dTime     : Time-step of the parent level
//                dTime_max : Maximum time-steps allowed on all levels
//                Cost      : Work of a single step on all levels
//                NSub      : Number of sub-steps per parent step on all levels (to be returned)
//
// Return      :  Work on levels lv ... MaxLv for one parent step, NSub[lv ... MaxLv]
//-------------------------------------------------------------------------------------------------------
double SubStepPlan( const int lv, const int MaxLv, const double dTime, const double dTime_max[], const double Cost[], int NSub[] )
{

   if ( lv > MaxLv )    return 0.0;

   const int NMin = (int)fmax( 1.0, ceil( dTime/dTime_max[lv] - 1.0e-9 ) );
   double    Best = HUGE_NUMBER;
   int       NSub_Try[NLEVEL];

   for (int N=NMin; N<=NMin+2; N++)
   {
      const double Work = N*(  Cost[lv] + SubStepPlan( lv+1, MaxLv, dTime/N, dTime_max, Cost, NSub_Try )  );

      if ( Work < Best*(1.0-1.0e-6) )
      {
         Best     = Work;
         NSub[lv] = N;
         for (int l=lv+1; l<=MaxLv; l++)  NSub[l] = NSub_Try[l];
      }
   }

   return Best;

} // FUNCTION : SubStepPlan



//-------------------------------------------------------------------------------------------------------
// Function    :  MinCostStep
// Description :  Find the base-level time-step with the least work per unit time
//
// Note        :  1. For OPT__DT_MIN_COST
//                2. All levels are synchronized when this function is invoked --> collect the dt criteria on all levels
//                3. Work = number of patch updates + number of Poisson solves
//                   --> For OPT__POT_SYNC_LV, gravity on all levels below is solved in each step on that level as well
//                4. Assume that dt on refinement levels may decrease slightly within one base-level step (less than 1% in a cosmological test)
//                5. Set dTime_Plan[]
//
// Parameter   :  dTime_left : Time left until the next data dump or the end of the simulation
//                dTime_max0 : Maximum base-level step allowed by the dt criteria
//
// Return      :  Base-level time-step
//-------------------------------------------------------------------------------------------------------
double MinCostStep( const double dTime_left, const double dTime_max0 )
{

   const double Safety   = 0.99;
   const double MinRatio = 0.6;     // minimum step in units of the maximum step
   const int    NTry     = 200;

   int    MaxLv = 0;
   double dTime_max[NLEVEL], Cost[NLEVEL];

   for (int lv=0; lv<NLEVEL; lv++)
   {
      dTime_Plan[lv] = -1.0;
      Cost      [lv] = 0.0;
   }

   for (int lv=1; lv<NLEVEL  &&  NPatchTotal[lv]>0; lv++)
   {
      dTime_max[lv] = Mis_GetTimeStep( lv, NULL_REAL, 1.0, true )*( 1.0 + DT__SYNC_PARENT_LV )*Safety;
      MaxLv         = lv;
   }

   for (int lv=0; lv<=MaxLv; lv++)
   {
      Cost[lv] += NPatchTotal[lv];

#     ifdef GRAVITY
      if ( OPT__SELF_GRAVITY  ||  OPT__EXT_POT )
         Cost[ ( lv < OPT__POT_SYNC_LV ) ? MIN(OPT__POT_SYNC_LV,MaxLv) : lv ] += NPatchTotal[lv];
#     endif
   }


// candidates: (i) divide dTime_left into equal steps, (ii) any step when dTime_left is much longer than a single step
   const double NMin      = fmax( 1.0, ceil( dTime_left/dTime_max0 - 1.0e-9 ) );
   const bool   AnyStep   = ( NMin >= 10.0 );
   double       Best_Work = HUGE_NUMBER;
   double       Best_dt   = dTime_left/NMin;
   int          NSub[NLEVEL], Best_NSub[NLEVEL];

   for (int t=0; t<NTry; t++)
   {
      const double dt = ( AnyStep ) ? dTime_max0*( 1.0 - (1.0-MinRatio)*t/NTry ) : dTime_left/(NMin+t);

      if ( t > 0  &&  dt < MinRatio*Best_dt  &&  dt < MinRatio*dTime_max0 )  break;

//    each base-level step has some additional cost (e.g., FFT, load balancing, and data analysis) --> prefer longer steps
      const double Work = (  Cost[0] + SubStepPlan( 1, MaxLv, dt, dTime_max, Cost, NSub )  )/dt*
                          (  1.0 + 0.03*( dTime_max0/dt - 1.0 )  );

      if ( Work < Best_Work*0.999 )
      {
         Best_Work = Work;
         Best_dt   = dt;
         for (int lv=1; lv<=MaxLv; lv++)  Best_NSub[lv] = NSub[lv];
      }
   }

   double dt = Best_dt;

   for (int lv=1; lv<=MaxLv; lv++)
   {
      dt            /= Best_NSub[lv];
      dTime_Plan[lv] = dt;
   }

   return Best_dt;

} // FUNCTION : MinCostStep
