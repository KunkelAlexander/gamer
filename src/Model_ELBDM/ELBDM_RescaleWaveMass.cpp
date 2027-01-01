#include "GAMER.h"

#if ( MODEL == ELBDM )

#include <sys/time.h>


// opt-in weighted global mass correction of the wave levels (environment variable GAMER_RESCALE_WAVE_MASS=1)
static bool   WM_Enabled   = false;
static double WM_Target    = NULL_REAL;      // target leaf mass
static double WM_Cap       = 1.0e-2;         // maximum allowed |eps| per patch
static long   WM_DumpStep  = -1;             // GAMER_RESCALE_WAVE_MASS_DUMP: step at which to write the per-patch weights (debugging)




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_EnvSwitch
// Description :  Read an on/off environment variable ("1" = on; "0" = off; unset or empty = Default; anything else aborts)
//-------------------------------------------------------------------------------------------------------
bool ELBDM_EnvSwitch( const char *Name, const bool Default )
{

   const char *Str = getenv( Name );

   if ( Str == NULL  ||  Str[0] == '\0' )    return Default;
   if ( strcmp( Str, "0" ) == 0 )            return false;
   if ( strcmp( Str, "1" ) == 0 )            return true;

   Aux_Error( ERROR_INFO, "environment variable %s = \"%s\" (must be 0 or 1) !!\n", Name, Str );
   return false;

} // FUNCTION : ELBDM_EnvSwitch



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_EnvDouble
// Description :  Read a floating-point environment variable (return Default if unset or empty; abort if malformed)
//-------------------------------------------------------------------------------------------------------
double ELBDM_EnvDouble( const char *Name, const double Default )
{

   const char *Str = getenv( Name );

   if ( Str == NULL  ||  Str[0] == '\0' )    return Default;

   char *End = NULL;
   const double Value = strtod( Str, &End );

   if ( End == Str  ||  *End != '\0'  ||  !Aux_IsFinite(Value) )
      Aux_Error( ERROR_INFO, "cannot parse environment variable %s = \"%s\" !!\n", Name, Str );

   return Value;

} // FUNCTION : ELBDM_EnvDouble



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_IsWaveLevel
//-------------------------------------------------------------------------------------------------------
bool ELBDM_IsWaveLevel( const int lv )
{

#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   return amr->use_wave_flag[lv];
#  else
   return true;
#  endif

} // FUNCTION : ELBDM_IsWaveLevel



static double WallTime()
{
   struct timeval tv;
   gettimeofday( &tv, NULL );
   return (double)tv.tv_sec + 1.0e-6*(double)tv.tv_usec;
}



//-------------------------------------------------------------------------------------------------------
// Function    :  LeafPatchMass
// Description :  Mass (sum of DENS times cell volume) of one patch using the current fluid sandglass
//-------------------------------------------------------------------------------------------------------
static double LeafPatchMass( const int lv, const int PID )
{

   const real (*Dens)[PS1][PS1] = amr->patch[ amr->FluSg[lv] ][lv][PID]->fluid[DENS];
   double Sum = 0.0;

   for (int k=0; k<PS1; k++)
   for (int j=0; j<PS1; j++)
   for (int i=0; i<PS1; i++)  Sum += (double)Dens[k][j][i];

   return Sum*CUBE( amr->dh[lv] );

} // FUNCTION : LeafPatchMass



//-------------------------------------------------------------------------------------------------------
// Function    :  PatchWeight
// Description :  Sum over the three axes of |4th difference of psi = REAL + i*IMAG|^2, using only cells inside
//                the patch, times the cell volume
//                --> same definition as numpy.diff( psi, 4, axis ) summed over axis = 0, 1, 2
//-------------------------------------------------------------------------------------------------------
static double PatchWeight( const int lv, const int PID )
{

   const int FluSg = amr->FluSg[lv];
   double Sum = 0.0;

   for (int v=0; v<2; v++)
   {
      const real *F = &amr->patch[FluSg][lv][PID]->fluid[ (v==0)?REAL:IMAG ][0][0][0];

      for (int d=0; d<3; d++)
      {
         const int Stride  = ( d == 0 ) ? 1 : ( d == 1 ) ? PS1 : PS1*PS1;
         const int Stride1 = ( d == 0 ) ? PS1 : 1;                          // the two transverse directions
         const int Stride2 = ( d == 2 ) ? PS1 : PS1*PS1;

         for (int b=0; b<PS1; b++)
         for (int a=0; a<PS1; a++)
         {
            const real *Line = F + a*Stride1 + b*Stride2;

            for (int s=0; s<PS1-4; s++)
            {
               const double D4 =       (double)Line[ (s  )*Stride ]
                                 - 4.0*(double)Line[ (s+1)*Stride ]
                                 + 6.0*(double)Line[ (s+2)*Stride ]
                                 - 4.0*(double)Line[ (s+3)*Stride ]
                                 +     (double)Line[ (s+4)*Stride ];
               Sum += D4*D4;
            }
         }
      } // for (int d=0; d<3; d++)
   } // for (int v=0; v<2; v++)

   return Sum*CUBE( amr->dh[lv] );

} // FUNCTION : PatchWeight



//-------------------------------------------------------------------------------------------------------
// Function    :  TotalLeafMass
// Description :  Total mass of the leaf patches on all levels and all ranks
//-------------------------------------------------------------------------------------------------------
static double TotalLeafMass()
{

   double Mass = 0.0;

   for (int lv=0; lv<NLEVEL; lv++)
   {
      const int NReal = amr->NPatchComma[lv][1];
      double *PMass = new double [NReal];

#     pragma omp parallel for schedule( dynamic, 32 )
      for (int PID=0; PID<NReal; PID++)
         PMass[PID] = ( amr->patch[0][lv][PID]->son == -1 ) ? LeafPatchMass( lv, PID ) : 0.0;

//    serial sum to get a deterministic result
      for (int PID=0; PID<NReal; PID++)   Mass += PMass[PID];

      delete [] PMass;
   }

   double MassAll;
   MPI_Allreduce( &Mass, &MassAll, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );

   return MassAll;

} // FUNCTION : TotalLeafMass



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_RescaleWaveMass_Init
// Description :  Check the settings of GAMER_RESCALE_WAVE_MASS and record the target mass
//
// Note        :  1. Invoked by main() right before the main loop
//                2. Target mass = total leaf mass before the first evolution step of this run, or the value of the
//                   environment variable GAMER_RESCALE_MASS_TARGET (for restarts; code units of Record__Conservation)
//                3. Requires OPT__CORR_AFTER_ALL_SYNC = 1 since the correction is applied in Flu_CorrAfterAllSync()
//-------------------------------------------------------------------------------------------------------
void ELBDM_RescaleWaveMass_Init()
{

   WM_Enabled = ELBDM_EnvSwitch( "GAMER_RESCALE_WAVE_MASS", false );

   if ( !WM_Enabled )   return;


   if ( OPT__CORR_AFTER_ALL_SYNC != CORR_AFTER_SYNC_EVERY_STEP )
      Aux_Error( ERROR_INFO, "GAMER_RESCALE_WAVE_MASS requires OPT__CORR_AFTER_ALL_SYNC = 1 (current value %d) !!\n",
                 (int)OPT__CORR_AFTER_ALL_SYNC );

   if ( ELBDM_RESCALE_MASS_ERROR )
      Aux_Error( ERROR_INFO, "GAMER_RESCALE_WAVE_MASS and ELBDM_RESCALE_MASS_ERROR cannot be enabled at the same time !!\n" );

   WM_Cap      = ELBDM_EnvDouble( "GAMER_RESCALE_MASS_CAP", 1.0e-2 );
   WM_DumpStep = (long)ELBDM_EnvDouble( "GAMER_RESCALE_WAVE_MASS_DUMP", -1.0 );

   if ( WM_Cap <= 0.0  ||  WM_Cap >= 1.0 )
      Aux_Error( ERROR_INFO, "GAMER_RESCALE_MASS_CAP = %14.7e must lie in (0,1) !!\n", WM_Cap );

   const double MassNow = TotalLeafMass();
   WM_Target = ELBDM_EnvDouble( "GAMER_RESCALE_MASS_TARGET", MassNow );

   if ( !Aux_IsFinite(WM_Target)  ||  WM_Target <= 0.0 )
      Aux_Error( ERROR_INFO, "incorrect target mass %24.16e !!\n", WM_Target );

   if ( MPI_Rank == 0 )
   {
      Aux_Message( stdout, "GAMER_RESCALE_WAVE_MASS enabled: target mass = %.16e (current leaf mass %.16e, relative difference %.3e), "
                   "cap = %.3e\n", WM_Target, MassNow, (WM_Target-MassNow)/MassNow, WM_Cap );

      if ( OPT__INIT == INIT_BY_RESTART  &&  getenv("GAMER_RESCALE_MASS_TARGET") == NULL )
         Aux_Message( stderr, "WARNING : restart without GAMER_RESCALE_MASS_TARGET --> the target is the mass of the restart data !!\n" );

      char FileName[2*MAX_STRING];
      sprintf( FileName, "%s/Record__WaveMassRescale", OUTPUT_DIR );

      const bool Exist = Aux_CheckFileExist( FileName );
      FILE *File = fopen( FileName, "a" );

      if ( !Exist )
      fprintf( File, "#%9s %16s %24s %24s %16s %16s %13s %9s %11s %16s %11s\n",
               "Step", "Time", "M_target", "M_before", "D=Target-M", "W", "max|eps|", "NClamped", "NWavePatch",
               "M_after-Target", "Time[s]" );
      fprintf( File, "# target %.17e  (reuse with GAMER_RESCALE_MASS_TARGET)\n", WM_Target );
      fclose( File );
   }

} // FUNCTION : ELBDM_RescaleWaveMass_Init



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_RescaleWaveMass
// Description :  Return the global mass deficit D = M_target - M to the leaf patches on the wave levels, weighted by
//                the sum of the squared 4th differences of psi (GramFE loses mass preferentially at short wavelengths)
//
// Note        :  1. Opt-in via the environment variable GAMER_RESCALE_WAVE_MASS=1
//                2. Invoked by Flu_CorrAfterAllSync() before restricting data, so that restriction and the Poisson
//                   solver see the corrected data
//                3. eps_p = D*w_p/sum(w)/mass_p, clamped to |eps_p| <= cap; REAL,IMAG *= sqrt(1+eps_p);
//                   DENS = REAL^2 + IMAG^2
//                4. Only the current fluid sandglass is modified; the other one holds the data of the previous
//                   step and is overwritten by the next fluid update before it is used for temporal interpolation
//                5. Since D is measured against a fixed target, anything not returned in one step (clamping,
//                   round-off) is returned later
//-------------------------------------------------------------------------------------------------------
void ELBDM_RescaleWaveMass()
{

   if ( !WM_Enabled )   return;

#  ifdef GRAVITY
   ELBDM_GhostBlock_ResetPsi( -1 );
#  endif

   if ( OPT__CORR_AFTER_ALL_SYNC != CORR_AFTER_SYNC_EVERY_STEP )
      Aux_Error( ERROR_INFO, "GAMER_RESCALE_WAVE_MASS requires OPT__CORR_AFTER_ALL_SYNC = 1 !!\n" );

   static long LastStep = -1;
   if ( Step == LastStep )
   {
      Aux_Message( stderr, "WARNING : %s invoked twice in step %ld --> ignored !!\n", __FUNCTION__, Step );
      return;
   }
   LastStep = Step;


   const double Time0 = WallTime();

// 1. total leaf mass and the weights of the wave-level leaf patches
   double *PMass[NLEVEL], *PWeight[NLEVEL];
   double Local[3] = { 0.0, 0.0, 0.0 };    // mass, weight, number of wave leaf patches

   for (int lv=0; lv<NLEVEL; lv++)
   {
      const int  NReal = amr->NPatchComma[lv][1];
      const bool Wave  = ELBDM_IsWaveLevel( lv );

      PMass  [lv] = new double [NReal];
      PWeight[lv] = new double [NReal];

#     pragma omp parallel for schedule( dynamic, 32 )
      for (int PID=0; PID<NReal; PID++)
      {
         const bool Leaf = ( amr->patch[0][lv][PID]->son == -1 );

         PMass  [lv][PID] = ( Leaf )         ? LeafPatchMass( lv, PID ) : 0.0;
         PWeight[lv][PID] = ( Leaf && Wave ) ? PatchWeight  ( lv, PID ) : -1.0;    // -1: not a target
      }

      for (int PID=0; PID<NReal; PID++)
      {
         Local[0] += PMass[lv][PID];

         if ( PWeight[lv][PID] >= 0.0 )
         {
//          guard against non-finite values
            if ( !Aux_IsFinite(PWeight[lv][PID])  ||  !Aux_IsFinite(PMass[lv][PID]) )   PWeight[lv][PID] = 0.0;

            Local[1] += PWeight[lv][PID];
            Local[2] += 1.0;
         }
      }
   } // for (int lv=0; lv<NLEVEL; lv++)

   double Global[3];
   MPI_Allreduce( Local, Global, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );

   const double Mass      = Global[0];
   const double Weight    = Global[1];
   const long   NWave     = (long)Global[2];
   const double Deficit   = WM_Target - Mass;
   const bool   DoRescale = Aux_IsFinite(Deficit)  &&  Aux_IsFinite(Weight)  &&  Weight > 0.0;

   if ( !DoRescale  &&  MPI_Rank == 0 )
      Aux_Message( stderr, "WARNING : %s skipped at step %ld (M = %14.7e, sum of weights = %14.7e, %ld wave leaf patches) !!\n",
                   __FUNCTION__, Step, Mass, Weight, NWave );


// 2. rescale the wave function
   double MaxEps = 0.0, NClamp = 0.0, MassAfter = 0.0;

   for (int lv=0; lv<NLEVEL; lv++)
   {
      const int NReal = amr->NPatchComma[lv][1];
      const int FluSg = amr->FluSg[lv];
      double *Eps     = new double [NReal];
      char   *Clamped = new char   [NReal];

#     pragma omp parallel for schedule( dynamic, 32 )
      for (int PID=0; PID<NReal; PID++)
      {
         Eps    [PID] = 0.0;
         Clamped[PID] = 0;

         if ( !DoRescale  ||  PWeight[lv][PID] <= 0.0  ||  !( PMass[lv][PID] > 0.0 ) )    continue;

         double e = Deficit*( PWeight[lv][PID]/Weight )/PMass[lv][PID];

         if ( !Aux_IsFinite(e) )    continue;
         if ( fabs(e) > WM_Cap )  {  e = ( e > 0.0 ) ? WM_Cap : -WM_Cap;   Clamped[PID] = 1;  }

         const double Scale = sqrt( 1.0 + e );
         real (*Re)[PS1][PS1] = amr->patch[FluSg][lv][PID]->fluid[REAL];
         real (*Im)[PS1][PS1] = amr->patch[FluSg][lv][PID]->fluid[IMAG];
         real (*De)[PS1][PS1] = amr->patch[FluSg][lv][PID]->fluid[DENS];

         for (int k=0; k<PS1; k++)
         for (int j=0; j<PS1; j++)
         for (int i=0; i<PS1; i++)
         {
//          multiply in double precision to avoid a systematic rounding of the scale factor in single-precision runs
            Re[k][j][i] = (real)( (double)Re[k][j][i]*Scale );
            Im[k][j][i] = (real)( (double)Im[k][j][i]*Scale );
            De[k][j][i] = SQR( Re[k][j][i] ) + SQR( Im[k][j][i] );
         }

         Eps[PID] = e;
      } // for (int PID=0; PID<NReal; PID++)

      for (int PID=0; PID<NReal; PID++)
      {
         MaxEps  = MAX( MaxEps, fabs(Eps[PID]) );
         NClamp += Clamped[PID];

         if ( amr->patch[0][lv][PID]->son == -1 )
            MassAfter += ( Eps[PID] != 0.0 ) ? LeafPatchMass( lv, PID ) : PMass[lv][PID];
      }

      delete [] Eps;
      delete [] Clamped;
   } // for (int lv=0; lv<NLEVEL; lv++)


// 3. update the buffer patches on the wave levels
   for (int lv=0; lv<NLEVEL; lv++)
   {
      if ( NPatchTotal[lv] == 0  ||  !ELBDM_IsWaveLevel(lv) )  continue;

      Buf_GetBufferData( lv, amr->FluSg[lv], NULL_INT, NULL_INT, DATA_GENERAL, _REAL|_IMAG|_DENS, _NONE,
                         Flu_ParaBuf, USELB_YES );
   }


// 4. record
   double Sum[2] = { NClamp, MassAfter }, SumAll[2], MaxEpsAll;
   MPI_Allreduce( Sum,     SumAll,     2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
   MPI_Allreduce( &MaxEps, &MaxEpsAll, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );

   const double Elapsed = WallTime() - Time0;

   if ( MPI_Rank == 0 )
   {
      char FileName[2*MAX_STRING];
      sprintf( FileName, "%s/Record__WaveMassRescale", OUTPUT_DIR );

      FILE *File = fopen( FileName, "a" );
      fprintf( File, "%10ld %16.9e %24.16e %24.16e %16.8e %16.8e %13.5e %9ld %11ld %16.8e %11.4e\n",
               Step, Time[0], WM_Target, Mass, Deficit, Weight, MaxEpsAll, (long)SumAll[0], NWave,
               SumAll[1]-WM_Target, Elapsed );
      fclose( File );
   }


// 5. debugging: per-patch weights and masses of the corrected state (for an independent check against a data dump)
   if ( Step == WM_DumpStep )
   {
      char FileName[2*MAX_STRING];
      sprintf( FileName, "%s/WaveMassWeights_Step%09ld_Rank%05d", OUTPUT_DIR, Step, MPI_Rank );

      FILE *File = fopen( FileName, "w" );
      fprintf( File, "# lv  corner_x corner_y corner_z  weight_after  mass_after  weight_before  mass_before\n" );

      for (int lv=0; lv<NLEVEL; lv++)
      for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)
      {
         if ( PWeight[lv][PID] < 0.0 )    continue;

         const int *Cr = amr->patch[0][lv][PID]->corner;
         fprintf( File, "%d %d %d %d %.17e %.17e %.17e %.17e\n", lv, Cr[0], Cr[1], Cr[2],
                  PatchWeight(lv,PID), LeafPatchMass(lv,PID), PWeight[lv][PID], PMass[lv][PID] );
      }

      fclose( File );
   }


   for (int lv=0; lv<NLEVEL; lv++)
   {
      delete [] PMass  [lv];
      delete [] PWeight[lv];
   }

} // FUNCTION : ELBDM_RescaleWaveMass



#endif // #if ( MODEL == ELBDM )
