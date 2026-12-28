#include "GAMER.h"
#include <vector>

#if ( MODEL == ELBDM  &&  defined GRAVITY )


// Synchronized gravity with sub-cycled waves (OPT__POT_SYNC_LV)
//
// Problem  : Levels are evolved from coarse to fine. The potential at the end of a step on a coarse level therefore relies on the
//            density predicted by this level in the refined regions, which delays the motion of halos and also affects the boundary
//            potential on all finer levels.
// Solution : Levels 0 ... OPT__POT_SYNC_LV-1 ("coarse levels") still adopt their own large time-steps for the wave function but do
//            not solve the Poisson equation at the end of their steps. Instead, the potential on all these levels is solved at
//            every step of level OPT__POT_SYNC_LV ("synchronization level") with
//            (a) the density of the finer levels in the refined regions and
//            (b) the wave function interpolated in time everywhere else.
//
// Data on a coarse level during its step from T0 to T1:
//    X        : wave function at T1 before the second half-kick --> stored in State_X[]
//    A        : wave function at T0 after  the first  half-kick --> stored in amr->patch[1-SgX]->fluid
//    Snapshot : wave function at the latest synchronous time    --> stored in amr->patch[  SgX]->fluid (by swapping the pointer)
//               --> finer levels do not need any interpolation in time on this level
//    --> A and X only differ by the kinetic evolution, so they can be interpolated in time without any potential
typedef real (*Fluid_t)[PS1][PS1][PS1];

static bool   Active[NLEVEL] = { false };
static double T0    [NLEVEL];
static double T1    [NLEVEL];
static double Dt    [NLEVEL];
static int    SgX   [NLEVEL];
static std::vector<Fluid_t> State_X[NLEVEL];

extern Timer_t *Timer_Gra_Advance[NLEVEL];
extern Timer_t *Timer_GetBuf     [NLEVEL][9];




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_PotSync_IsCoarse
// Description :  Whether the potential on the target level is solved by a finer level
//
// Note        :  The highest populated level always acts as the synchronization level if it is lower than OPT__POT_SYNC_LV
//
// Parameter   :  lv : Target refinement level
//
// Return      :  true/false
//-------------------------------------------------------------------------------------------------------
bool ELBDM_PotSync_IsCoarse( const int lv )
{

   return ( OPT__SELF_GRAVITY  &&  lv < OPT__POT_SYNC_LV  &&  lv < TOP_LEVEL  &&  NPatchTotal[lv+1] > 0 );

} // FUNCTION : ELBDM_PotSync_IsCoarse



//-------------------------------------------------------------------------------------------------------
// Function    :  KickBuffer
// Description :  Whether the kicks can be applied to the buffer patches directly instead of exchanging the wave function
//
// Note        :  1. Both the wave function and potential must be available in the entire buffer patches
//                2. Same criterion as Poi_KickBufferPatch()
//-------------------------------------------------------------------------------------------------------
static bool KickBuffer()
{

   return ( Flu_ParaBuf == PS1  &&  Pot_ParaBuf == PS1 );

} // FUNCTION : KickBuffer



//-------------------------------------------------------------------------------------------------------
// Function    :  KickPatch
// Description :  Multiply the wave function of a single patch by exp( -i*ELBDM_ETA*Pot*dt )
//
// Note        :  Fluid levels: PHAS -= ELBDM_ETA*Pot*dt
//-------------------------------------------------------------------------------------------------------
static void KickPatch( const int lv, Fluid_t Fluid, const real *Pot, const double dt )
{

   const real EtaDt = (real)( ELBDM_ETA*dt );
   real *Re = Fluid[REAL][0][0];
   real *Im = Fluid[IMAG][0][0];

#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   if ( !amr->use_wave_flag[lv] )
   {
      real *Pha = Fluid[PHAS][0][0];

      for (int t=0; t<CUBE(PS1); t++)  Pha[t] -= EtaDt*Pot[t];

      return;
   }
#  endif

   for (int t=0; t<CUBE(PS1); t++)
   {
      const real Phase     = EtaDt*Pot[t];
      const real Cos_Phase = COS( Phase );
      const real Sin_Phase = SIN( Phase );
      const real R         = Re[t];
      const real I         = Im[t];

      Re[t] = Cos_Phase*R + Sin_Phase*I;
      Im[t] = Cos_Phase*I - Sin_Phase*R;
   }

} // FUNCTION : KickPatch



//-------------------------------------------------------------------------------------------------------
// Function    :  Interpolate
// Description :  Interpolate the wave function on a coarse level in time and store it in the snapshot
//
// Note        :  1. Wave levels : cubic Hermite interpolation with the time derivatives from the kinetic term
//                                 --> see ELBDM_HermiteInTime()
//                                 --> patches next to coarse-fine boundaries: one-sided derivatives
//                   Fluid levels: linear interpolation of the density and phase
//                2. Real patches only
//
// Parameter   :  lv     : Target refinement level
//                Weight : Target time normalized to 0/1 at the beginning/end of the step
//-------------------------------------------------------------------------------------------------------
static void Interpolate( const int lv, const double Weight )
{

   const int Sg      = SgX[lv];
   const int NGhost  = 3;
   const int NMax    = PS1 + 2*NGhost;
   const int SibID[3][3][3] = {  { {18, 10, 19}, {14,   4, 16}, {20, 11, 21} },
                                 { { 6,  2,  7}, { 0, 999,  1}, { 8,  3,  9} },
                                 { {22, 12, 23}, {15,   5, 17}, {24, 13, 25} }  };

#  pragma omp parallel
   {
      real *Work = new real [ 8*CUBE(NMax) ];
      real *Raw[6], *Out[2];

      for (int v=0; v<6; v++)    Raw[v] = Work +     v*CUBE(NMax);
      for (int v=0; v<2; v++)    Out[v] = Work + (6+v)*CUBE(NMax);

//    the potential has been removed
      for (int t=0; t<CUBE(NMax); t++)
      {
         Raw[2][t] = (real)0.0;
         Raw[5][t] = (real)0.0;
      }

#     pragma omp for schedule( runtime )
      for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)
      {
         Fluid_t S = amr->patch[  Sg][lv][PID]->fluid;
         Fluid_t A = amr->patch[1-Sg][lv][PID]->fluid;
         Fluid_t X = State_X[lv][PID];

         if ( Weight == 1.0 )
         {
            memcpy( S, X, sizeof(real)*NCOMP_TOTAL*CUBE(PS1) );
            continue;
         }

         for (int v=0; v<NCOMP_TOTAL; v++)
         for (int t=0; t<CUBE(PS1); t++)
            S[v][0][0][t] = (real)( 1.0-Weight )*A[v][0][0][t] + (real)Weight*X[v][0][0][t];

#        if ( ELBDM_SCHEME == ELBDM_HYBRID )
         if ( !amr->use_wave_flag[lv] )   continue;
#        endif

         bool AllSib = true;
         for (int s=0; s<26; s++)   if ( amr->patch[0][lv][PID]->sibling[s] < 0 )  AllSib = false;

         const int G       = ( AllSib ) ? NGhost : 0;
         const int N       = PS1 + 2*G;
         const int Size[3] = { N, N, N };

         for (int k=0, t=0; k<N; k++)  {  const int k0 = k-G+PS1;
         for (int j=0;      j<N; j++)  {  const int j0 = j-G+PS1;
         for (int i=0;      i<N; i++)  {  const int i0 = i-G+PS1;

            const int s      = SibID[ k0/PS1 ][ j0/PS1 ][ i0/PS1 ];
            const int SibPID = ( s == 999 ) ? PID : amr->patch[0][lv][PID]->sibling[s];
            Fluid_t   SibA   = amr->patch[1-Sg][lv][SibPID]->fluid;
            Fluid_t   SibX   = State_X[lv][SibPID];

            Raw[0][t] = SibA[REAL][ k0%PS1 ][ j0%PS1 ][ i0%PS1 ];
            Raw[1][t] = SibA[IMAG][ k0%PS1 ][ j0%PS1 ][ i0%PS1 ];
            Raw[3][t] = SibX[REAL][ k0%PS1 ][ j0%PS1 ][ i0%PS1 ];
            Raw[4][t] = SibX[IMAG][ k0%PS1 ][ j0%PS1 ][ i0%PS1 ];
            t ++;
         }}}

         ELBDM_HermiteInTime( Raw, Size, Weight, ELBDM_ETA*Dt[lv], amr->dh[lv], true, Out[0], Out[1] );

         for (int k=0; k<PS1; k++)
         for (int j=0; j<PS1; j++)
         for (int i=0; i<PS1; i++)
         {
            const int t = ( (k+G)*N + j+G )*N + i+G;

            S[REAL][k][j][i] = Out[0][t];
            S[IMAG][k][j][i] = Out[1][t];
            S[DENS][k][j][i] = SQR( Out[0][t] ) + SQR( Out[1][t] );
         }
      } // for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)

      delete [] Work;
   } // OpenMP parallel region

} // FUNCTION : Interpolate



//-------------------------------------------------------------------------------------------------------
// Function    :  RestrictDensity
// Description :  Replace the density of a coarse level by that of the finer level in the refined regions
//
// Note        :  Work on the snapshot only
//-------------------------------------------------------------------------------------------------------
static void RestrictDensity( const int FaLv )
{

   const int SonLv    = FaLv + 1;
   const int SonSg    = amr->FluSg[SonLv];
   const int FaSg     = SgX[FaLv];
   const int PS1_half = PS1/2;

#  pragma omp parallel for schedule( runtime )
   for (int SonPID=0; SonPID<amr->NPatchComma[SonLv][1]; SonPID++)
   {
//    all patches in the same patch group share the same father
      const int LocalID = SonPID%8;
      const int FaPID   = amr->patch[0][SonLv][ SonPID-LocalID ]->father;
      const int Disp_i  = TABLE_02( LocalID, 'x', 0, PS1_half );
      const int Disp_j  = TABLE_02( LocalID, 'y', 0, PS1_half );
      const int Disp_k  = TABLE_02( LocalID, 'z', 0, PS1_half );

      const real (*Son)[PS1][PS1] = amr->patch[SonSg][SonLv][SonPID]->fluid[DENS];
            real (*Fa )[PS1][PS1] = amr->patch[FaSg ][FaLv ][FaPID ]->fluid[DENS];

      for (int k=0; k<PS1_half; k++)   {  const int K = Disp_k + k;  const int kk = 2*k;
      for (int j=0; j<PS1_half; j++)   {  const int J = Disp_j + j;  const int jj = 2*j;
      for (int i=0; i<PS1_half; i++)   {  const int I = Disp_i + i;  const int ii = 2*i;

         Fa[K][J][I] = (real)0.125*( Son[kk  ][jj  ][ii] + Son[kk  ][jj  ][ii+1] + Son[kk  ][jj+1][ii] + Son[kk  ][jj+1][ii+1]
                                   + Son[kk+1][jj  ][ii] + Son[kk+1][jj  ][ii+1] + Son[kk+1][jj+1][ii] + Son[kk+1][jj+1][ii+1] );
      }}}
   }

#  ifdef LOAD_BALANCE
   LB_GetBufferData( FaLv, FaSg, NULL_INT, NULL_INT, DATA_RESTRICT, _DENS, _NONE, NULL_INT );
#  endif

} // FUNCTION : RestrictDensity



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_PotSync_Begin
// Description :  Start a step on a coarse level
//
// Note        :  1. Invoked by EvolveLevel() after evolving the wave function, which already includes the first half-kick,
//                   and exchanging the buffer data
//                2. Wave function at the end of the step lacks the second half-kick, which will be applied by ELBDM_PotSync_Solve()
//
// Parameter   :  lv      : Target refinement level
//                TimeOld : Physical time at the beginning of the step
//                TimeNew : Physical time at the end       of the step
//                dt      : Time-step
//-------------------------------------------------------------------------------------------------------
void ELBDM_PotSync_Begin( const int lv, const double TimeOld, const double TimeNew, const double dt )
{

   const int  Sg      = amr->FluSg[lv];
   const int  PotSg   = amr->PotSg[lv];
   const int  NPatch  = amr->num[lv];
   const bool KickBuf = KickBuffer();

   if ( Active[lv] )    Aux_Error( ERROR_INFO, "the previous step on level %d has not been completed !!\n", lv );

   Active [lv] = true;
   T0     [lv] = TimeOld;
   T1     [lv] = TimeNew;
   Dt     [lv] = dt;
   SgX    [lv] = Sg;
   State_X[lv].assign( NPatch, NULL );

#  pragma omp parallel for schedule( runtime )
   for (int PID=0; PID<NPatch; PID++)
   {
      Fluid_t X = amr->patch[  Sg][lv][PID]->fluid;
      Fluid_t O = amr->patch[1-Sg][lv][PID]->fluid;

      if ( X == NULL  ||  O == NULL )  continue;

      Fluid_t S = new real [NCOMP_TOTAL][PS1][PS1][PS1];

//    snapshot at the beginning of the step
      memcpy( S, O, sizeof(real)*NCOMP_TOTAL*CUBE(PS1) );

      State_X[lv][PID] = X;
      amr->patch[Sg][lv][PID]->fluid = S;

//    first half-kick
      if (  amr->patch[PotSg][lv][PID]->pot != NULL  &&  ( PID < amr->NPatchComma[lv][1] || KickBuf )  )
         KickPatch( lv, O, amr->patch[PotSg][lv][PID]->pot[0][0], 0.5*dt );
   }

// finer levels should only access the snapshot
   amr->FluSgTime[lv][  Sg] = TimeOld;
   amr->FluSgTime[lv][1-Sg] = -1.0;

   if ( !KickBuf )
      Buf_GetBufferData( lv, 1-Sg, NULL_INT, NULL_INT, DATA_GENERAL, _TOTAL, _NONE, Flu_ParaBuf, USELB_YES );

   ELBDM_GhostBlock_Invalidate( lv   );
   ELBDM_GhostBlock_Invalidate( lv+1 );

} // FUNCTION : ELBDM_PotSync_Begin



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_PotSync_Solve
// Description :  Solve the potential on all coarse levels at the new time of the synchronization level
//
// Note        :  1. Invoked by EvolveLevel() on the synchronization level after evolving the wave function and before solving the
//                   potential on that level
//                2. Apply the second half-kick on the coarse levels reaching the end of their steps
//                3. Number of MPI exchanges on each coarse level: (a) density of the refined regions, (b) wave function,
//                   (c) potential
//                4. OPT__ELBDM_KICK_CORR: only update the correction term at the end of the steps
//
// Parameter   :  SyncLv : Synchronization level
//                Time_t : Target physical time
//-------------------------------------------------------------------------------------------------------
void ELBDM_PotSync_Solve( const int SyncLv, const double Time_t )
{

   if ( SyncLv == 0 )   return;

   const bool KickBuf = KickBuffer();

   bool   Final [NLEVEL];
   double Weight[NLEVEL];


// 1. wave function at the target time
   for (int lv=0; lv<SyncLv; lv++)
   {
      if ( !Active[lv]  ||  (int)State_X[lv].size() != amr->num[lv] )
         Aux_Error( ERROR_INFO, "incorrect status of level %d (active %d, number of patches %d <-> %d) !!\n",
                    lv, Active[lv], (int)State_X[lv].size(), amr->num[lv] );

      Final [lv] = Mis_CompareRealValue( Time_t, T1[lv], NULL, false );
      Weight[lv] = ( Final[lv] ) ? 1.0 : Mis_dTime2dt( T0[lv], Time_t-T0[lv] )/Dt[lv];

      TIMING_FUNC(   Interpolate( lv, Weight[lv] ),
                     Timer_Gra_Advance[lv],   TIMER_ON   );

      amr->FluSgTime[lv][ SgX[lv] ] = Time_t;
   }


// 2. density in the refined regions
   for (int lv=SyncLv-1; lv>=0; lv--)
      TIMING_FUNC(   RestrictDensity( lv ),
                     Timer_Gra_Advance[lv],   TIMER_ON   );


   for (int lv=0; lv<SyncLv; lv++)
   {
      const int Sg      = SgX[lv];
      const int PotSg   = 1 - amr->PotSg[lv];

//    3. potential
//    --> the parent level is ready, including the phase of its wave function
      TIMING_FUNC(   Buf_GetBufferData( lv, Sg, NULL_INT, NULL_INT, DATA_GENERAL, _TOTAL, _NONE, Flu_ParaBuf, USELB_YES ),
                     Timer_GetBuf[lv][0],   TIMER_ON   );

      ELBDM_GhostBlock_Invalidate( lv );
      ELBDM_KickCorr_ReusePsi = !Final[lv];

      TIMING_FUNC(   Gra_AdvanceDt( lv, Time_t, NULL_REAL, NULL_REAL, NULL_INT, PotSg, true, false, false, false, false ),
                     Timer_Gra_Advance[lv],   TIMER_ON   );

      ELBDM_KickCorr_ReusePsi = false;

//    Gra_AdvanceDt() has exchanged the base-level potential
      if ( lv > 0 )
      {
         TIMING_FUNC(   Buf_GetBufferData( lv, NULL_INT, NULL_INT, PotSg, POT_FOR_POISSON, _POTE, _NONE, Pot_ParaBuf, USELB_YES ),
                        Timer_GetBuf[lv][1],   TIMER_ON   );
         TIMING_FUNC(   ELBDM_KickCorr_UpdateBuffer( lv, PotSg ),
                        Timer_Gra_Advance[lv],   TIMER_ON   );
      }

      amr->PotSg    [lv]        = PotSg;
      amr->PotSgTime[lv][PotSg] = Time_t;


//    4. phase
//    --> A has been kicked by 0.5*dt, while the wave function at the target time requires Weight*dt
#     pragma omp parallel for schedule( runtime )
      for (int PID=0; PID<amr->num[lv]; PID++)
      {
         if ( State_X[lv][PID] == NULL )  continue;

         if ( Final[lv] )
         {
            delete [] amr->patch[Sg][lv][PID]->fluid;
            amr->patch[Sg][lv][PID]->fluid = State_X[lv][PID];
         }

         if (  amr->patch[PotSg][lv][PID]->pot != NULL  &&  ( PID < amr->NPatchComma[lv][1] || KickBuf )  )
            KickPatch( lv, amr->patch[Sg][lv][PID]->fluid, amr->patch[PotSg][lv][PID]->pot[0][0], ( Weight[lv]-0.5 )*Dt[lv] );
      }

      if ( !KickBuf )
      TIMING_FUNC(   Buf_GetBufferData( lv, Sg, NULL_INT, NULL_INT, DATA_GENERAL, _TOTAL, _NONE, Flu_ParaBuf, USELB_YES ),
                     Timer_GetBuf[lv][2],   TIMER_ON   );

//    the phase of the parent level is now up to date --> no need to discard the ghost blocks of this level
      if ( Final[lv] )
      {
         Active [lv] = false;
         State_X[lv].clear();
      }
   } // for (int lv=0; lv<SyncLv; lv++)

   ELBDM_GhostBlock_Invalidate( SyncLv );

} // FUNCTION : ELBDM_PotSync_Solve



#endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )
