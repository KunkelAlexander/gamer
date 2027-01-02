#include "GAMER.h"
#include <vector>
#include <map>
#include <utility>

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
//
// OPT__POT_SYNC_SKIP: the potential in the middle of a coarse step is only required around the refined regions
//    Active patches   : patch groups containing the fathers of refined patches or the siblings of these fathers
//                       --> solve the Poisson equation
//    Estimated patches: siblings of the active patches, which provide their boundary potential
//                       --> previous potential + change of the parent-level potential
//    Far patches      : all other patches
//                       --> do nothing until the end of the step, at which the Poisson equation is solved in all patches
//                       --> no snapshot; the parent level only requires their density averaged over 2^3 cells (see FarDens[])
//                       --> move the potential between the two sandglasses by swapping the pointers

extern int ELBDM_KickCorr_Mode;                    // potential returned by ELBDM_KickCorr_GetPot(): 0/1 --> with/without the correction

typedef real (*Fluid_t)[PS1][PS1][PS1];

static bool   Active[NLEVEL] = { false };
static double T0    [NLEVEL];
static double T1    [NLEVEL];
static double Dt    [NLEVEL];
static int    SgX   [NLEVEL];
static std::vector<Fluid_t> State_X[NLEVEL];

#ifdef LOAD_BALANCE
// MPI lists: 0/1 = SendH/RecvH (fluid data), SendG/RecvG (potential)
// --> Near[list][lv]: 0/1/2 = data in the buffer patch are not required in the middle of a coarse step/
//                             required by the matrix Poisson solver/also required by the ghost zones of the finer level
static std::vector<char> NearSend[2][NLEVEL];
static std::vector<char> NearRecv[2][NLEVEL];

// data to be exchanged on a single level
struct Exchange_t
{
   int lv;           // refinement level
   int List;         // 0/1: fluid data/potential
   int Sg;           // sandglass
   int NVar;         // number of fields
   int Var [3];      // field indices (useless for the potential)
   int None[3];      // number of ghost zones to be exchanged for the patches labelled by 0
   int Far [3];      // ...                                                              1
   int Near[3];      // ...                                                              2
   const std::vector<char> *IsNear[2];   // labels of all entries in the send/recv lists
};
#endif

static int PartialPot = -1;   // level on which only part of the potential in the buffer patches is required
static int FillLv     = -1;   // level on which the potential in the inactive patches must be set

// OPT__POT_SYNC_SKIP
static std::vector<int>  ActivePID0[NLEVEL];   // active patch groups
static std::vector<char> IsActive  [NLEVEL];   // whether each real patch is active
static std::vector<char> UseHermite[NLEVEL];   // whether accurate density of each real patch is required in the middle of a step
static std::vector<char> UsePsi    [NLEVEL];   // whether the wave function is required by the ghost zones of the finer level
static std::vector<int>  EstPID    [NLEVEL];   // estimated patches
static std::vector<int>  FarPID    [NLEVEL];   // far patches
static std::vector<int>  FarIdx    [NLEVEL];   // index in FarPID[] of each real patch (-1 --> not a far patch)
static std::vector<real> FarDens   [NLEVEL];   // density of the far patches at T0 and T1 averaged over 2^3 cells
static std::vector<char> BufLabel  [NLEVEL];   // labels of all patches for the potential (0 --> not required in the middle of a step)
static std::vector<int>  MidPID    [NLEVEL];   // patches (including buffer patches) to be updated in the middle of a step
static double            NowWeight [NLEVEL];   // target time normalized to 0/1 at the beginning/end of the step
static std::vector<int>  FaPotIdx  [NLEVEL];   // parent-level potential at T0 for updating the far patches
static std::vector<real> FaPotT0   [NLEVEL];
static bool              Skipped   [NLEVEL] = { false };

int        Poi_Subset_N           = 0;         // patch groups to be updated by the Poisson solver (see InvokeSolver)
const int *Poi_Subset_PID0        = NULL;
const std::vector<int> *ELBDM_GhostBlock_Subset = NULL;   // see ELBDM_GhostBlock_PreparePsi()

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
// Function    :  ELBDM_PotSync_GetPatchList
// Description :  Return the patches (including buffer patches) for which the potential must be updated in the middle of a coarse step
//
// Return      :  List of patch indices; NULL --> all patches
//-------------------------------------------------------------------------------------------------------
const std::vector<int> *ELBDM_PotSync_GetPatchList( const int lv )
{

   return ( Active[lv]  &&  !MidPID[lv].empty() ) ? &MidPID[lv] : NULL;

} // FUNCTION : ELBDM_PotSync_GetPatchList

// real patches whose potential is estimated instead of being solved in the middle of a coarse step
const std::vector<int> *ELBDM_PotSync_GetEstimated( const int lv )  {  return &EstPID[lv];  }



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

   real Cos_Phase[ CUBE(PS1) ], Sin_Phase[ CUBE(PS1) ];

#  ifndef FLOAT8
// single precision: polynomials after reducing the phase to [-pi/4, pi/4]
// --> error <~ 1e-7 and no bias in cos^2+sin^2 (i.e., in the mass), same as sincosf(), but can be vectorized by the compiler
   real MaxPhase = (real)0.0;
   for (int t=0; t<CUBE(PS1); t++)  MaxPhase = ( FABS( Pot[t] ) > MaxPhase ) ? FABS( Pot[t] ) : MaxPhase;
   MaxPhase *= FABS( EtaDt );

   if ( MaxPhase < 1.0e4f )
   {
      for (int t=0; t<CUBE(PS1); t++)
      {
         const float x  = EtaDt*Pot[t];
         const int   n  = (int)( x*0.636619772367581f + ( ( x >= 0.0f ) ? 0.5f : -0.5f ) );
         const float q  = (float)n;
         const float r  = ( ( x - q*1.5703125f ) - q*4.837512969970703125e-4f ) - q*7.549789948768648e-8f;
         const float r2 = r*r;
         const float s  = r + r*r2*( -1.6666654611e-1f + r2*( 8.3321608736e-3f - r2*1.9515295891e-4f ) );
         const float c  = 1.0f + r2*( -0.5f + r2*( 4.166664568298827e-2f + r2*( -1.388731625493765e-3f + r2*2.443315711809948e-5f ) ) );
         const float s1 = ( n & 1 ) ? c : s;
         const float c1 = ( n & 1 ) ? s : c;

         Sin_Phase[t] = ( n     & 2 ) ? -s1 : s1;
         Cos_Phase[t] = ( (n+1) & 2 ) ? -c1 : c1;
      }
   }
   else
#  endif
      for (int t=0; t<CUBE(PS1); t++)
      {
         Cos_Phase[t] = COS( EtaDt*Pot[t] );
         Sin_Phase[t] = SIN( EtaDt*Pot[t] );
      }

   for (int t=0; t<CUBE(PS1); t++)
   {
      const real R = Re[t];
      const real I = Im[t];

      Re[t] = Cos_Phase[t]*R + Sin_Phase[t]*I;
      Im[t] = Cos_Phase[t]*I - Sin_Phase[t]*R;
   }

} // FUNCTION : KickPatch




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GravityKick
// Description :  Apply the gravity kick to all real patches on the target level with CPUs
//
// Note        :  1. Replace InvokeSolver( GRAVITY_SOLVER ) invoked by Gra_AdvanceDt()
//                   --> Multiplying the wave function by a phase factor is much cheaper than transferring the wave function and
//                       potential between CPU and GPU
//                2. Input : fluid data in FluSg, potential in PotSg
//                   Output: SaveSg_Flu
//
// Parameter   :  lv         : Target refinement level
//                dt         : Time interval of the kick
//                SaveSg_Flu : Sandglass to store the results
//
// Return      :  true/false: done/not supported
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GravityKick( const int lv, const double dt, const int SaveSg_Flu )
{

#  ifdef QUARTIC_SELF_INTERACTION
   return false;
#  endif

   const int FluSg = amr->FluSg[lv];
   const int PotSg = amr->PotSg[lv];

// GPU will apply the kick at the beginning of the next step
   const int NReal              = amr->NPatchComma[lv][1];
   const std::vector<int> *List = ELBDM_GhostBlock_HostList( lv, 0 );
   const int N                  = ( List == NULL ) ? NReal : (int)List->size() - ( amr->num[lv] - NReal );   // no buffer patches

#  pragma omp parallel for schedule( static ) if( N > 32 )
   for (int n=0; n<N; n++)
   {
      const int PID = ( List == NULL ) ? n : (*List)[n];

      if ( SaveSg_Flu != FluSg )
         memcpy( amr->patch[SaveSg_Flu][lv][PID]->fluid, amr->patch[FluSg][lv][PID]->fluid, NCOMP_TOTAL*CUBE(PS1)*sizeof(real) );

      KickPatch( lv, amr->patch[SaveSg_Flu][lv][PID]->fluid, amr->patch[PotSg][lv][PID]->pot[0][0], dt );
   }

   ELBDM_GhostBlock_RecordKick( lv, amr->PotSgTime[lv][PotSg], dt, PotSg );

   return true;

} // FUNCTION : ELBDM_GravityKick



#ifdef LOAD_BALANCE
//-------------------------------------------------------------------------------------------------------
// Function    :  GetDisp
// Description :  Return the displacements of each rank in the concatenated send/recv lists
//-------------------------------------------------------------------------------------------------------
static std::vector<int> GetDisp( const int *NList )
{

   std::vector<int> Disp( MPI_NRank+1, 0 );

   for (int r=0; r<MPI_NRank; r++)  Disp[r+1] = Disp[r] + NList[r];

   return Disp;

} // FUNCTION : GetDisp



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_PotSync_GetBufferFluid
// Description :  Exchange the wave function on a coarse level after its drift
//
// Note        :  1. Wave levels: density equals the square of the wave function --> no need to exchange it
//                2. Return false if not applicable --> must invoke Buf_GetBufferData()
//-------------------------------------------------------------------------------------------------------
bool ELBDM_PotSync_GetBufferFluid( const int lv, const int FluSg )
{

   if ( !KickBuffer()  ||  !amr->use_wave_flag[lv]  ||  NCOMP_PASSIVE > 0 )   return false;

   Buf_GetBufferData( lv, FluSg, NULL_INT, NULL_INT, DATA_GENERAL, _REAL|_IMAG, _NONE, Flu_ParaBuf, USELB_YES );

#  pragma omp parallel for schedule( dynamic, 32 )
   for (int PID=amr->NPatchComma[lv][1]; PID<amr->num[lv]; PID++)
   {
      Fluid_t F = amr->patch[FluSg][lv][PID]->fluid;

      if ( F == NULL )  continue;

      for (int t=0; t<CUBE(PS1); t++)
         F[DENS][0][0][t] = SQR( F[REAL][0][0][t] ) + SQR( F[IMAG][0][0][t] );
   }

   return true;

} // FUNCTION : ELBDM_PotSync_GetBufferFluid



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_PotSync_FixUp_End
// Description :  Exchange the data changed by the fix-up operations
//
// Note        :  1. Return false if not applicable --> must invoke Buf_GetBufferData()
//                2. The buffer patches are already up to date before the fix-up operations, which only change refined patches and
//                   patches adjacent to the coarse-fine boundaries.
//                   --> Only exchange these patches
//-------------------------------------------------------------------------------------------------------
static void Exchange( const std::vector<Exchange_t> &Item );

bool ELBDM_PotSync_FixUp_End( const int lv )
{

   if ( OPT__POT_SYNC_LV <= 0  ||  !KickBuffer()  ||  NCOMP_TOTAL != 3 )   return false;

   std::vector<int>  SendDisp = GetDisp( amr->LB->SendH_NList[lv] );
   std::vector<int>  RecvDisp = GetDisp( amr->LB->RecvH_NList[lv] );
   std::vector<char> SendFlag( SendDisp[MPI_NRank]+1, 0 );
   std::vector<char> RecvFlag( RecvDisp[MPI_NRank]+1, 0 );

   for (int r=0; r<MPI_NRank; r++)
   for (int t=0; t<amr->LB->SendH_NList[lv][r]; t++)
   {
      const patch_t *Patch = amr->patch[0][lv][ amr->LB->SendH_IDList[lv][r][t] ];
      bool Changed         = ( Patch->son != -1 );

      for (int s=0; s<6; s++)    Changed |= ( Patch->flux[s] != NULL );

      SendFlag[ SendDisp[r]+t ] = ( Changed ) ? 2 : 0;
   }

   MPI_Alltoallv( SendFlag.data(), amr->LB->SendH_NList[lv], SendDisp.data(), MPI_CHAR,
                  RecvFlag.data(), amr->LB->RecvH_NList[lv], RecvDisp.data(), MPI_CHAR, MPI_COMM_WORLD );

   Exchange_t I;
   I.lv   = lv;
   I.List = 0;
   I.Sg   = amr->FluSg[lv];
   I.NVar = 3;
   for (int v=0; v<3; v++)
   {
      I.Var [v] = v;
      I.None[v] = 0;
      I.Far [v] = 0;
      I.Near[v] = PS1;
   }
   I.IsNear[0] = &SendFlag;
   I.IsNear[1] = &RecvFlag;

   Exchange( std::vector<Exchange_t>( 1, I ) );

   return true;

} // FUNCTION : ELBDM_PotSync_FixUp_End



//-------------------------------------------------------------------------------------------------------
// Function    :  GetCellList
// Description :  Return the indices of all cells within NGhost cells from the target sides of a patch
//
// Note        :  Each cell only appears once even if it is required by several directions
//-------------------------------------------------------------------------------------------------------
static const std::vector<short> &GetCellList( const int SibMask, const int NGhost )
{

   static std::map< std::pair<int,int>, std::vector<short> > CellList;

   std::vector<short> &List = CellList[ std::make_pair( ( NGhost == PS1 ) ? (1<<26) : SibMask, NGhost ) ];

   if ( List.empty()  &&  NGhost > 0  &&  SibMask != 0 )
   {
      for (int k=0; k<PS1; k++)
      for (int j=0; j<PS1; j++)
      for (int i=0; i<PS1; i++)
      {
         const int c[3] = { i, j, k };
         bool Inside    = ( NGhost == PS1  ||  ( SibMask & (1<<26) ) );

         for (int s=0; s<26 && !Inside; s++)
         {
            if (  !( SibMask & (1<<s) )  )   continue;

            Inside = true;

            for (int d=0; d<3; d++)
               if (  c[d] <  TABLE_01( s, 'x'+d, 0,      0,   PS1-NGhost )  ||
                     c[d] >= TABLE_01( s, 'x'+d, NGhost, PS1, PS1        )   )   Inside = false;
         }

         if ( Inside )  List.push_back( (short)( ( k*PS1 + j )*PS1 + i ) );
      }
   }

   return List;

} // FUNCTION : GetCellList



//-------------------------------------------------------------------------------------------------------
// Function    :  Exchange
// Description :  Exchange the data in the buffer patches on several levels with a single MPI communication
//
// Note        :  1. Use the same patch lists as Buf_GetBufferData() but allow for a different number of ghost zones for the patches
//                   required by the finer level
//                2. Do not send the same cell twice
//-------------------------------------------------------------------------------------------------------
static void Exchange( const std::vector<Exchange_t> &Item )
{

   struct Copy_t { const std::vector<short> *Cell; real *Data; };

   std::vector<Copy_t> Copy[2];                                      // 0/1: send/recv
   std::vector<long>   Offset[2], Count[2], Disp[2];

   for (int m=0; m<2; m++)
   {
      Count[m].assign( MPI_NRank, 0L );
      Disp [m].assign( MPI_NRank, 0L );

      long Total = 0;

      for (int r=0; r<MPI_NRank; r++)
      {
         Disp[m][r] = Total;

         for (size_t n=0; n<Item.size(); n++)
         {
            const Exchange_t &I = Item[n];
            LB_t *LB = amr->LB;

            const int *NList   = ( m == 0 ) ? ( (I.List==0) ? LB->SendH_NList  [I.lv]    : LB->SendG_NList  [I.lv]    )
                                            : ( (I.List==0) ? LB->RecvH_NList  [I.lv]    : LB->RecvG_NList  [I.lv]    );
            const int *IDList  = ( m == 0 ) ? ( (I.List==0) ? LB->SendH_IDList [I.lv][r] : LB->SendG_IDList [I.lv][r] )
                                            : ( (I.List==0) ? LB->RecvH_IDList [I.lv][r] : LB->RecvG_IDList [I.lv][r] );
            const int *SibList = ( m == 0 ) ? ( (I.List==0) ? LB->SendH_SibList[I.lv][r] : LB->SendG_SibList[I.lv][r] )
                                            : ( (I.List==0) ? LB->RecvH_SibList[I.lv][r] : LB->RecvG_SibList[I.lv][r] );
            const int *Table   = ( m == 0 ) ? NULL
                                            : ( (I.List==0) ? LB->RecvH_IDList_IdxTable[I.lv][r] : LB->RecvG_IDList_IdxTable[I.lv][r] );
            const std::vector<char> &Near = *I.IsNear[m];

            int Disp_r = 0;
            for (int q=0; q<r; q++)    Disp_r += NList[q];

            for (int t=0; t<NList[r]; t++)
            {
               const int  PID   = ( m == 0 ) ? IDList[t] : IDList[ Table[t] ];
               const char Label = Near[ Disp_r+t ];

               for (int v=0; v<I.NVar; v++)
               {
                  const int NGhost = ( Label == 2 ) ? I.Near[v] : ( Label == 1 ) ? I.Far[v] : I.None[v];

                  if ( NGhost == 0  ||  SibList[t] == 0 )   continue;

                  Copy_t C;
                  C.Cell = &GetCellList( SibList[t], NGhost );
                  C.Data = ( I.List == 0 ) ? amr->patch[I.Sg][I.lv][PID]->fluid[ I.Var[v] ][0][0]
                                           : amr->patch[I.Sg][I.lv][PID]->pot[0][0];

                  Copy  [m].push_back( C );
                  Offset[m].push_back( Total );
                  Total += (long)C.Cell->size();
               }
            }
         } // for (size_t n=0; n<Item.size(); n++)

         Count[m][r] = Total - Disp[m][r];
      } // for (int r=0; r<MPI_NRank; r++)

      Offset[m].push_back( Total );
   } // for (int m=0; m<2; m++)

   real *SendBuf = (real *)LB_GetBufferData_MemAllocate_Send( MAX( Offset[0].back(), 1L )*sizeof(real) );
// --> a single MPI process sends data to itself and thus does not need to copy them
   real *RecvBuf = ( MPI_NRank == 1 ) ? SendBuf
                                      : (real *)LB_GetBufferData_MemAllocate_Recv( MAX( Offset[1].back(), 1L )*sizeof(real) );

#  pragma omp parallel for schedule( dynamic, 32 )
   for (long n=0; n<(long)Copy[0].size(); n++)
   {
      const std::vector<short> &Cell = *Copy[0][n].Cell;
      const real *Data = Copy[0][n].Data;
      real       *Buf  = SendBuf + Offset[0][n];

      for (size_t t=0; t<Cell.size(); t++)   Buf[t] = Data[ Cell[t] ];
   }

   if ( MPI_NRank > 1 )
   MPI_Alltoallv_GAMER( SendBuf, Count[0].data(), Disp[0].data(), MPI_GAMER_REAL,
                        RecvBuf, Count[1].data(), Disp[1].data(), MPI_GAMER_REAL, MPI_COMM_WORLD );

#  pragma omp parallel for schedule( dynamic, 32 )
   for (long n=0; n<(long)Copy[1].size(); n++)
   {
      const std::vector<short> &Cell = *Copy[1][n].Cell;
      real       *Data = Copy[1][n].Data;
      const real *Buf  = RecvBuf + Offset[1][n];

      for (size_t t=0; t<Cell.size(); t++)   Data[ Cell[t] ] = Buf[t];
   }

} // FUNCTION : Exchange
#endif // #ifdef LOAD_BALANCE



//-------------------------------------------------------------------------------------------------------
// Function    :  PotGhost
// Description :  Number of ghost zones of the potential required by the matrix Poisson solver on the target and the next finer level
//-------------------------------------------------------------------------------------------------------
static int PotGhost()
{

   int NSide, NGhost;
   Int_Table( OPT__POT_INT_SCHEME, NSide, NGhost );

   return MIN(  PS1, MAX( RHO_GHOST_SIZE+1, (POT_GHOST_SIZE+1)/2+NGhost )  );

} // FUNCTION : PotGhost



//-------------------------------------------------------------------------------------------------------
// Function    :  SendLabel
// Description :  Send the labels of all buffer patches to the ranks owning the corresponding real patches
//
// Note        :  Only the receiving ranks know which patches they need
//
// Parameter   :  lv     : Target refinement level
//                Label  : Labels of all patches on this rank
//                Real   : Maximum labels requested by all ranks for each real patch (excluding the labels of the real patches themselves)
//                Record : Record the labels in NearSend/Recv[]
//-------------------------------------------------------------------------------------------------------
static void SendLabel( const int lv, const std::vector<char> Label[2], std::vector<char> &Real, const bool Record )
{

   Real.assign( amr->NPatchComma[lv][1], 0 );

#  ifdef LOAD_BALANCE
   for (int l=0; l<2; l++)
   {
      LB_t *LB = amr->LB;
      int  *SendN = ( l == 0 ) ? LB->SendH_NList[lv] : LB->SendG_NList[lv];
      int  *RecvN = ( l == 0 ) ? LB->RecvH_NList[lv] : LB->RecvG_NList[lv];

      std::vector<int> SendDisp = GetDisp( SendN );
      std::vector<int> RecvDisp = GetDisp( RecvN );

//    allocate at least one element to get a valid pointer
      std::vector<char> Send( SendDisp[MPI_NRank]+1, 0 );
      std::vector<char> Recv( RecvDisp[MPI_NRank]+1, 0 );

      for (int r=0; r<MPI_NRank; r++)
      {
         const int *RecvID = ( l == 0 ) ? LB->RecvH_IDList         [lv][r] : LB->RecvG_IDList         [lv][r];
         const int *Table  = ( l == 0 ) ? LB->RecvH_IDList_IdxTable[lv][r] : LB->RecvG_IDList_IdxTable[lv][r];

         for (int t=0; t<RecvN[r]; t++)   Recv[ RecvDisp[r]+t ] = Label[l][ RecvID[ Table[t] ] ];
      }

      MPI_Alltoallv( Recv.data(), RecvN, RecvDisp.data(), MPI_CHAR,
                     Send.data(), SendN, SendDisp.data(), MPI_CHAR, MPI_COMM_WORLD );

      for (int r=0; r<MPI_NRank; r++)
      {
         const int *SendID = ( l == 0 ) ? LB->SendH_IDList[lv][r] : LB->SendG_IDList[lv][r];

         for (int t=0; t<SendN[r]; t++)   Real[ SendID[t] ] = MAX( Real[ SendID[t] ], Send[ SendDisp[r]+t ] );
      }

      if ( Record )
      {
         NearSend[l][lv].swap( Send );
         NearRecv[l][lv].swap( Recv );
      }
   }

#  else // #ifdef LOAD_BALANCE

// find the real patches corresponding to the buffer patches at the periodic boundaries
   std::map< std::vector<int>, int > PIDTable;

   for (int PID=0; PID<amr->num[lv]; PID++)
   {
      std::vector<int> Corner( 3 );
      for (int d=0; d<3; d++)
         Corner[d] = ( amr->patch[0][lv][PID]->corner[d] + amr->BoxScale[d] ) % amr->BoxScale[d];

      if ( PID < amr->NPatchComma[lv][1] )   PIDTable[Corner] = PID;
      else if ( PIDTable.count( Corner ) )
      {
         const int RealPID = PIDTable[Corner];
         for (int l=0; l<2; l++)    Real[RealPID] = MAX( Real[RealPID], Label[l][PID] );
      }
   }
#  endif // #ifdef LOAD_BALANCE ... else ...

} // FUNCTION : SendLabel



//-------------------------------------------------------------------------------------------------------
// Function    :  SetList
// Description :  Find the patches required in the middle of a step on a coarse level
//
// Note        :  1. See the note at the beginning of this file
//                2. Valid as long as the patches on lv and lv+1 do not change, which is the case during a step on lv
//-------------------------------------------------------------------------------------------------------
static void SetList( const int lv )
{

   const int SonLv = lv + 1;
   const int NReal = amr->NPatchComma[lv][1];
   const int NAll  = amr->num[lv];

// 1. fathers of the finer patches and their siblings
//    --> 1: parent-level potential required by the matrix Poisson solver on lv+1
//        2: also required by the ghost zones of lv+1 at the coarse-fine boundaries
   std::vector<char> Need( NAll, 0 ), Need2( NAll, 0 );

// different threads may only write the same values to the same array
#  pragma omp parallel for schedule( static )
   for (int PID0=0; PID0<amr->NPatchComma[SonLv][1]; PID0+=8)
   {
      char Label = 1;

      for (int PID=PID0; PID<PID0+8; PID++)
      for (int s=0; s<26; s++)
         if ( amr->patch[0][SonLv][PID]->sibling[s] == -1 )    Label = 2;

      const int FaPID          = amr->patch[0][SonLv][PID0]->father;
      std::vector<char> &NeedL = ( Label == 2 ) ? Need2 : Need;

      for (int s=0; s<27; s++)
      {
         const int SibPID = ( s == 26 ) ? FaPID : amr->patch[0][lv][FaPID]->sibling[s];

         if ( SibPID >= 0 )
#        pragma omp atomic write
         NeedL[SibPID] = 1;
      }
   }

#  pragma omp parallel for schedule( static )
   for (int PID=0; PID<NAll; PID++)    if ( Need2[PID] )    Need[PID] = 2;


// 2. active patches
   std::vector<char> Label[2], Request;
   Label[0] = Need;
   Label[1] = Need;

   SendLabel( lv, Label, Request, false );

   const bool Skip = ( OPT__POT_SYNC_SKIP  &&  POT_NEIGHBOR_ITER == 0  &&  lv > 0 );

   ActivePID0[lv].clear();
   EstPID    [lv].clear();
   FarPID    [lv].clear();
   MidPID    [lv].clear();
   FarIdx    [lv].assign( NReal, -1 );
   IsActive  [lv].assign( NReal, !Skip );
   UseHermite[lv].assign( NReal, !OPT__POT_SYNC_SKIP );
   Skipped   [lv] = false;

   UsePsi[lv].assign( NReal, false );

#  pragma omp parallel for schedule( static )
   for (int PID=0; PID<NReal; PID++)
   {
      if ( Need[PID]  ||  Request[PID] )              UseHermite[lv][PID] = true;
      if ( Need[PID] == 2  ||  Request[PID] == 2 )    UsePsi    [lv][PID] = true;
   }

   if ( Skip )
   for (int PID0=0; PID0<NReal; PID0+=8)
   {
      bool Act = false;
      for (int PID=PID0; PID<PID0+8; PID++)  if ( UseHermite[lv][PID] )   Act = true;

      if ( Act )
      {
         ActivePID0[lv].push_back( PID0 );
         for (int PID=PID0; PID<PID0+8; PID++)  IsActive[lv][PID] = UseHermite[lv][PID] = true;
      }
   }


// 3. siblings of the active patches: boundary potential (1) and density (0)
   std::vector<char> Sib( NAll, 0 );

   if ( lv > 0 )
#  pragma omp parallel for schedule( static )
   for (int PID=0; PID<NReal; PID++)
   {
      if ( !IsActive[lv][PID] )  continue;

      for (int s=0; s<26; s++)
      {
         const int SibPID = amr->patch[0][lv][PID]->sibling[s];

         if ( SibPID >= 0 )
#        pragma omp atomic write
         Sib[SibPID] = 1;
      }
   }

// finer levels only require the wave function instead of the density if the ghost blocks are adopted
   const bool PsiOnly = ( amr->use_wave_flag[lv]  &&  ELBDM_GhostBlock_Enabled( SonLv ) );

   for (int PID=0; PID<NAll; PID++)
   {
      Label[0][PID] = ( PsiOnly && Need[PID] != 2 ) ? Sib[PID] : MAX( Need[PID], Sib[PID] );
      Label[1][PID] = MAX( Need[PID], Sib[PID] );
   }

   SendLabel( lv, Label, Request, true );

   BufLabel[lv] = Label[1];


// 4. estimated and far patches
   if ( !Skip )   return;

   for (int PID=0; PID<NReal; PID++)
   {
      if ( IsActive[lv][PID] )   continue;

      if ( Sib[PID]  ||  Request[PID] )   EstPID[lv].push_back( PID );
      else
      {
         FarIdx[lv][PID] = FarPID[lv].size();
         FarPID[lv].push_back( PID );
      }
   }

// the potential in the entire buffer patches is exchanged if KickBuffer() is false
   const bool AllBuf = !KickBuffer();

   for (int PID=0; PID<NAll; PID++)
      if (  ( PID < NReal ) ? ( FarIdx[lv][PID] < 0 ) : ( AllBuf || BufLabel[lv][PID] )  )   MidPID[lv].push_back( PID );

   if ( MidPID[lv].empty() )  MidPID[lv].push_back( 0 );    // an empty list indicates all patches

} // FUNCTION : SetList



//-------------------------------------------------------------------------------------------------------
// Function    :  BackupParentPot
// Description :  Backup the parent-level potential required for updating the far patches later
//
// Note        :  See UpdateFar()
//-------------------------------------------------------------------------------------------------------
static void BackupParentPot( const int lv )
{

   if ( FarPID[lv].empty() )
   {
      FaPotT0[lv].clear();
      return;
   }

   const int FaLv    = lv - 1;
   const int FaPotSg = amr->PotSg[FaLv];
   int NFa = 0;

   FaPotIdx[lv].assign( amr->num[FaLv], -1 );

// different threads only write the same value
#  pragma omp parallel for schedule( static )
   for (int t=0; t<(int)FarPID[lv].size(); t++)
   {
      const int PID   = FarPID[lv][t];

//    all patches in the same patch group share the same father
      if ( t > 0  &&  FarPID[lv][t-1]/8 == PID/8 )    continue;

      const int FaPID = amr->patch[0][lv][ PID - PID%8 ]->father;

      for (int s=0; s<27; s++)
      {
         const int SibPID = ( s == 26 ) ? FaPID : amr->patch[0][FaLv][FaPID]->sibling[s];

         if ( SibPID >= 0 )
#        pragma omp atomic write
         FaPotIdx[lv][SibPID] = 0;
      }
   }

   for (size_t t=0; t<FaPotIdx[lv].size(); t++)    if ( FaPotIdx[lv][t] == 0 )   FaPotIdx[lv][t] = NFa ++;

   FaPotT0[lv].resize( (size_t)NFa*CUBE(PS1) );

   const int ModeBk = ELBDM_KickCorr_Mode;
   if ( OPT__ELBDM_KICK_CORR )   ELBDM_KickCorr_Mode = 1;

#  pragma omp parallel for schedule( dynamic, 32 )
   for (int PID=0; PID<amr->num[FaLv]; PID++)
   {
      if ( FaPotIdx[lv][PID] < 0 )  continue;

      real Work[ CUBE(PS1) ];
      memcpy( &FaPotT0[lv][ (size_t)FaPotIdx[lv][PID]*CUBE(PS1) ], ELBDM_KickCorr_GetPot( FaLv, FaPotSg, PID, Work ),
              CUBE(PS1)*sizeof(real) );
   }

   ELBDM_KickCorr_Mode = ModeBk;

} // FUNCTION : BackupParentPot



//-------------------------------------------------------------------------------------------------------
// Function    :  AddParentChange
// Description :  Add the change of the parent-level potential between two different times to a patch
//
// Note        :  1. Quadratic interpolation --> same as InterpolateShell() in the matrix Poisson solver
//                2. The correction term of OPT__ELBDM_KICK_CORR is excluded --> requires ELBDM_KickCorr_Mode = 1
//
// Parameter   :  lv     : Target refinement level
//                PID    : Target patch
//                NewSg  : Sandglass of the parent-level potential at the new time
//                Backup : true  --> old potential = FaPotT0[]
//                         false --> old potential = the other sandglass
//                Pot    : Potential to be updated
//-------------------------------------------------------------------------------------------------------
static void AddParentChange( const int lv, const int PID, const int NewSg, const bool Backup, real *Pot )
{

   const int  C             = PS1/2 + 2;
   const int  FaLv          = lv - 1;
   const int  LocalID       = PID%8;
   const int  FaPID         = amr->patch[0][lv][ PID-LocalID ]->father;
   const int  Oct[3]        = { TABLE_02( LocalID, 'x', 0, PS1/2 ), TABLE_02( LocalID, 'y', 0, PS1/2 ), TABLE_02( LocalID, 'z', 0, PS1/2 ) };
   const real Wgt[2][3]     = { { (real)+5.0/32.0, (real)+30.0/32.0, (real)-3.0/32.0 },
                                { (real)-3.0/32.0, (real)+30.0/32.0, (real)+5.0/32.0 } };
   const int  SibID[3][3][3] = {  { {18, 10, 19}, {14,   4, 16}, {20, 11, 21} },
                                  { { 6,  2,  7}, { 0, 999,  1}, { 8,  3,  9} },
                                  { {22, 12, 23}, {15,   5, 17}, {24, 13, 25} }  };
   real Crs[C][C][C], Tz[C][C], Ty[C];

// potential without the correction term in the eight nearest parent patches
   real        WorkN[8][ CUBE(PS1) ], WorkO[8][ CUBE(PS1) ];
   const real *PotN [8], *PotO[8];

   for (int n=0; n<8; n++)
   {
      int m[3];
      for (int d=0; d<3; d++)    m[d] = ( ( n >> d ) & 1 ) ? ( Oct[d] == 0 ? 0 : 2 ) : 1;

      const int s = SibID[ m[2] ][ m[1] ][ m[0] ];
      const int P = ( s == 999 ) ? FaPID : amr->patch[0][FaLv][FaPID]->sibling[s];

      PotN[n] = ELBDM_KickCorr_GetPot( FaLv, NewSg, P, WorkN[n] );
      PotO[n] = ( Backup ) ? &FaPotT0[lv][ (size_t)FaPotIdx[lv][P]*CUBE(PS1) ]
                           : ELBDM_KickCorr_GetPot( FaLv, 1-NewSg, P, WorkO[n] );
   }

   for (int k=0; k<C; k++)
   for (int j=0; j<C; j++)
   for (int i=0; i<C; i++)
   {
      const int c[3] = { Oct[0]+i-1+PS1, Oct[1]+j-1+PS1, Oct[2]+k-1+PS1 };
      const int n    = ( c[0]/PS1 != 1 ) + 2*( c[1]/PS1 != 1 ) + 4*( c[2]/PS1 != 1 );
      const int t    = ( ( c[2]%PS1 )*PS1 + c[1]%PS1 )*PS1 + c[0]%PS1;

      Crs[k][j][i] = PotN[n][t] - PotO[n][t];
   }

   for (int k=0; k<PS1; k++)
   {
      const real *Wz = Wgt[k%2];
      const int   kk = k/2 + 1;

      for (int j=0; j<C; j++)
      for (int i=0; i<C; i++)
         Tz[j][i] = Wz[0]*Crs[kk-1][j][i] + Wz[1]*Crs[kk][j][i] + Wz[2]*Crs[kk+1][j][i];

      for (int j=0; j<PS1; j++)
      {
         const real *Wy = Wgt[j%2];
         const int   jj = j/2 + 1;

         for (int i=0; i<C; i++)
            Ty[i] = Wy[0]*Tz[jj-1][i] + Wy[1]*Tz[jj][i] + Wy[2]*Tz[jj+1][i];

         for (int i=0; i<PS1; i++)
         {
            const real *Wx = Wgt[i%2];
            const int   ii = i/2 + 1;

            Pot[ (k*PS1+j)*PS1 + i ] += Wx[0]*Ty[ii-1] + Wx[1]*Ty[ii] + Wx[2]*Ty[ii+1];
         }
      }
   }

} // FUNCTION : AddParentChange



//-------------------------------------------------------------------------------------------------------
// Function    :  FillInactive
// Description :  Set the potential in the inactive patches in the middle of a step
//
// Note        :  Invoked by ELBDM_PotSync_GetBufferPot(), at which the correction term of OPT__ELBDM_KICK_CORR is not included yet
//-------------------------------------------------------------------------------------------------------
static void FillInactive( const int lv, const int PotSg )
{

   const int FaPotSg = amr->PotSg[lv-1];

// GPU only has to update the estimated patches
   if ( ELBDM_GhostBlock_MidState( lv ) == 1 )
   {
      ELBDM_GhostBlock_MidAddParent( lv, EstPID[lv], false );

      Skipped[lv] = true;
      return;
   }

   const int NEst    = EstPID[lv].size();
   const int NTot    = NEst + FarPID[lv].size();
   const int ModeBk  = ELBDM_KickCorr_Mode;

   if ( OPT__ELBDM_KICK_CORR )   ELBDM_KickCorr_Mode = 1;

#  pragma omp parallel for schedule( dynamic, 32 )
   for (int t=0; t<NTot; t++)
   {
      const int PID = ( t < NEst ) ? EstPID[lv][t] : FarPID[lv][t-NEst];

//    far patches: the potential does not change, including the correction term
//    --> just swap the pointers; the old sandglass is not required anymore
      if ( t >= NEst )
      {
         real (*Tmp)[PS1][PS1]           = amr->patch[  PotSg][lv][PID]->pot;
         amr->patch[  PotSg][lv][PID]->pot = amr->patch[1-PotSg][lv][PID]->pot;
         amr->patch[1-PotSg][lv][PID]->pot = Tmp;

         continue;
      }

      real *Pot = amr->patch[PotSg][lv][PID]->pot[0][0];
      real  Work[ CUBE(PS1) ];

      memcpy( Pot, ELBDM_KickCorr_GetPot( lv, 1-PotSg, PID, Work ), CUBE(PS1)*sizeof(real) );

      AddParentChange( lv, PID, FaPotSg, false, Pot );
   }

   ELBDM_KickCorr_Mode = ModeBk;
   Skipped[lv]         = true;

} // FUNCTION : FillInactive



//-------------------------------------------------------------------------------------------------------
// Function    :  UpdateFar
// Description :  Update the potential in the far patches to the previous synchronous time before solving the Poisson equation in
//                all patches at the end of a step
//
// Note        :  The matrix Poisson solver requires the previous potential in all patches at the same time
//-------------------------------------------------------------------------------------------------------
static void UpdateFar( const int lv, const bool Partial )
{

   const int PotSg      = amr->PotSg[lv];
   const int FaPotSgOld = 1 - amr->PotSg[lv-1];    // the parent level has already been updated
   const int ModeBk     = ELBDM_KickCorr_Mode;

   if ( OPT__ELBDM_KICK_CORR )   ELBDM_KickCorr_Mode = 1;

// with GPU --> CPU only updates the patches that are always stored on CPU
// --> or nothing if the potential in the middle of a step is only stored on GPU
   const char *HostNeed = ELBDM_GhostBlock_HostNeed( lv, 2 );

   if ( ELBDM_GhostBlock_MidState( lv ) == 1 )
   {
      ELBDM_KickCorr_Mode = ModeBk;

      ELBDM_GhostBlock_MidAddParent( lv, FarPID[lv], true );
      return;
   }

   if ( HostNeed != NULL  &&  !FarPID[lv].empty() )
   {
      static std::vector<real> Delta;
      const int FaLv = lv - 1;

      Delta.resize( FaPotT0[lv].size() );

#     pragma omp parallel for schedule( static )
      for (int FaPID=0; FaPID<amr->num[FaLv]; FaPID++)
      {
         if ( FaPotIdx[lv][FaPID] < 0 )   continue;

         const size_t Offset = (size_t)FaPotIdx[lv][FaPID]*CUBE(PS1);
         real Work[ CUBE(PS1) ];
         const real *Pot = ELBDM_KickCorr_GetPot( FaLv, FaPotSgOld, FaPID, Work );

         for (int t=0; t<CUBE(PS1); t++)  Delta[ Offset+t ] = Pot[t] - FaPotT0[lv][ Offset+t ];
      }

      ELBDM_GhostBlock_UpdateFar( lv, FarPID[lv], FaPotIdx[lv], Delta.size()/CUBE(PS1), Delta.data() );
   }

#  pragma omp parallel for schedule( dynamic, 32 )
   for (int t=0; t<(int)FarPID[lv].size(); t++)
      if ( HostNeed == NULL  ||  HostNeed[ FarPID[lv][t] ] )
      AddParentChange( lv, FarPID[lv][t], FaPotSgOld, true, amr->patch[PotSg][lv][ FarPID[lv][t] ]->pot[0][0] );

   ELBDM_KickCorr_Mode = ModeBk;

// data not exchanged in the middle of the step
#  ifdef LOAD_BALANCE
   if ( Partial )
   {
      Exchange_t I;
      I.lv   = lv;
      I.List = 1;
      I.Sg   = PotSg;
      I.NVar = 1;
      I.Var    [0] = 0;
      I.None   [0] = PotGhost();
      I.Far    [0] = 0;
      I.Near   [0] = 0;
      I.IsNear [0] = &NearSend[1][lv];
      I.IsNear [1] = &NearRecv[1][lv];

      Exchange( std::vector<Exchange_t>( 1, I ) );
   }
   else
#  endif
      Buf_GetBufferData( lv, NULL_INT, NULL_INT, PotSg, POT_FOR_POISSON, _POTE, _NONE, Pot_ParaBuf, USELB_YES );

   ELBDM_KickCorr_UpdatePhi( lv, PotSg, MidPID[lv], HostNeed );

} // FUNCTION : UpdateFar



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_PotSync_GetBufferPot
// Description :  Exchange the potential in the buffer patches on a coarse level in the middle of its step
//
// Note        :  1. Only required by (a) the matrix Poisson solver on this and the next finer level and (b) the ghost zones of the
//                   wave function on the next finer level at the coarse-fine boundaries
//                   --> Fewer ghost zones than Pot_ParaBuf for most patches
//                2. Invoked by ELBDM_KickCorr_Solve() and Gra_AdvanceDt()
//
// Return      :  true  : done
//                false : the potential in the entire buffer patches is required --> must invoke Buf_GetBufferData()
//-------------------------------------------------------------------------------------------------------
bool ELBDM_PotSync_GetBufferPot( const int lv, const int PotSg )
{

// set the potential in the inactive patches
   if ( FillLv == lv )
   {
      FillInactive( lv, PotSg );
      FillLv = -1;
   }

#  ifdef LOAD_BALANCE
   if ( PartialPot != lv )    return false;

   Exchange_t I;
   I.lv      = lv;
   I.List    = 1;
   I.Sg      = PotSg;
   I.NVar    = 1;
   I.Var [0] = 0;
   I.None[0] = 0;
   I.Far [0] = PotGhost();
   I.Near[0] = PS1;
   I.IsNear[0] = &NearSend[1][lv];
   I.IsNear[1] = &NearRecv[1][lv];

   Exchange( std::vector<Exchange_t>( 1, I ) );

   return true;

#  else

   return false;
#  endif

} // FUNCTION : ELBDM_PotSync_GetBufferPot



//-------------------------------------------------------------------------------------------------------
// Function    :  HermitePatch
// Description :  Interpolate the wave function of a patch with all sibling patches in time
//
// Note        :  1. Same as ELBDM_HermiteInTime() with zero potential, i.e.,
//                   Psi = H_O*A + H_N*X + i*Laplacian( D_O*Kin*A + D_N*Kin*X )
//                   --> Only need to compute the Laplacian once
//                2. 8th-order Laplacian, reduced to 6th order in the outermost cells for which only three ghost cells are available
//
// Parameter   :  A/X   : Real and imaginary parts at the beginning/end of the step in the patch [27] and its six nearest siblings
//                H/DK  : Weights of the wave function and i*Laplacian at the beginning/end of the step
//                S     : Array to store the results
//-------------------------------------------------------------------------------------------------------
static void HermitePatch( const real *A[7][2], const real *X[7][2], const real H[2], const real DK[2], Fluid_t S )
{

   const int G = 3;
   const int N = PS1 + 2*G;
   real Lap[2][ CUBE(PS1) ];
   real Fld[N][N][N];

   for (int v=0; v<2; v++)
   {
//    a. collect the data; edges and corners are not required
      for (int s=0; s<7; s++)
      {
         const int d  = s/2;
         const int Lo[3] = { ( s < 6 && d == 0 ) ? ( ( s%2 ) ? 0 : PS1-G ) : 0,
                             ( s < 6 && d == 1 ) ? ( ( s%2 ) ? 0 : PS1-G ) : 0,
                             ( s < 6 && d == 2 ) ? ( ( s%2 ) ? 0 : PS1-G ) : 0 };
         const int Hi[3] = { ( s < 6 && d == 0 ) ? Lo[0]+G : PS1, ( s < 6 && d == 1 ) ? Lo[1]+G : PS1, ( s < 6 && d == 2 ) ? Lo[2]+G : PS1 };
         const int Dx[3] = { ( s < 6 && d == 0 ) ? ( ( s%2 ) ? G+PS1 : G-PS1 ) : G,
                             ( s < 6 && d == 1 ) ? ( ( s%2 ) ? G+PS1 : G-PS1 ) : G,
                             ( s < 6 && d == 2 ) ? ( ( s%2 ) ? G+PS1 : G-PS1 ) : G };

         for (int k=Lo[2]; k<Hi[2]; k++)
         for (int j=Lo[1]; j<Hi[1]; j++)
         {
            const real *RowA = A[s][v] + ( k*PS1 + j )*PS1;
            const real *RowX = X[s][v] + ( k*PS1 + j )*PS1;
            real       *Out  = Fld[ k+Dx[2] ][ j+Dx[1] ] + Dx[0];

            for (int i=Lo[0]; i<Hi[0]; i++)  Out[i] = DK[0]*RowA[i] + DK[1]*RowX[i];
         }
      }

//    b. Laplacian
//       --> coefficients for the distances 0 ... 4
      const real C8[5] = { (real)(-205.0/72.0), (real)(8.0/5.0), (real)(-1.0/ 5.0), (real)(8.0/315.0), (real)(-1.0/560.0) };
      const real C6[5] = { (real)( -49.0/18.0), (real)(3.0/2.0), (real)(-3.0/20.0), (real)(1.0/ 90.0), (real)0.0           };
      const int  Str[2] = { N, N*N };

      for (int k=0; k<PS1; k++)
      for (int j=0; j<PS1; j++)
      {
         const real *F = Fld[k+G][j+G] + G;
         real       *L = Lap[v] + ( k*PS1 + j )*PS1;

//       x direction
         for (int i=0; i<PS1; i+=PS1-1)
            L[i] = C6[0]*F[i] + C6[1]*( F[i+1] + F[i-1] ) + C6[2]*( F[i+2] + F[i-2] ) + C6[3]*( F[i+3] + F[i-3] );
#        pragma omp simd
         for (int i=1; i<PS1-1; i++)
            L[i] = C8[0]*F[i] + C8[1]*( F[i+1] + F[i-1] ) + C8[2]*( F[i+2] + F[i-2] ) + C8[3]*( F[i+3] + F[i-3] )
                   + C8[4]*( F[i+4] + F[i-4] );

//       y and z directions
         for (int d=0; d<2; d++)
         {
            const int  c     = ( d == 0 ) ? j : k;
            const bool Outer = ( c == 0  ||  c == PS1-1 );
            const int  t     = Str[d];

            if ( Outer )
#              pragma omp simd
               for (int i=0; i<PS1; i++)
                  L[i] += C6[0]*F[i] + C6[1]*( F[i+t] + F[i-t] ) + C6[2]*( F[i+2*t] + F[i-2*t] ) + C6[3]*( F[i+3*t] + F[i-3*t] );
            else
#              pragma omp simd
               for (int i=0; i<PS1; i++)
                  L[i] += C8[0]*F[i] + C8[1]*( F[i+t] + F[i-t] ) + C8[2]*( F[i+2*t] + F[i-2*t] ) + C8[3]*( F[i+3*t] + F[i-3*t] )
                          + C8[4]*( F[i+4*t] + F[i-4*t] );
         }
      }
   } // for (int v=0; v<2; v++)

// c. results
   real *Re = S[REAL][0][0], *Im = S[IMAG][0][0], *De = S[DENS][0][0];

#  pragma omp simd
   for (int t=0; t<CUBE(PS1); t++)
   {
      Re[t] = H[0]*A[6][0][t] + H[1]*X[6][0][t] - Lap[1][t];
      Im[t] = H[0]*A[6][1][t] + H[1]*X[6][1][t] + Lap[0][t];
      De[t] = SQR( Re[t] ) + SQR( Im[t] );
   }

} // FUNCTION : HermitePatch



//-------------------------------------------------------------------------------------------------------
// Function    :  Interpolate
// Description :  Interpolate the wave function on a coarse level in time and store it in the snapshot
//
// Note        :  1. Wave levels : cubic Hermite interpolation with the time derivatives from the kinetic term
//                                 --> see ELBDM_HermiteInTime()
//                                 --> patches next to coarse-fine boundaries: one-sided derivatives
//                   Fluid levels: linear interpolation of the density and phase
//                   OPT__POT_SYNC_SKIP: linear interpolation of the density far from the refined regions
//                2. Real patches only, except at the end of the step
//
// Parameter   :  lv     : Target refinement level
//                Weight : Target time normalized to 0/1 at the beginning/end of the step
//-------------------------------------------------------------------------------------------------------
static void Interpolate( const int lv, const double Weight )
{

   const int  Sg      = SgX[lv];
   const int  NMax    = PS1;

// far patches do not have a snapshot
   const int  NReal   = amr->NPatchComma[lv][1];
   const int  NList   = ( Weight == 1.0 ) ? amr->num[lv] : NReal;

// see ELBDM_HermiteInTime()
   const double h     = Weight;
   const double Kin   = 0.5*ELBDM_ETA*Dt[lv]/SQR( ELBDM_ETA*amr->dh[lv] );
   const real   H [2] = { (real)( 1.0 - h*h*( 3.0 - 2.0*h ) ), (real)(    h*h*( 3.0 - 2.0*h )       ) };
   const real   DK[2] = { (real)( h*SQR( 1.0 - h )*Kin       ), (real)( -h*h*( 1.0 - h )*Kin         ) };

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

#     pragma omp for schedule( dynamic, 32 )
      for (int PID=0; PID<NList; PID++)
      {
         if ( State_X[lv][PID] == NULL  ||  ( PID < NReal && FarIdx[lv][PID] >= 0 ) )  continue;

         Fluid_t S = amr->patch[  Sg][lv][PID]->fluid;
         Fluid_t A = amr->patch[1-Sg][lv][PID]->fluid;
         Fluid_t X = State_X[lv][PID];

//       end of the step: ELBDM_PotSync_Solve() will replace the snapshot by X before the wave function is required
         if ( Weight == 1.0 )
         {
            memcpy( S[DENS], X[DENS], sizeof(real)*CUBE(PS1) );
            continue;
         }

//       refined patches: density will be overwritten by the finer level
         if ( amr->patch[0][lv][PID]->son != -1  &&  !UsePsi[lv][PID] )    continue;

//       only the density is required far from the refined regions
         const int NVar = ( UseHermite[lv][PID] ) ? NCOMP_TOTAL : 1;

#        if ( ELBDM_SCHEME == ELBDM_HYBRID )
         const bool Linear = ( !UseHermite[lv][PID]  ||  !amr->use_wave_flag[lv] );
#        else
         const bool Linear = !UseHermite[lv][PID];
#        endif

         if ( Linear )
         {
            for (int v=0; v<NVar; v++)
            for (int t=0; t<CUBE(PS1); t++)
               S[v][0][0][t] = (real)( 1.0-Weight )*A[v][0][0][t] + (real)Weight*X[v][0][0][t];

            continue;
         }

         bool AllSib = true;
         for (int s=0; s<26; s++)   if ( amr->patch[0][lv][PID]->sibling[s] < 0 )  AllSib = false;

         if ( AllSib )
         {
            const real *PtrA[7][2], *PtrX[7][2];

            for (int s=0; s<7; s++)
            {
               const int SibPID = ( s == 6 ) ? PID : amr->patch[0][lv][PID]->sibling[s];

               for (int v=0; v<2; v++)
               {
                  PtrA[s][v] = amr->patch[1-Sg][lv][SibPID]->fluid[ REAL+v ][0][0];
                  PtrX[s][v] = State_X         [lv][SibPID]       [ REAL+v ][0][0];
               }
            }

            HermitePatch( PtrA, PtrX, H, DK, S );
         }

//       one-sided derivatives without using any sibling patch
         else
         {
            const int Size[3] = { PS1, PS1, PS1 };

            memcpy( Raw[0], A[REAL], CUBE(PS1)*sizeof(real) );
            memcpy( Raw[1], A[IMAG], CUBE(PS1)*sizeof(real) );
            memcpy( Raw[3], X[REAL], CUBE(PS1)*sizeof(real) );
            memcpy( Raw[4], X[IMAG], CUBE(PS1)*sizeof(real) );

            ELBDM_HermiteInTime( Raw, Size, Weight, ELBDM_ETA*Dt[lv], amr->dh[lv], true, Out[0], Out[1] );

            for (int t=0; t<CUBE(PS1); t++)
            {
               S[REAL][0][0][t] = Out[0][t];
               S[IMAG][0][0][t] = Out[1][t];
               S[DENS][0][0][t] = SQR( Out[0][t] ) + SQR( Out[1][t] );
            }
         }
      } // for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)

      delete [] Work;
   } // OpenMP parallel region

} // FUNCTION : Interpolate



//-------------------------------------------------------------------------------------------------------
// Function    :  AverageDensity
// Description :  Average the density of a patch over 2^3 cells
//-------------------------------------------------------------------------------------------------------
static void AverageDensity( const real (*D)[PS1][PS1], real *Out )
{

   for (int k=0, t=0; k<PS1; k+=2)
   for (int j=0;      j<PS1; j+=2)
   for (int i=0;      i<PS1; i+=2, t++)
      Out[t] = (real)0.125*( D[k  ][j  ][i] + D[k  ][j  ][i+1] + D[k  ][j+1][i] + D[k  ][j+1][i+1]
                           + D[k+1][j  ][i] + D[k+1][j  ][i+1] + D[k+1][j+1][i] + D[k+1][j+1][i+1] );

} // FUNCTION : AverageDensity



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

// patches only stored on GPU --> compute the averaged density by GPU
   const char *HostNeed = ( Active[SonLv] ) ? NULL : ELBDM_GhostBlock_HostNeed( SonLv, 0 );
   const bool  Mid      = ( ELBDM_GhostBlock_MidState( SonLv ) == 1 );
   const real *GPUDens  = NULL;
   std::vector<int> GPUPID, GPUIdx;

// this level is entirely stored on GPU
   if ( ELBDM_GhostBlock_MidState( FaLv ) == 1 )   return;

// not enough GPU memory to do that --> also store the finer level on CPU since the density of its refined patches is required
   if ( HostNeed != NULL  &&  !Mid  &&  ELBDM_GhostBlock_FixUpOnGPU( SonLv ) )
   {
      ELBDM_GhostBlock_CancelSkip( SonLv, 1-amr->PotSg[SonLv] );
      HostNeed = NULL;
   }

   if ( Mid )
   {
      GPUIdx.assign( amr->NPatchComma[SonLv][1], -1 );

      for (int PID=0; PID<amr->NPatchComma[SonLv][1]; PID++)
      {
         if ( FarIdx[SonLv][PID] >= 0 )   continue;

         GPUIdx[PID] = GPUPID.size();
         GPUPID.push_back( PID );
      }

      GPUDens = ELBDM_GhostBlock_MidAverage( SonLv, GPUPID );
   }

   else if ( HostNeed != NULL )
   {
      GPUIdx.assign( amr->NPatchComma[SonLv][1], -1 );

      for (int PID=0; PID<amr->NPatchComma[SonLv][1]; PID++)
      {
         if ( HostNeed[PID] )    continue;

         GPUIdx[PID] = GPUPID.size();
         GPUPID.push_back( PID );
      }

      if (  !GPUPID.empty()  &&  ( GPUDens = ELBDM_GhostBlock_AverageDensity( SonLv, GPUPID, false ) ) == NULL  )
         Aux_Error( ERROR_INFO, "density on GPU has been lost (lv %d) !!\n", SonLv );
   }

// far patches: interpolate the averaged density in time
   const bool UseFar  = ( Active[SonLv]  &&  !FarPID[SonLv].empty() );
   const real WNew    = (real)NowWeight[SonLv];
   const real WOld    = (real)( 1.0 - NowWeight[SonLv] );

#  pragma omp parallel for schedule( dynamic, 32 )
   for (int SonPID=0; SonPID<amr->NPatchComma[SonLv][1]; SonPID++)
   {
//    all patches in the same patch group share the same father
      const int LocalID = SonPID%8;
      const int FaPID   = amr->patch[0][SonLv][ SonPID-LocalID ]->father;
      const int Disp_i  = TABLE_02( LocalID, 'x', 0, PS1_half );
      const int Disp_j  = TABLE_02( LocalID, 'y', 0, PS1_half );
      const int Disp_k  = TABLE_02( LocalID, 'z', 0, PS1_half );

            real (*Fa )[PS1][PS1] = amr->patch[FaSg ][FaLv ][FaPID ]->fluid[DENS];

      if ( UseFar  &&  FarIdx[SonLv][SonPID] >= 0 )
      {
         const real *O = &FarDens[SonLv][ (size_t)FarIdx[SonLv][SonPID]*2*CUBE(PS1/2) ];
         const real *N = O + CUBE(PS1/2);

         for (int k=0, t=0; k<PS1_half; k++)
         for (int j=0;      j<PS1_half; j++)
         for (int i=0;      i<PS1_half; i++, t++)
            Fa[Disp_k+k][Disp_j+j][Disp_i+i] = WOld*O[t] + WNew*N[t];

         continue;
      }

      if ( GPUDens != NULL  &&  GPUIdx[SonPID] >= 0 )
      {
         const real *D = GPUDens + ( (size_t)GPUIdx[SonPID]*2 + 1 )*CUBE(PS1/2);

         for (int k=0, t=0; k<PS1_half; k++)
         for (int j=0;      j<PS1_half; j++)
         for (int i=0;      i<PS1_half; i++, t++)
            Fa[Disp_k+k][Disp_j+j][Disp_i+i] = D[t];

         continue;
      }

      const real (*Son)[PS1][PS1] = amr->patch[SonSg][SonLv][SonPID]->fluid[DENS];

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

   SetList( lv );

   FarDens[lv].resize( FarPID[lv].size()*2*CUBE(PS1/2) );

// far patches only stored on GPU
   if ( ELBDM_GhostBlock_SkipHost( lv )  &&  !ELBDM_GhostBlock_PrepareFar( lv ) )  ELBDM_GhostBlock_CancelSkip( lv, -1 );

// synchronize the potential in the middle of the step on GPU
   std::vector<char> Type( amr->NPatchComma[lv][1] );

#  pragma omp parallel for schedule( static )
   for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)   Type[PID] = ( FarIdx[lv][PID] >= 0 ) ? 0 : ( UseHermite[lv][PID] ) ? 1 : 2;

   const bool Mid      = ELBDM_GhostBlock_MidBegin( lv, dt, Type );

// use CPU instead
   if ( !Mid  &&  ELBDM_GhostBlock_SkipHost( lv )  &&  ELBDM_GhostBlock_DevSlot( lv ) )  ELBDM_GhostBlock_CancelSkip( lv, -1 );

   if ( !Mid  &&  (  ( ELBDM_GhostBlock_HostStale( lv )  &&  ELBDM_GhostBlock_DevSlot( lv ) )  ||  ELBDM_GhostBlock_MidParent( lv )  )  )
      Aux_Error( ERROR_INFO, "not enough GPU memory (lv %d) --> set the environment variable GAMER_DEV_MID to 0 !!\n", lv );

   if ( !Mid )    BackupParentPot( lv );

// density of the far patches: not required if the parent level is also updated by GPU
   const bool FarOnGPU = (  ( ( Mid && amr->use_wave_flag[lv] )  ||  ELBDM_GhostBlock_HostNeed( lv, 2 ) != NULL )  &&
                            !FarPID[lv].empty()  &&  !( Mid && ELBDM_GhostBlock_MidParent( lv ) )  );

   if ( FarOnGPU )
   {
      const real *Ave = ELBDM_GhostBlock_AverageDensity( lv, FarPID[lv], true );

      if ( Ave == NULL )   Aux_Error( ERROR_INFO, "density on GPU has been lost (lv %d) !!\n", lv );

#     pragma omp parallel for schedule( static )
      for (size_t t=0; t<FarDens[lv].size(); t++)  FarDens[lv][t] = Ave[t];
   }

#  pragma omp parallel for schedule( dynamic, 32 )
   for (int PID=0; PID<NPatch; PID++)
   {
      Fluid_t X = amr->patch[  Sg][lv][PID]->fluid;
      Fluid_t O = amr->patch[1-Sg][lv][PID]->fluid;

      if ( X == NULL  ||  O == NULL )  continue;

//    no snapshot is required on CPU
      if ( Mid )
      {
         State_X[lv][PID] = X;

         if ( !FarOnGPU  &&  !amr->use_wave_flag[lv]  &&  PID < amr->NPatchComma[lv][1]  &&  FarIdx[lv][PID] >= 0 )
         {
            real *Ave = &FarDens[lv][ (size_t)FarIdx[lv][PID]*2*CUBE(PS1/2) ];

            AverageDensity( O[DENS], Ave );
            AverageDensity( X[DENS], Ave+CUBE(PS1/2) );
         }

         continue;
      }

//    far patches: only the averaged density is required in the middle of the step --> the snapshot simply points to X
      if ( PID < amr->NPatchComma[lv][1]  &&  FarIdx[lv][PID] >= 0 )
      {
         real *Ave = &FarDens[lv][ (size_t)FarIdx[lv][PID]*2*CUBE(PS1/2) ];

         if ( !FarOnGPU )
         {
            AverageDensity( O[DENS], Ave );
            AverageDensity( X[DENS], Ave+CUBE(PS1/2) );
         }

         State_X[lv][PID] = X;

         continue;
      }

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
//                3. MPI exchanges: (a) density of the refined regions on each coarse level,
//                                  (b) density on all coarse levels, and the wave function required by the coarse-fine boundaries
//                                  (c) potential on each coarse level (see ELBDM_PotSync_GetBufferPot())
//                4. OPT__ELBDM_KICK_CORR: only update the correction term at the end of the steps
//
// Parameter   :  SyncLv : Synchronization level
//                Time_t : Target physical time
//-------------------------------------------------------------------------------------------------------
void ELBDM_PotSync_Solve( const int SyncLv, const double Time_t )
{

   if ( SyncLv == 0 )   return;

   const bool KickBuf = KickBuffer();
#  ifdef LOAD_BALANCE
   const bool Partial = KickBuf;
#  else
   const bool Partial = false;
#  endif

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

      NowWeight[lv] = Weight[lv];

      if ( ELBDM_GhostBlock_MidState( lv ) == 1 )
      {
      TIMING_FUNC(   ELBDM_GhostBlock_MidUpdate( lv, Weight[lv], Time_t ),
                     Timer_Gra_Advance[lv],   TIMER_ON   );
      }

      else
      {
      TIMING_FUNC(   Interpolate( lv, Weight[lv] ),
                     Timer_Gra_Advance[lv],   TIMER_ON   );
      }

      amr->FluSgTime[lv][ SgX[lv] ] = Time_t;
   }


// 2. density in the refined regions
   for (int lv=SyncLv-1; lv>=0; lv--)
      TIMING_FUNC(   RestrictDensity( lv ),
                     Timer_Gra_Advance[lv],   TIMER_ON   );


// 3. buffer patches
#  ifdef LOAD_BALANCE
   if ( Partial )
   {
      std::vector<Exchange_t> Item;

      for (int lv=0; lv<SyncLv; lv++)
      {
//       density: only required by the matrix Poisson solver on this level if the ghost zones of the finer level use the wave function
         const bool Wave   = amr->use_wave_flag[lv];
         const int  NGhost = (  ELBDM_GhostBlock_Enabled( lv )  &&  ELBDM_GhostBlock_Enabled( lv+1 )  &&  !( Final[lv] && OPT__ELBDM_KICK_CORR )  )
                             ? RHO_GHOST_SIZE+2 : MAX( Rho_ParaBuf, RHO_GHOST_SIZE+2 );
         Exchange_t I;
         I.lv   = lv;
         I.List = 0;
         I.Sg   = SgX[lv];

//       all patches are required at the end of a step
         I.Var[0] = DENS;   I.None[0] = ( Final[lv] ) ? NGhost : 0;   I.Far[0] = NGhost;   I.Near[0] = ( Wave ) ? NGhost : PS1;
         I.Var[1] = REAL;   I.None[1] = 0;                            I.Far[1] = 0;        I.Near[1] = PS1;    // PHAS on fluid levels
         I.Var[2] = IMAG;   I.None[2] = 0;                            I.Far[2] = 0;        I.Near[2] = PS1;
         I.NVar   = ( Final[lv] ) ? 1 : ( Wave ) ? 3 : 2;

         I.IsNear[0] = &NearSend[0][lv];
         I.IsNear[1] = &NearRecv[0][lv];

         Item.push_back( I );
      }

      TIMING_FUNC(   Exchange( Item ),
                     Timer_GetBuf[SyncLv][0],   TIMER_ON   );
   }
#  endif


   for (int lv=0; lv<SyncLv; lv++)
   {
      const int Sg      = SgX[lv];
      const int PotSg   = 1 - amr->PotSg[lv];

//    4. potential
//    --> the parent level is ready, including the phase of its wave function
      if ( !Partial )
      TIMING_FUNC(   Buf_GetBufferData( lv, Sg, NULL_INT, NULL_INT, DATA_GENERAL, _TOTAL, _NONE, Flu_ParaBuf, USELB_YES ),
                     Timer_GetBuf[lv][0],   TIMER_ON   );

      ELBDM_GhostBlock_Invalidate( lv );
      ELBDM_KickCorr_ReusePsi = !Final[lv];
      PartialPot              = ( Partial  &&  !Final[lv] ) ? lv : -1;

//    OPT__POT_SYNC_SKIP: update the active patches only in the middle of a step
      const bool Skip = ( OPT__POT_SYNC_SKIP  &&  POT_NEIGHBOR_ITER == 0  &&  lv > 0 );

      if ( Skip  &&  !Final[lv] )
      {
         static const int Empty = 0;

         FillLv                  = lv;
         Poi_Subset_N            = ActivePID0[lv].size();
         Poi_Subset_PID0         = ( Poi_Subset_N > 0 ) ? ActivePID0[lv].data() : &Empty;
         ELBDM_GhostBlock_Subset = &ActivePID0[lv];
      }

      if ( Skip  &&  Final[lv]  &&  Skipped[lv] )
      TIMING_FUNC(   UpdateFar( lv, Partial ),
                     Timer_Gra_Advance[lv],   TIMER_ON   );

      TIMING_FUNC(   Gra_AdvanceDt( lv, Time_t, NULL_REAL, NULL_REAL, NULL_INT, PotSg, true, false, false, false, false ),
                     Timer_Gra_Advance[lv],   TIMER_ON   );

      ELBDM_KickCorr_ReusePsi = false;
      Poi_Subset_PID0         = NULL;
      ELBDM_GhostBlock_Subset = NULL;

//    Gra_AdvanceDt() has exchanged the base-level potential
      if ( lv > 0 )
      {
//       ELBDM_KickCorr_Solve() has already exchanged the potential if the correction term is reused
         if (  !( OPT__ELBDM_KICK_CORR && !Final[lv] )  )
         TIMING_FUNC(   if (  !ELBDM_PotSync_GetBufferPot( lv, PotSg )  )
                        Buf_GetBufferData( lv, NULL_INT, NULL_INT, PotSg, POT_FOR_POISSON, _POTE, _NONE, Pot_ParaBuf, USELB_YES ),
                        Timer_GetBuf[lv][1],   TIMER_ON   );
         TIMING_FUNC(   ELBDM_KickCorr_UpdateBuffer( lv, PotSg ),
                        Timer_Gra_Advance[lv],   TIMER_ON   );
      }

      PartialPot = -1;
      if ( FillLv >= 0 )   Aux_Error( ERROR_INFO, "potential in the inactive patches on level %d has not been set !!\n", FillLv );

      amr->PotSg    [lv]        = PotSg;
      amr->PotSgTime[lv][PotSg] = Time_t;


//    5. phase
//    --> A has been kicked by 0.5*dt, while the wave function at the target time requires Weight*dt
      const char *HostNeed = ( Final[lv] ) ? ELBDM_GhostBlock_HostNeed( lv, 0 ) : NULL;

      if (  !( ELBDM_GhostBlock_MidState( lv ) == 1  &&  !Final[lv] )  )
#     pragma omp parallel for schedule( dynamic, 32 )
      for (int PID=0; PID<amr->num[lv]; PID++)
      {
         if ( State_X[lv][PID] == NULL )  continue;

         if ( Final[lv]  &&  amr->patch[Sg][lv][PID]->fluid != State_X[lv][PID] )
         {
            delete [] amr->patch[Sg][lv][PID]->fluid;
            amr->patch[Sg][lv][PID]->fluid = State_X[lv][PID];
         }

//       GPU will apply the kick at the beginning of the next step
         if ( HostNeed != NULL  &&  PID < amr->NPatchComma[lv][1]  &&  !HostNeed[PID] )   continue;

//       wave function is only required by the ghost zones of the finer level
         if ( !Final[lv]  &&  ( ( PID < amr->NPatchComma[lv][1] ) ? !UsePsi[lv][PID] : ( Partial && BufLabel[lv][PID] != 2 ) )  )   continue;

         if (  amr->patch[PotSg][lv][PID]->pot != NULL  &&  ( PID < amr->NPatchComma[lv][1] || KickBuf )  )
            KickPatch( lv, amr->patch[Sg][lv][PID]->fluid, amr->patch[PotSg][lv][PID]->pot[0][0], ( Weight[lv]-0.5 )*Dt[lv] );
      }

      if ( !KickBuf )
      TIMING_FUNC(   Buf_GetBufferData( lv, Sg, NULL_INT, NULL_INT, DATA_GENERAL, _TOTAL, _NONE, Flu_ParaBuf, USELB_YES ),
                     Timer_GetBuf[lv][2],   TIMER_ON   );

//    the phase of the parent level is now up to date --> no need to discard the ghost blocks of this level
      if ( Final[lv] )
      {
         ELBDM_GhostBlock_RecordKick( lv, Time_t, ( Weight[lv]-0.5 )*Dt[lv], PotSg );

         ELBDM_GhostBlock_EndStep( lv, true );
         ELBDM_GhostBlock_MidEnd ( lv );

         Active [lv] = false;
         State_X[lv].clear();
      }
   } // for (int lv=0; lv<SyncLv; lv++)

   ELBDM_GhostBlock_Invalidate( SyncLv );

} // FUNCTION : ELBDM_PotSync_Solve



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_PotSync_FillHost
// Description :  Copy the wave function on a coarse level at the current synchronous time from GPU to CPU
//
// Note        :  1. Only for the patches around the coarse-fine boundaries of the finer level
//                   --> Required by the refinement criteria of the finer level
//                2. Do nothing if CPU has already stored these data --> see ELBDM_GhostBlock_MidBegin()
//-------------------------------------------------------------------------------------------------------
void ELBDM_PotSync_FillHost( const int lv )
{

   if ( lv < 0 )  return;

   const bool Middle = ( ELBDM_GhostBlock_MidState( lv ) == 1  &&  Active[lv] );
   const bool End    = ( ELBDM_GhostBlock_DevSlot( lv )  &&  ELBDM_GhostBlock_HostNeed( lv, 1 ) != NULL );

   if ( !Middle  &&  !End )   return;

// CPU would also need the data at the beginning of the step on this level, which are only stored on GPU
   if ( End  &&  !ELBDM_PotSync_IsCoarse( lv )  &&  Time[lv+1] < Time[lv]  &&
        !Mis_CompareRealValue( Time[lv+1], Time[lv], NULL, false )  )
      Aux_Error( ERROR_INFO, "wave function on lv %d is only stored on GPU --> set the environment variable GAMER_SKIP_HOST to 1 !!\n", lv );

   const int  Sg        = amr->FluSg[lv];
   const long BlockSize = CUBE(PS1)*sizeof(real);
   int        N, NAll = 1;
   const int *PID, *RealPID;

   for (int Begin=0; Begin<NAll; Begin+=N)
   {
      const real (*Data)[2][ CUBE(PS1) ] = (const real (*)[2][ CUBE(PS1) ])ELBDM_GhostBlock_GetSlotPsi( lv+1, amr->FluSgTime[lv][Sg], Begin, N, NAll,
                                                                                                        PID, RealPID );

      if ( Data == NULL )
         Aux_Error( ERROR_INFO, "wave function on GPU has been lost (lv %d) --> set the environment variable GAMER_DEV_MID to 0 !!\n", lv );

//    do not overwrite the results at the end of the step
      if ( Middle )
      for (int m=0; m<2; m++)
      for (int n=0; n<N; n++)
      {
         const int P = ( m == 0 ) ? PID[n] : RealPID[n];

         if ( State_X[lv][P] == NULL  ||  amr->patch[Sg][lv][P]->fluid != State_X[lv][P] )   continue;

         amr->patch[Sg][lv][P]->fluid = new real [NCOMP_TOTAL][PS1][PS1][PS1];
      }

#     pragma omp parallel for schedule( static )
      for (int n=0; n<N; n++)
      for (int m=0; m<2; m++)
      {
         const int P = ( m == 0 ) ? PID[n] : RealPID[n];

         if ( amr->patch[Sg][lv][P]->fluid == NULL  ||  ( m == 1 && P == PID[n] ) )   continue;

         Fluid_t F = amr->patch[Sg][lv][P]->fluid;

//       fluid level: density and phase
         if ( !amr->use_wave_flag[lv] )
         {
            memcpy( F[DENS], Data[n][0], 2*BlockSize );
            continue;
         }

         memcpy( F[REAL], Data[n][0], 2*BlockSize );

         for (int t=0; t<CUBE(PS1); t++)  F[DENS][0][0][t] = SQR( Data[n][0][t] ) + SQR( Data[n][1][t] );
      }
   } // for (int Begin=0; Begin<NAll; Begin+=N)

} // FUNCTION : ELBDM_PotSync_FillHost



#endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )
