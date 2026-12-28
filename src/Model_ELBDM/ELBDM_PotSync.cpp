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
typedef real (*Fluid_t)[PS1][PS1][PS1];

static bool   Active[NLEVEL] = { false };
static double T0    [NLEVEL];
static double T1    [NLEVEL];
static double Dt    [NLEVEL];
static int    SgX   [NLEVEL];
static std::vector<Fluid_t> State_X[NLEVEL];

#ifdef LOAD_BALANCE
// MPI lists: 0/1 = SendH/RecvH (fluid data), SendG/RecvG (potential)
// --> Near[list][lv]: whether each entry in the lists is required by the ghost zones of the finer level
static std::vector<char> NearSend[2][NLEVEL];
static std::vector<char> NearRecv[2][NLEVEL];

// hash values of the patches to be sent before the fix-up operations
static std::vector<unsigned long> FixUpHash[NLEVEL];

// data to be exchanged on a single level
struct Exchange_t
{
   int lv;           // refinement level
   int List;         // 0/1: fluid data/potential
   int Sg;           // sandglass
   int NVar;         // number of fields
   int Var [3];      // field indices (useless for the potential)
   int Far [3];      // number of ghost zones to be exchanged
   int Near[3];      // same as Far[] but for the patches required by the ghost zones of the finer level
   const std::vector<char> *IsNear[2];   // whether each entry in the send/recv lists adopts Near[]
};
#endif

static int PartialPot = -1;   // level on which only part of the potential in the buffer patches is required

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

#  pragma omp parallel for schedule( runtime )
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
// Function    :  HashSendPatch
// Description :  Compute the hash values of all patches in the send list
//-------------------------------------------------------------------------------------------------------
static void HashSendPatch( const int lv, std::vector<unsigned long> &Hash )
{

   const std::vector<int> Disp = GetDisp( amr->LB->SendH_NList[lv] );
   const int FluSg = amr->FluSg[lv];

   Hash.assign( Disp[MPI_NRank], 0 );

   for (int r=0; r<MPI_NRank; r++)
   {
#     pragma omp parallel for schedule( runtime )
      for (int t=0; t<amr->LB->SendH_NList[lv][r]; t++)
      {
         const real   *Data = amr->patch[FluSg][lv][ amr->LB->SendH_IDList[lv][r][t] ]->fluid[0][0][0];
         unsigned long H    = 1469598103934665603UL;

         for (int c=0; c<NCOMP_TOTAL*CUBE(PS1); c++)
         {
            unsigned long Bits = 0;
            memcpy( &Bits, Data+c, sizeof(real) );
            H = ( H ^ Bits )*1099511628211UL;
            H ^= H >> 32;
         }

         Hash[ Disp[r]+t ] = H;
      }
   }

} // FUNCTION : HashSendPatch



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_PotSync_FixUp_Begin
// Description :  Record the data before the fix-up operations
//
// Note        :  1. Work together with ELBDM_PotSync_FixUp_End()
//                2. The buffer patches are already up to date at this point. Fix-up operations only change refined patches and
//                   patches adjacent to the coarse-fine boundaries.
//                   --> Only exchange these patches afterward
//-------------------------------------------------------------------------------------------------------
void ELBDM_PotSync_FixUp_Begin( const int lv )
{

   if ( OPT__POT_SYNC_LV > 0  &&  KickBuffer() )   HashSendPatch( lv, FixUpHash[lv] );

} // FUNCTION : ELBDM_PotSync_FixUp_Begin



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_PotSync_FixUp_End
// Description :  Exchange the data changed by the fix-up operations
//
// Note        :  Return false if not applicable --> must invoke Buf_GetBufferData()
//-------------------------------------------------------------------------------------------------------
static void Exchange( const std::vector<Exchange_t> &Item );

bool ELBDM_PotSync_FixUp_End( const int lv )
{

   if ( OPT__POT_SYNC_LV <= 0  ||  !KickBuffer()  ||  NCOMP_TOTAL != 3 )   return false;

   std::vector<unsigned long> HashNew;
   HashSendPatch( lv, HashNew );

   std::vector<int>  SendDisp = GetDisp( amr->LB->SendH_NList[lv] );
   std::vector<int>  RecvDisp = GetDisp( amr->LB->RecvH_NList[lv] );
   std::vector<char> SendFlag( SendDisp[MPI_NRank]+1, 0 );
   std::vector<char> RecvFlag( RecvDisp[MPI_NRank]+1, 0 );

   for (size_t t=0; t<HashNew.size(); t++)   SendFlag[t] = ( HashNew[t] != FixUpHash[lv][t] );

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
      I.Far [v] = 0;
      I.Near[v] = PS1;
   }
   I.IsNear[0] = &SendFlag;
   I.IsNear[1] = &RecvFlag;

   Exchange( std::vector<Exchange_t>( 1, I ) );

   return true;

} // FUNCTION : ELBDM_PotSync_FixUp_End



//-------------------------------------------------------------------------------------------------------
// Function    :  SetNear
// Description :  Find the buffer patches required for preparing the ghost zones of the finer level at the coarse-fine boundaries
//
// Note        :  1. Father patches of the patch groups adjacent to the coarse-fine boundaries and their siblings
//                2. Only the receiving ranks know which patches they need --> send this information to the sending ranks
//                3. Valid as long as the patches on lv and lv+1 do not change, which is the case during a step on lv
//-------------------------------------------------------------------------------------------------------
static void SetNear( const int lv )
{

   const int SonLv = lv + 1;
   std::vector<char> Need( amr->num[lv], 0 );

   for (int PID0=0; PID0<amr->NPatchComma[SonLv][1]; PID0+=8)
   {
      bool Boundary = false;

      for (int PID=PID0; PID<PID0+8; PID++)
      for (int s=0; s<26; s++)
         if ( amr->patch[0][SonLv][PID]->sibling[s] == -1 )    Boundary = true;

      if ( !Boundary )  continue;

      const int FaPID = amr->patch[0][SonLv][PID0]->father;

      Need[FaPID] = 1;

      for (int s=0; s<26; s++)
      {
         const int SibPID = amr->patch[0][lv][FaPID]->sibling[s];
         if ( SibPID >= 0 )   Need[SibPID] = 1;
      }
   }

   for (int l=0; l<2; l++)
   {
      const int *SendN = ( l == 0 ) ? amr->LB->SendH_NList[lv] : amr->LB->SendG_NList[lv];
      const int *RecvN = ( l == 0 ) ? amr->LB->RecvH_NList[lv] : amr->LB->RecvG_NList[lv];
      int  *const *RecvID    = ( l == 0 ) ? amr->LB->RecvH_IDList         [lv] : amr->LB->RecvG_IDList         [lv];
      int  *const *RecvTable = ( l == 0 ) ? amr->LB->RecvH_IDList_IdxTable[lv] : amr->LB->RecvG_IDList_IdxTable[lv];

      std::vector<int> SendDisp( MPI_NRank+1, 0 ), RecvDisp( MPI_NRank+1, 0 );

      for (int r=0; r<MPI_NRank; r++)
      {
         SendDisp[r+1] = SendDisp[r] + SendN[r];
         RecvDisp[r+1] = RecvDisp[r] + RecvN[r];
      }

//    allocate at least one element to get a valid pointer
      NearSend[l][lv].assign( SendDisp[MPI_NRank]+1, 0 );
      NearRecv[l][lv].assign( RecvDisp[MPI_NRank]+1, 0 );

      for (int r=0; r<MPI_NRank; r++)
      for (int t=0; t<RecvN[r]; t++)
         NearRecv[l][lv][ RecvDisp[r]+t ] = Need[ RecvID[r][ RecvTable[r][t] ] ];

      MPI_Alltoallv( NearRecv[l][lv].data(), const_cast<int*>(RecvN), RecvDisp.data(), MPI_CHAR,
                     NearSend[l][lv].data(), const_cast<int*>(SendN), SendDisp.data(), MPI_CHAR, MPI_COMM_WORLD );
   }

} // FUNCTION : SetNear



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
               const int  PID    = ( m == 0 ) ? IDList[t] : IDList[ Table[t] ];
               const bool IsNear = Near[ Disp_r+t ];

               for (int v=0; v<I.NVar; v++)
               {
                  const int NGhost = ( IsNear ) ? I.Near[v] : I.Far[v];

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
   real *RecvBuf = (real *)LB_GetBufferData_MemAllocate_Recv( MAX( Offset[1].back(), 1L )*sizeof(real) );

#  pragma omp parallel for schedule( runtime )
   for (long n=0; n<(long)Copy[0].size(); n++)
   {
      const std::vector<short> &Cell = *Copy[0][n].Cell;
      const real *Data = Copy[0][n].Data;
      real       *Buf  = SendBuf + Offset[0][n];

      for (size_t t=0; t<Cell.size(); t++)   Buf[t] = Data[ Cell[t] ];
   }

   MPI_Alltoallv_GAMER( SendBuf, Count[0].data(), Disp[0].data(), MPI_GAMER_REAL,
                        RecvBuf, Count[1].data(), Disp[1].data(), MPI_GAMER_REAL, MPI_COMM_WORLD );

#  pragma omp parallel for schedule( runtime )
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

#  ifdef LOAD_BALANCE
   if ( PartialPot != lv )    return false;

   int NSide, NGhost;
   Int_Table( OPT__POT_INT_SCHEME, NSide, NGhost );

   Exchange_t I;
   I.lv      = lv;
   I.List    = 1;
   I.Sg      = PotSg;
   I.NVar    = 1;
   I.Var [0] = 0;
   I.Far [0] = MIN(  PS1, MAX( RHO_GHOST_SIZE+1, (POT_GHOST_SIZE+1)/2+NGhost )  );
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
// Function    :  Interpolate
// Description :  Interpolate the wave function on a coarse level in time and store it in the snapshot
//
// Note        :  1. Wave levels : cubic Hermite interpolation with the time derivatives from the kinetic term
//                                 --> see ELBDM_HermiteInTime()
//                                 --> patches next to coarse-fine boundaries: one-sided derivatives
//                   Fluid levels: linear interpolation of the density and phase
//                2. Real patches only, except at the end of the step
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
      for (int PID=0; PID<( ( Weight == 1.0 ) ? amr->num[lv] : amr->NPatchComma[lv][1] ); PID++)
      {
         if ( State_X[lv][PID] == NULL )  continue;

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

#  ifdef LOAD_BALANCE
   SetNear( lv );
#  endif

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

      TIMING_FUNC(   Interpolate( lv, Weight[lv] ),
                     Timer_Gra_Advance[lv],   TIMER_ON   );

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

         I.Var[0] = DENS;   I.Far[0] = NGhost;   I.Near[0] = ( Wave ) ? NGhost : PS1;
         I.Var[1] = REAL;   I.Far[1] = 0;        I.Near[1] = PS1;    // PHAS on fluid levels
         I.Var[2] = IMAG;   I.Far[2] = 0;        I.Near[2] = PS1;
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

      TIMING_FUNC(   Gra_AdvanceDt( lv, Time_t, NULL_REAL, NULL_REAL, NULL_INT, PotSg, true, false, false, false, false ),
                     Timer_Gra_Advance[lv],   TIMER_ON   );

      ELBDM_KickCorr_ReusePsi = false;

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

      amr->PotSg    [lv]        = PotSg;
      amr->PotSgTime[lv][PotSg] = Time_t;


//    5. phase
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
