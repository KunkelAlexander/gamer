#include "GAMER.h"
#include <vector>

#if ( MODEL == ELBDM  &&  defined GRAVITY )


// corrected kick (OPT__ELBDM_KICK_CORR)
// --> the potential stored in pot[] is Phi - Coeff*Psi, where Coeff = dt^2/24 and Psi = |grad(Phi)|^2 + Phi2 with
//     Laplacian(Phi2) = -2*Poi_Coeff*div( rho*grad(Phi) )
//     --> all routines applying the kick, exchanging the potential, or refining patches work as usual
// --> Psi of all patches is stored in the following tables, from which Phi can be recovered
static real  (*Table[NLEVEL][2])[PS1][PS1][PS1];               // Psi [level][sandglass][PID]; NULL --> not available
static double  Coeff[NLEVEL][2];                               // coefficient in front of Psi in pot[]
static double  dtNow[NLEVEL];                                  // current time-step; 0.0 --> not set yet
static bool    BufferIsPhi[NLEVEL][2];                         // buffer patches in Table[] still store Phi instead of Psi
static double  PsiTime[NLEVEL][2];                             // physical time of Psi
static long    Epoch[2][NLEVEL][2];                            // version of Phi/Psi; 0 --> unknown (see ELBDM_KickCorr_GetEpoch())
static long    RealEpoch[2][NLEVEL][2];                        // same as Epoch[] but only for the real patches
static bool    HostLost[2][NLEVEL][2];                         // Phi/Psi in the real patches are only stored on GPU
static long    HistEpoch[NLEVEL];                              // same as RealEpoch[] and HostLost[] for Hist[]
static bool    HistLost [NLEVEL];
static long    EpochNow = 0;
static bool    Solved[NLEVEL][2];                              // Psi was solved instead of being interpolated or extrapolated
static bool    PhiOnGPU[NLEVEL];                               // Phi is still stored on GPU after changing patches (see KeepEpoch())

// Phi = pot[] + Coeff*Psi of all patches; NULL --> compute it when required
static real  (*PhiTab[NLEVEL][2])[PS1][PS1][PS1];

// OPT__ELBDM_KICK_CORR_SKIP: Psi of the last but one solution
static real  (*Hist[NLEVEL])[PS1][PS1][PS1];
static double  HistTime [NLEVEL];
static bool    HistValid[NLEVEL];

bool ELBDM_KickCorr_BufferReady = false;                       // the last ELBDM_KickCorr_Solve() has set the potential in the buffer patches

// source term of Psi in all patches and ghost blocks (for OPT__GHOST_BLOCK)
real (*ELBDM_KickCorr_Block)[ CUBE(PS1) ] = NULL;

// potential returned by ELBDM_KickCorr_GetPot(): 0 = pot[], 1 = Phi, 2 = Psi
int ELBDM_KickCorr_Mode = 0;

// array to which pot[] of all patches point during the Poisson solver; NULL --> not adopted
real (*ELBDM_KickCorr_Result)[PS1][PS1][PS1] = NULL;

const std::vector<int> *ELBDM_PotSync_GetPatchList( const int lv );
const std::vector<int> *ELBDM_PotSync_GetEstimated( const int lv );

// Psi of the real patches stored before changing the patch indices
struct Store_t
{
   int     N;
   ulong  *Cr1D;                                               // sorted corner coordinates
   int    *Idx;                                                // corresponding indices of Data[]
   real  (*Data)[PS1][PS1][PS1];
};

static Store_t Store[NLEVEL];




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_GetPot
// Description :  Return the potential of a patch to be used by the Poisson solver
//
// Parameter   :  Work : Temporary array, which may be used to store the results
//-------------------------------------------------------------------------------------------------------
const real* ELBDM_KickCorr_GetPot( const int lv, const int Sg, const int PID, real *Work )
{

   const real *Pot = amr->patch[Sg][lv][PID]->pot[0][0];

   if ( ELBDM_KickCorr_Mode == 0 )  return Pot;

   if ( Table[lv][Sg] == NULL )
   {
      if ( ELBDM_KickCorr_Mode == 1 )  return Pot;

      for (int t=0; t<CUBE(PS1); t++)  Work[t] = (real)0.0;
      return Work;
   }

   const real *Psi = Table[lv][Sg][PID][0][0];

   if ( ELBDM_KickCorr_Mode == 2 )  return Psi;

   if ( PhiTab[lv][Sg] != NULL )       return PhiTab[lv][Sg][PID][0][0];

   const real C = (real)Coeff[lv][Sg];
   for (int t=0; t<CUBE(PS1); t++)  Work[t] = Pot[t] + C*Psi[t];

   return Work;

} // FUNCTION : ELBDM_KickCorr_GetPot




//-------------------------------------------------------------------------------------------------------
// Function    :  Pool_New / Pool_Delete
// Description :  Allocate and free arrays storing one field in all patches
//
// Note        :  These large arrays are allocated in every step. Keep them for the next allocation since returning the memory to
//                the operating system and getting it back (page faults) takes longer than the calculation itself
//-------------------------------------------------------------------------------------------------------
typedef real (*Field_t)[PS1][PS1][PS1];

struct Pool_t
{
   Field_t Ptr;
   long    Size;
   int     Used;     // number of references
   long    Step;     // last base-level step in which the array was used
};

static std::vector<Pool_t> Pool;

// OPT__GHOST_BLOCK = 3: use page-locked memory so that GPU can access these arrays directly
static Field_t Pool_Malloc( const long Size )
{

#  ifdef GPU
   if ( OPT__GHOST_BLOCK >= 3 )
   {
      Field_t Ptr = (Field_t)CUAPI_GhostBlock_HostMalloc( Size*CUBE(PS1)*sizeof(real) );

      if ( Ptr != NULL )   return Ptr;
   }
#  endif

   return new real [Size][PS1][PS1][PS1];

} // FUNCTION : Pool_Malloc



//-------------------------------------------------------------------------------------------------------
// Function    :  Pool_Free
// Description :  Free an array allocated by Pool_Malloc()
//-------------------------------------------------------------------------------------------------------
static void Pool_Free( Field_t Ptr )
{

#  ifdef GPU
   if ( Ptr != NULL  &&  CUAPI_GhostBlock_HostFree( Ptr ) )    return;
#  endif

   delete [] Ptr;

} // FUNCTION : Pool_Free




static Field_t Pool_New( const int NPatch )
{

   const long Size = MAX( NPatch, 1 );
   int Best = -1;

// free the arrays that have not been used for a while
   for (int t=(int)Pool.size()-1; t>=0; t--)
      if ( !Pool[t].Used  &&  Step > Pool[t].Step + 1 )
      {
         Pool_Free( Pool[t].Ptr );
         Pool.erase( Pool.begin() + t );
      }

   for (size_t t=0; t<Pool.size(); t++)
      if ( !Pool[t].Used  &&  Pool[t].Size >= Size  &&  Pool[t].Size <= 2*Size+64  &&  ( Best < 0 || Pool[t].Size < Pool[Best].Size ) )
         Best = t;

   if ( Best < 0 )
   {
//    replace the largest unused array that is too small. Larger arrays are likely required again by other levels in the same step
      for (size_t t=0; t<Pool.size(); t++)
         if ( !Pool[t].Used  &&  Pool[t].Size < Size  &&  ( Best < 0 || Pool[t].Size > Pool[Best].Size ) )   Best = t;

      if ( Best < 0  ||  Pool.size() < 8 )
      {
         const Pool_t New = { NULL, 0, 0, 0 };
         Best = Pool.size();
         Pool.push_back( New );
      }

      Pool_Free( Pool[Best].Ptr );
      Pool[Best].Size = Size + Size/8;
      Pool[Best].Ptr  = Pool_Malloc( Pool[Best].Size );
   }

   Pool[Best].Used = 1;
   Pool[Best].Step = Step;

   return Pool[Best].Ptr;

} // FUNCTION : Pool_New



// use the same array twice --> must invoke Pool_Delete() for each of them
static Field_t Pool_Share( Field_t Ptr )
{

   for (size_t t=0; t<Pool.size(); t++)
      if ( Pool[t].Ptr == Ptr )  {  Pool[t].Used ++;  return Ptr;  }

   Aux_Error( ERROR_INFO, "cannot find the target array !!\n" );

   return NULL;

} // FUNCTION : Pool_Share



//-------------------------------------------------------------------------------------------------------
// Function    :  Pool_Size
// Description :  Return the number of patches in the target array; 0 --> not in the pool
//-------------------------------------------------------------------------------------------------------
static long Pool_Size( const Field_t Ptr )
{

   for (size_t t=0; t<Pool.size(); t++)   if ( Pool[t].Ptr == Ptr )  return Pool[t].Size;

   return 0;

} // FUNCTION : Pool_Size



//-------------------------------------------------------------------------------------------------------
// Function    :  Pool_Delete
// Description :  Release an array so that Pool_New() can use it again
//-------------------------------------------------------------------------------------------------------
static void Pool_Delete( Field_t Ptr )
{

   if ( Ptr == NULL )   return;

   for (size_t t=0; t<Pool.size(); t++)
      if ( Pool[t].Ptr == Ptr )  {  Pool[t].Used --;  Pool[t].Step = Step;  return;  }

   delete [] Ptr;

} // FUNCTION : Pool_Delete




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_ResetPhi
// Description :  Must be invoked after changing pot[] so that Phi will be computed from pot[] and Psi again
//-------------------------------------------------------------------------------------------------------
void ELBDM_KickCorr_ResetPhi( const int lv, const int Sg )
{

   Pool_Delete( PhiTab[lv][Sg] );
   PhiTab[lv][Sg] = NULL;

} // FUNCTION : ELBDM_KickCorr_ResetPhi




//-------------------------------------------------------------------------------------------------------
// Function    :  Free / Allocate
// Description :  Free and allocate Table[lv][Sg]
//-------------------------------------------------------------------------------------------------------
static void Free( const int lv, const int Sg )
{

   ELBDM_KickCorr_ResetPhi( lv, Sg );

   Pool_Delete( Table[lv][Sg] );

   Table      [lv][Sg] = NULL;
   Epoch   [0][lv][Sg] = 0;
   Epoch   [1][lv][Sg] = 0;
   RealEpoch[0][lv][Sg] = 0;
   RealEpoch[1][lv][Sg] = 0;
   HostLost [0][lv][Sg] = false;
   HostLost [1][lv][Sg] = false;
   Coeff      [lv][Sg] = 0.0;
   BufferIsPhi[lv][Sg] = false;
   Solved     [lv][Sg] = false;

   Pool_Delete( Hist[lv] );

   Hist     [lv] = NULL;
   HistValid[lv] = false;

} // FUNCTION : Free



static void Allocate( const int lv, const int Sg )
{

   if ( Table[lv][Sg] == NULL )  Table[lv][Sg] = Pool_New( amr->num[lv] );

} // FUNCTION : Allocate




//-------------------------------------------------------------------------------------------------------
// Function    :  SetKey / Find / FreeStore
// Description :  Record the coordinates of all real patches, search for a patch, and free the data in Store[lv]
//-------------------------------------------------------------------------------------------------------
static void SetKey( const int lv )
{

   Store_t &S = Store[lv];

   S.Cr1D = new ulong [ MAX( S.N, 1 ) ];
   S.Idx  = new int   [ MAX( S.N, 1 ) ];

#  pragma omp parallel for schedule( static )
   for (int PID=0; PID<S.N; PID++)
   {
      S.Cr1D[PID] = amr->patch[0][lv][PID]->PaddedCr1D;
      S.Idx [PID] = PID;
   }

   if ( S.N > 1 )    Mis_Heapsort( S.N, S.Cr1D, S.Idx );

} // FUNCTION : SetKey



static const real (*Find( const int lv, const int PID ))[PS1][PS1]
{

   const Store_t &S = Store[lv];

   if ( S.N == 0 )   return NULL;

   const int Match = Mis_BinarySearch( S.Cr1D, 0, S.N-1, amr->patch[0][lv][PID]->PaddedCr1D );

   return ( Match < 0 ) ? NULL : S.Data[ S.Idx[Match] ];

} // FUNCTION : Find



static void FreeStore( const int lv )
{

   delete [] Store[lv].Cr1D;
   delete [] Store[lv].Idx;
   Pool_Delete( Store[lv].Data );

   Store[lv].Cr1D = NULL;
   Store[lv].Idx  = NULL;
   Store[lv].Data = NULL;
   Store[lv].N    = 0;

} // FUNCTION : FreeStore




//-------------------------------------------------------------------------------------------------------
// Function    :  ExchangeTable
// Description :  Update Table[lv][Sg] of the buffer patches
//
// Note        :  Let pot[] point to Table[] temporarily
//-------------------------------------------------------------------------------------------------------
static void ExchangeTable( const int lv, const int Sg )
{

   const int NPatch = amr->num[lv];
   real (**Backup)[PS1][PS1] = new ( real (*[ MAX( NPatch, 1 ) ])[PS1][PS1] );

#  pragma omp parallel for schedule( static )
   for (int PID=0; PID<NPatch; PID++)
   {
      Backup[PID] = amr->patch[Sg][lv][PID]->pot;
      if ( Backup[PID] != NULL )    amr->patch[Sg][lv][PID]->pot = Table[lv][Sg][PID];
   }

   Buf_GetBufferData( lv, NULL_INT, NULL_INT, Sg, POT_FOR_POISSON, _POTE, _NONE, Pot_ParaBuf, USELB_YES );

#  pragma omp parallel for schedule( static )
   for (int PID=0; PID<NPatch; PID++)  amr->patch[Sg][lv][PID]->pot = Backup[PID];

   delete [] Backup;

   BufferIsPhi  [lv][Sg] = false;
   Epoch     [1][lv][Sg] = ++ EpochNow;
   RealEpoch [1][lv][Sg] = EpochNow;

} // FUNCTION : ExchangeTable




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_GetArray
// Description :  Return the array storing Phi (Mode = 1) or Psi (Mode = 2) of all patches; NULL --> not available
//-------------------------------------------------------------------------------------------------------
const real *ELBDM_KickCorr_GetArray( const int lv, const int Sg, const int Mode )
{

// only page-locked memory can be transferred directly (see Pool_Malloc())
   if ( Table[lv][Sg] == NULL  ||  OPT__GHOST_BLOCK < 3 )   return NULL;

   if ( Mode == 1  &&  PhiTab[lv][Sg] != NULL )    return PhiTab[lv][Sg][0][0][0];
   if ( Mode == 2 )                                return Table [lv][Sg][0][0][0];

   return NULL;

} // FUNCTION : ELBDM_KickCorr_GetArray




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_GetEpoch
// Description :  Return the version of Phi (Mode = 1) or Psi (Mode = 2), which changes whenever the data required by the next finer
//                level change
//
// Return      :  0 --> unknown
//-------------------------------------------------------------------------------------------------------
long ELBDM_KickCorr_GetEpoch( const int lv, const int Sg, const int Mode )
{

   return ( Mode < 1  ||  Table[lv][Sg] == NULL  ||  BufferIsPhi[lv][Sg] ) ? 0 : Epoch[Mode-1][lv][Sg];

} // FUNCTION : ELBDM_KickCorr_GetEpoch



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_GetRealEpoch
// Description :  Same as ELBDM_KickCorr_GetEpoch() but does not change when only updating the buffer patches
//-------------------------------------------------------------------------------------------------------
long ELBDM_KickCorr_GetRealEpoch( const int lv, const int Sg, const int Mode )
{

   return ( Mode < 1  ||  Table[lv][Sg] == NULL ) ? 0 : RealEpoch[Mode-1][lv][Sg];

} // FUNCTION : ELBDM_KickCorr_GetRealEpoch



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_HostValid / SetHostValid
// Description :  Whether Phi (Mode = 1) or Psi (Mode = 2) of the real patches are stored on CPU / Label all of them as stored
//
// Note        :  See ELBDM_GhostBlock_BeginStep()
//-------------------------------------------------------------------------------------------------------
bool ELBDM_KickCorr_HostValid( const int lv, const int Sg, const int Mode )
{

// Mode 0: pot[] = Phi - Coeff*Psi
   return ( Mode == 0 ) ? ( !HostLost[0][lv][Sg]  &&  !HostLost[1][lv][Sg] ) : !HostLost[Mode-1][lv][Sg];

} // FUNCTION : ELBDM_KickCorr_HostValid

void ELBDM_KickCorr_SetHostValid( const int lv )
{

   for (int m=0; m<2; m++)
   for (int Sg=0; Sg<2; Sg++)    HostLost[m][lv][Sg] = false;

} // FUNCTION : ELBDM_KickCorr_SetHostValid




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_GetCoeff / ELBDM_KickCorr_EnsurePhi
// Description :  Return the coefficient of Psi in pot[] / Compute Phi from pot[] if it is not stored
//
// Return      :  ELBDM_KickCorr_EnsurePhi() : false --> Psi is not available
//-------------------------------------------------------------------------------------------------------
double ELBDM_KickCorr_GetCoeff( const int lv, const int Sg )  {  return Coeff[lv][Sg];  }

bool ELBDM_KickCorr_EnsurePhi( const int lv, const int Sg )
{

   if ( Table[lv][Sg] == NULL  ||  BufferIsPhi[lv][Sg] )    return false;
   if ( PhiTab[lv][Sg] != NULL )                            return true;

   PhiTab[lv][Sg] = Pool_New( amr->num[lv] );

// Phi has not been changed since the last calculation and is still stored on GPU --> only set the patches required by CPU
   const long  Version  = RealEpoch[0][lv][Sg];
   const char *HostNeed = ( PhiOnGPU[lv]  &&  Sg == amr->PotSg[lv] ) ? ELBDM_GhostBlock_HostNeed( lv, 1 ) : NULL;

   if ( HostNeed != NULL )    RealEpoch[0][lv][Sg] = 0;

   ELBDM_KickCorr_UpdatePhi( lv, Sg, std::vector<int>(), HostNeed );

   if ( HostNeed != NULL )    RealEpoch[0][lv][Sg] = Version;

   PhiOnGPU[lv] = false;

   return true;

} // FUNCTION : ELBDM_KickCorr_EnsurePhi




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_UpdatePhi
// Description :  Update Phi in the patches for which only pot[] has been changed
//
// Parameter   :  List : Patches in which Phi is still correct
//-------------------------------------------------------------------------------------------------------
void ELBDM_KickCorr_UpdatePhi( const int lv, const int Sg, const std::vector<int> &List, const char *HostNeed )
{

   if ( PhiTab[lv][Sg] == NULL )    return;

   const real C = (real)Coeff[lv][Sg];
   std::vector<char> Correct( amr->num[lv], 0 );

   for (size_t t=0; t<List.size(); t++)   Correct[ List[t] ] = 1;

#  pragma omp parallel for schedule( static )
   for (int PID=0; PID<amr->num[lv]; PID++)
   {
      if ( Correct[PID]  ||  amr->patch[Sg][lv][PID]->pot == NULL )  continue;
      if ( HostNeed != NULL  &&  PID < amr->NPatchComma[lv][1]  &&  !HostNeed[PID] )  continue;

      const real *Pot = amr->patch[Sg][lv][PID]->pot[0][0];
      const real *Psi = Table [lv][Sg][PID][0][0];
      real       *Phi = PhiTab[lv][Sg][PID][0][0];

      for (int t=0; t<CUBE(PS1); t++)  Phi[t] = Pot[t] + C*Psi[t];
   }

   std::vector<int> Changed;
   if ( HostNeed != NULL )    HostLost[0][lv][Sg] = true;
   else
   for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)   if ( !Correct[PID] )  Changed.push_back( PID );

   Epoch[0][lv][Sg] = ++ EpochNow;

   ELBDM_GhostBlock_UpdatePot( lv, 1, RealEpoch[0][lv][Sg], EpochNow, Changed );

   RealEpoch[0][lv][Sg] = EpochNow;

} // FUNCTION : ELBDM_KickCorr_UpdatePhi




//-------------------------------------------------------------------------------------------------------
// Function    :  Redirect / Restore
// Description :  Let pot[] of all patches point to a single array temporarily
//
// Note        :  1. The Poisson solver and MPI routines then work on this array directly
//                2. GPU: only for the patches stored on CPU
//-------------------------------------------------------------------------------------------------------
static std::vector< real (*)[PS1][PS1] > PotBackup;
static std::vector<int> RedirectList;                             // empty --> all patches

static void Redirect( const int lv, const int Sg, real (*Target)[PS1][PS1][PS1] )
{

   const std::vector<int> *List = ELBDM_GhostBlock_HostList( lv, 0 );
   const bool Part              = ( List != NULL  &&  !List->empty() );
   const int  N                 = ( List == NULL ) ? amr->num[lv] : (int)List->size();

   PotBackup.assign( N, NULL );

   if ( Part )    RedirectList = *List;
   else           RedirectList.clear();

#  pragma omp parallel for schedule( static ) if( N > 256 )
   for (int n=0; n<N; n++)
   {
      const int PID = ( List == NULL ) ? n : (*List)[n];

      PotBackup[n] = amr->patch[Sg][lv][PID]->pot;
      if ( PotBackup[n] != NULL )   amr->patch[Sg][lv][PID]->pot = Target[PID];
   }

   ELBDM_KickCorr_Result = Target;

} // FUNCTION : Redirect



static void Restore( const int lv, const int Sg )
{

   const int N = PotBackup.size();

#  pragma omp parallel for schedule( static ) if( N > 256 )
   for (int n=0; n<N; n++)    amr->patch[Sg][lv][ ( RedirectList.empty() ) ? n : RedirectList[n] ]->pot = PotBackup[n];

   ELBDM_KickCorr_Result = NULL;

} // FUNCTION : Restore



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_UpdateBuffer
// Description :  Compute Psi of the buffer patches
//
// Note        :  1. Must be invoked after exchanging the potential calculated by ELBDM_KickCorr_Solve()
//                2. No MPI communication is required except for a zero time-step (e.g., during initialization) since the buffer
//                   patches know both Phi and Phi - Coeff*Psi
//-------------------------------------------------------------------------------------------------------
void ELBDM_KickCorr_UpdateBuffer( const int lv, const int Sg )
{

   if ( !OPT__ELBDM_KICK_CORR  ||  !OPT__SELF_GRAVITY  ||  Table[lv][Sg] == NULL  ||  !BufferIsPhi[lv][Sg] )    return;

   if ( Coeff[lv][Sg] == 0.0 )
   {
      ExchangeTable( lv, Sg );
      return;
   }

   const real _C = (real)( 1.0/Coeff[lv][Sg] );

#  pragma omp parallel for schedule( static ) if( amr->num[lv]-amr->NPatchComma[lv][1] > 64 )
   for (int PID=amr->NPatchComma[lv][1]; PID<amr->num[lv]; PID++)
   {
      if ( amr->patch[Sg][lv][PID]->pot == NULL )  continue;

      const real *Pot = amr->patch[Sg][lv][PID]->pot[0][0];
      const real *P   = PhiTab  [lv][Sg][PID][0][0];
      real       *Psi = Table[lv][Sg][PID][0][0];

      for (int t=0; t<CUBE(PS1); t++)  Psi[t] = ( P[t] - Pot[t] )*_C;
   }

   BufferIsPhi[lv][Sg] = false;
   Epoch[1][lv][Sg] = ++ EpochNow;

} // FUNCTION : ELBDM_KickCorr_UpdateBuffer




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_SetTimeStep
// Description :  Set the time-step of the target level and update the current potential accordingly
//
// Note        :  1. Must be invoked before the first half-kick
//                2. The same time-step is adopted by the second half-kick (see ELBDM_KickCorr_Solve)
//-------------------------------------------------------------------------------------------------------
void ELBDM_KickCorr_SetTimeStep( const int lv, const double dt )
{

   if ( !OPT__ELBDM_KICK_CORR  ||  !OPT__SELF_GRAVITY )  return;

   const int    Sg     = amr->PotSg[lv];
   const double CNew   = SQR( dt )/24.0;

   dtNow[lv] = dt;

   if ( Table[lv][Sg] == NULL  ||  CNew == Coeff[lv][Sg] )  return;

   const real dC = (real)( Coeff[lv][Sg] - CNew );

// pot[] is computed on GPU if it is not stored on CPU
   const std::vector<int> *List = ELBDM_GhostBlock_HostList( lv, 1 );
   const int N                  = ( List == NULL ) ? amr->num[lv] : (int)List->size();

#  pragma omp parallel for schedule( static ) if( N > 64 )
   for (int n=0; n<N; n++)
   {
      const int PID = ( List == NULL ) ? n : (*List)[n];

      if ( amr->patch[Sg][lv][PID]->pot == NULL )  continue;

      real       *Pot = amr->patch[Sg][lv][PID]->pot[0][0];
      const real *Psi = Table[lv][Sg][PID][0][0];

      for (int t=0; t<CUBE(PS1); t++)  Pot[t] += dC*Psi[t];
   }

   Coeff[lv][Sg] = CNew;

} // FUNCTION : ELBDM_KickCorr_SetTimeStep




//-------------------------------------------------------------------------------------------------------
// Function    :  Differentiate
// Description :  Compute |grad(Phi)|^2 and -2*div( Rho*grad(Phi) )
//
// Note        :  1. 4th-order gradients; the fluxes across the cell faces conserve the integral of the 2nd term
//                2. All arrays have the size N^3. Grad2 is set in the cells 2 ... N-3 and Div in the cells 3 ... N-4 if Div3 is on
//                   and 2 ... N-3 otherwise
//-------------------------------------------------------------------------------------------------------
static void Differentiate( const real *Phi, const real *Rho, real *Grad2, real *Div, const int N, const int DivOff, const double dh )
{

   const int  Str[3]  = { 1, N, N*N };
   const real _12     = (real)( 1.0/12.0/dh );
   const real CDiv    = (real)( -2.0/SQR(dh)/24.0/16.0 );

   for (int k=2; k<N-2; k++)
   for (int j=2; j<N-2; j++)
   {
      const real *P = Phi   + ( k*N + j )*N;
      real       *G = Grad2 + ( k*N + j )*N;

#     pragma omp simd
      for (int i=2; i<N-2; i++)
      {
         const real gx = (real)8.0*( P[i+1  ] - P[i-1  ] ) - ( P[i+2    ] - P[i-2    ] );
         const real gy = (real)8.0*( P[i+N  ] - P[i-N  ] ) - ( P[i+2*N  ] - P[i-2*N  ] );
         const real gz = (real)8.0*( P[i+N*N] - P[i-N*N] ) - ( P[i+2*N*N] - P[i-2*N*N] );

         G[i] = SQR( gx*_12 ) + SQR( gy*_12 ) + SQR( gz*_12 );
      }
   }

   for (int k=DivOff; k<N-DivOff; k++)
   for (int j=DivOff; j<N-DivOff; j++)
   {
      const real *P0 = Phi + ( k*N + j )*N;
      const real *R0 = Rho + ( k*N + j )*N;
      real       *D  = Div + ( k*N + j )*N;

      for (int i=DivOff; i<N-DivOff; i++)    D[i] = (real)0.0;

      for (int d=0; d<3; d++)
      {
         const int s = Str[d];

#        pragma omp simd
         for (int i=DivOff; i<N-DivOff; i++)
         {
            const real *P  = P0 + i;
            const real *R  = R0 + i;
            const real  FL = ( (real)27.0*( P[0] - P[-s] ) - ( P[  s] - P[-2*s] ) )*( (real)9.0*( R[-s] + R[0] ) - ( R[-2*s] + R[  s] ) );
            const real  FR = ( (real)27.0*( P[s] - P[ 0] ) - ( P[2*s] - P[-  s] ) )*( (real)9.0*( R[ 0] + R[s] ) - ( R[-  s] + R[2*s] ) );

            D[i] += CDiv*( FR - FL );
         }
      }
   }

} // FUNCTION : Differentiate




// size of the input arrays around a patch: 4 ghost cells of the source term + 1 for the Laplacian of |grad(Phi)|^2 + 2 for the gradient
#define KC_GHOST  ( RHO_GHOST_SIZE + 3 )
#define KC_NXT    ( PS1 + 2*KC_GHOST )
#define KC_CGHOST ( (KC_GHOST+1)/2 + 1 )                 // coarse-grid ghost zones for the interpolation
#define KC_CNXT   ( PS1/2 + 2*KC_CGHOST )

// 1D weightings of the quadratic interpolation (left/right fine cell)
static const real QuadWgt[2][3] = { { (real)+5.0/32.0, (real)+30.0/32.0, (real)-3.0/32.0 },
                                    { (real)-3.0/32.0, (real)+30.0/32.0, (real)+5.0/32.0 } };

// sibling index of a cell region (z,y,x = 0/1/2 --> left/center/right)
static const int SibID[3][3][3] = {  { {18, 10, 19}, {14,   4, 16}, {20, 11, 21} },
                                     { { 6,  2,  7}, { 0, 999,  1}, { 8,  3,  9} },
                                     { {22, 12, 23}, {15,   5, 17}, {24, 13, 25} }  };




//-------------------------------------------------------------------------------------------------------
// Function    :  Interpolate3D
// Description :  Quadratic interpolation of cubic arrays
//
// Parameter   :  Crs/NC : Coarse-grid array and its size
//                Fin/NF : Fine-grid array and its size
//                Off    : Fine cell n lies in the coarse cell (n+Off)/2
//-------------------------------------------------------------------------------------------------------
static void Interpolate3D( const real *Crs, const int NC, real *Fin, const int NF, const int Off )
{

   real *Tz = new real [ NC*NC ];
   real *Ty = new real [ NC ];

   for (int k=0; k<NF; k++)
   {
      const real *Wz = QuadWgt[ (k+Off)%2 ];
      const real *Iz = Crs + ( (k+Off)/2 )*NC*NC;

#     pragma omp simd
      for (int n=0; n<NC*NC; n++)   Tz[n] = Wz[0]*Iz[n-NC*NC] + Wz[1]*Iz[n] + Wz[2]*Iz[n+NC*NC];

      for (int j=0; j<NF; j++)
      {
         const real *Wy = QuadWgt[ (j+Off)%2 ];
         const real *Iy = Tz + ( (j+Off)/2 )*NC;

#        pragma omp simd
         for (int n=0; n<NC; n++)   Ty[n] = Wy[0]*Iy[n-NC] + Wy[1]*Iy[n] + Wy[2]*Iy[n+NC];

         for (int i=0; i<NF; i++)
         {
            const real *Wx = QuadWgt[ (i+Off)%2 ];
            const real *Ix = Ty + (i+Off)/2;

            Fin[ ( k*NF + j )*NF + i ] = Wx[0]*Ix[-1] + Wx[1]*Ix[0] + Wx[2]*Ix[1];
         }
      }
   }

   delete [] Tz;
   delete [] Ty;

} // FUNCTION : Interpolate3D




// octant of the parent patch
static int Octant( const int PID )
{
   return TABLE_02( PID%8, 'x', 0, 1 ) + 2*TABLE_02( PID%8, 'y', 0, 1 ) + 4*TABLE_02( PID%8, 'z', 0, 1 );
}




//-------------------------------------------------------------------------------------------------------
// Function    :  GatherFather
// Description :  Collect the data of the parent level around a patch
//
// Note        :  1. Cells without a patch are filled by the nearest cell of the parent patch
//                2. Linear interpolation in time
//
// Parameter   :  FaLv  : Parent level
//                FaPID : Parent patch
//                Oct   : Target octant of the parent patch (x + 2*y + 4*z)
//                Field : 0 = density, 1 = potential (depending on ELBDM_KickCorr_Mode)
//                Time0 : Target physical time; Table[] of the current sandglass is used directly if Time0 < 0.0
//                Ghost : Number of coarse-grid ghost cells
//                Out   : Output array with the size PS1/2 + 2*Ghost
//-------------------------------------------------------------------------------------------------------
static void GatherFather( const int FaLv, const int FaPID, const int Oct, const int Field, const double Time0, const int Ghost,
                          real *Out )
{

   const int NC    = PS1/2 + 2*Ghost;

   int  Sg[2]  = { ( Field == 0 ) ? amr->FluSg[FaLv] : amr->PotSg[FaLv], 0 };
   real Wgt[2] = { (real)1.0, (real)0.0 };

   Sg[1] = 1 - Sg[0];

   if ( Time0 >= 0.0 )
   {
      const double *SgTime = ( Field == 0 ) ? amr->FluSgTime[FaLv] : amr->PotSgTime[FaLv];
      const double  T0     = SgTime[ Sg[0] ];
      const double  T1     = SgTime[ Sg[1] ];

      if (  T1 >= 0.0  &&  T0 != T1  &&  !Mis_CompareRealValue( Time0, T0, NULL, false )  )
      {
         Wgt[1] = (real)( ( T0 - Time0 )/( T0 - T1 ) );
         Wgt[0] = (real)1.0 - Wgt[1];
      }
   }

   const real *Ptr[27][2];
   real (*Work)[2][ CUBE(PS1) ] = new real [27][2][ CUBE(PS1) ];

   int Off[3];
   for (int d=0; d<3; d++)    Off[d] = ( (Oct>>d) & 1 )*PS1/2 - Ghost;

   for (int c=0; c<27; c++)
   {
      const int SibPID = ( c == 13 ) ? FaPID : amr->patch[0][FaLv][FaPID]->sibling[ SibID[c/9][c/3%3][c%3] ];

      for (int t=0; t<2; t++)
      {
         Ptr[c][t] = NULL;

         if ( SibPID < 0  ||  ( t == 1 && Wgt[1] == (real)0.0 ) )   continue;

         if ( Field == 0 )
         {
            if ( amr->patch[ Sg[t] ][FaLv][SibPID]->fluid != NULL )
               Ptr[c][t] = amr->patch[ Sg[t] ][FaLv][SibPID]->fluid[DENS][0][0];
         }

         else if ( amr->patch[ Sg[t] ][FaLv][SibPID]->pot != NULL )
            Ptr[c][t] = ELBDM_KickCorr_GetPot( FaLv, Sg[t], SibPID, Work[c][t] );
      }
   }

   for (int k=0; k<NC; k++)
   for (int j=0; j<NC; j++)
   for (int i=0; i<NC; i++)
   {
      int  Idx[3] = { i+Off[0]+PS1, j+Off[1]+PS1, k+Off[2]+PS1 };
      int  c      = ( Idx[2]/PS1*3 + Idx[1]/PS1 )*3 + Idx[0]/PS1;

      if ( Ptr[c][0] == NULL )
      {
         for (int d=0; d<3; d++)    Idx[d] = MIN(  MAX( Idx[d], PS1 ), 2*PS1-1  );
         c = 13;
      }

      const int n = ( Idx[2]%PS1*PS1 + Idx[1]%PS1 )*PS1 + Idx[0]%PS1;

      Out[ ( k*NC + j )*NC + i ] = ( Ptr[c][1] == NULL ) ? Ptr[c][0][n] : Wgt[0]*Ptr[c][0][n] + Wgt[1]*Ptr[c][1][n];
   }

   delete [] Work;

} // FUNCTION : GatherFather




//-------------------------------------------------------------------------------------------------------
// Function    :  Gather
// Description :  Collect the density and Phi of a patch and its siblings
//
// Parameter   :  Extend : Fill cells without a patch by the nearest cell of the target patch instead of leaving them unchanged
//                Valid  : Whether each patch has valid data; NULL --> all patches
//-------------------------------------------------------------------------------------------------------
static void Gather( const int lv, const int PID, const int FluSg, const int PotSg, const int Ghost, real *Phi, real *Rho,
                    const bool Extend, const bool *Valid )
{

   const int N = PS1 + 2*Ghost;

   for (int c=0; c<27; c++)
   {
      const int c3[3]  = { c%3, c/3%3, c/9 };
      const int SibPID = ( c == 13 ) ? PID : amr->patch[0][lv][PID]->sibling[ SibID[ c3[2] ][ c3[1] ][ c3[0] ] ];

      const bool Exist = ( SibPID >= 0  &&  ( Valid == NULL || Valid[SibPID] )  );

      if ( !Exist  &&  !Extend )    continue;

      int Lo[3], Hi[3], Off[3];
      for (int d=0; d<3; d++)
      {
         Lo [d] = ( c3[d] == 0 ) ? 0     : ( c3[d] == 1 ) ? Ghost     : Ghost+PS1;
         Hi [d] = ( c3[d] == 0 ) ? Ghost : ( c3[d] == 1 ) ? Ghost+PS1 : N;
         Off[d] = Ghost + ( c3[d]-1 )*PS1;
      }

      if ( !Exist )
      {
         const real *CenP = PhiTab[lv][PotSg][PID][0][0];
         const real *CenR = amr->patch[FluSg][lv][PID]->fluid[DENS][0][0];

         for (int k=Lo[2]; k<Hi[2]; k++)  {  const int kk = MIN(  MAX( k-Ghost, 0 ), PS1-1  );
         for (int j=Lo[1]; j<Hi[1]; j++)  {  const int jj = MIN(  MAX( j-Ghost, 0 ), PS1-1  );
         for (int i=Lo[0]; i<Hi[0]; i++)  {  const int ii = MIN(  MAX( i-Ghost, 0 ), PS1-1  );

            Phi[ ( k*N + j )*N + i ] = CenP[ ( kk*PS1 + jj )*PS1 + ii ];
            Rho[ ( k*N + j )*N + i ] = CenR[ ( kk*PS1 + jj )*PS1 + ii ];
         }}}

         continue;
      }

      const real (*InP)[PS1][PS1] = PhiTab[lv][PotSg][SibPID];
      const real (*InR)[PS1][PS1] = amr->patch[FluSg][lv][SibPID]->fluid[DENS];

      for (int k=Lo[2]; k<Hi[2]; k++)
      for (int j=Lo[1]; j<Hi[1]; j++)
      {
         real *OutP = Phi + ( k*N + j )*N;
         real *OutR = Rho + ( k*N + j )*N;

         for (int i=Lo[0]; i<Hi[0]; i++)
         {
            OutP[i] = InP[ k-Off[2] ][ j-Off[1] ][ i-Off[0] ];
            OutR[i] = InR[ k-Off[2] ][ j-Off[1] ][ i-Off[0] ];
         }
      }
   } // for (int c=0; c<27; c++)

} // FUNCTION : Gather




// size of the input arrays around a block: 1 ghost cell for the Laplacian of |grad(Phi)|^2 + 2 for the gradient
#define KB_GHOST  3
#define KB_NXT    ( PS1 + 2*KB_GHOST )
#define KB_CGHOST 3
#define KB_CNXT   ( PS1/2 + 2*KB_CGHOST )




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_PrepareBlock
// Description :  Same as ELBDM_KickCorr_PrepareSource() but compute the source term only once in each patch and ghost block
//
// Note        :  1. For OPT__GHOST_BLOCK. The results are stored in ELBDM_KickCorr_Block[] and replace the density in the matrix
//                   Poisson solver, which collects the data of all blocks around a patch and applies its source filter
//                   --> Include the background density, which will be subtracted there
//                2. Ghost blocks: interpolate the parent-level data
//                3. Buffer patches: no additional MPI communication. Missing cells more than Pot_ParaBuf cells away from the real
//                   patches are replaced by the nearest ones. They only affect the filter in the outermost ghost cells
//                4. ELBDM_KickCorr_Block[] must be freed by the caller
//-------------------------------------------------------------------------------------------------------
void ELBDM_KickCorr_PrepareBlock( const int lv, const double PrepTime, const double Const, const int NPatch, const int NCF,
                                  const int *CF_PID, const int *CF_Oct )
{

   const int  N      = KB_NXT;
   const int  NReal  = amr->NPatchComma[lv][1];
   const real Coeff2 = (real)( 1.0/Const );
   const int  FluSg  = (  Mis_CompareRealValue( PrepTime, amr->FluSgTime[lv][ amr->FluSg[lv] ], NULL, false )  )
                       ? amr->FluSg[lv] : 1-amr->FluSg[lv];
   int PotSg = -1;

   for (int Sg=0; Sg<2; Sg++)
      if ( Table[lv][Sg] != NULL  &&  BufferIsPhi[lv][Sg] )    PotSg = Sg;

   if ( PotSg < 0 )  Aux_Error( ERROR_INFO, "Phi has not been stored (lv %d) !!\n", lv );

   const int Mode_Backup = ELBDM_KickCorr_Mode;
   ELBDM_KickCorr_Mode  = 1;
   ELBDM_KickCorr_Block = new real [ MAX( NPatch+NCF, 1 ) ][ CUBE(PS1) ];

// only the buffer patches adjacent to real patches are required and have complete data
   bool *Valid = new bool [ MAX( NPatch, 1 ) ];

#  pragma omp parallel
   {
#     pragma omp for schedule( static )
      for (int PID=0; PID<NPatch; PID++)  Valid[PID] = ( PID < NReal );

#     pragma omp for schedule( static )
      for (int PID=0; PID<NReal; PID++)
      for (int s=0; s<26; s++)
      {
         const int SibPID = amr->patch[0][lv][PID]->sibling[s];

         if ( SibPID >= NReal )
#        pragma omp atomic write
         Valid[SibPID] = true;
      }
   }

#  pragma omp parallel
   {
      real *Phi   = new real [ CUBE(KB_NXT) ];
      real *Rho   = new real [ CUBE(KB_NXT) ];
      real *Grad2 = new real [ CUBE(KB_NXT) ];
      real *Div   = new real [ CUBE(KB_NXT) ];
      real *Crs   = new real [ CUBE(KB_CNXT) ];

#     pragma omp for schedule( runtime )
      for (int B=0; B<NPatch+NCF; B++)
      {
         const bool IsCF = ( B >= NPatch );

         if ( !IsCF  &&  !Valid[B] )   continue;

         bool Interpolate = IsCF;
         if ( B < NReal )
         for (int s=0; s<26; s++)   if ( amr->patch[0][lv][B]->sibling[s] < 0 )  Interpolate = true;

         if ( Interpolate )
         {
            const int FaPID = ( IsCF ) ? CF_PID[B-NPatch] : amr->patch[0][lv][B]->father;
            const int Oct   = ( IsCF ) ? CF_Oct[B-NPatch] : Octant( B );
            const int Off   = 2*KB_CGHOST - KB_GHOST;

            GatherFather( lv-1, FaPID, Oct, 1, PrepTime, KB_CGHOST, Crs );
            Interpolate3D( Crs, KB_CNXT, Phi, N, Off );

            GatherFather( lv-1, FaPID, Oct, 0, PrepTime, KB_CGHOST, Crs );
            Interpolate3D( Crs, KB_CNXT, Rho, N, Off );
         }

         if ( !IsCF )   Gather( lv, B, FluSg, PotSg, KB_GHOST, Phi, Rho, !Interpolate, Valid );

         Differentiate( Phi, Rho, Grad2, Div, N, 3, amr->dh[lv] );

         const int dy = N, dz = N*N;

         for (int k=0; k<PS1; k++)
         for (int j=0; j<PS1; j++)
         {
            const int   n0  = ( (k+KB_GHOST)*N + j+KB_GHOST )*N + KB_GHOST;
            const real *G   = Grad2 + n0;
            const real *D   = Div   + n0;
            real       *Out = ELBDM_KickCorr_Block[B] + ( k*PS1 + j )*PS1;

#           pragma omp simd
            for (int i=0; i<PS1; i++)
               Out[i] = D[i] + (real)AveDensity_Init
                      + Coeff2*( G[i-1] + G[i+1] + G[i-dy] + G[i+dy] + G[i-dz] + G[i+dz] - (real)6.0*G[i] );
         }
      } // for (int B=0; B<NPatch+NCF; B++)

      delete [] Phi;
      delete [] Rho;
      delete [] Grad2;
      delete [] Div;
      delete [] Crs;
   } // OpenMP parallel region

   delete [] Valid;

   ELBDM_KickCorr_Mode = Mode_Backup;

} // FUNCTION : ELBDM_KickCorr_PrepareBlock




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_PrepareSource
// Description :  Prepare the source term of Psi for Poi_MatrixSolver()
//
// Note        :  1. Laplacian(Psi)/Poi_Coeff = -2*div( rho*grad(Phi) ) + Laplacian( |grad(Phi)|^2 )/Poi_Coeff
//                   --> Solving Psi instead of Phi2 leads to well-defined boundary conditions from the parent level
//                2. Same stencil of the Laplacian as in the Poisson solver
//                3. Interpolate the parent-level data in the ghost zones without sibling patches
//                4. Use Phi stored in Table[] by ELBDM_KickCorr_Solve()
//
// Parameter   :  Const : (coefficient in front of the RHS in the Poisson eq.)*dh^2
//                Src   : Array to store the results
//-------------------------------------------------------------------------------------------------------
void ELBDM_KickCorr_PrepareSource( const int lv, const double PrepTime, const double Const,
                                   real Src[][RHO_NXT][RHO_NXT][RHO_NXT], const int NPG, const int *PID0_List )
{

   const int N     = KC_NXT;
   const int FluSg = (  Mis_CompareRealValue( PrepTime, amr->FluSgTime[lv][ amr->FluSg[lv] ], NULL, false )  )
                     ? amr->FluSg[lv] : 1-amr->FluSg[lv];
   int PotSg = -1;

   for (int Sg=0; Sg<2; Sg++)
      if ( Table[lv][Sg] != NULL  &&  BufferIsPhi[lv][Sg] )    PotSg = Sg;

   if ( PotSg < 0 )  Aux_Error( ERROR_INFO, "Phi has not been stored (lv %d) !!\n", lv );

   const real WF = (real)( 14.0/30.0/Const );
   const real WE = (real)(  3.0/30.0/Const );
   const real WV = (real)(  1.0/30.0/Const );
   const real WC = (real)( 128.0/30.0/Const );

// need the original potential instead of Psi of the parent level
   const int Mode_Backup = ELBDM_KickCorr_Mode;
   ELBDM_KickCorr_Mode = 1;

#  pragma omp parallel
   {
      real *Phi   = new real [ CUBE(KC_NXT) ];
      real *Rho   = new real [ CUBE(KC_NXT) ];
      real *Grad2 = new real [ CUBE(KC_NXT) ];
      real *Div   = new real [ CUBE(KC_NXT) ];
      real *Crs   = new real [ CUBE(KC_CNXT) ];

#     pragma omp for schedule( runtime )
      for (int p=0; p<8*NPG; p++)
      {
         const int PID = PID0_List[p/8] + p%8;

         bool AllSib = true;
         for (int s=0; s<26; s++)   if ( amr->patch[0][lv][PID]->sibling[s] < 0 )  AllSib = false;

         if ( !AllSib )
         {
            const int Off = 2*KC_CGHOST - KC_GHOST;

            GatherFather( lv-1, amr->patch[0][lv][PID]->father, Octant( PID ), 1, PrepTime, KC_CGHOST, Crs );
            Interpolate3D( Crs, KC_CNXT, Phi, N, Off );

            GatherFather( lv-1, amr->patch[0][lv][PID]->father, Octant( PID ), 0, PrepTime, KC_CGHOST, Crs );
            Interpolate3D( Crs, KC_CNXT, Rho, N, Off );
         }

         Gather( lv, PID, FluSg, PotSg, KC_GHOST, Phi, Rho, false, NULL );

         Differentiate( Phi, Rho, Grad2, Div, N, 3, amr->dh[lv] );

         const int dy = N, dz = N*N;

         for (int k=0; k<RHO_NXT; k++)
         for (int j=0; j<RHO_NXT; j++)
         {
            const real *G = Grad2 + ( (k+3)*N + j+3 )*N + 3;
            const real *D = Div   + ( (k+3)*N + j+3 )*N + 3;

#           pragma omp simd
            for (int i=0; i<RHO_NXT; i++)
            {
               const real *U = G + i;
               const real  F = U[-1] + U[1] + U[-dy] + U[dy] + U[-dz] + U[dz];
               const real  E = U[-1-dy] + U[1-dy] + U[-1+dy] + U[1+dy] + U[-dy-dz] + U[dy-dz] + U[-dy+dz] + U[dy+dz]
                             + U[-1-dz] + U[1-dz] + U[-1+dz] + U[1+dz];
               const real  V = U[-1-dy-dz] + U[1-dy-dz] + U[-1+dy-dz] + U[1+dy-dz]
                             + U[-1-dy+dz] + U[1-dy+dz] + U[-1+dy+dz] + U[1+dy+dz];

               Src[p][k][j][i] = D[i] + WF*F + WE*E + WV*V - WC*U[0];
            }
         }
      } // for (int p=0; p<8*NPG; p++)

      delete [] Phi;
      delete [] Rho;
      delete [] Grad2;
      delete [] Div;
      delete [] Crs;
   } // OpenMP parallel region

   ELBDM_KickCorr_Mode = Mode_Backup;

} // FUNCTION : ELBDM_KickCorr_PrepareSource




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_Solve
// Description :  Compute the potential of the corrected kick: Phi - dt^2/24*( |grad(Phi)|^2 + Phi2 )
//
// Note        :  1. Removes the part of the leading time-step error of the KDK scheme that accumulates (Takahashi & Imada 1984;
//                   Chin & Chen 2002). The self-gravity of the displaced mass (Phi2) must be included
//                2. Requires a second solution of the Poisson equation and one additional exchange of the potential
//                3. Invoked by Gra_AdvanceDt() instead of the Poisson solver
//                   --> For lv > 0, the caller must (a) exchange the density in advance, and (b) exchange the potential and invoke
//                       ELBDM_KickCorr_UpdateBuffer() afterwards. For lv = 0, everything is done here
//                4. PotSg and PotSgTime are updated here
//                5. OPT__ELBDM_KICK_CORR_SKIP: only solve Psi in about every second step on the synchronization and finer levels, and
//                   extrapolate it linearly in time from the last two solutions otherwise
//                   --> Solutions before a grid refinement are not used for extrapolation on the refined level
//                   --> ELBDM_KickCorr_BufferReady = true, and the potential must not be exchanged again
//
// Parameter   :  lv         : Target refinement level
//                TimeNew    : Physical time of the potential
//                SaveSg_Pot : Sandglass to store the potential
//                Poi_Coeff  : Coefficient in front of the RHS in the Poisson eq.
//-------------------------------------------------------------------------------------------------------
void ELBDM_KickCorr_Solve( const int lv, const double TimeNew, const int SaveSg_Pot, const double Poi_Coeff )
{

   const int    Sg       = SaveSg_Pot;
   const int    SgOld    = amr->PotSg[lv];
   const int    NReal    = amr->NPatchComma[lv][1];
   const double C        = SQR( dtNow[lv] )/24.0;

   ELBDM_KickCorr_BufferReady = false;


// OPT__ELBDM_KICK_CORR_SKIP: extrapolate Psi in time from the last two solutions
// --> Old[0/1] = solutions stored in SgOld and in either Sg or Hist[]
// --> all conditions must be independent of the number of patches in this rank
   const bool UseSkip  = ( OPT__ELBDM_KICK_CORR_SKIP  &&  lv > 0  &&  lv >= OPT__POT_SYNC_LV  &&  SgOld == 1-Sg );
   const bool OldValid = ( UseSkip  &&  !ELBDM_KickCorr_ReusePsi  &&  Solved[lv][SgOld]  &&  !BufferIsPhi[lv][SgOld]  &&
                           PsiTime[lv][SgOld] < TimeNew );
   real  (*OldPsi)[PS1][PS1][PS1] = NULL;
   double  OldTime                = NULL_REAL;
   long    OldEpoch               = 0;
   bool    OldLost                = false;
   bool    HasOld                 = false;

   if ( UseSkip )
   {
//    take over the data in Sg before overwriting them
      if ( Solved[lv][Sg]  &&  !BufferIsPhi[lv][Sg]  &&  PsiTime[lv][Sg] < amr->PotSgTime[lv][SgOld] )
      {
         OldPsi        = Table  [lv][Sg];
         OldTime       = PsiTime[lv][Sg];
         OldEpoch      = RealEpoch[1][lv][Sg];
         OldLost       = HostLost [1][lv][Sg];
         HasOld        = true;
         Table[lv][Sg] = NULL;
      }

      else if ( HistValid[lv] )
      {
         OldPsi       = Hist    [lv];
         OldTime      = HistTime [lv];
         OldEpoch     = HistEpoch[lv];
         OldLost      = HistLost [lv];
         HasOld       = true;
         Hist    [lv] = NULL;
      }
   }


// OPT__POT_SYNC_LV: reuse Psi of the previous potential in the middle of a step on the coarse levels
// --> share the same array and only update the required patches (see ELBDM_PotSync_GetPatchList())
   const bool Reuse = ( ELBDM_KickCorr_ReusePsi  &&  SgOld == 1-Sg  &&  Table[lv][SgOld] != NULL  &&  !BufferIsPhi[lv][SgOld] );


   if ( !Reuse )
   {
      Free    ( lv, Sg );
      Allocate( lv, Sg );

      PhiTab[lv][Sg] = Pool_New( amr->num[lv] );
   }


// 1. original potential Phi
// --> parent level and previous step: remove the correction
   if ( lv == 0 )
   {
      CPU_PoissonSolver_FFT( Poi_Coeff, Sg, TimeNew );

      amr->PotSg    [lv]     = Sg;
      amr->PotSgTime[lv][Sg] = TimeNew;

      if (  !ELBDM_PotSync_GetBufferPot( lv, Sg )  )
      Buf_GetBufferData( lv, NULL_INT, NULL_INT, Sg, POT_FOR_POISSON, _POTE, _NONE, Pot_ParaBuf, USELB_YES );
   }

   else
   {
//    store the results in PhiTab[] directly
      if ( !Reuse )  Redirect( lv, Sg, PhiTab[lv][Sg] );

      ELBDM_GhostBlock_RecordPot( lv, 1, 0 );

      ELBDM_KickCorr_Mode = 1;
      Poi_MatrixSolver( lv, TimeNew, Sg, Poi_Coeff );
      ELBDM_KickCorr_Mode = 0;

//    only a part of the cells in the buffer patches will be set --> see GB_FillUnset()
      if ( !Reuse )
#     pragma omp parallel for schedule( static ) if( amr->num[lv]-NReal > 256 )
      for (int PID=NReal; PID<amr->num[lv]; PID++)    memset( PhiTab[lv][Sg][PID], 0, CUBE(PS1)*sizeof(real) );

      if (  !ELBDM_PotSync_GetBufferPot( lv, Sg )  )
      Buf_GetBufferData( lv, NULL_INT, NULL_INT, Sg, POT_FOR_POISSON, _POTE, _NONE, Pot_ParaBuf, USELB_YES );

      if ( !Reuse )  Restore( lv, Sg );
   }


   if ( Reuse )
   {
//    GPU: pot[] and Phi are not stored on CPU in the middle of a step
      const bool OnGPU             = ( ELBDM_GhostBlock_MidState( lv ) == 1 );
      const std::vector<int> *List = ELBDM_PotSync_GetPatchList( lv );
      const int NList = ( OnGPU ) ? 0 : ( List == NULL ) ? amr->num[lv] : (int)List->size();

      Free( lv, Sg );

      Table [lv][Sg] = Pool_Share( Table[lv][SgOld] );
      PhiTab[lv][Sg] = Pool_New( amr->num[lv] );

#     pragma omp parallel for schedule( static )
      for (int n=0; n<NList; n++)
      {
         const int PID = ( List == NULL ) ? n : (*List)[n];

         if ( amr->patch[Sg][lv][PID]->pot == NULL )  continue;

         real       *Pot = amr->patch[Sg][lv][PID]->pot[0][0];
         real       *Phi = PhiTab[lv][Sg][PID][0][0];
         const real *Psi = Table [lv][Sg][PID][0][0];

         for (int t=0; t<CUBE(PS1); t++)
         {
            Phi[t]  = Pot[t];
            Pot[t] -= (real)C*Psi[t];
         }
      }

      BufferIsPhi[lv][Sg] = false;
      Coeff      [lv][Sg] = C;
      Epoch   [0][lv][Sg] = ++ EpochNow;
      Epoch   [1][lv][Sg] = Epoch[1][lv][SgOld];
      RealEpoch[0][lv][Sg] = EpochNow;
      RealEpoch[1][lv][Sg] = RealEpoch[1][lv][SgOld];
      HostLost [1][lv][Sg] = HostLost [1][lv][SgOld];
      HostLost [0][lv][Sg] = ( HostLost[0][lv][SgOld]  ||  ELBDM_GhostBlock_SkipHost( lv )  ||  OnGPU );

      ELBDM_GhostBlock_RecordPot( lv, 1, EpochNow, ( List == NULL || OnGPU ) ? NULL : ELBDM_PotSync_GetEstimated( lv ) );

      Pool_Delete( OldPsi );

      return;
   }


// 2. base level: store Phi in PhiTab[]
//    buffer patches: ELBDM_KickCorr_UpdateBuffer() relies on both Phi and pot[], which may only be exchanged partially
#  pragma omp parallel for schedule( static ) if( lv == 0  ||  amr->num[lv]-NReal > 256 )
   for (int PID=( (lv==0)?0:NReal ); PID<amr->num[lv]; PID++)
   {
      if ( amr->patch[Sg][lv][PID]->pot == NULL )  continue;

      if ( lv == 0 )    memcpy( PhiTab[lv][Sg][PID], amr->patch[Sg][lv][PID]->pot, CUBE(PS1)*sizeof(real) );
      else              memcpy( amr->patch[Sg][lv][PID]->pot, PhiTab[lv][Sg][PID], CUBE(PS1)*sizeof(real) );
   }

   BufferIsPhi[lv][Sg]  = true;
   Epoch    [0][lv][Sg] = ++ EpochNow;
   RealEpoch[0][lv][Sg] = EpochNow;
   HostLost [0][lv][Sg] = ELBDM_GhostBlock_SkipHost( lv );

   ELBDM_GhostBlock_RecordPot( lv, 1, EpochNow );


   if ( OldValid  &&  HasOld  &&  OldTime < PsiTime[lv][SgOld] )
   {
      const real W         = (real)(  ( TimeNew - PsiTime[lv][SgOld] ) / ( PsiTime[lv][SgOld] - OldTime )  );
      const char *HostNeed = ELBDM_GhostBlock_HostNeed( lv, 0 );   // NULL --> all patches must be stored on CPU
      const bool SkipHost  = ( HostNeed != NULL );
      const bool InputLost = ( OldLost  ||  HostLost[1][lv][SgOld] );

//    also extrapolate on GPU so that Psi does not have to be sent in the next step
      RealEpoch[1][lv][Sg] = ++ EpochNow;

      const bool OnGPU     = ELBDM_GhostBlock_Extrapolate( lv, RealEpoch[1][lv][SgOld], OldEpoch, W, RealEpoch[1][lv][Sg],
                                                           ( InputLost && !SkipHost ) ? Table[lv][Sg][0][0][0] : NULL );

      if ( InputLost  &&  !OnGPU )
         Aux_Error( ERROR_INFO, "correction of the kick on GPU has been lost (lv %d) !!\n", lv );

      HostLost[1][lv][Sg]  = ( SkipHost  &&  OnGPU );

//    only the patches stored on CPU if possible
      const std::vector<int> *List = ( HostLost[1][lv][Sg] ) ? ELBDM_GhostBlock_HostList( lv, 0 ) : NULL;
      const int N                  = ( List == NULL ) ? amr->num[lv] : (int)List->size();

#     pragma omp parallel for schedule( static ) if( N > 64 )
      for (int n=0; n<N; n++)
      {
         const int PID = ( List == NULL ) ? n : (*List)[n];

         if ( amr->patch[Sg][lv][PID]->pot == NULL )  continue;

         const bool Need = ( PID >= NReal  ||  !SkipHost  ||  HostNeed[PID] );

         if ( !Need  &&  HostLost[1][lv][Sg] )  continue;

         real       *Pot  = amr->patch[Sg][lv][PID]->pot[0][0];
         const real *Phi  = PhiTab[lv][Sg  ][PID][0][0];
         real       *Psi  = Table[lv][Sg   ][PID][0][0];
         const real *Psi1 = Table[lv][SgOld][PID][0][0];
         const real *Psi0 = OldPsi[PID][0][0];

//       SkipHost: the required patches are always stored on CPU
         if ( PID >= NReal  ||  !InputLost  ||  ( SkipHost && Need ) )
         for (int t=0; t<CUBE(PS1); t++)  Psi[t] = Psi1[t] + W*( Psi1[t] - Psi0[t] );

         if ( Need )
         for (int t=0; t<CUBE(PS1); t++)  Pot[t] = Phi[t] - (real)C*Psi[t];
      }

      ELBDM_GhostBlock_KeepPsi( lv, RealEpoch[1][lv][Sg], RealEpoch[1][lv][SgOld] );

      Pool_Delete( OldPsi );

      BufferIsPhi[lv][Sg] = false;
      Coeff      [lv][Sg] = C;
      Epoch   [1][lv][Sg] = ++ EpochNow;
      ELBDM_KickCorr_BufferReady = true;

      return;
   }

// keep the older solution if the previous potential was extrapolated
   if ( HasOld  &&  !Solved[lv][SgOld] )
   {
      Hist     [lv] = OldPsi;
      HistTime [lv] = OldTime;
      HistEpoch[lv] = OldEpoch;
      HistLost [lv] = OldLost;
      HistValid[lv] = true;
   }
   else
      Pool_Delete( OldPsi );


// 3. Psi
   real *Grad2_Lv0 = NULL;

   if ( lv == 0 )
   {
      const int  N         = PS1 + 4;
      const int  FluSg     = (  Mis_CompareRealValue( TimeNew, amr->FluSgTime[lv][ amr->FluSg[lv] ], NULL, false )  )
                             ? amr->FluSg[lv] : 1-amr->FluSg[lv];
      real      *Dens      = new real [ (long)MAX( NReal, 1 )*CUBE(PS1) ];
      real      *Src       = new real [ (long)MAX( NReal, 1 )*CUBE(PS1) ];

      Grad2_Lv0 = new real [ (long)MAX( NReal, 1 )*CUBE(PS1) ];

      Buf_GetBufferData( lv, FluSg, NULL_INT, NULL_INT, DATA_GENERAL, _DENS, _NONE, Rho_ParaBuf, USELB_YES );

#     pragma omp parallel
      {
         real *Phi   = new real [ CUBE(N) ];
         real *Rho   = new real [ CUBE(N) ];
         real *Grad2 = new real [ CUBE(N) ];
         real *Div   = new real [ CUBE(N) ];

#        pragma omp for schedule( runtime )
         for (int PID=0; PID<NReal; PID++)
         {
            Gather( lv, PID, FluSg, Sg, 2, Phi, Rho, false, NULL );

            Differentiate( Phi, Rho, Grad2, Div, N, 2, amr->dh[lv] );

            for (int k=0, t=0; k<PS1; k++)
            for (int j=0;      j<PS1; j++)
            for (int i=0;      i<PS1; i++, t++)
            {
               const int n = ( (k+2)*N + j+2 )*N + i+2;

               Src      [ (long)PID*CUBE(PS1) + t ] = Div  [n];
               Grad2_Lv0[ (long)PID*CUBE(PS1) + t ] = Grad2[n];
            }
         }

         delete [] Phi;
         delete [] Rho;
         delete [] Grad2;
         delete [] Div;
      } // OpenMP parallel region

//    use the source term as the density temporarily (the mean density has no effect with the periodic BC)
#     pragma omp parallel for schedule( static )
      for (int PID=0; PID<NReal; PID++)
      {
         real *Fluid = amr->patch[FluSg][lv][PID]->fluid[DENS][0][0];

         memcpy( Dens + (long)PID*CUBE(PS1), Fluid,                       CUBE(PS1)*sizeof(real) );
         memcpy( Fluid,                      Src  + (long)PID*CUBE(PS1),  CUBE(PS1)*sizeof(real) );
      }

      CPU_PoissonSolver_FFT( Poi_Coeff, Sg, TimeNew );

#     pragma omp parallel for schedule( static )
      for (int PID=0; PID<NReal; PID++)
         memcpy( amr->patch[FluSg][lv][PID]->fluid[DENS][0][0], Dens + (long)PID*CUBE(PS1), CUBE(PS1)*sizeof(real) );

      delete [] Dens;
      delete [] Src;
   } // if ( lv == 0 )

   else
   {
      amr->PotSg[lv] = SgOld;

//    store the results in Table[] directly
      Redirect( lv, Sg, Table[lv][Sg] );

      ELBDM_GhostBlock_RecordPot( lv, 2, 0 );
      ELBDM_GhostBlock_KeepPsi( lv, RealEpoch[1][lv][SgOld], ( HistValid[lv] ) ? HistEpoch[lv] : 0 );

      ELBDM_KickCorr_Mode = 2;
      Poi_MatrixSolver( lv, TimeNew, Sg, Poi_Coeff );
      ELBDM_KickCorr_Mode = 0;

      Restore( lv, Sg );
   } // if ( lv == 0 ) ... else ...


// 4. corrected potential
   const std::vector<int> *List = ELBDM_GhostBlock_HostList( lv, 0 );
   const int N                  = ( List == NULL ) ? NReal : (int)List->size() - ( amr->num[lv] - NReal );   // no buffer patches

#  pragma omp parallel for schedule( static ) if( N > 64 )
   for (int n=0; n<N; n++)
   {
      const int PID = ( List == NULL ) ? n : (*List)[n];

      real *Pot = amr->patch[Sg][lv][PID]->pot[0][0];
      real *Tab = Table[lv][Sg][PID][0][0];
      const real *P = PhiTab[lv][Sg][PID][0][0];

      if ( lv == 0 )
      for (int t=0; t<CUBE(PS1); t++)  Tab[t] = Pot[t] + Grad2_Lv0[ (long)PID*CUBE(PS1) + t ];

      for (int t=0; t<CUBE(PS1); t++)  Pot[t] = P[t] - (real)C*Tab[t];
   }

   Coeff  [lv][Sg] = C;
   PsiTime[lv][Sg] = TimeNew;
   Solved [lv][Sg] = true;

   RealEpoch[1][lv][Sg] = ++ EpochNow;
   HostLost [1][lv][Sg] = ELBDM_GhostBlock_SkipHost( lv );

   ELBDM_GhostBlock_RecordPot( lv, 2, EpochNow );
   ELBDM_GhostBlock_KeepPsi( lv, RealEpoch[1][lv][Sg], ( HistValid[lv] ) ? HistEpoch[lv] : RealEpoch[1][lv][SgOld] );

   delete [] Grad2_Lv0;


   if ( lv == 0 )
   {
      Buf_GetBufferData( lv, NULL_INT, NULL_INT, Sg, POT_FOR_POISSON, _POTE, _NONE, Pot_ParaBuf, USELB_YES );

      ELBDM_KickCorr_UpdateBuffer( lv, Sg );
   }

} // FUNCTION : ELBDM_KickCorr_Solve




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_Refine_Begin
// Description :  Backup Psi on level FaLv+1 before refining level FaLv
//-------------------------------------------------------------------------------------------------------
void ELBDM_KickCorr_Refine_Begin( const int FaLv )
{

   if ( !OPT__ELBDM_KICK_CORR  ||  !OPT__SELF_GRAVITY )  return;

   const int SonLv = FaLv + 1;
   const int Sg    = amr->PotSg[SonLv];

   if ( Table[SonLv][Sg] == NULL )  return;

   Store[SonLv].N    = amr->NPatchComma[SonLv][1];
   Store[SonLv].Data = Table[SonLv][Sg];
   Table[SonLv][Sg]  = NULL;

   ELBDM_KickCorr_ResetPhi( SonLv, Sg );

   SetKey( SonLv );

} // FUNCTION : ELBDM_KickCorr_Refine_Begin




// Phi and Psi of the real patches are only stored on GPU and have not been changed
static void KeepEpoch( const int lv, const int Sg, const bool OnGPU, const long Version[2] )
{

   PhiOnGPU[lv] = OnGPU;

   if ( !OnGPU )
   {
      RealEpoch[0][lv][Sg] = 0;
      HostLost [0][lv][Sg] = false;
      HostLost [1][lv][Sg] = false;

      return;
   }

   for (int m=0; m<2; m++)
   {
      RealEpoch[m][lv][Sg] = Version[m];
      HostLost [m][lv][Sg] = true;
   }

} // FUNCTION : KeepEpoch



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_Refine_End
// Description :  Set Psi of all patches on levels FaLv and FaLv+1 after refining level FaLv
//
// Note        :  1. Existing patches: copy the data stored by ELBDM_KickCorr_Refine_Begin()
//                   New patches     : interpolate Psi, and replace the time-step of the parent level in pot[] by that of this level
//                2. Must be invoked right after Refine() and before exchanging the potential on level FaLv+1
//-------------------------------------------------------------------------------------------------------
void ELBDM_KickCorr_Refine_End( const int FaLv )
{

   if ( !OPT__ELBDM_KICK_CORR  ||  !OPT__SELF_GRAVITY )  return;

   const int SonLv = FaLv + 1;
   const int FaSg  = amr->PotSg[FaLv];
   const int Sg    = amr->PotSg[SonLv];

// most data may only be stored on GPU --> do not change their versions
   const long FaEpoch [2] = { RealEpoch[0][FaLv ][FaSg], RealEpoch[1][FaLv ][FaSg] };
   const long SonEpoch[2] = { RealEpoch[0][SonLv][Sg  ], RealEpoch[1][SonLv][Sg  ] };

   ELBDM_GhostBlock_RegridMap( SonLv );

// parent level: the list of buffer patches may have changed
   Free( FaLv, 1-FaSg );
   ELBDM_KickCorr_ResetPhi( FaLv, FaSg );

   if ( Table[FaLv][FaSg] != NULL )
   {
      if ( Pool_Size( Table[FaLv][FaSg] ) < amr->num[FaLv] )
      {
         const double FaCoeff                 = Coeff[FaLv][FaSg];
         real       (*FaOld)[PS1][PS1][PS1]   = Table[FaLv][FaSg];
         const char  *Valid                   = ELBDM_GhostBlock_RegridValid( FaLv );

         Table[FaLv][FaSg] = NULL;
         Allocate( FaLv, FaSg );
         Coeff[FaLv][FaSg] = FaCoeff;

#        pragma omp parallel for schedule( static )
         for (int PID=0; PID<amr->NPatchComma[FaLv][1]; PID++)
            if ( Valid == NULL  ||  Valid[PID] )
               memcpy( Table[FaLv][FaSg][PID], FaOld[PID], CUBE(PS1)*sizeof(real) );

         Pool_Delete( FaOld );
      }

      const bool OnGPU = ELBDM_GhostBlock_RegridUpdate( FaLv );

      ExchangeTable( FaLv, FaSg );

      KeepEpoch( FaLv, FaSg, OnGPU, FaEpoch );
   }


// son level
   const double SonCoeff = ( Store[SonLv].Data == NULL ) ? 0.0 : Coeff[SonLv][Sg];

   Free( SonLv, 1-Sg );
   Free( SonLv, Sg   );

   if ( Table[FaLv][FaSg] != NULL  &&  NPatchTotal[SonLv] > 0 )
   {
      Allocate( SonLv, Sg );
      Coeff[SonLv][Sg] = SonCoeff;

      const real  dC     = (real)( Coeff[FaLv][FaSg] - SonCoeff );
      const bool  Active = ELBDM_GhostBlock_RegridActive( SonLv );
      const char *Valid  = ELBDM_GhostBlock_RegridValid ( SonLv );

      ELBDM_KickCorr_Mode = 2;

#     pragma omp parallel for schedule( dynamic, 32 )
      for (int PID=0; PID<amr->NPatchComma[SonLv][1]; PID++)
      {
         if ( Valid != NULL  &&  !Valid[PID] )  continue;

         const real (*Data)[PS1][PS1] = NULL;

         if ( Active )
         {
            const int OldPID = ELBDM_GhostBlock_RegridOldPID( PID );
            if ( OldPID >= 0 )   Data = Store[SonLv].Data[OldPID];
         }
         else
            Data = Find( SonLv, PID );

         if ( Data != NULL )
            memcpy( Table[SonLv][Sg][PID], Data, CUBE(PS1)*sizeof(real) );

         else
         {
            real  Crs[ CUBE( PS1/2+2 ) ];
            real *Psi = Table[SonLv][Sg][PID][0][0];
            real *Pot = amr->patch[Sg][SonLv][PID]->pot[0][0];

            GatherFather( FaLv, amr->patch[0][SonLv][PID]->father, Octant( PID ), 1, -1.0, 1, Crs );

            Interpolate3D( Crs, PS1/2+2, Psi, PS1, 2 );

            for (int t=0; t<CUBE(PS1); t++)  Pot[t] += dC*Psi[t];
         }
      }

      ELBDM_KickCorr_Mode = 0;

//    the versions are required for finding the data on GPU
      RealEpoch[0][SonLv][Sg] = SonEpoch[0];
      RealEpoch[1][SonLv][Sg] = SonEpoch[1];

      const bool OnGPU = ELBDM_GhostBlock_RegridUpdate( SonLv );

      ExchangeTable( SonLv, Sg );

      KeepEpoch( SonLv, Sg, OnGPU, SonEpoch );
   }

   else if ( ELBDM_GhostBlock_RegridActive( SonLv ) )    ELBDM_GhostBlock_RegridUpdate( SonLv );

   FreeStore( SonLv );

} // FUNCTION : ELBDM_KickCorr_Refine_End




#ifdef LOAD_BALANCE
//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_Redistribute
// Description :  Send Psi of the real patches to other MPI processes when redistributing patches
//
// Note        :  1. Invoked by LB_RedistributeRealPatch(), which must also call ELBDM_KickCorr_RecordPosition() after allocating the
//                   new real patches
//                2. Invoke ELBDM_KickCorr_Rebuild() after completing LB_Init_LoadBalance()
//
// Parameter   :  SendBuf : Data allocated by ELBDM_KickCorr_PrepareRedistribute(); will be freed here
//                NRecv   : Number of received patches
//                Others  : Arguments of MPI_Alltoallv_GAMER()
//-------------------------------------------------------------------------------------------------------
void ELBDM_KickCorr_Redistribute( const int lv, real *SendBuf, long *Send_NCount, long *Send_NDisp, long *Recv_NCount, long *Recv_NDisp,
                                  const int NRecv )
{

   if ( SendBuf == NULL )  return;

   Store_t &S = Store[lv];

   S.N    = NRecv;
   S.Data = Pool_New( S.N );

   MPI_Alltoallv_GAMER( SendBuf,         Send_NCount, Send_NDisp, MPI_GAMER_REAL,
                        S.Data[0][0][0], Recv_NCount, Recv_NDisp, MPI_GAMER_REAL, MPI_COMM_WORLD );

   delete [] SendBuf;

} // FUNCTION : ELBDM_KickCorr_Redistribute



// record the positions of the received patches; must be invoked after allocating them in the same order as the received data
void ELBDM_KickCorr_RecordPosition( const int lv )
{

   if ( Store[lv].Data != NULL )    SetKey( lv );

} // FUNCTION : ELBDM_KickCorr_RecordPosition



// return NULL if Psi is not available
real* ELBDM_KickCorr_PrepareRedistribute( const int lv )
{

   if ( !OPT__ELBDM_KICK_CORR  ||  Table[lv][ amr->PotSg[lv] ] == NULL )   return NULL;

   return new real [ (long)MAX( amr->NPatchComma[lv][1], 1 )*CUBE(PS1) ];

} // FUNCTION : ELBDM_KickCorr_PrepareRedistribute



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_GetTable
// Description :  Return Psi of the target real patch at the current time
//-------------------------------------------------------------------------------------------------------
const real* ELBDM_KickCorr_GetTable( const int lv, const int PID )
{

   return Table[lv][ amr->PotSg[lv] ][PID][0][0];

} // FUNCTION : ELBDM_KickCorr_GetTable



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickCorr_Rebuild
// Description :  Set Psi of all patches after redistributing them
//-------------------------------------------------------------------------------------------------------
void ELBDM_KickCorr_Rebuild()
{

   if ( !OPT__ELBDM_KICK_CORR  ||  !OPT__SELF_GRAVITY )  return;

   for (int lv=0; lv<NLEVEL; lv++)
   {
      const int    Sg = amr->PotSg[lv];
      const double C  = Coeff[lv][Sg];

      Free( lv, 1-Sg );
      Free( lv, Sg   );

      if ( Store[lv].Data == NULL )    continue;

      Allocate( lv, Sg );
      Coeff[lv][Sg] = C;

#     pragma omp parallel for schedule( static )
      for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)
      {
         const real (*Data)[PS1][PS1] = Find( lv, PID );

         if ( Data == NULL )  Aux_Error( ERROR_INFO, "cannot find lv %d, PID %d !!\n", lv, PID );

         memcpy( Table[lv][Sg][PID], Data, CUBE(PS1)*sizeof(real) );
      }

      FreeStore( lv );

      ExchangeTable( lv, Sg );
   }

} // FUNCTION : ELBDM_KickCorr_Rebuild
#endif // #ifdef LOAD_BALANCE



#endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )
