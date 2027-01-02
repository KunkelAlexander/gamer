#include "CUAPI.h"
#include "CUFLU.h"
#include "CUPOT.h"
#include <set>

#if ( defined GPU  &&  MODEL == ELBDM  &&  defined GRAVITY  &&  FLU_GHOST_SIZE == PS1 )


// data layout: see CUFLU_ELBDM_GhostBlock.cu
__global__ void CUFLU_ELBDM_GhostBlock_InterpolatePsi( real g_Blk[][3][ CUBE(PS1) ], real g_Dens[][ CUBE(PS1) ],
                                                       const real g_CrsPsi[][2][2][GB_PACKED_SIZE], const real g_CrsPot[][2][ CUBE(PS1) ],
                                                       const int g_Nbr[][27], const int g_CF[][2], const GB_Matrix_t Matrix,
                                                       const GB_Hermite_t Hermite, const int Block0, const int IntTime );
__global__ void CUFLU_ELBDM_GhostBlock_InterpolateFluid( real g_Blk[][3][ CUBE(PS1) ], real g_Dens[][ CUBE(PS1) ], int g_Bad[],
                                                         const real g_CrsFlu[][2][2][ CUBE(PS1) ], const int g_Nbr[][27],
                                                         const int g_CF[][2], const GB_Matrix_t Matrix, const int Block0,
                                                         const real WO, const real WN, const bool Wave );
__global__ void CUFLU_ELBDM_GhostBlock_CombinePot( real g_CrsPot[][2][ CUBE(PS1) ], const real g_Phi0[][GB_PACKED_SIZE],
                                                   const real g_Phi1[][GB_PACKED_SIZE], const real g_Corr0[][GB_PACKED_SIZE],
                                                   const real g_Corr1[][GB_PACKED_SIZE], const real C0, const real C1 );
__global__ void CUFLU_ELBDM_GhostBlock_LoadBlock( real g_Blk[][3][ CUBE(PS1) ], const real g_WavePsi[][2][ CUBE(PS1) ],
                                                  const real g_Phi[][GB_PACKED_SIZE], const real g_Corr[][GB_PACKED_SIZE], const int NReal,
                                                  const real EtaDt, const real COld, const real CNew, const bool Dens );
__global__ void CUFLU_ELBDM_GhostBlock_Gather( real g_Out[], const real g_In[], const int g_List[],
                                               const int Offset_Out, const int Stride_Out, const int Offset_In, const int Stride_In,
                                               const int NField, const int Size, const int Mode );
__global__ void CUFLU_ELBDM_GhostBlock_GatherPsi( real g_Out[], const real g_Psi[][2][ CUBE(PS1) ],
                                                  const real g_Phi[][GB_PACKED_SIZE], const real g_Corr[][GB_PACKED_SIZE], const int g_List[],
                                                  const int Offset, const int Stride, const real EtaDt, const real C, const bool Pack );
__global__ void CUFLU_ELBDM_GhostBlock_GatherDens( real g_Out[][2][GB_PACKED_SIZE], const real g_Blk[][3][ CUBE(PS1) ], const int g_List[] );
__global__ void CUFLU_ELBDM_GhostBlock_CombineDens( real g_Out[][ CUBE(PS1) ], const real g_In[][2][GB_PACKED_SIZE], const real WO, const real WN );
__global__ void CUFLU_ELBDM_GhostBlock_Move( real g_Data[], const int g_List[][2], const int NField, const int Size );
__global__ void CUFLU_ELBDM_GhostBlock_Scatter( real g_Out[], const real g_In[], const int g_List[],
                                                const int Offset, const int Stride, const int NField, const int Size );
__global__ void CUFLU_ELBDM_GhostBlock_CoveredDens( real g_Dens[][ CUBE(PS1) ], const real g_Psi[][2][ CUBE(PS1) ], const int g_List[] );
__global__ void CUFLU_ELBDM_GhostBlock_ScalePsi( double g_Mass[][2], real g_Psi[][2][ CUBE(PS1) ], const int g_List[], const double Rescale );
__global__ void CUFLU_ELBDM_GhostBlock_MidStore( real g_Out[], const real g_Blk[][3][ CUBE(PS1) ], const real EtaDt, const bool Fluid );
__global__ void CUFLU_ELBDM_GhostBlock_MidWave( real g_Dens[][ CUBE(PS1) ], real g_Crs[][2][2][GB_PACKED_SIZE],
                                                const real g_Old[][2][GB_PACKED_SIZE], const real g_New[][2][ CUBE(PS1) ],
                                                const real g_Phi[][GB_PACKED_SIZE], const real g_Corr[][GB_PACKED_SIZE], const int g_List[][8],
                                                const real H0, const real H1, const real DK0, const real DK1, const real Weight,
                                                const real EtaDt, const real C );
__global__ void CUFLU_ELBDM_GhostBlock_MidFluid( real g_Dens[][ CUBE(PS1) ], real g_Crs[][2][2][ CUBE(PS1) ],
                                                 const real g_Old[][2][ CUBE(PS1) ], const real g_New[][2][ CUBE(PS1) ],
                                                 const real g_Phi[][GB_PACKED_SIZE], const real g_Corr[][GB_PACKED_SIZE], const int g_List[][8],
                                                 const real Weight, const bool Psi, const real EtaDt, const real C );
__global__ void CUFLU_ELBDM_GhostBlock_MidRestrict( real g_Dens[][ CUBE(PS1) ], const real g_Son[][ CUBE(PS1) ], const real g_SonPsi[][2][ CUBE(PS1) ],
                                                    const int g_List[][17] );
__global__ void CUFLU_ELBDM_GhostBlock_Average( real g_Out[][2][ CUBE(PS1/2) ], const real g_Blk[][3][ CUBE(PS1) ],
                                                const real g_Dens[][ CUBE(PS1) ], const real g_Psi[][2][ CUBE(PS1) ],
                                                const int g_List[] );
__global__ void CUFLU_ELBDM_GhostBlock_PsiToDens( real g_Dens[][ CUBE(PS1) ], const real g_Psi[][2][ CUBE(PS1) ] );
__global__ void CUFLU_ELBDM_GhostBlock_UpdateFar( real g_Phi[][GB_PACKED_SIZE], const real g_New[], const real g_Old[][GB_PACKED_SIZE],
                                                  const int g_List[][10] );
__global__ void CUFLU_ELBDM_GhostBlock_Extrapolate( real g_New[][GB_PACKED_SIZE], const real g_1[][GB_PACKED_SIZE], const real g_0[][GB_PACKED_SIZE],
                                                    const real Weight );
struct GB_Tap_t {  double W[9];  };
__global__ void CUFLU_ELBDM_GhostBlock_WaveError( float g_Out[][28], const real g_Blk[][3][ CUBE(PS1) ], const int g_Table[][64],
                                                  const int g_LocalPos[], const GB_Tap_t Tap, const int NTap, const int Buffer );
__global__ void CUFLU_ELBDM_GhostBlock_MaxPot( real g_Max[], const real g_Phi[][GB_PACKED_SIZE], const real g_Corr[][GB_PACKED_SIZE],
                                               const int g_Mask[], const real Coeff );
__global__ void CUFLU_ELBDM_GhostBlock_InterpolateDens( real g_Dens[][ CUBE(PS1) ], const real g_Crs[][ CUBE(PS1) ], const int g_Nbr[][27],
                                                        const int g_CF[][2], const int Block0, const real MonoCoeff );
__global__ void CUFLU_ELBDM_GhostBlock_StorePot( real g_Pot[][GB_PACKED_SIZE], const real g_NewPot[][ CUBE(PS1) ], const int g_Group[] );
__global__ void CUFLU_ELBDM_GhostBlock_Restrict( real g_Out[][3][ CUBE(PS1) ], const real g_Blk[][3][ CUBE(PS1) ],
                                                 const int g_Table[][64], const int NPatch, const bool UseDens, const bool FaWave );
__global__ void CUFLU_ELBDM_GhostBlock_InterpolatePot( real g_Blk[][3][ CUBE(PS1) ], const real g_CrsPot[][2][ CUBE(PS1) ],
                                                       const int g_Nbr[][27], const int g_CF[][2], const int Block0,
                                                       const real WO, const real WN, const bool Quad );

#if ( RHO_NXT == 16 )
__global__ void CUPOT_ELBDM_GhostBlock_Source( real g_Rho[][ CUBE(RHO_NXT) ], const int g_Group[], const int g_LocalPos[],
                                               const int g_Table[][64], const real g_OldPot[][ CUBE(PS1) ], const int OldStride,
                                               const int OldOffset, const real g_Dens[][ CUBE(PS1) ],
                                               const real g_CrsPot[][2][ CUBE(PS1) ], const int g_Nbr[][27], const int NPatch,
                                               const real WO0, const real WN0, const real WO1, const real WN1,
                                               const real RhoSubtract, const real Const );
__global__ void CUPOT_ELBDM_GhostBlock_Solve( real g_PotOut[][ CUBE(PS1) ], const int g_Group[], const int g_LocalPos[],
                                               const int g_Table[][64], const real g_OldPot[][ CUBE(PS1) ], const int OldStride,
                                               const int OldOffset, const real g_Dens[][ CUBE(PS1) ],
                                               const real g_CrsPot[][2][ CUBE(PS1) ], const int g_Nbr[][27], const int NPatch,
                                               const real WO0, const real WN0, const real WO1, const real WN1,
                                               const real RhoSubtract, const real Const );
#endif
__global__ void CUPOT_ELBDM_GhostBlock_KickSource( real g_Src[][ CUBE(PS1) ], const int g_List[], const real g_Pot[][ CUBE(PS1) ],
                                                   const real g_Dens[][ CUBE(PS1) ], const real g_CrsPot[][2][ CUBE(PS1) ],
                                                   const real g_CrsDens[][ CUBE(PS1) ], const int g_BlkNbr[][27], const int g_Nbr[][27],
                                                   const int g_CF[][2], const int g_LocalPos[], const int NPatch, const real WO,
                                                   const real WN, const real AveDens, const real _12dh, const real CDiv,
                                                   const real CLap );

void CUAPI_Synchronize();
bool ELBDM_EnvSwitch( const char *Name, const bool Default );

extern cudaStream_t *Stream;

extern int  GhostBlock_NPatch;
extern bool GhostBlock_OldPot;
extern real GhostBlock_PotPara[5];


// host (pinned) and device arrays, whose sizes depend on the number of patches and increase if necessary
struct GB_Array_t
{
   void  *h, *d;
   size_t Size, Used;     // allocated and required size in bytes
   size_t HostSize;       // size of the host array
};

// arrays that only depend on the distribution of patches are stored separately for each level (OPT__GHOST_BLOCK = 3)
#define GB_NLVARRAY  24

static GB_Array_t GB_Memory[ GB_NARRAY + GB_NLVARRAY*NLEVEL ] = { };
static int        GB_Level = -1;     // -1 --> do not distinguish between different levels

void CUAPI_GhostBlock_Gather( const int N, const int ID_List, const int ID_Out, const int lv_Out, const int Offset_Out, const int Stride_Out,
                              const int ID_In, const int lv_In, const int Offset_In, const int Stride_In, const int NField );

//-------------------------------------------------------------------------------------------------------
// Function    :  GB_Select
// Description :  Return the target array; arrays with the tables of the grid exist once per level
//-------------------------------------------------------------------------------------------------------
static GB_Array_t &GB_Select( const int ID )
{

   if ( GB_Level >= 0 )
   switch ( ID )
   {
      case GB_TABLE   : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 0 ];
      case GB_NBR     : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 1 ];
      case GB_CF      : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 2 ];
      case GB_BLKNBR  : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 3 ];
      case GB_BLKLIST : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 4 ];
      case GB_WAVEDENS: return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 5 ];
      case GB_WAVEPSI : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 10 ];
      case GB_MIDPSI  : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 18 ];
      case GB_MIDLIST : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 19 ];
      case GB_MIDDENS : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 21 ];
      case GB_FARPHI  : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 22 ];
      case GB_MAXMASK : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 23 ];
      case GB_BUFPID  : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 20 ];
      case GB_CRSWAVE :
      case GB_CRSPSI  : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 15 ];
      case GB_SLOTPID : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 16 ];
      case GB_DEVDENS : return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 17 ];
      case GB_LVPHI    :
      case GB_LVCORR   :
      case GB_LVCORR +1:
      case GB_LVCORR +2: return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 11 + ID-GB_LVPHI ];
      case GB_CRSPHI   :
      case GB_CRSPHI +1:
      case GB_CRSCORR  :
      case GB_CRSCORR+1: return GB_Memory[ GB_NARRAY + GB_NLVARRAY*GB_Level + 6 + ID-GB_CRSPHI ];
   }

   return GB_Memory[ID];

} // FUNCTION : GB_Select

void CUAPI_GhostBlock_SetLevel( const int lv )  {  GB_Level = lv;  }



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_ShareWork / SetWork / UseWork
// Description :  Share the memory of GB_BLK with GB_DENS, GB_OLDPOT, GB_NEWPOT, and GB_KICKSRC
//
// Note        :  1. GB_BLK (three fields) is only used by the wave/fluid solvers, the restriction, and the refinement flags; the other
//                   four arrays (one field each) are only used by the Poisson solver
//                   --> Their data never have to exist at the same time with OPT__ELBDM_KICK_CORR. Otherwise the Poisson solver also
//                       reads the potential in GB_BLK
//                2. Three slots are sufficient for the Poisson solver:
//                      slot                     0           1           2
//                      first  equation (Phi)    GB_DENS     GB_OLDPOT   GB_NEWPOT
//                      second equation (Psi)    GB_OLDPOT   GB_KICKSRC  GB_NEWPOT
//                   --> CUAPI_GhostBlock_KickSource() switches from the first to the second equation: it computes GB_KICKSRC from
//                       GB_DENS and GB_NEWPOT. Writing GB_DENS switches back
//                3. ShareWork() : whether to share the memory (environment variable GAMER_SHARE_WORK=0 disables it)
//                   SetWork()   : update the pointers after allocating GB_WORK or switching between the two equations
//                   UseWork()   : terminate the program if the data to be read have been overwritten
//                4. The sizes of these five arrays are always zero in GB_Memory[]
//-------------------------------------------------------------------------------------------------------
#define GB_NWORK  5
static const int GB_WorkID[GB_NWORK] = { GB_BLK, GB_DENS, GB_OLDPOT, GB_NEWPOT, GB_KICKSRC };
static size_t    GB_WorkSlot    = 0;                    // size of each slot in bytes
static int       GB_WorkUser[3] = { -1, -1, -1 };       // array stored in each slot
static bool      GB_WorkSecond  = false;                // second equation

bool CUAPI_GhostBlock_ShareWork()
{

   static const bool Enabled = ELBDM_EnvSwitch( "GAMER_SHARE_WORK", true );

   return ( Enabled  &&  OPT__GHOST_BLOCK >= 3  &&  OPT__ELBDM_KICK_CORR );

} // FUNCTION : CUAPI_GhostBlock_ShareWork

static bool IsWork( const int ID )
{

   return (  ( ID == GB_BLK || ID == GB_DENS || ID == GB_OLDPOT || ID == GB_NEWPOT || ID == GB_KICKSRC )  &&
             CUAPI_GhostBlock_ShareWork()  );

} // FUNCTION : IsWork

// first slot of an array
static int WorkSlot( const int ID )
{

   return ( ID == GB_NEWPOT ) ? 2 : ( ID == GB_KICKSRC || ( ID == GB_OLDPOT && !GB_WorkSecond ) ) ? 1 : 0;

} // FUNCTION : WorkSlot

static void SetWork()
{

   if ( !CUAPI_GhostBlock_ShareWork() )   return;

   char *d = (char*)GB_Memory[GB_WORK].d;

   for (int t=0; t<GB_NWORK; t++)
      GB_Memory[ GB_WorkID[t] ].d = ( d == NULL ) ? NULL : d + WorkSlot( GB_WorkID[t] )*GB_WorkSlot;

} // FUNCTION : SetWork

static void UseWork( const int ID, const bool Write )
{

   if ( !IsWork( ID ) )    return;

   if ( ID == GB_DENS  &&  Write  &&  GB_WorkSecond )
   {
      GB_WorkSecond = false;
      SetWork();
   }

   const int Begin = WorkSlot( ID );
   const int End   = ( ID == GB_BLK ) ? 3 : Begin + 1;

   for (int t=Begin; t<End; t++)
   {
      if      ( Write )                 GB_WorkUser[t] = ID;
      else if ( GB_WorkUser[t] != ID )  Aux_Error( ERROR_INFO, "data of array %d on GPU have been overwritten !!\n", ID );
   }

} // FUNCTION : UseWork

// indices of the patch groups in the current batch [ double buffering ]
static int *h_GB_Group[2][2] = { { NULL, NULL }, { NULL, NULL } };   // [0/1: fluid/Poisson solver][ArrayID]
int        *d_GB_Group[2]    = { NULL, NULL };




bool GhostBlock_KeepCache = false;   // some of the data are only stored on GPU
bool GhostBlock_BlkWave   = true;    // GB_BLK stores the wave function/density and phase on wave/fluid levels



//-------------------------------------------------------------------------------------------------------
// Function    :  FreeCache / CUAPI_GhostBlock_CacheVersion
// Description :  Free all device arrays that only avoid transferring the same data again
//
// Note        :  CUAPI_GhostBlock_CacheVersion() returns the number of times these data have been lost
//-------------------------------------------------------------------------------------------------------
static int CacheVersion = 0;

static void FreeCache()
{

   const int Level_Backup = GB_Level;
   const int IDList[10]   = { GB_WAVEDENS, GB_WAVEPSI, GB_CRSPHI, GB_CRSPHI+1, GB_CRSCORR, GB_CRSCORR+1, GB_LVPHI, GB_LVCORR,
                              GB_LVCORR+1, GB_LVCORR+2 };

   for (int lv=0; lv<NLEVEL; lv++)
   {
      GB_Level = lv;

      for (int t=0; t<10; t++)
      {
         GB_Array_t &A = GB_Select( IDList[t] );

         if ( A.d != NULL )   CUDA_CHECK_ERROR(  cudaFree( A.d )  );

         A.d    = NULL;
         A.Size = 0;
         A.Used = 0;
      }
   }

   GB_Level = Level_Backup;
   CacheVersion ++;

   cudaGetLastError();

} // FUNCTION : FreeCache

int CUAPI_GhostBlock_CacheVersion()  {  return CacheVersion;  }

// number of times any array has been allocated again, by which its data are lost
static int AllocVersion = 0;

int CUAPI_GhostBlock_AllocVersion()  {  return AllocVersion;  }



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Host
// Description :  Return the pointer to the host array with the same size as the target device array
//
// Note        :  Only allocated when it is used for the first time
//                --> Use CUAPI_GhostBlock_GetBuffer() instead for sending large arrays
//                Arrays sharing the work area: only allocate the required size since it takes ~1 s per GB and the work area is much
//                larger than the results of the coarse levels, which are the only ones transferred through these arrays
//
// Parameter   :  ID    : Target array
//                NByte : Required size for the arrays sharing the work area; 0 --> return the existing array
//-------------------------------------------------------------------------------------------------------
void *CUAPI_GhostBlock_Host( const int ID, const size_t NByte=0 )
{

   GB_Array_t &A = GB_Select( ID );

   const size_t Size = ( IsWork( ID ) ) ? NByte : ( A.d != NULL ) ? A.Size : 0;

   if ( Size > 0  &&  ( A.h == NULL  ||  Size > A.HostSize )  )
   {
      if ( A.h != NULL )
      {
         CUAPI_Synchronize();
         CUDA_CHECK_ERROR(  cudaFreeHost( A.h )  );
      }

      A.HostSize = ( IsWork( ID ) ) ? Size + Size/4 : Size;

      CUDA_CHECK_ERROR(  cudaMallocHost( &A.h, A.HostSize )  );
   }

   return A.h;

} // FUNCTION : CUAPI_GhostBlock_Host



//-------------------------------------------------------------------------------------------------------
// Function    :  AddSpare
// Description :  Add some spare room to an array so that it does not have to be allocated again whenever the grid grows
//
// Note        :  25%, or 6% when more than about 3/4 of the GPU memory is in use
//-------------------------------------------------------------------------------------------------------
static size_t AddSpare( const size_t NByte )
{

   size_t Free, Total;

   CUDA_CHECK_ERROR(  cudaMemGetInfo( &Free, &Total )  );

   return NByte + (  ( Free > Total/4 + NByte ) ? NByte/4 : NByte/16  );

} // FUNCTION : AddSpare



//-------------------------------------------------------------------------------------------------------
// Function    :  Resize
// Description :  Change the size of a device array and keep its data
//
// Return      :  true/false: success/failure (nothing is changed)
//-------------------------------------------------------------------------------------------------------
static bool Resize( GB_Array_t &A, const size_t Size )
{

   void *d = NULL;

   if ( cudaMalloc( &d, Size ) != cudaSuccess )
   {
      cudaGetLastError();   // reset the error status
      return false;
   }

   if ( A.d != NULL )
   {
      CUDA_CHECK_ERROR(  cudaMemcpyAsync( d, A.d, MIN( A.Size, Size ), cudaMemcpyDeviceToDevice, Stream[0] )  );

      CUAPI_Synchronize();

      CUDA_CHECK_ERROR(  cudaFree( A.d )  );
   }

   A.d    = d;
   A.Size = Size;

   return true;

} // FUNCTION : Resize



//-------------------------------------------------------------------------------------------------------
// Function    :  RemoveSpare
// Description :  Remove the spare room of all arrays (see AddSpare()) when running out of GPU memory
//
// Note        :  1. Copy the data to CPU and back since there may not be enough GPU memory for a second array
//                2. Keep the host arrays since they may still be in use
//-------------------------------------------------------------------------------------------------------
static void RemoveSpare()
{

   const size_t MinSpare = (size_t)1 << 20;

   CUAPI_Synchronize();

   for (int t=0; t<GB_NARRAY+GB_NLVARRAY*NLEVEL; t++)
   {
      GB_Array_t &A = GB_Memory[t];

      if ( A.Size <= A.Used + MinSpare )  continue;

      char *Data = new char [A.Used];

      CUDA_CHECK_ERROR(  cudaMemcpy( Data, A.d, A.Used, cudaMemcpyDeviceToHost )  );
      CUDA_CHECK_ERROR(  cudaFree  ( A.d )  );
      CUDA_CHECK_ERROR(  cudaMalloc( &A.d, A.Used )  );
      CUDA_CHECK_ERROR(  cudaMemcpy( A.d, Data, A.Used, cudaMemcpyHostToDevice )  );

      A.Size = A.Used;

      delete [] Data;
   }

   SetWork();

} // FUNCTION : RemoveSpare



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_LowMemory
// Description :  Whether there is only little GPU memory left (less than 1/16)
//-------------------------------------------------------------------------------------------------------
bool CUAPI_GhostBlock_LowMemory()
{

   size_t Free, Total;

   CUDA_CHECK_ERROR(  cudaMemGetInfo( &Free, &Total )  );

   for (int t=0; t<GB_NARRAY+GB_NLVARRAY*NLEVEL; t++)    Free += GB_Memory[t].Size - GB_Memory[t].Used;

   return ( Free < Total/16 );

} // FUNCTION : CUAPI_GhostBlock_LowMemory



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_FreeMemory
// Description :  Free as much memory as possible without losing any data only stored on GPU
//
// Note        :  Must not be invoked when the input data of the solvers are in use
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_FreeMemory()
{

   const int IDList[8] = { GB_BLK, GB_DENS, GB_CRSPOT, GB_OLDPOT, GB_NEWPOT, GB_CRSDENS, GB_KICKSRC, GB_WORK };

   CUAPI_Synchronize();

   for (int t=0; t<8; t++)
   {
      GB_Array_t &A = GB_Select( IDList[t] );

      if ( IsWork( IDList[t] ) )    A.d = NULL;

      if ( A.h != NULL )   CUDA_CHECK_ERROR(  cudaFreeHost( A.h )  );
      if ( A.d != NULL )   CUDA_CHECK_ERROR(  cudaFree    ( A.d )  );

      A.h    = NULL;
      A.HostSize = 0;
      A.d    = NULL;
      A.Size = 0;
      A.Used = 0;
   }

   RemoveSpare();

   if ( !GhostBlock_KeepCache )  FreeCache();

} // FUNCTION : CUAPI_GhostBlock_FreeMemory



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Allocate
// Description :  Make sure that the host and device arrays are large enough
//
// Note        :  1. The size is increased by 25% more than necessary to avoid frequent memory allocation
//
// Parameter   :  ID    : Target array (GB_BLK, ...)
//                NByte : Required size
//                Host  : Also allocate the host array
//
// Return      :  true/false : success/not enough memory
//-------------------------------------------------------------------------------------------------------
bool CUAPI_GhostBlock_Allocate( const int ID, const size_t NByte )
{

   GB_Array_t &A = GB_Select( ID );

// shared memory: the required size must be known before storing any data
   if ( IsWork( ID ) )
   {
      const GB_Array_t &Work = GB_Memory[GB_WORK];
      const size_t Slot      = ( ID == GB_BLK ) ? GB_WorkSlot : MAX( GB_WorkSlot, ( NByte + 255 )/256*256 );
      const size_t Size      = MAX( 3*Slot, ( ID == GB_BLK ) ? NByte : 0 );
      const bool   Grow      = ( Size > Work.Size );

      if (  ( Grow || Slot != GB_WorkSlot )  &&  GB_WorkUser[0] != GB_BLK  &&  ( ID == GB_NEWPOT || ID == GB_KICKSRC )  )
         Aux_Error( ERROR_INFO, "must not increase the size of array %d on GPU !!\n", ID );

      if ( Grow || Slot != GB_WorkSlot )
         for (int t=0; t<3; t++)    GB_WorkUser[t] = -1;

      const bool Success = CUAPI_GhostBlock_Allocate( GB_WORK, Size );

      GB_WorkSlot = ( Success ) ? Slot : 0;

      SetWork();

      return Success;
   }

   if ( NByte <= A.Size )
   {
      A.Used = MAX( A.Used, NByte );
      return true;
   }

   AllocVersion ++;

   CUAPI_Synchronize();

   if ( A.h != NULL )   CUDA_CHECK_ERROR(  cudaFreeHost( A.h )  );
   if ( A.d != NULL )   CUDA_CHECK_ERROR(  cudaFree    ( A.d )  );

   A.h    = NULL;
   A.HostSize = 0;
   A.d    = NULL;
   A.Size = 0;
   A.Used = 0;

// t = 2: free the spare room of the other arrays
// t = 3: free all arrays that only avoid transferring the same data again
//        --> not allowed if some of the data are not stored on CPU (see ELBDM_GhostBlock_BeginStep())
//        --> only for the input data of the solvers, which are allocated before checking which data are on GPU
//            --> other operations are done by CPU instead if there is not enough memory
   const bool IsInput = ( ID == GB_BLK     ||  ID == GB_DENS     ||  ID == GB_CRSPSI  ||  ID == GB_CRSWAVE  ||  ID == GB_CRSPOT  ||
                          ID == GB_NEWPOT  ||  ID == GB_CRSDENS  ||  ID == GB_KICKSRC  ||  ID == GB_WORK  );
   const int  NTry    = ( IsInput  &&  !GhostBlock_KeepCache ) ? 4 : 3;

   for (int t=0; t<NTry; t++)
   {
      const size_t Size = ( t == 0 ) ? AddSpare( NByte ) : NByte;

      if ( t == 2 )  RemoveSpare();
      if ( t == 3 )  FreeCache();

      if ( cudaMalloc( &A.d, Size ) == cudaSuccess )
      {
         A.Size = Size;
         A.Used = NByte;
         cudaGetLastError();
         return true;
      }

      A.d = NULL;
      cudaGetLastError();   // reset the error status
   }

// some data are only stored on GPU --> it may not be possible to continue
   static bool FirstTime = true;

   if ( GhostBlock_KeepCache  &&  FirstTime )
   {
      Aux_Message( stderr, "WARNING : GPU memory is full (Rank %d) !! If the program stops, restart it from the last dump with the "
                           "environment variable GAMER_SKIP_HOST=0\n", MPI_Rank );
      FirstTime = false;
   }

   return false;

} // FUNCTION : CUAPI_GhostBlock_Allocate



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Grow
// Description :  Same as CUAPI_GhostBlock_Allocate() but keep the data on GPU
//
// Return      :  true/false: success/failure (nothing is changed)
//-------------------------------------------------------------------------------------------------------
bool CUAPI_GhostBlock_Grow( const int ID, const size_t NByte )
{

   GB_Array_t &A = GB_Select( ID );

   if ( NByte > A.Size )
   {
      CUAPI_Synchronize();

      bool Success = (  Resize( A, AddSpare( NByte ) )  ||  Resize( A, NByte )  );

      if ( !Success )
      {
         RemoveSpare();
         Success = Resize( A, NByte );
      }

      if ( !Success )   return false;

      if ( A.h != NULL )   CUDA_CHECK_ERROR(  cudaFreeHost( A.h )  );

      A.h = NULL;
      A.HostSize = 0;
   }

   A.Used = MAX( A.Used, NByte );

   return true;

} // FUNCTION : CUAPI_GhostBlock_Grow



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_HostMalloc/HostFree
// Description :  Allocate and free page-locked host memory
//
// Return      :  HostMalloc: NULL  --> failed
//                HostFree  : false --> not allocated by CUAPI_GhostBlock_HostMalloc()
//-------------------------------------------------------------------------------------------------------
static std::set<void*> HostPtr;

void *CUAPI_GhostBlock_HostMalloc( const size_t NByte )
{

   void *Ptr = NULL;

   if ( cudaMallocHost( &Ptr, NByte ) != cudaSuccess )
   {
      cudaGetLastError();
      return NULL;
   }

   HostPtr.insert( Ptr );

   return Ptr;

} // FUNCTION : CUAPI_GhostBlock_HostMalloc



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_HostFree
// Description :  Free an array allocated by CUAPI_GhostBlock_HostMalloc()
//                --> Return false if it has been allocated in a different way
//-------------------------------------------------------------------------------------------------------
bool CUAPI_GhostBlock_HostFree( void *Ptr )
{

   if ( HostPtr.erase( Ptr ) == 0 )    return false;

   CUAPI_Synchronize();

   CUDA_CHECK_ERROR(  cudaFreeHost( Ptr )  );

   return true;

} // FUNCTION : CUAPI_GhostBlock_HostFree



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Device
// Description :  Return the pointer to the target device array
//-------------------------------------------------------------------------------------------------------
void *CUAPI_GhostBlock_Device( const int ID )  {  return GB_Select( ID ).d;  }



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Send
// Description :  Copy a segment of an array from host to device
//
// Parameter   :  ID     : Target array
//                Offset : Offset in bytes
//                NByte  : Number of bytes
//                Source : Copy the data from Source+Offset instead of the corresponding host array
//                         --> Must not be changed before calling CUAPI_Synchronize()
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_Send( const int ID, const size_t Offset, const size_t NByte, const void *Source )
{

   if ( GB_IS_PACKED( ID ) )    Aux_Error( ERROR_INFO, "must pack/unpack the data of this array !!\n" );

   UseWork( ID, true );

   const char *h = ( Source == NULL ) ? (char*)CUAPI_GhostBlock_Host( ID ) : (const char*)Source;

   if ( NByte > 0 )
   CUDA_CHECK_ERROR(  cudaMemcpyAsync( (char*)GB_Select( ID ).d + Offset, h + Offset, NByte,
                                       cudaMemcpyHostToDevice, Stream[0] )  );

} // FUNCTION : CUAPI_GhostBlock_Send



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_GetBuffer / CUAPI_GhostBlock_SendBuffer
// Description :  Return one of the host buffers for sending data / Send the data in this buffer
//
// Note        :  1. Used by GB_PackAndSend() so that large arrays do not require host arrays of the same size
//                2. The buffers are used in turn. Wait if the previous transfer from the same buffer has not been finished yet
//
// Parameter   :  ID        : Target array
//                Offset    : Location of the first block in bytes
//                BlockSize : Size of each block in bytes
//                Stride    : Distance between two blocks in the target array in bytes
//                N         : Number of blocks, N*BlockSize <= GB_BUFFER_SIZE
//-------------------------------------------------------------------------------------------------------
static const int   GB_NBuffer = 16;
static void       *GB_Buffer     [GB_NBuffer] = { NULL };
static cudaEvent_t GB_BufferEvent[GB_NBuffer];
static int         GB_BufferID = 0;

void *CUAPI_GhostBlock_GetBuffer()
{

   if ( GB_Buffer[GB_BufferID] == NULL )
   {
      CUDA_CHECK_ERROR(  cudaMallocHost( &GB_Buffer[GB_BufferID], GB_BUFFER_SIZE )  );
      CUDA_CHECK_ERROR(  cudaEventCreateWithFlags( &GB_BufferEvent[GB_BufferID], cudaEventBlockingSync | cudaEventDisableTiming )  );
   }

   else
      CUDA_CHECK_ERROR(  cudaEventSynchronize( GB_BufferEvent[GB_BufferID] )  );

   return GB_Buffer[GB_BufferID];

} // FUNCTION : CUAPI_GhostBlock_GetBuffer



void CUAPI_GhostBlock_SendBuffer( const int ID, const size_t Offset, const size_t BlockSize, const size_t Stride, const int N )
{

   UseWork( ID, true );

   char       *d = (char*)GB_Select( ID ).d + Offset;
   const void *h = GB_Buffer[GB_BufferID];

   if ( Stride == BlockSize )
      CUDA_CHECK_ERROR(  cudaMemcpyAsync( d, h, N*BlockSize, cudaMemcpyHostToDevice, Stream[0] )  );
   else
      CUDA_CHECK_ERROR(  cudaMemcpy2DAsync( d, Stride, h, BlockSize, BlockSize, N, cudaMemcpyHostToDevice, Stream[0] )  );

   CUDA_CHECK_ERROR(  cudaEventRecord( GB_BufferEvent[GB_BufferID], Stream[0] )  );

   GB_BufferID = ( GB_BufferID + 1 ) % GB_NBuffer;

} // FUNCTION : CUAPI_GhostBlock_SendBuffer



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_ScatterBuffer
// Description :  Send the data returned by CUAPI_GhostBlock_GetBuffer() and store them in separate blocks of the target array
//
// Note        :  1. Much faster than one transfer per block
//                2. GB_BUFFER can be reused immediately since all operations are executed in order
//
// Parameter   :  ID       : Target array
//                NField   : Number of fields in each block
//                Stride   : Number of fields between two blocks in the target array
//                N        : Number of blocks
//                DataSize : Size of the data in bytes, which are followed by the indices of the target blocks (type: int)
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_ScatterBuffer( const int ID, const int NField, const int Stride, const int N, const size_t DataSize )
{

   UseWork( ID, true );

   char *d = (char*)GB_Select( GB_BUFFER ).d;

   CUDA_CHECK_ERROR(  cudaMemcpyAsync( d, GB_Buffer[GB_BufferID], DataSize + N*sizeof(int), cudaMemcpyHostToDevice, Stream[0] )  );
   CUDA_CHECK_ERROR(  cudaEventRecord( GB_BufferEvent[GB_BufferID], Stream[0] )  );

   CUFLU_ELBDM_GhostBlock_Scatter <<< N, 256, 0, Stream[0] >>>
      ( (real*)GB_Select( ID ).d, (real*)d, (int*)( d + DataSize ), 0, Stride, NField, GB_FIELD_SIZE( ID ) );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

   GB_BufferID = ( GB_BufferID + 1 ) % GB_NBuffer;

} // FUNCTION : CUAPI_GhostBlock_ScatterBuffer



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Receive
// Description :  Copy the first NByte bytes of an array from device to host and wait for the results (for debugging only)
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_Receive( const int ID, const size_t NByte, void *Target )
{

   if ( GB_IS_PACKED( ID ) )    Aux_Error( ERROR_INFO, "must pack/unpack the data of this array !!\n" );

   CUAPI_Synchronize();

   if ( NByte > 0 )
   CUDA_CHECK_ERROR(  cudaMemcpy( Target, GB_Select( ID ).d, NByte, cudaMemcpyDeviceToHost )  );

} // FUNCTION : CUAPI_GhostBlock_Receive



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Copy
// Description :  Copy blocks between two device arrays
//
// Parameter   :  ID_Out    : Target array
//                ID_In     : Source array, in which the blocks are contiguous
//                Offset    : Offset  of the first block in the target array in units of blocks
//                Stride    : Distance between two successive blocks ...
//                NBlock    : Number of blocks
//                BlockSize : Size of one block in bytes
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_Copy( const int ID_Out, const int ID_In, const int Offset, const int Stride, const int NBlock,
                            const size_t BlockSize )
{

   UseWork( ID_Out, true  );
   UseWork( ID_In,  false );

// must convert 16-bit integers to the original values; also for copying one field of packed data to another packed array
   if ( GB_IS_PACKED( ID_In ) )
      CUAPI_GhostBlock_Gather( NBlock, -1, ID_Out, GB_Level, Offset, Stride, ID_In, GB_Level, 0, 1, 1 );

   else if ( NBlock > 0 )
   CUDA_CHECK_ERROR(  cudaMemcpy2DAsync( (char*)GB_Select( ID_Out ).d + Offset*BlockSize, Stride*BlockSize,
                                         GB_Select( ID_In ).d, BlockSize, BlockSize, NBlock, cudaMemcpyDeviceToDevice, Stream[0] )  );

} // FUNCTION : CUAPI_GhostBlock_Copy



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_LoadBlock
// Description :  Launch CUFLU_ELBDM_GhostBlock_LoadBlock() for all patches
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_LoadBlock( const int NPatch, const int NReal, const real EtaDt, const real COld, const real CNew, const bool Dens,
                                 const int ID_Corr )
{

   UseWork( GB_BLK, true );

   if ( NPatch > 0 )
   CUFLU_ELBDM_GhostBlock_LoadBlock <<< NPatch, 256, 0, Stream[0] >>>
      ( (real (*)[3][ CUBE(PS1) ])GB_Select( GB_BLK     ).d,
        (real (*)[2][ CUBE(PS1) ])GB_Select( GB_WAVEPSI ).d,
        (real (*)   [GB_PACKED_SIZE])GB_Select( GB_LVPHI  ).d,
        (real (*)   [GB_PACKED_SIZE])GB_Select( ID_Corr   ).d,
        NReal, EtaDt, COld, CNew, Dens );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_LoadBlock



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_StorePsi
// Description :  Copy the wave function of all real patches from GB_BLK to GB_WAVEPSI
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_StorePsi( const int NReal )
{

   UseWork( GB_BLK, false );

   const size_t BlockSize = CUBE(PS1)*sizeof(real);

   if ( NReal > 0 )
   CUDA_CHECK_ERROR(  cudaMemcpy2DAsync( GB_Select( GB_WAVEPSI ).d, 2*BlockSize, GB_Select( GB_BLK ).d, 3*BlockSize, 2*BlockSize, NReal,
                                         cudaMemcpyDeviceToDevice, Stream[0] )  );

} // FUNCTION : CUAPI_GhostBlock_StorePsi



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Extrapolate / CUAPI_GhostBlock_MaxPot
// Description :  Launch the corresponding kernels in CUFLU_ELBDM_GhostBlock.cu
//
// Note        :  CUAPI_GhostBlock_MaxPot() waits for the results, which are stored in the host array GB_MAXPOT
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_Extrapolate( const int ID_New, const int ID_1, const int ID_0, const real Weight, const int NPatch )
{

   if ( NPatch > 0 )
   CUFLU_ELBDM_GhostBlock_Extrapolate <<< NPatch, 256, 0, Stream[0] >>>
      ( (real (*)[GB_PACKED_SIZE])GB_Select( ID_New ).d,
        (real (*)[GB_PACKED_SIZE])GB_Select( ID_1   ).d,
        (real (*)[GB_PACKED_SIZE])GB_Select( ID_0   ).d, Weight );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_Extrapolate



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_WaveError
// Description :  Predict the error of the wave solver in all patches and copy the results to host
//                --> See ELBDM_GhostBlock_WaveError()
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_WaveError( const int NPG, const int NTap, const double Tap[], const int Buffer )
{

   UseWork( GB_BLK, false );

   if ( NPG > 0 )
   {
      GB_Tap_t Tap_t;
      for (int n=0; n<9; n++)    Tap_t.W[n] = ( n < NTap ) ? Tap[n] : 0.0;

      CUFLU_ELBDM_GhostBlock_WaveError <<< 8*NPG, 64, 0, Stream[0] >>>
         ( (float (*)[28]            )GB_Select( GB_WAVEERR  ).d,
           (real  (*)[3][ CUBE(PS1) ])GB_Select( GB_BLK      ).d,
           (int   (*)[64]            )GB_Select( GB_TABLE    ).d,
           (int    *                 )GB_Select( GB_LOCALPOS ).d, Tap_t, NTap, Buffer );

      CUDA_CHECK_ERROR(  cudaGetLastError()  );
      CUDA_CHECK_ERROR(  cudaMemcpyAsync( CUAPI_GhostBlock_Host( GB_WAVEERR ), GB_Select( GB_WAVEERR ).d, (size_t)8*NPG*28*sizeof(float),
                                          cudaMemcpyDeviceToHost, Stream[0] )  );
   }

   CUAPI_Synchronize();

} // FUNCTION : CUAPI_GhostBlock_WaveError



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_InterpolateDens
// Description :  Interpolate the density of the parent level for the blocks across coarse-fine boundaries
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_InterpolateDens( const int NCF, const int Block0, const real MonoCoeff )
{

   if ( NCF > 0 )
   CUFLU_ELBDM_GhostBlock_InterpolateDens <<< NCF, 128, 0, Stream[0] >>>
      ( (real (*)[ CUBE(PS1) ])GB_Select( GB_DENS    ).d,
        (real (*)[ CUBE(PS1) ])GB_Select( GB_CRSDENS ).d,
        (int  (*)[27]         )GB_Select( GB_NBR     ).d,
        (int  (*)[2]          )GB_Select( GB_CF      ).d, Block0, MonoCoeff );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_InterpolateDens



void CUAPI_GhostBlock_MaxPot( const int ID_Corr, const real Coeff, const int NPatch )
{

   if ( NPatch > 0 )
   {
      CUFLU_ELBDM_GhostBlock_MaxPot <<< NPatch, SQR(PS1), 0, Stream[0] >>>
         ( (real  *              )GB_Select( GB_MAXPOT ).d,
           (real (*)[GB_PACKED_SIZE])GB_Select( GB_LVPHI  ).d,
           (real (*)[GB_PACKED_SIZE])GB_Select( ID_Corr   ).d,
           (int   *              )GB_Select( GB_MAXMASK).d, Coeff );

      CUDA_CHECK_ERROR(  cudaMemcpyAsync( CUAPI_GhostBlock_Host( GB_MAXPOT ), GB_Select( GB_MAXPOT ).d, NPatch*sizeof(real),
                                          cudaMemcpyDeviceToHost, Stream[0] )  );
   }

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

   CUAPI_Synchronize();

} // FUNCTION : CUAPI_GhostBlock_MaxPot



// device array of a specific level
static void *GB_DeviceLv( const int ID, const int lv )
{

   const int Level_Backup = GB_Level;

   GB_Level = lv;
   void *d  = GB_Select( ID ).d;
   GB_Level = Level_Backup;

   return d;

} // FUNCTION : GB_DeviceLv



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Gather / GatherPsi / GatherDens / CombineDens / Scatter
// Description :  Launch the corresponding kernels in CUFLU_ELBDM_GhostBlock.cu
//
// Note        :  1. "lv" is the level of the coarse patches in GatherPsi() and GatherDens(); the target arrays belong to lv+1
//                2. Indices of the coarse patches: GB_SLOTPID on the target level; ID_List for Gather(); GB_STAGEIDX for Scatter()
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_Gather( const int N, const int ID_List, const int ID_Out, const int lv_Out, const int Offset_Out, const int Stride_Out,
                              const int ID_In, const int lv_In, const int Offset_In, const int Stride_In, const int NField )
{

   UseWork( ID_In,  false );
   UseWork( ID_Out, true  );

   if ( N > 0 )
   CUFLU_ELBDM_GhostBlock_Gather <<< N, 256, 0, Stream[0] >>>
      ( (real*)GB_DeviceLv( ID_Out, lv_Out ), (real*)GB_DeviceLv( ID_In, lv_In ),
        ( ID_List < 0 ) ? NULL : (int*)GB_DeviceLv( ID_List, lv_Out ), Offset_Out, Stride_Out, Offset_In, Stride_In, NField,
        GB_FIELD_SIZE( ID_Out ), ( GB_IS_PACKED( ID_In ) == GB_IS_PACKED( ID_Out ) ) ? 0 : ( GB_IS_PACKED( ID_In ) ) ? 1 : 2 );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_Gather



// convert the data of N successive patches from 16-bit integers to the original values
void CUAPI_GhostBlock_Unpack( const int N, const int ID_Out, const int ID_In, const int First )
{

   CUAPI_GhostBlock_Gather( N, -1, ID_Out, GB_Level, 0, 1, ID_In, GB_Level, First, 1, 1 );

} // FUNCTION : CUAPI_GhostBlock_Unpack



// patches [Begin ... Begin+N-1] in GB_SLOTPID; results are stored in either GB_CRSWAVE or GB_STAGE
void CUAPI_GhostBlock_GatherPsi( const int N, const int lv, const int Begin, const int ID_Out, const int Offset, const int Stride,
                                 const int ID_Corr, const real EtaDt, const real C )
{

   if ( N > 0 )
   CUFLU_ELBDM_GhostBlock_GatherPsi <<< N, 256, 0, Stream[0] >>>
      ( (real  *                       )GB_DeviceLv( ID_Out,     lv+1 ),
        (real (*)   [2][ CUBE(PS1) ]   )GB_DeviceLv( GB_WAVEPSI, lv   ),
        (real (*)      [GB_PACKED_SIZE])GB_DeviceLv( GB_LVPHI,   lv   ),
        (real (*)      [GB_PACKED_SIZE])GB_DeviceLv( ID_Corr,    lv   ),
        (int   *                       )GB_DeviceLv( GB_SLOTPID, lv+1 ) + Begin, Offset, Stride, EtaDt, C, GB_IS_PACKED( ID_Out ) );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_GatherPsi



void CUAPI_GhostBlock_GatherDens( const int N, const int lv )
{

   UseWork( GB_BLK, false );

   if ( N > 0 )
   CUFLU_ELBDM_GhostBlock_GatherDens <<< N, 256, 0, Stream[0] >>>
      ( (real (*)[2][GB_PACKED_SIZE])GB_DeviceLv( GB_DEVDENS, lv+1 ),
        (real (*)[3][ CUBE(PS1) ])GB_DeviceLv( GB_BLK,     lv   ),
        (int   *                 )GB_DeviceLv( GB_SLOTPID, lv+1 ) );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_GatherDens



// density of all real patches in GB_DENS from the results of the wave solver in GB_WAVEPSI
void CUAPI_GhostBlock_PsiToDens( const int NReal )
{

   UseWork( GB_DENS, true );

   if ( NReal > 0 )
   CUFLU_ELBDM_GhostBlock_PsiToDens <<< NReal, 256, 0, Stream[0] >>>
      ( (real (*)   [ CUBE(PS1) ])GB_Select( GB_DENS    ).d,
        (real (*)[2][ CUBE(PS1) ])GB_Select( GB_WAVEPSI ).d );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_PsiToDens



void CUAPI_GhostBlock_CombineDens( const int N, const real WO, const real WN )
{

   if ( N > 0 )
   CUFLU_ELBDM_GhostBlock_CombineDens <<< N, 256, 0, Stream[0] >>>
      ( (real (*)   [ CUBE(PS1) ])GB_Select( GB_CRSDENS ).d,
        (real (*)[2][GB_PACKED_SIZE])GB_Select( GB_DEVDENS ).d, WO, WN );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_CombineDens



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_MidStore
// Description :  Store the wave function at the beginning of a step after the first half-kick
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_MidStore( const int N, const int lv, const real EtaDt, const bool Fluid )
{

   UseWork( GB_BLK, false );

   if ( N > 0 )
   CUFLU_ELBDM_GhostBlock_MidStore <<< N, 256, 0, Stream[0] >>>
      ( (real  *                 )GB_DeviceLv( GB_MIDPSI, lv ),
        (real (*)[3][ CUBE(PS1) ])GB_DeviceLv( GB_BLK,    lv ), EtaDt, Fluid );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_MidStore



// Psi: store the wave function of the coarse patches required by lv+1; otherwise the density in GB_DENS
void CUAPI_GhostBlock_MidWave( const int N, const int lv, const int Offset, const real H[2], const real DK[2], const real Weight,
                               const bool Psi, const int ID_Corr, const real EtaDt, const real C )
{

   if ( !Psi )    UseWork( GB_DENS, true );

   if ( N > 0 )
   CUFLU_ELBDM_GhostBlock_MidWave <<< N, 256, 0, Stream[0] >>>
      ( ( Psi ) ? NULL : (real (*)[ CUBE(PS1) ])GB_DeviceLv( GB_DENS, lv ),
        ( Psi ) ? (real (*)[2][2][GB_PACKED_SIZE])GB_DeviceLv( GB_CRSWAVE, lv+1 ) : NULL,
        (real (*)[2][GB_PACKED_SIZE])GB_DeviceLv( GB_MIDPSI,  lv ),
        (real (*)[2][ CUBE(PS1) ])GB_DeviceLv( GB_WAVEPSI, lv ),
        (real (*)   [GB_PACKED_SIZE])GB_DeviceLv( GB_LVPHI,   lv ),
        (real (*)   [GB_PACKED_SIZE])GB_DeviceLv( ID_Corr,    lv ),
        (int  (*)[8])( (int*)GB_DeviceLv( GB_MIDLIST, lv ) + Offset ), H[0], H[1], DK[0], DK[1], Weight, EtaDt, C );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_MidWave



// Weight == 0: the density in the refined patches is taken from the beginning of the step
void CUAPI_GhostBlock_MidFluid( const int N, const int lv, const int Offset, const real Weight,
                                const bool Psi, const int ID_Corr, const real EtaDt, const real C )
{

   if ( N > 0 )
   CUFLU_ELBDM_GhostBlock_MidFluid <<< N, 256, 0, Stream[0] >>>
      ( ( Psi  &&  Weight == (real)0.0 ) ? NULL : (real (*)[ CUBE(PS1) ])GB_DeviceLv( GB_MIDDENS, lv ),
        ( Psi ) ? (real (*)[2][2][ CUBE(PS1) ])GB_DeviceLv( GB_CRSPSI, lv+1 ) : NULL,
        (real (*)[2][ CUBE(PS1) ])GB_DeviceLv( GB_MIDPSI,  lv ),
        (real (*)[2][ CUBE(PS1) ])GB_DeviceLv( GB_WAVEPSI, lv ),
        (real (*)   [GB_PACKED_SIZE])GB_DeviceLv( GB_LVPHI,   lv ),
        (real (*)   [GB_PACKED_SIZE])GB_DeviceLv( ID_Corr,    lv ),
        (int  (*)[8])( (int*)GB_DeviceLv( GB_MIDLIST, lv ) + Offset ), Weight, Psi, EtaDt, C );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_MidFluid



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_MidRestrict
// Description :  Average the density of the son patches in the middle of a step
//
// Note        :  UseSonPsi: the array ID_Son only stores the density of the patches that are refined further
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_MidRestrict( const int N, const int lv, const int Offset, const int ID_Out, const int ID_Son, const bool UseSonPsi )
{

   UseWork( ID_Son, false );
   UseWork( ID_Out, true  );

   if ( N > 0 )
   CUFLU_ELBDM_GhostBlock_MidRestrict <<< N, 256, 0, Stream[0] >>>
      ( (real (*)[ CUBE(PS1) ])GB_DeviceLv( ID_Out, lv   ),
        (real (*)[ CUBE(PS1) ])GB_DeviceLv( ID_Son, lv+1 ),
        ( UseSonPsi ) ? (real (*)[2][ CUBE(PS1) ])GB_DeviceLv( GB_WAVEPSI, lv+1 ) : NULL,
        (int  (*)[17])( (int*)GB_DeviceLv( GB_MIDLIST, lv ) + Offset ) );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_MidRestrict



// same as CUAPI_GhostBlock_Average( N, false ) but for the density in GB_DENS
void CUAPI_GhostBlock_AverageDens( const int N )
{

   UseWork( GB_DENS, false );

   if ( N > 0 )
   {
      CUFLU_ELBDM_GhostBlock_Average <<< N, CUBE(PS1/2), 0, Stream[0] >>>
         ( (real (*)[2][ CUBE(PS1/2) ])GB_Select( GB_AVERAGE ).d, NULL,
           (real (*)[ CUBE(PS1) ])GB_Select( GB_DENS ).d, NULL,
           (int   *              )GB_Select( GB_LIST ).d );

      CUDA_CHECK_ERROR(  cudaGetLastError()  );
      CUDA_CHECK_ERROR(  cudaMemcpyAsync( CUAPI_GhostBlock_Host( GB_AVERAGE ), GB_Select( GB_AVERAGE ).d, (size_t)N*2*CUBE(PS1/2)*sizeof(real),
                                          cudaMemcpyDeviceToHost, Stream[0] )  );
   }

   CUAPI_Synchronize();

} // FUNCTION : CUAPI_GhostBlock_AverageDens



// same as CUFLU_ELBDM_GhostBlock_Scatter(); source: ID_In; indices: GB_STAGEIDX
void CUAPI_GhostBlock_Scatter( const int N, const int ID_Out, const int Offset, const int Stride, const int NField, const int ID_In )
{

   UseWork( ID_Out, true );

   if ( N > 0 )
   CUFLU_ELBDM_GhostBlock_Scatter <<< N, 256, 0, Stream[0] >>>
      ( (real*)GB_Select( ID_Out ).d, (real*)GB_Select( ID_In ).d, (int*)GB_Select( GB_STAGEIDX ).d, Offset, Stride, NField,
        GB_FIELD_SIZE( ID_Out ) );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_Scatter



// correct the density of the refined patches in GB_STAGEIDX --> see GB_StoreCoveredDens()
void CUAPI_GhostBlock_CoveredDens( const int N )
{

   if ( N > 0 )
   CUFLU_ELBDM_GhostBlock_CoveredDens <<< N, 256, 0, Stream[0] >>>
      ( (real (*)   [ CUBE(PS1) ])GB_Select( GB_WAVEDENS ).d,
        (real (*)[2][ CUBE(PS1) ])GB_Select( GB_WAVEPSI  ).d,
        (int   *                 )GB_Select( GB_STAGEIDX ).d );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_CoveredDens



// rescale the patches in GB_STAGEIDX and wait for the results in the host array GB_STAGE --> see ELBDM_GhostBlock_ScalePsi()
void CUAPI_GhostBlock_ScalePsi( const int N, const double Rescale )
{

   if ( N > 0 )
   {
      CUFLU_ELBDM_GhostBlock_ScalePsi <<< N, SQR(PS1), 0, Stream[0] >>>
         ( (double (*)[2]           )GB_Select( GB_STAGE    ).d,
           (real (*)[2][ CUBE(PS1) ])GB_Select( GB_WAVEPSI  ).d,
           (int   *                 )GB_Select( GB_STAGEIDX ).d, Rescale );

      CUDA_CHECK_ERROR(  cudaGetLastError()  );
      CUDA_CHECK_ERROR(  cudaMemcpyAsync( CUAPI_GhostBlock_Host( GB_STAGE ), GB_Select( GB_STAGE ).d, (size_t)N*2*sizeof(double),
                                          cudaMemcpyDeviceToHost, Stream[0] )  );
   }

   CUAPI_Synchronize();

} // FUNCTION : CUAPI_GhostBlock_ScalePsi



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Move
// Description :  Copy blocks to different indices in the same array
//
// Note        :  1. GB_STAGEIDX stores N pairs of target and source indices
//                2. A target must not be the source of any other pair
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_Move( const int N, const int ID, const int NField )
{

   if ( N > 0 )
   CUFLU_ELBDM_GhostBlock_Move <<< N, 256, 0, Stream[0] >>>
      ( (real*)GB_Select( ID ).d, (int (*)[2])GB_Select( GB_STAGEIDX ).d, NField, GB_FIELD_SIZE( ID ) );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_Move



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Average / CUAPI_GhostBlock_UpdateFar / CUAPI_GhostBlock_ReceiveRange
// Description :  Launch the corresponding kernels in CUFLU_ELBDM_GhostBlock.cu for the patches in the device array GB_LIST /
//                Copy a part of an array to CPU without waiting for the results
//
// Note        :  CUAPI_GhostBlock_Average() waits for the results, which are stored in the host array GB_AVERAGE
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_Average( const int N, const bool Old, const bool UsePsi )
{

   if ( Old )  UseWork( GB_BLK, false );

   if ( N > 0 )
   {
      CUFLU_ELBDM_GhostBlock_Average <<< N, CUBE(PS1/2), 0, Stream[0] >>>
         ( (real (*)[2][ CUBE(PS1/2) ])GB_Select( GB_AVERAGE ).d,
           ( Old ) ? (real (*)[3][ CUBE(PS1) ])GB_Select( GB_BLK ).d : NULL,
           ( UsePsi ) ? NULL : (real (*)[ CUBE(PS1) ])GB_Select( GB_WAVEDENS ).d,
           (real (*)[2][ CUBE(PS1) ])GB_Select( GB_WAVEPSI ).d,
           (int   *)GB_Select( GB_LIST ).d );

      CUDA_CHECK_ERROR(  cudaGetLastError()  );
      CUDA_CHECK_ERROR(  cudaMemcpyAsync( CUAPI_GhostBlock_Host( GB_AVERAGE ), GB_Select( GB_AVERAGE ).d, (size_t)N*2*CUBE(PS1/2)*sizeof(real),
                                          cudaMemcpyDeviceToHost, Stream[0] )  );
   }

   CUAPI_Synchronize();

} // FUNCTION : CUAPI_GhostBlock_Average



void CUAPI_GhostBlock_UpdateFar( const int N, const int ID_New, const int ID_Old )
{

   if ( N > 0 )
   CUFLU_ELBDM_GhostBlock_UpdateFar <<< N, 128, 0, Stream[0] >>>
      ( (real (*)[GB_PACKED_SIZE])GB_Select( GB_LVPHI ).d,
        (real  *                )GB_Select( ID_New   ).d,
        ( ID_Old < 0 ) ? NULL : (real (*)[GB_PACKED_SIZE])GB_Select( ID_Old ).d,
        (int  (*)[10]         )GB_Select( GB_LIST  ).d );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_UpdateFar



void CUAPI_GhostBlock_ReceiveRange( const int ID, const size_t Offset, const size_t NByte, void *Target )
{

   if ( GB_IS_PACKED( ID ) )    Aux_Error( ERROR_INFO, "must pack/unpack the data of this array !!\n" );

   if ( NByte > 0 )
   CUDA_CHECK_ERROR(  cudaMemcpyAsync( Target, (char*)GB_Select( ID ).d + Offset, NByte, cudaMemcpyDeviceToHost, Stream[0] )  );

} // FUNCTION : CUAPI_GhostBlock_ReceiveRange



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_StorePot
// Description :  Copy the results of the Poisson solver from GB_NEWPOT to the target array (GB_LVPHI or GB_LVCORR)
//
// Parameter   :  NPG : Number of patch groups listed in GB_GROUP
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_StorePot( const int ID, const int NPG )
{

   UseWork( GB_NEWPOT, false );

   if ( NPG > 0 )
   CUFLU_ELBDM_GhostBlock_StorePot <<< 8*NPG, 256, 0, Stream[0] >>>
      ( (real (*)[GB_PACKED_SIZE])GB_Select( ID        ).d,
        (real (*)[ CUBE(PS1) ]  )GB_Select( GB_NEWPOT ).d,
        (int   *                )GB_Select( GB_GROUP  ).d );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_StorePot



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Restrict
// Description :  Launch CUFLU_ELBDM_GhostBlock_Restrict() for all patch groups and wait for the results
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_Restrict( const int NPG, const int NPatch, const bool UseDens, const bool FaWave )
{

   UseWork( GB_BLK, false );

   GB_Array_t &Out = GB_Select( GB_RESTRICT );

   if ( NPG > 0 )
   {
      CUFLU_ELBDM_GhostBlock_Restrict <<< NPG, 128, 0, Stream[0] >>>
         ( (real (*)[3][ CUBE(PS1) ])Out.d,
           (real (*)[3][ CUBE(PS1) ])GB_Select( GB_BLK   ).d,
           (int  (*)[64]            )GB_Select( GB_TABLE ).d,
           NPatch, UseDens, FaWave );

      CUDA_CHECK_ERROR(  cudaGetLastError()  );

      CUDA_CHECK_ERROR(  cudaMemcpyAsync( CUAPI_GhostBlock_Host( GB_RESTRICT ), Out.d, (size_t)3*NPG*CUBE(PS1)*sizeof(real), cudaMemcpyDeviceToHost, Stream[0] )  );
   }

   CUAPI_Synchronize();

} // FUNCTION : CUAPI_GhostBlock_Restrict



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_CombinePot
// Description :  Launch CUFLU_ELBDM_GhostBlock_CombinePot() for all coarse patches
//
// Parameter   :  NSlot    : Number of coarse patches
//                Loc/LocC : Locations of Phi/Psi at the old and new times in GB_CRSPHI/CRSCORR
//                C0/C1    : Coefficients of Psi at the old/new times
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_CombinePot( const int NSlot, const int Loc[2], const int LocC[2], const real C0, const real C1 )
{

   if ( NSlot > 0 )
   CUFLU_ELBDM_GhostBlock_CombinePot <<< NSlot, 256, 0, Stream[0] >>>
      ( (real (*)[2][ CUBE(PS1) ])GB_Select( GB_CRSPOT ).d,
        (real (*)   [GB_PACKED_SIZE])GB_Select( GB_CRSPHI +Loc [0] ).d,
        (real (*)   [GB_PACKED_SIZE])GB_Select( GB_CRSPHI +Loc [1] ).d,
        (real (*)   [GB_PACKED_SIZE])GB_Select( GB_CRSCORR+LocC[0] ).d,
        (real (*)   [GB_PACKED_SIZE])GB_Select( GB_CRSCORR+LocC[1] ).d,
        C0, C1 );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

} // FUNCTION : CUAPI_GhostBlock_CombinePot



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_GetGroupArray
// Description :  Return the host array to store the indices of the patch groups in a batch
//
// Parameter   :  Solver  : 0/1 --> fluid/Poisson solver
//                ArrayID : Index of the double buffer
//-------------------------------------------------------------------------------------------------------
int *CUAPI_GhostBlock_GetGroupArray( const int Solver, const int ArrayID )
{

   if ( d_GB_Group[Solver] == NULL )
   {
      const size_t Size = sizeof(int)*( ( Solver == 0 ) ? FLU_GPU_NPGROUP : POT_GPU_NPGROUP );

      for (int t=0; t<2; t++)
      CUDA_CHECK_ERROR(  cudaMallocHost( (void**)&h_GB_Group[Solver][t], Size )  );
      CUDA_CHECK_ERROR(  cudaMalloc    ( (void**)&d_GB_Group[Solver],    Size )  );
   }

   return h_GB_Group[Solver][ArrayID];

} // FUNCTION : CUAPI_GhostBlock_GetGroupArray



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Interpolate
// Description :  Launch the interpolation of all ghost blocks and wait for the results
//
// Note        :  1. The interpolation matrix and the coefficients of the Hermite interpolation in time are passed by value
//                   --> they reside in the constant memory and can be used directly by the arithmetic instructions
//
// Parameter   :  NCF      : Number of ghost blocks
//                Weight   : Target time normalized to 0/1 at the old/new times
//                EtaDt    : ELBDM_ETA*dt, with dt the evolution time-step between the old and new times
//                Kin      : 0.5*EtaDt/(ELBDM_ETA*dh)^2
//                KDK      : Whether the KDK scheme is adopted
//                Others   : See CUFLU_ELBDM_GhostBlock_InterpolatePsi/Pot()
//                Psi/Dens/Pot : Compute the wave function/density/potential
//                FaFluid  : The parent level uses the fluid scheme --> the host array GB_BAD labels unphysical results
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_Interpolate( const int NCF, const int Block0, const int IntTime, const double Weight, const double EtaDt,
                                   const double Kin, const bool KDK, const real WO, const real WN, const bool Quad,
                                   const bool Psi, const bool Dens, const bool Pot, const bool FaFluid )
{

   if ( Psi || Pot )    UseWork( GB_BLK,  true );
   if ( Dens )          UseWork( GB_DENS, true );

   real       (*d_Blk   )[3]   [ CUBE(PS1) ] = (real (*)[3]   [ CUBE(PS1) ])GB_Select( GB_BLK ).d;
   real       (*d_Dens  )      [ CUBE(PS1) ] = (real (*)      [ CUBE(PS1) ])GB_Select( GB_DENS ).d;
   const real (*d_CrsPsi)[2][2][ CUBE(PS1) ] = (real (*)[2][2][ CUBE(PS1) ])GB_Select( GB_CRSPSI ).d;
   const real (*d_CrsPot)[2]   [ CUBE(PS1) ] = (real (*)[2]   [ CUBE(PS1) ])GB_Select( GB_CRSPOT ).d;
   const int  (*d_Nbr   )[27]                = (int  (*)[27]               )GB_Select( GB_NBR ).d;
   const int  (*d_CF    )[2]                 = (int  (*)[2]                )GB_Select( GB_CF ).d;

   if ( NCF > 0  &&  ( Psi || Dens )  &&  FaFluid )
   {
      GB_Matrix_t Matrix;

      memcpy( Matrix.M, CUAPI_GhostBlock_Host( GB_MATRIX ), sizeof(Matrix.M) );

      CUFLU_ELBDM_GhostBlock_InterpolateFluid <<< NCF, 144, 0, Stream[0] >>>
         ( ( Psi )?d_Blk:NULL, ( Dens )?d_Dens:NULL, (int*)GB_Select( GB_BAD ).d, d_CrsPsi, d_Nbr, d_CF, Matrix, Block0, WO, WN, GhostBlock_BlkWave );

      CUDA_CHECK_ERROR(  cudaMemcpyAsync( CUAPI_GhostBlock_Host( GB_BAD ), GB_Select( GB_BAD ).d, NCF*sizeof(int),
                                          cudaMemcpyDeviceToHost, Stream[0] )  );
   }

   if ( NCF > 0  &&  ( Psi || Dens )  &&  !FaFluid )
   {
      GB_Matrix_t  Matrix;
      GB_Hermite_t Hermite;

      memcpy( Matrix.M, CUAPI_GhostBlock_Host( GB_MATRIX ), sizeof(Matrix.M) );

//    see ELBDM_HermiteInTime()
      const double h      = Weight;
      const double RotO_O = ( KDK ) ? h - 0.5*h*h : h*(1.0-h);       // phase of the old data at the target time
      const double RotO_N = ( KDK ) ?     0.5*h*h : h*h;             // = EtaDt*( RotO_O*PotO + RotO_N*PotN )
      const double Diff_O = ( KDK ) ? 0.5         : 0.0;             // phase difference between the old and new data
      const double Diff_N = ( KDK ) ? 0.5         : 1.0;

      Hermite.H  [0]    = 1.0 - h*h*( 3.0 - 2.0*h );
      Hermite.H  [1]    =       h*h*( 3.0 - 2.0*h );
      Hermite.D  [0]    =  h*(1.0-h)*(1.0-h)*Kin;
      Hermite.D  [1]    = -h*h*(1.0-h)*Kin;
      Hermite.Rot[0][0] = EtaDt*Diff_O;
      Hermite.Rot[0][1] = EtaDt*Diff_N;
      Hermite.Rot[1][0] = EtaDt*( RotO_O - Diff_O );
      Hermite.Rot[1][1] = EtaDt*( RotO_N - Diff_N );
      Hermite.EtaDt     = EtaDt;
      Hermite.Weight    = h;

      CUFLU_ELBDM_GhostBlock_InterpolatePsi <<< NCF, 144, 0, Stream[0] >>>
         ( ( Psi )?d_Blk:NULL, ( Dens )?d_Dens:NULL, (real (*)[2][2][GB_PACKED_SIZE])GB_Select( GB_CRSWAVE ).d, d_CrsPot, d_Nbr, d_CF, Matrix, Hermite, Block0, IntTime );
   }

   if ( NCF > 0  &&  Pot )
      CUFLU_ELBDM_GhostBlock_InterpolatePot <<< NCF, 128, 0, Stream[0] >>>
         ( d_Blk, d_CrsPot, d_Nbr, d_CF, Block0, WO, WN, Quad );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

   CUAPI_Synchronize();

} // FUNCTION : CUAPI_GhostBlock_Interpolate



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Poisson
// Description :  Solve the Poisson equation in the patch groups listed in GB_GROUP
//
// Note        :  1. For OPT__GHOST_BLOCK = 3. All input data must be on GPU already (see ELBDM_GhostBlock_Poisson)
//                2. The results of the n-th patch group in the list are stored in the n-th group of eight elements in GB_NEWPOT
//                   (both host and device)
//
// Parameter   :  NPG      : Number of patch groups
//                Const    : (Coefficient in front of the RHS in the Poisson eq.)*dh^2
//                KickCorr : Solve the correction of OPT__ELBDM_KICK_CORR, with GB_KICKSRC as the source term
//                Result   : Host array to store the results; NULL --> GB_NEWPOT
//                Download : Copy the results to the host and wait for them. Otherwise only store them in the device array GB_NEWPOT
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_Poisson( const int NPG, const real Const, const bool KickCorr, real *Result, const bool Download )
{

   UseWork( ( GhostBlock_OldPot ) ? GB_OLDPOT : GB_BLK,     false );
   UseWork( ( KickCorr          ) ? GB_KICKSRC : GB_DENS,   false );
   UseWork( GB_NEWPOT, true );

#  if ( RHO_NXT == 16 )
   real       (*d_NewPot)      [ CUBE(PS1)     ] = (real (*)      [ CUBE(PS1)     ])GB_Select( GB_NEWPOT ).d;
   const real (*d_OldPot)      [ CUBE(PS1)     ] = (real (*)      [ CUBE(PS1)     ])GB_Select( ( GhostBlock_OldPot ) ? GB_OLDPOT  : GB_BLK  ).d;
   const real (*d_Dens  )      [ CUBE(PS1)     ] = (real (*)      [ CUBE(PS1)     ])GB_Select( ( KickCorr          ) ? GB_KICKSRC : GB_DENS ).d;
   const real (*d_CrsPot)[2]   [ CUBE(PS1)     ] = (real (*)[2]   [ CUBE(PS1)     ])GB_Select( GB_CRSPOT ).d;
   const int  (*d_Table )[64]                    = (int  (*)[64]                   )GB_Select( GB_TABLE  ).d;
   const int  (*d_Nbr   )[27]                    = (int  (*)[27]                   )GB_Select( GB_NBR    ).d;
   const int   *d_Group                          = (int   *                        )GB_Select( GB_GROUP  ).d;
   const int   *d_LocalPos                       = (int   *                        )GB_Select( GB_LOCALPOS ).d;

   if ( NPG > 0 )
   CUPOT_ELBDM_GhostBlock_Solve <<< 8*NPG, SQR(RHO_NXT), 0, Stream[0] >>>
      ( d_NewPot, d_Group, d_LocalPos, d_Table, d_OldPot, ( GhostBlock_OldPot ) ? 1 : 3, ( GhostBlock_OldPot ) ? 0 : 2, d_Dens,
        d_CrsPot, d_Nbr, GhostBlock_NPatch, GhostBlock_PotPara[0], GhostBlock_PotPara[1], GhostBlock_PotPara[2],
        GhostBlock_PotPara[3], GhostBlock_PotPara[4], Const );

   if ( NPG > 0  &&  Download )
   CUDA_CHECK_ERROR(  cudaMemcpyAsync( ( Result == NULL ) ? CUAPI_GhostBlock_Host( GB_NEWPOT, (size_t)8*NPG*CUBE(PS1)*sizeof(real) ) : Result, d_NewPot, (size_t)8*NPG*CUBE(PS1)*sizeof(real),
                                       cudaMemcpyDeviceToHost, Stream[0] )  );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

   if ( Download )   CUAPI_Synchronize();
#  endif // #if ( RHO_NXT == 16 )

} // FUNCTION : CUAPI_GhostBlock_Poisson



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_KickSource
// Description :  Launch CUPOT_ELBDM_GhostBlock_KickSource() for all blocks listed in GB_BLKLIST
//
// Parameter   :  NBlock  : Number of blocks
//                NPatch  : Number of patches (real + buffer)
//                WO/WN   : Weights of the coarse potential at the old/new times
//                AveDens : Background density
//                Const   : (Coefficient in front of the RHS in the Poisson eq.)*dh^2
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_KickSource( const int NBlock, const int NPatch, const real WO, const real WN, const real AveDens,
                                  const double Const, const double dh )
{

   UseWork( GB_NEWPOT,  false );
   UseWork( GB_DENS,    false );
   UseWork( GB_KICKSRC, true  );

   if ( NBlock > 0 )
   CUPOT_ELBDM_GhostBlock_KickSource <<< NBlock, 256, 0, Stream[0] >>>
      ( (real (*)      [ CUBE(PS1) ])GB_Select( GB_KICKSRC ).d,
        (int   *                    )GB_Select( GB_BLKLIST ).d,
        (real (*)      [ CUBE(PS1) ])GB_Select( GB_NEWPOT  ).d,
        (real (*)      [ CUBE(PS1) ])GB_Select( GB_DENS    ).d,
        (real (*)[2]   [ CUBE(PS1) ])GB_Select( GB_CRSPOT  ).d,
        (real (*)      [ CUBE(PS1) ])GB_Select( GB_CRSDENS ).d,
        (int  (*)[27]               )GB_Select( GB_BLKNBR  ).d,
        (int  (*)[27]               )GB_Select( GB_NBR     ).d,
        (int  (*)[2]                )GB_Select( GB_CF      ).d,
        (int   *                    )GB_Select( GB_LOCALPOS).d,
        NPatch, WO, WN, AveDens, (real)( 1.0/12.0/dh ), (real)( -2.0/SQR(dh)/24.0/16.0 ), (real)( 1.0/Const ) );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

// GB_CRSPOT will be overwritten afterwards
   CUAPI_Synchronize();

// second equation
   GB_WorkSecond = true;
   SetWork();

} // FUNCTION : CUAPI_GhostBlock_KickSource



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Free
// Description :  Free memory
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_Free()
{

   CUAPI_Synchronize();

   if ( CUAPI_GhostBlock_ShareWork() )
      for (int t=0; t<GB_NWORK; t++)   GB_Memory[ GB_WorkID[t] ].d = NULL;

   for (int t=0; t<3; t++)    GB_WorkUser[t] = -1;

   GB_WorkSlot   = 0;
   GB_WorkSecond = false;

   for (int t=0; t<GB_NARRAY+GB_NLVARRAY*NLEVEL; t++)
   {
      if ( GB_Memory[t].h != NULL )  CUDA_CHECK_ERROR(  cudaFreeHost( GB_Memory[t].h )  );
      if ( GB_Memory[t].d != NULL )  CUDA_CHECK_ERROR(  cudaFree    ( GB_Memory[t].d )  );

      GB_Memory[t].h    = NULL;
      GB_Memory[t].HostSize = 0;
      GB_Memory[t].d    = NULL;
      GB_Memory[t].Size = 0;
      GB_Memory[t].Used = 0;
   }

   for (int t=0; t<GB_NBuffer; t++)
   {
      if ( GB_Buffer[t] == NULL )   continue;

      CUDA_CHECK_ERROR(  cudaFreeHost    ( GB_Buffer     [t] )  );
      CUDA_CHECK_ERROR(  cudaEventDestroy( GB_BufferEvent[t] )  );

      GB_Buffer[t] = NULL;
   }

   for (int s=0; s<2; s++)
   {
      if ( d_GB_Group[s] == NULL )  continue;

      for (int t=0; t<2; t++)
      CUDA_CHECK_ERROR(  cudaFreeHost( h_GB_Group[s][t] )  );
      CUDA_CHECK_ERROR(  cudaFree    ( d_GB_Group[s]    )  );

      d_GB_Group[s] = NULL;
   }

} // FUNCTION : CUAPI_GhostBlock_Free



#endif // #if ( defined GPU  &&  MODEL == ELBDM  &&  defined GRAVITY  &&  FLU_GHOST_SIZE == PS1 )
