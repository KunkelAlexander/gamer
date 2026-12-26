#include "CUAPI.h"
#include "CUFLU.h"
#include "CUPOT.h"

#if ( defined GPU  &&  MODEL == ELBDM  &&  defined GRAVITY  &&  FLU_GHOST_SIZE == PS1 )


// data layout: see CUFLU_ELBDM_GhostBlock.cu
__global__ void CUFLU_ELBDM_GhostBlock_InterpolatePsi( real g_Blk[][3][ CUBE(PS1) ], real g_Dens[][ CUBE(PS1) ],
                                                       const real g_CrsPsi[][2][2][ CUBE(PS1) ], const real g_CrsPot[][2][ CUBE(PS1) ],
                                                       const int g_Nbr[][27], const int g_CF[][2], const GB_Matrix_t Matrix,
                                                       const GB_Hermite_t Hermite, const int Block0, const int IntTime );
__global__ void CUFLU_ELBDM_GhostBlock_InterpolatePot( real g_Blk[][3][ CUBE(PS1) ], const real g_CrsPot[][2][ CUBE(PS1) ],
                                                       const int g_Nbr[][27], const int g_CF[][2], const int Block0,
                                                       const real WO, const real WN, const bool Quad );

void CUAPI_Synchronize();

extern cudaStream_t *Stream;


// host (pinned) and device arrays, whose sizes depend on the number of patches and increase if necessary
struct GB_Array_t
{
   void  *h, *d;
   size_t Size;
};

static GB_Array_t GB_Array[ GB_NARRAY ] = { };

// indices of the patch groups in the current batch [ double buffering ]
static int *h_GB_Group[2][2] = { { NULL, NULL }, { NULL, NULL } };   // [0/1: fluid/Poisson solver][ArrayID]
int        *d_GB_Group[2]    = { NULL, NULL };




//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Allocate
// Description :  Make sure that the host and device arrays are large enough
//
// Note        :  1. The size is increased by 25% more than necessary to avoid frequent memory allocation
//
// Parameter   :  ID    : Target array (GB_BLK, ...)
//                NByte : Required size
//
// Return      :  true/false : success/not enough memory
//-------------------------------------------------------------------------------------------------------
bool CUAPI_GhostBlock_Allocate( const int ID, const size_t NByte )
{

   GB_Array_t &A = GB_Array[ID];

   if ( NByte <= A.Size )  return true;

   CUAPI_Synchronize();

   if ( A.h != NULL )   CUDA_CHECK_ERROR(  cudaFreeHost( A.h )  );
   if ( A.d != NULL )   CUDA_CHECK_ERROR(  cudaFree    ( A.d )  );

   A.h    = NULL;
   A.d    = NULL;
   A.Size = 0;

   for (int t=0; t<2; t++)
   {
      const size_t Size = ( t == 0 ) ? NByte + NByte/4 : NByte;

      if ( cudaMalloc( &A.d, Size ) == cudaSuccess )
      {
         if ( cudaMallocHost( &A.h, Size ) == cudaSuccess )
         {
            A.Size = Size;
            cudaGetLastError();
            return true;
         }

         cudaFree( A.d );
      }

      A.h = NULL;
      A.d = NULL;
      cudaGetLastError();   // reset the error status
   }

   return false;

} // FUNCTION : CUAPI_GhostBlock_Allocate



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Host/Device
// Description :  Return the pointers of the host and device arrays
//-------------------------------------------------------------------------------------------------------
void *CUAPI_GhostBlock_Host  ( const int ID )  {  return GB_Array[ID].h;  }
void *CUAPI_GhostBlock_Device( const int ID )  {  return GB_Array[ID].d;  }



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Send
// Description :  Copy a segment of an array from host to device
//
// Parameter   :  ID     : Target array
//                Offset : Offset in bytes
//                NByte  : Number of bytes
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_Send( const int ID, const size_t Offset, const size_t NByte )
{

   if ( NByte > 0 )
   CUDA_CHECK_ERROR(  cudaMemcpyAsync( (char*)GB_Array[ID].d + Offset, (char*)GB_Array[ID].h + Offset, NByte,
                                       cudaMemcpyHostToDevice, Stream[0] )  );

} // FUNCTION : CUAPI_GhostBlock_Send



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
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_Interpolate( const int NCF, const int Block0, const int IntTime, const double Weight, const double EtaDt,
                                   const double Kin, const bool KDK, const real WO, const real WN, const bool Quad,
                                   const bool Psi, const bool Dens, const bool Pot )
{

   real       (*d_Blk   )[3]   [ CUBE(PS1) ] = (real (*)[3]   [ CUBE(PS1) ])GB_Array[GB_BLK   ].d;
   real       (*d_Dens  )      [ CUBE(PS1) ] = (real (*)      [ CUBE(PS1) ])GB_Array[GB_DENS  ].d;
   const real (*d_CrsPsi)[2][2][ CUBE(PS1) ] = (real (*)[2][2][ CUBE(PS1) ])GB_Array[GB_CRSPSI].d;
   const real (*d_CrsPot)[2]   [ CUBE(PS1) ] = (real (*)[2]   [ CUBE(PS1) ])GB_Array[GB_CRSPOT].d;
   const int  (*d_Nbr   )[27]                = (int  (*)[27]               )GB_Array[GB_NBR   ].d;
   const int  (*d_CF    )[2]                 = (int  (*)[2]                )GB_Array[GB_CF    ].d;

   if ( NCF > 0  &&  ( Psi || Dens ) )
   {
      GB_Matrix_t  Matrix;
      GB_Hermite_t Hermite;

      memcpy( Matrix.M, GB_Array[GB_MATRIX].h, sizeof(Matrix.M) );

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
         ( ( Psi )?d_Blk:NULL, ( Dens )?d_Dens:NULL, d_CrsPsi, d_CrsPot, d_Nbr, d_CF, Matrix, Hermite, Block0, IntTime );
   }

   if ( NCF > 0  &&  Pot )
      CUFLU_ELBDM_GhostBlock_InterpolatePot <<< NCF, 128, 0, Stream[0] >>>
         ( d_Blk, d_CrsPot, d_Nbr, d_CF, Block0, WO, WN, Quad );

   CUDA_CHECK_ERROR(  cudaGetLastError()  );

   CUAPI_Synchronize();

} // FUNCTION : CUAPI_GhostBlock_Interpolate



//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_GhostBlock_Free
// Description :  Free memory
//-------------------------------------------------------------------------------------------------------
void CUAPI_GhostBlock_Free()
{

   CUAPI_Synchronize();

   for (int t=0; t<GB_NARRAY; t++)
   {
      if ( GB_Array[t].h != NULL )  CUDA_CHECK_ERROR(  cudaFreeHost( GB_Array[t].h )  );
      if ( GB_Array[t].d != NULL )  CUDA_CHECK_ERROR(  cudaFree    ( GB_Array[t].d )  );

      GB_Array[t].h    = NULL;
      GB_Array[t].d    = NULL;
      GB_Array[t].Size = 0;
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
