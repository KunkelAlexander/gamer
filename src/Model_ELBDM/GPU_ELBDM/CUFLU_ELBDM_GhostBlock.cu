#include "CUFLU.h"
#include "CUPOT.h"

// Matrix_Solve()
#define MATRIX_SOLVE_ONLY
#include "../../SelfGravity/CPU_Poisson/CPU_PoissonSolver_Matrix.cpp"

#if ( defined GPU  &&  MODEL == ELBDM  &&  defined GRAVITY  &&  FLU_GHOST_SIZE == PS1 )


// GPU kernels for OPT__GHOST_BLOCK = 2 (see ELBDM_GhostBlock.cpp and CUAPI_GhostBlock.cu)
//
// Data layout
//    Blk    [block ][3][8^3]    : real part, imaginary part, and potential of the patches (block < NPatch) and ghost blocks
//                                 (block >= NPatch) on the target level at the beginning of the step
//    Dens   [block ]   [8^3]    : density at the end of the step
//    Table  [group ][64]        : block indices of the 4^3 blocks of a patch group including ghost zones
//    CrsPsi [slot  ][2][2][8^3] : real and imaginary parts of coarse patches at two times (0/1: old/new)
//    CrsPot [slot  ][2][8^3]    : potential               of coarse patches at two times
//    Nbr    [center][27]        : slots of a coarse patch and its 26 siblings (centers < number of groups: father patches)
//    CF     [block ][2]         : center and octant of a ghost block

#define GB_CRS_GHOST  4
#define GB_CRS_NXT    12
#define GB_FLU_REF    ( ( 5*GB_CRS_NXT + 5 )*GB_CRS_NXT + 5 )   // central cell of the coarse region of a ghost block
#define GB_N          32                                 // PS2 + 2*8
#define GB_POT_NXT    ( PS1 + 2*( RHO_GHOST_SIZE+1 ) )   // potential including the boundary layer of the matrix Poisson solver




//-------------------------------------------------------------------------------------------------------
// Function    :  GB_CoarseIdx
// Description :  Locate a cell in the 12^3 coarse region around an octant of a coarse patch
//
// Parameter   :  ijk : Cell indices in the region
//                Oct : Octant
//                Nbr : Slots of the coarse patch and its siblings
//
// Return      :  Slot : Slot of the coarse patch
//                Cell : Cell index in the coarse patch
//-------------------------------------------------------------------------------------------------------
__device__ static __forceinline__
void GB_CoarseIdx( const int i, const int j, const int k, const int Oct, const int Nbr[27], int &Slot, int &Cell )
{

   const int gi = i + PS1 - GB_CRS_GHOST + 4*( Oct      & 1 );
   const int gj = j + PS1 - GB_CRS_GHOST + 4*( (Oct>>1) & 1 );
   const int gk = k + PS1 - GB_CRS_GHOST + 4*( (Oct>>2) & 1 );

   Slot = Nbr[ ( (gk/PS1)*3 + gj/PS1 )*3 + gi/PS1 ];
   Cell = ( (gk%PS1)*PS1 + gj%PS1 )*PS1 + gi%PS1;

} // FUNCTION : GB_CoarseIdx



// second derivative (times dh^2) along one direction of the 12^3 coarse region
// --> same stencils as ELBDM_SecondDerivative() in InterpolateGhostZone.cpp: 8th order in the center and one-sided at the edges
__constant__ const real GB_D2[GB_CRS_NXT][GB_CRS_NXT] = {
#define C( a, b )  (real)( (a)/(b) )
   { C( 15.0,   4.0), C(-77.0,   6.0), C(107.0,   6.0), C(-13.0,   1.0), C( 61.0,  12.0), C(  -5.0,   6.0), 0, 0, 0, 0, 0, 0 },
   { C(  5.0,   6.0), C( -5.0,   4.0), C( -1.0,   3.0), C(  7.0,   6.0), C( -1.0,   2.0), C(   1.0,  12.0), 0, 0, 0, 0, 0, 0 },
   { C( -1.0,  12.0), C(  4.0,   3.0), C( -5.0,   2.0), C(  4.0,   3.0), C( -1.0,  12.0), 0, 0, 0, 0, 0, 0, 0 },
   { C(  1.0,  90.0), C( -3.0,  20.0), C(  3.0,   2.0), C(-49.0,  18.0), C(  3.0,   2.0), C(  -3.0,  20.0), C(1.0, 90.0), 0, 0, 0, 0, 0 },
   { C( -1.0, 560.0), C(  8.0, 315.0), C( -1.0,   5.0), C(  8.0,   5.0), C(-205.0, 72.0), C(   8.0,   5.0), C(-1.0, 5.0), C(8.0, 315.0),
     C( -1.0, 560.0), 0, 0, 0 },
   { 0, C( -1.0, 560.0), C(  8.0, 315.0), C( -1.0,   5.0), C(  8.0,   5.0), C(-205.0, 72.0), C(   8.0,   5.0), C(-1.0, 5.0), C(8.0, 315.0),
     C( -1.0, 560.0), 0, 0 },
   { 0, 0, C( -1.0, 560.0), C(  8.0, 315.0), C( -1.0,   5.0), C(  8.0,   5.0), C(-205.0, 72.0), C(   8.0,   5.0), C(-1.0, 5.0), C(8.0, 315.0),
     C( -1.0, 560.0), 0 },
   { 0, 0, 0, C( -1.0, 560.0), C(  8.0, 315.0), C( -1.0,   5.0), C(  8.0,   5.0), C(-205.0, 72.0), C(   8.0,   5.0), C(-1.0, 5.0), C(8.0, 315.0),
     C( -1.0, 560.0) },
   { 0, 0, 0, 0, 0, C(1.0, 90.0), C(  -3.0,  20.0), C(  3.0,   2.0), C(-49.0,  18.0), C(  3.0,   2.0), C( -3.0,  20.0), C(  1.0,  90.0) },
   { 0, 0, 0, 0, 0, 0, 0, C( -1.0,  12.0), C(  4.0,   3.0), C( -5.0,   2.0), C(  4.0,   3.0), C( -1.0,  12.0) },
   { 0, 0, 0, 0, 0, 0, C(   1.0,  12.0), C( -1.0,   2.0), C(  7.0,   6.0), C( -1.0,   3.0), C( -5.0,   4.0), C(  5.0,   6.0) },
   { 0, 0, 0, 0, 0, 0, C(  -5.0,   6.0), C( 61.0,  12.0), C(-13.0,   1.0), C(107.0,   6.0), C(-77.0,   6.0), C( 15.0,   4.0) }
#undef C
};



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_AddLaplacian
// Description :  Out[] += Coeff * (second derivative of In[] along one direction) in the 12^3 coarse region
//
// Note        :  1. One thread per line; 144 threads
//                2. All loops must be unrolled so that the matrix elements become constants of the instructions
//
// Parameter   :  Dir : 0/1/2 --> x/y/z
//-------------------------------------------------------------------------------------------------------
template <int Dir>
__device__ static __forceinline__
void GB_AddLaplacian( real Out[], const real In[], const real Coeff )
{

   const int Stride = ( Dir == 0 ) ? 1 : ( Dir == 1 ) ? GB_CRS_NXT : SQR(GB_CRS_NXT);
   const int S1     = ( Dir == 0 ) ? GB_CRS_NXT : 1;
   const int S2     = ( Dir == 2 ) ? GB_CRS_NXT : SQR(GB_CRS_NXT);

   for (int t=threadIdx.x; t<SQR(GB_CRS_NXT); t+=blockDim.x)
   {
      const int Start = ( t%GB_CRS_NXT )*S1 + ( t/GB_CRS_NXT )*S2;
      real Line[GB_CRS_NXT];

#     pragma unroll
      for (int i=0; i<GB_CRS_NXT; i++)    Line[i] = In[ Start + i*Stride ];

#     pragma unroll
      for (int o=0; o<GB_CRS_NXT; o++)
      {
         real Sum = (real)0.0;

#        pragma unroll
         for (int i=0; i<GB_CRS_NXT; i++)
            if ( GB_D2[o][i] != (real)0.0 )  Sum += GB_D2[o][i]*Line[i];

         Out[ Start + o*Stride ] += Coeff*Sum;
      }
   }

   __syncthreads();

} // FUNCTION : GB_AddLaplacian



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_Interpolate
// Description :  Interpolate 12 coarse cells to the central 8 fine cells along one direction
//
// Note        :  1. Two fields in Array[]; one thread per line
//                2. The results are stored in the first 8 cells of each line
//
// Parameter   :  Dir : 0/1/2 --> x/y/z; must be called in this order
//-------------------------------------------------------------------------------------------------------
template <int Dir>
__device__ static __forceinline__
void GB_Interpolate( real Array[][ CUBE(GB_CRS_NXT) ], const GB_Matrix_t &Matrix )
{

   const int N1     = ( Dir == 0 ) ? GB_CRS_NXT : PS1;                                    // number of lines
   const int N2     = ( Dir == 2 ) ? PS1        : GB_CRS_NXT;
   const int Stride = ( Dir == 0 ) ? 1 : ( Dir == 1 ) ? GB_CRS_NXT : SQR(GB_CRS_NXT);
   const int S1     = ( Dir == 0 ) ? GB_CRS_NXT : 1;                                      // strides between lines
   const int S2     = ( Dir == 2 ) ? GB_CRS_NXT : SQR(GB_CRS_NXT);

   for (int t=threadIdx.x; t<2*N1*N2; t+=blockDim.x)
   {
      real *Line = Array[ t/(N1*N2) ] + ( t%N1 )*S1 + ( t%(N1*N2)/N1 )*S2;
      real  In[GB_CRS_NXT];

#     pragma unroll
      for (int i=0; i<GB_CRS_NXT; i++)    In[i] = Line[i*Stride];

#     pragma unroll
      for (int o=0; o<PS1; o++)
      {
         real Sum = (real)0.0;

#        pragma unroll
         for (int i=0; i<GB_CRS_NXT; i++)    Sum += Matrix.M[o][i]*In[i];

         Line[o*Stride] = Sum;
      }
   }

   __syncthreads();

} // FUNCTION : GB_Interpolate



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_Quad
// Description :  Quadratic interpolation of fine cell i along one direction
//
// Parameter   :  In     : Coarse data, where the fine cells 0/1 lie in the coarse cell 1
//                Stride : Index stride of In[]
//                Wgt    : Weights of the left fine cell; reversed for the right one
//-------------------------------------------------------------------------------------------------------
__device__ static __forceinline__
real GB_Quad( const real In[], const int Stride, const int i, const real Wgt[3] )
{

   const real *C    = In + (i/2)*Stride;
   const bool Right = i & 1;

   return ( (Right) ? Wgt[2] : Wgt[0] )*C[0] + Wgt[1]*C[Stride] + ( (Right) ? Wgt[0] : Wgt[2] )*C[2*Stride];

} // FUNCTION : GB_Quad



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_CoarsePot
// Description :  Coarse potential linearly interpolated in time
//-------------------------------------------------------------------------------------------------------
__device__ static __forceinline__
real GB_CoarsePot( const real g_CrsPot[][2][ CUBE(PS1) ], const int i, const int j, const int k, const int Oct, const int Nbr[27],
                   const real WO, const real WN )
{

   int Slot, Cell;
   GB_CoarseIdx( i, j, k, Oct, Nbr, Slot, Cell );

// avoid accessing invalid data at the unnecessary time
   real Pot = (real)0.0;
   if ( WO != (real)0.0 )  Pot += WO*g_CrsPot[Slot][0][Cell];
   if ( WN != (real)0.0 )  Pot += WN*g_CrsPot[Slot][1][Cell];

   return Pot;

} // FUNCTION : GB_CoarsePot



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_InterpolatePsi
// Description :  Wave function of the ghost blocks
//
// Note        :  1. Hermite interpolation in time (see ELBDM_HermiteInTime()) and three matrix multiplications in space
//                2. One block per ghost block; 144 threads (one thread per line of the coarse region)
//                3. Contribution of the old/new time: rotate( Phase, H*Psi + D*i*Laplacian(Psi) )
//                   --> rotate the old contribution by the phase difference, add the new one, and rotate the sum
//                       so that all steps are done in place
//
// Parameter   :  g_Blk    : Array to store the wave function (NULL --> do not store)
//                g_Dens   : Array to store the density       (NULL --> do not store)
//                g_CrsPsi, g_CrsPot, g_Nbr, g_CF : See the top of this file
//                Matrix   : Interpolation matrix
//                Hermite  : Coefficients of the interpolation in time (see CUAPI_GhostBlock_Interpolate())
//                Block0   : Block index of the first ghost block
//                IntTime  : 0/1 --> use the data at the old/new time directly; 2 --> interpolation in time
//-------------------------------------------------------------------------------------------------------
__global__
void CUFLU_ELBDM_GhostBlock_InterpolatePsi( real g_Blk[][3][ CUBE(PS1) ], real g_Dens[][ CUBE(PS1) ],
                                            const real g_CrsPsi[][2][2][GB_PACKED_SIZE], const real g_CrsPot[][2][ CUBE(PS1) ],
                                            const int g_Nbr[][27], const int g_CF[][2], const GB_Matrix_t Matrix,
                                            const GB_Hermite_t Hermite, const int Block0, const int IntTime )
{

   __shared__ real s_Psi[2][ CUBE(GB_CRS_NXT) ];
   __shared__ real s_Crs   [ CUBE(GB_CRS_NXT) ];

   const int  P   = blockIdx.x;
   const int  Oct = g_CF[P][1];
   const int *Nbr = g_Nbr[ g_CF[P][0] ];

#  define COARSE_LOOP( n )                                                                                               \
   for (int n=threadIdx.x, Slot, Cell;                                                                                   \
        n<CUBE(GB_CRS_NXT)  &&                                                                                           \
        ( GB_CoarseIdx( n%GB_CRS_NXT, n/GB_CRS_NXT%GB_CRS_NXT, n/SQR(GB_CRS_NXT), Oct, Nbr, Slot, Cell ), true );        \
        n+=blockDim.x)


// 1. coarse wave function at the target time
   if ( IntTime != 2 )
   {
      COARSE_LOOP( n )
      {
         s_Psi[0][n] = GB_UNPACK( g_CrsPsi[Slot][IntTime][0], Cell );
         s_Psi[1][n] = GB_UNPACK( g_CrsPsi[Slot][IntTime][1], Cell );
      }
   }

   else
   {
      for (int n=threadIdx.x; n<CUBE(GB_CRS_NXT); n+=blockDim.x)
      {
         s_Psi[0][n] = (real)0.0;
         s_Psi[1][n] = (real)0.0;
      }

      for (int t=0; t<2; t++)
      {
//       avoid indexing the parameters by a variable, which would copy them to the slow local memory
         const real H    = ( t == 0 ) ? Hermite.H  [0]    : Hermite.H  [1];
         const real D    = ( t == 0 ) ? Hermite.D  [0]    : Hermite.D  [1];
         const real RotO = ( t == 0 ) ? Hermite.Rot[0][0] : Hermite.Rot[1][0];
         const real RotN = ( t == 0 ) ? Hermite.Rot[0][1] : Hermite.Rot[1][1];

//       real/imaginary parts
         for (int v=0; v<2; v++)
         {
            const real Dv = ( v == 0 ) ? D : -D;

            COARSE_LOOP( n )
            {
               const real Psi = GB_UNPACK( g_CrsPsi[Slot][t][v], Cell );

               s_Crs   [n]  = Psi;
               s_Psi[v][n] += H*Psi;
            }

            __syncthreads();

            GB_AddLaplacian<0>( s_Psi[1-v], s_Crs, Dv );
            GB_AddLaplacian<1>( s_Psi[1-v], s_Crs, Dv );
            GB_AddLaplacian<2>( s_Psi[1-v], s_Crs, Dv );
         }

//       phase rotation
         COARSE_LOOP( n )
         {
            const real PotO  = g_CrsPot[Slot][0][Cell];
            const real PotN  = g_CrsPot[Slot][1][Cell];
            const real Phase = RotO*PotO + RotN*PotN;
            const real Cos_P = COS( Phase );
            const real Sin_P = SIN( Phase );
            const real Re    = Cos_P*s_Psi[0][n] + Sin_P*s_Psi[1][n];
            const real Im    = Cos_P*s_Psi[1][n] - Sin_P*s_Psi[0][n];

            s_Psi[0][n] = Re;
            s_Psi[1][n] = Im;

//          linear interpolation in cells with invalid results
            if ( t == 1 )
            {
               const bool Valid = ( FABS(Hermite.EtaDt*PotO) < (real)10.0 )  &&  ( FABS(Hermite.EtaDt*PotN) < (real)10.0 )  &&
                                  ( FABS(Re) < (real)HUGE_NUMBER )  &&  ( FABS(Im) < (real)HUGE_NUMBER );

               if ( !Valid )
               for (int v=0; v<2; v++)
                  s_Psi[v][n] = ( (real)1.0 - Hermite.Weight )*GB_UNPACK( g_CrsPsi[Slot][0][v], Cell ) + Hermite.Weight*GB_UNPACK( g_CrsPsi[Slot][1][v], Cell );
            }
         }

         __syncthreads();
      } // for (int t=0; t<2; t++)
   } // if ( IntTime != 2 ) ... else ...

   __syncthreads();

#  undef COARSE_LOOP


// 2. interpolation in space along x, y, and z
   GB_Interpolate<0>( s_Psi, Matrix );
   GB_Interpolate<1>( s_Psi, Matrix );
   GB_Interpolate<2>( s_Psi, Matrix );


// 3. store the results
   for (int n=threadIdx.x; n<CUBE(PS1); n+=blockDim.x)
   {
      const int  t  = ( n/SQR(PS1)*GB_CRS_NXT + n/PS1%PS1 )*GB_CRS_NXT + n%PS1;
      const real Re = s_Psi[0][t];
      const real Im = s_Psi[1][t];

      if ( g_Blk != NULL )
      {
         g_Blk[Block0+P][0][n] = Re;
         g_Blk[Block0+P][1][n] = Im;
      }

      if ( g_Dens != NULL )
         g_Dens[Block0+P][n]   = SQR( Re ) + SQR( Im );
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_InterpolatePsi



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_InterpolateFluid
// Description :  Wave function of the ghost blocks next to a fluid level
//
// Note        :  1. Linear interpolation of density and phase in time, and the same matrices in space as
//                   CUFLU_ELBDM_GhostBlock_InterpolatePsi()
//                   --> never unwrap the phase, which can change by any amount between adjacent cells in fast flows
//                2. Subtract the phase of a central cell from all cells to reduce the rounding errors
//                3. Ghost blocks with unphysical results will be computed again by CPU
//
// Parameter   :  g_CrsFlu : Same as g_CrsPsi in CUFLU_ELBDM_GhostBlock_InterpolatePsi() but for density and phase
//                g_Bad    : 1 --> the results are unphysical
//                WO/WN    : Weights of the old/new times
//                Wave     : true/false --> store the wave function/density and phase in g_Blk[]
//                Others   : See CUFLU_ELBDM_GhostBlock_InterpolatePsi()
//-------------------------------------------------------------------------------------------------------
__global__
void CUFLU_ELBDM_GhostBlock_InterpolateFluid( real g_Blk[][3][ CUBE(PS1) ], real g_Dens[][ CUBE(PS1) ], int g_Bad[],
                                              const real g_CrsFlu[][2][2][ CUBE(PS1) ], const int g_Nbr[][27],
                                              const int g_CF[][2], const GB_Matrix_t Matrix, const int Block0,
                                              const real WO, const real WN, const bool Wave )
{

   __shared__ real s_Flu[2][ CUBE(GB_CRS_NXT) ];
   __shared__ real s_Ref;

   const int  P   = blockIdx.x;
   const int  Oct = g_CF[P][1];
   const int *Nbr = g_Nbr[ g_CF[P][0] ];

   if ( threadIdx.x == 0 )    g_Bad[P] = 0;

   for (int n=threadIdx.x; n<CUBE(GB_CRS_NXT); n+=blockDim.x)
   {
      int Slot, Cell;
      GB_CoarseIdx( n%GB_CRS_NXT, n/GB_CRS_NXT%GB_CRS_NXT, n/SQR(GB_CRS_NXT), Oct, Nbr, Slot, Cell );

      for (int v=0; v<2; v++)
      {
//       avoid accessing invalid data at the unnecessary time
         real Sum = (real)0.0;
         if ( WO != (real)0.0 )  Sum += WO*g_CrsFlu[Slot][0][v][Cell];
         if ( WN != (real)0.0 )  Sum += WN*g_CrsFlu[Slot][1][v][Cell];

         s_Flu[v][n] = Sum;
      }

      if ( n == GB_FLU_REF )  s_Ref = s_Flu[1][n];
   }

   __syncthreads();

   for (int n=threadIdx.x; n<CUBE(GB_CRS_NXT); n+=blockDim.x)  s_Flu[1][n] -= s_Ref;

   __syncthreads();

   GB_Interpolate<0>( s_Flu, Matrix );
   GB_Interpolate<1>( s_Flu, Matrix );
   GB_Interpolate<2>( s_Flu, Matrix );

   for (int n=threadIdx.x; n<CUBE(PS1); n+=blockDim.x)
   {
      const int  t    = ( n/SQR(PS1)*GB_CRS_NXT + n/PS1%PS1 )*GB_CRS_NXT + n%PS1;
      const real Dens = s_Flu[0][t];
      const real Phas = s_Flu[1][t] + s_Ref;

      if (  !( Dens >= (real)0.0 )  ||  Phas != Phas  )  g_Bad[P] = 1;

      if ( g_Blk != NULL )
      {
         const real Amp = ( Wave ) ? SQRT( Dens ) : (real)0.0;

         g_Blk[Block0+P][0][n] = ( Wave ) ? Amp*COS( Phas ) : Dens;
         g_Blk[Block0+P][1][n] = ( Wave ) ? Amp*SIN( Phas ) : Phas;
      }

      if ( g_Dens != NULL )   g_Dens[Block0+P][n] = Dens;
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_InterpolateFluid



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_StoreDensity
// Description :  Store the density of the evolved wave function patch by patch for the Poisson solver
//
// Note        :  1. For OPT__GHOST_BLOCK = 3. No need to send the density to GPU again
//                2. One CUDA block per patch group
//
// Parameter   :  g_Dens     : Density of all real patches on the target level; NULL --> skip
//                g_Fluid    : Output of the wave solver
//                g_Group    : Indices of the target patch groups
//                g_LocalPos : Position of each patch in a patch group
//                g_Psi      : Wave function of all real patches on the target level; NULL --> skip
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_StoreDensity( real g_Dens[][ CUBE(PS1) ], const real g_Fluid[][FLU_NOUT][ CUBE(PS2) ],
                                                     const int g_Group[], const int g_LocalPos[], real g_Psi[][2][ CUBE(PS1) ] )
{

   const int PID0 = 8*g_Group[ blockIdx.x ];

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const int i = t%PS1;
      const int j = t/PS1%PS1;
      const int k = t/SQR(PS1);

      for (int LocalID=0; LocalID<8; LocalID++)
      {
         const int  Pos = g_LocalPos[LocalID];
         const int  Idx = ( ( k + ( (Pos>>2)&1 )*PS1 )*PS2 + j + ( (Pos>>1)&1 )*PS1 )*PS2 + i + ( Pos&1 )*PS1;
         const real Re  = g_Fluid[ blockIdx.x ][REAL][Idx];
         const real Im  = g_Fluid[ blockIdx.x ][IMAG][Idx];

         if ( g_Dens != NULL )   g_Dens[ PID0 + LocalID ][t] = Re*Re + Im*Im;

         if ( g_Psi != NULL )
         {
            g_Psi[ PID0 + LocalID ][0][t] = Re;
            g_Psi[ PID0 + LocalID ][1][t] = Im;
         }
      }
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_StoreDensity



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_LoadBlock
// Description :  Set the input data of the wave solver from the results of the previous step
//
// Note        :  1. For OPT__GHOST_BLOCK = 3 with OPT__ELBDM_KICK_CORR
//                2. Wave function: apply the second half-kick of the previous step, which CPU has also done
//                   --> same as KickPatch() in ELBDM_PotSync.cpp
//                3. One CUDA block per patch
//
// Parameter   :  g_Blk     : Wave function and potential of all blocks
//                g_WavePsi : Results of the wave solver in the real patches
//                g_Phi     : Potential without the correction of the kick in all patches
//                g_Corr    : Correction of the kick
//                NReal     : Number of real patches
//                EtaDt     : ELBDM_ETA*time interval of the kick
//                            --> 0: the results already include it
//                COld/CNew : Coefficients of the correction for the kick and for the next step
//                Dens      : Store the density instead of the potential (for CUFLU_ELBDM_GhostBlock_Restrict())
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_LoadBlock( real g_Blk[][3][ CUBE(PS1) ], const real g_WavePsi[][2][ CUBE(PS1) ],
                                                  const real g_Phi[][GB_PACKED_SIZE], const real g_Corr[][GB_PACKED_SIZE], const int NReal,
                                                  const real EtaDt, const real COld, const real CNew, const bool Dens )
{

   const int  B    = blockIdx.x;
   const bool Kick = ( EtaDt != (real)0.0 );

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const real Phi  = ( Kick || !Dens ) ? GB_UNPACK( g_Phi [B], t ) : (real)0.0;
      const real Corr = ( Kick || !Dens ) ? GB_UNPACK( g_Corr[B], t ) : (real)0.0;

      if ( B < NReal )
      {
         real Re = g_WavePsi[B][0][t];
         real Im = g_WavePsi[B][1][t];

//       the density is not affected by the kick
         if ( Dens )    g_Blk[B][2][t] = Re*Re + Im*Im;

         if ( Kick )
         {
            const real Phase = EtaDt*( Phi - COld*Corr );
            const real Cos   = COS( Phase );
            const real Sin   = SIN( Phase );
            const real Tmp   = Cos*Re + Sin*Im;

            Im = Cos*Im - Sin*Re;
            Re = Tmp;
         }

         g_Blk[B][0][t] = Re;
         g_Blk[B][1][t] = Im;
      }

      if ( !Dens )   g_Blk[B][2][t] = Phi - CNew*Corr;
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_LoadBlock



#define GB_RES_GHOST    5                             // same as RG_NGHOST in ELBDM_RestrictGhostZone.cpp
#define GB_RES_NFINE    ( PS2 + 2*GB_RES_GHOST )
#define GB_RES_NPT      12

// 12-point stencil of the wave function: same as C12[] in ELBDM_RestrictGhostZone()
__constant__ const real GB_Res12[GB_RES_NPT] = {
   (real)-3.0318872401063516e-04, (real)+2.9949508511511410e-03, (real)-1.5063784451419458e-02, (real)+5.2697006644247917e-02,
   (real)-1.5561100851759005e-01, (real)+6.1528602423093059e-01, (real)+6.1528602410705502e-01, (real)-1.5561100842444936e-01,
   (real)+5.2697006592704508e-02, (real)-1.5063784431492189e-02, (real)+2.9949508463431953e-03, (real)-3.0318872347066432e-04 };



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_ResCell
// Description :  Value of a fine cell in the region with GB_RES_GHOST ghost cells around a patch group
//
// Parameter   :  v       : 0/1/2 --> real part/imaginary part/density
//                UseDens : v == 2: use the stored density in the patches; otherwise the square of the wave function
//-------------------------------------------------------------------------------------------------------
__device__ static __forceinline__
real GB_ResCell( const real g_Blk[][3][ CUBE(PS1) ], const int *Table, const int NPatch, const bool UseDens,
                 const int v, const int i, const int j, const int k )
{

   const int gi = i + PS1 - GB_RES_GHOST;
   const int gj = j + PS1 - GB_RES_GHOST;
   const int gk = k + PS1 - GB_RES_GHOST;
   const int B  = Table[ ( (gk/PS1)*4 + gj/PS1 )*4 + gi/PS1 ];
   const int C  = ( (gk%PS1)*PS1 + gj%PS1 )*PS1 + gi%PS1;

   if ( v < 2  ||  ( UseDens && B < NPatch ) )  return g_Blk[B][v][C];

   const real Re = g_Blk[B][0][C];
   const real Im = g_Blk[B][1][C];

   return Re*Re + Im*Im;

} // FUNCTION : GB_ResCell



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_ResFlux
// Description :  Mass exchanged across the coarse face f
//
// Parameter   :  Lyr : Sum over the 2x2 transverse cells in all layers of fine cells
//                n   : Index of the transverse father cell
//-------------------------------------------------------------------------------------------------------
__device__ static __forceinline__
double GB_ResFlux( const double Lyr[][ SQR(PS1) ], const int f, const int n )
{

   const double L0    = Lyr[2*f  ][n], L1 = Lyr[2*f+1][n];
   const double R0    = Lyr[2*f+2][n], R1 = Lyr[2*f+3][n];
   const double BoxL  = 0.125*( L0 + L1 );
   const double BoxR  = 0.125*( R0 + R1 );
   const double Limit = 0.15*( ( BoxL < BoxR ) ? BoxL : BoxR );
   const double Diff  = 0.25*( R0 - L1 )/16.0;

   return ( Diff > Limit ) ? Limit : ( Diff < -Limit ) ? -Limit : Diff;

} // FUNCTION : GB_ResFlux



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_Restrict
// Description :  Restrict the density and wave function of a patch group to its father patch
//
// Note        :  1. Same as ELBDM_RestrictGhostZone() with OPT__RESTRICT_GHOST = 2
//                2. One CUDA block per patch group
//                3. Double precision for the density to conserve mass
//
// Parameter   :  g_Out   : Array to store the results
//                          --> father on a wave level : density, real part, imaginary part
//                              father on a fluid level: density, phase
//                g_Blk   : Wave function and density of all blocks
//                g_Table : Block tables
//                NPatch  : Block indices >= NPatch are ghost blocks
//                UseDens : Use the density stored in the patches instead of the square of the wave function
//                FaWave  : Whether the father level uses the wave scheme
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_Restrict( real g_Out[][3][ CUBE(PS1) ], const real g_Blk[][3][ CUBE(PS1) ],
                                                 const int g_Table[][64], const int NPatch, const bool UseDens, const bool FaWave )
{

   const int  P     = blockIdx.x;
   const int *Table = g_Table[P];
   const int  G     = GB_RES_GHOST;
   const int  NF    = GB_RES_NFINE;

   __shared__ double s_Lyr[ PS2+4 ][ SQR(PS1) ];
   __shared__ double s_New[ CUBE(PS1) ];
   __shared__ double s_Rescale;
   __shared__ real   s_Z  [ PS1*GB_RES_NFINE*GB_RES_NFINE ];
   __shared__ real   s_Psi[2][ CUBE(PS1) ];

   real *s_Y = (real*)s_Lyr;                             // reuse the memory


// 1. density
   double Gain = 0.0;                                    // only on thread 0

   for (int d=0; d<3; d++)
   {
//    transverse father cells a/b along the first/second direction other than d
      for (int t=threadIdx.x; t<(PS2+4)*SQR(PS1); t+=blockDim.x)
      {
         const int n = t/SQR(PS1) + G - 2;
         const int a = G + 2*( t%PS1     );
         const int b = G + 2*( t/PS1%PS1 );

         double Sum = 0.0;

         for (int c=0; c<4; c++)
         {
            const int ta = a + ( c&1 );
            const int tb = b + ( c>>1 );

            Sum += (double)GB_ResCell( g_Blk, Table, NPatch, UseDens, 2, ( d == 0 ) ? n  : ta,
                                                                         ( d == 0 ) ? ta : ( d == 1 ) ? n : tb,
                                                                         ( d == 2 ) ? n  : tb );
         }

         s_Lyr[ t/SQR(PS1) ][ t%SQR(PS1) ] = Sum;
      }

      __syncthreads();

      for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
      {
         const int i = t%PS1, j = t/PS1%PS1, k = t/SQR(PS1);
         const int f = ( d == 0 ) ? i : ( d == 1 ) ? j : k;
         const int n = ( d == 0 ) ? k*PS1+j : ( d == 1 ) ? k*PS1+i : j*PS1+i;

         if ( d == 0 )  s_New[t] = 0.125*( s_Lyr[2*f+2][n] + s_Lyr[2*f+3][n] );

         s_New[t] -= GB_ResFlux( s_Lyr, f+1, n ) - GB_ResFlux( s_Lyr, f, n );
      }

//    coarse-fine faces
      if ( threadIdx.x == 0 )
      {
         const int  Stride = ( d == 0 ) ? 1 : ( d == 1 ) ? 4 : 16;
         const int  Center = 16 + 4 + 1;
         const bool Left   = ( Table[ Center -   Stride ] >= NPatch );
         const bool Right  = ( Table[ Center + 2*Stride ] >= NPatch );

         for (int n=0; n<SQR(PS1); n++)
         {
            if ( Left  )   Gain += GB_ResFlux( s_Lyr, 0,   n );
            if ( Right )   Gain -= GB_ResFlux( s_Lyr, PS1, n );
         }
      }

      __syncthreads();
   } // for (int d=0; d<3; d++)

   if ( threadIdx.x == 0 )
   {
      double Mass = 0.0;

      for (int t=0; t<CUBE(PS1); t++)  Mass += s_New[t];

      s_Rescale = ( Mass > 0.0 ) ? ( Mass - Gain )/Mass : 1.0;
   }


// 2. wave function: restriction along z, y, and x
   for (int v=0; v<2; v++)
   {
      for (int t=threadIdx.x; t<PS1*SQR(NF); t+=blockDim.x)
      {
         const int i = t%NF, j = t/NF%NF, k = t/SQR(NF);
         real Sum = (real)0.0;

         for (int c=0; c<GB_RES_NPT; c++)
            Sum += GB_Res12[c]*GB_ResCell( g_Blk, Table, NPatch, UseDens, v, i, j, 2*k+c );

         s_Z[t] = Sum;
      }

      __syncthreads();

      for (int t=threadIdx.x; t<SQR(PS1)*NF; t+=blockDim.x)
      {
         const int i = t%NF, j = t/NF%PS1, k = t/(NF*PS1);
         real Sum = (real)0.0;

         for (int c=0; c<GB_RES_NPT; c++)    Sum += GB_Res12[c]*s_Z[ ( k*NF + 2*j+c )*NF + i ];

         s_Y[t] = Sum;
      }

      __syncthreads();

      for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
      {
         const int i = t%PS1, jk = t/PS1;
         real Sum = (real)0.0;

         for (int c=0; c<GB_RES_NPT; c++)    Sum += GB_Res12[c]*s_Y[ jk*NF + 2*i+c ];

         s_Psi[v][t] = Sum;
      }

      __syncthreads();
   } // for (int v=0; v<2; v++)


// 3. store the results
   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      g_Out[P][0][t] = (real)( s_New[t]*s_Rescale );

      if ( FaWave )
      {
         g_Out[P][1][t] = s_Psi[0][t];
         g_Out[P][2][t] = s_Psi[1][t];
      }

      else
         g_Out[P][1][t] = ATAN2( s_Psi[1][t], s_Psi[0][t] );
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_Restrict



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_Pack
// Description :  Store the data of a patch as 16-bit integers --> see GB_IS_PACKED() in Macro.h
//
// Parameter   :  Out   : Array to store the results
//                s_In  : Original data
//                s_Ext : Shared work array with one element per thread
//-------------------------------------------------------------------------------------------------------
__device__ static __forceinline__
void GB_Pack( real Out[], const real s_In[], real s_Ext[][256] )
{

#  ifdef GB_NO_PACK
   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)   Out[t] = s_In[t];

#  else
   real Min = +HUGE_NUMBER, Max = -HUGE_NUMBER, Invalid = (real)0.0;

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      if ( s_In[t] < Min )          Min     = s_In[t];
      if ( s_In[t] > Max )          Max     = s_In[t];
      if ( s_In[t] != s_In[t] )     Invalid = s_In[t];
   }

   s_Ext[0][ threadIdx.x ] = Min + Invalid;
   s_Ext[1][ threadIdx.x ] = Max;

   __syncthreads();

   if ( threadIdx.x == 0 )
   {
      for (int t=1; t<blockDim.x; t++)
      {
         if ( s_Ext[0][t] < Min )               Min     = s_Ext[0][t];
         if ( s_Ext[1][t] > Max )               Max     = s_Ext[1][t];
         if ( s_Ext[0][t] != s_Ext[0][t] )      Invalid = s_Ext[0][t];
      }

      s_Ext[0][0] = (real)0.5*( Max + Min ) + Invalid;
      s_Ext[1][0] = ( Max - Min )/(real)65534.0;

      Out[ CUBE(PS1)/2     ] = s_Ext[0][0];
      Out[ CUBE(PS1)/2 + 1 ] = s_Ext[1][0];
   }

   __syncthreads();

   const real Offset = s_Ext[0][0];
   const real _Scale = ( s_Ext[1][0] > (real)0.0 ) ? (real)1.0/s_Ext[1][0] : (real)0.0;

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const real Value = FLOOR( ( s_In[t] - Offset )*_Scale + (real)0.5 );

      ( (short *)Out )[t] = ( Value > (real)32767.0 ) ? 32767 : ( Value < (real)-32767.0 ) ? -32767 : (short)Value;
   }
#  endif // #ifdef GB_NO_PACK ... else ...

} // FUNCTION : GB_Pack



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_StorePot
// Description :  Store the results of the Poisson solver in the target patch groups patch by patch
//
// Parameter   :  g_Pot    : Array to store the potential of all patches
//                g_NewPot : Results of the Poisson solver
//                g_Group  : Indices of the target patch groups
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_StorePot( real g_Pot[][GB_PACKED_SIZE], const real g_NewPot[][ CUBE(PS1) ], const int g_Group[] )
{

   __shared__ real s_Pot[ CUBE(PS1) ];
   __shared__ real s_Ext [2][256];

   const int B = blockIdx.x;

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)   s_Pot[t] = g_NewPot[B][t];

   __syncthreads();

   GB_Pack( g_Pot[ 8*g_Group[B/8] + B%8 ], s_Pot, s_Ext );

} // FUNCTION : CUFLU_ELBDM_GhostBlock_StorePot



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_Gather / GatherPsi / GatherDens / CombineDens / Scatter
// Description :  Copy the data of the coarse patches (parent level) required by a level from the arrays of the parent level
//
// Note        :  1. Gather()      : general copy of "NField" continuous blocks with "Size" elements; g_List = NULL --> all blocks
//                2. GatherPsi()   : wave function including the kick exp( -i*EtaDt*( Phi - C*Corr ) )
//                3. GatherDens()  : density = square of the wave function
//                4. CombineDens() : linear interpolation in time
//                   PsiToDens()   : density of all patches from the wave function
//                5. Scatter()     : copy individual blocks to the target indices
//                6. Move()        : copy blocks within the same array
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_Gather( real g_Out[], const real g_In[], const int g_List[],
                                               const int Offset_Out, const int Stride_Out, const int Offset_In, const int Stride_In,
                                               const int NField, const int Size, const int Mode )
{

   const long Out = (long)blockIdx.x*Stride_Out + Offset_Out;
   const long In  = (long)( ( g_List == NULL ) ? blockIdx.x : g_List[ blockIdx.x ] )*Stride_In + Offset_In;

// 1/2: unpack/pack all fields (see GB_IS_PACKED() in Macro.h)
   if ( Mode == 2 )
   {
      __shared__ real s_Data[ CUBE(PS1) ];
      __shared__ real s_Ext [2][256];

      for (int v=0; v<NField; v++)
      {
         for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)   s_Data[t] = g_In[ (In+v)*CUBE(PS1) + t ];

         __syncthreads();

         GB_Pack( g_Out + (Out+v)*GB_PACKED_SIZE, s_Data, s_Ext );

         __syncthreads();
      }
   }

   else if ( Mode == 1 )
      for (int v=0; v<NField; v++)
      for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
         g_Out[ (Out+v)*CUBE(PS1) + t ] = GB_UNPACK( g_In + (In+v)*GB_PACKED_SIZE, t );

   else
      for (int v=0; v<NField; v++)
      for (int t=threadIdx.x; t<Size; t+=blockDim.x)        g_Out[ (Out+v)*Size + t ] = g_In[ (In+v)*Size + t ];

} // FUNCTION : CUFLU_ELBDM_GhostBlock_Gather



__global__ void CUFLU_ELBDM_GhostBlock_GatherPsi( real g_Out[], const real g_Psi[][2][ CUBE(PS1) ],
                                                  const real g_Phi[][GB_PACKED_SIZE], const real g_Corr[][GB_PACKED_SIZE], const int g_List[],
                                                  const int Offset, const int Stride, const real EtaDt, const real C, const bool Pack )
{

   const long Out = (long)blockIdx.x*Stride + Offset;
   const int  P   = g_List[ blockIdx.x ];

   __shared__ real s_Psi[2][ CUBE(PS1) ];
   __shared__ real s_Ext[2][256];

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const real Re = g_Psi[P][0][t];
      const real Im = g_Psi[P][1][t];

      if ( EtaDt == (real)0.0 )
      {
         s_Psi[0][t] = Re;
         s_Psi[1][t] = Im;
      }

      else
      {
         const real Phase = EtaDt*( GB_UNPACK( g_Phi[P], t ) - C*GB_UNPACK( g_Corr[P], t ) );
         const real Cos   = COS( Phase );
         const real Sin   = SIN( Phase );

         s_Psi[0][t] = Cos*Re + Sin*Im;
         s_Psi[1][t] = Cos*Im - Sin*Re;
      }
   }

   for (int v=0; v<2; v++)
   {
      if ( !Pack )
      {
         for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)   g_Out[ (Out+v)*CUBE(PS1) + t ] = s_Psi[v][t];
         continue;
      }

      __syncthreads();

      GB_Pack( g_Out + (Out+v)*GB_PACKED_SIZE, s_Psi[v], s_Ext );
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_GatherPsi



__global__ void CUFLU_ELBDM_GhostBlock_GatherDens( real g_Out[][2][GB_PACKED_SIZE], const real g_Blk[][3][ CUBE(PS1) ], const int g_List[] )
{

   const int B = blockIdx.x;
   const int P = g_List[B];

   __shared__ real s_Dens[ CUBE(PS1) ];
   __shared__ real s_Ext [2][256];

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)   s_Dens[t] = SQR( g_Blk[P][0][t] ) + SQR( g_Blk[P][1][t] );

   __syncthreads();

   GB_Pack( g_Out[B][0], s_Dens, s_Ext );

} // FUNCTION : CUFLU_ELBDM_GhostBlock_GatherDens



__global__ void CUFLU_ELBDM_GhostBlock_CombineDens( real g_Out[][ CUBE(PS1) ], const real g_In[][2][GB_PACKED_SIZE], const real WO, const real WN )
{

   const int B = blockIdx.x;

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
      g_Out[B][t] = ( WO == (real)0.0 ) ? GB_UNPACK( g_In[B][1], t ) :
                    ( WN == (real)0.0 ) ? GB_UNPACK( g_In[B][0], t ) :
                                          WN*GB_UNPACK( g_In[B][1], t ) + WO*GB_UNPACK( g_In[B][0], t );

} // FUNCTION : CUFLU_ELBDM_GhostBlock_CombineDens



__global__ void CUFLU_ELBDM_GhostBlock_PsiToDens( real g_Dens[][ CUBE(PS1) ], const real g_Psi[][2][ CUBE(PS1) ] )
{

   const int B = blockIdx.x;

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)   g_Dens[B][t] = SQR( g_Psi[B][0][t] ) + SQR( g_Psi[B][1][t] );

} // FUNCTION : CUFLU_ELBDM_GhostBlock_PsiToDens



__global__ void CUFLU_ELBDM_GhostBlock_Scatter( real g_Out[], const real g_In[], const int g_List[],
                                                const int Offset, const int Stride, const int NField, const int Size )
{

   const long Out = (long)g_List[ blockIdx.x ]*Stride + Offset;
   const long In  = (long)blockIdx.x*NField;

   for (int v=0; v<NField; v++)
   for (int t=threadIdx.x; t<Size; t+=blockDim.x)  g_Out[ (Out+v)*Size + t ] = g_In[ (In+v)*Size + t ];

} // FUNCTION : CUFLU_ELBDM_GhostBlock_Scatter



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_CoveredDens
// Description :  Add the density only resolved on the finer level to the square of the wave function
//
// Note        :  Same as ELBDM_CoveredDensity()
//
// Parameter   :  g_Dens : Input : density only resolved on the finer level
//                         Output: density
//                g_Psi  : Wave function of all patches
//                g_List : Target patches
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_CoveredDens( real g_Dens[][ CUBE(PS1) ], const real g_Psi[][2][ CUBE(PS1) ], const int g_List[] )
{

   const int B   = blockIdx.x;
   const int PID = g_List[B];

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const real Dens = SQR( g_Psi[PID][0][t] ) + SQR( g_Psi[PID][1][t] );

      g_Dens[B][t] = FMAX( Dens + g_Dens[B][t], (real)0.1*Dens );
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_CoveredDens



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_ScalePsi
// Description :  Multiply the wave function of the target patches by a constant factor
//
// Note        :  Same as ELBDM_MassLedger_FixUp()
//
// Parameter   :  g_Mass  : Sum of the density before and after the operation
//                g_Psi   : Wave function of all patches
//                g_List  : Target patches
//                Rescale : Factor
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_ScalePsi( double g_Mass[][2], real g_Psi[][2][ CUBE(PS1) ], const int g_List[], const double Rescale )
{

   __shared__ double s_Sum[ SQR(PS1) ][2];

   const int B   = blockIdx.x;
   const int PID = g_List[B];
   double Sum0 = 0.0, Sum1 = 0.0;

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      real Re = g_Psi[PID][0][t];
      real Im = g_Psi[PID][1][t];

      Sum0 += (double)( SQR( Re ) + SQR( Im ) );

      if ( Rescale != 1.0 )
      {
         Re = (real)( (double)Re*Rescale );
         Im = (real)( (double)Im*Rescale );

         g_Psi[PID][0][t] = Re;
         g_Psi[PID][1][t] = Im;
      }

      Sum1 += (double)( SQR( Re ) + SQR( Im ) );
   }

   s_Sum[threadIdx.x][0] = Sum0;
   s_Sum[threadIdx.x][1] = Sum1;

   __syncthreads();

   if ( threadIdx.x == 0 )
   {
      for (int n=1; n<(int)blockDim.x; n++)
      {
         Sum0 += s_Sum[n][0];
         Sum1 += s_Sum[n][1];
      }

      g_Mass[B][0] = Sum0;
      g_Mass[B][1] = Sum1;
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_ScalePsi



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_Move
// Description :  Copy patches from g_List[][1] to g_List[][0] within the same array
//
// Note        :  A target must not be the source of any other pair
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_Move( real g_Data[], const int g_List[][2], const int NField, const int Size )
{

   const long Out = (long)g_List[ blockIdx.x ][0]*NField;
   const long In  = (long)g_List[ blockIdx.x ][1]*NField;

   for (int v=0; v<NField; v++)
   for (int t=threadIdx.x; t<Size; t+=blockDim.x)  g_Data[ (Out+v)*Size + t ] = g_Data[ (In+v)*Size + t ];

} // FUNCTION : CUFLU_ELBDM_GhostBlock_Move



#if ( ELBDM_SCHEME == ELBDM_HYBRID )
//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_AssembleFluid / StoreFluid
// Description :  Collect the input arrays of the fluid solver and apply the first half-kick to the phase/store its results
//
// Note        :  Same as CUFLU_ELBDM_GhostBlock_Assemble/StoreDensity() but for the density and phase on fluid levels
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_AssembleFluid( real g_Fluid[][FLU_NIN][ CUBE(HYB_NXT) ], const int g_Group[], const int g_Table[][64],
                                                      const real g_Blk[][3][ CUBE(PS1) ], const real EtaPreKick, const real MinDens )
{

   const int  P     = blockIdx.x;
   const int *Table = g_Table[ g_Group[P] ];
   const int  Disp  = PS1 - HYB_GHOST_SIZE;

   for (int n=threadIdx.x; n<CUBE(HYB_NXT); n+=blockDim.x)
   {
      const int  i    = n%HYB_NXT + Disp, j = n/HYB_NXT%HYB_NXT + Disp, k = n/SQR(HYB_NXT) + Disp;
      const int  B    = Table[ ( (k/PS1)*4 + j/PS1 )*4 + i/PS1 ];
      const int  C    = ( (k%PS1)*PS1 + j%PS1 )*PS1 + i%PS1;
      const real Dens = g_Blk[B][0][C];
      const real Phas = g_Blk[B][1][C];

      g_Fluid[P][0][n] = ( Dens < MinDens ) ? MinDens : Dens;
      g_Fluid[P][1][n] = ( EtaPreKick == (real)0.0 ) ? Phas : Phas - EtaPreKick*g_Blk[B][2][C];
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_AssembleFluid



__global__ void CUFLU_ELBDM_GhostBlock_StoreFluid( real g_Out[][2][ CUBE(PS1) ], const real g_Fluid[][FLU_NIN][ CUBE(PS2) ],
                                                   const int g_Group[], const int g_LocalPos[] )
{

   const int PID0 = 8*g_Group[ blockIdx.x ];

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const int i = t%PS1, j = t/PS1%PS1, k = t/SQR(PS1);

      for (int LocalID=0; LocalID<8; LocalID++)
      {
         const int Pos = g_LocalPos[LocalID];
         const int Idx = ( ( k + ( (Pos>>2)&1 )*PS1 )*PS2 + j + ( (Pos>>1)&1 )*PS1 )*PS2 + i + ( Pos&1 )*PS1;

         for (int v=0; v<2; v++)    g_Out[ PID0 + LocalID ][v][t] = g_Fluid[ blockIdx.x ][v][Idx];
      }
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_StoreFluid
#endif // #if ( ELBDM_SCHEME == ELBDM_HYBRID )



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_MidStore
// Description :  Store the wave function at the beginning of a step after the first half-kick
//
// Note        :  1. Wave levels : store the real and imaginary parts as 16-bit integers (see GB_Pack())
//                2. Fluid levels: store the density and phase in full precision since the phase can cover a large range
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_MidStore( real g_Out[], const real g_Blk[][3][ CUBE(PS1) ], const real EtaDt, const bool Fluid )
{

   const long B = blockIdx.x;

   if ( Fluid )
   {
      for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
      {
         g_Out[ (2*B  )*CUBE(PS1) + t ] = g_Blk[B][0][t];
         g_Out[ (2*B+1)*CUBE(PS1) + t ] = g_Blk[B][1][t] - EtaDt*g_Blk[B][2][t];
      }

      return;
   }

   __shared__ real s_Psi[2][ CUBE(PS1) ];
   __shared__ real s_Ext[2][256];

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const real Re    = g_Blk[B][0][t];
      const real Im    = g_Blk[B][1][t];
      const real Phase = EtaDt*g_Blk[B][2][t];
      const real Cos   = COS( Phase );
      const real Sin   = SIN( Phase );

      s_Psi[0][t] = Cos*Re + Sin*Im;
      s_Psi[1][t] = Cos*Im - Sin*Re;
   }

   for (int v=0; v<2; v++)
   {
      __syncthreads();

      GB_Pack( g_Out + (2*B+v)*GB_PACKED_SIZE, s_Psi[v], s_Ext );
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_MidStore



// second derivative (times dh^2) of the c-th cell along one direction --> same as HermitePatch() and ELBDM_Laplacian() on CPU
// --> OneSided: only use the cells in the same patch
__device__ static __forceinline__
real GB_MidD2( const real *F, const int s, const int c, const bool OneSided )
{

   const int b = ( c < PS1-1-c ) ? c : PS1-1-c;

#  define C( a, b )  (real)( (a)/(b) )
   if ( !OneSided  &&  b > 0 )
      return C(-205.0,72.0)*F[0] + C(8.0,5.0)*( F[s] + F[-s] ) - C(1.0,5.0)*( F[2*s] + F[-2*s] ) + C(8.0,315.0)*( F[3*s] + F[-3*s] )
             - C(1.0,560.0)*( F[4*s] + F[-4*s] );

   if ( !OneSided  ||  b == 3 )
      return C(-49.0,18.0)*F[0] + C(3.0,2.0)*( F[s] + F[-s] ) - C(3.0,20.0)*( F[2*s] + F[-2*s] ) + C(1.0,90.0)*( F[3*s] + F[-3*s] );

   if ( b == 2 )
      return C(-5.0,2.0)*F[0] + C(4.0,3.0)*( F[s] + F[-s] ) - C(1.0,12.0)*( F[2*s] + F[-2*s] );

   const int u = ( c < PS1/2 ) ? s : -s;   // pointing into the patch

   if ( b == 1 )
      return C(5.0,6.0)*F[-u] - C(5.0,4.0)*F[0] - C(1.0,3.0)*F[u] + C(7.0,6.0)*F[2*u] - C(1.0,2.0)*F[3*u] + C(1.0,12.0)*F[4*u];

   return C(15.0,4.0)*F[0] - C(77.0,6.0)*F[u] + C(107.0,6.0)*F[2*u] - (real)13.0*F[3*u] + C(61.0,12.0)*F[4*u] - C(5.0,6.0)*F[5*u];
#  undef C

} // FUNCTION : GB_MidD2



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_MidWave
// Description :  Interpolate the wave function of a level in time in the middle of its step
//
// Note        :  1. Same as Interpolate() in ELBDM_PotSync.cpp: cubic Hermite interpolation with the time derivatives from the
//                   kinetic term
//                2. Either store the density in g_Dens[] or apply a kick and store the wave function in g_Crs[] at both times
//
// Parameter   :  g_Dens   : Density of the target patches (NULL --> store the wave function)
//                g_Crs    : Wave function of the coarse patches required by the finer level
//                g_Old    : Wave function at the beginning of the step after the first half-kick
//                g_New    : Wave function at the end of the step before the second half-kick
//                g_Phi    : Potential
//                g_Corr   : Correction of the potential
//                g_List   : [0]/[1-6]/[7] --> target patch/six nearest siblings/type
//                           --> sibling = -1: not available --> use the outermost cells of the target patch instead
//                           --> type: 0/1/2 --> Hermite/Hermite without using any sibling/linear interpolation of the density
//                H/DK     : Weights of the wave function and i*Laplacian at the beginning/end of the step
//                Weight   : Target time normalized to 0/1 at the beginning/end of the step
//                EtaDt, C : Kick by exp( -i*EtaDt*( Phi - C*Corr ) )
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_MidWave( real g_Dens[][ CUBE(PS1) ], real g_Crs[][2][2][GB_PACKED_SIZE],
                                                const real g_Old[][2][GB_PACKED_SIZE], const real g_New[][2][ CUBE(PS1) ],
                                                const real g_Phi[][GB_PACKED_SIZE], const real g_Corr[][GB_PACKED_SIZE], const int g_List[][8],
                                                const real H0, const real H1, const real DK0, const real DK1, const real Weight,
                                                const real EtaDt, const real C )
{

   const int G    = 3;
   const int N    = PS1 + 2*G;
   const int B    = blockIdx.x;
   const int PID  = g_List[B][0];
   const int Type = g_List[B][7];

   __shared__ real s_F  [2][ (PS1+6)*(PS1+6)*(PS1+6) ];
   __shared__ real s_Psi[2][ CUBE(PS1) ];
   __shared__ real s_Ext[2][256];

   if ( Type == 2 )
   {
      for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
         g_Dens[PID][t] = ( (real)1.0 - Weight )*( SQR( GB_UNPACK( g_Old[PID][0], t ) ) + SQR( GB_UNPACK( g_Old[PID][1], t ) ) )
                        +              Weight  *( SQR( g_New[PID][0][t] ) + SQR( g_New[PID][1][t] ) );
      return;
   }

// 1. collect the data; edges and corners are not required
   for (int v=0; v<2; v++)
   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const int i = t%PS1, j = t/PS1%PS1, k = t/SQR(PS1);

      s_F[v][ ( (k+G)*N + j+G )*N + i+G ] = DK0*GB_UNPACK( g_Old[PID][v], t ) + DK1*g_New[PID][v][t];
   }

   if ( Type == 0 )
   for (int s=0; s<6; s++)
   {
      const bool NoSib  = ( g_List[B][1+s] < 0 );
      const int  SibPID = ( NoSib ) ? PID : g_List[B][1+s];

      for (int v=0; v<2; v++)
      for (int t=threadIdx.x; t<G*SQR(PS1); t+=blockDim.x)
      {
         const int n = t%G, a = t/G%PS1, b = t/(G*PS1);
         const int In  = ( NoSib ) ? ( s%2 )*(PS1-1) :      // position along the target direction in the sibling patch
                         ( s%2 ) ? n : PS1-G+n;
         const int Out = ( s%2 ) ? G+PS1+n : n;
         int CellI, CellO;

         if      ( s/2 == 0 ) {  CellI = ( b*PS1 + a )*PS1 + In;   CellO = ( (b+G)*N + a+G )*N + Out;  }
         else if ( s/2 == 1 ) {  CellI = ( b*PS1 + In )*PS1 + a;   CellO = ( (b+G)*N + Out )*N + a+G;  }
         else                 {  CellI = ( In*PS1 + b )*PS1 + a;   CellO = ( Out*N + b+G )*N + a+G;    }

         s_F[v][CellO] = DK0*GB_UNPACK( g_Old[SibPID][v], CellI ) + DK1*g_New[SibPID][v][CellI];
      }
   }

   __syncthreads();


// 2. results
   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const int i = t%PS1, j = t/PS1%PS1, k = t/SQR(PS1);
      const int c = ( (k+G)*N + j+G )*N + i+G;
      real Lap[2];

      for (int v=0; v<2; v++)
         Lap[v] = GB_MidD2( s_F[v]+c, 1, i, Type==1 ) + GB_MidD2( s_F[v]+c, N, j, Type==1 ) + GB_MidD2( s_F[v]+c, N*N, k, Type==1 );

      const real Re = H0*GB_UNPACK( g_Old[PID][0], t ) + H1*g_New[PID][0][t] - Lap[1];
      const real Im = H0*GB_UNPACK( g_Old[PID][1], t ) + H1*g_New[PID][1][t] + Lap[0];

      if ( g_Dens != NULL )   g_Dens[PID][t] = SQR( Re ) + SQR( Im );
      else
      {
         const real Phase = EtaDt*( GB_UNPACK( g_Phi[PID], t ) - C*GB_UNPACK( g_Corr[PID], t ) );
         const real Cos   = COS( Phase );
         const real Sin   = SIN( Phase );

         s_Psi[0][t] = Cos*Re + Sin*Im;
         s_Psi[1][t] = Cos*Im - Sin*Re;
      }
   }

   if ( g_Dens == NULL )
   for (int m=0; m<2; m++)
   for (int v=0; v<2; v++)
   {
      __syncthreads();

      GB_Pack( g_Crs[B][m][v], s_Psi[v], s_Ext );
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_MidWave



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_MidFluid
// Description :  Same as CUFLU_ELBDM_GhostBlock_MidWave() but for the fluid levels: linear interpolation of the density and phase
//
// Note        :  g_Old/g_New[][0/1] = density/phase
//
// Parameter   :  g_Dens   : Psi == false --> density of the target patches
//                           Psi == true  --> density at the target time, which includes the finer level (NULL --> not available)
//                Psi      : Store the density and the phase including a kick in g_Crs[] at both times
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_MidFluid( real g_Dens[][ CUBE(PS1) ], real g_Crs[][2][2][ CUBE(PS1) ],
                                                 const real g_Old[][2][ CUBE(PS1) ], const real g_New[][2][ CUBE(PS1) ],
                                                 const real g_Phi[][GB_PACKED_SIZE], const real g_Corr[][GB_PACKED_SIZE], const int g_List[][8],
                                                 const real Weight, const bool Psi, const real EtaDt, const real C )
{

   const int  B   = blockIdx.x;
   const int  PID = g_List[B][0];
   const real WO  = (real)1.0 - Weight;

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const real Dens = WO*g_Old[PID][0][t] + Weight*g_New[PID][0][t];

      if ( !Psi )    g_Dens[PID][t] = Dens;
      else
      {
         const real Phase = WO*g_Old[PID][1][t] + Weight*g_New[PID][1][t] - EtaDt*( GB_UNPACK( g_Phi[PID], t ) - C*GB_UNPACK( g_Corr[PID], t ) );

         for (int m=0; m<2; m++)
         {
            g_Crs[B][m][0][t] = ( g_Dens == NULL ) ? Dens : g_Dens[PID][t];
            g_Crs[B][m][1][t] = Phase;
         }
      }
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_MidFluid



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_MidRestrict
// Description :  Replace the density of the refined patches by the average density of the finer level
//
// Parameter   :  g_Son    : Density of the son patches
//                g_SonPsi : Wave function of the son patches (NULL --> g_Son[] stores all of them)
//                           --> g_Son[] only stores the patches whose density is not the square of the wave function
//                g_List   : [0]/[1-8]/[9-16] --> target patch/its sons sorted by their positions/their indices in g_Son[] (<0: not stored)
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_MidRestrict( real g_Dens[][ CUBE(PS1) ], const real g_Son[][ CUBE(PS1) ], const real g_SonPsi[][2][ CUBE(PS1) ],
                                                    const int g_List[][17] )
{

   const int H   = PS1/2;
   const int B   = blockIdx.x;
   const int PID = g_List[B][0];

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const int i = t%PS1, j = t/PS1%PS1, k = t/SQR(PS1);
      const int Son    = i/H + 2*( j/H ) + 4*( k/H );
      const int SonPID = g_List[B][1+Son];
      const int SonIdx = ( g_SonPsi == NULL ) ? SonPID : g_List[B][9+Son];
      const int n      = ( 2*( k%H )*PS1 + 2*( j%H ) )*PS1 + 2*( i%H );
      real Sum = (real)0.0;

      for (int c=0; c<8; c++)
      {
         const int m = n + ( ( c>>2 )*PS1 + ((c>>1)&1) )*PS1 + (c&1);

         Sum += ( SonIdx >= 0 ) ? g_Son[SonIdx][m] : SQR( g_SonPsi[SonPID][0][m] ) + SQR( g_SonPsi[SonPID][1][m] );
      }

      g_Dens[PID][t] = (real)0.125*Sum;
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_MidRestrict



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_Average
// Description :  Average the density over 2^3 cells: same as AverageDensity() in ELBDM_PotSync.cpp
//
// Parameter   :  g_Out  : [0/1] --> density at the beginning/end of the step
//                g_Blk  : Wave function at the beginning of the step (NULL --> only compute the density at the end of the step)
//                g_Dens : Density at the end of the step (NULL --> use the square of g_Psi[])
//                g_Psi  : Wave function at the end of the step
//                g_List : Target patches
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_Average( real g_Out[][2][ CUBE(PS1/2) ], const real g_Blk[][3][ CUBE(PS1) ],
                                                const real g_Dens[][ CUBE(PS1) ], const real g_Psi[][2][ CUBE(PS1) ],
                                                const int g_List[] )
{

   const int B   = blockIdx.x;
   const int PID = g_List[B];
   const int H   = PS1/2;

   for (int t=threadIdx.x; t<CUBE(H); t+=blockDim.x)
   {
      const int i = 2*( t%H ), j = 2*( t/H%H ), k = 2*( t/SQR(H) );

      real Old = (real)0.0, New = (real)0.0;

      for (int c=0; c<8; c++)
      {
         const int n = ( ( k + (c>>2) )*PS1 + j + ((c>>1)&1) )*PS1 + i + (c&1);

         New += ( g_Dens != NULL ) ? g_Dens[PID][n] : SQR( g_Psi[PID][0][n] ) + SQR( g_Psi[PID][1][n] );

         if ( g_Blk != NULL )    Old += SQR( g_Blk[PID][0][n] ) + SQR( g_Blk[PID][1][n] );
      }

      g_Out[B][0][t] = (real)0.125*Old;
      g_Out[B][1][t] = (real)0.125*New;
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_Average



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_UpdateFar
// Description :  Add the change of the parent-level potential: same as AddParentChange() in ELBDM_PotSync.cpp
//
// Parameter   :  g_Phi   : Potential of all patches
//                g_New   : Parent-level potential at the new time
//                g_Old   : Parent-level potential at the old time (NULL --> g_New stores the change of the potential without packing)
//                g_List  : [0/1/2-9] --> target patch/its octant in the father patch/indices in g_New of the nearest parent patches
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_UpdateFar( real g_Phi[][GB_PACKED_SIZE], const real g_New[], const real g_Old[][GB_PACKED_SIZE],
                                                  const int g_List[][10] )
{

   const int  C         = PS1/2 + 2;
   const int *List      = g_List[ blockIdx.x ];
   const int  PID       = List[0];
   const real Wgt[2][3] = { { (real)+5.0/(real)32.0, (real)+30.0/(real)32.0, (real)-3.0/(real)32.0 },
                            { (real)-3.0/(real)32.0, (real)+30.0/(real)32.0, (real)+5.0/(real)32.0 } };

   __shared__ real s_Crs[ (PS1/2+2)*(PS1/2+2)*(PS1/2+2) ];
   __shared__ real s_Z  [ PS1*(PS1/2+2)*(PS1/2+2) ];
   __shared__ real s_Y  [ PS1*PS1*(PS1/2+2) ];
   __shared__ real s_Phi[ CUBE(PS1) ];
   __shared__ real s_Ext[2][256];

   for (int t=threadIdx.x; t<CUBE(C); t+=blockDim.x)
   {
      const int m[3] = { t%C, t/C%C, t/SQR(C) };
      int c[3], n = 0;

      for (int d=0; d<3; d++)
      {
         c[d] = ( (List[1]>>d)&1 )*(PS1/2) + m[d] - 1 + PS1;

         if ( c[d]/PS1 != 1 )    n |= (1<<d);
      }

      const int Cell = ( (c[2]%PS1)*PS1 + c[1]%PS1 )*PS1 + c[0]%PS1;

      const long P   = List[2+n];

      s_Crs[t] = ( g_Old == NULL ) ? g_New[ P*CUBE(PS1) + Cell ] :
                                     GB_UNPACK( g_New + P*GB_PACKED_SIZE, Cell ) - GB_UNPACK( g_Old[P], Cell );
   }

   __syncthreads();

   for (int t=threadIdx.x; t<PS1*SQR(C); t+=blockDim.x)
   {
      const int ji = t%SQR(C), k = t/SQR(C), kk = k/2;

      s_Z[t] = Wgt[k%2][0]*s_Crs[ kk*SQR(C) + ji ] + Wgt[k%2][1]*s_Crs[ (kk+1)*SQR(C) + ji ] + Wgt[k%2][2]*s_Crs[ (kk+2)*SQR(C) + ji ];
   }

   __syncthreads();

   for (int t=threadIdx.x; t<SQR(PS1)*C; t+=blockDim.x)
   {
      const int i = t%C, j = t/C%PS1, k = t/(C*PS1), jj = j/2;

      s_Y[t] = Wgt[j%2][0]*s_Z[ ( k*C + jj )*C + i ] + Wgt[j%2][1]*s_Z[ ( k*C + jj+1 )*C + i ] + Wgt[j%2][2]*s_Z[ ( k*C + jj+2 )*C + i ];
   }

   __syncthreads();

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const int i = t%PS1, kj = t/PS1, ii = i/2;

      s_Phi[t] = GB_UNPACK( g_Phi[PID], t ) + Wgt[i%2][0]*s_Y[ kj*C + ii ] + Wgt[i%2][1]*s_Y[ kj*C + ii+1 ] + Wgt[i%2][2]*s_Y[ kj*C + ii+2 ];
   }

   __syncthreads();

   GB_Pack( g_Phi[PID], s_Phi, s_Ext );

} // FUNCTION : CUFLU_ELBDM_GhostBlock_UpdateFar



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_Extrapolate
// Description :  Extrapolate the correction of the kick in time: same as in ELBDM_KickCorr_Solve()
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_Extrapolate( real g_New[][GB_PACKED_SIZE], const real g_1[][GB_PACKED_SIZE], const real g_0[][GB_PACKED_SIZE],
                                                    const real Weight )
{

   const int B = blockIdx.x;

   __shared__ real s_Corr[ CUBE(PS1) ];
   __shared__ real s_Ext [2][256];

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const real C1 = GB_UNPACK( g_1[B], t );
      const real C0 = GB_UNPACK( g_0[B], t );

      s_Corr[t] = C1 + Weight*( C1 - C0 );
   }

   __syncthreads();

   GB_Pack( g_New[B], s_Corr, s_Ext );

} // FUNCTION : CUFLU_ELBDM_GhostBlock_Extrapolate



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_PackFlux
// Description :  Collect the fluxes at the coarse-fine boundaries
//
// Parameter   :  g_List : 9*(patch group) + (index of the flux plane)
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_PackFlux( real g_Out[][NFLUX_TOTAL][ SQR(PS2) ], const real g_Flux[][9][NFLUX_TOTAL][ SQR(PS2) ],
                                                 const int g_List[] )
{

   const int B = blockIdx.x;

   for (int v=0; v<NFLUX_TOTAL; v++)
   for (int t=threadIdx.x; t<SQR(PS2); t+=blockDim.x)    g_Out[B][v][t] = g_Flux[ g_List[B]/9 ][ g_List[B]%9 ][v][t];

} // FUNCTION : CUFLU_ELBDM_GhostBlock_PackFlux



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_WaveError
// Description :  Predict the resolution error of the wave function --> same as ELBDM_WaveError_Prepare() and ELBDM_WaveError_Sibling()
//
// Note        :  The stencil only requires the nearest blocks along x, y, z
//
// Parameter   :  g_Out      : [0/1/2-27] --> error/sum of the density/error in the cells within Buffer cells from each sibling patch
//                g_Blk      : Wave function of all blocks
//                g_Table    : Indices of the 4^3 blocks of all patch groups
//                g_LocalPos : Position of each patch in the patch group
//                Tap        : Stencil
//                Buffer     : See ELBDM_WaveError_Sibling()
//-------------------------------------------------------------------------------------------------------
struct GB_Tap_t {  double W[9];  };

__global__ void CUFLU_ELBDM_GhostBlock_WaveError( float g_Out[][28], const real g_Blk[][3][ CUBE(PS1) ], const int g_Table[][64],
                                                  const int g_LocalPos[], const GB_Tap_t Tap, const int NTap, const int Buffer )
{

   const int NThread = 64;
   const int B       = blockIdx.x;
   const int Pos     = g_LocalPos[ B%8 ];
   const int T0      = 21 + ( Pos&1 ) + 4*( (Pos>>1)&1 ) + 16*( (Pos>>2)&1 );   // target patch in the table
   const int TStr[3] = { 1, 4, 16 };
   const int CStr[3] = { 1, PS1, SQR(PS1) };

// sibling directions along each axis: 0/1/2 --> left/center/right
   const int SibDir[26] = { 12, 14, 10, 16,  4, 22,  9, 11, 15, 17,  1,  7, 19, 25,  3, 21,  5, 23,  0,  2,  6,  8, 18, 20, 24, 26 };

   __shared__ double s_Sum[28][64];

   double Sum[28];
   for (int m=0; m<28; m++)   Sum[m] = 0.0;

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const int c[3] = { t%PS1, t/PS1%PS1, t/SQR(PS1) };
      double Err = 0.0, Mass = 0.0;

      for (int v=0; v<2; v++)
      {
         const double Psi = g_Blk[ g_Table[B/8][T0] ][v][t];

         Mass += Psi*Psi;

         for (int d=0; d<3; d++)
         {
            const int Left  = g_Table[B/8][ T0-TStr[d] ];
            const int Right = g_Table[B/8][ T0+TStr[d] ];
            const int Self  = g_Table[B/8][ T0 ];
            double S = Tap.W[0]*Psi;

            for (int n=1; n<NTap; n++)
            {
               const int  p = c[d] + n, q = c[d] - n;
               const real R = ( p <  PS1 ) ? g_Blk[Self][v][ t + n*CStr[d] ] : g_Blk[Right][v][ t + (n-PS1)*CStr[d] ];
               const real L = ( q >= 0   ) ? g_Blk[Self][v][ t - n*CStr[d] ] : g_Blk[Left ][v][ t - (n-PS1)*CStr[d] ];

               S += Tap.W[n]*( (double)R + (double)L );
            }

            Err += S*S;
         }
      }

      Sum[0] += Err;
      Sum[1] += Mass;

//    distance to the sibling patches
      int Near[3][3];
      for (int d=0; d<3; d++)
      {
         Near[d][0] = ( c[d] <  Buffer     );
         Near[d][1] = 1;
         Near[d][2] = ( c[d] >= PS1-Buffer );
      }

      for (int s=0; s<26; s++)
         if ( Near[0][ SibDir[s]%3 ]  &&  Near[1][ SibDir[s]/3%3 ]  &&  Near[2][ SibDir[s]/9 ] )   Sum[2+s] += Err;
   } // for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)

   for (int m=0; m<28; m++)   s_Sum[m][ threadIdx.x ] = Sum[m];

   __syncthreads();

   for (int m=threadIdx.x; m<28; m+=blockDim.x)
   {
      double Tot = 0.0;
      for (int t=0; t<blockDim.x; t++)    Tot += s_Sum[m][t];

      g_Out[B][m] = (float)Tot;
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_WaveError



// monotonic slope --> same as Int_CQuadratic()
__device__ static __forceinline__
real GB_Slope( const real L, const real C, const real R, const real MonoCoeff )
{

   real Slope  = (real)0.125*( R - L );
   real LSlope = (real)0.25 *( C - L );
   real RSlope = (real)0.25 *( R - C );

   if (  !( LSlope*RSlope > (real)0.0 )  )   return (real)0.0;

   const real Sign = ( LSlope < (real)0.0 ) ? (real)-1.0 : (real)1.0;

   Slope  *= Sign;
   LSlope *= Sign;
   RSlope *= Sign;

   if ( LSlope < RSlope )  LSlope *= MonoCoeff;
   else                    RSlope *= MonoCoeff;

   Slope = FMIN( LSlope, Slope );
   Slope = FMIN( RSlope, Slope );

   return Sign*Slope;

} // FUNCTION : GB_Slope



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_InterpolateDens
// Description :  Interpolate the density of the ghost blocks --> same as Int_CQuadratic() (INT_CQUAD)
//
// Parameter   :  g_Dens    : Density of all blocks
//                g_Crs     : Density of the coarse patches
//                g_Nbr     : Indices of the coarse patches around each center
//                g_CF      : Center and octant of each ghost block
//                Block0    : Index of the first ghost block in g_Dens[]
//                MonoCoeff : See Int_CQuadratic()
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_InterpolateDens( real g_Dens[][ CUBE(PS1) ], const real g_Crs[][ CUBE(PS1) ], const int g_Nbr[][27],
                                                        const int g_CF[][2], const int Block0, const real MonoCoeff )
{

   const int C  = PS1/2 + 2;
   const int B  = blockIdx.x;
   const int *Nbr = g_Nbr[ g_CF[B][0] ];
   const int Oct  = g_CF[B][1];

   __shared__ real s_C[ (PS1/2+2)*(PS1/2+2)*(PS1/2+2) ];
   __shared__ real s_X[ PS1*(PS1/2+2)*(PS1/2+2) ];
   __shared__ real s_Y[ PS1*PS1*(PS1/2+2) ];

   for (int t=threadIdx.x; t<CUBE(C); t+=blockDim.x)
   {
      int Slot, Cell;

      GB_CoarseIdx( t%C+GB_CRS_GHOST-1, t/C%C+GB_CRS_GHOST-1, t/SQR(C)+GB_CRS_GHOST-1, Oct, Nbr, Slot, Cell );

      s_C[t] = g_Crs[Slot][Cell];
   }

   __syncthreads();

   for (int t=threadIdx.x; t<SQR(C)*PS1/2; t+=blockDim.x)
   {
      const int  i = t%(PS1/2), kj = t/(PS1/2);
      const real *P    = s_C + kj*C + i+1;
      const real Slope = GB_Slope( P[-1], P[0], P[1], MonoCoeff );

      s_X[ kj*PS1 + 2*i   ] = P[0] - Slope;
      s_X[ kj*PS1 + 2*i+1 ] = P[0] + Slope;
   }

   __syncthreads();

   for (int t=threadIdx.x; t<C*(PS1/2)*PS1; t+=blockDim.x)
   {
      const int  i = t%PS1, j = t/PS1%(PS1/2), k = t/(PS1*PS1/2);
      const real *P    = s_X + ( k*C + j+1 )*PS1 + i;
      const real Slope = GB_Slope( P[-PS1], P[0], P[PS1], MonoCoeff );

      s_Y[ ( k*PS1 + 2*j   )*PS1 + i ] = P[0] - Slope;
      s_Y[ ( k*PS1 + 2*j+1 )*PS1 + i ] = P[0] + Slope;
   }

   __syncthreads();

   for (int t=threadIdx.x; t<SQR(PS1)*PS1/2; t+=blockDim.x)
   {
      const int  ji = t%SQR(PS1), k = t/SQR(PS1);
      const real *P    = s_Y + (k+1)*SQR(PS1) + ji;
      const real Slope = GB_Slope( P[-SQR(PS1)], P[0], P[SQR(PS1)], MonoCoeff );

      g_Dens[Block0+B][ (2*k  )*SQR(PS1) + ji ] = P[0] - Slope;
      g_Dens[Block0+B][ (2*k+1)*SQR(PS1) + ji ] = P[0] + Slope;
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_InterpolateDens



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_MaxPot
// Description :  Maximum absolute value of the potential including the correction of the kick in each patch
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_MaxPot( real g_Max[], const real g_Phi[][GB_PACKED_SIZE], const real g_Corr[][GB_PACKED_SIZE],
                                               const int g_Mask[], const real Coeff )
{

   __shared__ real s_Max[ SQR(PS1) ];

   const int B = blockIdx.x;
   real Max = (real)0.0;

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const int Oct = t%PS1/4 + 2*( t/PS1%PS1/4 ) + 4*( t/SQR(PS1)/4 );

      if (  !( g_Mask[B] & (1<<Oct) )  )  continue;

      const real Pot = FABS( GB_UNPACK( g_Phi[B], t ) - Coeff*GB_UNPACK( g_Corr[B], t ) );
      if ( Pot > Max )  Max = Pot;
   }

   s_Max[ threadIdx.x ] = Max;

   __syncthreads();

   if ( threadIdx.x == 0 )
   {
      for (int t=1; t<blockDim.x; t++)    if ( s_Max[t] > Max )   Max = s_Max[t];

      g_Max[B] = Max;
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_MaxPot



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_CombinePot
// Description :  Potential of the coarse patches at the old and new times including the correction of the kick
//
// Parameter   :  g_CrsPot  : Array to store the results
//                g_Phi0/1  : Potential without the correction at the old/new times
//                g_Corr0/1 : Correction ...
//                C0/1      : Coefficients of the correction ...
//-------------------------------------------------------------------------------------------------------
__global__ void CUFLU_ELBDM_GhostBlock_CombinePot( real g_CrsPot[][2][ CUBE(PS1) ], const real g_Phi0[][GB_PACKED_SIZE],
                                                   const real g_Phi1[][GB_PACKED_SIZE], const real g_Corr0[][GB_PACKED_SIZE],
                                                   const real g_Corr1[][GB_PACKED_SIZE], const real C0, const real C1 )
{

   const int n = blockIdx.x;

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      g_CrsPot[n][0][t] = GB_UNPACK( g_Phi0[n], t ) - C0*GB_UNPACK( g_Corr0[n], t );
      g_CrsPot[n][1][t] = GB_UNPACK( g_Phi1[n], t ) - C1*GB_UNPACK( g_Corr1[n], t );
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_CombinePot



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_InterpolatePot
// Description :  Potential of the ghost blocks
//
// Note        :  1. Linear interpolation in time and (conservative) quadratic interpolation in space
//
// Parameter   :  WO/WN : Weights of the old/new times
//                Quad  : true/false --> INT_QUAD/INT_CQUAD
//-------------------------------------------------------------------------------------------------------
__global__
void CUFLU_ELBDM_GhostBlock_InterpolatePot( real g_Blk[][3][ CUBE(PS1) ], const real g_CrsPot[][2][ CUBE(PS1) ],
                                            const int g_Nbr[][27], const int g_CF[][2], const int Block0,
                                            const real WO, const real WN, const bool Quad )
{

   const int  P   = blockIdx.x;
   const int  Oct = g_CF[P][1];
   const int *Nbr = g_Nbr[ g_CF[P][0] ];

// weights of the left fine cell; reversed for the right one
   const real Wgt[3] = { ( Quad ) ? (real)( +5.0/32.0) : (real)+0.125, ( Quad ) ? (real)(+30.0/32.0) : (real)1.0,
                         ( Quad ) ? (real)( -3.0/32.0) : (real)-0.125 };

   const int NC = PS1/2 + 2;     // number of coarse cells along each direction
   const int C0 = GB_CRS_GHOST - 1;

   __shared__ real s_X0[NC*NC*NC], s_X1[NC*NC*PS1], s_X2[NC*PS1*PS1];

// coarse potential at the target time
   for (int n=threadIdx.x; n<NC*NC*NC; n+=blockDim.x)
      s_X0[n] = GB_CoarsePot( g_CrsPot, C0+n%NC, C0+n/NC%NC, C0+n/(NC*NC), Oct, Nbr, WO, WN );
   __syncthreads();

// interpolation along x, y, and z
   for (int n=threadIdx.x; n<NC*NC*PS1; n+=blockDim.x)
      s_X1[n] = GB_Quad( s_X0 + n/PS1*NC, 1, n%PS1, Wgt );
   __syncthreads();

   for (int n=threadIdx.x; n<NC*PS1*PS1; n+=blockDim.x)
      s_X2[n] = GB_Quad( s_X1 + n/SQR(PS1)*NC*PS1 + n%PS1, PS1, n/PS1%PS1, Wgt );
   __syncthreads();

   for (int n=threadIdx.x; n<CUBE(PS1); n+=blockDim.x)
      g_Blk[Block0+P][2][n] = GB_Quad( s_X2 + n%SQR(PS1), SQR(PS1), n/SQR(PS1), Wgt );

} // FUNCTION : CUFLU_ELBDM_GhostBlock_InterpolatePot



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDM_GhostBlock_Assemble
// Description :  Collect the input data of the fluid solver including ghost zones and apply the first half-kick of the KDK scheme
//
// Parameter   :  g_Fluid    : Input array of the fluid solver
//                g_Group    : Indices of the target patch groups
//                g_Table    : Block tables
//                g_Blk      : Data of all blocks
//                EtaPreKick : ELBDM_ETA*dt of the half-kick
//-------------------------------------------------------------------------------------------------------
__global__
void CUFLU_ELBDM_GhostBlock_Assemble( real g_Fluid[][FLU_NIN][ CUBE(FLU_NXT) ], const int g_Group[], const int g_Table[][64],
                                      const real g_Blk[][3][ CUBE(PS1) ], const real EtaPreKick )
{

   const int  P     = blockIdx.x;
   const int *Table = g_Table[ g_Group[P] ];

   for (int n=threadIdx.x; n<CUBE(GB_N); n+=blockDim.x)
   {
      const int  i  = n%GB_N, j = n/GB_N%GB_N, k = n/SQR(GB_N);
      const int  B  = Table[ ( (k/PS1)*4 + j/PS1 )*4 + i/PS1 ];
      const int  C  = ( (k%PS1)*PS1 + j%PS1 )*PS1 + i%PS1;
      const real Re = g_Blk[B][0][C];
      const real Im = g_Blk[B][1][C];

      if ( EtaPreKick == (real)0.0 )
      {
         g_Fluid[P][0][n] = Re;
         g_Fluid[P][1][n] = Im;
      }

      else
      {
         const real Phase = EtaPreKick*g_Blk[B][2][C];
         const real Cos_P = COS( Phase );
         const real Sin_P = SIN( Phase );

         g_Fluid[P][0][n] = Cos_P*Re + Sin_P*Im;
         g_Fluid[P][1][n] = Cos_P*Im - Sin_P*Re;
      }
   }

} // FUNCTION : CUFLU_ELBDM_GhostBlock_Assemble



#if ( RHO_NXT == 16 )
//-------------------------------------------------------------------------------------------------------
// Function    :  CUPOT_ELBDM_GhostBlock_Source
// Description :  Source term of the matrix Poisson solver (POT_STENCIL_ORDER = 6), including the boundary potential
//
// Note        :  1. Same as PrepareSource() and Poi_Matrix_PrepareRHS() in Poi_MatrixSolver.cpp in a step with WarmStart
//                2. One block per patch
//
// Parameter   :  g_Rho       : Array to store the source term
//                g_Group     : Indices of the target patch groups
//                g_LocalPos  : Position (x + 2*y + 4*z) of the eight patches in a patch group
//                g_OldPot    : Potential at the previous step
//                OldStride   : The potential of block B is stored in g_OldPot[ B*OldStride + OldOffset ]
//                g_Dens      : Density at the target time
//                NPatch      : Block indices >= NPatch are ghost blocks
//                WO/WN[2]    : Weights of the coarse potential at the old/new times for the [target time/previous step]
//                RhoSubtract : Background density
//                Const       : (Coefficient in front of the RHS in the Poisson eq.)*dh^2
//-------------------------------------------------------------------------------------------------------
__device__ static __forceinline__
void GB_Source( real Rho[], const int g_Group[], const int g_LocalPos[],
                                    const int g_Table[][64], const real g_OldPot[][ CUBE(PS1) ], const int OldStride,
                                    const int OldOffset, const real g_Dens[][ CUBE(PS1) ],
                                    const real g_CrsPot[][2][ CUBE(PS1) ], const int g_Nbr[][27], const int NPatch,
                                    const real WO0, const real WN0, const real WO1, const real WN1,
                                    const real RhoSubtract, const real Const )
{

   const int  P     = blockIdx.x;
   const int  Group = g_Group[P/8];
   const int  Pos   = g_LocalPos[P%8];                   // also the octant of the father patch
   const int *Table = g_Table[Group];
   const int *Nbr   = g_Nbr  [Group];
   const int  Cr0[3] = { (  Pos      & 1 )*PS1 + PS1 - RHO_GHOST_SIZE,     // first cell of the source term in the patch group
                         ( (Pos>>1)  & 1 )*PS1 + PS1 - RHO_GHOST_SIZE,     // including ghost zones
                         ( (Pos>>2)  & 1 )*PS1 + PS1 - RHO_GHOST_SIZE };


// 1. density filter
//    --> work on one xy plane at a time and only store the five planes covered by the stencil in shared memory
//        F1/F2/E --> sum of the 6 nearest cells/6 second nearest cells along the axes/12 cells along the edges
   {
   const int ND = RHO_NXT + 4;
   __shared__ real s_Rho[5][ SQR(ND) ];

   for (int k=-4; k<RHO_NXT; k++)
   {
//    load the plane k+2
      for (int n=threadIdx.x; n<SQR(ND); n+=blockDim.x)
      {
         const int gi = Cr0[0] + n%ND - 2;
         const int gj = Cr0[1] + n/ND - 2;
         const int gk = Cr0[2] + k    + 2;

         s_Rho[ (k+4)%5 ][n] = g_Dens[ Table[ ( (gk/PS1)*4 + gj/PS1 )*4 + gi/PS1 ] ][ ( (gk%PS1)*PS1 + gj%PS1 )*PS1 + gi%PS1 ];
      }

      __syncthreads();

      if ( k < 0 )   continue;

      for (int n=threadIdx.x; n<SQR(RHO_NXT); n+=blockDim.x)
      {
         const int   t  = ( n/RHO_NXT + 2 )*ND + n%RHO_NXT + 2;
         const real *M2 = s_Rho[ (k  )%5 ] + t;
         const real *M1 = s_Rho[ (k+1)%5 ] + t;
         const real *Z0 = s_Rho[ (k+2)%5 ] + t;
         const real *P1 = s_Rho[ (k+3)%5 ] + t;
         const real *P2 = s_Rho[ (k+4)%5 ] + t;

         const real C  = Z0[0];
         const real F1 = Z0[-1] + Z0[1] + Z0[  -ND] + Z0[  ND] + M1[0] + P1[0];
         const real F2 = Z0[-2] + Z0[2] + Z0[-2*ND] + Z0[2*ND] + M2[0] + P2[0];
         const real E  = Z0[-ND-1] + Z0[-ND+1] + Z0[ND-1] + Z0[ND+1]
                       + M1[-1] + M1[1] + M1[-ND] + M1[ND] + P1[-1] + P1[1] + P1[-ND] + P1[ND];

         const real Lap   = (real)( 4.0/3.0 )*F1 - (real)( 1.0/12.0 )*F2 - (real)7.5*C;
         const real Quad  = F2 - (real)4.0*F1 + (real)18.0*C;
         const real Mixed = E  - (real)4.0*F1 + (real)12.0*C;

         Rho[ k*SQR(RHO_NXT) + n ] = C - RhoSubtract + (real)( 1.0/12.0 )*Lap + (real)( 1.0/360.0 )*Quad
                                        + (real)( 2.0/360.0 + 1.0/180.0 )*Mixed;
      }

      __syncthreads();
   } // for (int k=-4; k<RHO_NXT; k++)
   }


// 2. boundary potential
//    --> work on one face at a time: interpolate the coarse potential along the normal direction and then within the face
//    with sibling patches   : potential of the sibling patch in the previous step + change of the parent level since then
//    without sibling patches: parent level
//    --> s_F0/s_F1[0/1]: coarse potential without/with sibling patches
   {
   const int  B      = GB_POT_NXT;
   const int  NC     = GB_CRS_NXT;
   const int  Shift  = POT_GHOST_SIZE % 2;
   const real Wgt[3] = { (real)( +5.0/32.0), (real)(+30.0/32.0), (real)( -3.0/32.0) };

   __shared__ real s_F0[2][ SQR(NC) ], s_F1[2][ NC*B ], s_F2[ SQR(B) ];

// unrolled so that the directions are known at compile time
#  pragma unroll
   for (int d0=0; d0<3; d0++)                                     // normal direction
   for (int Side=0; Side<2; Side++)
   {
      const int d1 = ( d0 == 0 ) ? 1 : 0;                         // directions within the face
      const int d2 = ( d0 == 2 ) ? 1 : 2;
      const int f0 = ( Side ) ? B-1 : 0;                          // index of the face
      const int c0 = ( f0 + Shift )/2;
      const bool r = ( f0 + Shift ) & 1;

      for (int n=threadIdx.x; n<2*SQR(NC); n+=blockDim.x)
      {
         const int  v  = n/SQR(NC);
         const real WO = ( v == 0 ) ? WO0 : WO0 - WO1;
         const real WN = ( v == 0 ) ? WN0 : WN0 - WN1;
         int  ijk[3];
         real Sum = (real)0.0;

         ijk[d1] = n%NC;
         ijk[d2] = n/NC%NC;

#        pragma unroll
         for (int a=0; a<3; a++)
         {
            ijk[d0] = c0 + a;
            Sum += ( (r) ? Wgt[2-a] : Wgt[a] )*GB_CoarsePot( g_CrsPot, ijk[0], ijk[1], ijk[2], Pos, Nbr, WO, WN );
         }

         s_F0[v][ n%SQR(NC) ] = Sum;
      }
      __syncthreads();

      for (int n=threadIdx.x; n<2*NC*B; n+=blockDim.x)
      {
         const int m = n%(NC*B);
         s_F1[ n/(NC*B) ][m] = GB_Quad( s_F0[ n/(NC*B) ] + m/B*NC, 1, m%B + Shift, Wgt );
      }
      __syncthreads();

      for (int n=threadIdx.x; n<SQR(B); n+=blockDim.x)
      {
         const int b1 = n%B;
         const int b2 = n/B;

//       edges and corners belong to several faces and must be counted only once: x faces first, then y, and then z
         if (  ( d0 >= 1  &&  ( b1 == 0 || b1 == B-1 ) )  ||  ( d0 == 2  &&  ( b2 == 0 || b2 == B-1 ) )  )
         {
            s_F2[n] = (real)0.0;
            continue;
         }

         int g[3];
         g[d0] = Cr0[d0] + f0 - 1;
         g[d1] = Cr0[d1] + b1 - 1;
         g[d2] = Cr0[d2] + b2 - 1;

         const int  Blk = Table[ ( (g[2]/PS1)*4 + g[1]/PS1 )*4 + g[0]/PS1 ];
         const bool Sib = ( Blk < NPatch );
         real Pot = GB_Quad( s_F1[ (Sib)?1:0 ] + b1, B, b2 + Shift, Wgt );

         if ( Sib )  Pot += g_OldPot[ Blk*OldStride + OldOffset ][ ( (g[2]%PS1)*PS1 + g[1]%PS1 )*PS1 + g[0]%PS1 ];

         s_F2[n] = Pot;
      }
      __syncthreads();

//    add the contribution to the adjacent cells
      for (int n=threadIdx.x; n<SQR(RHO_NXT); n+=blockDim.x)
      {
         const real *U   = s_F2 + ( n/RHO_NXT + 1 )*B + n%RHO_NXT + 1;
         const real  Sum = (real)14.0*U[0] + (real)3.0*( U[-1] + U[1] + U[-B] + U[B] ) + ( U[-B-1] + U[-B+1] + U[B-1] + U[B+1] );
         int t[3];
         t[d0] = ( Side ) ? RHO_NXT-1 : 0;
         t[d1] = n%RHO_NXT;
         t[d2] = n/RHO_NXT;

         Rho[ ( t[2]*RHO_NXT + t[1] )*RHO_NXT + t[0] ] -= Sum*(real)( 1.0/30.0 )/Const;
      }
      __syncthreads();
   } // d0, Side
   }

} // FUNCTION : GB_Source



__global__
void CUPOT_ELBDM_GhostBlock_Source( real g_Rho[][ CUBE(RHO_NXT) ], const int g_Group[], const int g_LocalPos[],
                                    const int g_Table[][64], const real g_OldPot[][ CUBE(PS1) ], const int OldStride,
                                    const int OldOffset, const real g_Dens[][ CUBE(PS1) ],
                                    const real g_CrsPot[][2][ CUBE(PS1) ], const int g_Nbr[][27], const int NPatch,
                                    const real WO0, const real WN0, const real WO1, const real WN1,
                                    const real RhoSubtract, const real Const )
{

   GB_Source( g_Rho[ blockIdx.x ], g_Group, g_LocalPos, g_Table, g_OldPot, OldStride, OldOffset, g_Dens, g_CrsPot, g_Nbr, NPatch, WO0, WN0, WO1, WN1,
              RhoSubtract, Const );

} // FUNCTION : CUPOT_ELBDM_GhostBlock_Source



//-------------------------------------------------------------------------------------------------------
// Function    :  CUPOT_ELBDM_GhostBlock_Solve
// Description :  CUPOT_ELBDM_GhostBlock_Source() + CUPOT_PoissonSolver_Matrix()
//
// Note        :  The source term is only stored in shared memory, which avoids writing it to and loading it from the global memory
//
// Parameter   :  g_PotOut : Potential
//                Others   : See CUPOT_ELBDM_GhostBlock_Source()
//-------------------------------------------------------------------------------------------------------
__global__
void CUPOT_ELBDM_GhostBlock_Solve( real g_PotOut[][ CUBE(PS1) ], const int g_Group[], const int g_LocalPos[],
                                    const int g_Table[][64], const real g_OldPot[][ CUBE(PS1) ], const int OldStride,
                                    const int OldOffset, const real g_Dens[][ CUBE(PS1) ],
                                    const real g_CrsPot[][2][ CUBE(PS1) ], const int g_Nbr[][27], const int NPatch,
                                    const real WO0, const real WN0, const real WO1, const real WN1,
                                    const real RhoSubtract, const real Const )
{

   __shared__ real s_Pot[ CUBE(RHO_NXT) ];

   GB_Source( s_Pot, g_Group, g_LocalPos, g_Table, g_OldPot, OldStride, OldOffset, g_Dens, g_CrsPot, g_Nbr, NPatch, WO0, WN0, WO1, WN1,
              RhoSubtract, Const );

   Matrix_Solve( s_Pot, Const );

   for (int t=threadIdx.x; t<CUBE(PS1); t+=blockDim.x)
   {
      const int i = t%PS1     + RHO_GHOST_SIZE;
      const int j = t/PS1%PS1 + RHO_GHOST_SIZE;
      const int k = t/SQR(PS1) + RHO_GHOST_SIZE;

      g_PotOut[ blockIdx.x ][t] = s_Pot[ ( k*RHO_NXT + j )*RHO_NXT + i ];
   }

} // FUNCTION : CUPOT_ELBDM_GhostBlock_Solve
#endif // #if ( RHO_NXT == 16 )




// size of the input arrays around a block: 1 ghost cell for the Laplacian of |grad(Phi)|^2 + 2 for the gradient
#define KB_GHOST  3
#define KB_NXT    ( PS1 + 2*KB_GHOST )
#define KB_CGHOST 3
#define KB_CNXT   ( PS1/2 + 2*KB_CGHOST )
#define KB_GNXT   ( PS1 + 2 )




//-------------------------------------------------------------------------------------------------------
// Function    :  CUPOT_ELBDM_GhostBlock_KickSource
// Description :  Source term of the correction of OPT__ELBDM_KICK_CORR in patches and ghost blocks
//
// Note        :  1. Same as ELBDM_KickCorr_PrepareBlock() in ELBDM_KickCorr.cpp
//                2. One block per patch or ghost block
//
// Parameter   :  g_Src     : Array to store the results
//                g_List    : Indices of the target patches and ghost blocks
//                g_Pot     : Potential of all patches at the target time
//                g_Dens    : Density of all patches at the target time
//                g_CrsPot  : Coarse potential at the old and new times
//                g_CrsDens : Coarse density at the target time
//                g_BlkNbr  : Sibling patches of each patch; -1/-2 --> interpolate the coarse data/copy the nearest cell of the patch
//                g_Nbr, g_CF, g_LocalPos : See the top of this file and CUPOT_ELBDM_GhostBlock_Source()
//                NPatch    : Block indices >= NPatch are ghost blocks
//                WO/WN     : Weights of the coarse potential at the old/new times
//                AveDens   : Background density
//                _12dh     : 1/(12*dh)
//                CDiv/CLap : Coefficients of the divergence and the Laplacian
//-------------------------------------------------------------------------------------------------------
__global__
void CUPOT_ELBDM_GhostBlock_KickSource( real g_Src[][ CUBE(PS1) ], const int g_List[], const real g_Pot[][ CUBE(PS1) ],
                                        const real g_Dens[][ CUBE(PS1) ], const real g_CrsPot[][2][ CUBE(PS1) ],
                                        const real g_CrsDens[][ CUBE(PS1) ], const int g_BlkNbr[][27], const int g_Nbr[][27],
                                        const int g_CF[][2], const int g_LocalPos[], const int NPatch, const real WO, const real WN,
                                        const real AveDens, const real _12dh, const real CDiv, const real CLap )
{

   __shared__ real s_In [2][ CUBE(KB_NXT)  ];            // 0/1: potential/density
   __shared__ real s_Crs[2][ CUBE(KB_CNXT) ];
   __shared__ real s_G     [ CUBE(KB_GNXT) ];            // |grad(Phi)|^2

   const int  N    = KB_NXT;
   const int  B    = g_List[blockIdx.x];
   const bool IsCF = ( B >= NPatch );
   const int  Oct  = ( IsCF ) ? g_CF[B-NPatch][1]          : g_LocalPos[B%8];
   const int  Cen  = ( IsCF ) ? g_CF[B-NPatch][0]          : B/8;


// 1. collect the data
   bool Interpolate = IsCF;

   if ( !IsCF )
   for (int c=0; c<27; c++)   if ( g_BlkNbr[B][c] == -1 )   Interpolate = true;

   if ( Interpolate )
   {
      const int *Nbr = g_Nbr[Cen];

      for (int n=threadIdx.x; n<CUBE(KB_CNXT); n+=blockDim.x)
      {
         const int i = n%KB_CNXT + GB_CRS_GHOST - KB_CGHOST;
         const int j = n/KB_CNXT%KB_CNXT + GB_CRS_GHOST - KB_CGHOST;
         const int k = n/SQR(KB_CNXT) + GB_CRS_GHOST - KB_CGHOST;
         int Slot, Cell;

         GB_CoarseIdx( i, j, k, Oct, Nbr, Slot, Cell );

         s_Crs[0][n] = GB_CoarsePot( g_CrsPot, i, j, k, Oct, Nbr, WO, WN );
         s_Crs[1][n] = g_CrsDens[Slot][Cell];
      }
      __syncthreads();
   }

   for (int n=threadIdx.x; n<CUBE(N); n+=blockDim.x)
   {
      int       ijk[3] = { n%N, n/N%N, n/SQR(N) };
      const int c      = ( ( ( ijk[2]+PS1-KB_GHOST )/PS1 )*3 + ( ijk[1]+PS1-KB_GHOST )/PS1 )*3 + ( ijk[0]+PS1-KB_GHOST )/PS1;
      const int Src    = ( IsCF ) ? -1 : g_BlkNbr[B][c];

      if ( Src == -1 )
      {
//       quadratic interpolation: fine cell n lies in the coarse cell (n+Off)/2
         const int  Off    = 2*KB_CGHOST - KB_GHOST;
         const real Wgt[3] = { (real)( +5.0/32.0), (real)(+30.0/32.0), (real)( -3.0/32.0) };
         real Sum[2] = { (real)0.0, (real)0.0 };

         for (int kk=0; kk<3; kk++)
         {
            real SumY[2] = { (real)0.0, (real)0.0 };

            for (int jj=0; jj<3; jj++)
            {
               const int m = ( ( (ijk[2]+Off)/2 + kk-1 )*KB_CNXT + (ijk[1]+Off)/2 + jj-1 )*KB_CNXT + (ijk[0]+Off)/2;
               const int x = ( (ijk[0]+Off) & 1 ) ? 2 : 0;
               const real Wy = Wgt[ ( (ijk[1]+Off) & 1 ) ? 2-jj : jj ];

               for (int v=0; v<2; v++)
                  SumY[v] += Wy*( Wgt[x]*s_Crs[v][m-1] + Wgt[1]*s_Crs[v][m] + Wgt[2-x]*s_Crs[v][m+1] );
            }

            const real Wz = Wgt[ ( (ijk[2]+Off) & 1 ) ? 2-kk : kk ];

            for (int v=0; v<2; v++)    Sum[v] += Wz*SumY[v];
         }

         s_In[0][n] = Sum[0];
         s_In[1][n] = Sum[1];
      }

      else
      {
         if ( Src < 0 )
         for (int d=0; d<3; d++)
         {
            if ( ijk[d] <  KB_GHOST     )   ijk[d] = KB_GHOST;
            if ( ijk[d] >= KB_GHOST+PS1 )   ijk[d] = KB_GHOST+PS1-1;
         }

         const int P = ( Src < 0 ) ? B : Src;
         const int t = ( ( (ijk[2]+PS1-KB_GHOST)%PS1 )*PS1 + (ijk[1]+PS1-KB_GHOST)%PS1 )*PS1 + (ijk[0]+PS1-KB_GHOST)%PS1;

         s_In[0][n] = g_Pot [P][t];
         s_In[1][n] = g_Dens[P][t];
      }
   }
   __syncthreads();


// 2. |grad(Phi)|^2 in the block and one layer around it
   for (int n=threadIdx.x; n<CUBE(KB_GNXT); n+=blockDim.x)
   {
      const real *P  = s_In[0] + ( ( n/SQR(KB_GNXT) + 2 )*N + n/KB_GNXT%KB_GNXT + 2 )*N + n%KB_GNXT + 2;
      const real  gx = (real)8.0*( P[+1  ] - P[-1  ] ) - ( P[+2    ] - P[-2    ] );
      const real  gy = (real)8.0*( P[+N  ] - P[-N  ] ) - ( P[+2*N  ] - P[-2*N  ] );
      const real  gz = (real)8.0*( P[+N*N] - P[-N*N] ) - ( P[+2*N*N] - P[-2*N*N] );

      s_G[n] = SQR( gx*_12dh ) + SQR( gy*_12dh ) + SQR( gz*_12dh );
   }
   __syncthreads();


// 3. source term
   for (int n=threadIdx.x; n<CUBE(PS1); n+=blockDim.x)
   {
      const int  t = ( ( n/SQR(PS1) + KB_GHOST )*N + n/PS1%PS1 + KB_GHOST )*N + n%PS1 + KB_GHOST;
      const int  M = KB_GNXT;
      const real *G = s_G + ( ( n/SQR(PS1) + 1 )*M + n/PS1%PS1 + 1 )*M + n%PS1 + 1;
      real Div = (real)0.0;

#     pragma unroll
      for (int d=0; d<3; d++)
      {
         const int   s  = ( d == 0 ) ? 1 : ( d == 1 ) ? N : N*N;
         const real *P  = s_In[0] + t;
         const real *R  = s_In[1] + t;
         const real  FL = ( (real)27.0*( P[0] - P[-s] ) - ( P[  s] - P[-2*s] ) )*( (real)9.0*( R[-s] + R[0] ) - ( R[-2*s] + R[  s] ) );
         const real  FR = ( (real)27.0*( P[s] - P[ 0] ) - ( P[2*s] - P[-  s] ) )*( (real)9.0*( R[ 0] + R[s] ) - ( R[-  s] + R[2*s] ) );

         Div += CDiv*( FR - FL );
      }

      g_Src[B][n] = Div + AveDens + CLap*( G[-1] + G[1] + G[-M] + G[M] + G[-M*M] + G[M*M] - (real)6.0*G[0] );
   }

} // FUNCTION : CUPOT_ELBDM_GhostBlock_KickSource



#endif // #if ( defined GPU  &&  MODEL == ELBDM  &&  defined GRAVITY  &&  FLU_GHOST_SIZE == PS1 )
