#include "CUPOT.h"

#ifdef GRAVITY


// the matrices below are tabulated for RHO_NXT = 16 (PATCH_SIZE = 8 and POT_GHOST_SIZE = 5)
#if ( RHO_NXT == 16 )
#  define POT_MATRIX_SOLVER
#endif


#ifdef POT_MATRIX_SOLVER

#define PMS_N  RHO_NXT
#define PMS_G  ( RHO_GHOST_SIZE - GRA_GHOST_SIZE )    // offset between the input and output arrays

// PMS_Sin[n]    = sqrt(2/17)*sin( pi*n/17 )
// PMS_Lambda[n] = 2*cos( pi*(n+1)/17 ) - 2
#ifdef __CUDACC__
__constant__
#else
static
#endif
const real PMS_Sin[34] = {
   (real)+0.00000000000000000e+00, (real)+6.30255646523200652e-02, (real)+1.23904869291238409e-01, (real)+1.80564742213954549e-01,
   (real)+2.31075699404112794e-01, (real)+2.73717650795817946e-01, (real)+3.07038475877809247e-01, (real)+3.29903473915844070e-01,
   (real)+3.41534004825279791e-01, (real)+3.41534004825279791e-01, (real)+3.29903473915844070e-01, (real)+3.07038475877809303e-01,
   (real)+2.73717650795818002e-01, (real)+2.31075699404112739e-01, (real)+1.80564742213954660e-01, (real)+1.23904869291238548e-01,
   (real)+6.30255646523200791e-02, (real)+0.00000000000000000e+00, (real)-6.30255646523199958e-02, (real)-1.23904869291238326e-01,
   (real)-1.80564742213954577e-01, (real)-2.31075699404112794e-01, (real)-2.73717650795817780e-01, (real)-3.07038475877809136e-01,
   (real)-3.29903473915844070e-01, (real)-3.41534004825279791e-01, (real)-3.41534004825279791e-01, (real)-3.29903473915844070e-01,
   (real)-3.07038475877809303e-01, (real)-2.73717650795818057e-01, (real)-2.31075699404112961e-01, (real)-1.80564742213954715e-01,
   (real)-1.23904869291238451e-01, (real)-6.30255646523199681e-02 };

#ifdef __CUDACC__
__constant__
#else
static
#endif
const real PMS_Lambda[PMS_N] = {
   (real)-3.40538006321964293e-02, (real)-1.35055541191288375e-01, (real)-2.99565728540771570e-01, (real)-5.21982165558681821e-01,
   (real)-7.94730727241487189e-01, (real)-1.10852328844692338e+00, (real)-1.45267401985583389e+00, (real)-1.81546328107339594e+00,
   (real)-2.18453671892660362e+00, (real)-2.54732598014416567e+00, (real)-2.89147671155307551e+00, (real)-3.20526927275851259e+00,
   (real)-3.47801783444131862e+00, (real)-3.70043427145922799e+00, (real)-3.86494445880871140e+00, (real)-3.96594619936780379e+00 };




//-------------------------------------------------------------------------------------------------------
// Function    :  Matrix_SineTransform
// Description :  Sine transform (DST-I, orthonormal and its own inverse) along one direction of a single line
//
// Note        :  1. Direct multiplication by the 16x16 matrix sqrt(2/17)*sin( pi*(m+1)*(n+1)/17 )
//                2. Even/odd symmetry with respect to the center of the line reduces the operations by a factor of two
//                3. GPU: all loops must be unrolled so that the matrix elements become constants of the instructions
//                   --> neither table lookup nor index calculation at run time
//
// Parameter   :  Array  : 16^3 array to be updated
//                Start  : Index of the first element of the target line
//                Stride : Index stride along the target line
//-------------------------------------------------------------------------------------------------------
GPU_DEVICE
static void Matrix_SineTransform( real Array[], const int Start, const int Stride )
{

   real Even[PMS_N/2], Odd[PMS_N/2];

#  ifdef __CUDACC__
#  pragma unroll
#  endif
   for (int n=0; n<PMS_N/2; n++)
   {
      const real L = Array[ Start + n*Stride ];
      const real R = Array[ Start + (PMS_N-1-n)*Stride ];

      Even[n] = L + R;
      Odd [n] = L - R;
   }

#  ifdef __CUDACC__
#  pragma unroll
#  endif
   for (int m=0; m<PMS_N; m++)
   {
      const real *In = ( m & 1 ) ? Odd : Even;
      real Sum = (real)0.0;

#     ifdef __CUDACC__
#     pragma unroll
#     else
#     pragma omp simd reduction( +:Sum )
#     endif
      for (int n=0; n<PMS_N/2; n++)    Sum += PMS_Sin[ ( (m+1)*(n+1) ) % 34 ]*In[n];

      Array[ Start + m*Stride ] = Sum;
   }

} // FUNCTION : Matrix_SineTransform




//-------------------------------------------------------------------------------------------------------
// Function    :  Matrix_Solve
// Description :  Replace the source term in a 16^3 array by the solution (see CPU/CUPOT_PoissonSolver_Matrix)
//-------------------------------------------------------------------------------------------------------
GPU_DEVICE
static void Matrix_Solve( real s_Pot[], const real Const )
{

// forward transform along x, y, z
   CGPU_LOOP( t, SQR(PMS_N) )    Matrix_SineTransform( s_Pot, t*PMS_N,                                1          );
#  ifdef __CUDACC__
   __syncthreads();
#  endif
   CGPU_LOOP( t, SQR(PMS_N) )    Matrix_SineTransform( s_Pot, (t/PMS_N)*SQR(PMS_N) + t%PMS_N,         PMS_N      );
#  ifdef __CUDACC__
   __syncthreads();
#  endif
   CGPU_LOOP( t, SQR(PMS_N) )    Matrix_SineTransform( s_Pot, t,                                      SQR(PMS_N) );
#  ifdef __CUDACC__
   __syncthreads();
#  endif

// divide by the eigenvalues
   CGPU_LOOP( t, CUBE(PMS_N) )
   {
      const real X = PMS_Lambda[ t % PMS_N ];
      const real Y = PMS_Lambda[ t / PMS_N % PMS_N ];
      const real Z = PMS_Lambda[ t / SQR(PMS_N) ];

      s_Pot[t] *= Const / (  X + Y + Z + ( X*Y + Y*Z + X*Z )*(real)( 1.0/6.0 ) + X*Y*Z*(real)( 1.0/30.0 )  );
   }
#  ifdef __CUDACC__
   __syncthreads();
#  endif

// backward transform along z, y, x
   CGPU_LOOP( t, SQR(PMS_N) )    Matrix_SineTransform( s_Pot, t,                                      SQR(PMS_N) );
#  ifdef __CUDACC__
   __syncthreads();
#  endif
   CGPU_LOOP( t, SQR(PMS_N) )    Matrix_SineTransform( s_Pot, (t/PMS_N)*SQR(PMS_N) + t%PMS_N,         PMS_N      );
#  ifdef __CUDACC__
   __syncthreads();
#  endif
   CGPU_LOOP( t, SQR(PMS_N) )    Matrix_SineTransform( s_Pot, t*PMS_N,                                1          );
#  ifdef __CUDACC__
   __syncthreads();
#  endif

} // FUNCTION : Matrix_Solve



// only the functions above are required by CUFLU_ELBDM_GhostBlock.cu
#ifndef MATRIX_SOLVE_ONLY




//-------------------------------------------------------------------------------------------------------
// Function    :  CPU/CUPOT_PoissonSolver_Matrix
// Description :  Direct Poisson solver for the compact 6th-order Laplacian (POT_STENCIL_ORDER = 6)
//
// Note        :  1. Solve L(Pot) = Const*Rho in 16^3 cells with Pot = 0 outside, where
//                      L = X + Y + Z + (XY + YZ + XZ)/6 + XYZ/30,  X/Y/Z: second differences along x/y/z
//                   is diagonal in the basis of sine functions
//                   --> Six sets of 16x16 matrix multiplications and no iterations
//                2. The non-zero boundary potential and the source filter of the compact stencil must have been included in Rho
//                   by Poi_Matrix_PrepareRHS()
//                3. CPU and GPU share this file (GPU: one thread per line)
//
// Parameter   :  g_Rho_Array     : Array storing the input source term
//                g_Pot_Array_Out : Array to store the output potential
//                NPatchGroup     : Number of patch groups evaluated at a time (CPU only)
//                Const           : (Coefficient in front of the RHS in the Poisson eq.)*dh^2
//-------------------------------------------------------------------------------------------------------
#ifdef __CUDACC__
__global__
void CUPOT_PoissonSolver_Matrix( const real g_Rho_Array    [][ CUBE(RHO_NXT) ],
                                       real g_Pot_Array_Out[][ CUBE(GRA_NXT) ],
                                 const real Const )
#else
void CPU_PoissonSolver_Matrix  ( const real g_Rho_Array    [][ CUBE(RHO_NXT) ],
                                       real g_Pot_Array_Out[][ CUBE(GRA_NXT) ],
                                 const int NPatchGroup, const real Const )
#endif
{

#  ifdef __CUDACC__
   __shared__ real s_Pot[ CUBE(PMS_N) ];
   const int P = blockIdx.x;
#  else
#  pragma omp parallel
   {
   real *s_Pot = new real [ CUBE(PMS_N) ];
#  pragma omp for schedule( runtime )
   for (int P=0; P<8*NPatchGroup; P++)
#  endif
   {
      CGPU_LOOP( t, CUBE(PMS_N) )   s_Pot[t] = g_Rho_Array[P][t];
#     ifdef __CUDACC__
      __syncthreads();
#     endif

      Matrix_Solve( s_Pot, Const );

//    store the potential
      CGPU_LOOP( t, CUBE(GRA_NXT) )
      {
         const int i = t % GRA_NXT                + PMS_G;
         const int j = t / GRA_NXT % GRA_NXT      + PMS_G;
         const int k = t / ( GRA_NXT*GRA_NXT )    + PMS_G;

         g_Pot_Array_Out[P][t] = s_Pot[ ( k*PMS_N + j )*PMS_N + i ];
      }
   } // for (int P=0; P<8*NPatchGroup; P++)
#  ifndef __CUDACC__
   delete [] s_Pot;
   } // OpenMP parallel region
#  endif

} // FUNCTION : CPU/CUPOT_PoissonSolver_Matrix




#ifdef __CUDACC__
//-------------------------------------------------------------------------------------------------------
// Function    :  CUPOT_PoissonSolver_MatrixBlock
// Description :  Same as CUPOT_PoissonSolver_Matrix() but only store the potential inside the patches
//
// Note        :  1. For OPT__GHOST_BLOCK = 3 (see CUAPI_GhostBlock_Poisson)
//-------------------------------------------------------------------------------------------------------
__global__
void CUPOT_PoissonSolver_MatrixBlock( const real g_Rho_Array[][ CUBE(RHO_NXT) ], real g_Pot_Array_Out[][ CUBE(PS1) ],
                                      const real Const )
{

   __shared__ real s_Pot[ CUBE(PMS_N) ];
   const int P = blockIdx.x;

   CGPU_LOOP( t, CUBE(PMS_N) )   s_Pot[t] = g_Rho_Array[P][t];
   __syncthreads();

   Matrix_Solve( s_Pot, Const );

   CGPU_LOOP( t, CUBE(PS1) )
   {
      const int i = t % PS1       + RHO_GHOST_SIZE;
      const int j = t / PS1 % PS1 + RHO_GHOST_SIZE;
      const int k = t / SQR(PS1)  + RHO_GHOST_SIZE;

      g_Pot_Array_Out[P][t] = s_Pot[ ( k*PMS_N + j )*PMS_N + i ];
   }

} // FUNCTION : CUPOT_PoissonSolver_MatrixBlock
#endif // #ifdef __CUDACC__

#endif // #ifndef MATRIX_SOLVE_ONLY



#endif // #ifdef POT_MATRIX_SOLVER

#endif // #ifdef GRAVITY
