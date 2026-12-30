#include "GAMER.h"
#include "CUFLU.h"

#if (  ( !defined(__CUDACC__) && defined(SUPPORT_GSL) )  ||  defined(__CUDACC__)  )

#if ( GRAMFE_SCHEME == GRAMFE_MATMUL )


#ifdef __CUDACC__

// implement a complex type with the required operations for matrix multiplication
template <typename T>
class complex {
public:
   T re;
   T im;

// unfortunately, we cannot defined custom constructors here
// otherwise, CUDA will complain about unsupported dynamic initialisation of shared arrays

   __device__ complex<T> operator+(const complex<T>& other) const {
      return complex<T>(re + other.re, im + other.im);
   }

   __device__ complex<T> operator*(const complex<T>& other) const {
      complex<T> out;
      out.real(re * other.re - im * other.im);
      out.imag(re * other.im + im * other.re);
      return out;
   }

   __device__ complex<T>& operator+=(const complex<T>& other) {
      re += other.re;
      im += other.im;
      return *this;
   }

   __device__ T real() const {return re;}
   __device__ T imag() const {return im;}
   __device__ void real(T r) {re = r;}
   __device__ void imag(T i) {im = i;}
};

using gramfe_matmul_complex_type = complex<gramfe_matmul_float>;
// matrix-multiplication is carried out manually
// therefore the types of the input vector (gramfe_input_complex_type) and the matrix (gramfe_matmul_complex_type) can be different
using gramfe_input_complex_type  = complex<real>;

#else // #ifdef __CUDACC__

#include <complex.h>
#include "GSL.h"


// for matrix-multiplication via GSL using BLAS the types of the input vector (gramfe_input_complex_type)
// and the matrix (gramfe_matmul_complex_type) must be the same
using gramfe_matmul_complex_type = std::complex<gramfe_matmul_float>;
using gramfe_input_complex_type  = std::complex<gramfe_matmul_float>;

// precision of matrix multiplication
#ifdef GRAMFE_MATMUL_FLOAT8
namespace gramfe_matmul_gsl = gsl_double_precision;
#else
namespace gramfe_matmul_gsl = gsl_single_precision;
#endif

#endif // #ifdef __CUDACC__ ... else ...

// precision for summing up the mass transfer across patch boundaries (for OPT__GRAMFE_UNITARY)
#ifdef __CUDACC__
using gramfe_flux_float = gramfe_matmul_float;
#else
using gramfe_flux_float = double;
#endif

#ifdef __CUDACC__
# define CGPU_FLU_BLOCK_SIZE_X FLU_BLOCK_SIZE_X
# define CGPU_FLU_BLOCK_SIZE_Y FLU_BLOCK_SIZE_Y
#else
# define CGPU_FLU_BLOCK_SIZE_X 1
# define CGPU_FLU_BLOCK_SIZE_Y 1
#endif

// useful macros
// convert to 1D index with ghost boundary
# define to1D1(z,y,x) (   (z)                 * FLU_NXT * FLU_NXT +  (y)                 * FLU_NXT +  (x)                  )
// convert to 1D index without ghost boundary
# define to1D2(z,y,x) (  ((z)-FLU_GHOST_SIZE) * PS2     * PS2     + ((y)-FLU_GHOST_SIZE) * PS2     + ((x)-FLU_GHOST_SIZE)  )


GPU_DEVICE
static uint get1D1(uint k, uint j, uint i, int XYZ) {
   switch ( XYZ )
   {
      case 0:  return to1D1( k, j, i );
      case 3:  return to1D1( k, i, j );
      case 6:  return to1D1( i, k, j );
   }
   return 0;
}

GPU_DEVICE
static uint get1D2(uint k, uint j, uint i, int XYZ) {
   switch ( XYZ )
   {
      case 0:  return to1D2( k, j, i );
      case 3:  return to1D2( k, i, j );
      case 6:  return to1D2( i, k, j );
   }
   return 0;
}

// multithreaded CPU/GPU loop over array respecting left and right ghost zones
#define CELL_LOOP( NCell, leftGhost, rightGhost )  for ( (Idx   = tid, \
                                                         (NStep = (NCell) - (leftGhost) - (rightGhost), \
                                                         (si    = Idx % NStep + (leftGhost), \
                                                          sj    = Idx / NStep))); \
                                                          Idx   < NColumnOnce * NStep; \
                                                         (Idx  += NThread, (si = Idx % NStep + (leftGhost), sj = Idx / NStep)) )


// number of columns of the even and odd parts of the evolution matrix (GPU only)
# define GRAMFE_NHALF   ( FLU_NXT/2 )

// element (Row,Col) of the first unitary layer and element i of an input column
// GPU: the matrix is transposed and the second half of each column is shifted by 4 elements so that the threads of a warp,
//      which work on two columns and on both halves at a time, access different banks of the shared memory
#ifdef __CUDACC__
# define LAYER1_IDX( Row, Col )  ( (Col)*PS2 + (Row) )
# define IN_NXT                  ( FLU_NXT + 8 )
# define IN_IDX( i )             ( (i) + ( ( (i) < FLU_NXT/2 ) ? 0 : 4 ) )
#else
# define LAYER1_IDX( Row, Col )  ( (Row)*PS2 + (Col) )
# define IN_NXT                  ( FLU_NXT )
# define IN_IDX( i )             ( i )
#endif

// updated wave function of cell t of a column
// GPU: s_Out[] stores the even part in the first half and the odd part (in reverse order) in the second half
//      --> cell t = even + odd, cell PS2-1-t = even - odd for t < PS2/2
GPU_DEVICE
static gramfe_input_complex_type get_output( const gramfe_input_complex_type Out[], const uint t )
{
#  ifdef __CUDACC__
   const gramfe_input_complex_type A = Out[t];
   const gramfe_input_complex_type B = Out[ PS2-1-t ];
   const real                      S = ( t < PS2/2 ) ? (real)1.0 : (real)-1.0;

   return { B.re + S*A.re, B.im + S*A.im };
#  else
   return Out[t];
#  endif
}

// data of all patches on GPU --> see CUFLU_ELBDM_GhostBlock_Assemble()
struct GramFE_Blk_t
{
   const int  *Table;                      // indices of the 4^3 blocks of the target patch group
   const real (*Blk)[3][ CUBE(PS1) ];      // wave function and potential of all blocks (NULL --> use g_Fluid_In[])
   real        Eta;                        // first half-kick
};

#ifdef __CUDACC__
GPU_DEVICE
static void GramFE_LoadBlk( const GramFE_Blk_t &Input, const uint Idx, real &Re, real &Im )
{

   const uint i = Idx%FLU_NXT, j = Idx/FLU_NXT%FLU_NXT, k = Idx/SQR(FLU_NXT);
   const int  B = Input.Table[ ( (k/PS1)*4 + j/PS1 )*4 + i/PS1 ];
   const int  C = ( (k%PS1)*PS1 + j%PS1 )*PS1 + i%PS1;

   Re = Input.Blk[B][0][C];
   Im = Input.Blk[B][1][C];

   if ( Input.Eta == (real)0.0 )    return;

   const real Phase = Input.Eta*Input.Blk[B][2][C];
   const real Cos_P = COS( Phase );
   const real Sin_P = SIN( Phase );
   const real Re0   = Re;

   Re = Cos_P*Re0 + Sin_P*Im;
   Im = Cos_P*Im  - Sin_P*Re0;

} // FUNCTION : GramFE_LoadBlk
#endif



GPU_DEVICE
static void CUFLU_Advance( real g_Fluid_In [][FLU_NIN ][ CUBE(FLU_NXT) ],
                           real g_Fluid_Out[][FLU_NOUT ][ CUBE(PS2) ],
                           int NPatchGroup,
                           const uint j_gap, const uint k_gap,
                           gramfe_input_complex_type s_In       [][IN_NXT],
                           gramfe_input_complex_type s_Out      [][PS2],
                           gramfe_matmul_complex_type* s_TimeEvo,
                           const bool FinalOut, const int XYZ, const real MinDens,
                           real g_Flux[][9][NFLUX_TOTAL][ SQR(PS2) ], const bool StoreFlux, const real dh_dt,
                           gramfe_matmul_complex_type *s_Layer1, gramfe_flux_float s_dMass[][4*PS1], const GramFE_Blk_t Input );




//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDMSolver_GramFE_MAMTUL
// Description :  CPU and GPU ELBDM kinematic solver based on computing Gram (FE) extension and evolving wave function
//                using pseudo-spectral method on extended domain using matrix multiplication
//
// Note        :  1. The three-dimensional evolution is achieved by applying x, y, and z operators successively.
//                2. With OPT__GRAMFE_UNITARY, the evolution matrix conserves mass and the exact mass transfer across the
//                   patch boundaries is stored in g_Flux[] for the flux fix-up operation
//
// Parameter   :  g_Fluid_In  : Array storing the input variables (only REAL/IMAG)
//                g_Fluid_Out : Array to store the output variables (DENS/REAL/IMAG)
//                g_Flux      : Array to store the output fluxes (only for OPT__GRAMFE_UNITARY)
//                g_TimeEvo   : Array to store complex PS2 * FLU_NXT matrix that evolves wave function in time
//                              --> Followed by the complex PS2 * PS2 matrix of the first unitary layer (only for StoreFlux)
//                NPatchGroup : Number of patch groups to be evaluated
//                dt          : Time interval to advance solution
//                dh          : Grid size
//                Eta         : Particle mass / Planck constant
//                StoreFlux   : true --> store the mass transfer across the patch boundaries (only for OPT__GRAMFE_UNITARY)
//                XYZ         : true  : x->y->z ( forward sweep)
//                              false : z->y->x (backward sweep)
//                              --> Meaningless since the operators along different directions
//                                  commute
//                MinDens     : Minimum allowed density
//-------------------------------------------------------------------------------------------------------
#ifdef __CUDACC__
__global__
void CUFLU_ELBDMSolver_GramFE_MATMUL( real g_Fluid_In [][FLU_NIN ][ CUBE(FLU_NXT) ],
                                      real g_Fluid_Out[][FLU_NOUT][ CUBE(PS2) ],
                                      real g_Flux     [][9][NFLUX_TOTAL][ SQR(PS2) ],
                                      gramfe_matmul_float g_TimeEvo[][ FLU_NXT*2 ],
                                      const real dt, const real dh, const real Eta, const bool StoreFlux,
                                      const bool XYZ, const real MinDens,
                                      const int g_Group[], const int g_Table[][64], const real g_Blk[][3][ CUBE(PS1) ], const real EtaPreKick )
#else
void CPU_ELBDMSolver_GramFE_MATMUL(   real g_Fluid_In [][FLU_NIN ][ CUBE(FLU_NXT) ],
                                      real g_Fluid_Out[][FLU_NOUT][ CUBE(PS2) ],
                                      real g_Flux     [][9][NFLUX_TOTAL][ SQR(PS2) ],
                                      gramfe_matmul_float g_TimeEvo[][ FLU_NXT*2 ],
                                      const int NPatchGroup, const real dt, const real dh, const real Eta, const bool StoreFlux,
                                      const bool XYZ, const real MinDens )
#endif
{

#  ifdef __CUDACC__
// create memories for columns of input field
   __shared__ gramfe_input_complex_type s_In [FLU_BLOCK_SIZE_Y][IN_NXT];
   __shared__ gramfe_input_complex_type s_Out[FLU_BLOCK_SIZE_Y][PS2];
   __shared__ gramfe_flux_float s_dMass[FLU_BLOCK_SIZE_Y][4*PS1];

   const int NPatchGroup = NULL_INT;

#  else
// allocate memory on heap within loop for CPU run
//###OPTIMIZATION: allocate memory only once right here
   gramfe_input_complex_type (*s_In) [IN_NXT] = NULL;
   gramfe_input_complex_type (*s_Out)[PS2]     = NULL;
   gramfe_flux_float         (*s_dMass)[4*PS1] = NULL;
#  endif

// time evolution matrix
// GPU: the matrix is mirror-symmetric, T[r][c] = T[PS2-1-r][FLU_NXT-1-c]
//      --> split it into an even and an odd part and only store half of each, which halves the number of multiplications
//             row  < PS2/2: 0.5*( T[row][col] + T[row][FLU_NXT-1-col] )
//             row >= PS2/2: 0.5*( T[r  ][c  ] - T[r  ][FLU_NXT-1-c  ] ) with r = PS2-1-row and c = FLU_NXT/2-1-col
//      --> transpose it so that the threads of a warp access consecutive elements
// CPU: no transposition since matrix already is in column-major order
#  ifdef __CUDACC__
   __shared__ gramfe_matmul_complex_type s_TimeEvo[PS2 * GRAMFE_NHALF];

   gramfe_matmul_complex_type* g_LinEvolve = (gramfe_matmul_complex_type *) g_TimeEvo;

   const uint tx      = threadIdx.x;
   const uint ty      = threadIdx.y;
   const uint tid     = ty * CGPU_FLU_BLOCK_SIZE_X + tx;                // thread ID within block
   const uint NThread = CGPU_FLU_BLOCK_SIZE_X * CGPU_FLU_BLOCK_SIZE_Y;  // total number of threads within block

   for (uint i=tid; i<PS2*GRAMFE_NHALF; i+=NThread) {
      const uint row  = i % PS2;
      const bool Even = ( row < PS2/2 );
      const uint r    = ( Even ) ? row   : PS2-1-row;
      const uint col  = ( Even ) ? i/PS2 : GRAMFE_NHALF-1-i/PS2;

      const gramfe_matmul_complex_type T1 = g_LinEvolve[ r*FLU_NXT +             col ];
      const gramfe_matmul_complex_type T2 = g_LinEvolve[ r*FLU_NXT + FLU_NXT-1 - col ];

      s_TimeEvo[i].re = (gramfe_matmul_float)0.5*( (Even) ? T1.re + T2.re : T1.re - T2.re );
      s_TimeEvo[i].im = (gramfe_matmul_float)0.5*( (Even) ? T1.im + T2.im : T1.im - T2.im );
   }

// first unitary layer (transposed as well)
   __shared__ gramfe_matmul_complex_type s_Layer1[PS2 * PS2];

   if ( StoreFlux )
   for (uint i=tid; i<PS2*PS2; i+=NThread)   s_Layer1[i] = g_LinEvolve[ PS2*FLU_NXT + (i%PS2)*PS2 + i/PS2 ];

   __syncthreads();

#  else // #ifdef __CUDACC__
   gramfe_matmul_complex_type* s_TimeEvo = (gramfe_matmul_complex_type *) g_TimeEvo;
   gramfe_matmul_complex_type* s_Layer1  = s_TimeEvo + PS2*FLU_NXT;
#  endif // #ifdef __CUDACC__ ... else ...


// convert the mass transferred across a face to flux
   const real dh_dt = dh/dt;

// load the input data from the patches directly
   GramFE_Blk_t Input;

#  ifdef __CUDACC__
   Input.Table = ( g_Blk == NULL ) ? NULL : g_Table[ g_Group[ blockIdx.x ] ];
   Input.Blk   = g_Blk;
   Input.Eta   = EtaPreKick;
#  else
   Input.Table = NULL;
   Input.Blk   = NULL;
   Input.Eta   = (real)0.0;
#  endif


   if ( XYZ )
   {
      CUFLU_Advance( g_Fluid_In, g_Fluid_Out, NPatchGroup,
                                  0,              0, s_In, s_Out, s_TimeEvo, false, 0, MinDens,
                     g_Flux, StoreFlux, dh_dt, s_Layer1, s_dMass, Input );
      CUFLU_Advance( g_Fluid_In, g_Fluid_Out, NPatchGroup,
                     FLU_GHOST_SIZE,              0, s_In, s_Out, s_TimeEvo, false, 3, MinDens,
                     g_Flux, StoreFlux, dh_dt, s_Layer1, s_dMass, Input );
      CUFLU_Advance( g_Fluid_In, g_Fluid_Out, NPatchGroup,
                     FLU_GHOST_SIZE, FLU_GHOST_SIZE, s_In, s_Out, s_TimeEvo, true,  6, MinDens,
                     g_Flux, StoreFlux, dh_dt, s_Layer1, s_dMass, Input );
   } else {
      CUFLU_Advance( g_Fluid_In, g_Fluid_Out, NPatchGroup,
                                  0,              0, s_In, s_Out, s_TimeEvo, false, 6, MinDens,
                     g_Flux, StoreFlux, dh_dt, s_Layer1, s_dMass, Input );
      CUFLU_Advance( g_Fluid_In, g_Fluid_Out, NPatchGroup,
                                  0, FLU_GHOST_SIZE, s_In, s_Out, s_TimeEvo, false, 3, MinDens,
                     g_Flux, StoreFlux, dh_dt, s_Layer1, s_dMass, Input );
      CUFLU_Advance( g_Fluid_In, g_Fluid_Out, NPatchGroup,
                     FLU_GHOST_SIZE, FLU_GHOST_SIZE, s_In, s_Out, s_TimeEvo, true,  0, MinDens,
                     g_Flux, StoreFlux, dh_dt, s_Layer1, s_dMass, Input );
   }

} // FUNCTION : CUFLU_ELBDMSolver_GramFE_MATMUL



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_Advance
// Description :  Use CPU/GPU to advance a single patch group by one time-step in the x direction
//
// Note        :  Based on Gram-Fourier extension with pseudo-spectral solver on extended domain
//
// Parameter   :  g_Fluid_In  : Global memory array storing the input variables
//                g_Fluid_Out : Global memory array to store the output variables
//                NPatchGroup : Number of patch groups to advance in parallel
//                dt          : Time interval to advance solution
//                _dh         : 1 / grid size
//                Eta         : Particle mass / Planck constant
//                j_gap       : Number of useless grids on each side in the j direction (j may not be equal to y)
//                k_gap       : Number of useless grids on each side in the k direction (k mya not be equal to z)
//                s_In        : Shared memory array to store the input data
//                s_Out       : Shared memory array to store the output data
//                s_TimeEvo   : Shared memory array that stores time evolution matrix
//                ExpCoeff    : Array to store the values of the time evolution operator with filter
//                FinalOut    : true --> store the updated data to g_Fluid_Out
//                XYZ         : 0 : Update the solution in the x direction
//                              3 : Update the solution in the y direction
//                              6 : Update the solution in the z direction
//                              --> This parameter is also used to determine the place to store the output fluxes
//                MinDens     : Minimum allowed density
//                g_Flux      : Global memory array to store the output fluxes
//                StoreFlux   : true --> store the output fluxes (only for OPT__GRAMFE_UNITARY)
//                dh_dt       : dh/dt, which converts the mass transferred across a face to flux
//                s_Layer1    : Shared memory array that stores the matrix of the first unitary layer
//                s_dMass     : Shared memory array to store the mass transferred across the three faces of each column
//-------------------------------------------------------------------------------------------------------
GPU_DEVICE
void CUFLU_Advance( real g_Fluid_In [][FLU_NIN ][ CUBE(FLU_NXT) ],
                    real g_Fluid_Out[][FLU_NOUT ][ CUBE(PS2) ],
                    int NPatchGroup,
                    const uint j_gap, const uint k_gap,
                    gramfe_input_complex_type s_In [][IN_NXT],
                    gramfe_input_complex_type s_Out[][PS2],
                    gramfe_matmul_complex_type* s_TimeEvo,
                    const bool FinalOut,
                    const int XYZ, const real MinDens,
                    real g_Flux[][9][NFLUX_TOTAL][ SQR(PS2) ], const bool StoreFlux, const real dh_dt,
                    gramfe_matmul_complex_type *s_Layer1, gramfe_flux_float s_dMass[][4*PS1], const GramFE_Blk_t Input )
{

   const uint size_j       = FLU_NXT -  j_gap * 2; // number of y-columns to be updated
   const uint size_k       = FLU_NXT -  k_gap * 2; // number of z-columns to be updated
   const uint NColumnTotal = size_j * size_k;      // total number of data columns to be updated

// openmp pragma for the CPU solver
#  ifndef __CUDACC__
#  pragma omp parallel
#  endif
   {
#     ifdef __CUDACC__
      const int bx = blockIdx.x;
#     else
//    create arrays for columns of various intermediate fields on the heap
      gramfe_matmul_complex_type* s_In_1PG  = (gramfe_matmul_complex_type*) malloc( FLU_NXT * sizeof(gramfe_matmul_complex_type) );
      gramfe_matmul_complex_type* s_Out_1PG = (gramfe_matmul_complex_type*) malloc(     PS2 * sizeof(gramfe_matmul_complex_type) );
      gramfe_flux_float s_dMass_1PG[1][4*PS1];

      gramfe_matmul_gsl::vector_complex_const_view Input_view  = gramfe_matmul_gsl::vector_complex_const_view_array ( (gramfe_matmul_gsl::gsl_real*) s_In_1PG ,      FLU_NXT );
      gramfe_matmul_gsl::vector_complex_view       Output_view = gramfe_matmul_gsl::vector_complex_view_array       ( (gramfe_matmul_gsl::gsl_real*) s_Out_1PG, PS2          );
      gramfe_matmul_gsl::matrix_complex_const_view Evo_view    = gramfe_matmul_gsl::matrix_complex_const_view_array ( (gramfe_matmul_gsl::gsl_real*) s_TimeEvo, PS2, FLU_NXT );

//    in CPU mode, every thread works on one patch group at a time and corresponds to one block in the grid of the GPU solver
#     pragma omp for schedule( runtime ) private ( s_In, s_Out, s_dMass )
      for (int bx=0; bx<NPatchGroup; bx++)
#     endif
      {

#        ifdef __CUDACC__
//       use two-dimensional thread blocks in GPU mode
         const uint tx = threadIdx.x;
         const uint ty = threadIdx.y;

#        else  // # ifdef __CUDACC__
//       every block just has a single thread with temporary memory on the stack in CPU mode
         const uint tx = 0;
         const uint ty = 0;


         s_In  = (gramfe_input_complex_type (*)[IN_NXT]) s_In_1PG;
         s_Out = (gramfe_input_complex_type (*)[PS2])    s_Out_1PG;

         s_dMass = s_dMass_1PG;

#        endif // # ifdef __CUDACC__ ... else ...

         const uint tid     = ty * CGPU_FLU_BLOCK_SIZE_X + tx;                // thread ID within block
         const uint NThread = CGPU_FLU_BLOCK_SIZE_X * CGPU_FLU_BLOCK_SIZE_Y;  // total number of threads within block

         uint j, k;             // (i,j,k): array indices used in g_Fluid_In

         uint Column0 = 0;      // the total number of columns that have been updated
         uint Idx, Idx1, Idx2;  // temporary indices used for indexing column updates, writing data to g_Fluid_In, g_Fluid_Out

         uint si, sj;           // array indices used in the shared memory array
         uint NStep;            // number of iterations for updating each column

         uint NColumnOnce = MIN( NColumnTotal, CGPU_FLU_BLOCK_SIZE_Y );     // number of columns updated per iteration

         real Amp_New, Re_New, Im_New;  // store density, real and imaginary part to apply minimum density check

//       loop over all data columns
         while ( Column0 < NColumnTotal )
         {

//          mass transfer is only required for the columns inside the patch group
            const uint FirstCol = Column0;
            const uint LastCol  = Column0 + NColumnOnce - 1;
            const bool FluxPass = StoreFlux  &&  k_gap + LastCol /size_j >= FLU_GHOST_SIZE
                                             &&  k_gap + FirstCol/size_j <  FLU_GHOST_SIZE + PS2;

//          1. load data into shared memory
#           ifdef __CUDACC__
//          load each cell together with its mirror image and store the sum in the first half and the difference in the second half
//          --> store the original data for now if they are required for computing the mass transfer
            for (Idx=tid; Idx<NColumnOnce*GRAMFE_NHALF; Idx+=NThread) {
               si = Idx % GRAMFE_NHALF;
               sj = Idx / GRAMFE_NHALF;
               j  = j_gap + ( sj + Column0 ) % size_j;
               k  = k_gap + ( sj + Column0 ) / size_j;

               const uint sm = FLU_NXT-1 - si;
               Idx1 = get1D1( k, j, si, XYZ );
               Idx2 = get1D1( k, j, sm, XYZ );

               real Re1, Im1, Re2, Im2;

//             first sweep: all cells are only used once
               if ( Input.Blk != NULL  &&  j_gap == 0  &&  k_gap == 0 )
               {
                  GramFE_LoadBlk( Input, Idx1, Re1, Im1 );
                  GramFE_LoadBlk( Input, Idx2, Re2, Im2 );
               }

               else
               {
                  Re1 = g_Fluid_In[bx][0][Idx1];
                  Im1 = g_Fluid_In[bx][1][Idx1];
                  Re2 = g_Fluid_In[bx][0][Idx2];
                  Im2 = g_Fluid_In[bx][1][Idx2];
               }

               if ( FluxPass ) {
                  s_In[sj][ IN_IDX(si) ] = { Re1, Im1 };
                  s_In[sj][ IN_IDX(sm) ] = { Re2, Im2 };
               } else {
                  s_In[sj][ IN_IDX(si) ] = { Re1 + Re2, Im1 + Im2 };
                  s_In[sj][ IN_IDX(sm) ] = { Re1 - Re2, Im1 - Im2 };
               }
            }

            __syncthreads();

#           else // #ifdef __CUDACC__

            CELL_LOOP(FLU_NXT, 0, 0) {
               j = j_gap + ( sj + Column0 ) % size_j;
               k = k_gap + ( sj + Column0 ) / size_j;

//             1.1 determine the array indices for loading global memory data along different directions
               Idx1 = get1D1( k, j, si, XYZ );

//             1.2 load the interior data into shared memory
               s_In[sj][ IN_IDX(si) ].real(g_Fluid_In[bx][0][Idx1]);
               s_In[sj][ IN_IDX(si) ].imag(g_Fluid_In[bx][1][Idx1]);
            }
#           endif // #ifdef __CUDACC__ ... else ...


//          1.3 store the exact mass transfer across the left, central, and right faces of this patch group
//          --> the evolution matrix is the product of two layers of unitary matrices
//              layer 1 acts on the cells [-8 ... 7] and [8 ... 23] --> only exchanges mass across the left and right faces
//              layer 2 acts on the cells [ 0 ... 15]               --> only exchanges mass across the central face
//          --> the mass transfer equals the mass change on one side of each face
//          --> s_dMass[][0 ... 7] / [8 ... 15] / [16 ... 23]: contributions of each cell to the left/central/right faces
            if ( FluxPass )
            {
//             mass change in layer 1
               CELL_LOOP(FLU_NXT, FLU_GHOST_SIZE, FLU_GHOST_SIZE)
               {
                  j  = j_gap + ( sj + Column0 ) % size_j;
                  k  = k_gap + ( sj + Column0 ) / size_j;

                  if (  j < FLU_GHOST_SIZE  ||  j >= FLU_GHOST_SIZE+PS2  ||  k < FLU_GHOST_SIZE  ||  k >= FLU_GHOST_SIZE+PS2  )    continue;

                  const uint t    = si - FLU_GHOST_SIZE;              // cell index within the patch group
                  const uint Row  = ( t < PS1 ) ? t + PS1 : t - PS1;  // row    of the layer-1 matrix acting on this cell
                  const uint Col0 = ( t < PS1 ) ? 0 : IN_IDX(PS2);    // offset of the layer-1 input data

                  gramfe_flux_float Re=0.0, Im=0.0;

                  for (uint u=0; u<PS2; u++)
                  {
                     const gramfe_flux_float M_Re = s_Layer1[ LAYER1_IDX(Row,u) ].real();
                     const gramfe_flux_float M_Im = s_Layer1[ LAYER1_IDX(Row,u) ].imag();
                     const gramfe_flux_float P_Re = s_In[sj][ Col0 + u ].real();
                     const gramfe_flux_float P_Im = s_In[sj][ Col0 + u ].imag();

//                   separate statements --> four fused multiply-add instructions
                     Re += M_Re*P_Re;
                     Re -= M_Im*P_Im;
                     Im += M_Re*P_Im;
                     Im += M_Im*P_Re;
                  }

//                (a-b)*(a+b) is less sensitive to round-off errors than a^2-b^2
                  const gramfe_flux_float In_Re   = s_In[sj][ IN_IDX(si) ].real();
                  const gramfe_flux_float In_Im   = s_In[sj][ IN_IDX(si) ].imag();
                  const gramfe_flux_float dLayer1 = ( Re - In_Re )*( Re + In_Re ) + ( Im - In_Im )*( Im + In_Im );

                  if ( t < PS1 )
                     s_dMass[sj][t        ] =  dLayer1;
                  else
                  {
                     s_dMass[sj][t        ] =  Re;        // to be replaced by the mass change in layer 2
                     s_dMass[sj][t +   PS1] = -dLayer1;
                     s_dMass[sj][t + 2*PS1] =  Im;
                  }
               } // CELL_LOOP(FLU_NXT, FLU_GHOST_SIZE, FLU_GHOST_SIZE)

#              ifdef __CUDACC__
               __syncthreads();

//             sum and difference of each cell and its mirror image
               for (Idx=tid; Idx<NColumnOnce*GRAMFE_NHALF; Idx+=NThread) {
                  si = Idx % GRAMFE_NHALF;
                  sj = Idx / GRAMFE_NHALF;

                  const uint                      sm = FLU_NXT-1 - si;
                  const gramfe_input_complex_type P1 = s_In[sj][ IN_IDX(si) ];
                  const gramfe_input_complex_type P2 = s_In[sj][ IN_IDX(sm) ];

                  s_In[sj][ IN_IDX(si) ] = { P1.re + P2.re, P1.im + P2.im };
                  s_In[sj][ IN_IDX(sm) ] = { P1.re - P2.re, P1.im - P2.im };
               }

               __syncthreads();
#              endif
            } // if ( FluxPass )


//          2. evolve wave function via matrix multiplication
#           ifdef __CUDACC__
            CELL_LOOP(FLU_NXT, FLU_GHOST_SIZE, FLU_GHOST_SIZE)
            {
               const uint row  = si - FLU_GHOST_SIZE;
               const uint Col0 = ( row < PS2/2 ) ? 0 : IN_IDX(GRAMFE_NHALF);   // even/odd part of the input data

               gramfe_matmul_float Re=0.0, Im=0.0;

               for (uint c=0; c<GRAMFE_NHALF; c++) {
                  const gramfe_matmul_complex_type T = s_TimeEvo[ c*PS2 + row ];
                  const gramfe_input_complex_type  P = s_In[sj][ Col0 + c ];

//                separate statements --> four fused multiply-add instructions
                  Re += T.re*(gramfe_matmul_float)P.re;
                  Re -= T.im*(gramfe_matmul_float)P.im;
                  Im += T.re*(gramfe_matmul_float)P.im;
                  Im += T.im*(gramfe_matmul_float)P.re;
               }

               s_Out[sj][row] = { (real)Re, (real)Im };
            }

            __syncthreads();
#           else
            gramfe_matmul_gsl::blas_cgemv(CblasNoTrans, {1.0, 0.0}, &Evo_view.matrix, &Input_view.vector, {0.0, 0.0}, &Output_view.vector);

#           endif // #ifdef __CUDACC__ ... else ...


//          2.1 mass change in layer 2 and flux
            if ( FluxPass )
            {
               CELL_LOOP(FLU_NXT, FLU_GHOST_SIZE, FLU_GHOST_SIZE)
               {
                  const uint t = si - FLU_GHOST_SIZE;

                  j  = j_gap + ( sj + Column0 ) % size_j;
                  k  = k_gap + ( sj + Column0 ) / size_j;

                  if (  t < PS1  ||  j < FLU_GHOST_SIZE  ||  j >= FLU_GHOST_SIZE+PS2  ||  k < FLU_GHOST_SIZE  ||  k >= FLU_GHOST_SIZE+PS2  )
                     continue;

                  const gramfe_input_complex_type Out    = get_output( s_Out[sj], t );
                  const gramfe_flux_float         Out_Re = Out.real();
                  const gramfe_flux_float         Out_Im = Out.imag();
                  const gramfe_flux_float         Re     = s_dMass[sj][t        ];
                  const gramfe_flux_float         Im     = s_dMass[sj][t + 2*PS1];

                  s_dMass[sj][t] = ( Out_Re - Re )*( Out_Re + Re ) + ( Out_Im - Im )*( Out_Im + Im );
               } // CELL_LOOP(FLU_NXT, FLU_GHOST_SIZE, FLU_GHOST_SIZE)

#              ifdef __CUDACC__
               __syncthreads();
#              endif

//             sum up all contributions; skip the columns outside the patch group
               for (Idx=tid; Idx<NColumnOnce*3; Idx+=NThread)
               {
                  const uint Face = Idx % 3;
                  sj = Idx / 3;
                  j  = j_gap + ( sj + Column0 ) % size_j;
                  k  = k_gap + ( sj + Column0 ) / size_j;

                  if (  j >= FLU_GHOST_SIZE  &&  j < FLU_GHOST_SIZE+PS2  &&  k >= FLU_GHOST_SIZE  &&  k < FLU_GHOST_SIZE+PS2  )
                  {
                     gramfe_flux_float dMass = 0.0;

                     for (uint t=0; t<PS1; t++)    dMass += s_dMass[sj][ Face*PS1 + t ];

                     g_Flux[bx][ XYZ + Face ][FLUX_DENS][ (k-FLU_GHOST_SIZE)*PS2 + (j-FLU_GHOST_SIZE) ] = dMass*dh_dt;
                  }
               }

#              ifdef __CUDACC__
               __syncthreads();
#              endif
            } // if ( FluxPass )


//          3. store output back to global memory
            if ( FinalOut )
            {
               CELL_LOOP(FLU_NXT, FLU_GHOST_SIZE, FLU_GHOST_SIZE)
               {
                  const gramfe_input_complex_type Out = get_output( s_Out[sj], si - FLU_GHOST_SIZE );

                  Re_New = Out.real();
                  Im_New = Out.imag();

//                3.1 write FFT array back to output array
                  j = j_gap + ( sj + Column0 ) % size_j ;
                  k = k_gap + ( sj + Column0 ) / size_j;

                  Idx2 = get1D2( k, j, si, XYZ );

                  Amp_New =  SQR(Re_New) + SQR(Im_New);

//                apply the the minimum density check
                  if ( Amp_New < MinDens )
                  {
                     const real Rescale = SQRT( MinDens / (real)Amp_New );

                     Re_New *= Rescale;
                     Im_New *= Rescale;
                     Amp_New = MinDens;
                  }
                  g_Fluid_Out[bx][DENS][Idx2] = Amp_New;
                  g_Fluid_Out[bx][REAL][Idx2] = Re_New;
                  g_Fluid_Out[bx][IMAG][Idx2] = Im_New;
               } // CELL_LOOP(FLU_NXT, FLU_GHOST_SIZE, FLU_GHOST_SIZE)
            } else { // if ( FinalOut )

               CELL_LOOP(FLU_NXT, FLU_GHOST_SIZE, FLU_GHOST_SIZE)
               {
                  const gramfe_input_complex_type Out = get_output( s_Out[sj], si - FLU_GHOST_SIZE );

                  Re_New = Out.real();
                  Im_New = Out.imag();
                  j = j_gap + ( sj + Column0 ) % size_j ;
                  k = k_gap + ( sj + Column0 ) / size_j;

                  Idx1 = get1D1( k, j, si, XYZ );
                  g_Fluid_In[bx][0][Idx1] = Re_New;
                  g_Fluid_In[bx][1][Idx1] = Im_New;
               } // CELL_LOOP(FLU_NXT, FLU_GHOST_SIZE, FLU_GHOST_SIZE)
            } // if ( FinalOut ) ... else ...

#           ifdef  __CUDACC__
            __syncthreads();
#           endif

//          3.2 update remaining number of columns
            Column0     += NColumnOnce;
            NColumnOnce  = MIN( NColumnTotal - Column0, CGPU_FLU_BLOCK_SIZE_Y );

         } // while ( Column0 < NColumnTotal )
      } // #pragma for (int bx=0; bx<NPatchGroup; bx++)
#     ifndef __CUDACC__
      free(s_In_1PG);
      free(s_Out_1PG);
#     endif
   } // #pragma omp parallel
} // FUNCTION : CUFLU_Advance



#endif // #if ( GRAMFE_SCHEME == GRAMFE_MATMUL )
#endif // #if (  ( !defined(__CUDACC__) && defined(SUPPORT_GSL) )  ||  defined(__CUDACC__)  )
