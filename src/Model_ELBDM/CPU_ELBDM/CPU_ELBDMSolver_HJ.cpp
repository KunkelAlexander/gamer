#include "CUFLU.h"
#include "Macro.h"

#if ( ELBDM_SCHEME == ELBDM_HYBRID )


// convert to 1D index with ghost boundary
# define to1D1(z,y,x) (  (z)                 * HYB_NXT * HYB_NXT +  (y)                 * HYB_NXT +  (x)                  )
// convert to 1D index without ghost boundary
# define to1D2(z,y,x) ( ((z)-HYB_GHOST_SIZE) * PS2     * PS2     + ((y)-HYB_GHOST_SIZE) * PS2     + ((x)-HYB_GHOST_SIZE)  )

# define to1D3(z,y,x) (  (z) * PS2     * PS2                     +  (y) * PS2                     +  (x)                  )

#ifdef __CUDACC__
# define CGPU_FLU_BLOCK_SIZE_X   FLU_BLOCK_SIZE_X
# define CGPU_FLU_BLOCK_SIZE_Y   FLU_HJ_BLOCK_SIZE_Y
#else
# define CGPU_FLU_BLOCK_SIZE_X   1
# define CGPU_FLU_BLOCK_SIZE_Y   1
#endif

#ifdef __CUDACC__
#define CGPU_SHARED __shared__
#else
#define CGPU_SHARED
#endif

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

#ifdef __CUDACC__
# define CELL_LOOP( NCell, leftGhost, rightGhost )    for ( (Idx   = tid, (NStep = (NCell) - (leftGhost) - (rightGhost), (si = Idx % NStep + (leftGhost), sj = Idx / NStep))); \
                                                             Idx   < NColumnOnce * NStep; \
                                                            (Idx  += NThread, (si = Idx % NStep + (leftGhost), sj = Idx / NStep)) )
#else // a single column at a time
# define CELL_LOOP( NCell, leftGhost, rightGhost )    for ( (sj = 0, si = (leftGhost)); si < (NCell) - (rightGhost); si++ )
#endif

# define GTR( a, b )     (  ( (a) > (b) ) ? (1) : (0)  )
# define LSS( a, b )     (  ( (a) < (b) ) ? (1) : (0)  )
# define SGN( a )        (  ( (a) > (0) ) ? (1) : ( (a) < (0) ) ? (-1) : (0) )

# define  TWOPI                (  real( 2 * M_PI )  )
# define _TWOPI                (  real( 1.0 ) / TWOPI )
# define UNWRAP( ref, wrap )   (  round(((ref) - (wrap)) * _TWOPI) )
# define EQUALISE( ref, wrap ) (  (wrap) + UNWRAP(ref, wrap) * TWOPI  )

// typical phase difference between adjacent cells, given three/four successive differences with at most one 2*PI jump
// --> 2*PI jumps must be removed with respect to this value instead of zero. Otherwise the velocity of flows with less than two cells
//     per wavelength, which the fluid scheme can resolve, would be changed by 2*PI per cell as well
// --> return zero if the differences do not agree with each other except for one of them (e.g., due to destructive interference)
# define PHASE_STEP_TOLERANCE  (  real(1.0)  )

GPU_DEVICE static real PhaseStep3( const real a, const real b, const real c )
{
   const real Lo  = MIN( a, b );
   const real Hi  = MAX( a, b );
   const real Mid = MAX( Lo, MIN( Hi, c ) );
   const real Min = MIN( Lo, c );
   const real Max = MAX( Hi, c );

   return ( MIN( Max-Mid, Mid-Min ) < PHASE_STEP_TOLERANCE ) ? Mid : real(0.0);
}

GPU_DEVICE static real PhaseStep4( const real a, const real b, const real c, const real d )
{
   const real Lo1 = MIN( a, b ), Hi1 = MAX( a, b );
   const real Lo2 = MIN( c, d ), Hi2 = MAX( c, d );
   const real X   = MAX( Lo1, Lo2 );
   const real Y   = MIN( Hi1, Hi2 );
   const real M0  = MIN( Lo1, Lo2 );   // sorted: M0 <= M1 <= M2 <= M3
   const real M1  = MIN( X, Y );
   const real M2  = MAX( X, Y );
   const real M3  = MAX( Hi1, Hi2 );

   return ( MIN( M2-M0, M3-M1 ) < PHASE_STEP_TOLERANCE ) ? real(0.5)*( M1 + M2 ) : real(0.0);
}

// First-order forward and backward gradient
# define GRADF1(In, t) ( In[t + 1] - In[t    ] )
# define GRADB1(In, t) ( In[t    ] - In[t - 1] )

// First-order forward and backward gradient with phase unwrapping
# define UNWRAPGRADF1(In, t) ( In[t + 1] - EQUALISE(In[ t + 1], In[t    ] ) )
# define UNWRAPGRADB1(In, t) ( In[t    ] - EQUALISE(In[ t    ], In[t - 1] ) )

// Second-order forward and backward gradient
# define GRADF2(In, t) ( real(1.0/2.0) * ( -3*In[t] + 4*In[t+1] - In[t+2]))
# define GRADB2(In, t) ( real(1.0/2.0) * (  3*In[t] - 4*In[t-1] + In[t-2]))


// Second-order forward and backward gradient with phase unwrapping
# define UNWRAPGRADF2(In, t) ( real(1.0/2.0) * ( -3*In[t] + 4*EQUALISE(In[t], In[t+1]) - EQUALISE(In[t], In[t+2])))
# define UNWRAPGRADB2(In, t) ( real(1.0/2.0) * (  3*In[t] - 4*EQUALISE(In[t], In[t-1]) + EQUALISE(In[t], In[t-2])))

// Third-order forward and backward gradient
# define GRADF3(In, t) ( real(1.0/6.0) * ( -2*In[t-1] - 3*In[t] + 6*In[t+1] - In[t+2]))
# define GRADB3(In, t) ( real(1.0/6.0) * (  2*In[t+1] + 3*In[t] - 6*In[t-1] + In[t-2]))


// Third-order forward and backward gradient with phase unwrapping
# define UNWRAPGRADF3(In, t) ( real(1.0/6.0) * ( -2*EQUALISE(In[t], In[t-1]) - 3*In[t] + 6*EQUALISE(In[t], In[t+1]) - EQUALISE(In[t], In[t+2])))
# define UNWRAPGRADB3(In, t) ( real(1.0/6.0) * (  2*EQUALISE(In[t], In[t+1]) + 3*In[t] - 6*EQUALISE(In[t], In[t-1]) + EQUALISE(In[t], In[t-2])))

// Second- and fourth-order laplacian
# define LAP2(In, t)   ( real(1.0/1.0 ) * (            + 1 *In[t-1] - 2 *In[t] + 1 *In[t+1]             ))
# define LAP4(In, t)   ( real(1.0/12.0) * ( -1*In[t-2] + 16*In[t-1] - 30*In[t] + 16*In[t+1] - 1*In[t+2] ))

// Second- and fourth-order centered gradient
# define GRADC2(In, t) ( real(1.0/2.0 ) * (            - 1*In[t-1] + 1*In[t+1]             ))
# define GRADC4(In, t) ( real(1.0/12.0) * (  1*In[t-2] - 8*In[t-1] + 8*In[t+1] - 1*In[t+2] ))

//First-order upwind flux reconstruction
# define UPWIND_FM(Rc, Vb, t)        (   MAX(Vb, 0) * Rc[t-1] \
                                       + MIN(Vb, 0) * Rc[t  ] )

// difference between the two cells on the upwind side of the face t-1/2
# define UPWIND_DIFF(Rc, Vb, t) (  ( (Vb) > 0 ) ? Rc[t-1] - Rc[t-2] : Rc[t+1] - Rc[t]  )

// VAN ALBADA LIMITER ( works best, VAN LEER also good, smooth functions are better then SUPERBEE for instance )
// --> limiter(r)*D with r = U/D and limiter(r) = (r^2 + r)/(1 + r^2), where U/D are the differences on the upwind side/across the face
// --> rewritten to have a single division and no special case for D = 0
GPU_DEVICE
static real LIMITED_DIFF( const real U, const real D )
{
   const real Den = SQR(U) + SQR(D);

   return ( Den > (real)0.0 ) ? U*( U + D )*D/Den : (real)0.0;
}

// Second-order flux reconstructions
// --> _v = dt/(dh*Eta): flux at the half time-step (Lax-Wendroff) for a single Euler step
//          0          : flux at the current time for each stage of the Runge-Kutta scheme
# define MUSCL_FM(Rc, Vb, t, _v) (   MAX(Vb, 0) * Rc[t-1] \
                                   + MIN(Vb, 0) * Rc[t  ] \
                                   + real(0.5) * FABS(Vb) * (real(1.0) - FABS(Vb * _v)) * LIMITED_DIFF( UPWIND_DIFF(Rc, Vb, t), Rc[t] - Rc[t-1] ) )

# define FROMM_FM(Rc, Vb, t, _v) (   MAX(Vb, 0) * ( Rc[t-1] + real(0.25) * ( Rc[t  ] - Rc[t-2] ) * (real(1.0) - Vb * _v)) \
                                   + MIN(Vb, 0) * ( Rc[t  ] - real(0.25) * ( Rc[t+1] - Rc[t-1] ) * (real(1.0) + Vb * _v)) )


// Third-order upwind-biased (kappa = 1/3) face reconstruction without the Lax-Wendroff time factor of MUSCL_FM
// --> stencil Rc[t-2 ... t+1], same as MUSCL_FM
// --> falls back to the limited MUSCL_FM flux if the reconstructed face value is not bounded by the two adjacent cells
GPU_DEVICE
static real THIRD_FM_FUNC( const real *Rc, const real Vb, const int t, const real _v )
{
   if ( Vb == 0 )   return (real)0.0;

   real Face;
   if ( Vb > 0 )    Face = Rc[t-1] + real(1.0/6.0)*( Rc[t-1] - Rc[t-2] ) + real(1.0/3.0)*( Rc[t  ] - Rc[t-1] );
   else             Face = Rc[t  ] - real(1.0/6.0)*( Rc[t+1] - Rc[t  ] ) - real(1.0/3.0)*( Rc[t  ] - Rc[t-1] );

   const real Lo = MIN( Rc[t-1], Rc[t] );
   const real Hi = MAX( Rc[t-1], Rc[t] );

   if ( Face < Lo  ||  Face > Hi )   return MUSCL_FM( Rc, Vb, t, _v );

   return Vb*Face;
}
# define THIRD_FM(Rc, Vb, t, _v)   THIRD_FM_FUNC( Rc, Vb, t, _v )


// Fourth-order centred flux of rho*grad(S) with third-order upwinding
// --> combines the second-order fluxes with spacings dh and 2*dh
//     --> the flux difference is a fourth-order approximation of div( rho*grad(S) ) for point values
// --> Vb = _dh*( Pc[t] - Pc[t-1] )
// --> stencil Rc/Pc[t-2 ... t+1], same as MUSCL_FM
# define FOURTH_DIFF(Rc, t)   ( (Rc[t+1] - Rc[t-2]) - 3*(Rc[t] - Rc[t-1]) )
# define FOURTH_FM(Rc, Pc, Vb, t, _dh) (   real(2.0/ 3.0)*Vb*( Rc[t-1] + Rc[t] ) \
                                         - real(1.0/24.0)*(_dh)*(   ( Rc[t-2] + Rc[t  ] )*( Pc[t  ] - Pc[t-2] ) \
                                                                  + ( Rc[t-1] + Rc[t+1] )*( Pc[t+1] - Pc[t-1] )  ) \
                                         + real(1.0/12.0)*FABS( Vb )*FOURTH_DIFF( Rc, t )  )
// only applied if the third difference of the density relative to the density is below this value, and MUSCL_FM is used otherwise
# define FOURTH_MAX_DIFF      ( real(0.1) )


# define GHOST_ZONE_PER_STAGE     2 // ghost zone per Runge-Kutta stage

// Osher-Sethian flux for Hamilton-Jacobi equation
# define OSHER_SETHIAN_FLUX(Vel_p, Vel_m) ( SQR(MIN(Vel_p, 0)) + SQR(MAX(Vel_m, 0)) )


// use the third-order strong-stability-preserving Runge-Kutta scheme
// --> without a flow, all eigenvalues are imaginary (waves without damping)
//     --> the first-order scheme is always unstable, the second-order scheme only allows for tiny time-steps,
//         and the third-order scheme is stable for dt < 0.87*Eta*dh^2
// --> stages: f1 = f0 +  dt* L(f0)
//             f2 = f0 +  dt*(L(f0) + L(f1))/4
//             f3 = f0 +  dt*(L(f0) + L(f1))/6 + dt*2/3*L(f2)
//     --> equivalent to the common form with averages of f0, f1, and f2, but only small increments are added to f0
//     --> small round-off errors in the total mass even with single-precision coefficients
#define ELBDM_HJ_RK_ORDER 3

// density floor for computation of quantum pressure from input density
// should be small so as to not affect the accuracy of the quantum pressure
// --> must be positive and larger than machine precision to ensure that density close to machine precision
//     does not lead to nan in logarithm
#define QP_DENSITY_FLOOR TINY_NUMBER

// order of the spatial discretisation of the quantum pressure (2: default, 4: five-point stencils, compile-time option, e.g. -DHYBRID_QP_ORDER=4)
#ifndef HYBRID_QP_ORDER
#  define HYBRID_QP_ORDER 2
#endif

GPU_DEVICE
static void CUFLU_Advance( real g_Fluid_In [][FLU_NIN ][ CUBE(HYB_NXT) ],
#                          ifdef GAMER_DEBUG
                           real g_Fluid_Out[][FLU_NOUT][ CUBE(PS2) ],
#                          else
                           real g_Fluid_Out[][FLU_NIN ][ CUBE(PS2) ],
#                          endif
                           real g_Flux     [][9][NFLUX_TOTAL][ SQR(PS2) ],
                           const bool g_IsCompletelyRefined [],
                           const bool g_HasWaveCounterpart[][ CUBE(HYB_NXT) ],
                           int NPatchGroup,
                           const real dt, const real _dh, const real Eta, const bool StoreFlux,
                           const uint j_gap, const uint k_gap,
                           const bool FinalOut, const int XYZ, const real MinDens );




//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_ELBDMSolver_HamiltonJacobi
// Description :  GPU solver for kinetic term in Hamilton Jacobi-Madelung equations
//
// Note        :  1. The three-dimensional evolution is achieved by applying x, y, and z operators successively.
//                   Since these operators commute, the order of applying them are irrelevant.
//                   --> Input parameter "XYZ" is actually useless#
//                2. Currently supports 3 modes: HYBRID_SCHEME == HYBRID_UPWIND, HYBRID_FROMM, HYBRID_MUSCL set by global compile-time constants
//                   They respectively use first-order upwinding, second-order PLM flux reconstructions without and with limiters
//                2. Prefix "g" for pointers pointing to the "Global" memory space
//                   Prefix "s" for pointers pointing to the "Shared" memory space
//
// Parameter   :  g_Fluid_In  : Global memory array storing the input variables
//                g_Fluid_Out : Global memory array to store the output variables
//                g_Flux      : Global memory array to store the output fluxes (useful only if StoreFlux == true)
//                dt          : Time interval to advance solution
//                _dh         : 1 / grid size
//                Eta         : Particle mass / Planck constant
//                StoreFlux   : true --> store the coarse-fine fluxes
//                                   --> useful only if CONSERVE_MASS is defined
//                XYZ         : true  : x->y->z ( forward sweep)
//                              false : z->y->x (backward sweep)
//                              --> Meaningless if CONSERVE_MASS is off since the operators along different directions
//                                  commute
//                              --> Meaningful if CONSERVE_MASS is on, in which the symmetry along different directions
//                                  are broken ...
//                MinDens     : Minimum allowed density
//-------------------------------------------------------------------------------------------------------
#ifdef __CUDACC__
__global__
void CUFLU_ELBDMSolver_HamiltonJacobi( real g_Fluid_In [][FLU_NIN ][ CUBE(HYB_NXT) ],
#                                      ifdef GAMER_DEBUG
                                       real g_Fluid_Out[][FLU_NOUT][ CUBE(PS2) ],
#                                      else
                                       real g_Fluid_Out[][FLU_NIN ][ CUBE(PS2) ],
#                                      endif
                                       real g_Flux     [][9][NFLUX_TOTAL][ SQR(PS2) ],
                                       const bool g_IsCompletelyRefined[],
                                       const bool g_HasWaveCounterpart[][ CUBE(HYB_NXT) ],
                                       const real dt, const real _dh, const real Eta, const bool StoreFlux,
                                       const bool XYZ, const real MinDens )
#else
void CPU_ELBDMSolver_HamiltonJacobi(   real g_Fluid_In [][FLU_NIN ][ CUBE(HYB_NXT)],
#                                      ifdef GAMER_DEBUG
                                       real g_Fluid_Out[][FLU_NOUT][ CUBE(PS2) ],
#                                      else
                                       real g_Fluid_Out[][FLU_NIN ][ CUBE(PS2) ],
#                                      endif
                                       real g_Flux     [][9][NFLUX_TOTAL][ SQR(PS2) ],
                                       const bool g_IsCompletelyRefined[],
                                       const bool g_HasWaveCounterpart[][ CUBE(HYB_NXT) ],
                                       const int NPatchGroup,
                                       const real dt, const real dh, const real Eta, const bool StoreFlux,
                                       const bool XYZ, const real MinDens )
#endif
{

#  ifdef __CUDACC__
// parameter useless when GPU is used
   const int NPatchGroup = NULL_INT;
#  else
   const real _dh = real(1.0)/dh;
#  endif

   if ( XYZ )
   {
      CUFLU_Advance( g_Fluid_In, g_Fluid_Out, g_Flux, g_IsCompletelyRefined, g_HasWaveCounterpart, NPatchGroup, dt, _dh, Eta, StoreFlux,
                                  0,              0, false, 0, MinDens );
      CUFLU_Advance( g_Fluid_In, g_Fluid_Out, g_Flux, g_IsCompletelyRefined, g_HasWaveCounterpart, NPatchGroup, dt, _dh, Eta, StoreFlux,
                     HYB_GHOST_SIZE,              0, false, 3, MinDens );
      CUFLU_Advance( g_Fluid_In, g_Fluid_Out, g_Flux, g_IsCompletelyRefined, g_HasWaveCounterpart, NPatchGroup, dt, _dh, Eta, StoreFlux,
                     HYB_GHOST_SIZE, HYB_GHOST_SIZE,  true, 6, MinDens );
   }
   else
   {
      CUFLU_Advance( g_Fluid_In, g_Fluid_Out, g_Flux, g_IsCompletelyRefined, g_HasWaveCounterpart, NPatchGroup, dt, _dh, Eta, StoreFlux,
                                  0,              0, false, 6, MinDens );
      CUFLU_Advance( g_Fluid_In, g_Fluid_Out, g_Flux, g_IsCompletelyRefined, g_HasWaveCounterpart, NPatchGroup, dt, _dh, Eta, StoreFlux,
                                  0, HYB_GHOST_SIZE, false, 3, MinDens );
      CUFLU_Advance( g_Fluid_In, g_Fluid_Out, g_Flux, g_IsCompletelyRefined, g_HasWaveCounterpart, NPatchGroup, dt, _dh, Eta, StoreFlux,
                     HYB_GHOST_SIZE, HYB_GHOST_SIZE,  true, 0, MinDens );
   }

} // FUNCTION : CUFLU_ELBDMSolver_HamiltonJacobi



//-------------------------------------------------------------------------------------------------------
// Function    :  CUFLU_Advance
// Description :  Use CPU/GPU to advance solutions by one time-step
//
// Note        :  1. Based on solving the continuity equation via upwinding and higher-order flux reconstruction and the Hamilton-Jacobi equation via upwinding with higher-order central differences
//                2. Prefix "g" for pointers pointing to the "Global" memory space
//                   Prefix "s" for pointers pointing to the "Shared" memory space
//                3. The direction of the one dimensional sweep is determined by the input parameter "XYZ"
//
// Parameter   :  g_Fluid_In            : Global memory array storing the input variables
//                g_Fluid_Out           : Global memory array to store the output variables
//                g_Flux                : Global memory array to store the output fluxes (useful only if StoreFlux == true)
//                g_IsCompletelyRefined : Global memory array storing whether PG is completely refined
//                g_HasWaveCounterpart  : Global memory array storing which cells have wave counterpart
//                dt                    : Time interval to advance solution
//                _dh                   : 1 / grid size
//                Eta                   : Particle mass / Planck constant
//                StoreFlux             : true --> store the coarse-fine fluxes
//                                          --> useful only if CONSERVE_MASS is defined
//                j_gap                 : Number of useless grids on each side in the j direction (j may not be equal to y)
//                k_gap                 : Number of useless grids on each side in the k direction (k mya not be equal to z)
//                FinalOut              : true --> store the updated data to g_Fluid_Out
//                XYZ                   : 0 : Update the solution in the x direction
//                                        3 : Update the solution in the y direction
//                                        6 : Update the solution in the z direction
//                                        --> This parameter is also used to determine the place to store the output fluxes
//                MinDens               : Minimum allowed density
//-------------------------------------------------------------------------------------------------------
GPU_DEVICE
void CUFLU_Advance(  real g_Fluid_In [][FLU_NIN  ][ CUBE(HYB_NXT) ],
#                    ifdef GAMER_DEBUG
                     real g_Fluid_Out[][FLU_NOUT ][ CUBE(PS2) ],
#                    else
                     real g_Fluid_Out[][FLU_NIN  ][ CUBE(PS2) ],
#                    endif
                     real g_Flux     [][9][NFLUX_TOTAL][ SQR(PS2) ],
                     const bool g_IsCompletelyRefined[],
                     const bool g_HasWaveCounterpart [][ CUBE(HYB_NXT) ],
                     int NPatchGroup,
                     const real dt, const real _dh, const real Eta, const bool StoreFlux,
                     const uint j_gap, const uint k_gap,
                     const bool FinalOut,
                     const int XYZ, const real MinDens )
{

   const real dh           = real(1.0)/_dh;                   // grid spacing
   const real Coeff1       = real(1.0) * dt /(dh * Eta);      // coefficient for continuity equation
   const real Coeff2       = real(0.5) * dt /(dh * dh * Eta); // coefficient for HJ-equation

   const uint size_j       = HYB_NXT - 2 * j_gap;             // number of y-columns to be updated
   const uint size_k       = HYB_NXT - 2 * k_gap;             // number of z-columns to be updated
   const uint NColumnTotal = size_j * size_k;                 // total number of data columns to be updated
   const uint NThread      = CGPU_FLU_BLOCK_SIZE_X * CGPU_FLU_BLOCK_SIZE_Y;  // total number of threads in thread block


// openmp pragma for the CPU solver
#  ifndef __CUDACC__
#  pragma omp parallel
#  endif
   {
//###OPTIMIZATION: change the order of different dimensions to [N_TIME_LEVELS + 1][FLU_NIN][CGPU_FLU_BLOCK_SIZE_Y][HYB_NXT]
//    create memories for columns of various intermediate fields on stack or shared GPU memory
      CGPU_SHARED real s_In  [CGPU_FLU_BLOCK_SIZE_Y][FLU_NIN][HYB_NXT];    // input data
      CGPU_SHARED real s_Dens[CGPU_FLU_BLOCK_SIZE_Y]         [HYB_NXT];    // data at the current stage
      CGPU_SHARED real s_Phas[CGPU_FLU_BLOCK_SIZE_Y]         [HYB_NXT];
      CGPU_SHARED real s_dDen[CGPU_FLU_BLOCK_SIZE_Y]         [HYB_NXT];    // sum of the increments of the previous stages
      CGPU_SHARED real s_dPha[CGPU_FLU_BLOCK_SIZE_Y]         [HYB_NXT];
      CGPU_SHARED real s_LogD[CGPU_FLU_BLOCK_SIZE_Y]         [HYB_NXT];    // logarithm of density
      CGPU_SHARED real s_Face[CGPU_FLU_BLOCK_SIZE_Y]         [HYB_NXT];    // density flux across the left face of each cell
      CGPU_SHARED real s_Ham [CGPU_FLU_BLOCK_SIZE_Y]         [HYB_NXT];    // Hamiltonian of the Hamilton-Jacobi equation
      CGPU_SHARED int  s_Wave[CGPU_FLU_BLOCK_SIZE_Y]         [HYB_NXT];    // bit 0/1: cell/any cell within two cells has wave counterpart

#     ifdef CONSERVE_MASS
      CGPU_SHARED real s_Flux[CGPU_FLU_BLOCK_SIZE_Y]         [HYB_NXT];    // the average density fluxes
#     endif

#     ifdef __CUDACC__
//    use two-dimensional thread blocks in GPU mode
      const uint tx            = threadIdx.x;
      const uint ty            = threadIdx.y;
      const uint tid           = ty * CGPU_FLU_BLOCK_SIZE_X + tx;    // thread ID within block
      const int  bx            = blockIdx.x;
#     else
//    every block just has a single thread with temporary memory on the stack in CPU mode
      const uint tx            = 0;
      const uint ty            = 0;
      const uint tid           = 0;
//    in CPU mode, every thread works on one patch group at a time and corresponds to one block in the grid of the GPU solver
#     pragma omp for schedule( runtime )
      for (int bx=0; bx<NPatchGroup; bx++)
#     endif // #ifdef __CUDACC__ ... else ...
      {

         uint Idx, Idx1, Idx2;            // temporary indices used for indexing column updates, writing data to g_Fluid_In, g_Fluid_Out
#        ifdef CONSERVE_MASS
         uint Idx3;                       // temporary index used for writing data to g_Flux
#        endif
         uint si, sj;                     // array indices used in the shared memory array
         uint NStep;                      // number of iterations for updating each column
         uint j,k;                        // (j,k): array indices used in g_Fluid_In
         uint Column0                   = 0;                                              // the total number of columns that have been updated
         uint NColumnOnce               = MIN( NColumnTotal, CGPU_FLU_BLOCK_SIZE_Y );     // number of columns updated per iteration
         const bool IsCompletelyRefined = g_IsCompletelyRefined[bx];


//       loop over all data columns
         while ( Column0 < NColumnTotal )
         {
//          1. load data into shared memory
            CELL_LOOP(HYB_NXT, 0, 0) {
               j = j_gap + ( sj + Column0 ) % size_j;
               k = k_gap + ( sj + Column0 ) / size_j;

//             1.1 determine the array indices for loading global memory data along different directions
               Idx1 = get1D1( k, j, si, XYZ );

//             1.2 load the interior data into shared memory
               s_In[sj][DENS][si] = g_Fluid_In[bx][DENS][Idx1];
               s_In[sj][PHAS][si] = g_Fluid_In[bx][PHAS][Idx1];
               s_Dens[sj][si]     = s_In[sj][DENS][si];
               s_Phas[sj][si]     = s_In[sj][PHAS][si];
               s_dDen[sj][si]     = (real)0.0;
               s_dPha[sj][si]     = (real)0.0;

#              ifdef CONSERVE_MASS
               s_Flux[sj][si] = 0;
#              endif

               s_Wave[sj][si]     = ( g_HasWaveCounterpart[bx][Idx1] ) ? 1 : 0;
            }

//          1.4 sync data read into S_In
#           ifdef __CUDACC__
            __syncthreads();
#           endif

//          1.5 mark the cells close to cells with wave counterpart
//              --> the first bit does not change and can be read by other threads at the same time
            CELL_LOOP(HYB_NXT, 2, 2) {
               if (  ( s_Wave[sj][si-2] | s_Wave[sj][si-1] | s_Wave[sj][si] | s_Wave[sj][si+1] | s_Wave[sj][si+2] ) & 1  )
                  s_Wave[sj][si] |= 2;
            }

#           ifdef __CUDACC__
            __syncthreads();
#           endif

//          first-order in time (a single Euler step) update in completely refined patches
//          ensures that information from wave patches only propagates one cell per time step
//          part of several efforts to ensure stability of the solver when vortices form in wave patches
            const int NStage = ( IsCompletelyRefined ) ? 1 : ELBDM_HJ_RK_ORDER;


//          2. Runge-Kutta iterations
            for (int Stage=0; Stage<NStage; Stage++)
            {
               const int ghost = ( IsCompletelyRefined ) ? HYB_GHOST_SIZE : GHOST_ZONE_PER_STAGE*( Stage + 1 );

//             time-centring factor (1-|v|*dt/dh) of the density fluxes
//             --> only correct for a single Euler step
//             --> must be disabled for the Runge-Kutta scheme, which already provides the time accuracy
//                 (otherwise it smears the density in fast flows)
               const real TimeCorr = ( IsCompletelyRefined ) ? Coeff1 : (real)0.0;

//             weights of the increments of all previous stages and this stage
               const real WOld  = ( Stage == 0 ) ? (real)0.0 : ( Stage == 1 ) ? (real)0.25 : (real)(1.0/6.0);
               const real WNew  = ( Stage == 0 ) ? (real)1.0 : ( Stage == 1 ) ? (real)0.25 : (real)(2.0/3.0);
#              ifdef CONSERVE_MASS
               const real WFlux = ( IsCompletelyRefined ) ? (real)1.0 : ( Stage < 2 ) ? (real)(1.0/6.0) : (real)(2.0/3.0);
#              endif


//             2.1 logarithm of density
               CELL_LOOP(HYB_NXT, ghost-2, ghost-2)
                  s_LogD[sj][si] = LOG( MAX( s_Dens[sj][si], QP_DENSITY_FLOOR ) );


//             2.2 density fluxes across the left face of each cell
//                 --> computed only once per face so that both adjacent cells always use the same flux
               CELL_LOOP(HYB_NXT, ghost, ghost-1)
               {
                  const real *Rc    = s_Dens[sj];
                  const real  Ph    = s_Phas[sj][si  ];
                  real        Ph_m1 = s_Phas[sj][si-1];

//                remove the 2*PI jumps between cells close to cells with wave counterpart, where the phase may have branch cuts
//                due to vortices
//                --> otherwise the jumps mimic huge velocities, which also affect the nearby cells without wave counterpart
//                --> compare with the nearby cells since the phase can change by more than PI per cell in fast flows
                  if (  !IsCompletelyRefined  &&  ( ( s_Wave[sj][si-1] | s_Wave[sj][si] ) & 2 )  )
                  {
                     const real Step = PhaseStep3( Ph_m1 - s_Phas[sj][si-2], Ph - Ph_m1, s_Phas[sj][si+1] - Ph );

                     Ph_m1 = EQUALISE( Ph - Step, Ph_m1 );
                  }

                  const real v = _dh*( Ph - Ph_m1 );

#                 if   ( HYBRID_SCHEME == HYBRID_UPWIND )
                  const real Flux = UPWIND_FM( Rc, v, si );
#                 elif ( HYBRID_SCHEME == HYBRID_FROMM )
                  const real Flux = FROMM_FM ( Rc, v, si, TimeCorr );
#                 elif ( HYBRID_SCHEME == HYBRID_MUSCL )
                  const real Flux = MUSCL_FM ( Rc, v, si, TimeCorr );
#                 elif ( HYBRID_SCHEME == HYBRID_THIRD )
                  const real Flux = THIRD_FM ( Rc, v, si, TimeCorr );
#                 elif ( HYBRID_SCHEME == HYBRID_FOURTH )
//                --> no unwrapped phase available for the wide stencil close to cells with wave counterpart
                  const bool HighOrder = (  !IsCompletelyRefined  &&
                                            !( ( s_Wave[sj][si-2] | s_Wave[sj][si-1] | s_Wave[sj][si] | s_Wave[sj][si+1] ) & 2 )  &&
                                            FABS( FOURTH_DIFF( Rc, si ) ) < FOURTH_MAX_DIFF*( Rc[si-1] + Rc[si] )  );
                  const real Flux      = ( HighOrder ) ? FOURTH_FM( Rc, s_Phas[sj], v, si, _dh )
                                                       : MUSCL_FM ( Rc, v, si, TimeCorr );
#                 endif

                  s_Face[sj][si]  = Flux;
#                 ifdef CONSERVE_MASS
                  s_Flux[sj][si] += WFlux*Flux;
#                 endif
               } // CELL_LOOP(HYB_NXT, ghost, ghost-1)


//             2.3 Osher-Sethian flux of the Hamilton-Jacobi equation
               CELL_LOOP(HYB_NXT, ghost, ghost)
               {
                  const real *Pc = s_Phas[sj];
                  real vp, vm;

//                first-order gradients in completely refined patches
                  if ( IsCompletelyRefined )
                  {
                     vp = GRADF1( Pc, si );
                     vm = GRADB1( Pc, si );
                  }

                  else
                  {
                     const real Ph    = Pc[si  ];
                     real       Ph_m2 = Pc[si-2];
                     real       Ph_m1 = Pc[si-1];
                     real       Ph_p1 = Pc[si+1];
                     real       Ph_p2 = Pc[si+2];

                     if ( s_Wave[sj][si] & 2 )
                     {
                        const real Step = PhaseStep4( Ph_m1 - Ph_m2, Ph - Ph_m1, Ph_p1 - Ph, Ph_p2 - Ph_p1 );

                        Ph_m1 = EQUALISE( Ph    - Step, Ph_m1 );
                        Ph_m2 = EQUALISE( Ph_m1 - Step, Ph_m2 );
                        Ph_p1 = EQUALISE( Ph    + Step, Ph_p1 );
                        Ph_p2 = EQUALISE( Ph_p1 + Step, Ph_p2 );
                     }

//                   third-order upwind-biased gradients
                     vp = real(1.0/6.0)*( -2*Ph_m1 - 3*Ph + 6*Ph_p1 - Ph_p2 );
                     vm = real(1.0/6.0)*(  2*Ph_p1 + 3*Ph - 6*Ph_m1 + Ph_m2 );
                  }

                  s_Ham[sj][si] = OSHER_SETHIAN_FLUX( vp, vm );
               } // CELL_LOOP(HYB_NXT, ghost, ghost)

#              ifdef __CUDACC__
               __syncthreads();
#              endif


//             2.4 update density and phase
               CELL_LOOP(HYB_NXT, ghost, ghost)
               {
//                quantum pressure
                  const real *LogRho = s_LogD[sj];
#                 if ( HYBRID_QP_ORDER == 4  ||  HYBRID_SCHEME == HYBRID_FOURTH )
//                fourth-order centred gradient and Laplacian of ln(rho) (needs two cells on each side, within GHOST_ZONE_PER_STAGE)
                  const real LogRho_Vel = real(1.0/6.0 )*(  LogRho[si-2] -  8*LogRho[si-1]                  +  8*LogRho[si+1] - LogRho[si+2] );
                  const real LogRho_Lap = real(1.0/12.0)*( -LogRho[si-2] + 16*LogRho[si-1] - 30*LogRho[si] + 16*LogRho[si+1] - LogRho[si+2] );
#                 else
                  const real LogRho_Vel = LogRho[si+1] - LogRho[si-1];
                  const real LogRho_Lap = LogRho[si+1] - 2*LogRho[si] + LogRho[si-1];
#                 endif
                  const real QP         = real(1.0/2.0)*LogRho_Lap + real(1.0/16.0)*SQR(LogRho_Vel);

//                increments of this stage
                  const real dDen   = Coeff1*( s_Face[sj][si] - s_Face[sj][si+1] );
                  const real dPha   = Coeff2*( QP - s_Ham[sj][si] );

                  const real De_Old = s_In[sj][DENS][si];
                  const real Ph_Old = s_In[sj][PHAS][si];
                  real De_New       = De_Old + ( WOld*s_dDen[sj][si] + WNew*dDen );
                  real Ph_New       = Ph_Old + ( WOld*s_dPha[sj][si] + WNew*dPha );
                  real dDen_Sum     = s_dDen[sj][si] + dDen;
                  real dPha_Sum     = s_dPha[sj][si] + dPha;

//                detect failure of the fluid scheme in cells with wave counterpart
//                --> use the input data instead, so that the invalid values do not reach nearby cells without wave counterpart
//                    in the next stage
//                --> the condition also catches nan
//                --> completely refined patches: only checked at the end
                  if (  !IsCompletelyRefined  &&  ( s_Wave[sj][si] & 1 )  &&
                        !( De_New > 0  &&  FABS(Ph_New - Ph_Old) <= real(M_PI) )  )
                  {
                     De_New   = De_Old;
                     Ph_New   = Ph_Old;
                     dDen_Sum = (real)0.0;
                     dPha_Sum = (real)0.0;
                  }

                  s_Dens[sj][si] = De_New;
                  s_Phas[sj][si] = Ph_New;
                  s_dDen[sj][si] = dDen_Sum;
                  s_dPha[sj][si] = dPha_Sum;
               } // CELL_LOOP(HYB_NXT, ghost, ghost)

#              ifdef __CUDACC__
               __syncthreads();
#              endif
            } // for (int Stage=0; Stage<NStage; Stage++)


//          4. write back final results to g_Fluid_In or g_Fluid_Out to save memory

//          4.1 write shared memory fluid arrays back to global memory
            CELL_LOOP(HYB_NXT, HYB_GHOST_SIZE, HYB_GHOST_SIZE)
            {
               j = j_gap + ( sj + Column0 ) % size_j ;
               k = k_gap + ( sj + Column0 ) / size_j;

               const real Ph_Old = s_In[sj][PHAS][si];
               real De_New       = s_Dens[sj][si];
               real Ph_New       = s_Phas[sj][si];

//             4.1.1 detect failure of fluid scheme
//             if cell has wave counterpart and density is negative or there is nan, use second-order finite-difference forward-in-time discretisation of wave equation
//             if cell does not have wave counterpart, unphysical field values are unexpected and should lead to the termination of the run
               if ( ( s_Wave[sj][si] & 1 ) && (De_New < 0 || De_New != De_New || Ph_New != Ph_New || FABS(Ph_New - Ph_Old) > real(M_PI) )) {
//                compute real and imaginary parts
                  const real Re_c   = SQRT(s_In[sj][DENS][si    ]) * COS(s_In[sj][PHAS][si    ]);
                  const real Re_p1  = SQRT(s_In[sj][DENS][si + 1]) * COS(s_In[sj][PHAS][si + 1]);
                  const real Re_m1  = SQRT(s_In[sj][DENS][si - 1]) * COS(s_In[sj][PHAS][si - 1]);
                  const real Im_c   = SQRT(s_In[sj][DENS][si    ]) * SIN(s_In[sj][PHAS][si    ]);
                  const real Im_p1  = SQRT(s_In[sj][DENS][si + 1]) * SIN(s_In[sj][PHAS][si + 1]);
                  const real Im_m1  = SQRT(s_In[sj][DENS][si - 1]) * SIN(s_In[sj][PHAS][si - 1]);
//                compute laplacians
                  const real Re_Lap = Re_p1 - 2 * Re_c + Re_m1;
                  const real Im_Lap = Im_p1 - 2 * Im_c + Im_m1;
//                second-order centered in space forward in time wave equation update
                  const real Re_New = Re_c - Coeff2 * Im_Lap;
                  const real Im_New = Im_c + Coeff2 * Re_Lap;
//                convert back to phase and match to old phase
                  Ph_New            = EQUALISE( Ph_Old, SATAN2(Im_New, Re_New) );
                  De_New            = SQR(Re_New) + SQR(Im_New);

//                4.1.2 do not reset the fluxes of these cells
//                --> the adjacent cell without wave counterpart has been updated by the same flux, which must be replaced by the
//                    flux of the wave scheme in the flux fix-up operation
               } // if ( ( s_Wave[sj][si] & 1 ) && ... )

               if ( FinalOut )
               {
//                apply the the minimum density check
                  De_New = (De_New < MinDens) ? MinDens : De_New;

                  Idx2 = get1D2( k, j, si, XYZ );

                  g_Fluid_Out[bx][DENS][Idx2] = De_New;
                  g_Fluid_Out[bx][PHAS][Idx2] = Ph_New;
#                 ifdef GAMER_DEBUG
                  g_Fluid_Out[bx][STUB][Idx2] = s_Wave[sj][si] & 1;
#                 endif
               } else {
                  Idx1 = get1D1( k, j, si, XYZ );

                  g_Fluid_In[bx][DENS][Idx1] = De_New;
                  g_Fluid_In[bx][PHAS][Idx1] = Ph_New;
               }

            } // CELL_LOOP(HYB_NXT, HYB_GHOST_SIZE, HYB_GHOST_SIZE)

#           ifdef  __CUDACC__
            __syncthreads();
#           endif

//          4.2 write shared memory flux arrays back to global memory
#           ifdef CONSERVE_MASS
            CELL_LOOP(HYB_NXT, HYB_GHOST_SIZE, HYB_GHOST_SIZE)
            {
               if ( StoreFlux  &&  tx == 0 )
               if ( k >= HYB_GHOST_SIZE  &&  k < HYB_NXT-HYB_GHOST_SIZE )
               if ( j >= HYB_GHOST_SIZE  &&  j < HYB_NXT-HYB_GHOST_SIZE )
               {
                  Idx3 = ( k - HYB_GHOST_SIZE ) * PS2 + ( j - HYB_GHOST_SIZE );

                  g_Flux[bx][XYZ+0][0][Idx3] = s_Flux[ty][  0 + HYB_GHOST_SIZE] / Eta;
                  g_Flux[bx][XYZ+1][0][Idx3] = s_Flux[ty][PS1 + HYB_GHOST_SIZE] / Eta;
                  g_Flux[bx][XYZ+2][0][Idx3] = s_Flux[ty][PS2 + HYB_GHOST_SIZE] / Eta;
               }
            }

#           ifdef  __CUDACC__
            __syncthreads();
#           endif
#           endif // # ifdef CONSERVE_MASS

//          4.3 update remaining number of columns
            Column0     += NColumnOnce;
            NColumnOnce  = MIN( NColumnTotal - Column0, CGPU_FLU_BLOCK_SIZE_Y );

         } // while ( Column0 < NColumnTotal )
      } // for (int bx=0; bx<NPatchGroup; bx++)
   } // #pragma omp parallel

} // FUNCTION : CUFLU_Advance



#endif // #if ( ELBDM_SCHEME == ELBDM_HYBRID )
