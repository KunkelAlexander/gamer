#include "CUFLU.h"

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



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_SecondDerivative
// Description :  Second derivative (times dh^2) of the coarse wave function along one direction
//
// Note        :  1. Same stencils as ELBDM_SecondDerivative() in InterpolateGhostZone.cpp
//-------------------------------------------------------------------------------------------------------
__device__ static
double GB_SecondDerivative( const real g_CrsPsi[][2][2][ CUBE(PS1) ], const int t, const int v, const int ijk[3], const int d,
                            const int Oct, const int Nbr[27] )
{

   const int c = ijk[d];
   const int b = ( c < GB_CRS_NXT-1-c ) ? c : GB_CRS_NXT-1-c;    // distance to the closest boundary of the region
   const int s = ( c < GB_CRS_NXT/2 ) ? 1 : -1;                  // pointing into the region

   double Sum = 0.0;

   for (int n=-4; n<=5; n++)
   {
      double Coeff;

      if ( b >= 2 )
      {
         const int m = ( n < 0 ) ? -n : n;

         if      ( b >= 4 )
            Coeff = ( m == 0 ) ? -205.0/72.0 : ( m == 1 ) ? 8.0/5.0 : ( m == 2 ) ? -1.0/5.0  : ( m == 3 ) ? 8.0/315.0 : ( m == 4 ) ? -1.0/560.0 : 0.0;
         else if ( b == 3 )
            Coeff = ( m == 0 ) ?  -49.0/18.0 : ( m == 1 ) ? 3.0/2.0 : ( m == 2 ) ? -3.0/20.0 : ( m == 3 ) ? 1.0/90.0 : 0.0;
         else
            Coeff = ( m == 0 ) ?   -5.0/2.0  : ( m == 1 ) ? 4.0/3.0 : ( m == 2 ) ? -1.0/12.0 : 0.0;
      }

      else if ( b == 1 )
         Coeff = ( n == -1 ) ? 5.0/6.0 : ( n == 0 ) ? -5.0/4.0 : ( n == 1 ) ? -1.0/3.0 : ( n == 2 ) ? 7.0/6.0 : ( n == 3 ) ? -1.0/2.0 :
                 ( n ==  4 ) ? 1.0/12.0 : 0.0;

      else
         Coeff = ( n ==  0 ) ? 15.0/4.0 : ( n == 1 ) ? -77.0/6.0 : ( n == 2 ) ? 107.0/6.0 : ( n == 3 ) ? -13.0 : ( n == 4 ) ? 61.0/12.0 :
                 ( n ==  5 ) ? -5.0/6.0 : 0.0;

      if ( Coeff != 0.0 )
      {
         int q[3] = { ijk[0], ijk[1], ijk[2] };
         q[d] += ( b >= 2 ) ? n : n*s;

         int Slot, Cell;
         GB_CoarseIdx( q[0], q[1], q[2], Oct, Nbr, Slot, Cell );

         Sum += Coeff*g_CrsPsi[Slot][t][v][Cell];
      }
   }

   return Sum;

} // FUNCTION : GB_SecondDerivative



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
//                2. One block per ghost block; 144 threads
//
// Parameter   :  g_Blk    : Array to store the wave function (NULL --> do not store)
//                g_Dens   : Array to store the density       (NULL --> do not store)
//                g_CrsPsi, g_CrsPot, g_Nbr, g_CF : See the top of this file
//                g_Matrix : Interpolation matrix [8][12]
//                Block0   : Block index of the first ghost block
//                IntTime  : 0/1 --> use the data at the old/new time directly; 2 --> interpolation in time
//                Weight   : Target time normalized to 0/1 at the old/new times
//                EtaDt    : ELBDM_ETA*dt, with dt the evolution time-step between the old and new times
//                Kin      : 0.5*EtaDt/(ELBDM_ETA*dh)^2
//                KDK      : Whether the KDK scheme is adopted
//-------------------------------------------------------------------------------------------------------
__global__
void CUFLU_ELBDM_GhostBlock_InterpolatePsi( real g_Blk[][3][ CUBE(PS1) ], real g_Dens[][ CUBE(PS1) ],
                                            const real g_CrsPsi[][2][2][ CUBE(PS1) ], const real g_CrsPot[][2][ CUBE(PS1) ],
                                            const int g_Nbr[][27], const int g_CF[][2], const real g_Matrix[],
                                            const int Block0, const int IntTime, const double Weight, const double EtaDt,
                                            const double Kin, const bool KDK )
{

   __shared__ real s_Psi[2][ CUBE(GB_CRS_NXT) ];

   const int  P   = blockIdx.x;
   const int  Oct = g_CF[P][1];
   const int *Nbr = g_Nbr[ g_CF[P][0] ];

   const double h   = Weight;
   const double H_O = 1.0 - h*h*( 3.0 - 2.0*h );
   const double H_N =       h*h*( 3.0 - 2.0*h );
   const double D_O = h*(1.0-h)*(1.0-h);
   const double D_N = -h*h*( 1.0 - h );


// 1. coarse wave function at the target time
   for (int n=threadIdx.x; n<CUBE(GB_CRS_NXT); n+=blockDim.x)
   {
      const int ijk[3] = { n%GB_CRS_NXT, n/GB_CRS_NXT%GB_CRS_NXT, n/SQR(GB_CRS_NXT) };
      int Slot, Cell;
      GB_CoarseIdx( ijk[0], ijk[1], ijk[2], Oct, Nbr, Slot, Cell );

      if ( IntTime != 2 )
      {
         s_Psi[0][n] = g_CrsPsi[Slot][IntTime][0][Cell];
         s_Psi[1][n] = g_CrsPsi[Slot][IntTime][1][Cell];
         continue;
      }

      double Lap[2][2];
      for (int t=0; t<2; t++)
      for (int v=0; v<2; v++)
      {
         Lap[t][v] = 0.0;
         for (int d=0; d<3; d++)    Lap[t][v] += GB_SecondDerivative( g_CrsPsi, t, v, ijk, d, Oct, Nbr );
      }

      const double RO     = g_CrsPsi[Slot][0][0][Cell];
      const double IO     = g_CrsPsi[Slot][0][1][Cell];
      const double RN     = g_CrsPsi[Slot][1][0][Cell];
      const double IN     = g_CrsPsi[Slot][1][1][Cell];
      const double PhiO   = EtaDt*g_CrsPot[Slot][0][Cell];
      const double PhiN   = EtaDt*g_CrsPot[Slot][1][Cell];
      const double ReO    = H_O*RO - D_O*Kin*Lap[0][1];
      const double ImO    = H_O*IO + D_O*Kin*Lap[0][0];
      const double ReN    = H_N*RN - D_N*Kin*Lap[1][1];
      const double ImN    = H_N*IN + D_N*Kin*Lap[1][0];
      const double Target = ( KDK ) ? PhiO*( h - 0.5*h*h ) + 0.5*PhiN*h*h : h*( (1.0-h)*PhiO + h*PhiN );
      const double RotO   = Target;
      const double RotN   = Target - ( ( KDK ) ? 0.5*( PhiO + PhiN ) : PhiN );
      double cO, sO, cN, sN;
      sincos( RotO, &sO, &cO );
      sincos( RotN, &sN, &cN );

      const double Re     = ( cO*ReO + sO*ImO ) + ( cN*ReN + sN*ImN );
      const double Im     = ( cO*ImO - sO*ReO ) + ( cN*ImN - sN*ReN );
      const bool   Valid  = ( fabs(PhiO) < 10.0 )  &&  ( fabs(PhiN) < 10.0 )  &&  ( fabs(Re) < HUGE_NUMBER )  &&  ( fabs(Im) < HUGE_NUMBER );

      s_Psi[0][n] = ( Valid ) ? (real)Re : (real)( (1.0-h)*RO + h*RN );
      s_Psi[1][n] = ( Valid ) ? (real)Im : (real)( (1.0-h)*IO + h*IN );
   }

   __syncthreads();


// 2. interpolation in space along x, y, and z
//    --> store 8 output cells in the first 8 cells of each line
   for (int d=0; d<3; d++)
   {
      const int N1     = ( d == 0 ) ? GB_CRS_NXT : PS1;                                    // number of lines
      const int N2     = ( d == 2 ) ? PS1        : GB_CRS_NXT;
      const int Stride = ( d == 0 ) ? 1 : ( d == 1 ) ? GB_CRS_NXT : SQR(GB_CRS_NXT);
      const int S1     = ( d == 0 ) ? GB_CRS_NXT : 1;                                      // strides between lines
      const int S2     = ( d == 2 ) ? GB_CRS_NXT : SQR(GB_CRS_NXT);

      for (int t=threadIdx.x; t<2*N1*N2; t+=blockDim.x)
      {
         real     *Line = s_Psi[ t/(N1*N2) ] + ( t%N1 )*S1 + ( t%(N1*N2)/N1 )*S2;
         real      In[GB_CRS_NXT];

         for (int i=0; i<GB_CRS_NXT; i++)    In[i] = Line[i*Stride];

         for (int o=0; o<PS1; o++)
         {
            real Sum = (real)0.0;
            for (int i=0; i<GB_CRS_NXT; i++)    Sum += g_Matrix[ o*GB_CRS_NXT + i ]*In[i];

            Line[o*Stride] = Sum;
         }
      }

      __syncthreads();
   }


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

   for (int n=threadIdx.x; n<CUBE(PS1); n+=blockDim.x)
   {
      const int i = n%PS1, j = n/PS1%PS1, k = n/SQR(PS1);
      real Sum = (real)0.0;

      for (int c=0; c<3; c++)
      for (int b=0; b<3; b++)
      for (int a=0; a<3; a++)
         Sum += Wgt[ (k&1) ? 2-c : c ]*Wgt[ (j&1) ? 2-b : b ]*Wgt[ (i&1) ? 2-a : a ]
                *GB_CoarsePot( g_CrsPot, GB_CRS_GHOST+i/2+a-1, GB_CRS_GHOST+j/2+b-1, GB_CRS_GHOST+k/2+c-1, Oct, Nbr, WO, WN );

      g_Blk[Block0+P][2][n] = Sum;
   }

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
//                g_Blk       : Potential at the previous step
//                g_Dens      : Density at the target time
//                NPatch      : Block indices >= NPatch are ghost blocks
//                WO/WN[2]    : Weights of the coarse potential at the old/new times for the [target time/previous step]
//                RhoSubtract : Background density
//                Const       : (Coefficient in front of the RHS in the Poisson eq.)*dh^2
//-------------------------------------------------------------------------------------------------------
__global__
void CUPOT_ELBDM_GhostBlock_Source( real g_Rho[][ CUBE(RHO_NXT) ], const int g_Group[], const int g_LocalPos[],
                                    const int g_Table[][64], const real g_Blk[][3][ CUBE(PS1) ], const real g_Dens[][ CUBE(PS1) ],
                                    const real g_CrsPot[][2][ CUBE(PS1) ], const int g_Nbr[][27], const int NPatch,
                                    const real WO0, const real WN0, const real WO1, const real WN1,
                                    const real RhoSubtract, const real Const )
{

   __shared__ real s_Bnd[ CUBE(GB_POT_NXT) ];

   const int  B     = GB_POT_NXT;
   const int  P     = blockIdx.x;
   const int  Group = g_Group[P/8];
   const int  Pos   = g_LocalPos[P%8];                   // also the octant of the father patch
   const int *Table = g_Table[Group];
   const int *Nbr   = g_Nbr  [Group];
   const int  i0    = (  Pos      & 1 )*PS1 + PS1;       // first cell of the target patch in the patch group including ghost zones
   const int  j0    = ( (Pos>>1)  & 1 )*PS1 + PS1;
   const int  k0    = ( (Pos>>2)  & 1 )*PS1 + PS1;
   const int  Shift = POT_GHOST_SIZE % 2;
   const real Wgt[3] = { (real)( +5.0/32.0), (real)(+30.0/32.0), (real)( -3.0/32.0) };


// 1. boundary potential in the outermost layer
   for (int n=threadIdx.x; n<CUBE(GB_POT_NXT); n+=blockDim.x)
   {
      const int i = n%B, j = n/B%B, k = n/SQR(B);

      if ( i > 0  &&  i < B-1  &&  j > 0  &&  j < B-1  &&  k > 0  &&  k < B-1 )
      {
         s_Bnd[n] = (real)0.0;
         continue;
      }

      const int  gi  = i0 + i - (RHO_GHOST_SIZE+1);
      const int  gj  = j0 + j - (RHO_GHOST_SIZE+1);
      const int  gk  = k0 + k - (RHO_GHOST_SIZE+1);
      const int  Blk = Table[ ( (gk/PS1)*4 + gj/PS1 )*4 + gi/PS1 ];
      const bool Sib = ( Blk < NPatch );

//    with sibling patches   : potential of the sibling patch in the previous step + change of the parent level since then
//    without sibling patches: parent level
      const real WO  = ( Sib ) ? WO0 - WO1 : WO0;
      const real WN  = ( Sib ) ? WN0 - WN1 : WN0;
      const bool ri  = ( i + Shift ) & 1,  rj = ( j + Shift ) & 1,  rk = ( k + Shift ) & 1;
      real Sum = (real)0.0;

      for (int c=0; c<3; c++)
      for (int b=0; b<3; b++)
      for (int a=0; a<3; a++)
         Sum += Wgt[ (rk) ? 2-c : c ]*Wgt[ (rj) ? 2-b : b ]*Wgt[ (ri) ? 2-a : a ]
                *GB_CoarsePot( g_CrsPot, ( i + Shift )/2 + a, ( j + Shift )/2 + b, ( k + Shift )/2 + c, Pos, Nbr, WO, WN );

      if ( Sib )  Sum += g_Blk[Blk][2][ ( (gk%PS1)*PS1 + gj%PS1 )*PS1 + gi%PS1 ];

      s_Bnd[n] = Sum;
   }

   __syncthreads();


// 2. source term
   for (int n=threadIdx.x; n<CUBE(RHO_NXT); n+=blockDim.x)
   {
      const int i = n%RHO_NXT, j = n/RHO_NXT%RHO_NXT, k = n/SQR(RHO_NXT);

//    2-1. density filter: F1/F2/E --> sum of the 6 nearest cells/6 second nearest cells along the axes/12 cells along the edges
      real C=(real)0.0, F1=(real)0.0, F2=(real)0.0, E=(real)0.0;

      for (int dk=-2; dk<=2; dk++)
      for (int dj=-2; dj<=2; dj++)
      for (int di=-2; di<=2; di++)
      {
         const int r2 = di*di + dj*dj + dk*dk;

         if ( r2 > 2  &&  !( r2 == 4  &&  ( di == 0 || dj == 0 )  &&  ( dj == 0 || dk == 0 )  &&  ( di == 0 || dk == 0 ) ) )
            continue;

         const int  gi  = i0 + i + di - RHO_GHOST_SIZE;
         const int  gj  = j0 + j + dj - RHO_GHOST_SIZE;
         const int  gk  = k0 + k + dk - RHO_GHOST_SIZE;
         const real Rho = g_Dens[ Table[ ( (gk/PS1)*4 + gj/PS1 )*4 + gi/PS1 ] ][ ( (gk%PS1)*PS1 + gj%PS1 )*PS1 + gi%PS1 ];

         if      ( r2 == 0 )  C   = Rho;
         else if ( r2 == 1 )  F1 += Rho;
         else if ( r2 == 2 )  E  += Rho;
         else                 F2 += Rho;
      }

      const real Lap   = (real)( 4.0/3.0 )*F1 - (real)( 1.0/12.0 )*F2 - (real)7.5*C;
      const real Quad  = F2 - (real)4.0*F1 + (real)18.0*C;
      const real Mixed = E  - (real)4.0*F1 + (real)12.0*C;

      real RHS = C - RhoSubtract + (real)( 1.0/12.0 )*Lap + (real)( 1.0/360.0 )*Quad + (real)( 2.0/360.0 + 1.0/180.0 )*Mixed;

//    2-2. boundary potential
      if ( i == 0  ||  i == RHO_NXT-1  ||  j == 0  ||  j == RHO_NXT-1  ||  k == 0  ||  k == RHO_NXT-1 )
      {
         const real *U = s_Bnd + ( (k+1)*B + j+1 )*B + i+1;
         real S[4] = { (real)0.0, (real)0.0, (real)0.0, (real)0.0 };

         for (int dk=-1; dk<=1; dk++)
         for (int dj=-1; dj<=1; dj++)
         for (int di=-1; di<=1; di++)
            S[ di*di + dj*dj + dk*dk ] += U[ ( dk*B + dj )*B + di ];

         RHS -= ( (real)14.0*S[1] + (real)3.0*S[2] + S[3] )*(real)( 1.0/30.0 )/Const;
      }

      g_Rho[P][n] = RHS;
   }

} // FUNCTION : CUPOT_ELBDM_GhostBlock_Source
#endif // #if ( RHO_NXT == 16 )



#endif // #if ( defined GPU  &&  MODEL == ELBDM  &&  defined GRAVITY  &&  FLU_GHOST_SIZE == PS1 )
