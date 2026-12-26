#include "GAMER.h"
#include <vector>

static int Table_01( const int FSide, const int CSide, const char dim, const int w01, const int w02,
                     const int w10, const int w11, const int w12, const int w20, const int w21 );
void SetTempIntPara( const int lv, const int Sg0, const double PrepTime, const double Time0, const double Time1,
                     bool &IntTime, int &Sg, int &Sg_IntT, real &Weighting, real &Weighting_IntT );


#if ( MODEL == ELBDM  &&  defined GRAVITY )
//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickRemovedBlend
// Description :  Temporal interpolation of the wave function between two stored states of a coarse level that
//                removes the gravitational kick before blending (OPT__INT_KICK_REMOVAL)
//
// Note        :  1. The state stored at the newer time T1 is post-kick, psi1 = exp(-i*Eta*Phi1*dt)*psi_drift
//                   (Gra_AdvanceDt applies exp(-i*Eta*Phi(TimeNew)*dt) after the drift), while the state at the older time T0
//                   is the post-kick state of the previous step. A linear blend of Re/Im between two phasors that differ by
//                   the rotation theta = Eta*Phi*dt has the amplitude cos(theta/2) at the midpoint (up to 15% in density
//                   at theta = 0.785, the DT__GRAVITY cap).
//                2. Remove the known kick from the newer state, blend linearly (the two states now differ only by the
//                   resolved kinetic rotation), and re-apply the partial kick exp(-i*Eta*Phi(t)*w*dt) with
//                   Phi(t) interpolated linearly, w = (t-T0)/(T1-T0).
//                3. If a stored potential value is not finite or implies |Eta*Phi*dt| > 10 (e.g., the uninitialised other
//                   sandglass of a newly created patch), return the plain Re/Im blend for this cell.
//
// Parameter   :  GetReal  : true  --> return the real part, false --> return the imaginary part
//                ReA/ImA/PotA, ReB/ImB/PotB : wave function and potential of sandglass A (FluSg) and B (FluSg_IntT)
//                WeightA/WeightB : temporal weightings of A and B
//                ANewer   : whether A is the newer one in time
//                EtaDt    : ELBDM_ETA*dt, with dt the physical kick interval of the coarse step (Mis_dTime2dt)
//-------------------------------------------------------------------------------------------------------
static real ELBDM_KickRemovedBlend( const bool GetReal,
                                    const real ReA, const real ImA, const real PotA,
                                    const real ReB, const real ImB, const real PotB,
                                    const real WeightA, const real WeightB, const bool ANewer, const real EtaDt, const bool KDK )
{
   const real ReN = ANewer ? ReA : ReB,   ImN = ANewer ? ImA : ImB,   PotN = ANewer ? PotA : PotB,   wN = ANewer ? WeightA : WeightB;
   const real ReO = ANewer ? ReB : ReA,   ImO = ANewer ? ImB : ImA,   PotO = ANewer ? PotB : PotA,   wO = ANewer ? WeightB : WeightA;

   const real PhiN = EtaDt*PotN;
   const real PhiO = EtaDt*PotO;

   if (  !( FABS(PhiN) < (real)10.0 )  ||  !( FABS(PhiO) < (real)10.0 )  )
   {
      const real ReP = wO*ReO + wN*ReN;
      const real ImP = wO*ImO + wN*ImN;
      return GetReal ? ReP : ImP;
   }

// symmetric KDK (OPT__ELBDM_KDK): the stored state at T0 lacks the first half-kick of the step T0->T1 and the one at T1 contains the second half-kick
//    psi0' = exp(-i*PhiO/2)*psi0,  psi1' = exp(+i*PhiN/2)*psi1  differ only by the drift; blend them and apply
//    exp(-i*theta(w)) with theta(w) = -PhiO/2 + PhiO*(w - w^2/2) + PhiN*w^2/2 (theta(0) = -PhiO/2 recovers psi0, theta(1) = PhiN/2 recovers psi1)
   if ( KDK )
   {
      const real hO = (real)0.5*PhiO,  hN = (real)0.5*PhiN;
      const real cO = COS( hO ),  sO = SIN( hO ),  cN = COS( hN ),  sN = SIN( hN );
      const real ReO2 =  cO*ReO + sO*ImO,   ImO2 = cO*ImO - sO*ReO;   // exp(-i hO)
      const real ReN2 =  cN*ReN - sN*ImN,   ImN2 = cN*ImN + sN*ReN;   // exp(+i hN)
      const real ReWk = wO*ReO2 + wN*ReN2,  ImWk = wO*ImO2 + wN*ImN2;
      const real th   = -hO + PhiO*( wN - (real)0.5*wN*wN ) + (real)0.5*PhiN*wN*wN;
      const real Ck   = COS( th ),  Sk = SIN( th );
      return GetReal ? ( Ck*ReWk + Sk*ImWk ) : ( Ck*ImWk - Sk*ReWk );
   }

// undo the kick of the newer state: psi*exp(+i*PhiN)
   const real C1   = COS( PhiN );
   const real S1   = SIN( PhiN );
   const real ReNu = C1*ReN - S1*ImN;
   const real ImNu = C1*ImN + S1*ReN;

// linear blend
   const real ReW  = wO*ReO + wN*ReNu;
   const real ImW  = wO*ImO + wN*ImNu;

// re-apply the partial kick exp(-i*Eta*Phi(t)*w*dt), w = wN
   const real PhiT = wN*( wO*PhiO + wN*PhiN );
   const real C2   = COS( PhiT );
   const real S2   = SIN( PhiT );

   return GetReal ? ( C2*ReW + S2*ImW ) : ( C2*ImW - S2*ReW );

} // FUNCTION : ELBDM_KickRemovedBlend


#ifdef FLOAT8
#  define KR_SINCOS( x, s, c )   sincos ( x, &(s), &(c) )
#else
#  define KR_SINCOS( x, s, c )   sincosf( x, &(s), &(c) )
#endif

//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_KickRemovedBlendBoth
// Description :  Same as ELBDM_KickRemovedBlend() but returns the real and imaginary parts together, so that the
//                trigonometric functions are evaluated once per cell rather than once per variable
//                (sincos instead of separate sin/cos; the arithmetic is otherwise identical)
//-------------------------------------------------------------------------------------------------------
static void ELBDM_KickRemovedBlendBoth( real &ReOut, real &ImOut,
                                        const real ReA, const real ImA, const real PotA,
                                        const real ReB, const real ImB, const real PotB,
                                        const real WeightA, const real WeightB, const bool ANewer, const real EtaDt, const bool KDK )
{
   const real ReN = ANewer ? ReA : ReB,   ImN = ANewer ? ImA : ImB,   PotN = ANewer ? PotA : PotB,   wN = ANewer ? WeightA : WeightB;
   const real ReO = ANewer ? ReB : ReA,   ImO = ANewer ? ImB : ImA,   PotO = ANewer ? PotB : PotA,   wO = ANewer ? WeightB : WeightA;

   const real PhiN = EtaDt*PotN;
   const real PhiO = EtaDt*PotO;

   if (  !( FABS(PhiN) < (real)10.0 )  ||  !( FABS(PhiO) < (real)10.0 )  )
   {
      ReOut = wO*ReO + wN*ReN;
      ImOut = wO*ImO + wN*ImN;
      return;
   }

   if ( KDK )
   {
      const real hO = (real)0.5*PhiO,  hN = (real)0.5*PhiN;
      real cO, sO, cN, sN;
      KR_SINCOS( hO, sO, cO );
      KR_SINCOS( hN, sN, cN );
      const real ReO2 =  cO*ReO + sO*ImO,   ImO2 = cO*ImO - sO*ReO;
      const real ReN2 =  cN*ReN - sN*ImN,   ImN2 = cN*ImN + sN*ReN;
      const real ReWk = wO*ReO2 + wN*ReN2,  ImWk = wO*ImO2 + wN*ImN2;
      const real th   = -hO + PhiO*( wN - (real)0.5*wN*wN ) + (real)0.5*PhiN*wN*wN;
      real Ck, Sk;
      KR_SINCOS( th, Sk, Ck );
      ReOut = Ck*ReWk + Sk*ImWk;
      ImOut = Ck*ImWk - Sk*ReWk;
      return;
   }

   real C1, S1;
   KR_SINCOS( PhiN, S1, C1 );
   const real ReNu = C1*ReN - S1*ImN;
   const real ImNu = C1*ImN + S1*ReN;
   const real ReW  = wO*ReO + wN*ReNu;
   const real ImW  = wO*ImO + wN*ImNu;
   const real PhiT = wN*( wO*PhiO + wN*PhiN );
   real C2, S2;
   KR_SINCOS( PhiT, S2, C2 );
   ReOut = C2*ReW + S2*ImW;
   ImOut = C2*ImW - S2*ReW;

} // FUNCTION : ELBDM_KickRemovedBlendBoth



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_SecondDerivative
// Description :  Second derivative (times dh^2) along one direction in an array without additional ghost cells
//
// Note        :  1. Adopt an eighth-order centred stencil at least four cells away from the array boundaries and gradually lower
//                   orders closer to the boundaries (fourth-order one-sided stencils in the last two cells)
//                   --> the outer cells only serve as the ghost cells of the spatial interpolation
//
// Parameter   :  In     : Input array pointing to the target cell
//                i      : Cell index along the target direction
//                Size   : Array size along the target direction (must be >= 6)
//                Stride : Stride along the target direction
//-------------------------------------------------------------------------------------------------------
static inline double ELBDM_SecondDerivative( const real *In, const int i, const int Size, const long Stride )
{

   const int  d   = MIN( i, Size-1-i );                  // distance to the closest array boundary
   const long s   = Stride;
#  define CEN( t )   ( (double)In[ (t)*s ] + (double)In[ -(t)*s ] )

   if ( d >= 4 )
      return -205.0/72.0*In[0] + 8.0/5.0*CEN(1) - 1.0/5.0*CEN(2) + 8.0/315.0*CEN(3) - 1.0/560.0*CEN(4);

   if ( d == 3 )
      return  -49.0/18.0*In[0] + 3.0/2.0*CEN(1) - 3.0/20.0*CEN(2) + 1.0/90.0*CEN(3);

   if ( d == 2 )
      return   -5.0/2.0 *In[0] + 4.0/3.0*CEN(1) - 1.0/12.0*CEN(2);

#  undef CEN

// one-sided stencils pointing into the array
   const long t = ( i < Size/2 ) ? s : -s;

   if ( d == 1 )
      return 5.0/6.0*In[-t] - 5.0/4.0*In[0] - 1.0/3.0*In[t] + 7.0/6.0*In[2*t] - 1.0/2.0*In[3*t] + 1.0/12.0*In[4*t];

   return 15.0/4.0*In[0] - 77.0/6.0*In[t] + 107.0/6.0*In[2*t] - 13.0*In[3*t] + 61.0/12.0*In[4*t] - 5.0/6.0*In[5*t];

} // FUNCTION : ELBDM_SecondDerivative



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_Laplacian
// Description :  Sum of the second derivatives (times dh^2) along all directions in all cells of an array
//
// Note        :  1. Same stencils as ELBDM_SecondDerivative() but vectorized along x
//
// Parameter   :  In   : Input array
//                Size : Array size along each direction
//                Lap  : Output array
//-------------------------------------------------------------------------------------------------------
static void ELBDM_Laplacian( const real *In, const int Size[3], double *Lap )
{

   const int  Nx = Size[0];
   const long dy = Size[0], dz = (long)Size[0]*Size[1];

   for (int k=0; k<Size[2]; k++)
   for (int j=0; j<Size[1]; j++)
   {
      const real *I = In  + k*dz + j*dy;
      double     *L = Lap + k*dz + j*dy;

//    x direction
      for (int i=0;          i<MIN(4,Nx); i++)   L[i] = ELBDM_SecondDerivative( I+i, i, Nx, 1 );
      for (int i=MAX(4,Nx-4); i<Nx;       i++)   L[i] = ELBDM_SecondDerivative( I+i, i, Nx, 1 );
#     pragma omp simd
      for (int i=4; i<Nx-4; i++)
         L[i] = -205.0/72.0*I[i] + 8.0/5.0*( (double)I[i+1] + I[i-1] ) - 1.0/5.0*( (double)I[i+2] + I[i-2] )
                + 8.0/315.0*( (double)I[i+3] + I[i-3] ) - 1.0/560.0*( (double)I[i+4] + I[i-4] );

//    y and z directions: the entire row adopts the same stencil
      for (int d=0; d<2; d++)
      {
         const int  c = ( d == 0 ) ? j       : k;
         const int  N = ( d == 0 ) ? Size[1] : Size[2];
         const long t = ( d == 0 ) ? dy      : dz;
         const int  b = MIN( c, N-1-c );

         if ( b >= 4 )
         {
#           pragma omp simd
            for (int i=0; i<Nx; i++)
               L[i] += -205.0/72.0*I[i] + 8.0/5.0*( (double)I[i+t] + I[i-t] ) - 1.0/5.0*( (double)I[i+2*t] + I[i-2*t] )
                       + 8.0/315.0*( (double)I[i+3*t] + I[i-3*t] ) - 1.0/560.0*( (double)I[i+4*t] + I[i-4*t] );
         }

         else if ( b == 3 )
         {
#           pragma omp simd
            for (int i=0; i<Nx; i++)
               L[i] += -49.0/18.0*I[i] + 3.0/2.0*( (double)I[i+t] + I[i-t] ) - 3.0/20.0*( (double)I[i+2*t] + I[i-2*t] )
                       + 1.0/90.0*( (double)I[i+3*t] + I[i-3*t] );
         }

         else if ( b == 2 )
         {
#           pragma omp simd
            for (int i=0; i<Nx; i++)
               L[i] += -5.0/2.0*I[i] + 4.0/3.0*( (double)I[i+t] + I[i-t] ) - 1.0/12.0*( (double)I[i+2*t] + I[i-2*t] );
         }

         else
         {
            const long u = ( c < N/2 ) ? t : -t;   // pointing into the array

            if ( b == 1 )
            {
#              pragma omp simd
               for (int i=0; i<Nx; i++)
                  L[i] += 5.0/6.0*I[i-u] - 5.0/4.0*I[i] - 1.0/3.0*I[i+u] + 7.0/6.0*I[i+2*u] - 1.0/2.0*I[i+3*u] + 1.0/12.0*I[i+4*u];
            }

            else
            {
#              pragma omp simd
               for (int i=0; i<Nx; i++)
                  L[i] += 15.0/4.0*I[i] - 77.0/6.0*I[i+u] + 107.0/6.0*I[i+2*u] - 13.0*I[i+3*u] + 61.0/12.0*I[i+4*u] - 5.0/6.0*I[i+5*u];
            }
         }
      } // for (int d=0; d<2; d++)
   } // j,k

} // FUNCTION : ELBDM_Laplacian



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_SinCos
// Description :  Sine and cosine with an accuracy of ~2e-16 for small arguments (|x| < 1e5), which can be vectorized by compilers
//
// Note        :  1. Range reduction to [-pi/4, pi/4] followed by the fdlibm polynomials
//-------------------------------------------------------------------------------------------------------
#pragma omp declare simd notinbranch
static inline void ELBDM_SinCos( const double x, double *Sin, double *Cos )
{

   const double n  = floor( x*6.36619772367581382433e-01 + 0.5 );
   const double r  = ( x - n*1.57079632673412561417e+00 ) - n*6.07710050650619224932e-11;
   const double z  = r*r;
   const double S  = r + r*z*( -1.66666666666666324348e-01 + z*( 8.33333333332248946124e-03 + z*( -1.98412698298579493134e-04
                       + z*( 2.75573137070700676789e-06 + z*( -2.50507602534068634195e-08 + z*1.58969099521155010221e-10 ) ) ) ) );
   const double C  = 1.0 - 0.5*z + z*z*( 4.16666666666666019037e-02 + z*( -1.38888888888741095749e-03 + z*( 2.48015872894767294178e-05
                       + z*( -2.75573143513906633035e-07 + z*( 2.08757232129817482790e-09 - z*1.13596475577881948265e-11 ) ) ) ) );

// quadrant q = 0/1/2/3
   const double q    = n - 4.0*floor( 0.25*n );
   const bool   Swap = ( q == 1.0  ||  q == 3.0 );
   const double s    = ( Swap ) ? C : S;
   const double c    = ( Swap ) ? S : C;

   *Sin = ( q >= 2.0 )              ? -s : s;
   *Cos = ( q == 1.0  ||  q == 2.0 ) ? -c : c;

} // FUNCTION : ELBDM_SinCos



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_CopyHermiteData
// Description :  Copy the wave function and potential of a single patch at two times to the input arrays of ELBDM_HermiteInTime()
//
// Parameter   :  Raw     : Output arrays: real part, imaginary part, and potential at the old and new times
//                lv, PID : Target patch
//                FluSg   : Sandglasses of the wave function at the old and new times
//                PotSg   : Sandglasses of the potential     at the old and new times
//                Loop    : Number of cells to be copied along each direction
//                DispIn  : Starting indices in the patch
//                DispOut : Starting indices in the output arrays
//                Size    : Size of the output arrays
//-------------------------------------------------------------------------------------------------------
static void ELBDM_CopyHermiteData( real *Raw[6], const int lv, const int PID, const int FluSg[2], const int PotSg[2],
                                   const int Loop[3], const int DispIn[3], const int DispOut[3], const int Size[3] )
{

   const size_t RowSize = Loop[0]*sizeof(real);

   for (int t=0; t<2; t++)
   {
      const real (*Re )[PS1][PS1] = amr->patch[ FluSg[t] ][lv][PID]->fluid[REAL];
      const real (*Im )[PS1][PS1] = amr->patch[ FluSg[t] ][lv][PID]->fluid[IMAG];
      const real (*Pot)[PS1][PS1] = amr->patch[ PotSg[t] ][lv][PID]->pot;

      for (int k=0; k<Loop[2]; k++)
      for (int j=0; j<Loop[1]; j++)
      {
         const long Out = IDX321( (long)DispOut[0], j+DispOut[1], k+DispOut[2], Size[0], Size[1] );

         memcpy( Raw[3*t+0]+Out, &Re [ k+DispIn[2] ][ j+DispIn[1] ][ DispIn[0] ], RowSize );
         memcpy( Raw[3*t+1]+Out, &Im [ k+DispIn[2] ][ j+DispIn[1] ][ DispIn[0] ], RowSize );
         memcpy( Raw[3*t+2]+Out, &Pot[ k+DispIn[2] ][ j+DispIn[1] ][ DispIn[0] ], RowSize );
      }
   }

} // FUNCTION : ELBDM_CopyHermiteData



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_HermiteInTime
// Description :  Temporal interpolation of the wave function with the time derivatives from the Schroedinger equation
//
// Note        :  1. For OPT__INT_TIME_HERMITE
//                2. After removing the phase rotation due to the potential, the wave function at both times only differs by
//                   the kinetic evolution, d(psi)/dt = i/(2*ELBDM_ETA)*Laplacian(psi)
//                   --> known values and time derivatives at both times --> cubic Hermite interpolation
//                   --> error proportional to (kinetic phase per coarse step)^4 instead of ^2 for the linear interpolation
//                3. The phase rotation due to the potential assumes a potential varying linearly in time, which is second-order
//                   accurate for both the KDK and DK schemes
//                4. Adopt linear interpolation for cells with invalid input data
//
// Parameter   :  Raw      : Input arrays: real part, imaginary part, and potential at the old and new times
//                Size     : Array size
//                Weight   : Target time normalized to 0/1 at the old/new times
//                EtaDt    : ELBDM_ETA*dt, with dt the evolution time-step between the old and new times
//                dh       : Cell size
//                KDK      : Whether the KDK scheme is adopted
//                Out_*    : Arrays to store the results
//-------------------------------------------------------------------------------------------------------
static void ELBDM_HermiteInTime( const real *const Raw[6], const int Size[3], const double Weight, const double EtaDt, const double dh,
                                 const bool KDK, real *Out_Real, real *Out_Imag )
{

   const double h       = Weight;
   const double H_O     = 1.0 - h*h*( 3.0 - 2.0*h );           // Hermite basis functions
   const double H_N     =       h*h*( 3.0 - 2.0*h );
   const double D_O     = h*SQR( 1.0 - h );
   const double D_N     = -h*h*( 1.0 - h );
   const double Kin     = 0.5*EtaDt/SQR( ELBDM_ETA*dh );       // 0.5*dt/(eta*dh^2)
   const long NCell     = (long)Size[0]*Size[1]*Size[2];
   const real *RO = Raw[0], *IO = Raw[1], *PO = Raw[2], *RN = Raw[3], *IN = Raw[4], *PN = Raw[5];

   static thread_local std::vector<double> Work;
   Work.resize( 4*NCell );

   double *Lap[4];
   for (int v=0; v<4; v++)
   {
      Lap[v] = &Work[ v*NCell ];

      ELBDM_Laplacian( Raw[ v + v/2 ], Size, Lap[v] );
   }

   const double *L0 = Lap[0], *L1 = Lap[1], *L2 = Lap[2], *L3 = Lap[3];

#  pragma omp simd
   for (long t=0; t<NCell; t++)
   {
      const double PhiO   = EtaDt*PO[t];
      const double PhiN   = EtaDt*PN[t];

//    combine values and time derivatives: i*Kin*(Re+i*Im) = -Kin*Im + i*Kin*Re
      const double ReO    = H_O*RO[t] - D_O*Kin*L1[t];
      const double ImO    = H_O*IO[t] + D_O*Kin*L0[t];
      const double ReN    = H_N*RN[t] - D_N*Kin*L3[t];
      const double ImN    = H_N*IN[t] + D_N*Kin*L2[t];

//    phase rotation due to the potential from the old/new time to the target time
//    --> KDK: potential varies linearly in time from PhiO to PhiN
//    --> DK : the kick of the entire step uses PhiN and is applied after the drift (consistent with ELBDM_KickRemovedBlend())
      const double Target = ( KDK ) ? PhiO*( h - 0.5*h*h ) + 0.5*PhiN*h*h : h*( (1.0-h)*PhiO + h*PhiN );
      const double RotO   = Target;
      const double RotN   = Target - ( ( KDK ) ? 0.5*( PhiO + PhiN ) : PhiN );
      double cO, sO, cN, sN;
      ELBDM_SinCos( RotO, &sO, &cO );
      ELBDM_SinCos( RotN, &sN, &cN );

//    multiply by exp(-i*Rot)
      const double Re = ( cO*ReO + sO*ImO ) + ( cN*ReN + sN*ImN );
      const double Im = ( cO*ImO - sO*ReO ) + ( cN*ImN - sN*ReN );

//    linear interpolation for invalid data (all comparisons are false for NaN)
      const bool Valid = ( fabs(PhiO) < 10.0 )  &  ( fabs(PhiN) < 10.0 )  &  ( fabs(Re) < HUGE_NUMBER )  &  ( fabs(Im) < HUGE_NUMBER );

      Out_Real[t] = ( Valid ) ? (real)Re : (real)( (1.0-h)*RO[t] + h*RN[t] );
      Out_Imag[t] = ( Valid ) ? (real)Im : (real)( (1.0-h)*IO[t] + h*IN[t] );
   }

} // FUNCTION : ELBDM_HermiteInTime
#endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )




//-------------------------------------------------------------------------------------------------------
// Function    :  InterpolateGhostZone
// Description :  Fill up the ghost-zone values by spatial and temporal interpolation
//
// Note        :  1. Work for Prepare_PatchData()
//                2. Use the input parameter "TVarCC" and "TVarFC" to control the target variables
//                3. Use the input parameters "IntScheme_CC/FC" to control the interpolation schemes for the
//                   cell-/face-centered variables
//                4. Invoke Interpolate() for spatial interpolation
//                5. Data preparation order: FLU -> PASSIVE -> DERIVED --> POTE --> GRA_RHO
//                   ** DERIVED must be prepared immediately after FLU and PASSIVE so that both FLU, PASSIVE, and DERIVED
//                      can be prepared at the same time for the non-periodic BC. **
//                6. Use PrepTime to determine the physical time to prepare data
//                   --> Temporal interpolation/extrapolation will be conducted automatically if PrepTime
//                       is NOT equal to the time of data stored previously (e.g., FluSgTime[0/1])
//
// Parameter   :  lv                 : Target "coarse-grid" refinement level
//                PID                : Patch ID at level "lv" used for interpolation
//                IntData_CC/FC      : Arrays to store the cell-/face-centered interpolation results
//                IntData_CC_IntTime : Array to store the cell-centered interpolation result when temporal interpolation
//                                     is required
//                                     --> Only used for ELBDM with IntPhase
//                FSide              : Fine-patch sibling index (0~25) for determining the interpolation region
//                PrepTime           : Target physical time to prepare data
//                GhostSize          : Number of ghost zones
//                IntScheme_CC       : Interpolation scheme for the cell-centered variables
//                                     --> Supported schemes include
//                                         INT_MINMOD1D : MinMod-1D
//                                         INT_MINMOD3D : MinMod-3D
//                                         INT_VANLEER  : vanLeer
//                                         INT_CQUAD    : conservative quadratic
//                                         INT_QUAD     : quadratic
//                                         INT_CQUAR    : conservative quartic
//                                         INT_QUAR     : quartic
//                IntScheme_FC       : Interpolation scheme for the face-centered variables
//                                     --> Supported schemes include
//                                         INT_MINMOD1D : MinMod-1D
//                                         INT_VANLEER  : vanLeer
//                                         INT_CQUAD    : conservative quadratic
//                                         INT_CQUAR    : conservative quartic
//                NTSib              : Number of target sibling patches along different sibling directions
//                TSib               : Target sibling indices along different sibling directions
//                TVarCC             : Target cell-centered variables to be prepared
//                                     --> Supported variables in different models:
//                                         HYDRO        : _DENS, _MOMX, _MOMY, _MOMZ, _ENGY, _VELX, _VELY, _VELZ, _PRES, _TEMP, _ENTR, _EINT
//                                                        [, _POTE] [, _MAGX_CC, _MAGY_CC, _MAGZ_CC, _MAGE_CC]
//                                         ELBDM_WAVE   : _DENS, _REAL, _IMAG [, _POTE]
//                                         ELBDM_HYBRID : _DENS, _PHAS [, _POTE]
//                                     --> _FLUID, _PASSIVE, _TOTAL, and _DERIVED apply to all models
//                NVarCC_Tot         : Total number of cell-centered variables to be prepared
//                NVarCC_Flu         : Number of cell-centered fluid variables to be prepared
//                                     --> Including passive scalars
//                TVarCCIdxList_Flu  : List recording the target cell-centered fluid and passive variable indices
//                                     ( = [0 ... NCOMP_TOTAL-1] )
//                NVarCC_Der         : Number of cell-centered derived variables to be prepared
//                TVarCCList_Der     : List recording the target cell-centered derived variables
//                TVarFC             : Target face-centered variables to be prepared
//                                     --> Supported variables in different models:
//                                         HYDRO with MHD : _MAG
//                                         ELBDM          : none
//                                     --> Note that for MHD it does NOT support preparing individual B component
//                                         (e.g., _MAGX, _MAGY, _MAGZ) since the divergenece-free interpolation
//                                         must work on all three components at once
//                NVarFC_Tot         : Total number of face-centered variables to be prepared
//                TVarFCIdxList      : List recording the target face-centered variable indices
//                                     ( = [0 ... NCOMP_MAG-1] )
//                IntPhase           : true --> Perform interpolation on rho/phase instead of real/imag parts in ELBDM
//                                     This parameter is useless for the ELBDM hybrid solver, which always interpolates rho/phase
//                FluBC              : Fluid boundary condition
//                PotBC              : Gravity boundary condition (not used currently)
//                BC_Face            : Priority of the B.C. along different boundary faces (z>y>x)
//                MinPres/Temp/Entr  : Minimum allowed pressure/temperature/entropy (<0.0 ==> off)
//                DE_Consistency     : Ensure the consistency between pressure, total energy density, and the
//                                     dual-energy variable when DUAL_ENERGY is on
//                FInterface         : B field on the coarse-fine interfaces for the divergence-preserving interpolation
//-------------------------------------------------------------------------------------------------------
void InterpolateGhostZone( const int lv, const int PID, real IntData_CC[], real IntData_FC[], real IntData_CC_IntTime[],
                           const int FSide, const double PrepTime, const int GhostSize,
                           const IntScheme_t IntScheme_CC, const IntScheme_t IntScheme_FC,
                           const int NTSib[], int *TSib[], const long TVarCC, const int NVarCC_Tot,
                           const int NVarCC_Flu, const int TVarCCIdxList_Flu[],
                           const int NVarCC_Der, const long TVarCCList_Der[],
                           const long TVarFC, const int NVarFC_Tot, const int TVarFCIdxList[],
                           const bool IntPhase, const OptFluBC_t FluBC[], const OptPotBC_t PotBC,
                           const int BC_Face[], const real MinPres, const real MinTemp, const real MinEntr,
                           const bool DE_Consistency, const real *FInterface[6] )
{

// check
#  ifdef GAMER_DEBUG
// nothing to do if GhostSize == 0
   if ( GhostSize == 0 )
   {
      Aux_Message( stderr, "WARNING : GhostSize == 0 !!\n" );
      return;
   }

// temporal interpolation should be unnecessary for the shared time-step integration
   if ( OPT__DT_LEVEL == DT_LEVEL_SHARED  &&  OPT__INT_TIME )
      Aux_Error( ERROR_INFO, "OPT__INT_TIME should be disabled when \"OPT__DT_LEVEL == DT_LEVEL_SHARED\" !!\n" );

   if ( TVarFC != _NONE )
   {
#     ifdef MHD
      if ( TVarFC != _MAG  ||  NVarFC_Tot != NCOMP_MAG )
         Aux_Error( ERROR_INFO, "must work on all three magnetic components at once !!\n" );
#     else
      Aux_Error( ERROR_INFO, "currently only MHD supports face-centered variables !!" );
#     endif
   }
#  endif // #ifdef GAMER_DEBUG


// adopt OPT__INT_PRIM and INT_REDUCE_MONO_COEFF when preparing all and only conserved variables (and magnetic field in MHD)
// --> still preserve conservation even with OPT__INT_PRIM because ghost zones do not affect conservation
#  if ( MODEL == HYDRO )
#  ifdef MHD
   const AllCons_t AllCons = ( TVarCC == _TOTAL  &&  TVarFC == _MAG ) ? ALL_CONS_YES : ALL_CONS_NO;
#  else
   const AllCons_t AllCons = ( TVarCC == _TOTAL                     ) ? ALL_CONS_YES : ALL_CONS_NO;
#  endif
   const bool      IntIter = ( AllCons == ALL_CONS_YES );

#  else // if ( MODEL == HYDRO )
   const AllCons_t AllCons = ALL_CONS_NO;
   const bool      IntIter = false;
#  endif // if ( MODEL == HYDRO ) ... else ...


// determine the target fields
#  if   ( MODEL == HYDRO )
   const bool PrepVx      = ( TVarCC & _VELX    ) ? true : false;
   const bool PrepVy      = ( TVarCC & _VELY    ) ? true : false;
   const bool PrepVz      = ( TVarCC & _VELZ    ) ? true : false;
   const bool PrepPres    = ( TVarCC & _PRES    ) ? true : false;
   const bool PrepTemp    = ( TVarCC & _TEMP    ) ? true : false;
   const bool PrepEntr    = ( TVarCC & _ENTR    ) ? true : false;
   const bool PrepEint    = ( TVarCC & _EINT    ) ? true : false;
#  ifdef MHD
   const bool PrepMagX_CC = ( TVarCC & _MAGX_CC ) ? true : false;
   const bool PrepMagY_CC = ( TVarCC & _MAGY_CC ) ? true : false;
   const bool PrepMagZ_CC = ( TVarCC & _MAGZ_CC ) ? true : false;
   const bool PrepMagE_CC = ( TVarCC & _MAGE_CC ) ? true : false;
   const bool PrepMagCC   = ( PrepMagX_CC || PrepMagY_CC || PrepMagZ_CC || PrepMagE_CC );
#  endif

#  elif ( MODEL == ELBDM )
// no derived variables yet

#  else
#  error : unsupported MODEL !!
#  endif // MODEL

#  ifdef GRAVITY
   const bool PrepPot  = ( TVarCC & _POTE ) ? true : false;
#  endif


// fluid variables for the EoS routines
#  if ( MODEL == HYDRO )
#  if ( EOS == EOS_GAMMA  ||  EOS == EOS_ISOTHERMAL )
   const int NFluForEoS = NCOMP_FLUID;    // don't need passsive scalars in EOS_GAMMA/EOS_ISOTHERMAL
#  else
   const int NFluForEoS = NCOMP_TOTAL;
#  endif
   real FluidForEoS[NFluForEoS];
#  endif


// set up parameters for the adopted interpolation scheme
   int NSide_CC_Useless, CGhost_CC, CSize_CC[3], FSize_CC[3], CSize3D_CC, FSize3D_CC;
   int NSide_FC_Useless, CGhost_FC, CSize_FC[3][3], FSize_FC[3][3], CSize3D_FC[3], FSize3D_FC[3];

   if ( NVarCC_Tot > 0 )   Int_Table( IntScheme_CC, NSide_CC_Useless, CGhost_CC );
   else                    CGhost_CC = 0;

   if ( NVarFC_Tot > 0 )   Int_Table( IntScheme_FC, NSide_FC_Useless, CGhost_FC );
   else                    CGhost_FC = 0;

   const double dh                 = amr->dh[lv];
   const int    GhostSize_Padded   = GhostSize + (GhostSize&1);         // # of interpolated cells must an even number
   const int    GhostSize_Padded_2 = GhostSize_Padded / 2;
   const int    CGrid_CC           = GhostSize_Padded_2 + 2*CGhost_CC;  // # of coarse cells required for interpolating
   const int    CGrid_FC_N         = GhostSize_Padded_2 + 1;            // cell-/face-centered variables
   const int    CGrid_FC_T         = GhostSize_Padded_2 + 2*CGhost_FC;  // (N/T = normal/transverse)
   const int    CGrid_CC_PID       = CGrid_CC   - CGhost_CC;            // # of overlapped cells between CGrid_CC/FC and PID
   const int    CGrid_FC_PID       = CGrid_FC_T - CGhost_FC;

   for (int d=0; d<3; d++)
   {
      CSize_CC[d] = TABLE_01( FSide, 'x'+d, CGrid_CC, PS1+2*CGhost_CC, CGrid_CC );
      FSize_CC[d] = TABLE_01( FSide, 'x'+d, GhostSize_Padded, PS2, GhostSize_Padded );

      for (int v=0; v<3; v++)
      {
         if ( v == d )
         {
            CSize_FC[v][d] = TABLE_01( FSide, 'x'+d, CGrid_FC_N, PS1+1, CGrid_FC_N );
            FSize_FC[v][d] = FSize_CC[d] + 1;
         }
         else
         {
            CSize_FC[v][d] = TABLE_01( FSide, 'x'+d, CGrid_FC_T, PS1+2*CGhost_FC, CGrid_FC_T );
            FSize_FC[v][d] = FSize_CC[d];
         }
      }
   }

   CSize3D_CC = CSize_CC[0]*CSize_CC[1]*CSize_CC[2];
   FSize3D_CC = FSize_CC[0]*FSize_CC[1]*FSize_CC[2];
   for (int v=0; v<3; v++)
   {
      CSize3D_FC[v] = CSize_FC[v][0]*CSize_FC[v][1]*CSize_FC[v][2];
      FSize3D_FC[v] = FSize_FC[v][0]*FSize_FC[v][1]*FSize_FC[v][2];
   }

// we assume that we only need ONE coarse-grid patch in each sibling direction
   if ( CGrid_CC_PID > PS1 )
      Aux_Error( ERROR_INFO, "CGrid_CC_PID (%d) > PATCH_SIZE (%d) !!\n", CGrid_CC_PID, PS1 );

   if ( CGrid_FC_PID > PS1 )
      Aux_Error( ERROR_INFO, "CGrid_FC_PID (%d) > PATCH_SIZE (%d) !!\n", CGrid_FC_PID, PS1 );


// coarse-grid data for interpolation (including the ghost zones on each side)
#  if ( MODEL == HYDRO  &&  defined MHD )
// IntIter requires the cell-centered B field
   const int NVarCC_Allocate = ( IntIter ) ? NVarCC_Tot+NCOMP_MAG : NVarCC_Tot;
#  else
   const int NVarCC_Allocate = NVarCC_Tot;
#  endif
   real *CData_CC_Ptr = NULL;
   real *CData_CC     = new real [ NVarCC_Allocate*CSize3D_CC ];
   real **CData_FC    = NULL;

// assuming NVarFC_Tot = either 0 or 3
   CData_FC = new real* [NVarFC_Tot];
   for (int v=0; v<NVarFC_Tot; v++)    CData_FC[v] = new real [ CSize3D_FC[v] ];


// temporal interpolation parameters
// initialised: with only _POTE requested (e.g. Gra_Prepare_Pot) the fluid block below is skipped, and the
// kick-removal (fix G) condition further down would otherwise read these uninitialised
   bool FluIntTime = false;
   int  FluSg = NULL_INT, FluSg_IntT = NULL_INT;
   real FluWeighting, FluWeighting_IntT;

// fluid
   if ( NVarCC_Flu + NVarCC_Der != 0 )
   {
      const int Sg0 = amr->FluSg[lv];
      SetTempIntPara( lv, Sg0, PrepTime, amr->FluSgTime[lv][Sg0], amr->FluSgTime[lv][1-Sg0],
                      FluIntTime, FluSg, FluSg_IntT, FluWeighting, FluWeighting_IntT );

      if ( FluIntTime  &&  OPT__DT_LEVEL == DT_LEVEL_SHARED )
         Aux_Error( ERROR_INFO, "cannot determine FluSg for OPT__DT_LEVEL == DT_LEVEL_SHARED "
                                "(lv %d, PrepTime %20.14e, SgTime[0] %20.14e, SgTime[1] %20.14e !!\n",
                    lv, PrepTime, amr->FluSgTime[lv][0], amr->FluSgTime[lv][1] );
   }

// magnetic field
#  ifdef MHD
   bool MagIntTime;
   int  MagSg, MagSg_IntT;
   real MagWeighting, MagWeighting_IntT;

// check PrepPres, PrepTemp, PrepEntr, and PrepEint since they also require B field
   if ( NVarFC_Tot>0 || PrepMagCC || IntIter || PrepPres || PrepTemp || PrepEntr || PrepEint )
   {
      const int Sg0 = amr->MagSg[lv];
      SetTempIntPara( lv, Sg0, PrepTime, amr->MagSgTime[lv][Sg0], amr->MagSgTime[lv][1-Sg0],
                      MagIntTime, MagSg, MagSg_IntT, MagWeighting, MagWeighting_IntT );

      if ( MagIntTime  &&  OPT__DT_LEVEL == DT_LEVEL_SHARED )
         Aux_Error( ERROR_INFO, "cannot determine MagSg for OPT__DT_LEVEL == DT_LEVEL_SHARED "
                                "(lv %d, PrepTime %20.14e, SgTime[0] %20.14e, SgTime[1] %20.14e !!\n",
                    lv, PrepTime, amr->MagSgTime[lv][0], amr->MagSgTime[lv][1] );
   }
#  endif // #ifdef MHD

// potential
#  ifdef GRAVITY
   bool PotIntTime;
   int  PotSg, PotSg_IntT;
   real PotWeighting, PotWeighting_IntT;

   if ( PrepPot )
   {
      const int Sg0 = amr->PotSg[lv];
      SetTempIntPara( lv, Sg0, PrepTime, amr->PotSgTime[lv][Sg0], amr->PotSgTime[lv][1-Sg0],
                      PotIntTime, PotSg, PotSg_IntT, PotWeighting, PotWeighting_IntT );

      if ( PotIntTime  &&  OPT__DT_LEVEL == DT_LEVEL_SHARED )
         Aux_Error( ERROR_INFO, "cannot determine PotSg for OPT__DT_LEVEL == DT_LEVEL_SHARED "
                                "(lv %d, PrepTime %20.14e, SgTime[0] %20.14e, SgTime[1] %20.14e !!\n",
                    lv, PrepTime, amr->PotSgTime[lv][0], amr->PotSgTime[lv][1] );
   }
#  endif // #ifdef GRAVITY


#  if ( MODEL == ELBDM  &&  defined GRAVITY )
// potential sandglass matching the two stored fluid sandglass, for the kick-removed temporal interpolation of the wave function
   bool KickRemoval = false;
   bool BlendPair   = false;   // REAL and IMAG both requested --> compute both parts of the kick-removed blend at once
   real *BlendRe = NULL, *BlendIm = NULL;   char *BlendValid = NULL;
   bool KickANewer  = false;
   int  KickPotSgA  = NULL_INT,  KickPotSgB = NULL_INT;
   real KickEtaDt   = NULL_REAL;

   if (  ( OPT__INT_KICK_REMOVAL  ||  OPT__ELBDM_KDK )  &&  OPT__SELF_GRAVITY  &&  FluIntTime  &&  !IntPhase   // patch->pot is only allocated with self-gravity (an external potential is NOT included)
#        if ( ELBDM_SCHEME == ELBDM_HYBRID )
         &&  amr->use_wave_flag[lv]
#        endif
      )
   {
      const double TimeA = amr->FluSgTime[lv][FluSg];
      const double TimeB = amr->FluSgTime[lv][FluSg_IntT];

      for (int s=0; s<2; s++)
      {
         if (  Mis_CompareRealValue( amr->PotSgTime[lv][s], TimeA, NULL, false )  )   KickPotSgA = s;
         if (  Mis_CompareRealValue( amr->PotSgTime[lv][s], TimeB, NULL, false )  )   KickPotSgB = s;
      }

      KickANewer = ( TimeA > TimeB );

//    the potential at the newer time is required; if the one at the older time is unavailable use the newer one
      const int KickPotSgNew = KickANewer ? KickPotSgA : KickPotSgB;

      if ( KickPotSgNew != NULL_INT )
      {
         if ( KickPotSgA == NULL_INT )   KickPotSgA = KickPotSgB;
         if ( KickPotSgB == NULL_INT )   KickPotSgB = KickPotSgA;

         KickRemoval = true;

         {
            bool HasRe = false, HasIm = false;
            for (int v=0; v<NVarCC_Flu; v++) {  if ( TVarCCIdxList_Flu[v] == REAL )  HasRe = true;
                                                if ( TVarCCIdxList_Flu[v] == IMAG )  HasIm = true; }
            BlendPair = ( HasRe  &&  HasIm );
            if ( BlendPair )
            {
               BlendRe    = new real [CSize3D_CC];
               BlendIm    = new real [CSize3D_CC];
               BlendValid = new char [CSize3D_CC];
               memset( BlendValid, 0, CSize3D_CC*sizeof(char) );
            }
         }
         KickEtaDt   = ELBDM_ETA*Mis_dTime2dt( MIN(TimeA, TimeB), fabs(TimeA - TimeB) );
      }
   }

// Hermite interpolation in time (OPT__INT_TIME_HERMITE): store the wave function and potential at both times
// --> skip it when some of the coarse data come from the non-periodic boundary conditions
   bool  HermiteInTime   = ( OPT__INT_TIME_HERMITE  &&  KickRemoval  &&  BlendPair  &&
                             CSize_CC[0] >= 6  &&  CSize_CC[1] >= 6  &&  CSize_CC[2] >= 6 );
   real *Hermite_Raw[6]  = { NULL, NULL, NULL, NULL, NULL, NULL };
   int   Hermite_FluSg[2], Hermite_PotSg[2];

   for (int s=0; s<NTSib[FSide]; s++)
      if ( amr->patch[0][lv][PID]->sibling[ TSib[FSide][s] ] < 0 )   HermiteInTime = false;

   if ( HermiteInTime )
   {
      for (int t=0; t<6; t++)    Hermite_Raw[t] = new real [CSize3D_CC];

//    0/1: old/new times
      Hermite_FluSg[0] = ( KickANewer ) ? FluSg_IntT : FluSg;
      Hermite_FluSg[1] = ( KickANewer ) ? FluSg      : FluSg_IntT;
      Hermite_PotSg[0] = ( KickANewer ) ? KickPotSgB : KickPotSgA;
      Hermite_PotSg[1] = ( KickANewer ) ? KickPotSgA : KickPotSgB;
   }
#  endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )


// a. fill up the central region of CData_CC[] and CData_FC[]
// ------------------------------------------------------------------------------------------------------------
   int i1, i2, j1, j2, k1, k2, Idx, TVarCCIdx_Flu, Disp1[3], Disp2[3], Loop1[3];
   double xyz_flu[3];   // corner coordinates for the user-specified fluid B.C.

   for (int d=0; d<3; d++)
   {
      Loop1  [d] = TABLE_01( FSide, 'x'+d, CGrid_CC_PID, PS1, CGrid_CC_PID );
      Disp1  [d] = TABLE_01( FSide, 'x'+d, PS1-CGrid_CC_PID, 0, 0 );
      Disp2  [d] = TABLE_01( FSide, 'x'+d, 0, CGhost_CC, CGhost_CC );
      xyz_flu[d] = TABLE_01( FSide, 'x'+d, amr->patch[0][lv][PID]->EdgeL[d] + (0.5+PS1-CGrid_CC_PID)*dh,
                                           amr->patch[0][lv][PID]->EdgeL[d] + (0.5-CGhost_CC)*dh,
                                           amr->patch[0][lv][PID]->EdgeL[d] + (0.5-CGhost_CC)*dh );
   }


// a1. fluid data
   CData_CC_Ptr = CData_CC;

   for (int v=0; v<NVarCC_Flu; v++)
   {
      TVarCCIdx_Flu = TVarCCIdxList_Flu[v];

#     if ( MODEL == ELBDM  &&  defined GRAVITY )
//    wave function with the Hermite interpolation in time --> only copy data here
      if (  HermiteInTime  &&  ( TVarCCIdx_Flu == REAL  ||  TVarCCIdx_Flu == IMAG )  )
      {
         if ( TVarCCIdx_Flu == REAL )
            ELBDM_CopyHermiteData( Hermite_Raw, lv, PID, Hermite_FluSg, Hermite_PotSg, Loop1, Disp1, Disp2, CSize_CC );

         CData_CC_Ptr += CSize3D_CC;
         continue;
      }
#     endif

      for (int k=0; k<Loop1[2]; k++)   {  k1 = k + Disp1[2];   k2 = k + Disp2[2];
      for (int j=0; j<Loop1[1]; j++)   {  j1 = j + Disp1[1];   j2 = j + Disp2[1];
                                          Idx = IDX321( Disp2[0], j2, k2, CSize_CC[0], CSize_CC[1] );
      for (i1=Disp1[0]; i1<Disp1[0]+Loop1[0]; i1++)   {

         CData_CC_Ptr[Idx] = amr->patch[FluSg][lv][PID]->fluid[TVarCCIdx_Flu][k1][j1][i1];

//       temporal interpolation
//       --> for IntPhase, apply temporal interpolation to density/phase instead of real/imaginary parts for better accuracy
#        if ( MODEL == ELBDM )
#        if ( ELBDM_SCHEME == ELBDM_HYBRID )
//       for fluid patches, we do not require the IntPhase flag and therefore only check whether FluIntTime is set
         if (   ( amr->use_wave_flag[lv] == true  && FluIntTime && !IntPhase )
             || ( amr->use_wave_flag[lv] == false && FluIntTime )  )
#        else
         if ( FluIntTime  &&  !IntPhase )
#        endif
#        else // #if ( MODEL == ELBDM )
         if ( FluIntTime )
#        endif // #if ( MODEL == ELBDM ) ... else ...
         CData_CC_Ptr[Idx] =   FluWeighting     *CData_CC_Ptr[Idx]
                             + FluWeighting_IntT*amr->patch[FluSg_IntT][lv][PID]->fluid[TVarCCIdx_Flu][k1][j1][i1];

#        if ( MODEL == ELBDM  &&  defined GRAVITY )
//       temporal interpolation with the kick removed (overwrites the plain Re/Im blend above)
         if (  KickRemoval  &&  ( TVarCCIdx_Flu == REAL  ||  TVarCCIdx_Flu == IMAG )  )
         {
            if ( BlendPair )
            {
               if ( BlendValid[Idx] )
               {
                  CData_CC_Ptr[Idx] = ( TVarCCIdx_Flu == REAL ) ? BlendRe[Idx] : BlendIm[Idx];
                  BlendValid[Idx]   = 0;
               }
               else
               {
                  real BlendR, BlendI;
                  ELBDM_KickRemovedBlendBoth( BlendR, BlendI,
                                amr->patch[FluSg    ][lv][PID]->fluid[REAL][k1][j1][i1],
                                amr->patch[FluSg    ][lv][PID]->fluid[IMAG][k1][j1][i1],
                                amr->patch[KickPotSgA][lv][PID]->pot[k1][j1][i1],
                                amr->patch[FluSg_IntT][lv][PID]->fluid[REAL][k1][j1][i1],
                                amr->patch[FluSg_IntT][lv][PID]->fluid[IMAG][k1][j1][i1],
                                amr->patch[KickPotSgB][lv][PID]->pot[k1][j1][i1],
                                FluWeighting, FluWeighting_IntT, KickANewer, KickEtaDt, OPT__ELBDM_KDK );
                  BlendRe[Idx] = BlendR;   BlendIm[Idx] = BlendI;   BlendValid[Idx] = 1;
                  CData_CC_Ptr[Idx] = ( TVarCCIdx_Flu == REAL ) ? BlendR : BlendI;
               }
            }
            else
            CData_CC_Ptr[Idx] = ELBDM_KickRemovedBlend( TVarCCIdx_Flu == REAL,
                                amr->patch[FluSg    ][lv][PID]->fluid[REAL][k1][j1][i1],
                                amr->patch[FluSg    ][lv][PID]->fluid[IMAG][k1][j1][i1],
                                amr->patch[KickPotSgA][lv][PID]->pot[k1][j1][i1],
                                amr->patch[FluSg_IntT][lv][PID]->fluid[REAL][k1][j1][i1],
                                amr->patch[FluSg_IntT][lv][PID]->fluid[IMAG][k1][j1][i1],
                                amr->patch[KickPotSgB][lv][PID]->pot[k1][j1][i1],
                                FluWeighting, FluWeighting_IntT, KickANewer, KickEtaDt, OPT__ELBDM_KDK );
         }

#        endif
         Idx ++;
      }}}

      CData_CC_Ptr += CSize3D_CC;
   } // for (int v=0; v<NVarCC_Flu; v++)


// a2. derived variables
#  if   ( MODEL == HYDRO )
   if ( PrepVx )
   {
      for (int k=0; k<Loop1[2]; k++)   {  k1 = k + Disp1[2];   k2 = k + Disp2[2];
      for (int j=0; j<Loop1[1]; j++)   {  j1 = j + Disp1[1];   j2 = j + Disp2[1];
                                          Idx = IDX321( Disp2[0], j2, k2, CSize_CC[0], CSize_CC[1] );
      for (i1=Disp1[0]; i1<Disp1[0]+Loop1[0]; i1++)   {

         CData_CC_Ptr[Idx] = amr->patch[FluSg][lv][PID]->fluid[MOMX][k1][j1][i1] /
                             amr->patch[FluSg][lv][PID]->fluid[DENS][k1][j1][i1];

         if ( FluIntTime ) // temporal interpolation
         CData_CC_Ptr[Idx] =   FluWeighting     *CData_CC_Ptr[Idx]
                             + FluWeighting_IntT*( amr->patch[FluSg_IntT][lv][PID]->fluid[MOMX][k1][j1][i1] /
                                                   amr->patch[FluSg_IntT][lv][PID]->fluid[DENS][k1][j1][i1] );
         Idx ++;
      }}}

      CData_CC_Ptr += CSize3D_CC;
   } // if ( PrepVx )

   if ( PrepVy )
   {
      for (int k=0; k<Loop1[2]; k++)   {  k1 = k + Disp1[2];   k2 = k + Disp2[2];
      for (int j=0; j<Loop1[1]; j++)   {  j1 = j + Disp1[1];   j2 = j + Disp2[1];
                                          Idx = IDX321( Disp2[0], j2, k2, CSize_CC[0], CSize_CC[1] );
      for (i1=Disp1[0]; i1<Disp1[0]+Loop1[0]; i1++)   {

         CData_CC_Ptr[Idx] = amr->patch[FluSg][lv][PID]->fluid[MOMY][k1][j1][i1] /
                             amr->patch[FluSg][lv][PID]->fluid[DENS][k1][j1][i1];

         if ( FluIntTime ) // temporal interpolation
         CData_CC_Ptr[Idx] =   FluWeighting     *CData_CC_Ptr[Idx]
                             + FluWeighting_IntT*( amr->patch[FluSg_IntT][lv][PID]->fluid[MOMY][k1][j1][i1] /
                                                   amr->patch[FluSg_IntT][lv][PID]->fluid[DENS][k1][j1][i1] );
         Idx ++;
      }}}

      CData_CC_Ptr += CSize3D_CC;
   } // if ( PrepVy )

   if ( PrepVz )
   {
      for (int k=0; k<Loop1[2]; k++)   {  k1 = k + Disp1[2];   k2 = k + Disp2[2];
      for (int j=0; j<Loop1[1]; j++)   {  j1 = j + Disp1[1];   j2 = j + Disp2[1];
                                          Idx = IDX321( Disp2[0], j2, k2, CSize_CC[0], CSize_CC[1] );
      for (i1=Disp1[0]; i1<Disp1[0]+Loop1[0]; i1++)   {

         CData_CC_Ptr[Idx] = amr->patch[FluSg][lv][PID]->fluid[MOMZ][k1][j1][i1] /
                             amr->patch[FluSg][lv][PID]->fluid[DENS][k1][j1][i1];

         if ( FluIntTime ) // temporal interpolation
         CData_CC_Ptr[Idx] =   FluWeighting     *CData_CC_Ptr[Idx]
                             + FluWeighting_IntT*( amr->patch[FluSg_IntT][lv][PID]->fluid[MOMZ][k1][j1][i1] /
                                                   amr->patch[FluSg_IntT][lv][PID]->fluid[DENS][k1][j1][i1] );
         Idx ++;
      }}}

      CData_CC_Ptr += CSize3D_CC;
   } // if ( PrepVz )

   if ( PrepPres )
   {
      for (int k=0; k<Loop1[2]; k++)   {  k1 = k + Disp1[2];   k2 = k + Disp2[2];
      for (int j=0; j<Loop1[1]; j++)   {  j1 = j + Disp1[1];   j2 = j + Disp2[1];
                                          Idx = IDX321( Disp2[0], j2, k2, CSize_CC[0], CSize_CC[1] );
      for (i1=Disp1[0]; i1<Disp1[0]+Loop1[0]; i1++)   {

         for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg][lv][PID]->fluid[v][k1][j1][i1];

//###REVISE: support dual energy
#        ifdef MHD
         const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, PID, i1, j1, k1, MagSg );
#        else
         const real Emag = NULL_REAL;
#        endif
         CData_CC_Ptr[Idx] = Hydro_Con2Pres( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                             FluidForEoS[MOMZ], FluidForEoS[ENGY], FluidForEoS+NCOMP_FLUID,
                                             (MinPres>=(real)0.0), MinPres, PassiveFloorMask, Emag,
                                             EoS_DensEint2Pres_CPUPtr, EoS_GuessHTilde_CPUPtr, EoS_HTilde2Temp_CPUPtr,
                                             EoS_AuxArray_Flt, EoS_AuxArray_Int,
                                             h_EoS_Table, NULL );

         if ( FluIntTime ) // temporal interpolation
         {
            for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg_IntT][lv][PID]->fluid[v][k1][j1][i1];

#           ifdef MHD
            const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, PID, i1, j1, k1, MagSg_IntT );
#           else
            const real Emag = NULL_REAL;
#           endif
            CData_CC_Ptr[Idx] =
               FluWeighting     *CData_CC_Ptr[Idx]
             + FluWeighting_IntT*Hydro_Con2Pres( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                                 FluidForEoS[MOMZ], FluidForEoS[ENGY], FluidForEoS+NCOMP_FLUID,
                                                 (MinPres>=(real)0.0), MinPres, PassiveFloorMask, Emag,
                                                 EoS_DensEint2Pres_CPUPtr, EoS_GuessHTilde_CPUPtr, EoS_HTilde2Temp_CPUPtr,
                                                 EoS_AuxArray_Flt, EoS_AuxArray_Int,
                                                 h_EoS_Table, NULL );
         }

         Idx ++;
      }}}

      CData_CC_Ptr += CSize3D_CC;
   } // if ( PrepPres )

   if ( PrepTemp )
   {
      for (int k=0; k<Loop1[2]; k++)   {  k1 = k + Disp1[2];   k2 = k + Disp2[2];
      for (int j=0; j<Loop1[1]; j++)   {  j1 = j + Disp1[1];   j2 = j + Disp2[1];
                                          Idx = IDX321( Disp2[0], j2, k2, CSize_CC[0], CSize_CC[1] );
      for (i1=Disp1[0]; i1<Disp1[0]+Loop1[0]; i1++)   {

         for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg][lv][PID]->fluid[v][k1][j1][i1];

//###REVISE: support dual energy
#        ifdef MHD
         const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, PID, i1, j1, k1, MagSg );
#        else
         const real Emag = NULL_REAL;
#        endif
         CData_CC_Ptr[Idx] = Hydro_Con2Temp( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                             FluidForEoS[MOMZ], FluidForEoS[ENGY], FluidForEoS+NCOMP_FLUID,
                                             (MinTemp>=(real)0.0), MinTemp, PassiveFloorMask, Emag,
                                             EoS_DensEint2Temp_CPUPtr, EoS_GuessHTilde_CPUPtr, EoS_HTilde2Temp_CPUPtr,
                                             EoS_AuxArray_Flt, EoS_AuxArray_Int, h_EoS_Table );

         if ( FluIntTime ) // temporal interpolation
         {
            for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg_IntT][lv][PID]->fluid[v][k1][j1][i1];

#           ifdef MHD
            const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, PID, i1, j1, k1, MagSg_IntT );
#           else
            const real Emag = NULL_REAL;
#           endif
            CData_CC_Ptr[Idx] =
               FluWeighting     *CData_CC_Ptr[Idx]
             + FluWeighting_IntT*Hydro_Con2Temp( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                                 FluidForEoS[MOMZ], FluidForEoS[ENGY], FluidForEoS+NCOMP_FLUID,
                                                 (MinTemp>=(real)0.0), MinTemp, PassiveFloorMask, Emag,
                                                 EoS_DensEint2Temp_CPUPtr, EoS_GuessHTilde_CPUPtr, EoS_HTilde2Temp_CPUPtr,
                                                 EoS_AuxArray_Flt, EoS_AuxArray_Int, h_EoS_Table );
         }

         Idx ++;
      }}}

      CData_CC_Ptr += CSize3D_CC;
   } // if ( PrepTemp )

#  ifndef SRHD
   if ( PrepEntr )
   {
      for (int k=0; k<Loop1[2]; k++)   {  k1 = k + Disp1[2];   k2 = k + Disp2[2];
      for (int j=0; j<Loop1[1]; j++)   {  j1 = j + Disp1[1];   j2 = j + Disp2[1];
                                          Idx = IDX321( Disp2[0], j2, k2, CSize_CC[0], CSize_CC[1] );
      for (i1=Disp1[0]; i1<Disp1[0]+Loop1[0]; i1++)   {

         for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg][lv][PID]->fluid[v][k1][j1][i1];

#        ifdef MHD
         const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, PID, i1, j1, k1, MagSg );
#        else
         const real Emag = NULL_REAL;
#        endif
         CData_CC_Ptr[Idx] = Hydro_Con2Entr( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                             FluidForEoS[MOMZ], FluidForEoS[ENGY], FluidForEoS+NCOMP_FLUID,
                                             (MinEntr>=(real)0.0), MinEntr, PassiveFloorMask, Emag,
                                             EoS_DensEint2Entr_CPUPtr, EoS_AuxArray_Flt, EoS_AuxArray_Int,
                                             h_EoS_Table );

         if ( FluIntTime ) // temporal interpolation
         {
            for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg_IntT][lv][PID]->fluid[v][k1][j1][i1];

#           ifdef MHD
            const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, PID, i1, j1, k1, MagSg_IntT );
#           else
            const real Emag = NULL_REAL;
#           endif
            CData_CC_Ptr[Idx] =
               FluWeighting     *CData_CC_Ptr[Idx]
             + FluWeighting_IntT*Hydro_Con2Entr( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                                 FluidForEoS[MOMZ], FluidForEoS[ENGY], FluidForEoS+NCOMP_FLUID,
                                                 (MinEntr>=(real)0.0), MinEntr, PassiveFloorMask, Emag,
                                                 EoS_DensEint2Entr_CPUPtr, EoS_AuxArray_Flt, EoS_AuxArray_Int,
                                                 h_EoS_Table );
         }

         Idx ++;
      }}}

      CData_CC_Ptr += CSize3D_CC;
   } // if ( PrepEntr )
#  endif // #ifndef SRHD

   if ( PrepEint )
   {
      for (int k=0; k<Loop1[2]; k++)   {  k1 = k + Disp1[2];   k2 = k + Disp2[2];
      for (int j=0; j<Loop1[1]; j++)   {  j1 = j + Disp1[1];   j2 = j + Disp2[1];
                                          Idx = IDX321( Disp2[0], j2, k2, CSize_CC[0], CSize_CC[1] );
      for (i1=Disp1[0]; i1<Disp1[0]+Loop1[0]; i1++)   {

         for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg][lv][PID]->fluid[v][k1][j1][i1];

//###REVISE: support dual energy
#        ifdef MHD
         const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, PID, i1, j1, k1, MagSg );
#        else
         const real Emag = NULL_REAL;
#        endif
         const bool CheckMinEint_No = false; // floor value is not supported for now
         CData_CC_Ptr[Idx] = Hydro_Con2Eint( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                             FluidForEoS[MOMZ], FluidForEoS[ENGY],
                                             CheckMinEint_No, NULL_REAL, PassiveFloorMask, Emag,
                                             EoS_GuessHTilde_CPUPtr, EoS_HTilde2Temp_CPUPtr,
                                             EoS_AuxArray_Flt, EoS_AuxArray_Int, h_EoS_Table );

         if ( FluIntTime ) // temporal interpolation
         {
            for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg_IntT][lv][PID]->fluid[v][k1][j1][i1];

#           ifdef MHD
            const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, PID, i1, j1, k1, MagSg_IntT );
#           else
            const real Emag = NULL_REAL;
#           endif
            CData_CC_Ptr[Idx] =
               FluWeighting     *CData_CC_Ptr[Idx]
             + FluWeighting_IntT*Hydro_Con2Eint( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                                 FluidForEoS[MOMZ], FluidForEoS[ENGY],
                                                 CheckMinEint_No, NULL_REAL, PassiveFloorMask, Emag,
                                                 EoS_GuessHTilde_CPUPtr, EoS_HTilde2Temp_CPUPtr,
                                                 EoS_AuxArray_Flt, EoS_AuxArray_Int, h_EoS_Table );
         }

         Idx ++;
      }}}

      CData_CC_Ptr += CSize3D_CC;
   } // if ( PrepEint )

#  ifdef MHD
   if ( PrepMagCC || IntIter )
   {
      for (int k=0; k<Loop1[2]; k++)   {  k1 = k + Disp1[2];   k2 = k + Disp2[2];
      for (int j=0; j<Loop1[1]; j++)   {  j1 = j + Disp1[1];   j2 = j + Disp2[1];
                                          Idx = IDX321( Disp2[0], j2, k2, CSize_CC[0], CSize_CC[1] );
      for (i1=Disp1[0]; i1<Disp1[0]+Loop1[0]; i1++)   {

         real B_CC[NCOMP_MAG];
         int  OffsetB = 0;

         MHD_GetCellCenteredBFieldInPatch( B_CC, lv, PID, i1, j1, k1, MagSg );

         if ( PrepMagX_CC || IntIter ) { CData_CC_Ptr[ Idx + OffsetB ] = B_CC[MAGX];  OffsetB += CSize3D_CC; }
         if ( PrepMagY_CC || IntIter ) { CData_CC_Ptr[ Idx + OffsetB ] = B_CC[MAGY];  OffsetB += CSize3D_CC; }
         if ( PrepMagZ_CC || IntIter ) { CData_CC_Ptr[ Idx + OffsetB ] = B_CC[MAGZ];  OffsetB += CSize3D_CC; }
         if ( PrepMagE_CC )            { CData_CC_Ptr[ Idx + OffsetB ] = (real)0.5*( SQR(B_CC[MAGX]) + SQR(B_CC[MAGY]) + SQR(B_CC[MAGZ]) ); }

         if ( FluIntTime ) // temporal interpolation
         {
            OffsetB = 0;

            MHD_GetCellCenteredBFieldInPatch( B_CC, lv, PID, i1, j1, k1, MagSg_IntT );

            if ( PrepMagX_CC || IntIter ) {
               CData_CC_Ptr[ Idx + OffsetB ] =   FluWeighting     *CData_CC_Ptr[ Idx + OffsetB ]
                                               + FluWeighting_IntT*B_CC[MAGX];
               OffsetB += CSize3D_CC;
            }

            if ( PrepMagY_CC || IntIter ) {
               CData_CC_Ptr[ Idx + OffsetB ] =   FluWeighting     *CData_CC_Ptr[ Idx + OffsetB ]
                                               + FluWeighting_IntT*B_CC[MAGY];
               OffsetB += CSize3D_CC;
            }

            if ( PrepMagZ_CC || IntIter ) {
               CData_CC_Ptr[ Idx + OffsetB ] =   FluWeighting     *CData_CC_Ptr[ Idx + OffsetB ]
                                               + FluWeighting_IntT*B_CC[MAGZ];
               OffsetB += CSize3D_CC;
            }

            if ( PrepMagE_CC ) {
               CData_CC_Ptr[ Idx + OffsetB ] =   FluWeighting     *CData_CC_Ptr[ Idx + OffsetB ]
                                               + FluWeighting_IntT*(real)0.5*( SQR(B_CC[MAGX]) + SQR(B_CC[MAGY]) + SQR(B_CC[MAGZ]) );
            }
         } // if ( FluIntTime )

         Idx ++;
      }}}

      if ( PrepMagX_CC || IntIter )    CData_CC_Ptr += CSize3D_CC;
      if ( PrepMagY_CC || IntIter )    CData_CC_Ptr += CSize3D_CC;
      if ( PrepMagZ_CC || IntIter )    CData_CC_Ptr += CSize3D_CC;
      if ( PrepMagE_CC )               CData_CC_Ptr += CSize3D_CC;
   } // if ( PrepMagCC )
#  endif // #ifdef MHD


#  elif ( MODEL == ELBDM )
// no derived variables yet


#  else
#  error : unsupported MODEL !!
#  endif // MODEL


#  ifdef GRAVITY
// a3. potential data
   if ( PrepPot )
   {
      for (int k=0; k<Loop1[2]; k++)   {  k1 = k + Disp1[2];   k2 = k + Disp2[2];
      for (int j=0; j<Loop1[1]; j++)   {  j1 = j + Disp1[1];   j2 = j + Disp2[1];
                                          Idx = IDX321( Disp2[0], j2, k2, CSize_CC[0], CSize_CC[1] );
      for (i1=Disp1[0]; i1<Disp1[0]+Loop1[0]; i1++)   {

         CData_CC_Ptr[Idx] = amr->patch[PotSg][lv][PID]->pot[k1][j1][i1];

         if ( PotIntTime ) // temporal interpolation
         CData_CC_Ptr[Idx] =   PotWeighting     *CData_CC_Ptr[Idx]
                             + PotWeighting_IntT*amr->patch[PotSg_IntT][lv][PID]->pot[k1][j1][i1];

         Idx ++;
      }}}

      CData_CC_Ptr += CSize3D_CC;
   } // if ( PrepPot )
#  endif // #ifdef GRAVITY


// a4. face-centered variables (e.g., magnetic field)
   for (int v=0; v<NVarFC_Tot; v++)
   {
      const int TVarFCIdx = TVarFCIdxList[v];

#     ifdef MHD
//    set array indices
      const int norm_dir = ( TVarFCIdx == MAGX ) ? 0 :
                           ( TVarFCIdx == MAGY ) ? 1 :
                           ( TVarFCIdx == MAGZ ) ? 2 : -1;
#     ifdef GAMER_DEBUG
      if ( norm_dir == -1 )   Aux_Error( ERROR_INFO, "Target face-centered variable != MAGX/Y/Z !!\n" );
#     endif

      int ijk_os[3], ijk_oe[3], size_i[3], disp_i[3], idx_i, idx_o, ii, ji, ki;  // s/e=start/end; i/o=in/out

      for (int d=0; d<3; d++)
      {
         if ( d == norm_dir )
         {
            ijk_os[d] = 0;
            ijk_oe[d] = CSize_FC[v][d];
            size_i[d] = PS1 + 1;
            disp_i[d] = TABLE_01( FSide, 'x'+d, PS1-GhostSize_Padded_2, 0, 0 );
         }

         else
         {
            ijk_os[d] = TABLE_01( FSide, 'x'+d, 0, CGhost_FC, CGhost_FC );
            ijk_oe[d] = ijk_os[d] + TABLE_01( FSide, 'x'+d, CGrid_FC_PID, PS1, CGrid_FC_PID );
            size_i[d] = PS1;
            disp_i[d] = TABLE_01( FSide, 'x'+d, PS1-CGrid_FC_PID, 0, 0 ) - ijk_os[d];
         }
      }


//    copy data
      for (int ko=ijk_os[2]; ko<ijk_oe[2]; ko++)   {  ki    = ko + disp_i[2];
      for (int jo=ijk_os[1]; jo<ijk_oe[1]; jo++)   {  ji    = jo + disp_i[1];
                                                      idx_i = IDX321( ijk_os[0]+disp_i[0], ji, ki, size_i[0], size_i[1] );
                                                      idx_o = IDX321( ijk_os[0],           jo, ko, CSize_FC[v][0], CSize_FC[v][1] );
      for (int io=ijk_os[0]; io<ijk_oe[0]; io++)   {

         CData_FC[v][idx_o] = amr->patch[MagSg][lv][PID]->magnetic[TVarFCIdx][idx_i];

         if ( MagIntTime ) // temporal interpolation
         CData_FC[v][idx_o] =   MagWeighting     *CData_FC[v][idx_o]
                              + MagWeighting_IntT*amr->patch[MagSg_IntT][lv][PID]->magnetic[TVarFCIdx][idx_i];

         idx_i ++;
         idx_o ++;
      }}}

#     else
      Aux_Error( ERROR_INFO, "currently only MHD supports face-centered variables !!" );
#     endif // #ifdef MHD ... else ...
   } // for (int v=0; v<NVarFC_Tot; v++)



// b. fill up the ghost zone of CData_CC[] and CData_FC[]
// ------------------------------------------------------------------------------------------------------------
   int Loop2[3], Disp3[3], Disp4[3], CSide, SibPID, BC_Sibling, BC_Idx_Start[3], BC_Idx_End[3];

   for (int s=0; s<NTSib[FSide]; s++)
   {
      CSide  = TSib[FSide][s];
      SibPID = amr->patch[0][lv][PID]->sibling[CSide];

      for (int d=0; d<3; d++)
      {
         Loop2[d] = Table_01( FSide, CSide, 'x'+d, CGrid_CC_PID, CGhost_CC, CGhost_CC, PS1, CGhost_CC, CGhost_CC, CGrid_CC_PID );
         Disp3[d] = Table_01( FSide, CSide, 'x'+d, 0, CGrid_CC_PID, 0, CGhost_CC, CGhost_CC+PS1, 0, CGhost_CC );
         Disp4[d] = Table_01( FSide, CSide, 'x'+d, PS1-CGrid_CC_PID, 0, PS1-CGhost_CC, 0, 0, PS1-CGhost_CC, 0 );
      }


//    b1. if the target sibling patch exists --> just copy data from the nearby patch at the same level
      if ( SibPID >= 0 )
      {
         CData_CC_Ptr = CData_CC;

//       b1-1. fluid data
         for (int v=0; v<NVarCC_Flu; v++)
         {
            TVarCCIdx_Flu = TVarCCIdxList_Flu[v];

#           if ( MODEL == ELBDM  &&  defined GRAVITY )
//          wave function with the Hermite interpolation in time --> only copy data here
            if (  HermiteInTime  &&  ( TVarCCIdx_Flu == REAL  ||  TVarCCIdx_Flu == IMAG )  )
            {
               if ( TVarCCIdx_Flu == REAL )
                  ELBDM_CopyHermiteData( Hermite_Raw, lv, SibPID, Hermite_FluSg, Hermite_PotSg, Loop2, Disp4, Disp3, CSize_CC );

               CData_CC_Ptr += CSize3D_CC;
               continue;
            }
#           endif

            for (int k=0; k<Loop2[2]; k++)   {  k1 = k + Disp3[2];   k2 = k + Disp4[2];
            for (int j=0; j<Loop2[1]; j++)   {  j1 = j + Disp3[1];   j2 = j + Disp4[1];
                                                Idx = IDX321( Disp3[0], j1, k1, CSize_CC[0], CSize_CC[1] );
            for (i2=Disp4[0]; i2<Disp4[0]+Loop2[0]; i2++)   {

               CData_CC_Ptr[Idx] = amr->patch[FluSg][lv][SibPID]->fluid[TVarCCIdx_Flu][k2][j2][i2];

//             temporal interpolation
//             --> for IntPhase, apply temporal interpolation to density/phase instead of real/imaginary parts for better accuracy
#              if ( MODEL == ELBDM )
#              if ( ELBDM_SCHEME == ELBDM_HYBRID )
               if (   ( amr->use_wave_flag[lv] == true  && FluIntTime && !IntPhase )
                   || ( amr->use_wave_flag[lv] == false && FluIntTime )  )
#              else
               if ( FluIntTime  &&  !IntPhase )
#              endif
#              else // #if ( MODEL == ELBDM )
               if ( FluIntTime )
#              endif // #if ( MODEL == ELBDM ) ... else ...
               CData_CC_Ptr[Idx] =   FluWeighting     *CData_CC_Ptr[Idx]
                                   + FluWeighting_IntT*amr->patch[FluSg_IntT][lv][SibPID]->fluid[TVarCCIdx_Flu][k2][j2][i2];

#              if ( MODEL == ELBDM  &&  defined GRAVITY )
//             temporal interpolation with the kick removed (overwrites the plain Re/Im blend above)
               if (  KickRemoval  &&  ( TVarCCIdx_Flu == REAL  ||  TVarCCIdx_Flu == IMAG )  )
               {
                  if ( BlendPair )
                  {
                     if ( BlendValid[Idx] )
                     {
                        CData_CC_Ptr[Idx] = ( TVarCCIdx_Flu == REAL ) ? BlendRe[Idx] : BlendIm[Idx];
                        BlendValid[Idx]   = 0;
                     }
                     else
                     {
                        real BlendR, BlendI;
                        ELBDM_KickRemovedBlendBoth( BlendR, BlendI,
                                      amr->patch[FluSg    ][lv][SibPID]->fluid[REAL][k2][j2][i2],
                                      amr->patch[FluSg    ][lv][SibPID]->fluid[IMAG][k2][j2][i2],
                                      amr->patch[KickPotSgA][lv][SibPID]->pot[k2][j2][i2],
                                      amr->patch[FluSg_IntT][lv][SibPID]->fluid[REAL][k2][j2][i2],
                                      amr->patch[FluSg_IntT][lv][SibPID]->fluid[IMAG][k2][j2][i2],
                                      amr->patch[KickPotSgB][lv][SibPID]->pot[k2][j2][i2],
                                      FluWeighting, FluWeighting_IntT, KickANewer, KickEtaDt, OPT__ELBDM_KDK );
                        BlendRe[Idx] = BlendR;   BlendIm[Idx] = BlendI;   BlendValid[Idx] = 1;
                        CData_CC_Ptr[Idx] = ( TVarCCIdx_Flu == REAL ) ? BlendR : BlendI;
                     }
                  }
                  else
                  CData_CC_Ptr[Idx] = ELBDM_KickRemovedBlend( TVarCCIdx_Flu == REAL,
                                      amr->patch[FluSg    ][lv][SibPID]->fluid[REAL][k2][j2][i2],
                                      amr->patch[FluSg    ][lv][SibPID]->fluid[IMAG][k2][j2][i2],
                                      amr->patch[KickPotSgA][lv][SibPID]->pot[k2][j2][i2],
                                      amr->patch[FluSg_IntT][lv][SibPID]->fluid[REAL][k2][j2][i2],
                                      amr->patch[FluSg_IntT][lv][SibPID]->fluid[IMAG][k2][j2][i2],
                                      amr->patch[KickPotSgB][lv][SibPID]->pot[k2][j2][i2],
                                      FluWeighting, FluWeighting_IntT, KickANewer, KickEtaDt, OPT__ELBDM_KDK );
               }

#              endif

               Idx ++;
            }}}

            CData_CC_Ptr += CSize3D_CC;
         } // for (int v=0; v<NVarCC_Flu; v++)


//       b1-2. derived variables
#        if   ( MODEL == HYDRO )
         if ( PrepVx )
         {
            for (int k=0; k<Loop2[2]; k++)   {  k1 = k + Disp3[2];   k2 = k + Disp4[2];
            for (int j=0; j<Loop2[1]; j++)   {  j1 = j + Disp3[1];   j2 = j + Disp4[1];
                                                Idx = IDX321( Disp3[0], j1, k1, CSize_CC[0], CSize_CC[1] );
            for (i2=Disp4[0]; i2<Disp4[0]+Loop2[0]; i2++)   {

               CData_CC_Ptr[Idx] = amr->patch[FluSg][lv][SibPID]->fluid[MOMX][k2][j2][i2] /
                                   amr->patch[FluSg][lv][SibPID]->fluid[DENS][k2][j2][i2];

               if ( FluIntTime ) // temporal interpolation
               CData_CC_Ptr[Idx] =   FluWeighting     *CData_CC_Ptr[Idx]
                                   + FluWeighting_IntT*( amr->patch[FluSg_IntT][lv][SibPID]->fluid[MOMX][k2][j2][i2] /
                                                         amr->patch[FluSg_IntT][lv][SibPID]->fluid[DENS][k2][j2][i2] );
               Idx ++;
            }}}

            CData_CC_Ptr += CSize3D_CC;
         } // if ( PrepVx )

         if ( PrepVy )
         {
            for (int k=0; k<Loop2[2]; k++)   {  k1 = k + Disp3[2];   k2 = k + Disp4[2];
            for (int j=0; j<Loop2[1]; j++)   {  j1 = j + Disp3[1];   j2 = j + Disp4[1];
                                                Idx = IDX321( Disp3[0], j1, k1, CSize_CC[0], CSize_CC[1] );
            for (i2=Disp4[0]; i2<Disp4[0]+Loop2[0]; i2++)   {

               CData_CC_Ptr[Idx] = amr->patch[FluSg][lv][SibPID]->fluid[MOMY][k2][j2][i2] /
                                   amr->patch[FluSg][lv][SibPID]->fluid[DENS][k2][j2][i2];

               if ( FluIntTime ) // temporal interpolation
               CData_CC_Ptr[Idx] =   FluWeighting     *CData_CC_Ptr[Idx]
                                   + FluWeighting_IntT*( amr->patch[FluSg_IntT][lv][SibPID]->fluid[MOMY][k2][j2][i2] /
                                                         amr->patch[FluSg_IntT][lv][SibPID]->fluid[DENS][k2][j2][i2] );
               Idx ++;
            }}}

            CData_CC_Ptr += CSize3D_CC;
         } // if ( PrepVy )

         if ( PrepVz )
         {
            for (int k=0; k<Loop2[2]; k++)   {  k1 = k + Disp3[2];   k2 = k + Disp4[2];
            for (int j=0; j<Loop2[1]; j++)   {  j1 = j + Disp3[1];   j2 = j + Disp4[1];
                                                Idx = IDX321( Disp3[0], j1, k1, CSize_CC[0], CSize_CC[1] );
            for (i2=Disp4[0]; i2<Disp4[0]+Loop2[0]; i2++)   {

               CData_CC_Ptr[Idx] = amr->patch[FluSg][lv][SibPID]->fluid[MOMZ][k2][j2][i2] /
                                   amr->patch[FluSg][lv][SibPID]->fluid[DENS][k2][j2][i2];

               if ( FluIntTime ) // temporal interpolation
               CData_CC_Ptr[Idx] =   FluWeighting     *CData_CC_Ptr[Idx]
                                   + FluWeighting_IntT*( amr->patch[FluSg_IntT][lv][SibPID]->fluid[MOMZ][k2][j2][i2] /
                                                         amr->patch[FluSg_IntT][lv][SibPID]->fluid[DENS][k2][j2][i2] );
               Idx ++;
            }}}

            CData_CC_Ptr += CSize3D_CC;
         } // if ( PrepVz )

         if ( PrepPres )
         {
            for (int k=0; k<Loop2[2]; k++)   {  k1 = k + Disp3[2];   k2 = k + Disp4[2];
            for (int j=0; j<Loop2[1]; j++)   {  j1 = j + Disp3[1];   j2 = j + Disp4[1];
                                                Idx = IDX321( Disp3[0], j1, k1, CSize_CC[0], CSize_CC[1] );
            for (i2=Disp4[0]; i2<Disp4[0]+Loop2[0]; i2++)   {

               for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg][lv][SibPID]->fluid[v][k2][j2][i2];

//###REVISE: support dual energy
#              ifdef MHD
               const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, SibPID, i2, j2, k2, MagSg );
#              else
               const real Emag = NULL_REAL;
#              endif
               CData_CC_Ptr[Idx] = Hydro_Con2Pres( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                                   FluidForEoS[MOMZ], FluidForEoS[ENGY], FluidForEoS+NCOMP_FLUID,
                                                   (MinPres>=(real)0.0), MinPres, PassiveFloorMask, Emag,
                                                   EoS_DensEint2Pres_CPUPtr, EoS_GuessHTilde_CPUPtr, EoS_HTilde2Temp_CPUPtr,
                                                   EoS_AuxArray_Flt, EoS_AuxArray_Int,
                                                   h_EoS_Table, NULL );

               if ( FluIntTime ) // temporal interpolation
               {
                  for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg_IntT][lv][SibPID]->fluid[v][k2][j2][i2];

#                 ifdef MHD
                  const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, SibPID, i2, j2, k2, MagSg_IntT );
#                 else
                  const real Emag = NULL_REAL;
#                 endif
                  CData_CC_Ptr[Idx] =
                     FluWeighting     *CData_CC_Ptr[Idx]
                   + FluWeighting_IntT*Hydro_Con2Pres( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                                       FluidForEoS[MOMZ], FluidForEoS[ENGY], FluidForEoS+NCOMP_FLUID,
                                                       (MinPres>=(real)0.0), MinPres, PassiveFloorMask, Emag,
                                                       EoS_DensEint2Pres_CPUPtr, EoS_GuessHTilde_CPUPtr, EoS_HTilde2Temp_CPUPtr,
                                                       EoS_AuxArray_Flt, EoS_AuxArray_Int,
                                                       h_EoS_Table, NULL );
               }

               Idx ++;
            }}}

            CData_CC_Ptr += CSize3D_CC;
         } // if ( PrepPres )

         if ( PrepTemp )
         {
            for (int k=0; k<Loop2[2]; k++)   {  k1 = k + Disp3[2];   k2 = k + Disp4[2];
            for (int j=0; j<Loop2[1]; j++)   {  j1 = j + Disp3[1];   j2 = j + Disp4[1];
                                                Idx = IDX321( Disp3[0], j1, k1, CSize_CC[0], CSize_CC[1] );
            for (i2=Disp4[0]; i2<Disp4[0]+Loop2[0]; i2++)   {

               for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg][lv][SibPID]->fluid[v][k2][j2][i2];

//###REVISE: support dual energy
#              ifdef MHD
               const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, SibPID, i2, j2, k2, MagSg );
#              else
               const real Emag = NULL_REAL;
#              endif
               CData_CC_Ptr[Idx] = Hydro_Con2Temp( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                                   FluidForEoS[MOMZ], FluidForEoS[ENGY], FluidForEoS+NCOMP_FLUID,
                                                   (MinTemp>=(real)0.0), MinTemp, PassiveFloorMask, Emag,
                                                   EoS_DensEint2Temp_CPUPtr, EoS_GuessHTilde_CPUPtr, EoS_HTilde2Temp_CPUPtr,
                                                   EoS_AuxArray_Flt, EoS_AuxArray_Int, h_EoS_Table );

               if ( FluIntTime ) // temporal interpolation
               {
                  for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg_IntT][lv][SibPID]->fluid[v][k2][j2][i2];

#                 ifdef MHD
                  const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, SibPID, i2, j2, k2, MagSg_IntT );
#                 else
                  const real Emag = NULL_REAL;
#                 endif
                  CData_CC_Ptr[Idx] =
                     FluWeighting     *CData_CC_Ptr[Idx]
                   + FluWeighting_IntT*Hydro_Con2Temp( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                                       FluidForEoS[MOMZ], FluidForEoS[ENGY], FluidForEoS+NCOMP_FLUID,
                                                       (MinTemp>=(real)0.0), MinTemp, PassiveFloorMask, Emag,
                                                       EoS_DensEint2Temp_CPUPtr, EoS_GuessHTilde_CPUPtr, EoS_HTilde2Temp_CPUPtr,
                                                       EoS_AuxArray_Flt, EoS_AuxArray_Int, h_EoS_Table );
               }

               Idx ++;
            }}}

            CData_CC_Ptr += CSize3D_CC;
         } // if ( PrepTemp )

#        ifndef SRHD
         if ( PrepEntr )
         {
            for (int k=0; k<Loop2[2]; k++)   {  k1 = k + Disp3[2];   k2 = k + Disp4[2];
            for (int j=0; j<Loop2[1]; j++)   {  j1 = j + Disp3[1];   j2 = j + Disp4[1];
                                                Idx = IDX321( Disp3[0], j1, k1, CSize_CC[0], CSize_CC[1] );
            for (i2=Disp4[0]; i2<Disp4[0]+Loop2[0]; i2++)   {

               for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg][lv][SibPID]->fluid[v][k2][j2][i2];

#              ifdef MHD
               const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, SibPID, i2, j2, k2, MagSg );
#              else
               const real Emag = NULL_REAL;
#              endif
               CData_CC_Ptr[Idx] = Hydro_Con2Entr( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                                   FluidForEoS[MOMZ], FluidForEoS[ENGY], FluidForEoS+NCOMP_FLUID,
                                                   (MinEntr>=(real)0.0), MinEntr, PassiveFloorMask, Emag,
                                                   EoS_DensEint2Entr_CPUPtr, EoS_AuxArray_Flt, EoS_AuxArray_Int,
                                                   h_EoS_Table );

               if ( FluIntTime ) // temporal interpolation
               {
                  for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg_IntT][lv][SibPID]->fluid[v][k2][j2][i2];

#                 ifdef MHD
                  const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, SibPID, i2, j2, k2, MagSg_IntT );
#                 else
                  const real Emag = NULL_REAL;
#                 endif
                  CData_CC_Ptr[Idx] =
                     FluWeighting     *CData_CC_Ptr[Idx]
                   + FluWeighting_IntT*Hydro_Con2Entr( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                                       FluidForEoS[MOMZ], FluidForEoS[ENGY], FluidForEoS+NCOMP_FLUID,
                                                       (MinEntr>=(real)0.0), MinEntr, PassiveFloorMask, Emag,
                                                       EoS_DensEint2Entr_CPUPtr, EoS_AuxArray_Flt, EoS_AuxArray_Int,
                                                       h_EoS_Table );
               }

               Idx ++;
            }}}

            CData_CC_Ptr += CSize3D_CC;
         } // if ( PrepEntr )
#        endif // #ifndef SRHD

         if ( PrepEint )
         {
            for (int k=0; k<Loop2[2]; k++)   {  k1 = k + Disp3[2];   k2 = k + Disp4[2];
            for (int j=0; j<Loop2[1]; j++)   {  j1 = j + Disp3[1];   j2 = j + Disp4[1];
                                                Idx = IDX321( Disp3[0], j1, k1, CSize_CC[0], CSize_CC[1] );
            for (i2=Disp4[0]; i2<Disp4[0]+Loop2[0]; i2++)   {

               for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg][lv][SibPID]->fluid[v][k2][j2][i2];

//###REVISE: support dual energy
#              ifdef MHD
               const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, SibPID, i2, j2, k2, MagSg );
#              else
               const real Emag = NULL_REAL;
#              endif
               const bool CheckMinEint_No = false; // floor value is not supported for now
               CData_CC_Ptr[Idx] = Hydro_Con2Eint( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                                   FluidForEoS[MOMZ], FluidForEoS[ENGY],
                                                   CheckMinEint_No, NULL_REAL, PassiveFloorMask, Emag,
                                                   EoS_GuessHTilde_CPUPtr, EoS_HTilde2Temp_CPUPtr,
                                                   EoS_AuxArray_Flt, EoS_AuxArray_Int, h_EoS_Table );

               if ( FluIntTime ) // temporal interpolation
               {
                  for (int v=0; v<NFluForEoS; v++)    FluidForEoS[v] = amr->patch[FluSg_IntT][lv][SibPID]->fluid[v][k2][j2][i2];

#                 ifdef MHD
                  const real Emag = MHD_GetCellCenteredBEnergyInPatch( lv, SibPID, i2, j2, k2, MagSg_IntT );
#                 else
                  const real Emag = NULL_REAL;
#                 endif
                  CData_CC_Ptr[Idx] =
                     FluWeighting     *CData_CC_Ptr[Idx]
                   + FluWeighting_IntT*Hydro_Con2Eint( FluidForEoS[DENS], FluidForEoS[MOMX], FluidForEoS[MOMY],
                                                       FluidForEoS[MOMZ], FluidForEoS[ENGY],
                                                       CheckMinEint_No, NULL_REAL, PassiveFloorMask, Emag,
                                                       EoS_GuessHTilde_CPUPtr, EoS_HTilde2Temp_CPUPtr,
                                                       EoS_AuxArray_Flt, EoS_AuxArray_Int, h_EoS_Table );
               }

               Idx ++;
            }}}

            CData_CC_Ptr += CSize3D_CC;
         } // if ( PrepEint )

#        ifdef MHD
         if ( PrepMagCC || IntIter )
         {
            for (int k=0; k<Loop2[2]; k++)   {  k1 = k + Disp3[2];   k2 = k + Disp4[2];
            for (int j=0; j<Loop2[1]; j++)   {  j1 = j + Disp3[1];   j2 = j + Disp4[1];
                                                Idx = IDX321( Disp3[0], j1, k1, CSize_CC[0], CSize_CC[1] );
            for (i2=Disp4[0]; i2<Disp4[0]+Loop2[0]; i2++)   {

               real B_CC[NCOMP_MAG];
               int  OffsetB = 0;

               MHD_GetCellCenteredBFieldInPatch( B_CC, lv, SibPID, i2, j2, k2, MagSg );

               if ( PrepMagX_CC || IntIter ) { CData_CC_Ptr[ Idx + OffsetB ] = B_CC[MAGX];  OffsetB += CSize3D_CC; }
               if ( PrepMagY_CC || IntIter ) { CData_CC_Ptr[ Idx + OffsetB ] = B_CC[MAGY];  OffsetB += CSize3D_CC; }
               if ( PrepMagZ_CC || IntIter ) { CData_CC_Ptr[ Idx + OffsetB ] = B_CC[MAGZ];  OffsetB += CSize3D_CC; }
               if ( PrepMagE_CC )            { CData_CC_Ptr[ Idx + OffsetB ] = (real)0.5*( SQR(B_CC[MAGX]) + SQR(B_CC[MAGY]) + SQR(B_CC[MAGZ]) ); }

               if ( FluIntTime ) // temporal interpolation
               {
                  OffsetB = 0;

                  MHD_GetCellCenteredBFieldInPatch( B_CC, lv, SibPID, i2, j2, k2, MagSg_IntT );

                  if ( PrepMagX_CC || IntIter ) {
                     CData_CC_Ptr[ Idx + OffsetB ] =   FluWeighting     *CData_CC_Ptr[ Idx + OffsetB ]
                                                     + FluWeighting_IntT*B_CC[MAGX];
                     OffsetB += CSize3D_CC;
                  }

                  if ( PrepMagY_CC || IntIter ) {
                     CData_CC_Ptr[ Idx + OffsetB ] =   FluWeighting     *CData_CC_Ptr[ Idx + OffsetB ]
                                                     + FluWeighting_IntT*B_CC[MAGY];
                     OffsetB += CSize3D_CC;
                  }

                  if ( PrepMagZ_CC || IntIter ) {
                     CData_CC_Ptr[ Idx + OffsetB ] =   FluWeighting     *CData_CC_Ptr[ Idx + OffsetB ]
                                                     + FluWeighting_IntT*B_CC[MAGZ];
                     OffsetB += CSize3D_CC;
                  }

                  if ( PrepMagE_CC ) {
                     CData_CC_Ptr[ Idx + OffsetB ] =   FluWeighting     *CData_CC_Ptr[ Idx + OffsetB ]
                                                     + FluWeighting_IntT*(real)0.5*( SQR(B_CC[MAGX]) + SQR(B_CC[MAGY]) + SQR(B_CC[MAGZ]) );
                  }
               } // if ( FluIntTime )

               Idx ++;
            }}}

            if ( PrepMagX_CC || IntIter )    CData_CC_Ptr += CSize3D_CC;
            if ( PrepMagY_CC || IntIter )    CData_CC_Ptr += CSize3D_CC;
            if ( PrepMagZ_CC || IntIter )    CData_CC_Ptr += CSize3D_CC;
            if ( PrepMagE_CC )               CData_CC_Ptr += CSize3D_CC;
         } // if ( PrepMagCC )
#        endif // #ifdef MHD


#        elif ( MODEL == ELBDM )
//       no derived variables yet


#        else
#        error : unsupported MODEL !!
#        endif // MODEL


#        ifdef GRAVITY
//       b1-3. potential data
         if ( PrepPot )
         {
            for (int k=0; k<Loop2[2]; k++)   {  k1 = k + Disp3[2];   k2 = k + Disp4[2];
            for (int j=0; j<Loop2[1]; j++)   {  j1 = j + Disp3[1];   j2 = j + Disp4[1];
                                                Idx = IDX321( Disp3[0], j1, k1, CSize_CC[0], CSize_CC[1] );
            for (i2=Disp4[0]; i2<Disp4[0]+Loop2[0]; i2++)   {

               CData_CC_Ptr[Idx] = amr->patch[PotSg][lv][SibPID]->pot[k2][j2][i2];

               if ( PotIntTime ) // temporal interpolation
               CData_CC_Ptr[Idx] =   PotWeighting     *CData_CC_Ptr[Idx]
                                   + PotWeighting_IntT*amr->patch[PotSg_IntT][lv][SibPID]->pot[k2][j2][i2];

               Idx ++;
            }}}

            CData_CC_Ptr += CSize3D_CC;
         } // if ( PrepPot )
#        endif // #ifdef GRAVITY


//       b1-4. face-centered variables (e.g., magnetic field)
         for (int v=0; v<NVarFC_Tot; v++)
         {
            const int TVarFCIdx = TVarFCIdxList[v];

#           ifdef MHD
//          set array indices
            const int norm_dir = ( TVarFCIdx == MAGX ) ? 0 :
                                 ( TVarFCIdx == MAGY ) ? 1 :
                                 ( TVarFCIdx == MAGZ ) ? 2 : -1;
#           ifdef GAMER_DEBUG
            if ( norm_dir == -1 )   Aux_Error( ERROR_INFO, "Target face-centered variable != MAGX/Y/Z !!\n" );
#           endif


//          only need ghost zones along the two transverse directions
            if ( CSide >= 6  ||  CSide == norm_dir*2  ||  CSide == norm_dir*2+1 )   continue;


            int ijk_os[3], ijk_oe[3], size_i[3], disp_i[3], idx_i, idx_o, ii, ji, ki;  // s/e=start/end; i/o=in/out

            for (int d=0; d<3; d++)
            {
               if ( d == norm_dir )
               {
                  ijk_os[d] = 0;
                  ijk_oe[d] = CSize_FC[v][d];
                  size_i[d] = PS1 + 1;
                  disp_i[d] = TABLE_01( FSide, 'x'+d, PS1-GhostSize_Padded_2, 0, 0 );
               }

               else
               {
                  ijk_os[d] = Table_01( FSide, CSide, 'x'+d, 0, CGrid_FC_PID, 0, CGhost_FC, CGhost_FC+PS1, 0, CGhost_FC );
                  ijk_oe[d] = ijk_os[d] + Table_01( FSide, CSide, 'x'+d, CGrid_FC_PID, CGhost_FC,
                                                    CGhost_FC, PS1, CGhost_FC, CGhost_FC, CGrid_FC_PID );
                  size_i[d] = PS1;
                  disp_i[d] = Table_01( FSide, CSide, 'x'+d, PS1-CGrid_FC_PID, 0,
                                        PS1-CGhost_FC, 0, 0, PS1-CGhost_FC, 0 ) - ijk_os[d];
               }
            }


//          copy data
            for (int ko=ijk_os[2]; ko<ijk_oe[2]; ko++)   {  ki    = ko + disp_i[2];
            for (int jo=ijk_os[1]; jo<ijk_oe[1]; jo++)   {  ji    = jo + disp_i[1];
                                                            idx_i = IDX321( ijk_os[0]+disp_i[0], ji, ki, size_i[0], size_i[1] );
                                                            idx_o = IDX321( ijk_os[0],           jo, ko, CSize_FC[v][0], CSize_FC[v][1] );
            for (int io=ijk_os[0]; io<ijk_oe[0]; io++)   {

               CData_FC[v][idx_o] = amr->patch[MagSg][lv][SibPID]->magnetic[TVarFCIdx][idx_i];

               if ( MagIntTime ) // temporal interpolation
               CData_FC[v][idx_o] =   MagWeighting     *CData_FC[v][idx_o]
                                    + MagWeighting_IntT*amr->patch[MagSg_IntT][lv][SibPID]->magnetic[TVarFCIdx][idx_i];

               idx_i ++;
               idx_o ++;
            }}}

#           else
            Aux_Error( ERROR_INFO, "currently only MHD supports face-centered variables !!" );
#           endif // #ifdef MHD ... else ...
         } // for (int v=0; v<NVarFC_Tot; v++)
      } // if ( SibPID >= 0 )


//    b2. if the target sibling patch does not exist --> something is wrong !!
      else if ( SibPID == -1 )
         Aux_Error( ERROR_INFO, "incorrect parameter %s = %d (Rank %d, Lv %d, PID %d, CSide %d) !!\n",
                    "SibPID", SibPID, MPI_Rank, lv, PID, CSide );


//    b3. if the target sibling patch lies outside the simulation domain --> apply the specified B.C.
      else if ( SibPID <= SIB_OFFSET_NONPERIODIC )
      {
         CData_CC_Ptr = CData_CC;

         for (int d=0; d<3; d++)
         {
            BC_Idx_Start[d] = Disp3[d];
            BC_Idx_End  [d] = Loop2[d] + BC_Idx_Start[d] - 1;
         }

         BC_Sibling = SIB_OFFSET_NONPERIODIC - SibPID;

#        ifdef GAMER_DEBUG
         if ( BC_Face[BC_Sibling] < 0  ||  BC_Face[BC_Sibling] > 5 )
            Aux_Error( ERROR_INFO, "incorrect BC_Face[%d] = %d !!\n", BC_Sibling, BC_Face[BC_Sibling] );

         if ( FluBC[ BC_Face[BC_Sibling] ] == BC_FLU_PERIODIC )
            Aux_Error( ERROR_INFO, "FluBC == BC_FLU_PERIODIC (BC_Sibling %d, BC_Face %d, SibPID %d, PID %d, CSide %d) !!\n",
                       BC_Sibling, BC_Face[BC_Sibling], SibPID, PID, CSide );
#        endif

//       b3-1. fluid B.C.
         if ( NVarCC_Flu + NVarCC_Der > 0 )
         {
            switch ( FluBC[ BC_Face[BC_Sibling] ] )
            {
#              if ( MODEL == HYDRO )
               case BC_FLU_OUTFLOW:
                  Hydro_BoundaryCondition_Outflow   ( CData_CC_Ptr, BC_Face[BC_Sibling], NVarCC_Flu+NVarCC_Der, CGhost_CC,
                                                      CSize_CC[0], CSize_CC[1], CSize_CC[2], BC_Idx_Start, BC_Idx_End );
               break;

               case BC_FLU_REFLECTING:
                  Hydro_BoundaryCondition_Reflecting( CData_CC_Ptr, BC_Face[BC_Sibling], NVarCC_Flu,            CGhost_CC,
                                                      CSize_CC[0], CSize_CC[1], CSize_CC[2], BC_Idx_Start, BC_Idx_End,
                                                      TVarCCIdxList_Flu, NVarCC_Der, TVarCCList_Der );
               break;

               case BC_FLU_DIODE:
                  Hydro_BoundaryCondition_Diode     ( CData_CC_Ptr, BC_Face[BC_Sibling], NVarCC_Flu,            CGhost_CC,
                                                      CSize_CC[0], CSize_CC[1], CSize_CC[2], BC_Idx_Start, BC_Idx_End,
                                                      TVarCCIdxList_Flu, NVarCC_Der, TVarCCList_Der );
               break;
#              endif

               case BC_FLU_USER:
                  Flu_BoundaryCondition_User        ( CData_CC_Ptr,                      NVarCC_Flu,            CGhost_CC,
                                                      CSize_CC[0], CSize_CC[1], CSize_CC[2], BC_Idx_Start, BC_Idx_End,
                                                      TVarCCIdxList_Flu, PrepTime, dh, xyz_flu, TVarCC, lv );
               break;

               default:
                  Aux_Error( ERROR_INFO, "unsupported fluid B.C. (%d) !!\n", FluBC[ BC_Face[BC_Sibling] ] );
            } // switch ( FluBC[ BC_Face[BC_Sibling] ] )

            CData_CC_Ptr += NVarCC_Flu*CSize3D_CC;
         } // if ( NVarCC_Flu + NVarCC_Der > 0 )


//       b3-2. potential B.C.
#        ifdef GRAVITY
         if ( PrepPot )
         {
//          extrapolate potential
            Poi_BoundaryCondition_Extrapolation( CData_CC_Ptr, BC_Face[BC_Sibling], 1, CGhost_CC,
                                                 CSize_CC[0], CSize_CC[1], CSize_CC[2], BC_Idx_Start, BC_Idx_End );

            CData_CC_Ptr += 1*CSize3D_CC;
         }
#        endif // #ifdef GRAVITY


//       b3-3. face-centered variables B.C. (e.g., magnetic field)
//             --> work on one component at a time since the array sizes of different components are different
         for (int v=0; v<NVarFC_Tot; v++)
         {
            const int TVarFCIdx = TVarFCIdxList[v];

//          work for MHD only
#           ifdef MHD
//          get the normal direction
            const int norm_dir = ( TVarFCIdx == MAGX ) ? 0 :
                                 ( TVarFCIdx == MAGY ) ? 1 :
                                 ( TVarFCIdx == MAGZ ) ? 2 : -1;
#           ifdef GAMER_DEBUG
            if ( norm_dir == -1 )   Aux_Error( ERROR_INFO, "Target face-centered variable != MAGX/Y/Z !!\n" );
#           endif

//          only need ghost zones along the two transverse directions
            if ( CSide >= 6  ||  CSide == norm_dir*2  ||  CSide == norm_dir*2+1 )   continue;

//          set array indices --> correspond to the **cell-centered** array
            int    FC_BC_Idx_Start[3], FC_BC_Idx_End[3], FC_BC_Size[3];
            double xyz_mag[3];   // cell-centered corner coordinates for the user-specified magnetic field B.C.
            for (int d=0; d<3; d++)
            {
               if ( d == norm_dir )
               {
                  FC_BC_Idx_Start[d] = 0;
                  FC_BC_Idx_End  [d] = CSize_FC[v][d] - 2;
                  FC_BC_Size     [d] = CSize_FC[v][d] - 1;
                  xyz_mag        [d] = TABLE_01( FSide, 'x'+d, amr->patch[0][lv][PID]->EdgeL[d] + (0.5+PS1-GhostSize_Padded_2)*dh,
                                                               amr->patch[0][lv][PID]->EdgeL[d] + 0.5*dh,
                                                               amr->patch[0][lv][PID]->EdgeL[d] + 0.5*dh );
               }

               else
               {
                  FC_BC_Idx_Start[d] = Table_01( FSide, CSide, 'x'+d, 0, CGrid_FC_PID, 0, CGhost_FC, CGhost_FC+PS1, 0, CGhost_FC );
                  FC_BC_Idx_End  [d] = Table_01( FSide, CSide, 'x'+d, CGrid_FC_PID, CGhost_FC, CGhost_FC, PS1, CGhost_FC,
                                                 CGhost_FC, CGrid_FC_PID ) + FC_BC_Idx_Start[d] - 1;
                  FC_BC_Size     [d] = CSize_FC[v][d];
                  xyz_mag        [d] = TABLE_01( FSide, 'x'+d, amr->patch[0][lv][PID]->EdgeL[d] + (0.5+PS1-CGrid_FC_PID)*dh,
                                                               amr->patch[0][lv][PID]->EdgeL[d] + (0.5-CGhost_FC)*dh,
                                                               amr->patch[0][lv][PID]->EdgeL[d] + (0.5-CGhost_FC)*dh );
               }
            }

            real *MagDataPtr[NCOMP_MAG] = { NULL, NULL, NULL };
            MagDataPtr[TVarFCIdx] = CData_FC[v];

            switch ( FluBC[ BC_Face[BC_Sibling] ] )
            {
               case BC_FLU_OUTFLOW:
                  MHD_BoundaryCondition_Outflow   ( MagDataPtr, BC_Face[BC_Sibling], 1, CGhost_FC,
                                                    FC_BC_Size[0], FC_BC_Size[1], FC_BC_Size[2], FC_BC_Idx_Start, FC_BC_Idx_End,
                                                    &TVarFCIdx );
               break;

               case BC_FLU_REFLECTING:
                  MHD_BoundaryCondition_Reflecting( MagDataPtr, BC_Face[BC_Sibling], 1, CGhost_FC,
                                                    FC_BC_Size[0], FC_BC_Size[1], FC_BC_Size[2], FC_BC_Idx_Start, FC_BC_Idx_End,
                                                    &TVarFCIdx );
               break;

               case BC_FLU_DIODE:
                  MHD_BoundaryCondition_Diode     ( MagDataPtr, BC_Face[BC_Sibling], 1, CGhost_FC,
                                                    FC_BC_Size[0], FC_BC_Size[1], FC_BC_Size[2], FC_BC_Idx_Start, FC_BC_Idx_End,
                                                    &TVarFCIdx );
               break;

               case BC_FLU_USER:
                  MHD_BoundaryCondition_User      ( MagDataPtr, BC_Face[BC_Sibling], 1,
                                                    FC_BC_Size[0], FC_BC_Size[1], FC_BC_Size[2], FC_BC_Idx_Start, FC_BC_Idx_End,
                                                    &TVarFCIdx, PrepTime, dh, xyz_mag, lv );
               break;

               default:
                  Aux_Error( ERROR_INFO, "unsupported MHD B.C. (%d) !!\n", FluBC[ BC_Face[BC_Sibling] ] );
            } // switch ( FluBC[ BC_Face[BC_Sibling] ] )

#           else
            Aux_Error( ERROR_INFO, "currently only MHD supports face-centered variables !!" );
#           endif // #ifdef MHD ... else ...
         } // for (int v=0; v<NVarFC_Tot; v++)

      } // else if ( SibPID <= SIB_OFFSET_NONPERIODIC )

      else
         Aux_Error( ERROR_INFO, "SibPID == %d (PID %d, CSide %d) !!\n", SibPID, PID, CSide );

   } // for (int s=0; s<NTSib[FSide]; s++)



// Hermite interpolation in time
#  if ( MODEL == ELBDM  &&  defined GRAVITY )
   if ( HermiteInTime )
   {
      real *CData_Real=NULL, *CData_Imag=NULL;

      for (int v=0; v<NVarCC_Flu; v++)
      {
         if ( TVarCCIdxList_Flu[v] == REAL )    CData_Real = CData_CC + v*CSize3D_CC;
         if ( TVarCCIdxList_Flu[v] == IMAG )    CData_Imag = CData_CC + v*CSize3D_CC;
      }

      ELBDM_HermiteInTime( Hermite_Raw, CSize_CC, ( KickANewer ) ? FluWeighting : FluWeighting_IntT, KickEtaDt, amr->dh[lv],
                           OPT__ELBDM_KDK, CData_Real, CData_Imag );

      for (int t=0; t<6; t++)    delete [] Hermite_Raw[t];
   }
#  endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )


// c. interpolation : CData_CC[] --> IntData_CC[]
// ------------------------------------------------------------------------------------------------------------
   const bool PhaseUnwrapping_Yes   = true;
   const bool PhaseUnwrapping_No    = false;
   const bool Monotonicity_Yes      = true;
   const bool Monotonicity_No       = false;
   const bool IntOppSign0thOrder_No = false;

   int CStart_CC[3], CRange_CC[3], FStart_CC[3], NVarCC_SoFar;

   for (int d=0; d<3; d++)
   {
      CStart_CC[d] = CGhost_CC;
      CRange_CC[d] = CSize_CC[d] - 2*CGhost_CC;
      FStart_CC[d] = 0;
   }


// determine which variables require **monotonic** interpolation
   bool Monotonicity_CC[NVarCC_Flu];

   for (int v=0; v<NVarCC_Flu; v++)
   {
      TVarCCIdx_Flu = TVarCCIdxList_Flu[v];

#     if   ( MODEL == HYDRO )
//    we now apply monotonic interpolation to ALL fluid variables (which helps alleviate the issue of negative density/pressure)
      /*
      if ( TVarCCIdx_Flu == DENS  ||  TVarCCIdx_Flu == ENGY  ||  TVarCCIdx_Flu >= NCOMP_FLUID )
         Monotonicity_CC[v] = Monotonicity_Yes;
      else
         Monotonicity_CC[v] = Monotonicity_No;
      */
         Monotonicity_CC[v] = Monotonicity_Yes;

#     elif ( MODEL == ELBDM )
//    apply monotonic interpolation to density and all passive scalars
#     if ( ELBDM_SCHEME == ELBDM_HYBRID )
      if (   ( TVarCCIdx_Flu != REAL  &&  TVarCCIdx_Flu != IMAG && amr->use_wave_flag[lv] == true )
          || ( TVarCCIdx_Flu != PHAS  &&  TVarCCIdx_Flu != STUB && amr->use_wave_flag[lv] == false )  )
#     else
      if ( TVarCCIdx_Flu != REAL  &&  TVarCCIdx_Flu != IMAG )
#     endif
         Monotonicity_CC[v] = Monotonicity_Yes;
      else
         Monotonicity_CC[v] = Monotonicity_No;

#     else
#     error : DO YOU WANT TO ENSURE THE POSITIVITY OF INTERPOLATION IN THIS NEW MODEL ??
#     endif // MODEL
   } // for (int v=0; v<NVarCC_Flu; v++)


// interpolation
// c1. interpolation on face-centered variables
//     --> do it first since we need the cell-centered B field for IntIter
   if ( NVarFC_Tot > 0 )
   {
#     ifdef MHD
//    c1-1. set the array indices
      real *FData_FC[3] = { IntData_FC,
                            IntData_FC + FSize3D_FC[0],
                            IntData_FC + FSize3D_FC[0] + FSize3D_FC[1] };
      int CStart_FC[3][3], CRange_FC[3], FStart_FC[3][3];

      for (int d=0; d<3; d++)
      {
         CRange_FC[d] = CRange_CC[d];

         for (int v=0; v<3; v++)
         {
            CStart_FC[v][d] = ( v == d ) ? 0 : CGhost_FC;
            FStart_FC[v][d] = 0;
         }
      }

//    c1-2. divergence-perserving interpolation
      MHD_InterpolateBField( (const real**)CData_FC, CSize_FC, CStart_FC, CRange_FC,
                             FData_FC, FSize_FC, FStart_FC, FInterface,
                             IntScheme_FC, Monotonicity_Yes );

#     else
      Aux_Error( ERROR_INFO, "currently only MHD supports face-centered variables !!" );
#     endif
   } // if ( NVarFC_Tot > 0 )


// c2. interpolation on phase in ELBDM
#  if ( MODEL == ELBDM )

   real *CData_Real = NULL;
   real *CData_Imag = NULL;
   real *CData_Dens = NULL;
   real *CData_Phas = NULL;

   real *FData_Real = NULL;
   real *FData_Imag = NULL;
   real *FData_Dens = NULL;
   real *FData_Phas = NULL;

// parameter IntPhase in hybrid scheme is only relevant where wave scheme is used
#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   if ( IntPhase  &&  amr->use_wave_flag[lv] == true )
#  else
   if ( IntPhase )
#  endif
   {
//    determine the array indices
      int DensIdx=-1, RealIdx=-1, ImagIdx=-1;

      for (int v=0; v<NVarCC_Flu; v++)
      {
         TVarCCIdx_Flu = TVarCCIdxList_Flu[v];

         if      ( TVarCCIdx_Flu == DENS )   DensIdx = v;
         else if ( TVarCCIdx_Flu == REAL )   RealIdx = v;
         else if ( TVarCCIdx_Flu == IMAG )   ImagIdx = v;
      }

//    check
#     ifdef GAMER_DEBUG
      if ( RealIdx == -1  ||  ImagIdx == -1 )
         Aux_Error( ERROR_INFO, "real and/or imag parts are not found for phase interpolation in ELBDM !!\n" );
#     endif

//    if we are not preparing the density field:
//    store density in the REAL component and phase in the IMAG component
      if ( DensIdx == -1 )
      {
         CData_Real = CData_CC   + RealIdx*CSize3D_CC;
         CData_Imag = CData_CC   + ImagIdx*CSize3D_CC;
         CData_Dens = CData_Real;
         CData_Phas = CData_Imag;

         FData_Real = IntData_CC + RealIdx*FSize3D_CC;
         FData_Imag = IntData_CC + ImagIdx*FSize3D_CC;
         FData_Dens = FData_Real;
         FData_Phas = FData_Imag;
//    otherwise store density in the DENS component and phase in the REAL component
//    this ensure the two arrays are consecutive in memory which is a necessary requirement for INT_SPECTRAL
      } else {
         CData_Real = CData_CC   + RealIdx*CSize3D_CC;
         CData_Imag = CData_CC   + ImagIdx*CSize3D_CC;
         CData_Dens = CData_CC   + DensIdx*CSize3D_CC;
         CData_Phas = CData_Real;

         FData_Real = IntData_CC + RealIdx*FSize3D_CC;
         FData_Imag = IntData_CC + ImagIdx*FSize3D_CC;
         FData_Dens = IntData_CC + DensIdx*FSize3D_CC;
         FData_Phas = FData_Real;
      } // if ( DensIdx == -1 ) ... else ...

//    get the density and wrapped phase
      for (int t=0; t<CSize3D_CC; t++)
      {
         const real Re = CData_Real[t];
         const real Im = CData_Imag[t];

//###ISSUE: atan2() sometimes returns NaN when both inputs are zero, not sure why ...
//          --> using SATAN2() in Macro.h seems to provide a temporary fix (but needs to be checked further)
//          --> in principle we don't need this fix since atan2(y,x) should be able to handle
//              y=+0/-0, x=+0/-0 (https://en.cppreference.com/w/c/numeric/math/atan2)
         if ( Re == (real)0.0  &&  Im == (real)0.0 )  CData_Phas[t] = (real)0.0;
         else                                         CData_Phas[t] = SATAN2( Im, Re );

         if ( DensIdx == -1 ) // only need to recalculate density if it's not prepared already
         CData_Dens[t] = Re*Re + Im*Im;
      }

      if ( IntScheme_CC == INT_SPECTRAL ) {
//    interpolate density & phase
//    INT_SPECTRAL with PhaseUnwrapping_Yes assumes that the density and phase fields are stored consecutively in memory
      const bool Monotonicity_Spec[2] = { true, false };
      Interpolate( CData_CC, CSize_CC, CStart_CC, CRange_CC,
                   IntData_CC, FSize_CC, FStart_CC,
                   2, IntScheme_CC, PhaseUnwrapping_Yes, Monotonicity_Spec, IntOppSign0thOrder_No,
                   ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );
      } else {
//    interpolate density
      Interpolate( CData_Dens, CSize_CC, CStart_CC, CRange_CC, FData_Dens, FSize_CC, FStart_CC,
                   1, IntScheme_CC, PhaseUnwrapping_No, &Monotonicity_Yes, IntOppSign0thOrder_No,
                   ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );

//    interpolate phase
      Interpolate( CData_Phas, CSize_CC, CStart_CC, CRange_CC, FData_Phas, FSize_CC, FStart_CC,
                   1, IntScheme_CC, PhaseUnwrapping_Yes, &Monotonicity_No, IntOppSign0thOrder_No,
                   ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );

      }

//    temporal interpolation
//    --> apply it to density/phase instead of real/imaginary parts for better accuracy
      if ( FluIntTime )
      {
         const int TVarCCIdxList_Flu_IntTime[2] = { REAL, IMAG };
         const int NVarCC_Flu_IntTime           = 2;

//       a. fill up the central region of CData_CC[] with the data at FluSg_IntT
//       ------------------------------------------------------------------------------------------------------------
         CData_CC_Ptr = CData_CC;

         for (int v=0; v<NVarCC_Flu_IntTime; v++)
         {
            TVarCCIdx_Flu = TVarCCIdxList_Flu_IntTime[v];

            for (int k=0; k<Loop1[2]; k++)   {  k1 = k + Disp1[2];   k2 = k + Disp2[2];
            for (int j=0; j<Loop1[1]; j++)   {  j1 = j + Disp1[1];   j2 = j + Disp2[1];
                                                Idx = IDX321( Disp2[0], j2, k2, CSize_CC[0], CSize_CC[1] );
            for (i1=Disp1[0]; i1<Disp1[0]+Loop1[0]; i1++)   {

               CData_CC_Ptr[Idx] = amr->patch[FluSg_IntT][lv][PID]->fluid[TVarCCIdx_Flu][k1][j1][i1];

               Idx ++;
            }}}

            CData_CC_Ptr += CSize3D_CC;
         }


//       b. fill up the ghost zone of CData_CC[] with the data at FluSg_IntT
//       ------------------------------------------------------------------------------------------------------------
         for (int s=0; s<NTSib[FSide]; s++)
         {
            CSide  = TSib[FSide][s];
            SibPID = amr->patch[0][lv][PID]->sibling[CSide];

            for (int d=0; d<3; d++)
            {
               Loop2[d] = Table_01( FSide, CSide, 'x'+d, CGrid_CC_PID, CGhost_CC, CGhost_CC, PS1, CGhost_CC, CGhost_CC, CGrid_CC_PID );
               Disp3[d] = Table_01( FSide, CSide, 'x'+d, 0, CGrid_CC_PID, 0, CGhost_CC, CGhost_CC+PS1, 0, CGhost_CC );
               Disp4[d] = Table_01( FSide, CSide, 'x'+d, PS1-CGrid_CC_PID, 0, PS1-CGhost_CC, 0, 0, PS1-CGhost_CC, 0 );
            }

//          b1. if the target sibling patch exists --> just copy data from the nearby patch at the same level
            if ( SibPID >= 0 )
            {
               CData_CC_Ptr = CData_CC;

               for (int v=0; v<NVarCC_Flu_IntTime; v++)
               {
                  TVarCCIdx_Flu = TVarCCIdxList_Flu_IntTime[v];

                  for (int k=0; k<Loop2[2]; k++)   {  k1 = k + Disp3[2];   k2 = k + Disp4[2];
                  for (int j=0; j<Loop2[1]; j++)   {  j1 = j + Disp3[1];   j2 = j + Disp4[1];
                                                      Idx = IDX321( Disp3[0], j1, k1, CSize_CC[0], CSize_CC[1] );
                  for (i2=Disp4[0]; i2<Disp4[0]+Loop2[0]; i2++)   {

                     CData_CC_Ptr[Idx] = amr->patch[FluSg_IntT][lv][SibPID]->fluid[TVarCCIdx_Flu][k2][j2][i2];

                     Idx ++;
                  }}}

                  CData_CC_Ptr += CSize3D_CC;
               }
            } // if ( SibPID >= 0 )

//          b2. if the target sibling patch does not exist --> something is wrong !!
            else if ( SibPID == -1 )
               Aux_Error( ERROR_INFO, "incorrect parameter %s = %d (Rank %d, Lv %d, PID %d, CSide %d) !!\n",
                          "SibPID", SibPID, MPI_Rank, lv, PID, CSide );

//          b3. if the target sibling patch lies outside the simulation domain --> apply the specified B.C.
            else if ( SibPID <= SIB_OFFSET_NONPERIODIC )
            {
               CData_CC_Ptr = CData_CC;

               for (int d=0; d<3; d++)
               {
                  BC_Idx_Start[d] = Disp3[d];
                  BC_Idx_End  [d] = Loop2[d] + BC_Idx_Start[d] - 1;
               }

               BC_Sibling = SIB_OFFSET_NONPERIODIC - SibPID;

               switch ( FluBC[ BC_Face[BC_Sibling] ] )
               {
                  case BC_FLU_USER:
                     Flu_BoundaryCondition_User( CData_CC_Ptr, NVarCC_Flu_IntTime, CGhost_CC,
                                                 CSize_CC[0], CSize_CC[1], CSize_CC[2], BC_Idx_Start, BC_Idx_End,
                                                 TVarCCIdxList_Flu_IntTime, PrepTime, dh, xyz_flu, _REAL|_IMAG, lv );
                  break;

                  default:
                     Aux_Error( ERROR_INFO, "unsupported fluid B.C. (%d) !!\n", FluBC[ BC_Face[BC_Sibling] ] );
               } // switch ( FluBC[ BC_Face[BC_Sibling] ] )
            } // else if ( SibPID <= SIB_OFFSET_NONPERIODIC )

            else
               Aux_Error( ERROR_INFO, "SibPID == %d (PID %d, CSide %d) !!\n", SibPID, PID, CSide );

         } // for (int s=0; s<NTSib[FSide]; s++)


//       get the density and wrapped phase at FluSg_IntT
#        ifdef GAMER_DEBUG
         if ( IntData_CC_IntTime == NULL )   Aux_Error( ERROR_INFO, "IntData_CC_IntTime == NULL !!\n" );
#        endif

         real *CData_Real_IntTime = CData_CC           + 0*CSize3D_CC;
         real *CData_Imag_IntTime = CData_CC           + 1*CSize3D_CC;
         real *CData_Dens_IntTime = CData_Real_IntTime;
         real *CData_Phas_IntTime = CData_Imag_IntTime;

         real *FData_Dens_IntTime = IntData_CC_IntTime + 0*FSize3D_CC;
         real *FData_Phas_IntTime = IntData_CC_IntTime + 1*FSize3D_CC;

         for (int t=0; t<CSize3D_CC; t++)
         {
            const real Re = CData_Real_IntTime[t];
            const real Im = CData_Imag_IntTime[t];

//###ISSUE: atan2() sometimes returns NaN when both inputs are zero, not sure why ...
//          --> using SATAN2() in Macro.h seems to provide a temporary fix (but needs to be checked further)
//          --> in principle we don't need this fix since atan2(y,x) should be able to handle
//              y=+0/-0, x=+0/-0 (https://en.cppreference.com/w/c/numeric/math/atan2)
            if ( Re == (real)0.0  &&  Im == (real)0.0 )  CData_Phas_IntTime[t] = (real)0.0;
            else                                         CData_Phas_IntTime[t] = SATAN2( Im, Re );

            CData_Dens_IntTime[t] = Re*Re + Im*Im;
         }

         if ( IntScheme_CC == INT_SPECTRAL ) {
//       interpolate density & phase
//       INT_SPECTRAL with PhaseUnwrapping_Yes assumes that the density and phase fields are stored consecutively in memory
         const bool Monotonicity_Spec[2] = { true, false };
         Interpolate( CData_CC, CSize_CC, CStart_CC, CRange_CC,
                      IntData_CC_IntTime, FSize_CC, FStart_CC,
                      2, IntScheme_CC, PhaseUnwrapping_Yes, Monotonicity_Spec, IntOppSign0thOrder_No,
                      ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );
         } else {
//       interpolate density
         Interpolate( CData_Dens_IntTime, CSize_CC, CStart_CC, CRange_CC,
                      FData_Dens_IntTime, FSize_CC, FStart_CC,
                      1, IntScheme_CC, PhaseUnwrapping_No, &Monotonicity_Yes, IntOppSign0thOrder_No,
                      ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );

//       interpolate phase
         Interpolate( CData_Phas_IntTime, CSize_CC, CStart_CC, CRange_CC,
                      FData_Phas_IntTime, FSize_CC, FStart_CC,
                      1, IntScheme_CC, PhaseUnwrapping_Yes, &Monotonicity_No, IntOppSign0thOrder_No,
                      ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );

         }

//       temporal interpolation
         for (int t=0; t<FSize3D_CC; t++)
         {
//          must unwrap phase before interpolating it
            FData_Phas_IntTime[t] = ELBDM_UnwrapPhase( FData_Phas[t], FData_Phas_IntTime[t] );

            FData_Dens[t] = FluWeighting     *FData_Dens        [t]
                          + FluWeighting_IntT*FData_Dens_IntTime[t];
            FData_Phas[t] = FluWeighting     *FData_Phas        [t]
                          + FluWeighting_IntT*FData_Phas_IntTime[t];
         }
      } // FluIntTime


//    density and phase --> real and imaginary parts
      real Dens, Phase, Amp;

      for (int t=0; t<FSize3D_CC; t++)
      {
         Dens  = FData_Dens[t];
         Phase = FData_Phas[t];

//       be careful about the negative density introduced from the round-off errors
//       --> note that we check minimum density in the end of Prepare_PatchData()
         if ( Dens < (real)0.0 )
         {
            FData_Dens[t] = (real)0.0;
            Dens          = (real)0.0;
         }

         Amp           = SQRT( Dens );
         FData_Real[t] = Amp*COS( Phase );
         FData_Imag[t] = Amp*SIN( Phase );
      }
   } // if ( IntPhase )  ||  if ( IntPhase && amr->use_wave_flag[lv] == true ) in hybrid scheme

// c3. interpolation on original variables
   else
#  endif // if ( MODEL == ELBDM )
   {
//    c3-1. prepare the fine-grid, cell-centered B field for IntIter
      real *CMag_CC_IntIter              = NULL;
      real (*FMag_CC_IntIter)[NCOMP_MAG] = NULL;

#     ifdef MHD
      if ( IntIter )
      {
         CMag_CC_IntIter = CData_CC + NCOMP_TOTAL*CSize3D_CC;

         const real *FData_FC[3] = { IntData_FC,
                                     IntData_FC + FSize3D_FC[0],
                                     IntData_FC + FSize3D_FC[0] + FSize3D_FC[1] };

         FMag_CC_IntIter = new real [FSize3D_CC][NCOMP_MAG];

         for (int k=0; k<FSize_CC[2]; k++)
         for (int j=0; j<FSize_CC[1]; j++)
         for (int i=0; i<FSize_CC[0]; i++)
         {
            const int t = IDX321( i, j, k, FSize_CC[0], FSize_CC[1] );

            MHD_GetCellCenteredBField( FMag_CC_IntIter[t], FData_FC[MAGX], FData_FC[MAGY], FData_FC[MAGZ],
                                       FSize_CC[0], FSize_CC[1], FSize_CC[2], i, j, k );
         }
      }
#     endif // MHD

#     if ( MODEL != HYDRO )
      const bool OPT__INT_PRIM = false;
#     endif
      Interpolate( CData_CC, CSize_CC, CStart_CC, CRange_CC, IntData_CC, FSize_CC, FStart_CC, NVarCC_Flu,
                   IntScheme_CC, PhaseUnwrapping_No, Monotonicity_CC, INT_OPP_SIGN_0TH_ORDER,
                   AllCons,
                   (IntIter && OPT__INT_PRIM)?INT_PRIM_YES:INT_PRIM_NO,
                   (IntIter                 )?INT_REDUCE_MONO_COEFF:INT_FIX_MONO_COEFF,
                   CMag_CC_IntIter, FMag_CC_IntIter );

//    ELBDM hybrid + spectral interpolation of density and phase (OPT__INT_PHASE off, or fluid levels):
//    --> Int_Spectral() only applies its density floor when it interpolates unwrapped density/phase pairs (UnwrapPhase == true),
//        which is not the case here, and the spectral interpolant is not monotonic
//        --> it can return negative (or non-finite) densities close to steep density gradients or nodes
//        --> the conversion density+phase --> real+imaginary parts in Prepare_PatchData() takes SQRT(density) and
//            produces NaN, which is then spread by the wave solver (and detected much later, e.g. in Flu_FixUp_Flux())
//    --> replace ONLY the fine cells with unphysical results (density < 0 or non-finite density/phase) by the
//        result of a monotonic fourth-order (CQuad) interpolation of the same coarse data
//        --> spectral accuracy is untouched everywhere else (those cells are bit-wise identical to the pure spectral result)
#     if ( MODEL == ELBDM  &&  ELBDM_SCHEME == ELBDM_HYBRID  &&  defined SUPPORT_SPECTRAL_INT )
      if ( IntScheme_CC == INT_SPECTRAL )
      {
         int vDens = -1, vPhas = -1;
         for (int v=0; v<NVarCC_Flu; v++) {
            if ( TVarCCIdxList_Flu[v] == DENS )   vDens = v;
            if ( TVarCCIdxList_Flu[v] == PHAS )   vPhas = v;
         }

         if ( vDens >= 0 )
         {
            const real *FDens = IntData_CC + (size_t)vDens*FSize3D_CC;
            const real *FPhas = ( vPhas >= 0 ) ? IntData_CC + (size_t)vPhas*FSize3D_CC : NULL;

            bool AnyBad = false;
            for (int t=0; t<FSize3D_CC; t++) {
               if (  !( FDens[t] >= (real)0.0 )  ||  ( FPhas != NULL  &&  !( FPhas[t] == FPhas[t] ) )  ) { AnyBad = true; break; }
            }

            if ( AnyBad )
            {
               real *IntData_Fallback = new real [ (size_t)NVarCC_Flu*FSize3D_CC ];

               Interpolate( CData_CC, CSize_CC, CStart_CC, CRange_CC, IntData_Fallback, FSize_CC, FStart_CC, NVarCC_Flu,
                            INT_CQUAD, PhaseUnwrapping_No, Monotonicity_CC, INT_OPP_SIGN_0TH_ORDER,
                            AllCons, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );

               const real *FDens_Fb = IntData_Fallback + (size_t)vDens*FSize3D_CC;
               int NReplaced = 0;

               for (int t=0; t<FSize3D_CC; t++)
               {
                  const bool Bad = (  !( FDens[t] >= (real)0.0 )  ||  ( FPhas != NULL  &&  !( FPhas[t] == FPhas[t] ) )  );
                  if ( !Bad )   continue;

//                the fallback itself must be usable: otherwise at least enforce a non-negative density
                  for (int v=0; v<NVarCC_Flu; v++)
                     IntData_CC[ (size_t)v*FSize3D_CC + t ] = IntData_Fallback[ (size_t)v*FSize3D_CC + t ];

                  if ( !( FDens_Fb[t] >= (real)0.0 ) )   IntData_CC[ (size_t)vDens*FSize3D_CC + t ] = (real)0.0;
                  NReplaced ++;
               }

               delete [] IntData_Fallback;

//             report only the first few occurrences
               static int NReport = 0;
#              pragma omp critical
               if ( NReport < 20 ) {
                  NReport ++;
                  Aux_Message( stderr, "WARNING : spectral ghost-zone/refinement interpolation returned %d unphysical (negative or non-finite) "
                               "density/phase cell(s) at Lv %d (PID %d) --> replaced by CQuad interpolation%s\n",
                               NReplaced, lv, PID, ( NReport == 20 ) ? " [further warnings suppressed]" : "" );
               }
            } // if ( AnyBad )
         } // if ( vDens >= 0 )
      } // if ( IntScheme_CC == INT_SPECTRAL )
#     endif // #if ( MODEL == ELBDM  &&  ELBDM_SCHEME == ELBDM_HYBRID  &&  defined SUPPORT_SPECTRAL_INT )

      delete [] FMag_CC_IntIter;
   } // if ( IntPhase )  ||  if ( IntPhase && amr->use_wave_flag[lv] == true ) in hybrid scheme ... else ...

   NVarCC_SoFar = NVarCC_Flu;


// c4. interpolation on derived variables
#  if   ( MODEL == HYDRO )
// we now apply monotonic interpolation to ALL fluid variables
   if ( PrepVx )
   {
      Interpolate( CData_CC+CSize3D_CC*NVarCC_SoFar, CSize_CC, CStart_CC, CRange_CC,
                   IntData_CC+FSize3D_CC*NVarCC_SoFar, FSize_CC, FStart_CC,
                   1, IntScheme_CC, PhaseUnwrapping_No, &Monotonicity_Yes,
                   IntOppSign0thOrder_No, ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );
      NVarCC_SoFar ++;
   }

   if ( PrepVy )
   {
      Interpolate( CData_CC+CSize3D_CC*NVarCC_SoFar, CSize_CC, CStart_CC, CRange_CC,
                   IntData_CC+FSize3D_CC*NVarCC_SoFar, FSize_CC, FStart_CC,
                   1, IntScheme_CC, PhaseUnwrapping_No, &Monotonicity_Yes,
                   IntOppSign0thOrder_No, ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );
      NVarCC_SoFar ++;
   }

   if ( PrepVz )
   {
      Interpolate( CData_CC+CSize3D_CC*NVarCC_SoFar, CSize_CC, CStart_CC, CRange_CC,
                   IntData_CC+FSize3D_CC*NVarCC_SoFar, FSize_CC, FStart_CC,
                   1, IntScheme_CC, PhaseUnwrapping_No, &Monotonicity_Yes,
                   IntOppSign0thOrder_No, ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );
      NVarCC_SoFar ++;
   }

   if ( PrepPres )
   {
      Interpolate( CData_CC+CSize3D_CC*NVarCC_SoFar, CSize_CC, CStart_CC, CRange_CC,
                   IntData_CC+FSize3D_CC*NVarCC_SoFar, FSize_CC, FStart_CC,
                   1, IntScheme_CC, PhaseUnwrapping_No, &Monotonicity_Yes,
                   IntOppSign0thOrder_No, ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );
      NVarCC_SoFar ++;
   }

   if ( PrepTemp )
   {
      Interpolate( CData_CC+CSize3D_CC*NVarCC_SoFar, CSize_CC, CStart_CC, CRange_CC,
                   IntData_CC+FSize3D_CC*NVarCC_SoFar, FSize_CC, FStart_CC,
                   1, IntScheme_CC, PhaseUnwrapping_No, &Monotonicity_Yes,
                   IntOppSign0thOrder_No, ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );
      NVarCC_SoFar ++;
   }

#  ifndef SRHD
   if ( PrepEntr )
   {
      Interpolate( CData_CC+CSize3D_CC*NVarCC_SoFar, CSize_CC, CStart_CC, CRange_CC,
                   IntData_CC+FSize3D_CC*NVarCC_SoFar, FSize_CC, FStart_CC,
                   1, IntScheme_CC, PhaseUnwrapping_No, &Monotonicity_Yes,
                   IntOppSign0thOrder_No, ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );
      NVarCC_SoFar ++;
   }
#  endif

   if ( PrepEint )
   {
      Interpolate( CData_CC+CSize3D_CC*NVarCC_SoFar, CSize_CC, CStart_CC, CRange_CC,
                   IntData_CC+FSize3D_CC*NVarCC_SoFar, FSize_CC, FStart_CC,
                   1, IntScheme_CC, PhaseUnwrapping_No, &Monotonicity_Yes,
                   IntOppSign0thOrder_No, ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );
      NVarCC_SoFar ++;
   }

#  ifdef MHD
   if ( PrepMagCC )
   {
      bool Monotonicity_Mag[4] = { true, true, true, true };
      int NMag = 0;
      if ( PrepMagX_CC )   NMag ++;
      if ( PrepMagY_CC )   NMag ++;
      if ( PrepMagZ_CC )   NMag ++;
      if ( PrepMagE_CC )   NMag ++;

      Interpolate( CData_CC+CSize3D_CC*NVarCC_SoFar, CSize_CC, CStart_CC, CRange_CC,
                   IntData_CC+FSize3D_CC*NVarCC_SoFar, FSize_CC, FStart_CC,
                   NMag, IntScheme_CC, PhaseUnwrapping_No, Monotonicity_Mag,
                   IntOppSign0thOrder_No, ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );
      NVarCC_SoFar += NMag;
   }
#  endif // #ifdef MHD

#  elif ( MODEL == ELBDM )
// no derived variables yet

#  else
#  error : unsupported MODEL !!
#  endif // MODEL


// c5. interpolation on potential
#  ifdef GRAVITY
   if ( PrepPot )
   {
      Interpolate( CData_CC+CSize3D_CC*NVarCC_SoFar, CSize_CC, CStart_CC, CRange_CC,
                   IntData_CC+FSize3D_CC*NVarCC_SoFar, FSize_CC, FStart_CC,
                   1, IntScheme_CC, PhaseUnwrapping_No, &Monotonicity_No,
                   IntOppSign0thOrder_No, ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );
      NVarCC_SoFar ++;
   }
#  endif


// free memory
   delete [] CData_CC;
#  if ( MODEL == ELBDM  &&  defined GRAVITY )
   delete [] BlendRe;   delete [] BlendIm;   delete [] BlendValid;
#  endif
   for (int v=0; v<NVarFC_Tot; v++)    delete [] CData_FC[v];
   delete [] CData_FC;



// d. ensure the consistency between pressure, total energy density, and the dual-energy variable
//    when DUAL_ENERGY is on
//    --> we don't have to check the minimum pressure here when DUAL_ENERGY is off
//        --> it's checked in Prepare_PatchData()
// ------------------------------------------------------------------------------------------------------------
#  if ( MODEL == HYDRO  &&  defined DUAL_ENERGY )
// apply this correction only when preparing all fluid variables (and magnetic field)
#  ifdef MHD
   if (  DE_Consistency  &&  ( TVarCC & _TOTAL ) == _TOTAL  &&  TVarFC == _MAG )
#  else
   if (  DE_Consistency  &&  ( TVarCC & _TOTAL ) == _TOTAL )
#  endif
   {
#     ifdef MHD
      const real *FData_FC[3]    = { IntData_FC,
                                     IntData_FC + FSize3D_FC[0],
                                     IntData_FC + FSize3D_FC[0] + FSize3D_FC[1] };
      const int  size_ij         = FSize_CC[0]*FSize_CC[1];
#     endif
      const real UseDual2FixEngy = HUGE_NUMBER;

//    assuming that the order of variables stored in IntData_CC[] is the same as patch->fluid[]
      real *FData_Dens = IntData_CC + DENS*FSize3D_CC;
      real *FData_MomX = IntData_CC + MOMX*FSize3D_CC;
      real *FData_MomY = IntData_CC + MOMY*FSize3D_CC;
      real *FData_MomZ = IntData_CC + MOMZ*FSize3D_CC;
      real *FData_Engy = IntData_CC + ENGY*FSize3D_CC;
      real *FData_Dual = IntData_CC + DUAL*FSize3D_CC;

      char dummy;    // we do not record the dual-energy status here
      real Passive[NCOMP_PASSIVE];

      for (int t=0; t<FSize3D_CC; t++)
      {
//       compute the cell-centered magnetic energy
#        ifdef MHD
         const int  i     = t % FSize_CC[0];
         const int  j     = t % size_ij / FSize_CC[0];
         const int  k     = t / size_ij;
         const real Emag = MHD_GetCellCenteredBEnergy( FData_FC[MAGX], FData_FC[MAGY], FData_FC[MAGZ],
                                                       FSize_CC[0], FSize_CC[1], FSize_CC[2], i, j, k );
#        else
         const real Emag = NULL_REAL;
#        endif

         for (int v=0; v<NCOMP_PASSIVE; v++)    Passive[v] = (IntData_CC + (NCOMP_FLUID+v)*FSize3D_CC)[t];

//       here we ALWAYS use the dual-energy variable to correct the total energy density
//       --> we achieve that by setting the dual-energy switch to an extremely larger number and ignore
//           the runtime parameter DUAL_ENERGY_SWITCH here
         Hydro_DualEnergyFix( FData_Dens[t], FData_MomX[t], FData_MomY[t], FData_MomZ[t], FData_Engy[t], FData_Dual[t], Passive,
                              dummy, EoS_AuxArray_Flt[1], EoS_AuxArray_Flt[2], (MinPres>=(real)0.0), MinPres,
                              PassiveFloorMask, UseDual2FixEngy, Emag );
      }
   } // if (  DE_Consistency  &&  ( TVarCC & _TOTAL ) == _TOTAL  &&  TVarFC == _MAG )
#  endif // if ( MODEL == HYDRO  &&  defined DUAL_ENERGY )

} // FUNCTION : InterpolateGhostZone



// ============
// |  Tables  |
// ============

//-------------------------------------------------------------------------------------------------------
// Function    :  Table_01
// Description :  Return the loop size and displacement required by InterpolateGhostZone()
//
// Parameter   :  FSide       : Fine-patch sibling index (0~25)
//                CSide       : Coarse-patch sibling index (0~25)
//                dim         : Target spatial direction (x/y/z)
//                w01 ... w21 : Returned values
//-------------------------------------------------------------------------------------------------------
int Table_01( const int FSide, const int CSide, const char dim, const int w01, const int w02,
              const int w10, const int w11, const int w12, const int w20, const int w21 )
{

   switch ( dim )
   {
      case 'x':
      {
         switch ( FSide )
         {
            case 0: case 6: case 8: case 14: case 15: case 18: case 20: case 22: case 24:
            {
               switch ( CSide )
               {
                  case 0: case 6: case 8: case 14: case 15: case 18: case 20: case 22: case 24:
                     Aux_Error( ERROR_INFO, "incorrect parameter %s = %d, %s = %d !!\n",
                                "FSide", FSide, "CSide", CSide );

                  case 2: case 3: case 4: case 5: case 10: case 11: case 12: case 13:
                     return w01;

                  case 1: case 7: case 9: case 16: case 17: case 19: case 21: case 23: case 25:
                     return w02;
               }
            }

            case 2: case 3: case 4: case 5: case 10: case 11: case 12: case 13:
            {
               switch ( CSide )
               {
                  case 0: case 6: case 8: case 14: case 15: case 18: case 20: case 22: case 24:
                     return w10;

                  case 2: case 3: case 4: case 5: case 10: case 11: case 12: case 13:
                     return w11;

                  case 1: case 7: case 9: case 16: case 17: case 19: case 21: case 23: case 25:
                     return w12;
               }
            }

            case 1: case 7: case 9: case 16: case 17: case 19: case 21: case 23: case 25:
            {
               switch ( CSide )
               {
                  case 0: case 6: case 8: case 14: case 15: case 18: case 20: case 22: case 24:
                     return w20;

                  case 2: case 3: case 4: case 5: case 10: case 11: case 12: case 13:
                     return w21;

                  case 1: case 7: case 9: case 16: case 17: case 19: case 21: case 23: case 25:
                     Aux_Error( ERROR_INFO, "incorrect parameter %s = %d, %s = %d !!\n",
                                "FSide", FSide, "CSide", CSide );
               }
            }

         } // switch ( FSide )
      } // case 'x':


      case 'y':
      {
         switch ( FSide )
         {
            case 2: case 6: case 7: case 10: case 12: case 18: case 19: case 22: case 23:
            {
               switch ( CSide )
               {
                  case 2: case 6: case 7: case 10: case 12: case 18: case 19: case 22: case 23:
                     Aux_Error( ERROR_INFO, "incorrect parameter %s = %d, %s = %d !!\n",
                                "FSide", FSide, "CSide", CSide );

                  case 0: case 1: case 4: case 5: case 14: case 15: case 16: case 17:
                     return w01;

                  case 3: case 8: case 9: case 11: case 13: case 20: case 21: case 24: case 25:
                     return w02;
               }
            }

            case 0: case 1: case 4: case 5: case 14: case 15: case 16: case 17:
            {
               switch ( CSide )
               {
                  case 2: case 6: case 7: case 10: case 12: case 18: case 19: case 22: case 23:
                     return w10;

                  case 0: case 1: case 4: case 5: case 14: case 15: case 16: case 17:
                     return w11;

                  case 3: case 8: case 9: case 11: case 13: case 20: case 21: case 24: case 25:
                     return w12;
               }
            }

            case 3: case 8: case 9: case 11: case 13: case 20: case 21: case 24: case 25:
            {
               switch ( CSide )
               {
                  case 2: case 6: case 7: case 10: case 12: case 18: case 19: case 22: case 23:
                     return w20;

                  case 0: case 1: case 4: case 5: case 14: case 15: case 16: case 17:
                     return w21;

                  case 3: case 8: case 9: case 11: case 13: case 20: case 21: case 24: case 25:
                     Aux_Error( ERROR_INFO, "incorrect parameter %s = %d, %s = %d !!\n",
                                "FSide", FSide, "CSide", CSide );
               }
            }

         } // switch ( FSide )
      } // case 'y':


      case 'z':
      {
         switch ( FSide )
         {
            case 4: case 10: case 11: case 14: case 16: case 18: case 19: case 20: case 21:
            {
               switch ( CSide )
               {
                  case 4: case 10: case 11: case 14: case 16: case 18: case 19: case 20: case 21:
                     Aux_Error( ERROR_INFO, "incorrect parameter %s = %d, %s = %d !!\n",
                                "FSide", FSide, "CSide", CSide );

                  case 0: case 1: case 2: case 3: case 6: case 7: case 8: case 9:
                     return w01;

                  case 5: case 12: case 13: case 15: case 17: case 22: case 23: case 24: case 25:
                     return w02;
               }
            }

            case 0: case 1: case 2: case 3: case 6: case 7: case 8: case 9:
            {
               switch ( CSide )
               {
                  case 4: case 10: case 11: case 14: case 16: case 18: case 19: case 20: case 21:
                     return w10;

                  case 0: case 1: case 2: case 3: case 6: case 7: case 8: case 9:
                     return w11;

                  case 5: case 12: case 13: case 15: case 17: case 22: case 23: case 24: case 25:
                     return w12;
               }
            }

            case 5: case 12: case 13: case 15: case 17: case 22: case 23: case 24: case 25:
            {
               switch ( CSide )
               {
                  case 4: case 10: case 11: case 14: case 16: case 18: case 19: case 20: case 21:
                     return w20;

                  case 0: case 1: case 2: case 3: case 6: case 7: case 8: case 9:
                     return w21;

                  case 5: case 12: case 13: case 15: case 17: case 22: case 23: case 24: case 25:
                     Aux_Error( ERROR_INFO, "incorrect parameter %s = %d, %s = %d !!\n",
                                "FSide", FSide, "CSide", CSide );
               }
            }

         } // switch ( FSide )
      } // case 'z':


      default:
         Aux_Error( ERROR_INFO, "incorrect parameter %s = %c !!\n", "dim", dim );
         exit(1);

   } // switch ( dim )

   return NULL_INT;

} // FUNCTION : Table_01
