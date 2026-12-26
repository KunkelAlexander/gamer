#include "CUFLU.h"
#include "GAMER.h"

#if ( GRAMFE_SCHEME == GRAMFE_MATMUL )


#include "GramFE_ExtensionTables.h"

#include <complex.h>

// require at least 128 bit precision in order for calculation of evolution matrix to have an error below single precision
// this is because the extension matrix has a high condition number of 10^15 or higher
// ideally, gramfe_evo_float should be changed to a 256 bit type in the future
// in that case, the GramFE_ExtensionTables should be updated to include more significant digits as well
// also note that some routines use the long double type in the following instead of the quadmath version
// they do not require higher than double precision
#define gramfe_evo_float __float128

using gramfe_matmul_complex_type = std::complex<gramfe_matmul_float>;
using gramfe_evo_complex_type    = std::complex<gramfe_evo_float>;


// unitary factors of the evolution matrix for the current time-step (for OPT__GRAMFE_UNITARY)
static std::complex<double> GramFE_Unitary_W[PS2][PS2];
static std::complex<double> GramFE_Unitary_V[PS2][PS2];

// table of the unitary factors
static int                   UniTab_NNode  = 0;       // number of nodes
static int                   UniTab_NPoint = 0;       // number of points for Lagrange interpolation
static double                UniTab_Theta1 = 0.0;     // theta = 0.5*dt/(Eta*dh^2) corresponding to a normalized step of unity
static double               *UniTab_Node   = NULL;    // normalized steps of all nodes
static std::complex<double> *UniTab_Data[2] = { NULL, NULL };  // W and V at all nodes




//-------------------------------------------------------------------------------------------------------
// Function    :  Factorial
// Description :  Compute the factorial of n.
// Parameter   :  n  : integer
// Return      :  n!
//-------------------------------------------------------------------------------------------------------
static int Factorial( const int n ) {

     return (n==0) || (n==1) ? 1 : n* Factorial(n-1);

} // FUNCTION : Factorial



//-------------------------------------------------------------------------------------------------------
// Function    :  CosineTaylorExpansion
// Description :  Compute the Taylor expansion of the cosine function at the point x with Nterms terms
// Parameter   :  x       : Point at which to evaluate Taylor expansion
//                NTerms  : Number of terms to retain in expansion
// Return      :  Value of expansion
//-------------------------------------------------------------------------------------------------------
static long double CosineTaylorExpansion( const long double x, const int Nterms ) {

   long double result = 0;

   for (int i=0; i<Nterms; ++i) {
      result += pow( -1, i ) * ( 1 / ((long double) Factorial(2*i)) ) * pow( x, 2*i );
   }

   return result;

} // FUNCTION : CosineTaylorExpansion



//-------------------------------------------------------------------------------------------------------
// Function    :  SineTaylorExpansion
// Description :  Compute the Taylor expansion of the sine function at the point x with Nterms terms
// Parameter   :  x       : Point at which to evaluate Taylor expansion
//                NTerms  : Number of terms to retain in expansion
// Return      :  Value of expansion
//-------------------------------------------------------------------------------------------------------
static long double SineTaylorExpansion( const long double x, const int Nterms ) {

   long double result = 0;

   for (int i=0; i<Nterms; ++i) {
      result += pow( -1, i ) * ( 1 / ((long double) Factorial(2*i+1)) ) * pow( x, 2*i+1 );
   }

   return result;

} // FUNCTION : SineTaylorExpansion



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GramFE_LoadUnitaryTable
// Description :  Load the table of the norm-conserving evolution matrix
//
// Note        :  1. Invoked by Aux_Check_Parameter() and ELBDM_GramFE_SetUnitaryFactors()
//                2. Work only once
//                3. Table filename is set by GRAMFE_UNITARY_TABLE
//                   --> tool/table_maker/GramFE_Unitary/gramfe_unitary.tab
//                4. Table format (binary, float64): number of nodes N, number of interpolation points, theta of a unity step,
//                                                   steps[N], W[N][16][16][2], V[N][16][16][2]
//
// Parameter   :  None
//
// Return      :  Maximum time-step covered by the table in units of 0.5*dt/(Eta*dh^2)
//-------------------------------------------------------------------------------------------------------
double ELBDM_GramFE_LoadUnitaryTable()
{

   if ( UniTab_NNode == 0 )
   {
      const char *FileName = GRAMFE_UNITARY_TABLE;

      if ( !Aux_CheckFileExist(FileName) )
         Aux_Error( ERROR_INFO, "table \"%s\" (GRAMFE_UNITARY_TABLE) does not exist !!\n", FileName );

      FILE  *File = fopen( FileName, "rb" );
      double Header[3];

      if ( File == NULL  ||  fread( Header, sizeof(double), 3, File ) != 3 )
         Aux_Error( ERROR_INFO, "cannot read the header of the table \"%s\" !!\n", FileName );

      const int NNode  = (int)Header[0];
      const int NPoint = (int)Header[1];

      if ( NPoint < 2  ||  NNode < NPoint  ||  NNode > 100000  ||  !( Header[2] > 0.0 ) )
         Aux_Error( ERROR_INFO, "incorrect header in the table \"%s\" !!\n", FileName );

      const size_t Size = (size_t)NNode*SQR(PS2);

      UniTab_Node = new double [NNode];
      bool Success = ( fread( UniTab_Node, sizeof(double), NNode, File ) == (size_t)NNode );

      for (int f=0; f<2; f++)
      {
         UniTab_Data[f] = new std::complex<double> [Size];
         Success &= ( fread( UniTab_Data[f], sizeof(std::complex<double>), Size, File ) == Size );
      }

      fclose( File );

      if ( !Success )   Aux_Error( ERROR_INFO, "table \"%s\" is incomplete !!\n", FileName );

      UniTab_NNode  = NNode;
      UniTab_NPoint = NPoint;
      UniTab_Theta1 = Header[2];
   } // if ( UniTab_NNode == 0 )

   return UniTab_Theta1*UniTab_Node[ UniTab_NNode-1 ];

} // FUNCTION : ELBDM_GramFE_LoadUnitaryTable



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GramFE_SetUnitaryFactors
// Description :  Set the unitary matrices GramFE_Unitary_W/V for a given time-step
//
// Note        :  1. The evolution is split into two layers of 16x16 unitary matrices
//                      layer 1: W acts on the cells [-8...7], [8...23], ... of a patch group
//                      layer 2: V acts on the cells [ 0...15], ... of a patch group
//                   --> total mass is conserved to machine precision for any time-step
//                2. Matrices are interpolated between the table nodes
//                   --> followed by the Newton-Schulz iteration X -> X*(3-X^H*X)/2 to restore unitarity
//                3. Both matrices are invariant under mirror reflection
//
// Parameter   :  Theta : 0.5*dt/(Eta*dh^2)
//
// Return      :  GramFE_Unitary_W, GramFE_Unitary_V
//-------------------------------------------------------------------------------------------------------
static void ELBDM_GramFE_SetUnitaryFactors( const double Theta )
{

   typedef std::complex<double> cmpl;

   ELBDM_GramFE_LoadUnitaryTable();

   const double  Dt     = Theta/UniTab_Theta1;
   const double *Node   = UniTab_Node;
   const int     NNode  = UniTab_NNode;
   const int     NPoint = UniTab_NPoint;

   if ( Dt > Node[NNode-1]*(1.0+1.0e-6)  ||  Dt < Node[0] )
      Aux_Error( ERROR_INFO, "time-step (0.5*dt/(Eta*dh^2) = %13.7e) lies outside the table (%13.7e ... %13.7e) !!\n",
                 Theta, Node[0]*UniTab_Theta1, Node[NNode-1]*UniTab_Theta1 );

// select the interpolation nodes
   int Idx0 = 0;
   while ( Idx0 < NNode  &&  Node[Idx0] < Dt )  Idx0++;
   Idx0 = MIN( MAX( Idx0-NPoint/2, 0 ), NNode-NPoint );

   for (int f=0; f<2; f++)
   {
      cmpl (*X)[PS2] = ( f == 0 ) ? GramFE_Unitary_W : GramFE_Unitary_V;

//    Lagrange interpolation
      for (int i=0; i<PS2; i++)
      for (int j=0; j<PS2; j++)  X[i][j] = 0.0;

      for (int p=0; p<NPoint; p++)
      {
         const cmpl *Table = UniTab_Data[f] + (size_t)(Idx0+p)*SQR(PS2);
         double Weight = 1.0;

         for (int q=0; q<NPoint; q++)
            if ( q != p )  Weight *= ( Dt - Node[Idx0+q] ) / ( Node[Idx0+p] - Node[Idx0+q] );

         for (int i=0; i<PS2; i++)
         for (int j=0; j<PS2; j++)  X[i][j] += Weight*Table[ i*PS2 + j ];
      }

//    enforce the mirror symmetry X[i][j] = X[PS2-1-i][PS2-1-j], which holds in the table only up to the accuracy of the fit
//    --> the GPU solver takes advantage of it to halve the number of multiplications
      for (int i=0; i<PS2/2; i++)
      for (int j=0; j<PS2;   j++)
      {
         const cmpl Mean = 0.5*( X[i][j] + X[PS2-1-i][PS2-1-j] );

         X[      i][      j] = Mean;
         X[PS2-1-i][PS2-1-j] = Mean;
      }

//    restore unitarity
      const int MaxIter = 8;

      for (int Iter=0; Iter<MaxIter; Iter++)
      {
         cmpl   S[PS2][PS2], Y[PS2][PS2];
         double MaxErr = 0.0;

         for (int i=0; i<PS2; i++)
         for (int j=0; j<PS2; j++)
         {
            const double Unity = ( i == j ) ? 1.0 : 0.0;
            cmpl Sum = 0.0;
            for (int k=0; k<PS2; k++)  Sum += std::conj( X[k][i] )*X[k][j];

            MaxErr  = fmax( MaxErr, std::abs( Sum - Unity ) );
            S[i][j] = 1.5*Unity - 0.5*Sum;
         }

         if ( MaxErr < 5.0e-16 )    break;

         for (int i=0; i<PS2; i++)
         for (int j=0; j<PS2; j++)
         {
            Y[i][j] = 0.0;
            for (int k=0; k<PS2; k++)  Y[i][j] += X[i][k]*S[k][j];
         }

         memcpy( X, Y, sizeof(Y) );
      } // for (int Iter=0; Iter<MaxIter; Iter++)
   } // for (int f=0; f<2; f++)

} // FUNCTION : ELBDM_GramFE_SetUnitaryFactors



//-------------------------------------------------------------------------------------------------------
// Function    :  GramFE_ComputeTimeEvolutionMatrix
// Description :  Compute the time evolution matrix for the Schrödinger equation and store result in output
//                Transfer it to GPU using synchronous memory copy
//
// Note        :  1. Use the norm-conserving matrix from a table if OPT__GRAMFE_UNITARY is on
//
// Parameter   :  output : Complex PS2 x 2 * FLU_NXT matrix (contiguous memory block of size 2 * FLU_NXT * PS2 * sizeof(gramfe_matmul_float) bytes)
//                dt     : Time step
//                dh     : Grid spacing
//                Eta    : m/hbar
//-------------------------------------------------------------------------------------------------------
void ELBDM_GramFE_ComputeTimeEvolutionMatrix( gramfe_matmul_float (*output)[2 * FLU_NXT], const real dt, const real dh, const real Eta )
{

// norm-conserving evolution matrix
   if ( OPT__GRAMFE_UNITARY )
   {
      ELBDM_GramFE_SetUnitaryFactors( fabs( 0.5*(double)dt/( (double)Eta*(double)dh*(double)dh ) ) );

      gramfe_matmul_complex_type (*Matrix)[FLU_NXT] = (gramfe_matmul_complex_type (*)[FLU_NXT]) output;

      for (int i=0; i<PS2; i++)
      {
         std::complex<double> Row[2*PS2];

         for (int j=0; j<2*PS2; j++)   Row[j] = 0.0;

         for (int k=0; k<PS1; k++)
         for (int j=0; j<PS2; j++)
         {
            Row[j      ] += GramFE_Unitary_V[i][k    ]*GramFE_Unitary_W[k+PS1][j];
            Row[j + PS2] += GramFE_Unitary_V[i][k+PS1]*GramFE_Unitary_W[k    ][j];
         }

         for (int j=0; j<2*PS2; j++)
         {
            Matrix[i][j].real( (gramfe_matmul_float) Row[j].real() );
            Matrix[i][j].imag( (gramfe_matmul_float) Row[j].imag() );
         }
      }

//    append the first layer, which is required for computing the mass transfer across the patch boundaries
      gramfe_matmul_complex_type *Layer1 = Matrix[PS2];

      for (int i=0; i<PS2; i++)
      for (int j=0; j<PS2; j++)
      {
         Layer1[ i*PS2 + j ].real( (gramfe_matmul_float) GramFE_Unitary_W[i][j].real() );
         Layer1[ i*PS2 + j ].imag( (gramfe_matmul_float) GramFE_Unitary_W[i][j].imag() );
      }

#     ifdef GPU
      CUAPI_SendGramFEMatrix2GPU( output );
#     endif

      return;
   } // if ( OPT__GRAMFE_UNITARY )


// set up time evolution operator and filter
   long double K, Filter, Coeff;
   gramfe_evo_complex_type ExpCoeff;

// k-space filter exp( -filterDecay*|k/kmax|^(2*filterDegree) - filterTail*|k/kmax|^32 ) with a time-step dependent strength
// filterDecay = max( FloorA, min( 16*log(10), CoeffA*theta^PowA ) ), theta = dt/(2*Eta*dh^2)   (round 4: constants per candidate K1/K2/K3)
   const long double theta        = fabsl( (long double)0.5*dt / ( (long double)Eta*SQR((long double)dh) ) );
   const long double CoeffA = (long double)10.5, PowA = (long double)2.72, FloorA = (long double)1.17e-4, filterTail = (long double)0.0089;   // K1
   const long double filterDecay  = fmaxl( FloorA, fminl( (long double)16.0*(long double)2.302585092994046, CoeffA*powl( theta, PowA ) ) );
   const long double filterDegree = (long double) 8;                                      // degree of k-space filter
   const long double kmax         = (long double) M_PI / dh;                              // maximum value of k
   const long double dk           = (long double) + 2.0 * kmax / GRAMFE_FLU_NXT;          // k steps in k-space
   const long double dT           = (long double) - 0.5 * dt / Eta;                       // coefficient in time evolution operator

// naively "exp(1j * Coeff)" should give the exact time evolution of the free Schrödinger equation
// however, the time-evolution operator depends on higher-order derivatives
// since these are unavailable for a finite ghost boundary size, the series needs to be truncated
// the ideal Taylor expansion order using all available derivatives is FLU_GHOST_SIZE - 1
// for FLU_GHOST_SIZE == 8, 4 terms in the cosine series and 3 terms in the sine series are retained
   const int cosineNTerms = FLU_GHOST_SIZE / 2;
   const int sineNTerms   = cosineNTerms - (int) ((FLU_GHOST_SIZE % 2) == 0);

// set up momentum, filter and time evolution array
   gramfe_matmul_complex_type (* Out)   [FLU_NXT]        = (gramfe_matmul_complex_type (*)[       FLU_NXT]) output;
   gramfe_evo_complex_type    (* FFT)   [GRAMFE_FLU_NXT] = (gramfe_evo_complex_type    (*)[GRAMFE_FLU_NXT]) GramFE_FFT;
   gramfe_evo_complex_type    (*IFFT)   [GRAMFE_FLU_NXT] = (gramfe_evo_complex_type    (*)[GRAMFE_FLU_NXT]) GramFE_IFFT;
   gramfe_evo_complex_type    (*Extend) [FLU_NXT]        = (gramfe_evo_complex_type    (*)[       FLU_NXT]) GramFE_Extend;

   gramfe_evo_complex_type DFFT     [GRAMFE_FLU_NXT][GRAMFE_FLU_NXT];  //        exp(-i k^2 dt) * FFT
   gramfe_evo_complex_type IFFTDFFT [           PS2][GRAMFE_FLU_NXT];  // IFFT * exp(-i k^2 dt) * FFT
   gramfe_evo_complex_type Evolution[           PS2][       FLU_NXT];  // IFFT * exp(-i k^2 dt) * FFT * extension

   for (int i=0; i<GRAMFE_FLU_NXT; i++)
   {
      K        = ( i <= GRAMFE_FLU_NXT/2 ) ? dk*i : dk*( i-GRAMFE_FLU_NXT );
      Filter   = exp( - filterDecay * pow( abs(K/kmax), 2*filterDegree) - filterTail * pow( abs(K/kmax), 32 ) );
      Coeff    = SQR(K)*dT;
      ExpCoeff = gramfe_evo_complex_type( (gramfe_evo_float) CosineTaylorExpansion(Coeff, cosineNTerms),
                                          (gramfe_evo_float) SineTaylorExpansion(Coeff, sineNTerms) ) * (gramfe_evo_float) Filter;

//    multiply FFT matrix by diagonal time evolution operator in k-space
      for (int k=0; k<GRAMFE_FLU_NXT; k++)
      {
         DFFT[i][k] = ExpCoeff * FFT[i][k];
      }
   } // for (int i=0; i<GRAMFE_FLU_NXT; i++)

   for (int i=0; i<PS2; ++i)
   for (int j=0; j<GRAMFE_FLU_NXT; ++j)
   {
      gramfe_evo_complex_type out = {0, 0};
      for (int k=0; k<GRAMFE_FLU_NXT; ++k)
      {
         out += IFFT[i][k] * DFFT[k][j];
      }
      IFFTDFFT[i][j] = out;
   }

   for (int i=0; i<PS2; ++i)
   for (int j=0; j<FLU_NXT; ++j)
   {
      gramfe_evo_complex_type out = {0, 0};
      for (int k=0; k<GRAMFE_FLU_NXT; ++k)
      {
         out += IFFTDFFT[i][k] * Extend[k][j];
      }
      Evolution[i][j] = out;
   }

   for (int i=0; i<PS2; ++i) {
      for (int j=0; j<FLU_NXT; ++j) {
         Out[i][j].real((gramfe_matmul_float) Evolution[i][j].real());
         Out[i][j].imag((gramfe_matmul_float) Evolution[i][j].imag());
      }
   }

#  ifdef GPU
// copy time evolution matrix to GPU only once per level per timestep
   CUAPI_SendGramFEMatrix2GPU( output );
#  endif

} // FUNCTION : ELBDM_GramFE_ComputeTimeEvolutionMatrix



#endif // #if ( GRAMFE_SCHEME == GRAMFE_MATMUL )
