#include "GAMER.h"

#if ( MODEL == ELBDM )




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_UnwrapWindingNumber
// Description :  Return the integer multiple of 2*PI that needs to be added to Phase_Wrapped to ensure that the phase difference is <= PI
//
// Note        :  Phase_Ref is fixed, and Phase_Wrapped will be unwrapped
//
// Parameter   :  Phase_Ref     : Reference phase
//                Phase_Wrapped : Phase to be unwrapped
//
// Return      :  phase winding number from Phase_Ref to Phase_Wrapped as integer
//-------------------------------------------------------------------------------------------------------
static int ELBDM_UnwrapWindingNumber( const real Phase_Ref, const real Phase_Wrapped )
{

   const real Winding = (Phase_Ref - Phase_Wrapped) / real(2.0*M_PI);

// the conversion of a non-finite or out-of-range floating-point number to int is undefined behaviour and yields
// INT_MIN (-2^31) on x86 --> Phase_Wrapped would be shifted by -2^31 * 2*PI = -1.349e10 (a corrupted phase that is then
// spread to all coarser levels by restriction and makes the Hamilton-Jacobi time-step criterion collapse)
// --> a reference phase that is not finite or has an absurd magnitude cannot be used for unwrapping:
//     do not unwrap (winding number 0) and report the first few occurrences
   if ( !( FABS(Winding) < (real)1.0e6 ) )   return 0;

   return (int)ROUND( Winding );

} // FUNCTION : ELBDM_UnwrapWindingNumber



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_UnwrapPhase
// Description :  Unwrap the input two phases to ensure that the phase difference is <= PI
//
// Note        :  Phase_Ref is fixed, and Phase_Wrapped will be unwrapped
//
// Parameter   :  Phase_Ref     : Reference phase
//                Phase_Wrapped : Phase to be unwrapped
//
// Return      :  Phase_Unwrapped
//-------------------------------------------------------------------------------------------------------
real ELBDM_UnwrapPhase( const real Phase_Ref, const real Phase_Wrapped )
{
#  ifdef __GNUC__
// report the first few invalid reference phases together with the address of the caller
// (resolve with: addr2line -e gamer $(nm gamer | grep ' ELBDM_UnwrapPhase' address + offset))
   if ( !( FABS( (Phase_Ref - Phase_Wrapped) / real(2.0*M_PI) ) < (real)1.0e6 ) )
   {
      static int NReport = 0;
#     pragma omp critical
      if ( NReport < 20 ) {
         NReport ++;
         Aux_Message( stderr, "WARNING : ELBDM_UnwrapPhase() got an invalid reference phase (ref %14.7e, wrapped %14.7e, "
                      "caller offset %ld, Step %ld) --> not unwrapped%s\n",
                      (double)Phase_Ref, (double)Phase_Wrapped,
                      (long)( (char*)__builtin_return_address(0) - (char*)&ELBDM_UnwrapPhase ), Step,
                      ( NReport == 20 ) ? " [further warnings suppressed]" : "" );
      }
   }
#  endif

   return Phase_Wrapped + ELBDM_UnwrapWindingNumber(Phase_Ref, Phase_Wrapped) * real(2.0*M_PI);

} // FUNCTION : ELBDM_UnwrapPhase



#endif // #if ( MODEL == ELBDM )
