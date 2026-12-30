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



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_MatchPhase
// Description :  Add the multiple of 2*PI to the phase restricted from the wave level to match the phase on the fluid level
//
// Note        :  1. Match the phase at the previous step
//                2. The phase can change by more than PI in a step in fast flows and deep potentials
//                   --> match the phase evolved by the fluid scheme instead if both solutions agree with each other
//                3. The phase at the previous step can be invalid on patches created after that step
//
// Parameter   :  Phase_Old : Phase at the previous step
//                Phase_New : Phase evolved by the fluid scheme
//                Phase     : Phase to be matched
//
// Return      :  Matched phase
//-------------------------------------------------------------------------------------------------------
real ELBDM_MatchPhase( const real Phase_Old, const real Phase_New, const real Phase )
{

   const bool OldValid = ( FABS( Phase_Old ) < (real)1.0e30 );
   const bool NewValid = ( FABS( Phase_New ) < (real)1.0e30 );

   if ( OldValid  &&  NewValid  &&  FABS( Phase_New - Phase_Old ) > (real)2.0 )
   {
      const real Phase_Evolved = ELBDM_UnwrapPhase( Phase_New, Phase );

      if ( FABS( Phase_Evolved - Phase_New ) < (real)0.5 )     return Phase_Evolved;
   }

   if ( OldValid )   return ELBDM_UnwrapPhase( Phase_Old, Phase );
   if ( NewValid )   return ELBDM_UnwrapPhase( Phase_New, Phase );

   return Phase;

} // FUNCTION : ELBDM_MatchPhase



#endif // #if ( MODEL == ELBDM )
