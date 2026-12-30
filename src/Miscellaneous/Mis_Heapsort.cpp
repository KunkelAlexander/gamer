#include "GAMER.h"
#include <algorithm>
#include <vector>

template <typename U, typename T>
static void Heapsort_SiftDown( const U L, const U R, T Array[], U IdxTable[] );

template <typename U, typename T>
static void MergeSort( const U N, T Array[], U IdxTable[] );

#define MERGE_SORT_MIN  4096     // use MergeSort() for larger arrays




//OPTIMIZATION : (1) quick sort  (2) try the "qsort" library
//-------------------------------------------------------------------------------------------------------
// Function    :  Mis_Heapsort
// Description :  Use the Heapsort algorithm to sort the input array into ascending numerical order
//                --> An index table will also be constructed if "IdxTable != NULL"
//
// Note        :  1. Ref : Numerical Recipes Chapter 8.3 - 8.4
//                2. Overloaded with different types
//                   --> Explicit template instantiation is put in the end of this file
//                3. Large arrays are sorted by MergeSort(), which is much faster due to fewer cache misses and OpenMP
//
// Parameter   :  N        :  Size of Array
//                Array    :  Array to be sorted into ascending numerical order
//                IdxTable :  Index table
//-------------------------------------------------------------------------------------------------------
template <typename U, typename T>
void Mis_Heapsort( const U N, T Array[], U IdxTable[] )
{

   if ( N >= MERGE_SORT_MIN )
   {
      MergeSort<U,T>( N, Array, IdxTable );
      return;
   }

// initialize the IdxTable
   if ( IdxTable != NULL )
      for (U t=0; t<N; t++)    IdxTable[t] = t;

// heap creation
   for (U L=N/2-1; L>=0; L--)  Heapsort_SiftDown<U,T>( L, N-1, Array, IdxTable );

// retirement-and-promotion
   T Buf;
   for (U R=N-1; R>0; R--)
   {
      Buf      = Array[R];
      Array[R] = Array[0];
      Array[0] = Buf;

      if ( IdxTable != NULL )
      {
         Buf         = IdxTable[R];
         IdxTable[R] = IdxTable[0];
         IdxTable[0] = Buf;
      }

      Heapsort_SiftDown<U,T>( 0, R-1, Array, IdxTable );
   }

} // FUNCTION : Mis_Heapsort



//-------------------------------------------------------------------------------------------------------
// Function    :  MergeSort
// Description :  Same as Mis_Heapsort() but sort the array in segments with several threads and then merge them
//
// Note        :  Elements with the same value are sorted by their original indices
//-------------------------------------------------------------------------------------------------------
template <typename U, typename T>
struct SortItem_t
{
   T Key;
   U Idx;

   bool operator<( const SortItem_t &In ) const   {  return ( Key < In.Key )  ||  ( Key == In.Key  &&  Idx < In.Idx );  }
};

template <typename U, typename T>
void MergeSort( const U N, T Array[], U IdxTable[] )
{

   typedef SortItem_t<U,T> Item_t;

   std::vector<Item_t> A( N ), B( N );

#  ifdef OPENMP
   const int NSeg = ( omp_in_parallel() ) ? 1 : MAX( omp_get_max_threads(), 1 );
#  else
   const int NSeg = 1;
#  endif

   std::vector<long> Start( NSeg+1 );
   for (int s=0; s<=NSeg; s++)   Start[s] = (long)N*s/NSeg;

#  pragma omp parallel for schedule( static, 1 )
   for (int s=0; s<NSeg; s++)
   {
      for (long t=Start[s]; t<Start[s+1]; t++)
      {
         A[t].Key = Array[t];
         A[t].Idx = (U)t;
      }

      std::sort( A.begin()+Start[s], A.begin()+Start[s+1] );
   }

// merge neighboring segments
   for (int Width=1; Width<NSeg; Width*=2)
   {
#     pragma omp parallel for schedule( dynamic )
      for (int s=0; s<NSeg; s+=2*Width)
      {
         const long L = Start[s];
         const long M = Start[ MIN( s+  Width, NSeg ) ];
         const long R = Start[ MIN( s+2*Width, NSeg ) ];

         std::merge( A.begin()+L, A.begin()+M, A.begin()+M, A.begin()+R, B.begin()+L );
      }

      A.swap( B );
   }

#  pragma omp parallel for schedule( static )
   for (long t=0; t<(long)N; t++)
   {
      Array[t] = A[t].Key;
      if ( IdxTable != NULL )    IdxTable[t] = A[t].Idx;
   }

} // FUNCTION : MergeSort



//-------------------------------------------------------------------------------------------------------
// Function    :  Heapsort_SiftDown
// Description :  Sift-down process for the Heapsort algorithm
//
// Note        :  1. Ref : Numerical Recipes Chapter 8.3 - 8.4
//                2. Overloaded with different types
//
// Parameter   :  L        :  Left  range of the sift-down
//                R        :  Right range of the sift-down
//                Array    :  Array to be sorted into ascending numerical order
//                IdxTable :  Index table
//-------------------------------------------------------------------------------------------------------
template <typename U, typename T>
void Heapsort_SiftDown( const U L, const U R, T Array[], U IdxTable[] )
{

   U  Idx_up    = L;
   U  Idx_down  = 2*Idx_up + 1;
   T  Target    = Array[Idx_up];
   U  TargetIdx = ( IdxTable == NULL ) ? -1 : IdxTable[Idx_up];

   while ( Idx_down <= R )
   {
//    find the better employee
      if ( Idx_down < R  &&  Array[Idx_down+1] > Array[Idx_down] )   Idx_down ++;

//    terminate the sift-down process if the target (supervisor) is better than both its employees
      if ( Target >= Array[Idx_down] )    break;

//    otherwise, promote the better employee
      Array[Idx_up] = Array[Idx_down];
      if ( IdxTable != NULL )    IdxTable[Idx_up] = IdxTable[Idx_down];

//    prepare the next sift-down operation
      Idx_up   = Idx_down;
      Idx_down = 2*Idx_up + 1;
   }

// put target at its best position
   Array[Idx_up] = Target;
   if ( IdxTable != NULL )    IdxTable[Idx_up] = TargetIdx;

} // FUNCTION : Heapsort_SiftDown



// explicit template instantiation
template void Mis_Heapsort <int,int>     ( const int  N, int    Array[], int  IdxTable[] );
template void Mis_Heapsort <int,long>    ( const int  N, long   Array[], int  IdxTable[] );
template void Mis_Heapsort <int,ulong>   ( const int  N, ulong  Array[], int  IdxTable[] );
template void Mis_Heapsort <int,float>   ( const int  N, float  Array[], int  IdxTable[] );
template void Mis_Heapsort <int,double>  ( const int  N, double Array[], int  IdxTable[] );

template void Mis_Heapsort <long,int>    ( const long N, int    Array[], long IdxTable[] );
template void Mis_Heapsort <long,long>   ( const long N, long   Array[], long IdxTable[] );
template void Mis_Heapsort <long,ulong>  ( const long N, ulong  Array[], long IdxTable[] );
template void Mis_Heapsort <long,float>  ( const long N, float  Array[], long IdxTable[] );
template void Mis_Heapsort <long,double> ( const long N, double Array[], long IdxTable[] );

