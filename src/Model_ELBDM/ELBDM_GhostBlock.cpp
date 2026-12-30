#include "GAMER.h"

#if ( MODEL == ELBDM  &&  defined GRAVITY )

#include <vector>
#include <algorithm>
#include <iterator>

extern const std::vector<int> *ELBDM_GhostBlock_Subset;  // patch groups requiring the ghost blocks (NULL --> all)


// ghost blocks require the ghost-zone size of the wave solver to be equal to the patch size
#if ( WAVE_SCHEME == WAVE_GRAMFE  &&  FLU_GHOST_SIZE == PS1 )
#  define SUPPORT_GHOST_BLOCK
#endif

void SetTempIntPara( const int lv, const int Sg0, const double PrepTime, const double Time0, const double Time1,
                     bool &IntTime, int &Sg, int &Sg_IntT, real &Weighting, real &Weighting_IntT );


#ifdef SUPPORT_GHOST_BLOCK

#define GB_CRS_GHOST  4                                  // coarse ghost cells of a ghost block
#define GB_CRS_NXT    ( PS1/2 + 2*GB_CRS_GHOST )         // size of the coarse region of a ghost block
#define GB_FLU_REF    ( ( 5*GB_CRS_NXT + 5 )*GB_CRS_NXT + 5 )   // central cell of the coarse region of a ghost block
#define GB_NTABLE     64                                 // 4^3 blocks per patch group including ghost zones


// ghost blocks of all levels
static struct GhostBlock_t
{
   bool   TableReady;
   int    NPG, NPatch, NCF;   // number of patch groups, patches (real + buffer), and ghost blocks
   int    NPG_Max, NCF_Max;   // size of the allocated memory
   int    Version;            // version of the table (see ELBDM_GhostBlock_GridChanged)
   int   *Table;              // indices of the 4^3 blocks of all patch groups: patch index or NPatch + ghost block index
   int   *CF_PID;             // coarse patch of a ghost block
   int   *CF_Oct;             // octant of the coarse patch
   real (*Psi)[2][ CUBE(PS1) ];
   real (*Pot)   [ CUBE(PS1) ];
   double PsiTime, PotTime;
   bool   PsiReady, PotReady;

   GhostBlock_t() : TableReady(false), NPG(0), NPatch(0), NCF(0), NPG_Max(0), NCF_Max(0), Version(-1), Table(NULL), CF_PID(NULL), CF_Oct(NULL),
                    Psi(NULL), Pot(NULL), PsiTime(0.0), PotTime(0.0), PsiReady(false), PotReady(false) {}
} GhostBlock[NLEVEL];

// sibling index of a cell region (z,y,x = 0/1/2 --> left/center/right)
static const int GB_SibID[3][3][3] = {  { {18, 10, 19}, {14,   4, 16}, {20, 11, 21} },
                                        { { 6,  2,  7}, { 0, 999,  1}, { 8,  3,  9} },
                                        { {22, 12, 23}, {15,   5, 17}, {24, 13, 25} }  };


#endif // #ifdef SUPPORT_GHOST_BLOCK

// version of the distribution of patches; increased whenever patches on any level may have changed
static int GridVersion = 0;




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_GridChanged
// Description :  Tables of all levels must be set up again
//
// Note        :  Invoked by SiblingSearch(), LB_SiblingSearch(), and LB_RecordExchangeDataPatchID()
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_GridChanged()
{

   GridVersion ++;

} // FUNCTION : ELBDM_GhostBlock_GridChanged




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_Enabled
// Description :  Check whether the target level uses ghost blocks (OPT__GHOST_BLOCK)
//
// Note        :  1. All ghost zones of a patch group with 8 ghost cells consist of 56 blocks of 8^3 cells. Each block is either a
//                   patch on the same level or a ghost block, which covers one octant of a coarse patch and is filled by
//                   interpolation
//                   --> Prepare_PatchData() interpolates a ghost block separately for every adjacent patch group (up to nine times
//                       at a flat coarse-fine boundary). Here each ghost block is only computed once
//                2. A ghost block only depends on 12^3 coarse cells
//                   --> The results do not depend on the number of MPI processes
//-------------------------------------------------------------------------------------------------------
static bool IsEnabled( const int lv, const bool AnyLevel )
{

#  ifdef SUPPORT_GHOST_BLOCK

   if ( !OPT__GHOST_BLOCK  ||  lv == 0 )  return false;

#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   if ( !amr->use_wave_flag[lv]  &&  !AnyLevel )   return false;
#  endif

   if ( OPT__INT_PHASE  ||  !OPT__INT_TIME_HERMITE  ||  !OPT__SELF_GRAVITY  ||  !( OPT__ELBDM_KDK || OPT__INT_KICK_REMOVAL )  ||
        OPT__BC_POT != BC_POT_PERIODIC  ||  ABL_ORACLE_GHOST  ||  ABL_POTMASK )
      return false;

   for (int f=0; f<6; f++)
      if ( OPT__BC_FLU[f] != BC_FLU_PERIODIC )  return false;

   int NSide, NGhost;
   Int_Table( OPT__FLU_INT_SCHEME, NSide, NGhost );

   if ( NGhost > GB_CRS_GHOST )     return false;

   return true;

#  else

   return false;

#  endif

} // FUNCTION : IsEnabled



bool ELBDM_GhostBlock_Enabled( const int lv )
{

   return IsEnabled( lv, false );

} // FUNCTION : ELBDM_GhostBlock_Enabled



#ifdef SUPPORT_GHOST_BLOCK
//-------------------------------------------------------------------------------------------------------
// Function    :  GatherCoarse
// Description :  Collect the 12^3 coarse cells required by a ghost block
//
// Parameter   :  lv  : Coarse level
//                PID : Target coarse patch
//                Oct : Target octant
//                Sg  : Sandglass
//                Var : Target fluid field; <0 --> potential
//                Out : Array to store the results
//-------------------------------------------------------------------------------------------------------
static void GatherCoarse( const int lv, const int PID, const int Oct, const int Sg, const int Var, real *Out )
{

   const int o[3] = { Oct&1, (Oct>>1)&1, (Oct>>2)&1 };

// segments along each direction: ( sibling direction, first cell in the patch, number of cells, first cell in the output array )
   int Dir[3][2], Beg[3][2], Num[3][2], Pos[3][2];

   for (int d=0; d<3; d++)
   {
      if ( o[d] == 0 )
      {
         Dir[d][0] = 0;   Beg[d][0] = PS1-GB_CRS_GHOST;   Num[d][0] = GB_CRS_GHOST;   Pos[d][0] = 0;
         Dir[d][1] = 1;   Beg[d][1] = 0;                  Num[d][1] = PS1;            Pos[d][1] = GB_CRS_GHOST;
      }
      else
      {
         Dir[d][0] = 1;   Beg[d][0] = 0;                  Num[d][0] = PS1;            Pos[d][0] = 0;
         Dir[d][1] = 2;   Beg[d][1] = 0;                  Num[d][1] = GB_CRS_GHOST;   Pos[d][1] = PS1;
      }
   }

   for (int c=0; c<2; c++)
   for (int b=0; b<2; b++)
   for (int a=0; a<2; a++)
   {
      const int s   = GB_SibID[ Dir[2][c] ][ Dir[1][b] ][ Dir[0][a] ];
      const int Src = ( s == 999 ) ? PID : amr->patch[0][lv][PID]->sibling[s];

      if ( Src < 0 )
         Aux_Error( ERROR_INFO, "no coarse patch (Rank %d, lv %d, PID %d, octant %d, sibling %d) !!\n", MPI_Rank, lv, PID, Oct, s );

      const real (*In)[PS1][PS1] = ( Var < 0 ) ? amr->patch[Sg][lv][Src]->pot : amr->patch[Sg][lv][Src]->fluid[Var];

      for (int k=0; k<Num[2][c]; k++)
      for (int j=0; j<Num[1][b]; j++)
      {
         const real *Row = &In[ Beg[2][c]+k ][ Beg[1][b]+j ][ Beg[0][a] ];
         real       *Ptr = Out + ( ( Pos[2][c]+k )*GB_CRS_NXT + Pos[1][b]+j )*GB_CRS_NXT + Pos[0][a];

         for (int i=0; i<Num[0][a]; i++)  Ptr[i] = Row[i];
      }
   }

} // FUNCTION : GatherCoarse



//-------------------------------------------------------------------------------------------------------
// Function    :  InterpolateBlock
// Description :  Spatial interpolation from 12^3 coarse cells to the 8^3 cells of a ghost block
//-------------------------------------------------------------------------------------------------------
static void InterpolateBlock( real *In, real *Out, const int NVar, const IntScheme_t IntScheme, const bool Monotonic[] )
{

// spectral interpolation: same as Int_Spectral_Matmul() but with constant loop sizes
#  ifdef SUPPORT_SPECTRAL_INT
   if ( IntScheme == INT_SPECTRAL  &&  SPEC_INT_GHOST_BOUNDARY == GB_CRS_GHOST )
   {
      const int C = GB_CRS_NXT;

      Int_InterpolationHandler.AddInterpolationContext( C, GB_CRS_GHOST );
      const real *A = Int_InterpolationHandler.GetPrecomputedMatrix( C );

      if ( A != NULL )
      {
         real TX[C][C][PS1], TY[C][ SQR(PS1) ], AT[C][PS1];

         for (int o=0; o<PS1; o++)
         for (int i=0; i<C;   i++)  AT[i][o] = A[o*C+i];

         for (int v=0; v<NVar; v++)
         {
            const real *I = In  + v*CUBE(C);
            real       *O = Out + v*CUBE(PS1);

            for (int k=0; k<C; k++)
            for (int j=0; j<C; j++)
            {
               const real *Row = I + (k*C+j)*C;
               real Sum[PS1] = { (real)0.0 };

               for (int i=0; i<C; i++)
#              pragma omp simd
               for (int o=0; o<PS1; o++)  Sum[o] += Row[i]*AT[i][o];

               for (int o=0; o<PS1; o++)  TX[k][j][o] = Sum[o];
            }

            for (int k=0; k<C; k++)
            for (int o=0; o<PS1; o++)
            {
               real Sum[PS1] = { (real)0.0 };

               for (int j=0; j<C; j++)
#              pragma omp simd
               for (int x=0; x<PS1; x++)  Sum[x] += A[o*C+j]*TX[k][j][x];

               for (int x=0; x<PS1; x++)  TY[k][o*PS1+x] = Sum[x];
            }

            for (int o=0; o<PS1; o++)
            {
               real Sum[ SQR(PS1) ] = { (real)0.0 };

               for (int k=0; k<C; k++)
#              pragma omp simd
               for (int x=0; x<SQR(PS1); x++)   Sum[x] += A[o*C+k]*TY[k][x];

               for (int x=0; x<SQR(PS1); x++)   O[ o*SQR(PS1)+x ] = Sum[x];
            }
         } // for (int v=0; v<NVar; v++)

         return;
      } // if ( A != NULL )
   } // if ( IntScheme == INT_SPECTRAL  &&  SPEC_INT_GHOST_BOUNDARY == GB_CRS_GHOST )
#  endif // #ifdef SUPPORT_SPECTRAL_INT

   const int CSize [3] = { GB_CRS_NXT, GB_CRS_NXT, GB_CRS_NXT };
   const int CStart[3] = { GB_CRS_GHOST, GB_CRS_GHOST, GB_CRS_GHOST };
   const int CRange[3] = { PS1/2, PS1/2, PS1/2 };
   const int FSize [3] = { PS1, PS1, PS1 };
   const int FStart[3] = { 0, 0, 0 };

   Interpolate( In, CSize, CStart, CRange, Out, FSize, FStart, NVar, IntScheme, false, Monotonic, INT_OPP_SIGN_0TH_ORDER,
                ALL_CONS_NO, INT_PRIM_NO, INT_FIX_MONO_COEFF, NULL, NULL );

} // FUNCTION : InterpolateBlock
#endif // #ifdef SUPPORT_GHOST_BLOCK



#if ( ELBDM_SCHEME == ELBDM_HYBRID )
//-------------------------------------------------------------------------------------------------------
// Function    :  FluidBlock
// Description :  Compute the wave function of a single ghost block next to a fluid level
//
// Parameter   :  FaLv, PID, Oct : Coarse patch and its octant
//                Sg, Sg_IntT    : Sandglasses to be interpolated in time (Sg_IntT = -1 --> only use Sg)
//                Out            : Real and imaginary parts
//-------------------------------------------------------------------------------------------------------
static void FluidBlock( const int FaLv, const int PID, const int Oct, const int Sg, const int Sg_IntT, const real Weighting,
                        const real Weighting_IntT, real *Out )
{

   const int  N       = CUBE( GB_CRS_NXT );
   const bool Mono[2] = { true, false };
   real Crs[2*N], Raw[N];

   for (int v=0; v<2; v++)
   {
      GatherCoarse( FaLv, PID, Oct, Sg, ( v == 0 ) ? DENS : PHAS, Crs+v*N );

      if ( Sg_IntT >= 0 )
      {
         GatherCoarse( FaLv, PID, Oct, Sg_IntT, ( v == 0 ) ? DENS : PHAS, Raw );

         for (int n=0; n<N; n++)    Crs[v*N+n] = Weighting*Crs[v*N+n] + Weighting_IntT*Raw[n];
      }
   }

// subtract the phase of a central cell to reduce the rounding errors
   const real Ref = Crs[ N + GB_FLU_REF ];
   for (int n=0; n<N; n++)    Crs[N+n] -= Ref;

   InterpolateBlock( Crs, Out, 2, OPT__FLU_INT_SCHEME, Mono );

// replace unphysical results by monotonic interpolation (see InterpolateGhostZone())
   real *Dens = Out,  *Phas = Out+CUBE(PS1);
   bool  Bad  = false;

   for (int n=0; n<CUBE(PS1); n++)
      if (  !( Dens[n] >= (real)0.0 )  ||  Phas[n] != Phas[n]  )  Bad = true;

   if ( Bad )
   {
      real Safe[ 2*CUBE(PS1) ];

      InterpolateBlock( Crs, Safe, 2, INT_CQUAD, Mono );

      for (int n=0; n<CUBE(PS1); n++)
         if (  !( Dens[n] >= (real)0.0 )  ||  Phas[n] != Phas[n]  )
         {
            Dens[n] = ( Safe[n] >= (real)0.0 ) ? Safe[n] : (real)0.0;
            Phas[n] = Safe[ n + CUBE(PS1) ];
         }
   }

// density and phase --> real and imaginary parts
   for (int n=0; n<CUBE(PS1); n++)
   {
      const real Amp = SQRT( Dens[n] );
      const real Pha = Phas[n] + Ref;

      Dens[n] = Amp*COS( Pha );
      Phas[n] = Amp*SIN( Pha );
   }

} // FUNCTION : FluidBlock
#endif // #if ( ELBDM_SCHEME == ELBDM_HYBRID )



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_SetTable
// Description :  Set up the block tables of all real patch groups on the target level and list all ghost blocks
//
// Note        :  1. Must be invoked before the fluid solver in every step since patches may have changed
//                2. Table index of a patch group: [k][j][i] with i/j/k=0...3 the block index along x/y/z including ghost zones
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_SetTable( const int lv )
{

#  ifdef SUPPORT_GHOST_BLOCK
   GhostBlock_t &GB = GhostBlock[lv];
   const int FaLv    = lv - 1;
   const int NPG     = amr->NPatchComma[lv][1]/8;
   const int NCoarse = amr->num[FaLv];

// nothing to do if no patches have changed since the last call
   if ( OPT__GHOST_BLOCK >= 3  &&  GB.Version == GridVersion )
   {
      GB.TableReady = true;
      return;
   }

   GB.Version = GridVersion;

   if ( NPG > GB.NPG_Max )
   {
      delete [] GB.Table;
      GB.NPG_Max = NPG + NPG/4;
      GB.Table   = new int [ (long)GB.NPG_Max*GB_NTABLE ];
   }

   char *Octant = new char [ (long)NCoarse*8 ];   // coarse octants required as ghost blocks
   int  *Index  = new int  [ (long)NCoarse*8 ];   // coarse octant --> ghost block index

#  pragma omp parallel
   {
#     pragma omp for schedule( static )
      for (long t=0; t<(long)NCoarse*8; t++)    Octant[t] = 0;

//    a. table with ghost blocks labelled by -1-(8*coarse patch + octant)
#     pragma omp for schedule( static )
      for (int t=0; t<NPG; t++)
      {
         const int PID0  = 8*t;
         const int FaPID = amr->patch[0][lv][PID0]->father;

         for (int k=0; k<4; k++)
         for (int j=0; j<4; j++)
         for (int i=0; i<4; i++)
         {
            const int c[3] = { i, j, k };
            int Near[3], Dir[3], FaDir[3], Oct[3];

            for (int d=0; d<3; d++)
            {
               Near [d] = ( c[d] <= 1 ) ? 0 : 1;                           // nearest patch in the patch group
               Dir  [d] = ( c[d] == 0 ) ? 0 : ( c[d] == 3 ) ? 2 : 1;       // sibling direction of both the nearest patch and the father
               FaDir[d] = Dir[d];
               Oct  [d] = ( c[d] == 0 ) ? 1 : ( c[d] == 3 ) ? 0 : c[d]-1;  // octant of the coarse patch
            }

            int PID = PID0;
            for (int LocalID=0; LocalID<8; LocalID++)
               if (  TABLE_02( LocalID, 'x', 0, 1 ) == Near[0]  &&  TABLE_02( LocalID, 'y', 0, 1 ) == Near[1]  &&
                     TABLE_02( LocalID, 'z', 0, 1 ) == Near[2]  )
                  PID = PID0 + LocalID;

            const int s = GB_SibID[ Dir[2] ][ Dir[1] ][ Dir[0] ];

            int Block = ( s == 999 ) ? PID : amr->patch[0][lv][PID]->sibling[s];

            if ( Block < 0 )
            {
               const int CrsPID = amr->patch[0][FaLv][FaPID]->sibling[ GB_SibID[ FaDir[2] ][ FaDir[1] ][ FaDir[0] ] ];
               const int Crs    = 8*CrsPID + Oct[0] + 2*Oct[1] + 4*Oct[2];

#              pragma omp atomic write
               Octant[Crs] = 1;

               Block = -1 - Crs;
            }

            GB.Table[ (long)t*GB_NTABLE + (k*4+j)*4+i ] = Block;
         } // i,j,k
      } // for (int t=0; t<NPG; t++)
   } // OpenMP parallel region


// b. list of ghost blocks
   int NCF = 0;
   for (long t=0; t<(long)NCoarse*8; t++)
      if ( Octant[t] )  Index[t] = NCF ++;

   if ( NCF > GB.NCF_Max )
   {
      GB.NCF = -1;   // previous data are lost

      delete [] GB.CF_PID;
      delete [] GB.CF_Oct;
      delete [] GB.Psi;
      delete [] GB.Pot;

      GB.NCF_Max = NCF + NCF/4;
      GB.CF_PID  = new int  [GB.NCF_Max];
      GB.CF_Oct  = new int  [GB.NCF_Max];
      GB.Psi     = new real [GB.NCF_Max][2][ CUBE(PS1) ];
      GB.Pot     = new real [GB.NCF_Max]   [ CUBE(PS1) ];

      for (int t=0; t<GB.NCF_Max; t++)    GB.CF_PID[t] = GB.CF_Oct[t] = -1;
   }


// c. replace the labels by indices
//    --> data computed at the end of the previous step can be reused if the list of ghost blocks has not changed
//        (patches on the target level can have different indices, for example, after creating patches on level lv+1)
   const int NPatch = amr->num[lv];
   int NChange = ( NCF == GB.NCF ) ? 0 : 1;

#  pragma omp parallel for schedule( static ) reduction( +:NChange )
   for (long t=0; t<(long)NCoarse*8; t++)
      if ( Octant[t] )
      {
         const int CF = Index[t];

         if ( GB.CF_PID[CF] != t/8  ||  GB.CF_Oct[CF] != t%8 )   NChange ++;

         GB.CF_PID[CF] = t/8;
         GB.CF_Oct[CF] = t%8;
      }

#  pragma omp parallel for schedule( static )
   for (long t=0; t<(long)NPG*GB_NTABLE; t++)
      if ( GB.Table[t] < 0 )
      {
         GB.Table[t] = NPatch + Index[ -1 - GB.Table[t] ];
      }

   delete [] Index;
   delete [] Octant;

   GB.TableReady = true;
   GB.NPG        = NPG;
   GB.NPatch     = NPatch;
   GB.NCF        = NCF;

   if ( NChange )
   {
      GB.PsiReady = false;
      GB.PotReady = false;
   }
#  endif // #ifdef SUPPORT_GHOST_BLOCK

} // FUNCTION : ELBDM_GhostBlock_SetTable



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_Invalidate
// Description :  Tables and data of ghost blocks on the target level can no longer be used
//
// Note        :  1. Must be invoked when the target level is synchronized with its parent level since the data on the parent
//                   level and the patches on the target level may change afterwards
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_Invalidate( const int lv )
{

#  ifdef SUPPORT_GHOST_BLOCK
   GhostBlock[lv].TableReady = false;
   GhostBlock[lv].PsiReady   = false;
   GhostBlock[lv].PotReady   = false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_Invalidate



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_PrepareKickCorr
// Description :  Compute the source term of the correction of the potential in all patches and ghost blocks
//
// Note        :  1. For OPT__ELBDM_KICK_CORR (see ELBDM_KickCorr.cpp)
//
// Parameter   :  Const : (Coefficient in front of the RHS in the Poisson eq.)*dh^2
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_PrepareKickCorr( const int lv, const double PrepTime, const double Const )
{

#  ifdef SUPPORT_GHOST_BLOCK
   GhostBlock_t &GB = GhostBlock[lv];

   if ( !GB.TableReady )   ELBDM_GhostBlock_SetTable( lv );

   ELBDM_KickCorr_PrepareBlock( lv, PrepTime, Const, GB.NPatch, GB.NCF, GB.CF_PID, GB.CF_Oct );
#  endif

} // FUNCTION : ELBDM_GhostBlock_PrepareKickCorr



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_PreparePsi
// Description :  Compute the wave function of all ghost blocks at the target time
//
// Note        :  1. Parent level = wave level : Hermite interpolation in time and OPT__FLU_INT_SCHEME in space
//                   Parent level = fluid level: linear interpolation in time and OPT__FLU_INT_SCHEME in space of density and phase
//                2. Set up the tables as well if necessary
//                3. Do nothing if the data are available already
//
// Return      :  false --> data not available (e.g., no potential at the required time)
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_PreparePsi( const int lv, const double PrepTime )
{

#  ifdef SUPPORT_GHOST_BLOCK

   GhostBlock_t &GB = GhostBlock[lv];

   if ( !GB.TableReady )   ELBDM_GhostBlock_SetTable( lv );

   if ( GB.PsiReady  &&  GB.PsiTime == PrepTime )  return true;

   if ( GB.NCF == 0 )
   {
      GB.PsiReady = true;
      GB.PsiTime  = PrepTime;
      return true;
   }


   const int FaLv = lv - 1;

// OPT__POT_SYNC_SKIP: only prepare the blocks required by the target patch groups
   std::vector<char> Required;

   if ( ELBDM_GhostBlock_Subset != NULL )
   {
      Required.assign( GB.NCF, 0 );

      for (size_t t=0; t<ELBDM_GhostBlock_Subset->size(); t++)
      for (int n=0; n<GB_NTABLE; n++)
      {
         const int Block = GB.Table[ (long)( (*ELBDM_GhostBlock_Subset)[t]/8 )*GB_NTABLE + n ];
         if ( Block >= GB.NPatch )  Required[ Block-GB.NPatch ] = 1;
      }
   }

#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   const bool FaWave = amr->use_wave_flag[FaLv];
#  else
   const bool FaWave = true;
#  endif

// parameters of the temporal interpolation
   const int Sg0 = amr->FluSg[FaLv];
   bool IntTime;
   int  Sg, Sg_IntT;
   real Weighting, Weighting_IntT;

   SetTempIntPara( FaLv, Sg0, PrepTime, amr->FluSgTime[FaLv][Sg0], amr->FluSgTime[FaLv][1-Sg0], IntTime, Sg, Sg_IntT,
                   Weighting, Weighting_IntT );

// old and new sandglasses of the Hermite interpolation
   int    FluSg[2]={0,0}, PotSg[2]={-1,-1};
   double Weight=0.0, EtaDt=0.0;

   if ( FaWave  &&  IntTime )
   {
      const bool Newer = ( amr->FluSgTime[FaLv][Sg] > amr->FluSgTime[FaLv][Sg_IntT] );

      FluSg[0] = ( Newer ) ? Sg_IntT   : Sg;
      FluSg[1] = ( Newer ) ? Sg        : Sg_IntT;
      Weight   = ( Newer ) ? Weighting : Weighting_IntT;

      const double TimeO = amr->FluSgTime[FaLv][ FluSg[0] ];
      const double TimeN = amr->FluSgTime[FaLv][ FluSg[1] ];

      for (int s=0; s<2; s++)
      {
         if (  Mis_CompareRealValue( amr->PotSgTime[FaLv][s], TimeO, NULL, false )  )  PotSg[0] = s;
         if (  Mis_CompareRealValue( amr->PotSgTime[FaLv][s], TimeN, NULL, false )  )  PotSg[1] = s;
      }

      if ( PotSg[1] < 0 )  return false;
      if ( PotSg[0] < 0 )  PotSg[0] = PotSg[1];

      EtaDt = (real)( ELBDM_ETA*Mis_dTime2dt( TimeO, TimeN-TimeO ) );
   }



#  pragma omp parallel
   {
      const int  Size[3] = { GB_CRS_NXT, GB_CRS_NXT, GB_CRS_NXT };
      const int  N       = CUBE( GB_CRS_NXT );
      const bool Mono[2] = { !FaWave, false };
      real *Crs = new real [2*N];
      real *Raw = new real [6*N];

#     pragma omp for schedule( runtime )
      for (int t=0; t<GB.NCF; t++)
      {
         if ( !Required.empty()  &&  !Required[t] )   continue;

         const int PID = GB.CF_PID[t];
         const int Oct = GB.CF_Oct[t];
         real     *Out = GB.Psi[t][0];

         if ( FaWave )
         {
            if ( IntTime )
            {
               const real *RawPtr[6];

               for (int v=0; v<6; v++)
               {
                  RawPtr[v] = Raw + v*N;
                  GatherCoarse( FaLv, PID, Oct, ( v%3 == 2 ) ? PotSg[v/3] : FluSg[v/3],
                                ( v%3 == 0 ) ? REAL : ( v%3 == 1 ) ? IMAG : -1, Raw+v*N );
               }

               ELBDM_HermiteInTime( RawPtr, Size, Weight, EtaDt, amr->dh[FaLv], OPT__ELBDM_KDK, Crs, Crs+N );
            }

            else
            {
               GatherCoarse( FaLv, PID, Oct, Sg, REAL, Crs   );
               GatherCoarse( FaLv, PID, Oct, Sg, IMAG, Crs+N );
            }

            InterpolateBlock( Crs, Out, 2, OPT__FLU_INT_SCHEME, Mono );
         } // if ( FaWave )

#        if ( ELBDM_SCHEME == ELBDM_HYBRID )
         else
         {
            FluidBlock( FaLv, PID, Oct, Sg, ( IntTime ) ? Sg_IntT : -1, Weighting, Weighting_IntT, Out );
         } // if ( FaWave ) ... else ...
#        endif // #if ( ELBDM_SCHEME == ELBDM_HYBRID )
      } // for (int t=0; t<GB.NCF; t++)

      delete [] Crs;
      delete [] Raw;
   } // OpenMP parallel region

   GB.PsiReady = true;
   GB.PsiTime  = PrepTime;

   return true;

#  else

   return false;

#  endif // #ifdef SUPPORT_GHOST_BLOCK ... else ...

} // FUNCTION : ELBDM_GhostBlock_PreparePsi



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_PreparePot
// Description :  Compute the potential of all ghost blocks at the target time
//
// Note        :  1. Linear interpolation in time and OPT__POT_INT_SCHEME in space
//                2. ELBDM_GhostBlock_PreparePsi() must have been invoked for the same level
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_PreparePot( const int lv, const double PrepTime )
{

#  ifdef SUPPORT_GHOST_BLOCK

   GhostBlock_t &GB = GhostBlock[lv];

   if ( !GB.TableReady )   Aux_Error( ERROR_INFO, "block tables have not been set (lv %d) !!\n", lv );

   if ( GB.PotReady  &&  GB.PotTime == PrepTime )  return;

   if ( GB.NCF == 0 )
   {
      GB.PotReady = true;
      GB.PotTime  = PrepTime;
      return;
   }


   const int FaLv = lv - 1;
   const int Sg0  = amr->PotSg[FaLv];
   bool IntTime;
   int  Sg, Sg_IntT;
   real Weighting, Weighting_IntT;

   SetTempIntPara( FaLv, Sg0, PrepTime, amr->PotSgTime[FaLv][Sg0], amr->PotSgTime[FaLv][1-Sg0], IntTime, Sg, Sg_IntT,
                   Weighting, Weighting_IntT );

#  pragma omp parallel for schedule( runtime )
   for (int t=0; t<GB.NCF; t++)
   {
      const bool Mono[1] = { false };
      real Crs[ CUBE(GB_CRS_NXT) ], Crs_IntT[ CUBE(GB_CRS_NXT) ];

      GatherCoarse( FaLv, GB.CF_PID[t], GB.CF_Oct[t], Sg, -1, Crs );

      if ( IntTime )
      {
         GatherCoarse( FaLv, GB.CF_PID[t], GB.CF_Oct[t], Sg_IntT, -1, Crs_IntT );

         for (int n=0; n<CUBE(GB_CRS_NXT); n++)    Crs[n] = Weighting*Crs[n] + Weighting_IntT*Crs_IntT[n];
      }

      InterpolateBlock( Crs, GB.Pot[t], 1, OPT__POT_INT_SCHEME, Mono );
   }

   GB.PotReady = true;
   GB.PotTime  = PrepTime;

#  endif // #ifdef SUPPORT_GHOST_BLOCK

} // FUNCTION : ELBDM_GhostBlock_PreparePot



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_Assemble
// Description :  Collect the wave function and potential of patch groups including 8 ghost zones
//
// Parameter   :  lv        : Target level
//                PrepTime  : Physical time of the patches on level lv
//                NPG       : Number of patch groups
//                PID0_List : List recording the patch indices with LocalID==0
//                Psi       : Array to store the real and imaginary parts (NULL --> skip)
//                Pot       : Array to store the potential                (NULL --> skip)
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_Assemble( const int lv, const double PrepTime, const int NPG, const int *PID0_List,
                                real Psi[][2][ CUBE(PS2+2*PS1) ], real Pot[][ CUBE(PS2+2*PS1) ] )
{

#  ifdef SUPPORT_GHOST_BLOCK

   GhostBlock_t &GB = GhostBlock[lv];
   const int N = PS2 + 2*PS1;
   bool IntTime;
   int  FluSg=0, PotSg=0, Sg_IntT;
   real Weighting, Weighting_IntT;

   if ( Psi != NULL )
   {
      SetTempIntPara( lv, amr->FluSg[lv], PrepTime, amr->FluSgTime[lv][ amr->FluSg[lv] ], amr->FluSgTime[lv][ 1-amr->FluSg[lv] ],
                      IntTime, FluSg, Sg_IntT, Weighting, Weighting_IntT );
      if ( IntTime  ||  !GB.PsiReady  ||  GB.PsiTime != PrepTime )
         Aux_Error( ERROR_INFO, "wave function is not available at the target time (lv %d, Time %20.14e) !!\n", lv, PrepTime );
   }

   if ( Pot != NULL )
   {
      SetTempIntPara( lv, amr->PotSg[lv], PrepTime, amr->PotSgTime[lv][ amr->PotSg[lv] ], amr->PotSgTime[lv][ 1-amr->PotSg[lv] ],
                      IntTime, PotSg, Sg_IntT, Weighting, Weighting_IntT );
      if ( IntTime  ||  !GB.PotReady  ||  GB.PotTime != PrepTime )
         Aux_Error( ERROR_INFO, "potential is not available at the target time (lv %d, Time %20.14e) !!\n", lv, PrepTime );
   }

   if ( !GB.TableReady )   Aux_Error( ERROR_INFO, "block tables have not been set (lv %d) !!\n", lv );


#  pragma omp parallel for schedule( static )
   for (int t=0; t<NPG; t++)
   {
      const int *Table = GB.Table + (long)(PID0_List[t]/8)*GB_NTABLE;

      for (int k=0; k<4; k++)
      for (int j=0; j<4; j++)
      for (int i=0; i<4; i++)
      {
         const int  Block = Table[ (k*4+j)*4+i ];
         const bool IsCF  = ( Block >= GB.NPatch );
         const int  Disp  = ( ( k*N + j )*N + i )*PS1;

         for (int v=0; v<3; v++)
         {
            const real *In  = NULL;
            real       *Out = NULL;

            if ( v < 2  &&  Psi != NULL )
            {
               In  = ( IsCF ) ? GB.Psi[ Block-GB.NPatch ][v] : amr->patch[FluSg][lv][Block]->fluid[ REAL+v ][0][0];
               Out = Psi[t][v] + Disp;
            }

            if ( v == 2  &&  Pot != NULL )
            {
               In  = ( IsCF ) ? GB.Pot[ Block-GB.NPatch ]    : amr->patch[PotSg][lv][Block]->pot[0][0];
               Out = Pot[t]    + Disp;
            }

            if ( In == NULL )    continue;

            for (int kk=0; kk<PS1; kk++)
            for (int jj=0; jj<PS1; jj++)
            {
               const real *I = In  + ( kk*PS1 + jj )*PS1;
               real       *O = Out + ( kk*N   + jj )*N;

               for (int ii=0; ii<PS1; ii++)  O[ii] = I[ii];
            }
         }
      } // i,j,k
   } // for (int t=0; t<NPG; t++)

#  endif // #ifdef SUPPORT_GHOST_BLOCK

} // FUNCTION : ELBDM_GhostBlock_Assemble



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_IsReady
// Description :  Check whether ELBDM_GhostBlock_Assemble() can prepare the wave function at the target time
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_IsReady( const int lv, const double PrepTime )
{

#  ifdef SUPPORT_GHOST_BLOCK
   return ( GhostBlock[lv].TableReady  &&  GhostBlock[lv].PsiReady  &&  GhostBlock[lv].PsiTime == PrepTime );
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_IsReady



#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
void CUAPI_Synchronize();

extern int  GhostBlock_NPatch;
extern bool GhostBlock_OldPot;
extern real GhostBlock_PotPara[5];

// corrected kick (see ELBDM_KickCorr.cpp)
extern int  ELBDM_KickCorr_Mode;
extern real (*ELBDM_KickCorr_Block)[ CUBE(PS1) ];
extern real (*ELBDM_KickCorr_Result)[PS1][PS1][PS1];
const real *ELBDM_KickCorr_GetArray( const int lv, const int Sg, const int Mode );
long ELBDM_KickCorr_GetEpoch( const int lv, const int Sg, const int Mode );
long ELBDM_KickCorr_GetRealEpoch( const int lv, const int Sg, const int Mode );

double ELBDM_KickCorr_GetCoeff( const int lv, const int Sg );
bool   ELBDM_KickCorr_EnsurePhi( const int lv, const int Sg );

extern bool GhostBlock_StoreDens;
extern bool GhostBlock_StorePsi;

// wave function of the real patches kept on GPU
// --> CPU repeats all operations on its own copy. Patches changed by anything other than the kick must be sent again
struct GhostBlockPsi_t
{
   int               State;   // 0: not available, 1: evolved by the wave solver, 2: kicked by CPU afterwards,
                              // 3: all real patches are up to date (after the restriction to the parent level)
   int               N;       // number of real patches
   unsigned long     Hash;    // hash value of their positions
   int               Cache;   // CUAPI_GhostBlock_CacheVersion()
   double            Time;    // physical time after the kick
   double            KickDt;  // time interval of the kick
   double            KickC;   // coefficient of the correction for the kick
   std::vector<char> Dirty;   // patches possibly changed by the fix-up operations or by removing their sons

   GhostBlockPsi_t() : State(0), N(0), Hash(0), Cache(-1), Time(-1.0), KickDt(0.0), KickC(0.0) {}
} GB_Psi[NLEVEL];

// Phi (slot 0) and Psi at different times (slots 1-3) of all patches kept on GPU
// --> slot n is stored in the array GB_LVPHI+n
#define GB_NSLOT  4

struct GhostBlockPot_t
{
   long Epoch    [GB_NSLOT];         // version of the data (see ELBDM_KickCorr_GetEpoch()); 0 --> not available
   long RealEpoch[GB_NSLOT];         // same but only for the real patches
   bool Pending  [GB_NSLOT];         // the results of the Poisson solver have been stored but their version is not known yet
   std::vector<int> Extra[GB_NSLOT]; // real patches set by CPU instead of the Poisson solver (OPT__POT_SYNC_SKIP) --> must be sent
   long Keep     [2];                // versions of Psi that must not be overwritten (see ELBDM_GhostBlock_KeepPsi())
   int  Cache;                       // CUAPI_GhostBlock_CacheVersion()

   GhostBlockPot_t() : Cache(-1)
   {
      Keep[0] = Keep[1] = 0;
      for (int m=0; m<GB_NSLOT; m++)  {  Epoch[m] = RealEpoch[m] = 0;  Pending[m] = false;  }
   }
} GB_Pot[NLEVEL];

// steps whose results are only stored on GPU (see ELBDM_GhostBlock_BeginStep())
static bool SkipNow  [NLEVEL] = { false };    // current step
static bool SkipStale[NLEVEL] = { false };    // previous step --> data on CPU are out of date

extern bool GhostBlock_SkipOut;
bool ELBDM_KickCorr_HostValid( const int lv, const int Sg, const int Mode );
void ELBDM_KickCorr_SetHostValid( const int lv );

// data of a single level on GPU
static struct GhostBlockGPU_t
{
   bool   Ready, PotReady;
   bool   PoiOnly;            // only the data required by the Poisson solver are available
   int    lv;
   double Time;               // time of the data on the target level
   double CrsTime[2];         // old and new times of the coarse data
   bool   FaWave;
   bool   FaFluid;            // ghost blocks next to a fluid level are computed on GPU
   double EtaDt, Kin;
   int    CrsFluSg[2];        // sandglasses of the coarse wave function at the old and new times
   int    CrsPotSg[2];        // sandglasses of the coarse potential at the old and new times
   int    NewPotLv;           // GB_NEWPOT stores the new potential of all patch groups on this level (OPT__GHOST_BLOCK = 3)
   double NewPotTime;
} GB_Dev = { false, false, false, -1, 0.0, {0.0, 0.0}, false, false, 0.0, 0.0, {-1, -1}, {-1, -1}, -1, 0.0 };

// coarse patches on GPU, which only depend on the distribution of patches
static struct GhostBlockSlot_t
{
   int    Version;            // version of the distribution of patches (see ELBDM_GhostBlock_GridChanged)
   int    BlkVersion;         // same for GB_BLKNBR and GB_BLKLIST
   int    NSlot, NSlotPsi;    // number of coarse patches; the first NSlotPsi of them are adjacent to ghost blocks
   int    NCenter;            // number of coarse patches with known siblings
   int    NBlkList;           // number of blocks in GB_BLKLIST
   std::vector<int> PID;      // patch indices of the coarse patches
   int    NWaveDens;          // number of patches in GB_WAVEDENS; -1 --> not available
                              // --> real patches on a level cannot change between the wave and Poisson solvers of the same step
   int    CrsVersion;         // same as Version for GB_CRSPHI and GB_CRSCORR
   long   CrsEpoch[2][2];     // versions of Phi/Psi stored there
   int    DensCache, CrsCache;   // CUAPI_GhostBlock_CacheVersion() of these arrays

   GhostBlockSlot_t() : Version(-1), BlkVersion(-1), NSlot(0), NSlotPsi(0), NCenter(0), NBlkList(0), NWaveDens(-1), CrsVersion(-1), DensCache(-1), CrsCache(-1) {}
} GB_Slot[NLEVEL];



//-------------------------------------------------------------------------------------------------------
// Function    :  GetWeight
// Description :  Weights of the coarse data at the old and new times
//
// Return      :  0/1 --> target time = old/new time; 2 --> interpolation in time; -1 --> target time is not available
//-------------------------------------------------------------------------------------------------------
static int GetWeight( const double Time, real &WO, real &WN )
{

   if (  Mis_CompareRealValue( Time, GB_Dev.CrsTime[0], NULL, false )  )   {  WO = 1.0;  WN = 0.0;  return 0;  }
   if (  Mis_CompareRealValue( Time, GB_Dev.CrsTime[1], NULL, false )  )   {  WO = 0.0;  WN = 1.0;  return 1;  }
   if ( Time < GB_Dev.CrsTime[0]  ||  Time > GB_Dev.CrsTime[1] )              return -1;

   const double dt = GB_Dev.CrsTime[1] - GB_Dev.CrsTime[0];

   WO = (real)(  ( GB_Dev.CrsTime[1] - Time )/dt  );
   WN = (real)(  ( Time - GB_Dev.CrsTime[0] )/dt  );

   return 2;

} // FUNCTION : GetWeight
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
//-------------------------------------------------------------------------------------------------------
// Function    :  PackAndSend
// Description :  Fill a host array block by block and send it to GPU
//
// Note        :  1. Send the data in chunks of ~4 MB while filling the next chunks
//                   --> The transfer overlaps with the work on CPU
//                2. The order of all operations on the stream is the same as when sending all data at once
//
// Parameter   :  ID         : Target array
//                BlockSize  : Size of one block in bytes
//                Begin, End : Range of the blocks
//                Pack       : Function to fill the target block
//-------------------------------------------------------------------------------------------------------
template <typename Pack_t>
static void PackAndSend( const int ID, const size_t BlockSize, const int Begin, const int End, const Pack_t &Pack )
{

   const int Chunk = MAX( 1, (int)( ( (size_t)4 << 20 )/BlockSize ) );

   for (int B0=Begin; B0<End; B0+=Chunk)
   {
      const int B1 = MIN( B0+Chunk, End );

#     pragma omp parallel for schedule( static )
      for (int B=B0; B<B1; B++)  Pack( B );

      CUAPI_GhostBlock_Send( ID, B0*BlockSize, ( B1 - B0 )*BlockSize );
   }

} // FUNCTION : PackAndSend
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
//-------------------------------------------------------------------------------------------------------
// Function    :  WarnMemory
// Description :  Print a warning message when there is not enough GPU memory for the first time
//-------------------------------------------------------------------------------------------------------
static void WarnMemory( const int lv, const int NBlock )
{

   static bool Done = false;

   if ( !Done )
      Aux_Message( stderr, "WARNING : not enough GPU memory for OPT__GHOST_BLOCK = %d (Rank %d, lv %d, %d blocks) --> use CPU instead !!\n",
                   OPT__GHOST_BLOCK, MPI_Rank, lv, NBlock );

   Done = true;

} // FUNCTION : WarnMemory
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
//-------------------------------------------------------------------------------------------------------
// Function    :  IsDirty / GetFlag
// Description :  Whether the fix-up operations may change a patch / Labels and hash value of the positions of all real patches
//-------------------------------------------------------------------------------------------------------
// --> only depend on the distribution of patches --> compute them once after any patch may have changed
struct GhostBlockFlag_t
{
   int               Version, N;
   unsigned long     Hash;
   std::vector<char> Son, Dirty;       // whether each real patch has sons / IsDirty()

   GhostBlockFlag_t() : Version(-1), N(-1), Hash(0) {}
} GB_Flag[NLEVEL];



static bool IsDirty( const int lv, const int PID )
{

   if ( amr->patch[0][lv][PID]->son != -1 )  return true;

   for (int s=0; s<6; s++)    if ( amr->patch[0][lv][PID]->flux[s] != NULL )  return true;

   return false;

} // FUNCTION : IsDirty



static const GhostBlockFlag_t &GetFlag( const int lv )
{

   GhostBlockFlag_t &F = GB_Flag[lv];
   const int NReal     = amr->NPatchComma[lv][1];

   if ( F.Version == GridVersion  &&  F.N == NReal )  return F;

   F.Son  .resize( NReal );
   F.Dirty.resize( NReal );

   unsigned long Sum = 0;

#  pragma omp parallel for schedule( static ) reduction( +:Sum )
   for (int PID=0; PID<NReal; PID++)
   {
      F.Son  [PID] = ( amr->patch[0][lv][PID]->son != -1 );
      F.Dirty[PID] = IsDirty( lv, PID );

//    depends on both the index and position of the patch
      unsigned long H = ( (unsigned long)amr->patch[0][lv][PID]->PaddedCr1D ^ ( (unsigned long)PID << 40 ) ) + 0x9E3779B97F4A7C15UL;
      H    = ( H ^ (H>>30) )*0xBF58476D1CE4E5B9UL;
      H    = ( H ^ (H>>27) )*0x94D049BB133111EBUL;
      Sum += H ^ (H>>31);
   }

   F.Version = GridVersion;
   F.N       = NReal;
   F.Hash    = Sum;

   return F;

} // FUNCTION : GetFlag



//-------------------------------------------------------------------------------------------------------
// Function    :  AllocatePot / FindPot / FreeSlot
// Description :  Allocate the target slot / Find the slot storing the target version / Find an unused slot for Psi
//
// Return      :  AllocatePot(): false --> not available
//                FindPot()    : -1    --> not found
//-------------------------------------------------------------------------------------------------------
static bool AllocatePot( const int lv, const int Slot )
{

   GhostBlockPot_t &P     = GB_Pot[lv];
   const int AllocVersion = CUAPI_GhostBlock_AllocVersion();
   const bool Success     = CUAPI_GhostBlock_Allocate( GB_LVPHI + Slot, GhostBlock[lv].NPatch*CUBE(PS1)*sizeof(real), false );
   const bool Lost        = ( P.Cache != CUAPI_GhostBlock_CacheVersion() );
   const bool LostSlot    = ( !Success  ||  CUAPI_GhostBlock_AllocVersion() != AllocVersion );

   for (int m=0; m<GB_NSLOT; m++)
   {
      if ( !Lost  &&  !( m == Slot && LostSlot ) )    continue;

      P.Epoch    [m] = 0;
      P.RealEpoch[m] = 0;
      P.Pending  [m] = false;
   }

   P.Cache = CUAPI_GhostBlock_CacheVersion();

   return Success;

} // FUNCTION : AllocatePot



static int FindPot( const int lv, const int Mode, const long RealEpoch )
{

   const GhostBlockPot_t &P = GB_Pot[lv];

   if ( RealEpoch == 0  ||  P.Cache != CUAPI_GhostBlock_CacheVersion() )   return -1;

   for (int m=( Mode == 1 )?0:1; m<( ( Mode == 1 )?1:GB_NSLOT ); m++)
      if ( P.RealEpoch[m] == RealEpoch )  return m;

   return -1;

} // FUNCTION : FindPot



static int FreeSlot( const int lv )
{

   const GhostBlockPot_t &P = GB_Pot[lv];

   for (int m=1; m<GB_NSLOT; m++)
      if (  P.RealEpoch[m] == 0  ||  ( P.RealEpoch[m] != P.Keep[0] && P.RealEpoch[m] != P.Keep[1] )  )  return m;

   return GB_NSLOT-1;   // not possible

} // FUNCTION : FreeSlot



//-------------------------------------------------------------------------------------------------------
// Function    :  LoadPot / StorePot
// Description :  Make sure that a slot stores Phi (Mode = 1) or Psi (Mode = 2) of all patches in the target sandglass /
//                Copy the results of the Poisson solver to a slot
//
// Note        :  1. For OPT__GHOST_BLOCK = 3 with OPT__ELBDM_KICK_CORR
//                2. LoadPot(): only send the buffer patches if the real patches are on GPU already
//                3. StorePot(): the version of the data will be set by ELBDM_GhostBlock_RecordPot()
//
// Return      :  LoadPot(): slot; -1 --> not available
//-------------------------------------------------------------------------------------------------------
// send the target patches; the indices must be in ascending order
static void SendPatch( const int ID, const std::vector<int> &List, const real *Data )
{

   const size_t BlockSize = CUBE(PS1)*sizeof(real);

   for (size_t t=0; t<List.size(); )
   {
      size_t n = t + 1;
      while ( n < List.size()  &&  List[n] - List[n-1] <= 4 )  n ++;

      CUAPI_GhostBlock_Send( ID, List[t]*BlockSize, ( List[n-1] - List[t] + 1 )*BlockSize, Data );

      t = n;
   }

} // FUNCTION : SendPatch



static int LoadPot( const int lv, const int Sg, const int Mode )
{

   GhostBlockPot_t &P         = GB_Pot[lv];
   const int        NPatch    = GhostBlock[lv].NPatch;
   const int        NReal     = amr->NPatchComma[lv][1];
   const size_t     BlockSize = CUBE(PS1)*sizeof(real);
   const real      *Pot       = ELBDM_KickCorr_GetArray( lv, Sg, Mode );
   const long       Epoch     = ELBDM_KickCorr_GetEpoch    ( lv, Sg, Mode );
   const long       RealEpoch = ELBDM_KickCorr_GetRealEpoch( lv, Sg, Mode );

   if ( Pot == NULL )   return -1;

   int Slot = FindPot( lv, Mode, RealEpoch );
   if ( Slot < 0 )   Slot = ( Mode == 1 ) ? 0 : FreeSlot( lv );

   if ( !AllocatePot( lv, Slot ) )  return -1;

   if ( Epoch != 0  &&  Epoch == P.Epoch[Slot] )   return Slot;

   const bool OnGPU = ( RealEpoch != 0  &&  RealEpoch == P.RealEpoch[Slot] );

   if (  !OnGPU  &&  !ELBDM_KickCorr_HostValid( lv, Sg, Mode )  )
      Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d, Sg %d, Mode %d) !!\n", lv, Sg, Mode );

   const int Begin = ( OnGPU ) ? NReal : 0;

   CUAPI_GhostBlock_Send( GB_LVPHI+Slot, Begin*BlockSize, ( NPatch - Begin )*BlockSize, Pot );
   if ( OnGPU )   SendPatch( GB_LVPHI+Slot, P.Extra[Slot], Pot );

   P.Extra    [Slot].clear();
   P.Epoch    [Slot] = Epoch;
   P.RealEpoch[Slot] = RealEpoch;
   P.Pending  [Slot] = false;

   return Slot;

} // FUNCTION : LoadPot



static void StorePot( const int lv, const int Mode, const int NPG )
{

   GhostBlockPot_t &P = GB_Pot[lv];
   const int Slot     = ( Mode == 1 ) ? 0 : FreeSlot( lv );

   P.Epoch    [Slot] = 0;
   P.RealEpoch[Slot] = 0;
   P.Pending  [Slot] = false;

   if ( !AllocatePot( lv, Slot ) )  return;

   CUAPI_GhostBlock_StorePot( GB_LVPHI+Slot, NPG );

   P.Pending[Slot] = true;

} // FUNCTION : StorePot



//-------------------------------------------------------------------------------------------------------
// Function    :  LoadPsi
// Description :  Set GB_BLK from the data on GPU
//
// Note        :  1. OPT__GHOST_BLOCK = 3 with OPT__ELBDM_KICK_CORR
//                2. Phi and Psi of all patches are transferred directly from the page-locked host arrays. They will also be used by
//                   the Poisson solver as the old potential
//
// Parameter   :  Dens  : Set the density instead of the potential
//                Range : Ranges of the patches to be sent from CPU (including all buffer patches and ghost blocks)
//
// Return      :  false --> not available; must send everything
//-------------------------------------------------------------------------------------------------------
static bool LoadPsi( const int lv, const double PrepTime, const int PotSg, const int NBlock, const bool Dens,
                     std::vector< std::pair<int,int> > &Range )
{

   GhostBlockPsi_t &W = GB_Psi[lv];
   const int    NPatch    = GhostBlock[lv].NPatch;
   const int    NReal     = amr->NPatchComma[lv][1];
   const size_t BlockSize = CUBE(PS1)*sizeof(real);

   const bool   Kick      = ( W.State == 2 );
   const bool   UsePhi    = ( Kick || !Dens );

   if ( W.State < 2  ||  W.N != NReal  ||  W.Cache != CUAPI_GhostBlock_CacheVersion()  ||
        !Mis_CompareRealValue( PrepTime, W.Time, NULL, false )  ||  W.Hash != GetFlag( lv ).Hash  )
      return false;

   if (  UsePhi  &&
         ( !Mis_CompareRealValue( PrepTime, amr->PotSgTime[lv][PotSg], NULL, false ) || !ELBDM_KickCorr_EnsurePhi( lv, PotSg ) )  )
      return false;

   int SlotPsi = 1;

   if (  UsePhi  &&  ( LoadPot( lv, PotSg, 1 ) < 0 || ( SlotPsi = LoadPot( lv, PotSg, 2 ) ) < 0 )  )  return false;

   CUAPI_GhostBlock_LoadBlock( ( Dens ) ? NReal : NPatch, NReal, ( Kick ) ? (real)( ELBDM_ETA*W.KickDt ) : (real)0.0, (real)W.KickC,
                               ( Dens ) ? (real)0.0 : (real)ELBDM_KickCorr_GetCoeff( lv, PotSg ), Dens, GB_LVPHI+SlotPsi );

   Range.clear();

   const std::vector<char> &Dirty = GetFlag( lv ).Dirty;

   if ( Kick )
   for (int PID=0; PID<NReal; PID++)
   {
      if ( !W.Dirty[PID]  &&  !Dirty[PID] )  continue;

      if ( Range.empty()  ||  PID - Range.back().second > 4 )  Range.push_back( std::make_pair( PID, PID+1 ) );
      else                                                     Range.back().second = PID + 1;
   }

   Range.push_back( std::make_pair( NReal, NBlock ) );

   return true;

} // FUNCTION : LoadPsi



//-------------------------------------------------------------------------------------------------------
// Function    :  SendOldPot
// Description :  Set GB_OLDPOT to Phi (Mode = 1) or Psi (Mode = 2) in the target range of patches
//
// Return      :  false --> these data are not stored in a single array
//-------------------------------------------------------------------------------------------------------
static bool SendOldPot( const int lv, const int Sg, const int Mode, const std::vector< std::pair<int,int> > &Range )
{

   const int    NPatch    = GhostBlock[lv].NPatch;
   const size_t BlockSize = CUBE(PS1)*sizeof(real);
   const real  *Pot       = ELBDM_KickCorr_GetArray( lv, Sg, Mode );

   if ( Pot == NULL )   return false;

// already on GPU except for the buffer patches, or all patches are required
   const int  Slot  = FindPot( lv, Mode, ELBDM_KickCorr_GetRealEpoch( lv, Sg, Mode ) );
   const bool All   = ( Range.size() == 1  &&  Range[0].first == 0  &&  Range[0].second >= NPatch );
   const int  NReal = amr->NPatchComma[lv][1];

// only send the required buffer patches
   if ( Slot >= 0  &&  !All )
   {
      CUAPI_GhostBlock_Copy( GB_OLDPOT, GB_LVPHI+Slot, 0, 1, NReal, BlockSize );

      SendPatch( GB_OLDPOT, GB_Pot[lv].Extra[Slot], Pot );

      for (size_t t=0; t<Range.size(); t++)
      {
         const int B0 = MAX( Range[t].first, NReal );
         const int B1 = MIN( Range[t].second, NPatch );

         if ( B0 < B1 )    CUAPI_GhostBlock_Send( GB_OLDPOT, B0*BlockSize, ( B1 - B0 )*BlockSize, Pot );
      }

      return true;
   }

   if ( Slot >= 0  ||  All )
   {
      const int LoadSlot = LoadPot( lv, Sg, Mode );

      if ( LoadSlot >= 0 )
      {
         CUAPI_GhostBlock_Copy( GB_OLDPOT, GB_LVPHI+LoadSlot, 0, 1, NPatch, BlockSize );

         return true;
      }
   }

   if (  !ELBDM_KickCorr_HostValid( lv, Sg, Mode )  )
      Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d, Sg %d, Mode %d) !!\n", lv, Sg, Mode );

   for (size_t t=0; t<Range.size(); t++)
   {
      const int B0 = MIN( Range[t].first,  NPatch );
      const int B1 = MIN( Range[t].second, NPatch );

      CUAPI_GhostBlock_Send( GB_OLDPOT, B0*BlockSize, ( B1 - B0 )*BlockSize, Pot );
   }

   return true;

} // FUNCTION : SendOldPot



//-------------------------------------------------------------------------------------------------------
// Function    :  LoadCoarse
// Description :  Make sure that Phi (Mode = 1) or Psi (Mode = 2) of the coarse patches at the old and new times are on GPU
//
// Note        :  1. For OPT__GHOST_BLOCK = 3. Keep the last two of them on GPU. The potential at the old time was usually the potential
//                   at the new time in the previous step, and several steps can share the same parent-level data
//                2. All previous transfers from the host array GB_CRSPOT must have been completed
//
// Parameter   :  Loc : Locations of the data at the old and new times (0/1)
//
// Return      :  false --> not available
//-------------------------------------------------------------------------------------------------------
static bool LoadCoarse( const int lv, const int Mode, int Loc[2] )
{

   GhostBlockSlot_t &SL = GB_Slot[lv];
   const int    FaLv      = lv - 1;
   const int    NSlot     = SL.NSlot;
   const int    ID        = ( Mode == 2 ) ? GB_CRSCORR : GB_CRSPHI;
   const size_t BlockSize = CUBE(PS1)*sizeof(real);

   const long Target[2] = { ELBDM_KickCorr_GetEpoch( FaLv, GB_Dev.CrsPotSg[0], Mode ),
                            ELBDM_KickCorr_GetEpoch( FaLv, GB_Dev.CrsPotSg[1], Mode ) };

   if (  OPT__GHOST_BLOCK < 3  ||  Target[0] == 0  ||  Target[1] == 0  ||
         !CUAPI_GhostBlock_Allocate( ID,   NSlot*BlockSize, false )  ||
         !CUAPI_GhostBlock_Allocate( ID+1, NSlot*BlockSize, false )  )   return false;


   if ( SL.CrsVersion != SL.Version  ||  SL.CrsCache != CUAPI_GhostBlock_CacheVersion() )
   {
      for (int m=0; m<2; m++)
      for (int t=0; t<2; t++)    SL.CrsEpoch[m][t] = 0;

      SL.CrsVersion = SL.Version;
      SL.CrsCache   = CUAPI_GhostBlock_CacheVersion();
   }

   long *Stored = SL.CrsEpoch[ Mode-1 ];

// for debugging only (see CheckBlock()): the data on CPU must not change without changing the version
   static unsigned long CheckHash[NLEVEL][2][2];
   static const bool    Check = (  getenv( "GAMER_CHECK_GHOST_BLOCK" ) != NULL  &&  atoi( getenv( "GAMER_CHECK_GHOST_BLOCK" ) ) > 0  );

   const auto HashCoarse = [&]( const int t )
   {
      const int Mode_Backup = ELBDM_KickCorr_Mode;
      unsigned long H = 1469598103934665603UL;
      real Work[ CUBE(PS1) ];

      ELBDM_KickCorr_Mode = Mode;

      for (int n=0; n<NSlot; n++)
      {
         if ( amr->patch[ GB_Dev.CrsPotSg[t] ][FaLv][ SL.PID[n] ]->pot == NULL )    continue;

         const real *Data = ELBDM_KickCorr_GetPot( FaLv, GB_Dev.CrsPotSg[t], SL.PID[n], Work );

         for (int c=0; c<CUBE(PS1); c++)
         {
            unsigned int Bits = 0;
            memcpy( &Bits, Data+c, MIN( sizeof(real), sizeof(Bits) ) );
            H  = ( H ^ Bits )*1099511628211UL;
            H ^= H >> 32;
         }
      }

      ELBDM_KickCorr_Mode = Mode_Backup;

      return H;
   };

   for (int t=0; t<2; t++)    Loc[t] = ( Stored[0] == Target[t] ) ? 0 : ( Stored[1] == Target[t] ) ? 1 : -1;

   for (int t=0; t<2; t++)
   {
      if ( Loc[t] >= 0 )
      {
         if ( Check  &&  HashCoarse( t ) != CheckHash[lv][ Mode-1 ][ Loc[t] ] )
            fprintf( stderr, "CHECK rank %d lv %d coarse %s at the %s time: CHANGED without a new version !!\n",
                     MPI_Rank, lv, ( Mode == 1 ) ? "Phi" : "Psi", ( t == 0 ) ? "old" : "new" );
         continue;
      }

      if ( t == 1  &&  Target[1] == Target[0] )
      {
         Loc[1] = Loc[0];
         continue;
      }

      Loc[t] = ( Loc[1-t] == 0 ) ? 1 : 0;

      real (*h_Buf)[ CUBE(PS1) ] = (real (*)[ CUBE(PS1) ])CUAPI_GhostBlock_Host( GB_CRSPOT ) + (size_t)t*NSlot;
      const int Mode_Backup      = ELBDM_KickCorr_Mode;

      ELBDM_KickCorr_Mode = Mode;

#     pragma omp parallel
      {
         real Work[ CUBE(PS1) ];

#        pragma omp for schedule( static )
         for (int n=0; n<NSlot; n++)
            if ( amr->patch[ GB_Dev.CrsPotSg[t] ][FaLv][ SL.PID[n] ]->pot != NULL )
               memcpy( h_Buf[n], ELBDM_KickCorr_GetPot( FaLv, GB_Dev.CrsPotSg[t], SL.PID[n], Work ), BlockSize );
      }

      ELBDM_KickCorr_Mode = Mode_Backup;

      CUAPI_GhostBlock_Send( ID+Loc[t], 0, NSlot*BlockSize, h_Buf );

      Stored[ Loc[t] ] = Target[t];

      if ( Check )   CheckHash[lv][ Mode-1 ][ Loc[t] ] = HashCoarse( t );
   }

   return true;

} // FUNCTION : LoadCoarse



//-------------------------------------------------------------------------------------------------------
// Function    :  SendCoarsePot
// Description :  Set GB_CRSPOT to the potential of the coarse patches at the old and new times
//
// Note        :  See LoadCoarse()
//
// Parameter   :  Mode : 0/1/2 --> pot[]/Phi/Psi
//-------------------------------------------------------------------------------------------------------
static void SendCoarsePot( const int lv, const int Mode )
{

   GhostBlockSlot_t &SL = GB_Slot[lv];
   const int    FaLv      = lv - 1;
   const int    NSlot     = SL.NSlot;
   const size_t BlockSize = CUBE(PS1)*sizeof(real);
   int Loc[2], LocC[2];

   if ( Mode > 0  &&  LoadCoarse( lv, Mode, Loc ) )
   {
      for (int t=0; t<2; t++)
         CUAPI_GhostBlock_Copy( GB_CRSPOT, ( ( Mode == 2 ) ? GB_CRSCORR : GB_CRSPHI ) + Loc[t], t, 2, NSlot, BlockSize );

      return;
   }

// pot[] = Phi - Coeff*Psi
   if ( Mode == 0  &&  OPT__ELBDM_KICK_CORR  &&  LoadCoarse( lv, 1, Loc ) )
   {
//    both share the same host array
      CUAPI_Synchronize();

      if ( LoadCoarse( lv, 2, LocC ) )
      {
         CUAPI_GhostBlock_CombinePot( NSlot, Loc, LocC, (real)ELBDM_KickCorr_GetCoeff( FaLv, GB_Dev.CrsPotSg[0] ),
                                      (real)ELBDM_KickCorr_GetCoeff( FaLv, GB_Dev.CrsPotSg[1] ) );
         return;
      }
   }

   real (*h_CrsPot)[2][ CUBE(PS1) ] = (real (*)[2][ CUBE(PS1) ])CUAPI_GhostBlock_Host( GB_CRSPOT );
   const int Mode_Backup            = ELBDM_KickCorr_Mode;

   ELBDM_KickCorr_Mode = Mode;

#  pragma omp parallel
   {
      real Work[ CUBE(PS1) ];

#     pragma omp for schedule( static )
      for (int n=0; n<NSlot; n++)
      for (int t=0; t<2; t++)
         memcpy( h_CrsPot[n][t], ELBDM_KickCorr_GetPot( FaLv, GB_Dev.CrsPotSg[t], SL.PID[n], Work ), BlockSize );
   }

   ELBDM_KickCorr_Mode = Mode_Backup;

   CUAPI_GhostBlock_Send( GB_CRSPOT, 0, 2*(size_t)NSlot*BlockSize );

} // FUNCTION : SendCoarsePot
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
//-------------------------------------------------------------------------------------------------------
// Function    :  FixBadBlock
// Description :  Compute the ghost blocks next to a fluid level with unphysical results on GPU again by CPU
//
// Note        :  1. Must be invoked right after CUAPI_GhostBlock_Interpolate()
//                2. Very rare --> send the results block by block
//
// Parameter   :  CrsFluSg : Sandglasses on the parent level at the old and new times
//                WO/WN    : Weights of the old/new times
//                Dens     : Only set the density in GB_DENS instead of the wave function in GB_BLK
//-------------------------------------------------------------------------------------------------------
static void FixBadBlock( const int lv, const int CrsFluSg[2], const real WO, const real WN, const bool Dens )
{

#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   const GhostBlock_t &GB  = GhostBlock[lv];
   const int   *h_Bad      = (int *)CUAPI_GhostBlock_Host( GB_BAD );
   const size_t BlockSize  = CUBE(PS1)*sizeof(real);
   bool Any = false;

   for (int t=0; t<GB.NCF; t++)
   {
      if ( !h_Bad[t] )  continue;

      real Out[ 2*CUBE(PS1) ];
      const int B = GB.NPatch + t;

      FluidBlock( lv-1, GB.CF_PID[t], GB.CF_Oct[t], CrsFluSg[ ( WN != (real)0.0 ) ? 1 : 0 ],
                  ( WO != (real)0.0  &&  WN != (real)0.0 ) ? CrsFluSg[0] : -1, WN, WO, Out );

      if ( Dens )
      {
         real *h_Dens = (real *)CUAPI_GhostBlock_Host( GB_DENS ) + (size_t)B*CUBE(PS1);

         for (int n=0; n<CUBE(PS1); n++)  h_Dens[n] = SQR( Out[n] ) + SQR( Out[ n + CUBE(PS1) ] );

         CUAPI_GhostBlock_Send( GB_DENS, B*BlockSize, BlockSize );
      }

      else
      {
         memcpy( (char *)CUAPI_GhostBlock_Host( GB_BLK ) + 3*B*BlockSize, Out, 2*BlockSize );

         CUAPI_GhostBlock_Send( GB_BLK, 3*B*BlockSize, 2*BlockSize );
      }

      Any = true;
   }

   if ( Any )  CUAPI_Synchronize();
#  endif

} // FUNCTION : FixBadBlock
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
//-------------------------------------------------------------------------------------------------------
// Function    :  CheckBlock
// Description :  Compare GB_BLK with the data on CPU (for debugging only)
//
// Note        :  1. Enabled by the environment variable GAMER_CHECK_GHOST_BLOCK=1. Very slow
//                2. Print the maximum relative L2 errors among all patches and ghost blocks. The second numbers are for the potential
//                   (or for the density in ELBDM_GhostBlock_Restrict())
//                   --> Differences of ~1e-6 are due to rounding errors
//-------------------------------------------------------------------------------------------------------
static void CheckBlock( const int lv, const double PrepTime, const int FluSg, const int PotSg, const bool UsePot, const bool Restrict,
                        const std::vector< std::pair<int,int> > &Range )
{

   static int Enabled = -1;

   if ( Enabled < 0 )   Enabled = (  getenv( "GAMER_CHECK_GHOST_BLOCK" ) != NULL  &&  atoi( getenv( "GAMER_CHECK_GHOST_BLOCK" ) ) > 0  );
   if ( !Enabled )      return;

   GhostBlock_t &GB = GhostBlock[lv];
   const int  NReal    = amr->NPatchComma[lv][1];
   const bool CheckCF  = ( GB_Dev.FaWave || GB_Dev.FaFluid );
   const int  NBlock   = GB.NPatch + GB.NCF;
   real (*Blk)[3][ CUBE(PS1) ] = new real [NBlock][3][ CUBE(PS1) ];

   CUAPI_GhostBlock_Receive( GB_BLK, NBlock*sizeof(Blk[0]), Blk );

   if ( CheckCF )
   {
      ELBDM_GhostBlock_PreparePsi( lv, PrepTime );
      if ( UsePot )  ELBDM_GhostBlock_PreparePot( lv, PrepTime );
   }

   std::vector<char> Sent( NBlock, 0 );
   for (size_t r=0; r<Range.size(); r++)
   for (int B=Range[r].first; B<Range[r].second; B++)    Sent[B] = 1;

// 0/1/2/3 : real patches kept on GPU/real patches sent/buffer patches/ghost blocks
   const char  *Name[4] = { "kept", "sent", "buffer", "ghost" };
   int    N     [4]    = { 0, 0, 0, 0 }, Worst[4] = { -1, -1, -1, -1 };
   double Max[4][2]    = { {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0} };
   double Tot[4][2][2] = { };

   for (int B=0; B<NBlock; B++)
   {
      const int T = ( B < NReal ) ? Sent[B] : ( B < GB.NPatch ) ? 2 : 3;

      if ( T == 3  &&  !CheckCF )   continue;
      if ( T == 2  &&  ( amr->patch[FluSg][lv][B]->fluid == NULL || ( UsePot && amr->patch[PotSg][lv][B]->pot == NULL ) ) )  continue;

      double Err[2] = { 0.0, 0.0 }, Ref[2] = { 0.0, 0.0 };

      for (int v=0; v<3; v++)
      {
         const real *Cpu = NULL;

         if ( v < 2 )         Cpu = ( T == 3 ) ? GB.Psi[ B-GB.NPatch ][v] : amr->patch[FluSg][lv][B]->fluid[ REAL+v ][0][0];
         else if ( UsePot )   Cpu = ( T == 3 ) ? GB.Pot[ B-GB.NPatch ]    : amr->patch[PotSg][lv][B]->pot[0][0];
         else if ( Restrict  &&  T != 3 )
                              Cpu = amr->patch[FluSg][lv][B]->fluid[DENS][0][0];

         if ( Cpu == NULL )   continue;

         for (int t=0; t<CUBE(PS1); t++)
         {
            Err[v/2] += SQR( (double)Blk[B][v][t] - (double)Cpu[t] );
            Ref[v/2] += SQR( (double)Cpu[t] );
         }
      }

      N[T] ++;

      for (int m=0; m<2; m++)
      {
         const double E = ( Ref[m] > 0.0 ) ? sqrt( Err[m]/Ref[m] ) : 0.0;

         Tot[T][m][0] += Err[m];
         Tot[T][m][1] += Ref[m];

         if ( !( E <= Max[T][m] ) )
         {
            Max[T][m] = E;
            if ( m == 0 )  Worst[T] = B;
         }
      }
   } // for (int B=0; B<NBlock; B++)

   for (int T=0; T<4; T++)
   {
      if ( N[T] == 0 )  continue;

      const int B = Worst[T];

      fprintf( stderr, "CHECK rank %d lv %d %s %-6s N %7d | psi: max %.1e total %.1e | %s: max %.1e total %.1e | worst %d son %d flux %d\n",
               MPI_Rank, lv, ( Restrict ) ? "restrict" : "wave", Name[T], N[T],
               Max[T][0], ( Tot[T][0][1] > 0.0 ) ? sqrt( Tot[T][0][0]/Tot[T][0][1] ) : 0.0, ( Restrict ) ? "dens" : "pot",
               Max[T][1], ( Tot[T][1][1] > 0.0 ) ? sqrt( Tot[T][1][0]/Tot[T][1][1] ) : 0.0, B,
               ( B >= 0  &&  B < NReal ) ? amr->patch[0][lv][B]->son : -1, ( B >= 0  &&  B < NReal ) ? (int)IsDirty( lv, B ) : -1 );
   }

   if ( CheckCF )    ELBDM_GhostBlock_Invalidate( lv );

   delete [] Blk;

} // FUNCTION : CheckBlock
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_SendToGPU
// Description :  Send all patches on the target level and the coarse patches around them to GPU, and compute the ghost blocks there
//
// Note        :  1. For OPT__GHOST_BLOCK = 2
//                2. Each patch is only sent once. CUAPI_Asyn_FluidSolver() then collects the input data of all patch groups
//                   including ghost zones on GPU
//                3. Ghost blocks next to a fluid level are still computed on CPU
//                4. ELBDM_GhostBlock_SetTable() must be invoked in advance
//
// Parameter   :  lv       : Target level
//                PrepTime : Target time
//                UsePot   : Also send the potential
//                Restrict : Send the density instead of the potential for ELBDM_GhostBlock_Restrict()
//
// Return      :  false --> use CPU instead, for example, when there is not enough GPU memory
//-------------------------------------------------------------------------------------------------------
static bool SendToGPU( const int lv, const double PrepTime, const bool UsePot, const double PoiTimeOld, const bool Restrict=false )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )

   GB_Dev.Ready    = false;
   GB_Dev.NewPotLv = -1;

   if ( OPT__GHOST_BLOCK < 2 )   return false;

   GhostBlock_t     &GB = GhostBlock[lv];
   GhostBlockSlot_t &SL = GB_Slot   [lv];

   CUAPI_GhostBlock_SetLevel( ( OPT__GHOST_BLOCK >= 3 ) ? lv : -1 );

   if ( !GB.TableReady )   Aux_Error( ERROR_INFO, "block tables have not been set (lv %d) !!\n", lv );


// 1. time of the coarse data
   const int FaLv = lv - 1;
#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   GB_Dev.FaWave = amr->use_wave_flag[FaLv];
#  else
   GB_Dev.FaWave = true;
#  endif

   const int FluSgN = ( amr->FluSgTime[FaLv][1] > amr->FluSgTime[FaLv][0] ) ? 1 : 0;
   int       CrsFluSg[2] = { 1-FluSgN, FluSgN };
   int       CrsPotSg[2] = { -1, -1 };

// Poisson solver only: wave function at the new time, and potential at the old and new times
   const bool PoiOnly = ( PoiTimeOld != NULL_REAL );

   if ( PoiOnly )
   {
      int Sg = -1;
      for (int s=0; s<2; s++)
         if (  amr->FluSgTime[FaLv][s] >= 0.0  &&  Mis_CompareRealValue( amr->FluSgTime[FaLv][s], PrepTime, NULL, false )  )   Sg = s;

      if ( Sg < 0 )  return false;

      CrsFluSg[0] = CrsFluSg[1] = Sg;
   }

// OPT__POT_SYNC_LV: the wave function on the parent level is always available at the target time, and there are no data at other times
   else if ( amr->FluSgTime[FaLv][ CrsFluSg[0] ] < 0.0 )
      CrsFluSg[0] = CrsFluSg[1];

   for (int t=0; t<2; t++)
   {
      GB_Dev.CrsTime[t] = ( PoiOnly ) ? ( ( t == 0 ) ? PoiTimeOld : PrepTime ) : amr->FluSgTime[FaLv][ CrsFluSg[t] ];

      if ( GB_Dev.CrsTime[t] < 0.0 )   return false;

      for (int s=0; s<2; s++)
         if (  amr->PotSgTime[FaLv][s] >= 0.0  &&  Mis_CompareRealValue( amr->PotSgTime[FaLv][s], GB_Dev.CrsTime[t], NULL, false )  )
            CrsPotSg[t] = s;

      if ( CrsPotSg[t] < 0  &&  !Restrict )  return false;
   }

   real WO, WN;
   const int IntTime = GetWeight( PrepTime, WO, WN );

   if ( IntTime < 0  ||  ( Restrict && IntTime == 2 ) )  return false;

   if ( GB_Dev.CrsTime[0] == GB_Dev.CrsTime[1] )
      GB_Dev.EtaDt = 0.0;
   else
   GB_Dev.EtaDt = (real)( ELBDM_ETA*Mis_dTime2dt( GB_Dev.CrsTime[0], GB_Dev.CrsTime[1]-GB_Dev.CrsTime[0] ) );
   GB_Dev.Kin   = 0.5*GB_Dev.EtaDt/SQR( ELBDM_ETA*amr->dh[FaLv] );


// 2. interpolation matrix
   const real *Matrix = NULL;

#  ifdef SUPPORT_SPECTRAL_INT
   if ( OPT__FLU_INT_SCHEME == INT_SPECTRAL  &&  SPEC_INT_GHOST_BOUNDARY == GB_CRS_GHOST )
   {
      Int_InterpolationHandler.AddInterpolationContext( GB_CRS_NXT, GB_CRS_GHOST );
      Matrix = Int_InterpolationHandler.GetPrecomputedMatrix( GB_CRS_NXT );
   }
#  endif

   if ( GB_Dev.FaWave  &&  Matrix == NULL )  return false;

// ghost blocks next to a fluid level: also use GPU unless only a few patch groups are required
#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   GB_Dev.FaFluid = (  OPT__GHOST_BLOCK >= 3  &&  !GB_Dev.FaWave  &&  amr->use_wave_flag[lv]  &&  Matrix != NULL  &&
                       ( ELBDM_GhostBlock_Subset == NULL || 4*ELBDM_GhostBlock_Subset->size() > (size_t)GB.NPG )  );
#  else
   GB_Dev.FaFluid = false;
#  endif


// 3. slots of the coarse patches
//    --> first the ones around ghost blocks (wave function and potential) and then the others around father patches (potential only)
//    --> reuse the previous ones if no patches have changed
   const int  NCoarse = amr->num[FaLv];
   const bool NewSlot = ( OPT__GHOST_BLOCK < 3  ||  SL.Version != GridVersion );
   int *Slot   = NULL;   // coarse patch --> slot
   int *Center = NULL;   // coarse patch --> center

   if ( NewSlot )
   {
   Slot   = new int [NCoarse];
   Center = new int [NCoarse];

#  pragma omp parallel
   {
#     pragma omp for schedule( static )
      for (int t=0; t<NCoarse; t++)
      {
         Slot  [t] = 0;
         Center[t] = -1;
      }

#     pragma omp for schedule( static )
      for (int t=0; t<GB.NPG; t++)
      {
         const int FaPID = amr->patch[0][lv][8*t]->father;

         for (int s=0; s<27; s++)
         {
            const int PID = ( s == 26 ) ? FaPID : amr->patch[0][FaLv][FaPID]->sibling[s];

#           pragma omp atomic
            Slot[PID] |= 1;
         }
      }

#     pragma omp for schedule( static )
      for (int t=0; t<GB.NCF; t++)
      {
         const int PID = GB.CF_PID[t];
         const int Oct = GB.CF_Oct[t];

         for (int c=0; c<8; c++)
         {
            int Dir[3];
            for (int d=0; d<3; d++)    Dir[d] = ( (c>>d)&1 ) ? 1 : ( (Oct>>d)&1 ) ? 2 : 0;

            const int s      = GB_SibID[ Dir[2] ][ Dir[1] ][ Dir[0] ];
            const int SibPID = ( s == 999 ) ? PID : amr->patch[0][FaLv][PID]->sibling[s];

#           pragma omp atomic
            Slot[SibPID] |= 2;
         }
      }
   } // OpenMP parallel region

   int NSlotPsi = 0, NSlot, NCenter;

   NCenter  = GB.NPG;

   for (int t=0; t<NCoarse; t++)    if ( Slot[t] & 2 )   NSlotPsi ++;

   NSlot = NSlotPsi;

   for (int t=0, n=0; t<NCoarse; t++)
   {
      if      ( Slot[t] & 2 )    Slot[t] = n ++;
      else if ( Slot[t] & 1 )    Slot[t] = NSlot ++;
      else                       Slot[t] = -1;
   }

   for (int t=0; t<GB.NCF; t++)
      if ( Center[ GB.CF_PID[t] ] < 0 )   Center[ GB.CF_PID[t] ] = NCenter ++;

   SL.NSlotPsi = NSlotPsi;
   SL.NSlot    = NSlot;
   SL.NCenter  = NCenter;
   SL.PID.resize( NSlot );

   for (int PID=0; PID<NCoarse; PID++)
      if ( Slot[PID] >= 0 )   SL.PID[ Slot[PID] ] = PID;
   } // if ( NewSlot )

   const int NSlotPsi = SL.NSlotPsi, NSlot = SL.NSlot, NCenter = SL.NCenter;


// 4. allocate memory
   const int    NBlock    = GB.NPatch + GB.NCF;
   const size_t BlockSize = CUBE(PS1)*sizeof(real);
   const bool   NoPsi     = !( GB_Dev.FaWave || GB_Dev.FaFluid );

// do not try again if there was not enough memory for the same or a smaller number of blocks
   static int NBlock_Failed = __INT_MAX__;

   const bool Success = (  NBlock < NBlock_Failed  &&
                           CUAPI_GhostBlock_Allocate( GB_BLK,      ( PoiOnly ) ? 0 : 3*NBlock*BlockSize        )  &&
                           CUAPI_GhostBlock_Allocate( GB_DENS,       NBlock*BlockSize                          )  &&
                           CUAPI_GhostBlock_Allocate( GB_TABLE,    (size_t)GB.NPG*GB_NTABLE*sizeof(int)        )  &&
                           CUAPI_GhostBlock_Allocate( GB_CRSPSI,   ( NoPsi ) ? 0 : 4*NSlotPsi*BlockSize        )  &&
                           CUAPI_GhostBlock_Allocate( GB_CRSPOT,   2*NSlot*BlockSize                           )  &&
                           CUAPI_GhostBlock_Allocate( GB_NBR,      (size_t)NCenter*27*sizeof(int)              )  &&
                           CUAPI_GhostBlock_Allocate( GB_CF,       (size_t)GB.NCF*2*sizeof(int)                )  &&
                           CUAPI_GhostBlock_Allocate( GB_MATRIX,   PS1*GB_CRS_NXT*sizeof(real)                 )  &&
                           CUAPI_GhostBlock_Allocate( GB_BAD,      ( GB_Dev.FaFluid ) ? GB.NCF*sizeof(int) : 0 )  &&
                           CUAPI_GhostBlock_Allocate( GB_LOCALPOS, 8*sizeof(int)                               )  );

   if ( !Success )
   {
      WarnMemory( lv, NBlock );

      NBlock_Failed = MIN( NBlock_Failed, NBlock );

      SL.Version = -1;

      delete [] Slot;
      delete [] Center;
      return false;
   }

   real (*h_Blk   )[3]   [ CUBE(PS1) ] = (real (*)[3]   [ CUBE(PS1) ])CUAPI_GhostBlock_Host( GB_BLK      );
   int   *h_Table                      = (int   *                    )CUAPI_GhostBlock_Host( GB_TABLE    );
   real (*h_CrsPsi)[2][2][ CUBE(PS1) ] = (real (*)[2][2][ CUBE(PS1) ])CUAPI_GhostBlock_Host( GB_CRSPSI   );
   int  (*h_Nbr   )[27]                = (int  (*)[27]               )CUAPI_GhostBlock_Host( GB_NBR      );
   int  (*h_CF    )[2]                 = (int  (*)[2]                )CUAPI_GhostBlock_Host( GB_CF       );
   real  *h_Matrix                     = (real  *                    )CUAPI_GhostBlock_Host( GB_MATRIX   );
   int   *h_LocalPos                   = (int   *                    )CUAPI_GhostBlock_Host( GB_LOCALPOS );


// 5. ghost blocks next to a fluid level
   if ( !GB_Dev.FaWave  &&  !GB_Dev.FaFluid  &&  !PoiOnly )
   {
      if (  !ELBDM_GhostBlock_PreparePsi( lv, PrepTime )  )    Aux_Error( ERROR_INFO, "cannot prepare the ghost blocks !!\n" );
      if ( UsePot )   ELBDM_GhostBlock_PreparePot( lv, PrepTime );
   }


// 6. collect data
   const int FluSg = (  Mis_CompareRealValue( PrepTime, amr->FluSgTime[lv][ amr->FluSg[lv] ], NULL, false )  )
                     ? amr->FluSg[lv] : 1-amr->FluSg[lv];
   const int PotSg = (  Mis_CompareRealValue( PrepTime, amr->PotSgTime[lv][ amr->PotSg[lv] ], NULL, false )  )
                     ? amr->PotSg[lv] : 1-amr->PotSg[lv];

// only send the patches changed by CPU if the wave function in the previous step is on GPU
   const int NBlockSend = ( GB_Dev.FaWave || GB_Dev.FaFluid ) ? GB.NPatch : NBlock;
   std::vector< std::pair<int,int> > BlkRange( 1, std::make_pair( 0, NBlockSend ) );

   if ( !PoiOnly )
   {
      const bool Loaded = (  ( UsePot || Restrict )  &&  LoadPsi( lv, PrepTime, PotSg, NBlockSend, Restrict, BlkRange )  );

      if ( SkipStale[lv]  &&  !Loaded )
         Aux_Error( ERROR_INFO, "wave function on GPU has been lost (lv %d) !!\n", lv );

      GB_Psi[lv].State = 0;
   }

   if ( !PoiOnly )
   for (size_t r=0; r<BlkRange.size(); r++)
   PackAndSend( GB_BLK, 3*BlockSize, BlkRange[r].first, BlkRange[r].second, [&]( const int B )
   {
      if ( B < GB.NPatch )
      {
         if ( amr->patch[FluSg][lv][B]->fluid != NULL )
            memcpy( h_Blk[B][0], amr->patch[FluSg][lv][B]->fluid[REAL], 2*BlockSize );   // assuming IMAG = REAL + 1

         if ( UsePot  &&  amr->patch[PotSg][lv][B]->pot != NULL )
            memcpy( h_Blk[B][2], amr->patch[PotSg][lv][B]->pot, BlockSize );

         if ( Restrict  &&  amr->patch[FluSg][lv][B]->fluid != NULL )
            memcpy( h_Blk[B][2], amr->patch[FluSg][lv][B]->fluid[DENS], BlockSize );
      }

      else
      {
         memcpy( h_Blk[B][0], GB.Psi[ B-GB.NPatch ], 2*BlockSize );

         if ( UsePot )
         memcpy( h_Blk[B][2], GB.Pot[ B-GB.NPatch ],   BlockSize );
      }
   } );

// wave function of the coarse patches: does not change during a step on the parent level
   static int    CrsPsi_lv = -1, CrsPsi_Version = -1;
   static long   CrsPsi_Counter = -1;
   static double CrsPsi_Time[2] = { -1.0, -1.0 };

   const bool SameCrsPsi = (  OPT__GHOST_BLOCK >= 3  &&  !NewSlot  &&  !PoiOnly  &&  !ELBDM_PotSync_IsCoarse( FaLv )  &&
                              CrsPsi_lv == lv  &&  CrsPsi_Version == SL.Version  &&  CrsPsi_Counter == AdvanceCounter[FaLv]  &&
                              CrsPsi_Time[0] == GB_Dev.CrsTime[0]  &&  CrsPsi_Time[1] == GB_Dev.CrsTime[1]  );
   const bool SendCrsPsi = ( !NoPsi  &&  !SameCrsPsi );

// only send one of the two times if the other is the same (synchronized levels) or not required (restriction)
   const bool OneCrsPsi  = (  CrsFluSg[0] == CrsFluSg[1]  ||  Restrict  );

#  pragma omp parallel
   {
#     pragma omp for schedule( static ) nowait
      for (int n=0; n<NSlot; n++)
      {
         const int PID = SL.PID[n];

         if ( n < NSlotPsi  &&  SendCrsPsi )
         for (int t=0; t<2; t++)
            if ( !OneCrsPsi  ||  t == IntTime )
            memcpy( h_CrsPsi[n][t], amr->patch[ CrsFluSg[t] ][FaLv][PID]->fluid[ ( GB_Dev.FaWave ) ? REAL : DENS ], 2*BlockSize );   // assuming PHAS = DENS + 1
      }

      if ( NewSlot )
      {
#     pragma omp for schedule( static ) nowait
      for (int t=0; t<GB.NPG; t++)
      {
         const int PID = amr->patch[0][lv][8*t]->father;

         for (int s=0; s<27; s++)
         {
            const int Sib = GB_SibID[s/9][s/3%3][s%3];

            h_Nbr[t][s] = Slot[ ( Sib == 999 ) ? PID : amr->patch[0][FaLv][PID]->sibling[Sib] ];
         }

         memcpy( h_Table + (size_t)t*GB_NTABLE, GB.Table + (size_t)t*GB_NTABLE, GB_NTABLE*sizeof(int) );
      }

#     pragma omp for schedule( static )
      for (int t=0; t<GB.NCF; t++)
      {
         const int PID = GB.CF_PID[t];

         h_CF[t][0] = Center[PID];
         h_CF[t][1] = GB.CF_Oct[t];
      }

#     pragma omp for schedule( static )
      for (int PID=0; PID<NCoarse; PID++)
      {
         if ( Center[PID] < 0 )  continue;

         for (int s=0; s<27; s++)
         {
            const int Sib    = GB_SibID[s/9][s/3%3][s%3];
            const int SibPID = ( Sib == 999 ) ? PID : amr->patch[0][FaLv][PID]->sibling[Sib];

            h_Nbr[ Center[PID] ][s] = ( SibPID < 0 ) ? -1 : Slot[SibPID];   // unnecessary siblings may not exist
         }
      }
      } // if ( NewSlot )
   } // OpenMP parallel region

   if ( Matrix != NULL )
   for (int n=0; n<PS1*GB_CRS_NXT; n++)   h_Matrix[n] = Matrix[n];

   for (int LocalID=0; LocalID<8; LocalID++)
      h_LocalPos[LocalID] =   TABLE_02( LocalID, 'x', 0, 1 ) + 2*TABLE_02( LocalID, 'y', 0, 1 )
                            + 4*TABLE_02( LocalID, 'z', 0, 1 );

// record the sandglasses for ELBDM_GhostBlock_SendDensityToGPU()
   for (int t=0; t<2; t++)    GB_Dev.CrsPotSg[t] = CrsPotSg[t];

   delete [] Slot;
   delete [] Center;


// 7. send data and compute the ghost blocks on GPU
   if ( SendCrsPsi  &&  !OneCrsPsi )
   CUAPI_GhostBlock_Send( GB_CRSPSI,   0, 4*NSlotPsi*BlockSize );
   if ( SendCrsPsi  &&   OneCrsPsi )
   CUAPI_GhostBlock_SendStride( GB_CRSPSI, 2*IntTime*BlockSize, 2*BlockSize, 4*BlockSize, NSlotPsi );
   if ( NewSlot )
   {
      CUAPI_GhostBlock_Send( GB_TABLE, 0, (size_t)GB.NPG*GB_NTABLE*sizeof(int) );
      CUAPI_GhostBlock_Send( GB_NBR,   0, (size_t)NCenter*27*sizeof(int) );
      CUAPI_GhostBlock_Send( GB_CF,    0, (size_t)GB.NCF*2*sizeof(int) );

      SL.Version = GridVersion;
   }

   if ( SendCrsPsi  ||  NoPsi )
   CrsPsi_lv      = ( NoPsi  ||  PoiOnly  ||  OneCrsPsi ) ? -1 : lv;
   CrsPsi_Version = SL.Version;
   CrsPsi_Counter = AdvanceCounter[FaLv];
   CrsPsi_Time[0] = GB_Dev.CrsTime[0];
   CrsPsi_Time[1] = GB_Dev.CrsTime[1];

// the potential is only required by the ghost blocks computed on GPU
// --> the potential without the correction of the kick will be sent separately
   if ( !PoiOnly  &&  ( GB_Dev.FaWave || GB_Dev.FaFluid )  &&  !Restrict )  SendCoarsePot( lv, 0 );

   CUAPI_GhostBlock_Send( GB_LOCALPOS, 0, 8*sizeof(int) );

   if ( !PoiOnly )
   CUAPI_GhostBlock_Interpolate( GB.NCF, GB.NPatch, IntTime, WN, GB_Dev.EtaDt, GB_Dev.Kin, OPT__ELBDM_KDK, WO, WN,
                                 ( OPT__POT_INT_SCHEME == INT_QUAD ), !NoPsi, false, !NoPsi && UsePot, GB_Dev.FaFluid );

   if ( !PoiOnly  &&  GB_Dev.FaFluid )    FixBadBlock( lv, CrsFluSg, WO, WN, false );

   GB_Dev.CrsFluSg[0] = CrsFluSg[0];
   GB_Dev.CrsFluSg[1] = CrsFluSg[1];

   if ( !PoiOnly  &&  !SkipStale[lv] )  CheckBlock( lv, PrepTime, FluSg, PotSg, UsePot, Restrict, BlkRange );

// the results of ELBDM_GhostBlock_Restrict() are not used by the Poisson solver
   if ( Restrict )   return true;

// store the density computed by the wave solver on GPU
   if ( !PoiOnly )
   {
      GhostBlock_StoreDens = (  OPT__GHOST_BLOCK >= 3  &&  OPT__SELF_GRAVITY  &&
                                CUAPI_GhostBlock_Allocate( GB_WAVEDENS, amr->NPatchComma[lv][1]*BlockSize, false )  );
      SL.NWaveDens         = ( GhostBlock_StoreDens ) ? amr->NPatchComma[lv][1] : -1;
      SL.DensCache         = CUAPI_GhostBlock_CacheVersion();

//    also keep the wave function for the next step
      GhostBlock_StorePsi  = (  GhostBlock_StoreDens  &&  UsePot  &&  OPT__ELBDM_KICK_CORR  &&  !ELBDM_REMOVE_MOTION_CM  &&
                                CUAPI_GhostBlock_Allocate( GB_WAVEPSI, 2*(size_t)amr->NPatchComma[lv][1]*BlockSize, false )  );

      if ( GhostBlock_StorePsi )
      {
         GhostBlockPsi_t &W = GB_Psi[lv];

         W.State = 1;
         W.N     = amr->NPatchComma[lv][1];
         W.Hash  = GetFlag( lv ).Hash;
         W.Cache = CUAPI_GhostBlock_CacheVersion();
         W.Dirty = GetFlag( lv ).Dirty;
      }
   }

   GB_Dev.Ready    = true;
   GB_Dev.PotReady = UsePot;
   GB_Dev.PoiOnly  = PoiOnly;
   GB_Dev.lv       = lv;
   GB_Dev.Time     = ( PoiOnly ) ? PoiTimeOld : PrepTime;

   return true;

#  else

   return false;

#  endif

} // FUNCTION : SendToGPU



bool ELBDM_GhostBlock_SendToGPU( const int lv, const double PrepTime, const bool UsePot )
{

   const bool Success = SendToGPU( lv, PrepTime, UsePot, NULL_REAL );

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( !Success  &&  SkipStale[lv] )  Aux_Error( ERROR_INFO, "cannot use the data on GPU (lv %d) !!\n", lv );

// store the results of the wave solver on CPU if GPU cannot keep them
   if ( !Success  ||  !GhostBlock_StorePsi  ||  !GhostBlock_StoreDens )    SkipNow[lv] = false;

   GhostBlock_SkipOut = SkipNow[lv];
#  endif

   return Success;

} // FUNCTION : ELBDM_GhostBlock_SendToGPU



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_RecordKick
// Description :  Record the second half-kick applied by CPU to the wave function in all real patches
//
// Note        :  1. GPU will repeat it at the beginning of the next step (see LoadPsi())
//                2. Must be invoked right after the kick
//
// Parameter   :  lv     : Target level
//                Time_t : Physical time of the wave function and potential
//                dt     : Time interval of the kick
//                PotSg  : Sandglass of the potential
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_RecordKick( const int lv, const double Time_t, const double dt, const int PotSg )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   GhostBlockPsi_t &W = GB_Psi[lv];

   if ( W.State == 1  &&  OPT__ELBDM_KICK_CORR )
   {
      W.State  = 2;
      W.Time   = Time_t;
      W.KickDt = dt;
      W.KickC  = ELBDM_KickCorr_GetCoeff( lv, PotSg );
   }

   else
      W.State  = 0;
#  endif

} // FUNCTION : ELBDM_GhostBlock_RecordKick



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_RecordPot
// Description :  Set the version of the results of the Poisson solver kept on GPU
//
// Note        :  1. Do nothing if the last solution is not on GPU
//                2. Version = 0 --> only forget the results without a version
//                3. Estimated: real patches set by CPU instead of the Poisson solver. Patches neither solved nor estimated are
//                   not required until their version changes again (see UpdateFar() in ELBDM_PotSync.cpp)
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_RecordPot( const int lv, const int Mode, const long Version, const std::vector<int> *Estimated )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   GhostBlockPot_t &P = GB_Pot[lv];

   for (int m=( Mode == 1 )?0:1; m<( ( Mode == 1 )?1:GB_NSLOT ); m++)
   {
      if ( !P.Pending[m] )    continue;

      P.Pending[m] = false;
      P.Extra  [m].clear();

      if ( Version != 0 )
      {
         P.RealEpoch[m] = Version;

         if ( Estimated != NULL )   P.Extra[m] = *Estimated;
      }
   }
#  endif

} // FUNCTION : ELBDM_GhostBlock_RecordPot



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_UpdatePot
// Description :  CPU has changed the potential in the target real patches
//
// Note        :  The other patches kept on GPU remain valid
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_UpdatePot( const int lv, const int Mode, const long OldVersion, const long NewVersion, const std::vector<int> &Changed )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   GhostBlockPot_t &P = GB_Pot[lv];
   const int Slot     = FindPot( lv, Mode, OldVersion );

   if ( Slot < 0 )   return;

   std::vector<int> All;

   std::set_union( P.Extra[Slot].begin(), P.Extra[Slot].end(), Changed.begin(), Changed.end(), std::back_inserter( All ) );

   P.Extra    [Slot].swap( All );
   P.RealEpoch[Slot] = NewVersion;
#  endif

} // FUNCTION : ELBDM_GhostBlock_UpdatePot



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_BeginStep / EndStep / SkipHost / HostStale
// Description :  Check whether the results of a step are only required by GPU
//
// Note        :  1. On the finest level, the wave function and potential are only required by the next step on the same level,
//                   except for the last step before synchronizing with the parent level
//                   --> OPT__GHOST_BLOCK = 3 with OPT__ELBDM_KICK_CORR has all data on GPU already
//                   --> do not send them back to CPU, do not store them in patches, and do not apply the kick with CPU
//                2. Fluxes across the coarse-fine boundaries are still stored on CPU in every step
//                3. Only for a single MPI rank
//                4. Can be disabled by the environment variable GAMER_SKIP_HOST=0
//                5. SkipHost() : true --> results of the current  step are not stored on CPU
//                   HostStale(): true --> results of the previous step have not been stored on CPU
//
// Parameter   :  lv      : Target level
//                TimeNew : Physical time at the end of the step
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_BeginStep( const int lv, const double TimeNew )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   static const bool Disabled = (  getenv( "GAMER_SKIP_HOST" ) != NULL  &&  atoi( getenv( "GAMER_SKIP_HOST" ) ) == 0  );

   SkipNow[lv] = false;

   if ( Disabled  ||  lv == 0  ||  MPI_NRank != 1  ||  OPT__GHOST_BLOCK < 3  ||  !OPT__ELBDM_KICK_CORR  ||  !OPT__ELBDM_KDK  ||
        !ELBDM_GhostBlock_Enabled( lv )  ||  lv <= OPT__POT_SYNC_LV  ||  ELBDM_REMOVE_MOTION_CM  ||  OPT__RESET_FLUID  ||
        ELBDM_POT_OFFSET != 0.0  ||  OPT__EXT_POT  ||  Poi_UserWorkBeforePoisson_Ptr != NULL  ||
        Mis_UserWorkBeforeNextLevel_Ptr != NULL  ||  Mis_UserWorkBeforeNextSubstep_Ptr != NULL )   return;

// no finer level
   if ( lv != TOP_LEVEL  &&  NPatchTotal[lv+1] > 0 )  return;

// synchronized with the parent level after this step
   if (  TimeNew >= Time[lv-1]  ||  Mis_CompareRealValue( TimeNew, Time[lv-1], NULL, false )  )    return;

// create finer patches after this step
   if ( lv < MAX_LEVEL  &&  ( AdvanceCounter[lv] + 1 ) % REGRID_COUNT == 0 )  return;

   SkipNow[lv] = true;
#  endif

} // FUNCTION : ELBDM_GhostBlock_BeginStep



void ELBDM_GhostBlock_EndStep( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   SkipStale[lv]      = SkipNow[lv];
   SkipNow  [lv]      = false;
   GhostBlock_SkipOut = false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_EndStep



bool ELBDM_GhostBlock_SkipHost( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   return SkipNow[lv];
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_SkipHost



bool ELBDM_GhostBlock_HostStale( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   return SkipStale[lv];
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_HostStale



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_CancelSkip
// Description :  Copy all data only stored on GPU to CPU when the Poisson equation cannot be solved on GPU
//
// Note        :  1. Very rare: not enough GPU memory
//                2. The wave function does not include the second half-kick yet
//
// Parameter   :  lv       : Target level
//                PotSgNew : Sandglass of the potential to be computed
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_CancelSkip( const int lv, const int PotSgNew )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( !SkipNow[lv] )  return;

   const int NReal = amr->NPatchComma[lv][1];
   const int FluSg = amr->FluSg[lv];

   CUAPI_GhostBlock_SetLevel( lv );

// 1. wave function and density
   real (*Psi)[2][ CUBE(PS1) ] = new real [ MAX( NReal, 1 ) ][2][ CUBE(PS1) ];

   CUAPI_GhostBlock_Receive( GB_WAVEPSI, NReal*sizeof(Psi[0]), Psi );

#  pragma omp parallel for schedule( static )
   for (int PID=0; PID<NReal; PID++)
   {
      real *Fluid[3];
      for (int v=0; v<3; v++)    Fluid[v] = amr->patch[FluSg][lv][PID]->fluid[v][0][0];

      for (int t=0; t<CUBE(PS1); t++)
      {
         Fluid[REAL][t] = Psi[PID][0][t];
         Fluid[IMAG][t] = Psi[PID][1][t];
         Fluid[DENS][t] = SQR( Psi[PID][0][t] ) + SQR( Psi[PID][1][t] );
      }
   }

   delete [] Psi;

// 2. potential
// --> Phi at the old time has been overwritten and is not required anymore when solving Psi
   const bool NoOldPhi = ( ELBDM_KickCorr_Mode == 2 );

   for (int Sg=0; Sg<2; Sg++)
   {
      for (int Mode=1; Mode<=2; Mode++)
      {
         if ( Mode == 1  &&  Sg != PotSgNew  &&  NoOldPhi )   continue;

         if (  ELBDM_KickCorr_HostValid( lv, Sg, Mode )  )  continue;

         real *Host = const_cast<real*>( ELBDM_KickCorr_GetArray( lv, Sg, Mode ) );

         if (  Host != NULL  &&
               !ELBDM_GhostBlock_Download( lv, Mode, ELBDM_KickCorr_GetRealEpoch( lv, Sg, Mode ), Host )  &&  Sg != PotSgNew  )
            Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d, Sg %d, Mode %d) !!\n", lv, Sg, Mode );
      }

      const real *Phi = ELBDM_KickCorr_GetArray( lv, Sg, 1 );
      const real *Cor = ELBDM_KickCorr_GetArray( lv, Sg, 2 );

//    pot[] at the new time will be set by ELBDM_KickCorr_Solve()
      if ( Sg == PotSgNew  ||  !SkipStale[lv]  ||  NoOldPhi  ||  Phi == NULL  ||  Cor == NULL )  continue;

      const real C = (real)ELBDM_KickCorr_GetCoeff( lv, Sg );

#     pragma omp parallel for schedule( static )
      for (int PID=0; PID<NReal; PID++)
      {
         real *Pot = amr->patch[Sg][lv][PID]->pot[0][0];

         for (int t=0; t<CUBE(PS1); t++)
            Pot[t] = Phi[ (size_t)PID*CUBE(PS1) + t ] - C*Cor[ (size_t)PID*CUBE(PS1) + t ];
      }
   }

   ELBDM_KickCorr_SetHostValid( lv );

   SkipNow  [lv] = false;
   SkipStale[lv] = false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_CancelSkip



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_KeepPsi / Extrapolate / Download / MaxPot
// Description :  Set the versions of Psi that must be kept on GPU /
//                Compute Psi of all real patches from the solutions at two earlier times (see ELBDM_KickCorr_Solve()) /
//                Copy Phi (Mode = 1) or Psi (Mode = 2) in all real patches to CPU /
//                Return the maximum potential on the target level (same as GetMaxPot())
//
// Return      :  Extrapolate/Download: false --> the data are not on GPU
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_KeepPsi( const int lv, const long Version0, const long Version1 )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   GB_Pot[lv].Keep[0] = Version0;
   GB_Pot[lv].Keep[1] = Version1;
#  endif

} // FUNCTION : ELBDM_GhostBlock_KeepPsi



bool ELBDM_GhostBlock_Extrapolate( const int lv, const long Version1, const long Version0, const real Weight, const long VersionNew, real *Host )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   GhostBlockPot_t &P = GB_Pot[lv];
   const int NReal    = amr->NPatchComma[lv][1];
   const int Slot1    = FindPot( lv, 2, Version1 );
   const int Slot0    = FindPot( lv, 2, Version0 );

   if ( OPT__GHOST_BLOCK < 3  ||  Slot1 < 0  ||  Slot0 < 0  ||  !P.Extra[Slot1].empty()  ||  !P.Extra[Slot0].empty() )  return false;

   CUAPI_GhostBlock_SetLevel( lv );

   ELBDM_GhostBlock_KeepPsi( lv, Version1, Version0 );

   const int Slot = FreeSlot( lv );

   if ( !AllocatePot( lv, Slot ) )  return false;

   CUAPI_GhostBlock_Extrapolate( GB_LVPHI+Slot, GB_LVPHI+Slot1, GB_LVPHI+Slot0, Weight, NReal );

   P.Extra    [Slot].clear();
   P.Epoch    [Slot] = 0;
   P.RealEpoch[Slot] = VersionNew;
   P.Pending  [Slot] = false;

   if ( Host != NULL )  CUAPI_GhostBlock_Receive( GB_LVPHI+Slot, (size_t)NReal*CUBE(PS1)*sizeof(real), Host );

   return true;

#  else

   return false;

#  endif

} // FUNCTION : ELBDM_GhostBlock_Extrapolate



bool ELBDM_GhostBlock_Download( const int lv, const int Mode, const long Version, real *Host )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   const int Slot = FindPot( lv, Mode, Version );

   if ( Slot < 0  ||  !GB_Pot[lv].Extra[Slot].empty() )  return false;

   CUAPI_GhostBlock_SetLevel( lv );
   CUAPI_GhostBlock_Receive( GB_LVPHI+Slot, (size_t)amr->NPatchComma[lv][1]*CUBE(PS1)*sizeof(real), Host );

   return true;

#  else

   return false;

#  endif

} // FUNCTION : ELBDM_GhostBlock_Download



real ELBDM_GhostBlock_MaxPot( const int lv )
{

   real MaxPot = (real)0.0;

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   const int NReal = amr->NPatchComma[lv][1];
   const int PotSg = amr->PotSg[lv];
   const int Slot0 = FindPot( lv, 1, ELBDM_KickCorr_GetRealEpoch( lv, PotSg, 1 ) );
   const int Slot  = FindPot( lv, 2, ELBDM_KickCorr_GetRealEpoch( lv, PotSg, 2 ) );

   if ( Slot0 < 0  ||  Slot < 0  ||  !CUAPI_GhostBlock_Allocate( GB_MAXPOT, NReal*sizeof(real) ) )
      Aux_Error( ERROR_INFO, "potential on GPU has been lost (lv %d) !!\n", lv );

   CUAPI_GhostBlock_SetLevel( lv );
   CUAPI_GhostBlock_MaxPot( GB_LVPHI+Slot, (real)ELBDM_KickCorr_GetCoeff( lv, PotSg ), NReal );

   const real *h_Max = (real *)CUAPI_GhostBlock_Host( GB_MAXPOT );

   for (int PID=0; PID<NReal; PID++)   MaxPot = MAX( MaxPot, h_Max[PID] );
#  endif

   return MaxPot;

} // FUNCTION : ELBDM_GhostBlock_MaxPot



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_ResetPsi
// Description :  Do not reuse the wave function on GPU after it has been changed on CPU
//
// Note        :  1. After the restriction to the parent level, no patches on GPU are supposed to change until the next step
//                2. lv < 0 --> reset all levels no matter when their wave functions were stored
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_ResetPsi( const int lv )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( lv < 0 )
      for (int l=0; l<NLEVEL; l++)     GB_Psi[l].State = 0;

   else if ( GB_Psi[lv].State == 3 )   GB_Psi[lv].State = 0;
#  endif

} // FUNCTION : ELBDM_GhostBlock_ResetPsi



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_Restrict
// Description :  Restrict all patch groups on the target level to their father patches on GPU
//
// Note        :  1. For OPT__GHOST_BLOCK = 3 and OPT__RESTRICT_GHOST = 2. See ELBDM_RestrictGhostZone()
//                2. ELBDM_GhostBlock_SetTable() must be invoked in advance
//                3. The wave function sent here will be reused by the next step on this level
//
// Parameter   :  lv       : Target level (sons)
//                PrepTime : Target time
//                UseDens  : Use the density stored in the patches instead of the square of the wave function
//                FaWave   : Whether the father level uses the wave scheme
//                Result   : Results [patch group][3][8^3]; see CUFLU_ELBDM_GhostBlock_Restrict()
//
// Return      :  false --> use CPU instead
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_Restrict( const int lv, const double PrepTime, const bool UseDens, const bool FaWave, const real *&Result )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   if ( OPT__GHOST_BLOCK < 3 )   return false;

   const int    NPG       = GhostBlock[lv].NPG;
   const int    NReal     = amr->NPatchComma[lv][1];
   const size_t BlockSize = CUBE(PS1)*sizeof(real);

   if (  !CUAPI_GhostBlock_Allocate( GB_RESTRICT, (size_t)3*NPG*BlockSize )  )      return false;
   if (  !SendToGPU( lv, PrepTime, false, NULL_REAL, true )  )                      return false;

   if (  OPT__ELBDM_KICK_CORR  &&  !ELBDM_REMOVE_MOTION_CM  &&
         CUAPI_GhostBlock_Allocate( GB_WAVEPSI, 2*(size_t)NReal*BlockSize, false )  )
   {
      GhostBlockPsi_t &W = GB_Psi[lv];

      CUAPI_GhostBlock_StorePsi( NReal );

      W.State = 3;
      W.N     = NReal;
      W.Hash  = GetFlag( lv ).Hash;
      W.Cache = CUAPI_GhostBlock_CacheVersion();
      W.Time  = PrepTime;
   }

   CUAPI_GhostBlock_Restrict( NPG, GhostBlock[lv].NPatch, UseDens, FaWave );

   Result = (real*)CUAPI_GhostBlock_Host( GB_RESTRICT );

   return true;

#  else

   return false;

#  endif

} // FUNCTION : ELBDM_GhostBlock_Restrict



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_OnGPU
// Description :  Check whether the data of the target level and time are available on GPU
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_OnGPU( const int lv, const double PrepTime )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
   return ( GB_Dev.Ready  &&  GB_Dev.lv == lv  &&  GB_Dev.Time == PrepTime );
#  else
   return false;
#  endif

} // FUNCTION : ELBDM_GhostBlock_OnGPU



#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
//-------------------------------------------------------------------------------------------------------
// Function    :  PrepareDensity
// Description :  Compute the density of all ghost blocks next to a fluid level
//
// Note        :  1. Only for the Poisson solver. Same interpolation scheme as in ELBDM_GhostBlock_PreparePsi() on wave levels and as
//                   in the Poisson solver without ghost blocks on fluid levels
//
// Parameter   :  lv      : Target level
//                Time_t  : Target time
//                FluidLv : Whether the target level uses the fluid scheme
//                Dens    : Array to store the results
//-------------------------------------------------------------------------------------------------------
static void PrepareDensity( const int lv, const double Time_t, const bool FluidLv, real Dens[][ CUBE(PS1) ] )
{

   const GhostBlock_t &GB = GhostBlock[lv];
   const int FaLv = lv - 1;
   const int Sg0  = amr->FluSg[FaLv];
   const IntScheme_t IntScheme = ( FluidLv ) ? OPT__RHO_INT_SCHEME : OPT__FLU_INT_SCHEME;
   bool IntTime;
   int  Sg, Sg_IntT;
   real Weighting, Weighting_IntT;

   SetTempIntPara( FaLv, Sg0, Time_t, amr->FluSgTime[FaLv][Sg0], amr->FluSgTime[FaLv][1-Sg0], IntTime, Sg, Sg_IntT,
                   Weighting, Weighting_IntT );

// OPT__POT_SYNC_SKIP: only prepare the blocks required by the target patch groups
   std::vector<char> Required;

   if ( ELBDM_GhostBlock_Subset != NULL )
   {
      Required.assign( GB.NCF, 0 );

      for (size_t t=0; t<ELBDM_GhostBlock_Subset->size(); t++)
      for (int n=0; n<GB_NTABLE; n++)
      {
         const int Block = GB.Table[ (long)( (*ELBDM_GhostBlock_Subset)[t]/8 )*GB_NTABLE + n ];
         if ( Block >= GB.NPatch )  Required[ Block-GB.NPatch ] = 1;
      }
   }

#  pragma omp parallel for schedule( runtime )
   for (int t=0; t<GB.NCF; t++)
   {
      if ( !Required.empty()  &&  !Required[t] )   continue;

      const bool Mono[1] = { true };
      real Crs[ CUBE(GB_CRS_NXT) ], Crs_IntT[ CUBE(GB_CRS_NXT) ], Safe[ CUBE(PS1) ];

      GatherCoarse( FaLv, GB.CF_PID[t], GB.CF_Oct[t], Sg, DENS, Crs );

      if ( IntTime )
      {
         GatherCoarse( FaLv, GB.CF_PID[t], GB.CF_Oct[t], Sg_IntT, DENS, Crs_IntT );

         for (int n=0; n<CUBE(GB_CRS_NXT); n++)    Crs[n] = Weighting*Crs[n] + Weighting_IntT*Crs_IntT[n];
      }

      InterpolateBlock( Crs, Dens[t], 1, IntScheme, Mono );

//    replace unphysical results by monotonic interpolation (see InterpolateGhostZone())
      bool Bad = false;
      for (int n=0; n<CUBE(PS1); n++)  if (  !( Dens[t][n] >= (real)0.0 )  )   Bad = true;

      if ( Bad )
      {
         InterpolateBlock( Crs, Safe, 1, INT_CQUAD, Mono );

         for (int n=0; n<CUBE(PS1); n++)
            if (  !( Dens[t][n] >= (real)0.0 )  )  Dens[t][n] = ( Safe[n] >= (real)0.0 ) ? Safe[n] : (real)0.0;
      }
   } // for (int t=0; t<GB.NCF; t++)

} // FUNCTION : PrepareDensity
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



//-------------------------------------------------------------------------------------------------------
// Function    :  FindRequired
// Description :  Find the patches and ghost blocks required for updating the patch groups in ELBDM_GhostBlock_Subset
//
// Note        :  1. Only the blocks in the block tables of these groups are accessed by the Poisson solver
//                2. Ghost block t is stored in the element NPatch+t
//
// Parameter   :  lv       : Target level
//                Required : Whether each block is required (output)
//                Range    : List of [first block, end block) covering all required blocks, for transferring data to GPU (output)
//                           --> Neighboring ranges are merged to reduce the number of transfers
//-------------------------------------------------------------------------------------------------------
static void FindRequired( const int lv, std::vector<char> &Required, std::vector< std::pair<int,int> > &Range )
{

   const GhostBlock_t &GB = GhostBlock[lv];
   const int MaxGap = 64;
   const int NBlock = GB.NPatch + GB.NCF;

   Required.assign( NBlock, 0 );
   Range.clear();

#  pragma omp parallel for schedule( static )
   for (int t=0; t<(int)ELBDM_GhostBlock_Subset->size(); t++)
   {
      const int *Table = GB.Table + (long)( (*ELBDM_GhostBlock_Subset)[t]/8 )*GB_NTABLE;

      for (int n=0; n<GB_NTABLE; n++)
         if ( Table[n] >= 0  &&  Table[n] < NBlock )
#           pragma omp atomic write
            Required[ Table[n] ] = 1;
   }

   for (int B=0; B<NBlock; B++)
   {
      if ( !Required[B] )   continue;

      if ( Range.empty()  ||  B - Range.back().second > MaxGap )   Range.push_back( std::make_pair( B, B+1 ) );
      else                                                         Range.back().second = B + 1;
   }

} // FUNCTION : FindRequired



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_SendDensityToGPU
// Description :  Send the updated density to GPU for the matrix Poisson solver (POT_STENCIL_ORDER = 6)
//
// Note        :  1. The other required data, namely, the potential at the beginning of the step and the coarse patches, are on GPU
//                   already since ELBDM_GhostBlock_SendToGPU() has been invoked for the fluid solver in the same step
//
// Parameter   :  lv      : Target level
//                TimeNew : Time of the density
//                TimeOld : Beginning of the step
//
// Return      :  false --> data not available
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_SendDensityToGPU( const int lv, const double TimeNew, const double TimeOld )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )

   if ( OPT__GHOST_BLOCK < 2 )   return false;

   real WO0, WN0, WO1, WN1;
   int  IntTime;

// data sent for the fluid solver, or for the first Poisson equation of OPT__ELBDM_KICK_CORR
   if (  !ELBDM_GhostBlock_OnGPU( lv, TimeOld )  ||  !GB_Dev.PotReady  ||
         ( IntTime = GetWeight( TimeNew, WO0, WN0 ) ) < 0  ||  GetWeight( TimeOld, WO1, WN1 ) < 0  )
   {
//    OPT__POT_SYNC_LV: the data on the parent level at the new time were not available for the fluid solver
      if ( !GhostBlock[lv].TableReady )   ELBDM_GhostBlock_SetTable( lv );

      if (  !SendToGPU( lv, TimeNew, true, TimeOld )  )  return false;

      IntTime = GetWeight( TimeNew, WO0, WN0 );
      GetWeight( TimeOld, WO1, WN1 );
   }

   const GhostBlock_t &GB = GhostBlock[lv];
   const size_t BlockSize = CUBE(PS1)*sizeof(real);
   const int    FluSg     = amr->FluSg[lv];

   if (  !Mis_CompareRealValue( TimeNew, amr->FluSgTime[lv][FluSg], NULL, false )  )    return false;

// ghost blocks next to a fluid level
// --> only the density is required on fluid levels and in the middle of a step on wave levels (OPT__POT_SYNC_SKIP)
#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   const bool FluidLv  = !amr->use_wave_flag[lv];
#  else
   const bool FluidLv  = false;
#  endif
   const bool OnGPU    = ( GB_Dev.FaWave  ||  GB_Dev.FaFluid );
   const bool DensOnly = ( OPT__GHOST_BLOCK >= 3  &&  !OnGPU  &&  ( FluidLv || ELBDM_GhostBlock_Subset != NULL )  );

   if ( !OnGPU  &&  !DensOnly  &&  !ELBDM_GhostBlock_PreparePsi( lv, TimeNew ) )  return false;

// OPT__ELBDM_KICK_CORR: the potential includes the correction and must be sent again
//    PoiOnly: the original potential has not been sent
   const bool KickCorr = ( ELBDM_KickCorr_Mode != 0  ||  GB_Dev.PoiOnly );
   const bool Correct  = ( ELBDM_KickCorr_Mode == 2 );

   if ( KickCorr  &&  !CUAPI_GhostBlock_Allocate( GB_OLDPOT, GB.NPatch*BlockSize ) )
   {
      WarnMemory( lv, GB.NPatch+GB.NCF );
      return false;
   }

   real (*h_Dens)[ CUBE(PS1) ] = (real (*)[ CUBE(PS1) ])CUAPI_GhostBlock_Host( GB_DENS );

// only send the required patches when updating a part of all patch groups
   static std::vector<char> Required;
   static std::vector< std::pair<int,int> > Range;

   const bool UseSubset = ( OPT__GHOST_BLOCK >= 3  &&  ELBDM_GhostBlock_Subset != NULL  &&  !Correct );

   if ( UseSubset )  FindRequired( lv, Required, Range );
   else
   {
      Range.clear();
      Range.push_back( std::make_pair( 0, GB.NPatch+GB.NCF ) );
   }

   if ( DensOnly  &&  !Correct )    PrepareDensity( lv, TimeNew, FluidLv, h_Dens + GB.NPatch );

// --> density of the ghost blocks next to a wave level will be computed by GPU
   const int NBlockSend = ( OnGPU && !Correct ) ? GB.NPatch : GB.NPatch+GB.NCF;

// density computed by the wave solver is on GPU already except for the refined patches (see ELBDM_CoveredDensity() and
// ELBDM_PotSync_Solve()) and buffer patches
   GhostBlockSlot_t &SL = GB_Slot[lv];
   std::vector< std::pair<int,int> > DensRange = Range;

   if ( ELBDM_GhostBlock_Subset == NULL  &&  !Correct )
   {
      const int NReal = amr->NPatchComma[lv][1];

      if ( OPT__GHOST_BLOCK >= 3  &&  SL.NWaveDens == NReal  &&
            SL.DensCache == CUAPI_GhostBlock_CacheVersion() )
      {
         CUAPI_GhostBlock_Copy( GB_DENS, GB_WAVEDENS, 0, 1, NReal, BlockSize );

         DensRange.clear();

         const std::vector<char> &Son = GetFlag( lv ).Son;

         for (int PID=0; PID<NReal; PID++)
         {
            if ( !Son[PID] )  continue;

            if ( DensRange.empty()  ||  PID - DensRange.back().second > 8 )   DensRange.push_back( std::make_pair( PID, PID+1 ) );
            else                                                              DensRange.back().second = PID + 1;
         }

         DensRange.push_back( std::make_pair( NReal, GB.NPatch+GB.NCF ) );
      }

      SL.NWaveDens = -1;
   }

// density of the real patches has not been stored on CPU
   if ( SkipNow[lv]  &&  !Correct  &&  DensRange[0].first < amr->NPatchComma[lv][1] )   return false;

   for (size_t t=0; t<DensRange.size(); t++)
      PackAndSend( GB_DENS, BlockSize, MIN( DensRange[t].first, NBlockSend ), MIN( DensRange[t].second, NBlockSend ), [&]( const int B )
      {
         if ( Correct )
            memcpy( h_Dens[B], ELBDM_KickCorr_Block[B], BlockSize );

         else if ( B < GB.NPatch )
         {
            if (  amr->patch[FluSg][lv][B]->fluid != NULL  &&  ( !UseSubset || Required[B] )  )
               memcpy( h_Dens[B], amr->patch[FluSg][lv][B]->fluid[DENS], BlockSize );
         }

         else if ( !DensOnly )
         {
            const real *R = GB.Psi[ B-GB.NPatch ][0];
            const real *I = GB.Psi[ B-GB.NPatch ][1];

            for (int n=0; n<CUBE(PS1); n++)  h_Dens[B][n] = SQR( R[n] ) + SQR( I[n] );
         }
      } );

   if ( !Correct )
   CUAPI_GhostBlock_Interpolate( GB.NCF, GB.NPatch, IntTime, WN0, GB_Dev.EtaDt, GB_Dev.Kin, OPT__ELBDM_KDK, WO0, WN0, false,
                                 false, OnGPU, false, GB_Dev.FaFluid );

   if ( !Correct  &&  GB_Dev.FaFluid )    FixBadBlock( lv, GB_Dev.CrsFluSg, WO0, WN0, true );

   if ( KickCorr )
   {
//    --> must be done after CUAPI_GhostBlock_Interpolate(), which has finished using the original potential
      real (*h_OldPot)   [ CUBE(PS1) ] = (real (*)   [ CUBE(PS1) ])CUAPI_GhostBlock_Host( GB_OLDPOT );

      const int PotSg = (  Mis_CompareRealValue( TimeOld, amr->PotSgTime[lv][ amr->PotSg[lv] ], NULL, false )  )
                        ? amr->PotSg[lv] : 1-amr->PotSg[lv];

//    --> transfer the data directly if they are stored in a single array
      if (  ELBDM_KickCorr_Mode == 0  ||  !SendOldPot( lv, PotSg, ELBDM_KickCorr_Mode, Range )  )
      for (size_t t=0; t<Range.size(); t++)
         PackAndSend( GB_OLDPOT, BlockSize, MIN( Range[t].first, GB.NPatch ), MIN( Range[t].second, GB.NPatch ), [&]( const int PID )
         {
            real Work[ CUBE(PS1) ];

            if (  amr->patch[PotSg][lv][PID]->pot != NULL  &&  ( !UseSubset || Required[PID] )  )
               memcpy( h_OldPot[PID], ELBDM_KickCorr_GetPot( lv, PotSg, PID, Work ), BlockSize );
         } );

      SendCoarsePot( lv, ELBDM_KickCorr_Mode );
   }

// all streams of the Poisson solver use the arrays sent above by a single stream
// --> must wait for the end of these transfers since different streams are not synchronized with each other
   CUAPI_Synchronize();

   GhostBlock_OldPot     = KickCorr;
   GhostBlock_NPatch     = GB.NPatch;
   GhostBlock_PotPara[0] = WO0;
   GhostBlock_PotPara[1] = WN0;
   GhostBlock_PotPara[2] = WO1;
   GhostBlock_PotPara[3] = WN1;
   GhostBlock_PotPara[4] = AveDensity_Init;

   return true;

#  else

   return false;

#  endif

} // FUNCTION : ELBDM_GhostBlock_SendDensityToGPU



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_Poisson
// Description :  Solve the Poisson equation with the matrix Poisson solver entirely on GPU
//
// Note        :  1. For OPT__GHOST_BLOCK = 3. Invoked by Poi_MatrixSolver()
//                2. Each patch is only sent once, and only the potential inside the patches is sent back
//                3. Also support fluid levels
//                4. OPT__ELBDM_KICK_CORR: the source term of the second Poisson equation (ELBDM_KickCorr_Mode = 2) is computed on
//                   GPU as well. It relies on the data sent for the first Poisson equation. The buffer patches must have been updated
//                   in between.
//                5. All ranks return the same value
//
// Parameter   :  lv         : Target level
//                TimeNew    : Target time
//                TimeOld    : Time of the potential in the previous step
//                SaveSg_Pot : Sandglass to store the potential
//                Const      : (Coefficient in front of the RHS in the Poisson eq.)*dh^2
//
// Return      :  false --> not applicable; nothing has been done
//-------------------------------------------------------------------------------------------------------
bool ELBDM_GhostBlock_Poisson( const int lv, const double TimeNew, const double TimeOld, const int SaveSg_Pot, const double Const )
{

#  if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK  &&  RHO_NXT == 16  &&  !defined PARTICLE )

   if ( OPT__GHOST_BLOCK < 3  ||  !IsEnabled( lv, true )  ||  OPT__EXT_POT )   return false;

   const bool   KickCorr  = ( ELBDM_KickCorr_Mode == 2 );
   const size_t BlockSize = CUBE(PS1)*sizeof(real);
   const int    NReal     = amr->NPatchComma[lv][1];
   const std::vector<int> *Subset = ELBDM_GhostBlock_Subset;

   GhostBlockSlot_t &SL = GB_Slot[lv];
   int Success, Success_AllRank;


// 1. send data to GPU
   if ( !KickCorr )
      Success = ELBDM_GhostBlock_SendDensityToGPU( lv, TimeNew, TimeOld );
   else
      Success = ( GB_Dev.Ready  &&  GB_Dev.lv == lv  &&  GB_Dev.NewPotLv == lv  &&  GB_Dev.NewPotTime == TimeNew  &&  Subset == NULL );

   const GhostBlock_t &GB = GhostBlock[lv];
   const int NPG = ( Subset == NULL ) ? NReal/8 : Subset->size();

   const int SendSuccess = Success;

   Success = Success  &&  CUAPI_GhostBlock_Allocate( GB_GROUP,  (size_t)NPG*sizeof(int) )
                      &&  CUAPI_GhostBlock_Allocate( GB_NEWPOT, GB.NPatch*BlockSize )
                      &&  CUAPI_GhostBlock_Allocate( GB_RHO,    (size_t)8*GB_NPG_BATCH*CUBE(RHO_NXT)*sizeof(real), false );
   if ( KickCorr )
   Success = Success  &&  CUAPI_GhostBlock_Allocate( GB_KICKSRC, ( GB.NPatch + GB.NCF )*BlockSize, false )
                      &&  CUAPI_GhostBlock_Allocate( GB_CRSDENS, SL.NSlot*BlockSize )
                      &&  CUAPI_GhostBlock_Allocate( GB_BLKNBR,  (size_t)GB.NPatch*27*sizeof(int) )
                      &&  CUAPI_GhostBlock_Allocate( GB_BLKLIST, (size_t)( GB.NPatch + GB.NCF )*sizeof(int) );

   if ( SendSuccess  &&  !Success )    WarnMemory( lv, GB.NPatch+GB.NCF );

   MPI_Allreduce( &Success, &Success_AllRank, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD );

   if ( !Success_AllRank )
   {
      GB_Dev.Ready = false;
      return false;
   }

   int *h_Group = (int *)CUAPI_GhostBlock_Host( GB_GROUP );
   for (int t=0; t<NPG; t++)  h_Group[t] = ( Subset == NULL ) ? t : (*Subset)[t]/8;

   CUAPI_GhostBlock_Send( GB_GROUP, 0, (size_t)NPG*sizeof(int) );


// 2. source term of the correction
   if ( KickCorr )
   {
      const int FaLv = lv - 1;

//    2-1. sibling patches of all patches adjacent to real patches (including themselves)
//         --> see the note of ELBDM_KickCorr_PrepareBlock()
      if ( SL.BlkVersion != GridVersion )
      {
         int  (*h_BlkNbr)[27] = (int (*)[27])CUAPI_GhostBlock_Host( GB_BLKNBR  );
         int   *h_BlkList     = (int  *     )CUAPI_GhostBlock_Host( GB_BLKLIST );
         char  *Valid         = new char [ MAX( GB.NPatch, 1 ) ];

#        pragma omp parallel
         {
#           pragma omp for schedule( static )
            for (int PID=0; PID<GB.NPatch; PID++)  Valid[PID] = ( PID < NReal );

#           pragma omp for schedule( static )
            for (int PID=0; PID<NReal; PID++)
            for (int s=0; s<26; s++)
            {
               const int SibPID = amr->patch[0][lv][PID]->sibling[s];

               if ( SibPID >= NReal )
#              pragma omp atomic write
               Valid[SibPID] = 1;
            }

#           pragma omp for schedule( static )
            for (int PID=0; PID<GB.NPatch; PID++)
            for (int c=0; c<27; c++)
            {
               const int Sib    = GB_SibID[c/9][c/3%3][c%3];
               const int SibPID = ( Sib == 999 ) ? PID : amr->patch[0][lv][PID]->sibling[Sib];

               h_BlkNbr[PID][c] = ( SibPID >= 0  &&  Valid[SibPID] ) ? SibPID : ( PID < NReal ) ? -1 : -2;
            }
         }

         SL.NBlkList = 0;
         for (int B=0; B<GB.NPatch+GB.NCF; B++)    if ( B >= GB.NPatch  ||  Valid[B] )   h_BlkList[ SL.NBlkList ++ ] = B;

         delete [] Valid;

         CUAPI_GhostBlock_Send( GB_BLKNBR,  0, (size_t)GB.NPatch*27*sizeof(int) );
         CUAPI_GhostBlock_Send( GB_BLKLIST, 0, (size_t)SL.NBlkList*sizeof(int) );

         SL.BlkVersion = GridVersion;
      } // if ( SL.BlkVersion != GridVersion )


//    2-2. potential of the buffer patches and density of the coarse patches
      real (*h_CrsDens)[ CUBE(PS1) ] = (real (*)[ CUBE(PS1) ])CUAPI_GhostBlock_Host( GB_CRSDENS );
      real (*h_OldPot )[ CUBE(PS1) ] = (real (*)[ CUBE(PS1) ])CUAPI_GhostBlock_Host( GB_OLDPOT  );

      const int Sg0 = amr->FluSg[FaLv];
      const int Sg1 = 1 - Sg0;
      const double T0 = amr->FluSgTime[FaLv][Sg0];
      const double T1 = amr->FluSgTime[FaLv][Sg1];
      const bool IntTime = ( T1 >= 0.0  &&  T0 != T1  &&  !Mis_CompareRealValue( TimeNew, T0, NULL, false ) );
      const real W1 = ( IntTime ) ? (real)( ( T0 - TimeNew )/( T0 - T1 ) ) : (real)0.0;
      const real W0 = (real)1.0 - W1;

#     pragma omp parallel
      {
#        pragma omp for schedule( static )
         for (int n=0; n<SL.NSlot; n++)
         {
            const int PID = SL.PID[n];

            if ( amr->patch[Sg0][FaLv][PID]->fluid == NULL )  continue;

            const real *D0 = amr->patch[Sg0][FaLv][PID]->fluid[DENS][0][0];

            if ( !IntTime  ||  amr->patch[Sg1][FaLv][PID]->fluid == NULL )
               memcpy( h_CrsDens[n], D0, BlockSize );
            else
            {
               const real *D1 = amr->patch[Sg1][FaLv][PID]->fluid[DENS][0][0];
               for (int c=0; c<CUBE(PS1); c++)  h_CrsDens[n][c] = W0*D0[c] + W1*D1[c];
            }
         }
      } // OpenMP parallel region

      CUAPI_GhostBlock_Send( GB_NEWPOT,  NReal*BlockSize, ( GB.NPatch - NReal )*BlockSize,
                             ELBDM_KickCorr_GetArray( lv, SaveSg_Pot, 1 ) );
      CUAPI_GhostBlock_Send( GB_CRSDENS, 0, SL.NSlot*BlockSize );

      CUAPI_GhostBlock_KickSource( SL.NBlkList, GB.NPatch, GhostBlock_PotPara[0], GhostBlock_PotPara[1], (real)AveDensity_Init,
                                   Const, amr->dh[lv] );


//    2-3. correction in the previous step and on the parent level
      const int PotSg = (  Mis_CompareRealValue( TimeOld, amr->PotSgTime[lv][ amr->PotSg[lv] ], NULL, false )  )
                        ? amr->PotSg[lv] : 1-amr->PotSg[lv];

      const std::vector< std::pair<int,int> > AllPatch( 1, std::make_pair( 0, GB.NPatch ) );

      if (  !SendOldPot( lv, PotSg, 2, AllPatch )  )
      PackAndSend( GB_OLDPOT, BlockSize, 0, GB.NPatch, [&]( const int PID )
      {
         real Work[ CUBE(PS1) ];

         if ( amr->patch[PotSg][lv][PID]->pot != NULL )
            memcpy( h_OldPot[PID], ELBDM_KickCorr_GetPot( lv, PotSg, PID, Work ), BlockSize );
      } );

      SendCoarsePot( lv, 2 );
   } // if ( KickCorr )


// 3. solve the Poisson equation and store the results
// --> transfer the results directly to the target array if it stores all patches
   real *Direct = ( Subset == NULL  &&  ELBDM_KickCorr_Result != NULL ) ? ELBDM_KickCorr_Result[0][0][0] : NULL;

   CUAPI_GhostBlock_Poisson( NPG, Const, KickCorr, Direct, !SkipNow[lv] );

// keep the results on GPU for the next step
   if ( ELBDM_KickCorr_Mode != 0  &&  ( SkipNow[lv] || CUAPI_GhostBlock_CacheVersion() == 0 ) )
   {
      StorePot( lv, ELBDM_KickCorr_Mode, NPG );

//    copy the results to CPU if there is not enough GPU memory
      if ( SkipNow[lv] )
      {
         bool Stored = false;
         for (int m=0; m<GB_NSLOT; m++)   Stored |= GB_Pot[lv].Pending[m];

         if ( !Stored )
         {
            CUAPI_GhostBlock_Receive( GB_NEWPOT, NReal*BlockSize, ELBDM_KickCorr_Result[0][0][0] );
            ELBDM_GhostBlock_CancelSkip( lv, SaveSg_Pot );
         }
      }
   }

   if ( SkipNow[lv] )
   {
      GB_Dev.NewPotLv   = ( KickCorr  ||  Subset != NULL ) ? -1 : lv;
      GB_Dev.NewPotTime = TimeNew;

      return true;
   }

   const real (*Result)[ CUBE(PS1) ] = (real (*)[ CUBE(PS1) ])CUAPI_GhostBlock_Host( GB_NEWPOT );

   if ( Direct == NULL )

#  pragma omp parallel for schedule( static )
   for (int t=0; t<8*NPG; t++)
   {
      const int PID = 8*h_Group[t/8] + t%8;

      memcpy( amr->patch[SaveSg_Pot][lv][PID]->pot, Result[t], BlockSize );
   }

   GB_Dev.NewPotLv   = ( KickCorr  ||  Subset != NULL ) ? -1 : lv;
   GB_Dev.NewPotTime = TimeNew;

   return true;

#  else

   return false;

#  endif

} // FUNCTION : ELBDM_GhostBlock_Poisson



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_GetTable
// Description :  Return the block table of a patch group and the wave function of all ghost blocks
//
// Note        :  1. For the Poisson solver
//
// Parameter   :  lv     : Target level
//                PID0   : Patch index with LocalID==0
//                NPatch : Table entries >= NPatch are ghost blocks with the index entry-NPatch
//                Psi    : Wave function of all ghost blocks
//-------------------------------------------------------------------------------------------------------
const int *ELBDM_GhostBlock_GetTable( const int lv, const int PID0, int &NPatch, real (*&Psi)[2][ CUBE(PS1) ] )
{

#  ifdef SUPPORT_GHOST_BLOCK
   NPatch = GhostBlock[lv].NPatch;
   Psi    = GhostBlock[lv].Psi;

   return GhostBlock[lv].Table + (long)(PID0/8)*GB_NTABLE;
#  else
   return NULL;
#  endif

} // FUNCTION : ELBDM_GhostBlock_GetTable



#endif // #if ( MODEL == ELBDM  &&  defined GRAVITY )
