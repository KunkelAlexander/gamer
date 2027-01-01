#include "GAMER.h"

#if ( MODEL == ELBDM  &&  defined GRAVITY )

#include "ELBDM_GhostBlock.h"

// Ghost blocks: tables of all levels, and the computation on CPU (OPT__GHOST_BLOCK = 1)
// --> See the other files ELBDM_GhostBlock_*.cpp for the computation on GPU


#ifdef SUPPORT_GHOST_BLOCK
GhostBlock_t GhostBlock[NLEVEL];
#endif

// version of the distribution of patches; increased whenever patches on any level may have changed
int GB_GridVersion = 0;


//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_GhostBlock_GridChanged
// Description :  Tables of all levels must be set up again
//
// Note        :  Invoked by SiblingSearch(), LB_SiblingSearch(), and LB_RecordExchangeDataPatchID()
//-------------------------------------------------------------------------------------------------------
void ELBDM_GhostBlock_GridChanged()
{

   GB_GridVersion ++;

} // FUNCTION : ELBDM_GhostBlock_GridChanged



// version of the distribution of patches
int ELBDM_GhostBlock_GridVersion()  {  return GB_GridVersion;  }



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
bool GB_IsEnabled( const int lv, const bool AnyLevel )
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

} // FUNCTION : GB_IsEnabled



bool ELBDM_GhostBlock_Enabled( const int lv )
{

   return GB_IsEnabled( lv, false );

} // FUNCTION : ELBDM_GhostBlock_Enabled



#ifdef SUPPORT_GHOST_BLOCK
//-------------------------------------------------------------------------------------------------------
// Function    :  GB_GatherCoarse
// Description :  Collect the 12^3 coarse cells required by a ghost block
//
// Parameter   :  lv  : Coarse level
//                PID : Target coarse patch
//                Oct : Target octant
//                Sg  : Sandglass
//                Var : Target fluid field; <0 --> potential
//                Out : Array to store the results
//-------------------------------------------------------------------------------------------------------
void GB_GatherCoarse( const int lv, const int PID, const int Oct, const int Sg, const int Var, real *Out )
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

} // FUNCTION : GB_GatherCoarse



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_InterpolateBlock
// Description :  Spatial interpolation from 12^3 coarse cells to the 8^3 cells of a ghost block
//-------------------------------------------------------------------------------------------------------
void GB_InterpolateBlock( real *In, real *Out, const int NVar, const IntScheme_t IntScheme, const bool Monotonic[] )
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

} // FUNCTION : GB_InterpolateBlock
#endif // #ifdef SUPPORT_GHOST_BLOCK



#if ( ELBDM_SCHEME == ELBDM_HYBRID )
//-------------------------------------------------------------------------------------------------------
// Function    :  GB_FluidBlock
// Description :  Compute the wave function of a single ghost block next to a fluid level
//
// Parameter   :  FaLv, PID, Oct : Coarse patch and its octant
//                Sg, Sg_IntT    : Sandglasses to be interpolated in time (Sg_IntT = -1 --> only use Sg)
//                Wave           : true/false --> return the wave function/density and phase
//                Out            : Real and imaginary parts, or density and phase
//-------------------------------------------------------------------------------------------------------
void GB_FluidBlock( const int FaLv, const int PID, const int Oct, const int Sg, const int Sg_IntT, const real Weighting,
                    const real Weighting_IntT, const bool Wave, real *Out )
{

   const int  N       = CUBE( GB_CRS_NXT );
   const bool Mono[2] = { true, false };
   real Crs[2*N], Raw[N];

   for (int v=0; v<2; v++)
   {
      GB_GatherCoarse( FaLv, PID, Oct, Sg, ( v == 0 ) ? DENS : PHAS, Crs+v*N );

      if ( Sg_IntT >= 0 )
      {
         GB_GatherCoarse( FaLv, PID, Oct, Sg_IntT, ( v == 0 ) ? DENS : PHAS, Raw );

         for (int n=0; n<N; n++)    Crs[v*N+n] = Weighting*Crs[v*N+n] + Weighting_IntT*Raw[n];
      }
   }

// subtract the phase of a central cell to reduce the rounding errors
   const real Ref = Crs[ N + GB_FLU_REF ];
   for (int n=0; n<N; n++)    Crs[N+n] -= Ref;

   GB_InterpolateBlock( Crs, Out, 2, OPT__FLU_INT_SCHEME, Mono );

// replace unphysical results by monotonic interpolation (see InterpolateGhostZone())
   real *Dens = Out,  *Phas = Out+CUBE(PS1);
   bool  Bad  = false;

   for (int n=0; n<CUBE(PS1); n++)
      if (  !( Dens[n] >= (real)0.0 )  ||  Phas[n] != Phas[n]  )  Bad = true;

   if ( Bad )
   {
      real Safe[ 2*CUBE(PS1) ];

      GB_InterpolateBlock( Crs, Safe, 2, INT_CQUAD, Mono );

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
      if ( !Wave )
      {
         Phas[n] += Ref;
         continue;
      }

      const real Amp = SQRT( Dens[n] );
      const real Pha = Phas[n] + Ref;

      Dens[n] = Amp*COS( Pha );
      Phas[n] = Amp*SIN( Pha );
   }

} // FUNCTION : GB_FluidBlock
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
   if ( OPT__GHOST_BLOCK >= 3  &&  GB.Version == GB_GridVersion )
   {
      GB.TableReady = true;
      return;
   }

   GB.Version = GB_GridVersion;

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
   const int NChunk = 256;    // number of parent patches processed by a thread at a time
   std::vector<int> First( NCoarse/NChunk+2, 0 );

#  pragma omp parallel for schedule( static )
   for (int c=0; c<=NCoarse/NChunk; c++)
   for (long t=(long)c*NChunk*8; t<(long)MIN( (c+1)*NChunk, NCoarse )*8; t++)
      if ( Octant[t] )  First[c+1] ++;

   for (int c=0; c<=NCoarse/NChunk; c++)  First[c+1] += First[c];

#  pragma omp parallel for schedule( static )
   for (int c=0; c<=NCoarse/NChunk; c++)
   {
      int n = First[c];

      for (long t=(long)c*NChunk*8; t<(long)MIN( (c+1)*NChunk, NCoarse )*8; t++)
         if ( Octant[t] )  Index[t] = n ++;
   }

   const int NCF = First.back();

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
                  GB_GatherCoarse( FaLv, PID, Oct, ( v%3 == 2 ) ? PotSg[v/3] : FluSg[v/3],
                                   ( v%3 == 0 ) ? REAL : ( v%3 == 1 ) ? IMAG : -1, Raw+v*N );
               }

               ELBDM_HermiteInTime( RawPtr, Size, Weight, EtaDt, amr->dh[FaLv], OPT__ELBDM_KDK, Crs, Crs+N );
            }

            else
            {
               GB_GatherCoarse( FaLv, PID, Oct, Sg, REAL, Crs   );
               GB_GatherCoarse( FaLv, PID, Oct, Sg, IMAG, Crs+N );
            }

            GB_InterpolateBlock( Crs, Out, 2, OPT__FLU_INT_SCHEME, Mono );
         } // if ( FaWave )

#        if ( ELBDM_SCHEME == ELBDM_HYBRID )
         else
         {
            GB_FluidBlock( FaLv, PID, Oct, Sg, ( IntTime ) ? Sg_IntT : -1, Weighting, Weighting_IntT, true, Out );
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

      GB_GatherCoarse( FaLv, GB.CF_PID[t], GB.CF_Oct[t], Sg, -1, Crs );

      if ( IntTime )
      {
         GB_GatherCoarse( FaLv, GB.CF_PID[t], GB.CF_Oct[t], Sg_IntT, -1, Crs_IntT );

         for (int n=0; n<CUBE(GB_CRS_NXT); n++)    Crs[n] = Weighting*Crs[n] + Weighting_IntT*Crs_IntT[n];
      }

      GB_InterpolateBlock( Crs, GB.Pot[t], 1, OPT__POT_INT_SCHEME, Mono );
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
