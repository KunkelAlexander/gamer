#include "GAMER.h"
#include <map>
#include <string>
#include <vector>

// ===================================================================================================================
// Ablation hooks (diagnostic only, all default off)
//
//    ABL_DT_BASE > 0       : prescribed time-step: dt(lv) = ABL_DT_BASE / ABL_DT_RATIO^lv (overrides every dt criterion
//                            except END_T, dump time and parent synchronisation)
//    ABL_ORACLE_POT  = 1   : after every Poisson solve, overwrite the potential (incl. ghost/pot_ext) by the reference
//    ABL_ORACLE_GHOST= 1   : ghost cells that GAMER fills by coarse->fine interpolation (spatial + temporal) for the
//                            ELBDM wave fluid solver are overwritten by the reference psi
//    ABL_ORACLE_RESTRICT=1 : after every fine->coarse restriction, coarse cells covered by sons are set to the reference
//
// Reference tables (written by the python harness) in ./abl_tables/
//    L<lv>_<psi|pot>_<n>.bin   n = round( t / dt(lv) )
//    header : 6 x int64  i0 j0 k0 nx ny nz   (global cell indices on level lv; the box may wrap periodically)
//    data   : psi -> nz*ny*nx*2 double (re,im interleaved, x fastest) ; pot -> nz*ny*nx double
// ===================================================================================================================

struct AblTable_t
{
   long   i0[3], n[3];
   int    ncomp;
   std::vector<double> d;
};

static std::map<std::string, AblTable_t*> Abl_Cache;
int Abl_SOR_Lv = -1; double Abl_SOR_Time = -1.0; const int *Abl_SOR_PID0 = NULL;



static double Abl_dt( const int lv ) { return ABL_DT_BASE / pow( ABL_DT_RATIO, (double)lv ); }



//-------------------------------------------------------------------------------------------------------
// Function    :  Abl_GetTable
// Description :  Return (and cache) the reference table of field "psi" or "pot" on level lv at time t
//-------------------------------------------------------------------------------------------------------
static const AblTable_t *Abl_GetTable( const int lv, const char *field, const double t, const int TimeLv=-1 );
static const AblTable_t *Abl_GetTable( const int lv, const char *field, const double t, const int TimeLv )
{
   if ( ABL_DT_BASE <= 0.0 )  Aux_Error( ERROR_INFO, "ablation oracles require ABL_DT_BASE > 0 !!\n" );

   const double dtlv = ( ABL_DT_TABLE > 0.0 ) ? ABL_DT_TABLE :                 // one common table time grid (all levels)
                       Abl_dt( ( TimeLv < 0 ) ? lv : TimeLv );                  // time grid: level lv, or a finer level TimeLv
   const long   nt   = lround( t/dtlv );
   if ( fabs( t - nt*dtlv ) > 1.0e-8*dtlv )
      Aux_Error( ERROR_INFO, "ABL: time %.17e on lv %d is not a multiple of dt %.17e !!\n", t, lv, dtlv );

   char key[MAX_STRING];
   sprintf( key, "abl_tables/L%d_%s_%05ld.bin", lv, field, nt );

   std::map<std::string, AblTable_t*>::iterator it = Abl_Cache.find( key );
   if ( it != Abl_Cache.end() )  return it->second;

   FILE *fp = fopen( key, "rb" );
   if ( fp == NULL )    Aux_Error( ERROR_INFO, "ABL: cannot open table \"%s\" !!\n", key );

   AblTable_t *T = new AblTable_t;
   long hdr[6];
   if ( fread( hdr, sizeof(long), 6, fp ) != 6 )   Aux_Error( ERROR_INFO, "ABL: bad header in \"%s\" !!\n", key );
   for (int d=0; d<3; d++)  {  T->i0[d] = hdr[d];  T->n[d] = hdr[3+d];  }
   T->ncomp = ( strcmp( field, "psi" ) == 0 ) ? 2 : 1;
   const long N = T->n[0]*T->n[1]*T->n[2]*T->ncomp;
   T->d.resize( N );
   if ( (long)fread( T->d.data(), sizeof(double), N, fp ) != N )  Aux_Error( ERROR_INFO, "ABL: short table \"%s\" !!\n", key );
   fclose( fp );

   Abl_Cache[key] = T;
   return T;
}



//-------------------------------------------------------------------------------------------------------
// Function    :  Abl_Lookup
// Description :  Offset of global cell (I,J,K) on level lv in table T (periodic wrap); error if outside the box
//-------------------------------------------------------------------------------------------------------
static long Abl_Lookup( const AblTable_t *T, const int lv, const long IJK[3] )
{
   long off[3];
   for (int d=0; d<3; d++)
   {
      const long N = (long)NX0_TOT[d] << lv;
      long o = ( ( IJK[d] - T->i0[d] ) % N + N ) % N;
      if ( o >= T->n[d] )
         Aux_Error( ERROR_INFO, "ABL: cell %ld (dim %d, lv %d) outside table box [%ld, +%ld) !!\n",
                    IJK[d], d, lv, T->i0[d], T->n[d] );
      off[d] = o;
   }
   return ( off[2]*T->n[1] + off[1] )*T->n[0] + off[0];
}



//-------------------------------------------------------------------------------------------------------
// Function    :  Abl_PrescribedDt
// Description :  Prescribed physical time-step on level lv (or -1 if ABL_DT_BASE <= 0)
//-------------------------------------------------------------------------------------------------------
double Abl_PrescribedDt( const int lv )
{
   return ( ABL_DT_BASE > 0.0 ) ? Abl_dt( lv ) : -1.0;
}



//-------------------------------------------------------------------------------------------------------
// Function    :  Abl_OraclePotArray
// Description :  Overwrite the Poisson-solver output array h_Pot_Array_P_Out (GRA_NXT^3 per patch, ghost included)
//                by the reference potential at time t
//-------------------------------------------------------------------------------------------------------
void Abl_OraclePotArray( const int lv, const double t, real (*Pot)[GRA_NXT][GRA_NXT][GRA_NXT], const int NPG, const int *PID0_List )
{
#  ifdef GRAVITY
   if ( NPG <= 0 )   return;
   const AblTable_t *T = Abl_GetTable( lv, "pot", t );

   for (int TID=0; TID<NPG; TID++)
   for (int LocalID=0; LocalID<8; LocalID++)
   {
      const int PID = PID0_List[TID] + LocalID;
      const int N   = 8*TID + LocalID;
      long I0[3];
      for (int d=0; d<3; d++)    I0[d] = amr->patch[0][lv][PID]->corner[d] / amr->scale[lv] - GRA_GHOST_SIZE;

      for (int k=0; k<GRA_NXT; k++)
      for (int j=0; j<GRA_NXT; j++)
      for (int i=0; i<GRA_NXT; i++)
      {
         const long IJK[3] = { I0[0]+i, I0[1]+j, I0[2]+k };
         Pot[N][k][j][i] = (real)T->d[ Abl_Lookup( T, lv, IJK ) ];
      }
   }
#  endif
}



//-------------------------------------------------------------------------------------------------------
// Function    :  Abl_OraclePotPatches
// Description :  Overwrite pot[] (and pot_ext[]) of all real patches on lv in sandglass Sg by the reference at time t
//-------------------------------------------------------------------------------------------------------
void Abl_OraclePotPatches( const int lv, const int Sg, const double t )
{
#  ifdef GRAVITY
   if ( amr->NPatchComma[lv][1] == 0 )   return;
   const AblTable_t *T = Abl_GetTable( lv, "pot", t );

   for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)
   {
      patch_t *P = amr->patch[Sg][lv][PID];
      long I0[3];
      for (int d=0; d<3; d++)    I0[d] = amr->patch[0][lv][PID]->corner[d] / amr->scale[lv];

      for (int k=0; k<PS1; k++)
      for (int j=0; j<PS1; j++)
      for (int i=0; i<PS1; i++)
      {
         const long IJK[3] = { I0[0]+i, I0[1]+j, I0[2]+k };
         P->pot[k][j][i] = (real)T->d[ Abl_Lookup( T, lv, IJK ) ];
      }

#     ifdef STORE_POT_GHOST
      if ( P->pot_ext != NULL )
      for (int k=0; k<GRA_NXT; k++)
      for (int j=0; j<GRA_NXT; j++)
      for (int i=0; i<GRA_NXT; i++)
      {
         const long IJK[3] = { I0[0]-GRA_GHOST_SIZE+i, I0[1]-GRA_GHOST_SIZE+j, I0[2]-GRA_GHOST_SIZE+k };
         P->pot_ext[k][j][i] = (real)T->d[ Abl_Lookup( T, lv, IJK ) ];
      }
#     endif
   }
#  endif
}



//-------------------------------------------------------------------------------------------------------
// Function    :  Abl_OracleGhost
// Description :  Overwrite coarse-interpolated ghost cells of one patch group (Prepare_PatchData, step b2-4)
//
// Parameter   :  Data1PG     : prepared patch-group array [NVar][PGSize1D^3]
//                VarIdx      : fluid component index of each prepared variable (NVarFlu entries)
//                GhostSize   : ghost size of the prepared array
//                disp1/loop  : region of Data1PG filled by this interpolation
//-------------------------------------------------------------------------------------------------------
void Abl_OracleGhost( const int lv, const int PID0, real *Data1PG, const int NVarFlu, const int *VarIdx,
                      const int NVarTot, const bool PrepPot, const int PGSize1D,
                      const int GhostSize, const int disp1[3], const int loop[3], const double t )
{
#  if ( MODEL == ELBDM )
#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   if ( ! amr->use_wave_flag[lv] )  return;
#  endif

   int vRe=-1, vIm=-1, vDe=-1;
   for (int v=0; v<NVarFlu; v++)
   {
      if ( VarIdx[v] == REAL )   vRe = v;
      if ( VarIdx[v] == IMAG )   vIm = v;
      if ( VarIdx[v] == DENS )   vDe = v;
   }
   const bool DoPsi = ABL_ORACLE_GHOST  &&  ( vRe >= 0 || vIm >= 0 );
   const bool DoPot = (ABL_POTMASK & 8)  &&  PrepPot;
   if ( !DoPsi  &&  !DoPot )  return;

   const AblTable_t *T  = DoPsi ? Abl_GetTable( lv, "psi", t ) : NULL;
   const AblTable_t *TP = DoPot ? Abl_GetTable( lv, "pot", t ) : NULL;
   const long PGSize3D = (long)PGSize1D*PGSize1D*PGSize1D;
   long I0[3];
   for (int d=0; d<3; d++)    I0[d] = amr->patch[0][lv][PID0]->corner[d] / amr->scale[lv] - GhostSize;

   for (int k=0; k<loop[2]; k++)
   for (int j=0; j<loop[1]; j++)
   for (int i=0; i<loop[0]; i++)
   {
      const int  ii = i+disp1[0], jj = j+disp1[1], kk = k+disp1[2];
      const long IJK[3] = { I0[0]+ii, I0[1]+jj, I0[2]+kk };
      const long id = ( (long)kk*PGSize1D + jj )*PGSize1D + ii;
      if ( DoPsi )
      {
         const long o  = 2*Abl_Lookup( T, lv, IJK );
         const double re = T->d[o], im = T->d[o+1];
         if ( vRe >= 0 )   Data1PG[ vRe*PGSize3D + id ] = (real)re;
         if ( vIm >= 0 )   Data1PG[ vIm*PGSize3D + id ] = (real)im;
         if ( vDe >= 0 )   Data1PG[ vDe*PGSize3D + id ] = (real)( re*re + im*im );
      }
      if ( DoPot )   Data1PG[ (NVarTot-1)*PGSize3D + id ] = (real)TP->d[ Abl_Lookup( TP, lv, IJK ) ];
   }
#  endif
}



//-------------------------------------------------------------------------------------------------------
// Function    :  Abl_OracleRestrict
// Description :  Set the fluid data of all real patches on lv that have sons (sandglass Sg) to the reference at time t
//-------------------------------------------------------------------------------------------------------
void Abl_OracleRestrict( const int lv, const int Sg, const double t )
{
#  if ( MODEL == ELBDM )
   if ( lv >= MAX_LEVEL )  return;
#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   if ( ! amr->use_wave_flag[lv] )  return;
#  endif

   if ( amr->NPatchComma[lv][1] == 0 )   return;
   const AblTable_t *T = Abl_GetTable( lv, "psi", t );

   for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)
   {
      if ( amr->patch[0][lv][PID]->son == -1 )  continue;

      real (*F)[PS1][PS1][PS1] = amr->patch[Sg][lv][PID]->fluid;
      long I0[3];
      for (int d=0; d<3; d++)    I0[d] = amr->patch[0][lv][PID]->corner[d] / amr->scale[lv];

      for (int k=0; k<PS1; k++)
      for (int j=0; j<PS1; j++)
      for (int i=0; i<PS1; i++)
      {
         const long IJK[3] = { I0[0]+i, I0[1]+j, I0[2]+k };
         const long o = 2*Abl_Lookup( T, lv, IJK );
         const double re = T->d[o], im = T->d[o+1];
         F[REAL][k][j][i] = (real)re;
         F[IMAG][k][j][i] = (real)im;
         F[DENS][k][j][i] = (real)( re*re + im*im );
      }
   }
#  endif
}



//-------------------------------------------------------------------------------------------------------
// Function    :  Abl_OraclePotCoarseIn
// Description :  Overwrite the coarse-grid (lv-1) potential prepared for the fine-level Poisson solver
//                (h_Pot_Array_P_In, POT_NXT^3 coarse cells per patch) by the reference at the fine time t
//                --> removes the coarse potential error and its temporal interpolation; the in-solver spatial
//                    interpolation (OPT__POT_INT_SCHEME) and the fine SOR discretisation remain
//                Tables: L<lv-1>_potf_<n>.bin on the finest-level time grid
//-------------------------------------------------------------------------------------------------------
void Abl_OraclePotCoarseIn( const int lv, const double t, real (*PotIn)[POT_NXT][POT_NXT][POT_NXT], const int NPG, const int *PID0_List )
{
#  ifdef GRAVITY
   if ( NPG <= 0  ||  lv == 0 )  return;
   const AblTable_t *T = Abl_GetTable( lv-1, "potf", t, MAX_LEVEL );
   const int CGhost = ( POT_NXT - PS1/2 )/2;

   for (int TID=0; TID<NPG; TID++)
   for (int LocalID=0; LocalID<8; LocalID++)
   {
      const int PID = PID0_List[TID] + LocalID;
      const int N   = 8*TID + LocalID;
      long I0[3];
      for (int d=0; d<3; d++)    I0[d] = amr->patch[0][lv][PID]->corner[d] / amr->scale[lv-1] - CGhost;

      for (int k=0; k<POT_NXT; k++)
      for (int j=0; j<POT_NXT; j++)
      for (int i=0; i<POT_NXT; i++)
      {
         const long IJK[3] = { I0[0]+i, I0[1]+j, I0[2]+k };
         PotIn[N][k][j][i] = (real)T->d[ Abl_Lookup( T, lv-1, IJK ) ];
      }
   }
#  endif
}



//-------------------------------------------------------------------------------------------------------
// Function    :  Abl_OracleRhoSlab / Abl_OracleRhoArray
// Description :  Replace the density handed to the Poisson solver by the reference |psi|^2 at time t
//                Slab : base-level FFT input (serial, periodic, x padded to 2*(NX/2+1)); the DC mode is dropped
//                Array: fine-level h_Rho_Array_P (RHO_NXT^3 per patch, RHO_GHOST_SIZE ghosts), minus AveDensity_Init
//-------------------------------------------------------------------------------------------------------
void Abl_OracleRhoSlab( real *RhoK, const double t )
{
#  if ( defined GRAVITY  &&  defined SERIAL )
   const AblTable_t *T = Abl_GetTable( 0, "psi", t );
   const long NX = NX0_TOT[0], NY = NX0_TOT[1], NZ = NX0_TOT[2], NXP = 2*(NX/2+1);
   for (long k=0; k<NZ; k++)
   for (long j=0; j<NY; j++)
   for (long i=0; i<NX; i++)
   {
      const long IJK[3] = { i, j, k };
      const long o = 2*Abl_Lookup( T, 0, IJK );
      RhoK[ (k*NY + j)*NXP + i ] = (real)( SQR(T->d[o]) + SQR(T->d[o+1]) );
   }
#  else
   Aux_Error( ERROR_INFO, "ABL_ORACLE_RHO & 1 requires SERIAL !!\n" );
#  endif
}

void Abl_OracleRhoArray( const int lv, const double t, real (*Rho)[RHO_NXT][RHO_NXT][RHO_NXT], const int NPG, const int *PID0_List )
{
#  ifdef GRAVITY
   if ( NPG <= 0 )   return;
   const AblTable_t *T = Abl_GetTable( lv, "psi", t );
   for (int TID=0; TID<NPG; TID++)
   for (int LocalID=0; LocalID<8; LocalID++)
   {
      const int PID = PID0_List[TID] + LocalID;
      const int N   = 8*TID + LocalID;
      long I0[3];
      for (int d=0; d<3; d++)    I0[d] = amr->patch[0][lv][PID]->corner[d] / amr->scale[lv] - RHO_GHOST_SIZE;
      for (int k=0; k<RHO_NXT; k++)
      for (int j=0; j<RHO_NXT; j++)
      for (int i=0; i<RHO_NXT; i++)
      {
         const long IJK[3] = { I0[0]+i, I0[1]+j, I0[2]+k };
         const long o = 2*Abl_Lookup( T, lv, IJK );
         Rho[N][k][j][i] = (real)( SQR(T->d[o]) + SQR(T->d[o+1]) - AveDensity_Init );
      }
   }
#  endif
}



//-------------------------------------------------------------------------------------------------------
// Function    :  Abl_OracleSORBoundary
// Description :  Overwrite the interpolated fine-grid potential of patch P (POT_NXT_INT^3: patch + 6 cells per side;
//                Pot_Array_Int index = density index + 1 + POT_USELESS) by the reference at (Abl_SOR_Lv, Abl_SOR_Time).
//                Only the SOR discretisation error then remains in the fine solve.
//-------------------------------------------------------------------------------------------------------
#ifdef GRAVITY
#ifndef POT_NXT_INT
#define POT_NXT_INT  ( (POT_NXT-2)*2    )    // as in CPU_PoissonSolver_SOR.cpp
#define POT_USELESS  ( POT_GHOST_SIZE%2 )
#endif
#endif
void Abl_OracleSORBoundary( const int P, real *PotInt )
{
#  ifdef GRAVITY
   const int lv  = Abl_SOR_Lv;
   const int PID = Abl_SOR_PID0[P/8] + P%8;
   const AblTable_t *T = Abl_GetTable( lv, "pot", Abl_SOR_Time );
   const int Shift = RHO_GHOST_SIZE + 1 + POT_USELESS;
   long I0[3];
   for (int d=0; d<3; d++)    I0[d] = amr->patch[0][lv][PID]->corner[d] / amr->scale[lv] - Shift;
   for (int k=0; k<POT_NXT_INT; k++)
   for (int j=0; j<POT_NXT_INT; j++)
   for (int i=0; i<POT_NXT_INT; i++)
   {
      const long IJK[3] = { I0[0]+i, I0[1]+j, I0[2]+k };
      PotInt[ ((long)k*POT_NXT_INT + j)*POT_NXT_INT + i ] = (real)T->d[ Abl_Lookup( T, lv, IJK ) ];
   }
#  endif
}
