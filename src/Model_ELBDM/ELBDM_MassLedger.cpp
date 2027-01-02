#include "GAMER.h"
#include <algorithm>
#include <vector>

#if ( MODEL == ELBDM )


// OPT__MASS_LEDGER : collect the mass mismatch at the coarse-fine boundaries of wave levels instead of correcting it immediately
//
// --> the mass of a patch is the sum of the cell values. At the edge of a refined region, this sum differs between two grids even if
//     both hold exactly the same wave function (by ~ (dh_coarse^2 - dh_fine^2)/24*Grad(rho) per unit area). The mismatch of the fluxes
//     of the two levels is thus dominated by the time derivative of this difference, and not by errors
//     --> correcting it immediately removes or adds mass that was correct (and dominates the error of resolved waves at the boundary)
// --> since the difference only depends on the current wave function, it is bounded and does not accumulate, while real errors do
//     --> the ledger adds up the mismatch of all faces and all (de)refined patches of each level. A small fraction (1/MASS_LEDGER_NSTEP
//         per root-level step) is returned to the coarse patches next to the boundary by one common factor
// --> mass in the cells + ledger is conserved to round-off errors
static double Ledger_Here[NLEVEL];     // contribution of this rank; positive --> mass missing in the cells
static double Bound_Here [NLEVEL];     // mass of the coarse patches of this rank next to coarse-fine boundaries




//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_MassLedger_Active
// Description :  Check whether the boundary between levels "lv" and "lv+1" is handled by the ledger
//
// Note        :  Both levels must adopt the wave scheme
//-------------------------------------------------------------------------------------------------------
bool ELBDM_MassLedger_Active( const int lv )
{

   return OPT__MASS_LEDGER  &&  lv >= 0  &&  lv < TOP_LEVEL  &&  ELBDM_IsWaveLevel(lv)  &&  ELBDM_IsWaveLevel(lv+1);

} // FUNCTION : ELBDM_MassLedger_Active



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_MassLedger_Init
// Description :  Initialize the ledger from MassLedger_All[], which has been loaded from the restart file or set to zero
//
// Note        :  Invoked by main() right before the main loop
//-------------------------------------------------------------------------------------------------------
void ELBDM_MassLedger_Init()
{

   for (int lv=0; lv<NLEVEL; lv++)
   {
      Ledger_Here[lv] = ( MPI_Rank == 0 ) ? MassLedger_All[lv] : 0.0;
      Bound_Here [lv] = 0.0;
   }

   if ( !OPT__MASS_LEDGER  ||  MPI_Rank != 0 )  return;

   char FileName[2*MAX_STRING];
   sprintf( FileName, "%s/Record__MassLedger", OUTPUT_DIR );

   if ( !Aux_CheckFileExist(FileName) )
   {
      FILE *File = fopen( FileName, "a" );
      fprintf( File, "# Ledger : mass missing in the cells due to the coarse-fine boundaries between levels lv and lv+1\n" );
      fprintf( File, "# Bound  : mass of the patches on level lv next to these boundaries\n" );
      fprintf( File, "# Mass in the cells + sum of the ledgers is conserved\n" );
      fprintf( File, "#%9s %16s %3s %22s %15s %15s\n", "Step", "Time", "lv", "Ledger", "Bound", "Factor-1" );
      fclose( File );
   }

} // FUNCTION : ELBDM_MassLedger_Init



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_MassLedger_Deposit
// Description :  Add the missing mass on level "lv"
//
// Note        :  Not thread-safe
//-------------------------------------------------------------------------------------------------------
void ELBDM_MassLedger_Deposit( const int lv, const double Mass )
{

   Ledger_Here[lv] += Mass;

} // FUNCTION : ELBDM_MassLedger_Deposit



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_MassLedger_FixUp
// Description :  Deposit the flux mismatch on level "lv" and apply the common factor set by ELBDM_MassLedger_Update()
//
// Note        :  1. Invoked by Flu_FixUp_Flux()
//                2. The factor is only applied once per root-level step
//                3. LOAD_BALANCE: also sum over the fluxes stored in the buffer patches
//                   --> no need to exchange the fluxes between different ranks
//-------------------------------------------------------------------------------------------------------
void ELBDM_MassLedger_FixUp( const int lv )
{

   const int    NReal   = amr->NPatchComma[lv][1];
#  ifdef LOAD_BALANCE
   const int    NPatch  = amr->NPatchComma[lv][27];
#  else
   const int    NPatch  = NReal;
#  endif
   const double dv      = CUBE( amr->dh[lv] );
   const double _dh     = 1.0/amr->dh[lv];
   const double Rate    = MassLedger_Rate[lv];
   const double Rescale = sqrt( 1.0 + Rate );
   const int    FluSg   = amr->FluSg[lv];

// patches with fluxes --> only depend on the distribution of patches
   static std::vector<int> ListAll[NLEVEL];

#  ifdef GRAVITY
   static std::vector<int> Version( NLEVEL, -1 );

   if ( Version[lv] != ELBDM_GhostBlock_GridVersion()  ||  ListAll[lv].empty() )
#  endif
   {
      std::vector<char> AnyFace( NPatch, 0 );

#     pragma omp parallel for schedule( static )
      for (int PID=0; PID<NPatch; PID++)
      for (int s=0; s<6; s++)    if ( amr->patch[0][lv][PID]->flux[s] != NULL )  AnyFace[PID] = 1;

      ListAll[lv].clear();

      for (int PID=0; PID<NPatch; PID++)  if ( AnyFace[PID] )  ListAll[lv].push_back( PID );

#     ifdef GRAVITY
      Version[lv] = ELBDM_GhostBlock_GridVersion();
#     endif
   }

   const std::vector<int> &List = ListAll[lv];
   const int NList              = List.size();

// store the results of each patch to make the sum independent of the number of threads
   double *Deposit = new double [ MAX( NList, 1 ) ];
   double *Bound   = new double [ MAX( NList, 1 ) ];

// wave function only stored on GPU --> also apply the factor there (real patches only, which are listed first)
#  ifdef GRAVITY
   const char *HostNeed = ELBDM_GhostBlock_HostNeed( lv, 1 );
   const std::vector<int> ListReal( List.begin(), std::lower_bound( List.begin(), List.end(), NReal ) );

   const double (*MassGPU)[2] = ELBDM_GhostBlock_ScalePsi( lv, ListReal, Rescale );
#  endif

#  pragma omp parallel for schedule( dynamic, 32 )
   for (int n=0; n<NList; n++)
   {
      const int PID = List[n];
      double dMass  = 0.0;

      Bound[n] = 0.0;

      for (int s=0; s<6; s++)
      {
         const real (*FluxPtr)[PS1][PS1] = amr->patch[0][lv][PID]->flux[s];

         if ( FluxPtr == NULL )  continue;

         double Sum = 0.0;

         for (int m=0; m<PS1; m++)
         for (int k=0; k<PS1; k++)
            Sum += (double)FluxPtr[FLUX_DENS][m][k];

         dMass += ( s%2 == 0 ) ? -Sum : +Sum;
      }

      Deposit[n] = dMass*_dh*dv;

      if ( PID >= NReal )  continue;

#     ifdef GRAVITY
      if ( MassGPU != NULL  &&  HostNeed != NULL  &&  !HostNeed[PID] )
      {
         Deposit[n] -= ( MassGPU[n][1] - MassGPU[n][0] )*dv;
         Bound  [n]  = MassGPU[n][1]*dv;
         continue;
      }
#     endif

      real *Dens = amr->patch[FluSg][lv][PID]->fluid[DENS][0][0];
      real *Real = amr->patch[FluSg][lv][PID]->fluid[REAL][0][0];
      real *Imag = amr->patch[FluSg][lv][PID]->fluid[IMAG][0][0];
      double Mass0 = 0.0, Mass1 = 0.0;

      for (int t=0; t<CUBE(PS1); t++)  Mass0 += (double)Dens[t];

      if ( Rate != 0.0 )
      {
         for (int t=0; t<CUBE(PS1); t++)
         {
            Real[t] = (real)( (double)Real[t]*Rescale );
            Imag[t] = (real)( (double)Imag[t]*Rescale );
            Dens[t] = SQR( Real[t] ) + SQR( Imag[t] );
            Mass1  += (double)Dens[t];
         }

         Deposit[n] -= ( Mass1 - Mass0 )*dv;
         Mass0       = Mass1;
      }

      Bound[n] = Mass0*dv;
   } // for (int n=0; n<NList; n++)

   Bound_Here[lv] = 0.0;

   for (int n=0; n<NList; n++)
   {
      Ledger_Here[lv] += Deposit[n];
      Bound_Here [lv] += Bound  [n];
   }

   MassLedger_Rate[lv] = 0.0;

   delete [] Deposit;
   delete [] Bound;

} // FUNCTION : ELBDM_MassLedger_FixUp



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_MassLedger_Update
// Description :  Sum up the ledgers of all ranks and set the factors for the next root-level step
//
// Note        :  1. Invoked by main() after each root-level step
//                2. This is the only MPI communication of the ledger
//-------------------------------------------------------------------------------------------------------
void ELBDM_MassLedger_Update()
{

   double Send[2*NLEVEL], Recv[2*NLEVEL];

   for (int lv=0; lv<NLEVEL; lv++)
   {
      Send[       lv] = Ledger_Here[lv];
      Send[NLEVEL+lv] = Bound_Here [lv];

      Bound_Here[lv] = 0.0;
   }

   MPI_Allreduce( Send, Recv, 2*NLEVEL, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );

   FILE *File = NULL;

   if ( MPI_Rank == 0 )
   {
      char FileName[2*MAX_STRING];
      sprintf( FileName, "%s/Record__MassLedger", OUTPUT_DIR );
      File = fopen( FileName, "a" );
   }

   for (int lv=0; lv<NLEVEL; lv++)
   {
      double Rate = 0.0;

      if ( Recv[NLEVEL+lv] > 0.0 )
      {
         Rate = Recv[lv] / ( Recv[NLEVEL+lv]*MASS_LEDGER_NSTEP );
         Rate = MAX( -MASS_LEDGER_MAX_RATE, MIN( MASS_LEDGER_MAX_RATE, Rate ) );
      }

      if ( !Aux_IsFinite(Rate) )
         Aux_Error( ERROR_INFO, "unphysical mass ledger on level %d (ledger %14.7e, mass %14.7e) !!\n", lv, Recv[lv], Recv[NLEVEL+lv] );

      MassLedger_All [lv] = Recv[lv];
      MassLedger_Rate[lv] = Rate;

      if ( File != NULL  &&  ( Recv[lv] != 0.0  ||  Recv[NLEVEL+lv] != 0.0 ) )
         fprintf( File, "%10ld %16.9e %3d %22.14e %15.7e %15.7e\n", Step, Time[0], lv, Recv[lv], Recv[NLEVEL+lv], Rate );
   }

   if ( File != NULL )  fclose( File );

} // FUNCTION : ELBDM_MassLedger_Update



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_SyncLeafDensity
// Description :  Set the density of the unrefined patches on wave levels to the square of the wave function
//
// Note        :  1. Invoked by Init_GAMER() for OPT__RESTRICT_GHOST == 2
//                2. The initial density of the coarse patches is an average while the wave function is not
//                   --> the total mass would change in the first step
//-------------------------------------------------------------------------------------------------------
void ELBDM_SyncLeafDensity()
{

   for (int lv=0; lv<NLEVEL; lv++)
   {
      if ( NPatchTotal[lv] == 0  ||  !ELBDM_IsWaveLevel(lv) )  continue;

      const int FluSg = amr->FluSg[lv];

#     pragma omp parallel for schedule( dynamic, 32 )
      for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)
      {
         if ( amr->patch[0][lv][PID]->son != -1 )  continue;

         real (*Fluid)[PS1][PS1][PS1] = amr->patch[FluSg][lv][PID]->fluid;

         for (int k=0; k<PS1; k++)
         for (int j=0; j<PS1; j++)
         for (int i=0; i<PS1; i++)
            Fluid[DENS][k][j][i] = SQR( Fluid[REAL][k][j][i] ) + SQR( Fluid[IMAG][k][j][i] );
      }

      Buf_GetBufferData( lv, FluSg, NULL_INT, NULL_INT, DATA_GENERAL, _DENS, _NONE, Flu_ParaBuf, USELB_YES );
   }

} // FUNCTION : ELBDM_SyncLeafDensity



#endif // #if ( MODEL == ELBDM )
