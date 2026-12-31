#include "GAMER.h"

#if ( MODEL == ELBDM )

#include <vector>
#include <algorithm>


// local mass conservation at refinement and derefinement
//    OPT__RESCALE_REFINE_MASS    : rescale newly interpolated patches / derefined fathers
//    GAMER_RESCALE_REFINE_MASS=1 : same as OPT__RESCALE_REFINE_MASS=1 (environment variable, kept for existing scripts)
//    GAMER_REFINE_MASS_LOG=1     : only measure (also adds the leaf-mass change of every regrid to the record)
//    GAMER_REFINE_MASS_CAP       : maximum allowed |factor-1| (default 0.5, only a safety net; clamped patches are counted)
static bool   RM_Rescale = false;
static bool   RM_Log     = false;
static bool   RM_Ledger  = false;      // deposit the mass change to the ledger instead of rescaling (OPT__MASS_LEDGER)
static bool   RM_Armed   = false;      // only true inside the regrid of the evolution loop (not during initialization)
static double RM_Cap     = 0.5;

// statistics of the current Refine() call; indices: see RM_*
enum { RM_N_REF=0, RM_M_FA_REF, RM_DM_REF_RAW, RM_DM_REF_END, RM_NCLAMP_REF, RM_NSKIP_REF,
       RM_N_DE,    RM_M_SON_DE, RM_DM_DE_RAW,  RM_DM_DE_END,  RM_NCLAMP_DE,  RM_NSKIP_DE,  RM_NSTAT };
static double RM_Stat[RM_NSTAT];
static double RM_MaxDevRef, RM_MaxDevDe;
static double RM_LeafBefore;

// derefined patch groups of this rank: father position and the mass of the removed sons
struct NewSon_t
{
   int    SonPID0;
   double FaMass, SonMass, SonMassEnd, MaxDev, NClamp, NSkip;

   bool operator<( const NewSon_t &In ) const   {  return SonPID0 < In.SonPID0;  }
};

static std::vector<NewSon_t> RM_New;

static std::vector<long>   RM_DeKey;
static std::vector<double> RM_DeMass;




//-------------------------------------------------------------------------------------------------------
// Function    :  PatchPositionKey
// Description :  Unique integer for the position of a patch on level "lv" (periodic images share the same key)
//-------------------------------------------------------------------------------------------------------
static long PatchPositionKey( const int lv, const int PID )
{

   const int *Cr     = amr->patch[0][lv][PID]->corner;
   const int  PScale = PS1*amr->scale[lv];
   long Key = 0;

   for (int d=2; d>=0; d--)
   {
      const long N = amr->BoxScale[d]/PScale;
      const long c = (  ( Cr[d] % amr->BoxScale[d] ) + amr->BoxScale[d]  ) % amr->BoxScale[d];

      Key = Key*N + c/PScale;
   }

   return Key;

} // FUNCTION : PatchPositionKey



static double SumDens( const int lv, const int PID )
{
   const real (*Dens)[PS1][PS1] = amr->patch[ amr->FluSg[lv] ][lv][PID]->fluid[DENS];
   double Sum = 0.0;

   for (int k=0; k<PS1; k++)
   for (int j=0; j<PS1; j++)
   for (int i=0; i<PS1; i++)  Sum += (double)Dens[k][j][i];

   return Sum;
}



// leaf mass of levels FaLv and FaLv+1, the only levels whose leaf mass can be changed by Refine(FaLv)
static double LeafMassTwoLevels( const int FaLv )
{
   double Mass = 0.0;

   for (int lv=FaLv; lv<=FaLv+1  &&  lv<NLEVEL; lv++)
   {
      double Sum = 0.0;

      for (int PID=0; PID<amr->NPatchComma[lv][1]; PID++)
         if ( amr->patch[0][lv][PID]->son == -1 )   Sum += SumDens( lv, PID );

      Mass += Sum*CUBE( amr->dh[lv] );
   }

   double MassAll;
   MPI_Allreduce( &Mass, &MassAll, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );

   return MassAll;
}



// return the factor Target/Current, clamped to |factor-1| <= cap; return 1 (and count) if it is ill-defined
static double MassFactor( const double Target, const double Current, double &MaxDev, double &NClamp, double &NSkip )
{
   if ( !( Target > 0.0 )  ||  !( Current > 0.0 )  ||  !Aux_IsFinite(Target/Current) )
   {
      if ( Target != Current )   NSkip += 1.0;
      return 1.0;
   }

   double f = Target/Current;

   MaxDev = MAX( MaxDev, fabs(f-1.0) );

   if ( fabs(f-1.0) > RM_Cap )  {  f = ( f > 1.0 ) ? 1.0+RM_Cap : 1.0-RM_Cap;   NClamp += 1.0;  }

   return f;
}



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_RefineMass_Init
// Description :  Read the settings; invoked by main() right before the main loop
//-------------------------------------------------------------------------------------------------------
void ELBDM_RefineMass_Init()
{

   RM_Rescale = OPT__RESCALE_REFINE_MASS  ||  ELBDM_EnvSwitch( "GAMER_RESCALE_REFINE_MASS", false );
   RM_Log     = ELBDM_EnvSwitch( "GAMER_REFINE_MASS_LOG", false );

   if ( !RM_Rescale  &&  !RM_Log  &&  !OPT__MASS_LEDGER )  return;

   RM_Cap = ELBDM_EnvDouble( "GAMER_REFINE_MASS_CAP", 0.5 );

   if ( RM_Cap <= 0.0  ||  RM_Cap >= 1.0 )
      Aux_Error( ERROR_INFO, "GAMER_REFINE_MASS_CAP = %14.7e must lie in (0,1) !!\n", RM_Cap );

   if ( MPI_Rank == 0 )
   {
      Aux_Message( stdout, "GAMER refinement mass: rescale = %d, log = %d, cap = %.3e\n", (int)RM_Rescale, (int)RM_Log, RM_Cap );

      char FileName[2*MAX_STRING];
      sprintf( FileName, "%s/Record__RefineMass", OUTPUT_DIR );

      const bool Exist = Aux_CheckFileExist( FileName );
      FILE *File = fopen( FileName, "a" );

      if ( !Exist )
      {
         fprintf( File, "# one line per Refine(FaLv) call that created or removed patches; masses in code units; rescale = %d\n", (int)RM_Rescale );
         fprintf( File, "# NRef: refined fathers; M_fa: mass of the replaced father regions; dRef_raw/dRef_end: (son mass - father mass) "
                        "before/after rescaling\n" );
         fprintf( File, "# NDe: derefined fathers; M_son: mass of the removed sons; dDe_raw/dDe_end: (father mass - son mass) before/after rescaling\n" );
         fprintf( File, "# dLeaf: change of the leaf mass on levels FaLv and FaLv+1 across Refine() (GAMER_REFINE_MASS_LOG only)\n" );
         fprintf( File, "#%9s %16s %4s %7s %15s %15s %15s %11s %6s %6s %7s %15s %15s %15s %11s %6s %6s %15s\n",
                  "Step", "Time", "FaLv", "NRef", "M_fa", "dRef_raw", "dRef_end", "max|f-1|", "NClamp", "NSkip",
                  "NDe", "M_son", "dDe_raw", "dDe_end", "max|f-1|", "NClamp", "NSkip", "dLeaf" );
      }

      fclose( File );
   }

} // FUNCTION : ELBDM_RefineMass_Init



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_RefineMass_Begin
// Description :  Reset the statistics and arm the hooks in Refine()/LB_Refine(); invoked by EvolveLevel()
//-------------------------------------------------------------------------------------------------------
void ELBDM_RefineMass_Begin( const int FaLv )
{

   RM_Ledger = ELBDM_MassLedger_Active( FaLv );

   if ( !RM_Rescale  &&  !RM_Log  &&  !RM_Ledger )  return;

   for (int t=0; t<RM_NSTAT; t++)   RM_Stat[t] = 0.0;
   RM_MaxDevRef = 0.0;
   RM_MaxDevDe  = 0.0;
   RM_New   .clear();
   RM_DeKey .clear();
   RM_DeMass.clear();

   if ( RM_Log )  RM_LeafBefore = LeafMassTwoLevels( FaLv );

   RM_Armed = true;

} // FUNCTION : ELBDM_RefineMass_Begin



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_RefineMass_Active
//-------------------------------------------------------------------------------------------------------
bool ELBDM_RefineMass_Active()
{

   return RM_Armed;

} // FUNCTION : ELBDM_RefineMass_Active



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_RefineMass_NewSons
// Description :  Make the eight newly interpolated son patches carry the mass of the father patch they replace
//
// Note        :  1. Invoked by Refine() and LB_Refine_AllocateNewPatch() on the interpolated data before they are copied
//                   to the new patches --> never applied to retained or copied patches
//                2. One common factor per father patch: wave son level: REAL,IMAG *= sqrt(f), DENS *= f
//                   fluid son level: DENS *= f only (the phase is untouched)
//
// Parameter   :  FaLv     : Father level
//                FaDensSum: Sum of DENS over the PS1^3 cells of the father patch
//                FData    : Interpolated data of the eight sons, [NCOMP_TOTAL][PS2][PS2][PS2]
//-------------------------------------------------------------------------------------------------------
void ELBDM_RefineMass_NewSons( const int FaLv, const int SonPID0, const double FaDensSum, real *FData )
{

   if ( !RM_Armed )  return;

   const int  SonLv  = FaLv + 1;
   const long N3     = CUBE( (long)PS2 );
   real *const FDens = FData + DENS*N3;

   double SonDensSum = 0.0;
   for (long t=0; t<N3; t++)  SonDensSum += (double)FDens[t];

   const double FaMass  = FaDensSum *CUBE( amr->dh[FaLv ] );
   const double SonMass = SonDensSum*CUBE( amr->dh[SonLv] );

   NewSon_t New = { SonPID0, FaMass, SonMass, SonMass, 0.0, 0.0, 0.0 };

   const double f = MassFactor( FaMass, SonMass, New.MaxDev, New.NClamp, New.NSkip );

   double &SonMassEnd = New.SonMassEnd;

   if ( RM_Rescale  &&  !RM_Ledger  &&  f != 1.0 )
   {
      const double SqrtF = sqrt( f );

      for (long t=0; t<N3; t++)  FDens[t] = (real)( (double)FDens[t]*f );

      if ( ELBDM_IsWaveLevel(SonLv) )
      {
         real *const FRe = FData + REAL*N3;
         real *const FIm = FData + IMAG*N3;

         for (long t=0; t<N3; t++)
         {
            FRe[t] = (real)( (double)FRe[t]*SqrtF );
            FIm[t] = (real)( (double)FIm[t]*SqrtF );
         }
      }

      double Sum = 0.0;
      for (long t=0; t<N3; t++)  Sum += (double)FDens[t];
      SonMassEnd = Sum*CUBE( amr->dh[SonLv] );
   }

// invoked by several threads --> sum up later in a fixed order (see ELBDM_RefineMass_End())
#  pragma omp critical
   RM_New.push_back( New );

} // FUNCTION : ELBDM_RefineMass_NewSons



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_RefineMass_RemoveSons
// Description :  Record the mass of eight son patches which are about to be deallocated
//
// Note        :  The father may live on another rank (LOAD_BALANCE) --> the correction is applied in ELBDM_RefineMass_End()
//-------------------------------------------------------------------------------------------------------
void ELBDM_RefineMass_RemoveSons( const int FaLv, const int FaPID, const int SonPID0 )
{

   if ( !RM_Armed )  return;

   double Sum = 0.0;
   for (int SonPID=SonPID0; SonPID<SonPID0+8; SonPID++)  Sum += SumDens( FaLv+1, SonPID );

   RM_DeKey .push_back( PatchPositionKey( FaLv, FaPID ) );
   RM_DeMass.push_back( Sum*CUBE( amr->dh[FaLv+1] ) );

} // FUNCTION : ELBDM_RefineMass_RemoveSons



//-------------------------------------------------------------------------------------------------------
// Function    :  ELBDM_RefineMass_End
// Description :  Rescale the fathers of the removed sons, update their buffer copies, and write the record
//
// Note        :  1. Invoked by EvolveLevel() after Refine() and the subsequent buffer exchanges
//                2. The father data are the result of the last restriction (Flu_FixUp_Restrict in EvolveLevel step 12),
//                   which took place at the same physical time
//                3. Wave father level: REAL,IMAG *= sqrt(f), DENS *= f; fluid father level: DENS *= f only
//-------------------------------------------------------------------------------------------------------
void ELBDM_RefineMass_End( const int FaLv )
{

   if ( !RM_Armed )  return;

   RM_Armed = false;

   std::sort( RM_New.begin(), RM_New.end() );

   for (size_t t=0; t<RM_New.size(); t++)
   {
      const NewSon_t &New = RM_New[t];

      if ( RM_Ledger )  ELBDM_MassLedger_Deposit( FaLv, New.FaMass - New.SonMass );

      RM_Stat[RM_N_REF     ] += 1.0;
      RM_Stat[RM_M_FA_REF  ] += New.FaMass;
      RM_Stat[RM_DM_REF_RAW] += New.SonMass    - New.FaMass;
      RM_Stat[RM_DM_REF_END] += New.SonMassEnd - New.FaMass;
      RM_Stat[RM_NCLAMP_REF] += New.NClamp;
      RM_Stat[RM_NSKIP_REF ] += New.NSkip;

      RM_MaxDevRef = MAX( RM_MaxDevRef, New.MaxDev );
   }


// 1. collect the removed patch groups of all ranks
   int  NHere = (int)RM_DeKey.size();
   int *NRank = new int [MPI_NRank];
   int *Disp  = new int [MPI_NRank];

   MPI_Allgather( &NHere, 1, MPI_INT, NRank, 1, MPI_INT, MPI_COMM_WORLD );

   int NAll = 0;
   for (int r=0; r<MPI_NRank; r++)  {  Disp[r] = NAll;   NAll += NRank[r];  }

   long   *KeyAll  = new long   [NAll+1];
   double *MassAll = new double [NAll+1];
   long   *KeyHere  = new long   [NHere+1];
   double *MassHere = new double [NHere+1];

   for (int t=0; t<NHere; t++)  {  KeyHere[t] = RM_DeKey[t];   MassHere[t] = RM_DeMass[t];  }

   MPI_Allgatherv( KeyHere,  NHere, MPI_LONG,   KeyAll,  NRank, Disp, MPI_LONG,   MPI_COMM_WORLD );
   MPI_Allgatherv( MassHere, NHere, MPI_DOUBLE, MassAll, NRank, Disp, MPI_DOUBLE, MPI_COMM_WORLD );


// 2. rescale the real father patches on this rank
   if ( NAll > 0 )
   {
//    only sort the target patches
      std::vector<long> KeySort( KeyAll, KeyAll+NAll );
      std::vector< std::pair<long,int> > List;

      std::sort( KeySort.begin(), KeySort.end() );

#     pragma omp parallel for schedule( static )
      for (int PID=0; PID<amr->NPatchComma[FaLv][1]; PID++)
      {
         const long Key = PatchPositionKey( FaLv, PID );

         if (  std::binary_search( KeySort.begin(), KeySort.end(), Key )  )
#        pragma omp critical
         List.push_back( std::make_pair( Key, PID ) );
      }

      std::sort( List.begin(), List.end() );

      const int    FluSg = amr->FluSg[FaLv];
      const bool   Wave  = ELBDM_IsWaveLevel( FaLv );
      const double dv    = CUBE( amr->dh[FaLv] );

      for (int t=0; t<NAll; t++)
      {
         const std::vector< std::pair<long,int> >::iterator it
            = std::lower_bound( List.begin(), List.end(), std::make_pair( KeyAll[t], -1 ) );

         if ( it == List.end()  ||  it->first != KeyAll[t] )   continue;     // father is on another rank

         const int PID = it->second;

         if ( amr->patch[0][FaLv][PID]->son != -1 )
            Aux_Error( ERROR_INFO, "derefined father (FaLv %d, PID %d) still has sons (%d) !!\n",
                       FaLv, PID, amr->patch[0][FaLv][PID]->son );

//       the density of refined patches can differ from the square of the wave function (OPT__RESTRICT_GHOST == 2)
         if ( Wave )
         {
            real (*Fluid)[PS1][PS1][PS1] = amr->patch[FluSg][FaLv][PID]->fluid;

            for (int k=0; k<PS1; k++)
            for (int j=0; j<PS1; j++)
            for (int i=0; i<PS1; i++)
               Fluid[DENS][k][j][i] = SQR( Fluid[REAL][k][j][i] ) + SQR( Fluid[IMAG][k][j][i] );
         }

         const double FaMass = SumDens( FaLv, PID )*dv;
         const double f      = MassFactor( MassAll[t], FaMass, RM_MaxDevDe, RM_Stat[RM_NCLAMP_DE], RM_Stat[RM_NSKIP_DE] );

         double FaMassEnd = FaMass;

         if ( RM_Ledger )  ELBDM_MassLedger_Deposit( FaLv, MassAll[t] - FaMass );

         if ( RM_Rescale  &&  !RM_Ledger  &&  f != 1.0 )
         {
            const double SqrtF = sqrt( f );

            for (int k=0; k<PS1; k++)
            for (int j=0; j<PS1; j++)
            for (int i=0; i<PS1; i++)
            {
               real &Dens = amr->patch[FluSg][FaLv][PID]->fluid[DENS][k][j][i];
               Dens = (real)( (double)Dens*f );

               if ( Wave )
               {
                  real &Re = amr->patch[FluSg][FaLv][PID]->fluid[REAL][k][j][i];
                  real &Im = amr->patch[FluSg][FaLv][PID]->fluid[IMAG][k][j][i];
                  Re = (real)( (double)Re*SqrtF );
                  Im = (real)( (double)Im*SqrtF );
               }
            }

            FaMassEnd = SumDens( FaLv, PID )*dv;
         }

         RM_Stat[RM_N_DE     ] += 1.0;
         RM_Stat[RM_M_SON_DE ] += MassAll[t];
         RM_Stat[RM_DM_DE_RAW] += FaMass    - MassAll[t];
         RM_Stat[RM_DM_DE_END] += FaMassEnd - MassAll[t];
      } // for (int t=0; t<NAll; t++)
   } // if ( NAll > 0 )


// 3. reduce the statistics
   double StatAll[RM_NSTAT], MaxDev[2] = { RM_MaxDevRef, RM_MaxDevDe }, MaxDevAll[2];

   MPI_Allreduce( RM_Stat, StatAll,   RM_NSTAT, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
   MPI_Allreduce( MaxDev,  MaxDevAll, 2,        MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );

   if ( (long)StatAll[RM_N_DE] != (long)NAll )
      Aux_Error( ERROR_INFO, "found %ld fathers for %d derefined patch groups at FaLv %d !!\n",
                 (long)StatAll[RM_N_DE], NAll, FaLv );


// 4. update the buffer copies of the modified fathers
   if (  ( RM_Rescale || RM_Ledger )  &&  NAll > 0  )
   {
      if ( ELBDM_IsWaveLevel(FaLv) )
      {
         Buf_GetBufferData( FaLv, amr->FluSg[FaLv], NULL_INT, NULL_INT, DATA_GENERAL, _REAL|_IMAG|_DENS, _NONE,
                            Flu_ParaBuf, USELB_YES );
      }
      else
      {
         Buf_GetBufferData( FaLv, amr->FluSg[FaLv], NULL_INT, NULL_INT, DATA_GENERAL, _DENS, _NONE,
                            Flu_ParaBuf, USELB_YES );
      }
   }


// 5. record
   const double dLeaf = ( RM_Log ) ? LeafMassTwoLevels(FaLv) - RM_LeafBefore : 0.0;

   if ( MPI_Rank == 0  &&  ( StatAll[RM_N_REF] > 0.0  ||  NAll > 0 ) )
   {
      char FileName[2*MAX_STRING];
      sprintf( FileName, "%s/Record__RefineMass", OUTPUT_DIR );

//    keep the file open and only flush it once per root step since opening a file may take tens of milliseconds on network disks
      static FILE *File      = NULL;
      static long  FlushStep = -1;

      if ( File == NULL )
      {
         File = fopen( FileName, "a" );
         if ( File == NULL )   Aux_Error( ERROR_INFO, "cannot open file \"%s\" !!\n", FileName );
         setvbuf( File, NULL, _IOFBF, 1<<20 );
      }
      fprintf( File, "%10ld %16.9e %4d %7ld %15.7e %15.7e %15.7e %11.3e %6ld %6ld %7ld %15.7e %15.7e %15.7e %11.3e %6ld %6ld %15.7e\n",
               Step, Time[FaLv], FaLv,
               (long)StatAll[RM_N_REF], StatAll[RM_M_FA_REF], StatAll[RM_DM_REF_RAW], StatAll[RM_DM_REF_END],
               MaxDevAll[0], (long)StatAll[RM_NCLAMP_REF], (long)StatAll[RM_NSKIP_REF],
               (long)StatAll[RM_N_DE], StatAll[RM_M_SON_DE], StatAll[RM_DM_DE_RAW], StatAll[RM_DM_DE_END],
               MaxDevAll[1], (long)StatAll[RM_NCLAMP_DE], (long)StatAll[RM_NSKIP_DE], dLeaf );
      if ( Step != FlushStep )
      {
         fflush( File );
         FlushStep = Step;
      }
   }


   delete [] NRank;
   delete [] Disp;
   delete [] KeyAll;
   delete [] MassAll;
   delete [] KeyHere;
   delete [] MassHere;

} // FUNCTION : ELBDM_RefineMass_End



#endif // #if ( MODEL == ELBDM )
