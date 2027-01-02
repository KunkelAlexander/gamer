#ifndef __ELBDM_GHOSTBLOCK_H__
#define __ELBDM_GHOSTBLOCK_H__



// ************************************************************************************************
// ** Data structures and routines shared by the files src/Model_ELBDM/ELBDM_GhostBlock*.cpp     **
// ** --> See include/Prototype.h for the routines invoked by other files                        **
// ************************************************************************************************


#include <climits>
#include <vector>
#include <algorithm>
#include <iterator>

extern const std::vector<int> *ELBDM_GhostBlock_Subset;  // patch groups requiring the ghost blocks (NULL --> all)

extern int GB_GridVersion;                               // see ELBDM_GhostBlock_GridChanged()

// see Prepare_PatchData.cpp
void SetTempIntPara( const int lv, const int Sg0, const double PrepTime, const double Time0, const double Time1,
                     bool &IntTime, int &Sg, int &Sg_IntT, real &Weighting, real &Weighting_IntT );


// ghost blocks require the ghost-zone size of the wave solver to be equal to the patch size
#if ( WAVE_SCHEME == WAVE_GRAMFE  &&  FLU_GHOST_SIZE == PS1 )
#  define SUPPORT_GHOST_BLOCK
#endif


#ifdef SUPPORT_GHOST_BLOCK

#define GB_CRS_GHOST  4                                  // coarse ghost cells of a ghost block
#define GB_CRS_NXT    ( PS1/2 + 2*GB_CRS_GHOST )         // size of the coarse region of a ghost block
#define GB_FLU_REF    ( ( 5*GB_CRS_NXT + 5 )*GB_CRS_NXT + 5 )   // central cell of the coarse region of a ghost block
#define GB_NTABLE     64                                 // 4^3 blocks per patch group including ghost zones

// ghost blocks of all levels
struct GhostBlock_t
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

   GhostBlock_t() : TableReady(false), NPG(0), NPatch(0), NCF(0), NPG_Max(0), NCF_Max(0), Version(-1), Table(NULL),
                    CF_PID(NULL), CF_Oct(NULL), Psi(NULL), Pot(NULL), PsiTime(0.0), PotTime(0.0), PsiReady(false),
                    PotReady(false) {}
};

extern GhostBlock_t GhostBlock[NLEVEL];

// sibling index of a cell region (z,y,x = 0/1/2 --> left/center/right)
static const int GB_SibID[3][3][3] = {  { {18, 10, 19}, {14,   4, 16}, {20, 11, 21} },
                                        { { 6,  2,  7}, { 0, 999,  1}, { 8,  3,  9} },
                                        { {22, 12, 23}, {15,   5, 17}, {24, 13, 25} }  };

bool GB_IsEnabled( const int lv, const bool AnyLevel );
void GB_GatherCoarse( const int lv, const int PID, const int Oct, const int Sg, const int Var, real *Out );
void GB_InterpolateBlock( real *In, real *Out, const int NVar, const IntScheme_t IntScheme, const bool Monotonic[] );
void GB_FluidBlock( const int FaLv, const int PID, const int Oct, const int Sg, const int Sg_IntT, const real Weighting,
                    const real Weighting_IntT, const bool Wave, real *Out );

#endif // #ifdef SUPPORT_GHOST_BLOCK



#if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )
// data of the GPU solvers --> see CUAPI_GhostBlock.cu, CUAPI_Asyn_FluidSolver.cu, and CUAPI_Asyn_PoissonGravitySolver.cu
void CUAPI_Synchronize();
extern int  GhostBlock_NPatch;
extern bool GhostBlock_OldPot;
extern real GhostBlock_PotPara[5];
extern bool GhostBlock_StoreDens;
extern bool GhostBlock_StorePsi;
extern int  GhostBlock_NPsiOut;
extern int  GhostBlock_NFluxOut;
extern int  GhostBlock_NPlane;
extern int  GhostBlock_PlaneArray;
extern bool GhostBlock_KeepCache;
extern bool GhostBlock_BlkWave;
extern bool GhostBlock_StoreFluid;

// corrected kick --> see ELBDM_KickCorr.cpp
extern int  ELBDM_KickCorr_Mode;
extern real (*ELBDM_KickCorr_Block)[ CUBE(PS1) ];
extern real (*ELBDM_KickCorr_Result)[PS1][PS1][PS1];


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
   bool              SonOnHost;  // CPU stores the refined patches after the restriction (see GB_UseFixUpGPU())
   bool              DensReady;  // density of the refined patches is in GB_WAVEDENS (see GB_StoreCoveredDens())

   GhostBlockPsi_t() : State(0), N(0), Hash(0), Cache(-1), Time(-1.0), KickDt(0.0), KickC(0.0), SonOnHost(true), DensReady(false) {}
};

extern GhostBlockPsi_t GB_Psi[NLEVEL];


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
};

extern GhostBlockPot_t GB_Pot[NLEVEL];


// array storing the wave function or density and phase of the coarse patches required by level "lv"
static inline int GB_CrsPsiID( const int lv )
{

#  if ( ELBDM_SCHEME == ELBDM_HYBRID )
   return ( amr->use_wave_flag[lv-1] ) ? GB_CRSWAVE : GB_CRSPSI;
#  else
   return GB_CRSWAVE;
#  endif

} // FUNCTION : GB_CrsPsiID


// patches stored on CPU (see GB_GetHostPatch())
struct HostPatch_t
{
   int               Version;    // GB_GridVersion
   int               N;          // number of real patches
   std::vector<char> Need;       // patches required by CPU (the same for all patches in the same patch group)
   std::vector< std::pair<int,int> > Range;   // the same patches sorted into ranges, which may include a few additional patches
   std::vector< std::pair<int,int> > Other;   // all other patches (nothing else)
   std::vector<int>  List;       // the same patches and all buffer patches
   std::vector<char> Flux;       // patch groups at the coarse-fine boundaries: fluxes are required by the parent level
   std::vector<short> Plane;     // flux planes of each patch group required by CPU (one bit per plane)
   std::vector<char> Covered;    // patch groups that do not have to be evolved (see ELBDM_GhostBlock_GetFluidList())
   std::vector<char> Unused;     // patches in these groups that are not adjacent to any other group either

   HostPatch_t() : Version(-1), N(-1) {}
};


// interpolation in time on GPU (see ELBDM_GhostBlock_MidBegin())
struct GhostBlockMid_t
{
   int    State;              // 0/1/2 --> not used/in the middle of a step/the last step has been completed
   int    Version;            // GB_GridVersion of GB_MIDLIST
   double dt, Weight, Time;   // time-step, target time normalized to 0/1 at the beginning/end of the step, target physical time
   int    NPsi, NDens, NFar, NCov;   // number of patches in the lists: wave function, density, far patches, and refined patches
   double DensTime;           // physical time of GB_MIDDENS (fluid levels only)
   bool   SonPsi;             // the density of the finer level is the square of its wave function except for refined patches
   bool   NewOnGPU;           // the results of the fluid solver have been stored in GB_WAVEPSI (fluid levels only)
   std::vector<char> Type;    // 0/1/2 --> far patches/Hermite/linear interpolation

   GhostBlockMid_t() : State(0), Version(-1), NPsi(0), NDens(0), NFar(0), NCov(0), DensTime(NULL_REAL), SonPsi(false),
                       NewOnGPU(false) {}
};

extern GhostBlockMid_t GB_Mid[NLEVEL];


// data of a single level on GPU
struct GhostBlockGPU_t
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
};

extern GhostBlockGPU_t GB_Dev;


// coarse patches on GPU, which only depend on the distribution of patches
struct GhostBlockSlot_t
{
   int    Version;            // version of the distribution of patches (see ELBDM_GhostBlock_GridChanged)
   int    BlkVersion;         // same for GB_BLKNBR and GB_BLKLIST
   int    NSlot, NSlotPsi;    // number of coarse patches; the first NSlotPsi of them are adjacent to ghost blocks
   int    NCenter;            // number of coarse patches with known siblings
   int    NBlkList;           // number of blocks in GB_BLKLIST
   std::vector<int> PID;      // patch indices of the coarse patches
   int    NWaveDens;          // number of patches whose density computed by the wave solver is on GPU; -1 --> not available
   bool   DensFromPsi;        // true/false: this density is the square of GB_WAVEPSI/stored in GB_WAVEDENS
                              // --> real patches on a level cannot change between the wave and Poisson solvers of the same step
   int    CrsVersion;         // SlotVersion of GB_CRSPHI and GB_CRSCORR
   long   CrsEpoch[2][2];     // versions of Phi/Psi stored there
   int    DensCache, CrsCache;   // CUAPI_GhostBlock_CacheVersion() of these arrays
   int    HostVersion;        // same as Version for the arrays on CPU
   int    SlotVersion;        // version of PID[], which does not change if only other levels have been refined
   unsigned long FaHash;      // hash of the patches on the parent level
   int    PhiLoc[2];          // the parent-level Phi at the old/new times is stored in GB_CRSPHI+PhiLoc[]
   std::vector<int> Slot;     // coarse patch --> index in PID[]
   std::vector<int> Center;   // coarse patch --> index of the coarse patches with known siblings
   std::vector<int> RealPID;  // same as PID[] but replace the buffer patches by the corresponding real patches (see SendSlotPID())
   int    PIDVersion;         // SlotVersion of RealPID[] and GB_SLOTPID
   int    DevVersion;         // SlotVersion of the data collected by GPU (see GB_UseDevCoarse())
   double PsiTime [2];        // physical time of the wave function in GB_CRSPSI; NULL_REAL --> not available
   double DensTime[2];        // ...               density       in GB_DEVDENS

   GhostBlockSlot_t() : Version(-1), BlkVersion(-1), NSlot(0), NSlotPsi(0), NCenter(0), NBlkList(0), NWaveDens(-1), DensFromPsi(false),
                        CrsVersion(-1), DensCache(-1), CrsCache(-1), HostVersion(-1), SlotVersion(0), FaHash(0),
                        PIDVersion(-1), DevVersion(-1) {}
};

extern GhostBlockSlot_t GB_Slot[NLEVEL];


// labels and hash value of the positions of all real patches (see GB_GetFlag())
// --> only depend on the distribution of patches --> compute them once after any patch may have changed
struct GhostBlockFlag_t
{
   int               Version, N;
   unsigned long     Hash;
   bool              FixUp;            // GB_UseFixUpGPU()
   std::vector<char> Son, Dirty;       // whether each real patch has sons / may be changed by CPU in the fix-up operations

   GhostBlockFlag_t() : Version(-1), N(-1), Hash(0), FixUp(false) {}
};


// steps whose results are only stored on CPU in the patches required by CPU
// --> see ELBDM_GhostBlock_BeginStep() and GB_GetHostPatch()
extern bool GB_SkipNow  [NLEVEL];      // current step
extern bool GB_SkipStale[NLEVEL];      // previous step --> data on CPU are out of date in all other patches
extern bool GB_SkipDisabled;           // not enough GPU memory


// ELBDM_GhostBlock_Data.cpp
void GB_WarnMemory( const int lv, const int NBlock );
const GhostBlockFlag_t &GB_GetFlag( const int lv );
int GB_FindPotSg( const int lv, const int Sg, const int Mode );
bool GB_UseDevSlot( const int lv );
int GB_LoadPot( const int lv, const int Sg, const int Mode );
void GB_StorePot( const int lv, const int Mode, const int NPG );
bool GB_LoadPsi( const int lv, const double PrepTime, const int PotSg, const int NBlock, const bool Dens,
                 std::vector< std::pair<int,int> > &Range );
bool GB_SendOldPot( const int lv, const int Sg, const int Mode, const std::vector< std::pair<int,int> > &Range );
bool GB_UseDevCoarse( const int lv );
bool GB_HostSlotValid( const int lv );
void GB_SetSlot( const int lv );
int GB_FindReal( const int lv, const int PID );
bool GB_FillBuffer( const int lv, const int ID, const int Offset, const int Stride, const int NField );
bool GB_LoadCoarse( const int lv, const int Mode, int Loc[2] );
void GB_SendCoarsePot( const int lv, const int Mode );
bool GB_PrepareSlot( const int lv );
bool GB_HasWaveDens( const int lv );
void GB_LoadWaveDens( const int lv );
bool GB_GatherPsi( const int lv, const int Loc, const double Time );
void GB_KeepOldCoarse( const int lv, const double Time, const int FluSg );
void GB_KeepNewDens( const int lv, const double Time );

// ELBDM_GhostBlock_SendToGPU.cpp
int GB_GetWeight( const double Time, real &WO, real &WN );
void GB_FixBadBlock( const int lv, const int CrsFluSg[2], const real WO, const real WN, const bool Dens );
bool GB_SendToGPU( const int lv, const double PrepTime, const bool UsePot, const double PoiTimeOld, const bool Restrict=false,
                   const bool Flag=false );

// ELBDM_GhostBlock_Poisson.cpp
void GB_ReceiveRange( const int ID, const size_t BlockSize, const std::vector< std::pair<int,int> > &Range, void *Target );
void GB_SetFarList( const int lv, const std::vector<int> &Far, const std::vector<int> &FaIdx );

// ELBDM_GhostBlock_MidStep.cpp
void GB_MidDens( const int lv, const bool Far );
bool GB_MidPsi( const int lv, const double Time );

// ELBDM_GhostBlock_Host.cpp
const HostPatch_t &GB_GetHostPatch( const int lv );
void GB_SetKeepCache();
bool GB_SkipCoveredPatch( const int lv );

// ELBDM_GhostBlock_FixUp.cpp
bool GB_UseFixUpGPU( const int lv );
void GB_CoveredDiff( const int lv, const int PID, real Diff[] );
void GB_StoreCoveredDens( const int lv );
void GB_LoadCoveredDens( const int lv );

// ELBDM_GhostBlock_Regrid.cpp
bool GB_RegridOnGPU( const int lv );



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_AddRange
// Description :  Add [Begin, End) to a list of ranges in ascending order
//
// Note        :  1. Extend the last range if there are no more than MaxGap elements in between
//-------------------------------------------------------------------------------------------------------
static inline void GB_AddRange( std::vector< std::pair<int,int> > &Range, const int Begin, const int End, const int MaxGap )
{

   if ( Range.empty()  ||  Begin - Range.back().second > MaxGap )
      Range.push_back( std::make_pair( Begin, End ) );
   else
      Range.back().second = End;

} // FUNCTION : GB_AddRange



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_Pack / GB_PackBlock
// Description :  Convert the correction of the kick in a patch to the format described in Macro.h --> same as GB_Pack() on GPU /
//                Get the data of the target block in the format required by the target array
//-------------------------------------------------------------------------------------------------------
static inline void GB_Pack( const real In[], real Out[] )
{

#  ifdef GB_NO_PACK
   memcpy( Out, In, CUBE(PS1)*sizeof(real) );

#  else
   real Min = In[0], Max = In[0], Sum = (real)0.0;

   for (int t=0; t<CUBE(PS1); t++)
   {
      Min  = ( In[t] < Min ) ? In[t] : Min;
      Max  = ( In[t] > Max ) ? In[t] : Max;
      Sum += In[t];
   }

   const real Offset = ( Aux_IsFinite(Sum) ) ? (real)0.5*( Max + Min ) : Sum;
   const real Scale  = ( Max - Min )/(real)65534.0;
   const real _Scale = ( Scale > (real)0.0 ) ? (real)1.0/Scale : (real)0.0;

   for (int t=0; t<CUBE(PS1); t++)
   {
      const real Value = FLOOR( ( In[t] - Offset )*_Scale + (real)0.5 );

      ( (short *)Out )[t] = ( Value > (real)32767.0 ) ? 32767 : ( Value > (real)-32767.0 ) ? (short)Value : -32767;
   }

   Out[ CUBE(PS1)/2     ] = Offset;
   Out[ CUBE(PS1)/2 + 1 ] = Scale;
#  endif

} // FUNCTION : GB_Pack



template <typename Pack_t>
static inline void GB_PackBlock( const int ID, const int NField, const int B, const Pack_t &Pack, real *Data )
{

   if ( GB_IS_PACKED( ID ) )
   {
      real Work[ 2*CUBE(PS1) ] = { (real)0.0 };    // assuming NField <= 2

      Pack( B, Work );

      for (int v=0; v<NField; v++)  GB_Pack( Work + v*CUBE(PS1), Data + v*GB_PACKED_SIZE );
   }

   else
      Pack( B, Data );

} // FUNCTION : GB_PackBlock



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_PackAndSend
// Description :  Collect data block by block and send them to GPU
//
// Note        :  1. Send the data in chunks of GB_BUFFER_SIZE while filling the next chunks
//                   --> The transfer overlaps with the work on CPU
//                2. The order of all operations on the stream is the same as when sending all data at once
//
// Parameter   :  ID         : Target array
//                BlockSize  : Size of one block in bytes before packing (see GB_IS_PACKED() in Macro.h)
//                Begin, End : Range of the blocks
//                Pack       : Function storing the data of the target block
//                Offset     : Location of the first block (Begin = 0) in bytes
//                Stride     : Distance between two blocks in the target array in bytes; 0 --> BlockSize
//-------------------------------------------------------------------------------------------------------
template <typename Pack_t>
static void GB_PackAndSend( const int ID, size_t BlockSize, const int Begin, const int End, const Pack_t &Pack,
                            const size_t Offset=0, size_t Stride=0 )
{

   const int NField = BlockSize/( CUBE(PS1)*sizeof(real) );

   if ( GB_IS_PACKED( ID ) )    BlockSize = NField*GB_PACKED_SIZE*sizeof(real);

   const int Chunk = GB_BUFFER_SIZE/BlockSize;

   if ( Stride == 0 )   Stride = BlockSize;

   for (int B0=Begin; B0<End; B0+=Chunk)
   {
      const int B1  = MIN( B0+Chunk, End );
      char *Buffer = (char *)CUAPI_GhostBlock_GetBuffer();

#     pragma omp parallel for schedule( static )
      for (int B=B0; B<B1; B++)  GB_PackBlock( ID, NField, B, Pack, (real *)( Buffer + (size_t)( B - B0 )*BlockSize ) );

      CUAPI_GhostBlock_SendBuffer( ID, Offset + B0*Stride, BlockSize, Stride, B1-B0 );
   }

} // FUNCTION : GB_PackAndSend



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_PackAndSendRange
// Description :  Same as GB_PackAndSend() but for a list of ranges
//
// Note        :  Short ranges are collected and then distributed by GPU
//                --> Starting all threads and a transfer for each range takes much longer than sending the data
//
// Parameter   :  ID        : Target array
//                NField    : Number of fields in each block
//                Range     : Ranges of the blocks
//                Begin,End : Skip all blocks outside this range
//                Pack      : Function storing the data of the target block
//                Stride    : Number of fields between two blocks in the target array; 0 --> NField
//-------------------------------------------------------------------------------------------------------
template <typename Pack_t>
static void GB_PackAndSendRange( const int ID, const int NField, const std::vector< std::pair<int,int> > &Range,
                                 const int Begin, const int End, const Pack_t &Pack, int Stride=0 )
{

   if ( Stride == 0 )   Stride = NField;

   const size_t BlockSize = NField*GB_FIELD_SIZE( ID )*sizeof(real);
   const int    Chunk     = GB_BUFFER_SIZE/( BlockSize + sizeof(int) );
   static std::vector<int> List;

   List.clear();

   for (size_t t=0; t<Range.size(); t++)
   for (int B=MAX( Range[t].first, Begin ); B<MIN( Range[t].second, End ); B++)    List.push_back( B );

   const int N = List.size();

// long ranges: no need to distribute the data
   if (  (size_t)N >= Range.size()*Chunk/4  ||  !CUAPI_GhostBlock_Allocate( GB_BUFFER, GB_BUFFER_SIZE )  )
   {
      for (size_t t=0; t<Range.size(); t++)
         GB_PackAndSend( ID, NField*CUBE(PS1)*sizeof(real), MAX( Range[t].first, Begin ), MIN( Range[t].second, End ), Pack,
                         0, Stride*GB_FIELD_SIZE( ID )*sizeof(real) );

      return;
   }

   for (int N0=0; N0<N; N0+=Chunk)
   {
      const int    N1       = MIN( N0+Chunk, N );
      const size_t DataSize = ( N1 - N0 )*BlockSize;
      char        *Buffer   = (char *)CUAPI_GhostBlock_GetBuffer();
      int         *Idx      = (int  *)( Buffer + DataSize );

#     pragma omp parallel for schedule( static ) if( N1-N0 > 16 )
      for (int n=N0; n<N1; n++)
      {
         Idx[n-N0] = List[n];

         GB_PackBlock( ID, NField, List[n], Pack, (real *)( Buffer + (size_t)( n - N0 )*BlockSize ) );
      }

      CUAPI_GhostBlock_ScatterBuffer( ID, NField, Stride, N1-N0, DataSize );
   }

} // FUNCTION : GB_PackAndSendRange



//-------------------------------------------------------------------------------------------------------
// Function    :  GB_SendBlock
// Description :  Overwrite individual blocks on GPU
//
// Parameter   :  ID     : Target array
//                List   : Indices of the target blocks
//                Offset : Location of the target data in each block (in units of PS1^3 cells)
//                Stride : Size of each block
//                NField : Number of fields to be copied
//                Pack   : Function storing the data of the t-th block
//
// Return      :  true/false: success/failure
//-------------------------------------------------------------------------------------------------------
template <typename Pack_t>
static bool GB_SendBlock( const int ID, const std::vector<int> &List, const int Offset, const int Stride, const int NField,
                          const Pack_t &Pack )
{

   const int    N         = List.size();
   const int    Size      = NField*GB_FIELD_SIZE( ID );
   const size_t BlockSize = Size*sizeof(real);

   if ( N == 0 )  return true;

   if (  !CUAPI_GhostBlock_Allocate( GB_STAGE,    N*BlockSize   )  ||
         !CUAPI_GhostBlock_Allocate( GB_STAGEIDX, N*sizeof(int) )  )   return false;

// the previous transfer may not be finished yet
   CUAPI_Synchronize();

   real *h_Data = (real *)CUAPI_GhostBlock_Host( GB_STAGE    );
   int  *h_Idx  = (int  *)CUAPI_GhostBlock_Host( GB_STAGEIDX );

#  pragma omp parallel for schedule( static )
   for (int t=0; t<N; t++)
   {
      h_Idx[t] = List[t];

      GB_PackBlock( ID, NField, List[t], Pack, h_Data + (size_t)t*Size );
   }

   CUAPI_GhostBlock_Send( GB_STAGE,    0, N*BlockSize );
   CUAPI_GhostBlock_Send( GB_STAGEIDX, 0, N*sizeof(int) );
   CUAPI_GhostBlock_Scatter( N, ID, Offset, Stride, NField, GB_STAGE );

   return true;

} // FUNCTION : GB_SendBlock
#endif // #if ( defined GPU  &&  defined SUPPORT_GHOST_BLOCK )



#endif // #ifndef __ELBDM_GHOSTBLOCK_H__
