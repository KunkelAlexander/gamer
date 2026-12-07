#include "GAMER.h"

#if ( MODEL == ELBDM )

#include <complex.h>
#include <cmath>

#define flag_spectral_float double
typedef std::complex<real>                complex_type;
typedef std::complex<flag_spectral_float> flag_spectral_complex_type;


// GramFE parameters for extension of size 14
#define FLAG_SPECTRAL_ORDER   14
#define FLAG_SPECTRAL_NDELTA  14
#define FLAG_SPECTRAL_ND      32

const static flag_spectral_float  Flag_Spectral_Polynomials[FLAG_SPECTRAL_ORDER][FLAG_SPECTRAL_NDELTA] = {
{0.2672612419124243965384835064469370990991592407226562500000000000, 0.2672612419124243965384835064469370990991592407226562500000000000, 0.2672612419124243965384835064469370990991592407226562500000000000, 0.2672612419124243965384835064469370990991592407226562500000000000, 0.2672612419124243965384835064469370990991592407226562500000000000, 0.2672612419124243965384835064469370990991592407226562500000000000, 0.2672612419124243965384835064469370990991592407226562500000000000, 0.2672612419124243965384835064469370990991592407226562500000000000, 0.2672612419124243965384835064469370990991592407226562500000000000, 0.2672612419124243965384835064469370990991592407226562500000000000, 0.2672612419124243965384835064469370990991592407226562500000000000, 0.2672612419124243965384835064469370990991592407226562500000000000, 0.2672612419124243965384835064469370990991592407226562500000000000, 0.2672612419124243965384835064469370990991592407226562500000000000},
{-0.4309458036856673168735198942158604040741920471191406250000000000, -0.3646464492724877382023862537607783451676368713378906250000000000, -0.2983470948593081595312526133056962862610816955566406250000000000, -0.2320477404461285531045433572217007167637348175048828125000000000, -0.1657483860329489744334097167666186578571796417236328125000000000, -0.0994490316197693818844882684970798436552286148071289062500000000, -0.0331496772065897962744607241347694071009755134582519531250000000, 0.0331496772065897962744607241347694071009755134582519531250000000, 0.0994490316197693818844882684970798436552286148071289062500000000, 0.1657483860329489744334097167666186578571796417236328125000000000, 0.2320477404461285531045433572217007167637348175048828125000000000, 0.2983470948593081595312526133056962862610816955566406250000000000, 0.3646464492724877382023862537607783451676368713378906250000000000, 0.4309458036856673168735198942158604040741920471191406250000000000},
{0.4818120558297157574045854744326788932085037231445312500000000000, 0.2594372608313854078332383323868270963430404663085937500000000000, 0.0741249316661101165237823806819505989551544189453125000000000000, -0.0741249316661101165237823806819505989551544189453125000000000000, -0.1853123291652752913094559517048764973878860473632812500000000000, -0.2594372608313854078332383323868270963430404663085937500000000000, -0.2964997266644404660951295227278023958206176757812500000000000000, -0.2964997266644404660951295227278023958206176757812500000000000000, -0.2594372608313854078332383323868270963430404663085937500000000000, -0.1853123291652752913094559517048764973878860473632812500000000000, -0.0741249316661101165237823806819505989551544189453125000000000000, 0.0741249316661101165237823806819505989551544189453125000000000000, 0.2594372608313854078332383323868270963430404663085937500000000000, 0.4818120558297157574045854744326788932085037231445312500000000000},
{-0.4585783658733355583336788185988552868366241455078125000000000000, -0.0352752589133335028859228543751669349148869514465332031250000000, 0.2116515534800010311933249340654583647847175598144531250000000000, 0.3142704885006075699038774473592638969421386718750000000000000000, 0.3046499633424257225122744330292334780097007751464843750000000000, 0.2148583951993949803238592721754685044288635253906250000000000000, 0.0769642012654549179107021927848109044134616851806640625000000000, -0.0769642012654549179107021927848109044134616851806640625000000000, -0.2148583951993949803238592721754685044288635253906250000000000000, -0.3046499633424257225122744330292334780097007751464843750000000000, -0.3142704885006075699038774473592638969421386718750000000000000000, -0.2116515534800010311933249340654583647847175598144531250000000000, 0.0352752589133335028859228543751669349148869514465332031250000000, 0.4585783658733355583336788185988552868366241455078125000000000000},
{0.3875694570442999031811837085115257650613784790039062500000000000, -0.2086912461007768837539799733349354937672615051269531250000000000, -0.3577564218870460943655587016110075637698173522949218750000000000, -0.2493453849515775699874353676932514645159244537353515625000000000, -0.0352335870040272683412219123511022189632058143615722656250000000, 0.1707473831733629099360882719338405877351760864257812500000000000, 0.2927097997257649963920300706377020105719566345214843750000000000, 0.2927097997257649963920300706377020105719566345214843750000000000, 0.1707473831733629099360882719338405877351760864257812500000000000, -0.0352335870040272683412219123511022189632058143615722656250000000, -0.2493453849515775699874353676932514645159244537353515625000000000, -0.3577564218870460943655587016110075637698173522949218750000000000, -0.2086912461007768837539799733349354937672615051269531250000000000, 0.3875694570442999031811837085115257650613784790039062500000000000},
{-0.2948961391092899120280890201684087514877319335937500000000000000, 0.3856334126813791285393051566643407568335533142089843750000000000, 0.2722118207162676495336484094877960160374641418457031250000000000, -0.0577419013640567690970328840194270014762878417968750000000000000, -0.2866472960572818418079066304926527664065361022949218750000000000, -0.2990205606352939748937558306352002546191215515136718750000000000, -0.1237326457801216500476115811579802539199590682983398437500000000, 0.1237326457801216500476115811579802539199590682983398437500000000, 0.2990205606352939748937558306352002546191215515136718750000000000, 0.2866472960572818418079066304926527664065361022949218750000000000, 0.0577419013640567690970328840194270014762878417968750000000000000, -0.2722118207162676495336484094877960160374641418457031250000000000, -0.3856334126813791285393051566643407568335533142089843750000000000, 0.2948961391092899120280890201684087514877319335937500000000000000},
{0.2027563273040598468277551091887289658188819885253906250000000000, -0.4523025762936719873508195632894057780504226684570312500000000000, -0.0155966405618507587826915283812923007644712924957275390625000000, 0.3218579461400111196844875394162954762578010559082031250000000000, 0.2623071367220354832561213243025122210383415222167968750000000000, -0.0354469103678426294967707121941202785819768905639648437500000000, -0.2835752829427410359741656975529622286558151245117187500000000000, -0.2835752829427410359741656975529622286558151245117187500000000000, -0.0354469103678426294967707121941202785819768905639648437500000000, 0.2623071367220354832561213243025122210383415222167968750000000000, 0.3218579461400111196844875394162954762578010559082031250000000000, -0.0155966405618507587826915283812923007644712924957275390625000000, -0.4523025762936719873508195632894057780504226684570312500000000000, 0.2027563273040598468277551091887289658188819885253906250000000000},
{-0.1257441362172087295778766247167368419468402862548828125000000000, 0.4159229121030749709575502492953091859817504882812500000000000000, -0.2611608982972796755284150549414334818720817565917968750000000000, -0.3104033572354872316800822318327846005558967590332031250000000000, 0.0835363142701736199891016099172702524811029434204101562500000000, 0.3297486089612116644254058428487041965126991271972656250000000000, 0.1758659247793128987957800291042076423764228820800781250000000000, -0.1758659247793128987957800291042076423764228820800781250000000000, -0.3297486089612116644254058428487041965126991271972656250000000000, -0.0835363142701736199891016099172702524811029434204101562500000000, 0.3104033572354872316800822318327846005558967590332031250000000000, 0.2611608982972796755284150549414334818720817565917968750000000000, -0.4159229121030749709575502492953091859817504882812500000000000000, 0.1257441362172087295778766247167368419468402862548828125000000000},
{0.0699086407042275592704783093722653575241565704345703125000000000, -0.3172776770422635062018912321946118026971817016601562500000000000, 0.4248294319718443623479231519013410434126853942871093750000000000, 0.0376431142253532968755536103344638831913471221923828125000000000, -0.3495432035211377685968159312324132770299911499023437500000000000, -0.1344396936619760840603277074478683061897754669189453125000000000, 0.2688793873239521681206554148957366123795509338378906250000000000, 0.2688793873239521681206554148957366123795509338378906250000000000, -0.1344396936619760840603277074478683061897754669189453125000000000, -0.3495432035211377685968159312324132770299911499023437500000000000, 0.0376431142253532968755536103344638831913471221923828125000000000, 0.4248294319718443623479231519013410434126853942871093750000000000, -0.3172776770422635062018912321946118026971817016601562500000000000, 0.0699086407042275592704783093722653575241565704345703125000000000},
{-0.0344591278812576007339885109104216098785400390625000000000000000, 0.2041040651428334962158572807311429642140865325927734375000000000, -0.4320644495880761049022567021893337368965148925781250000000000000, 0.2836251294841972137028562883642734959721565246582031250000000000, 0.2359124908793789887617720069101778790354728698730468750000000000, -0.2783237251947729418155574876436730846762657165527343750000000000, -0.2385631930240910969498457916415645740926265716552734375000000000, 0.2385631930240910969498457916415645740926265716552734375000000000, 0.2783237251947729418155574876436730846762657165527343750000000000, -0.2359124908793789887617720069101778790354728698730468750000000000, -0.2836251294841972137028562883642734959721565246582031250000000000, 0.4320644495880761049022567021893337368965148925781250000000000000, -0.2041040651428334962158572807311429642140865325927734375000000000, 0.0344591278812576007339885109104216098785400390625000000000000000},
{0.0147897728358395794817647939112248423043638467788696289062500000, -0.1103544588520337932369130840015714056789875030517578125000000000, 0.3276503520555230086763742747280048206448554992675781250000000000, -0.4459685347422396306527048182033468037843704223632812500000000000, 0.1422093541907651914613097687833942472934722900390625000000000000, 0.3174112785537879233288549585267901420593261718750000000000000000, -0.2457377640416422426294928982315468601882457733154296875000000000, -0.2457377640416422426294928982315468601882457733154296875000000000, 0.3174112785537879233288549585267901420593261718750000000000000000, 0.1422093541907651914613097687833942472934722900390625000000000000, -0.4459685347422396306527048182033468037843704223632812500000000000, 0.3276503520555230086763742747280048206448554992675781250000000000, -0.1103544588520337932369130840015714056789875030517578125000000000, 0.0147897728358395794817647939112248423043638467788696289062500000},
{-0.0053617479838052716639706929413478064816445112228393554687500000, 0.0490806161594482537324779514165129512548446655273437500000000000, -0.1913731588065881450422267562316847033798694610595703125000000000, 0.3992440037171925415471207543305354192852973937988281250000000000, -0.4310020494674237645504888405412202700972557067871093750000000000, 0.0952741372506936690101042586320545524358749389648437500000000000, 0.3266541848595211350314571063790936022996902465820312500000000000, -0.3266541848595211350314571063790936022996902465820312500000000000, -0.0952741372506936690101042586320545524358749389648437500000000000, 0.4310020494674237645504888405412202700972557067871093750000000000, -0.3992440037171925415471207543305354192852973937988281250000000000, 0.1913731588065881450422267562316847033798694610595703125000000000, -0.0490806161594482537324779514165129512548446655273437500000000000, 0.0053617479838052716639706929413478064816445112228393554687500000},
{0.0015503894602372355823738381275234132772311568260192871093750000, -0.0170542840626095905387504814143539988435804843902587890625000000, 0.0837210308528107266523576868166856002062559127807617187500000000, -0.2387599768765342744814006437081843614578247070312500000000000000, 0.4263571015652398155104663146630628034472465515136718750000000000, -0.4604656696904589896490733735845424234867095947265625000000000000, 0.2046514087513151003427935847867047414183616638183593750000000000, 0.2046514087513151003427935847867047414183616638183593750000000000, -0.4604656696904589896490733735845424234867095947265625000000000000, 0.4263571015652398155104663146630628034472465515136718750000000000, -0.2387599768765342744814006437081843614578247070312500000000000000, 0.0837210308528107266523576868166856002062559127807617187500000000, -0.0170542840626095905387504814143539988435804843902587890625000000, 0.0015503894602372355823738381275234132772311568260192871093750000},
{-0.0003100778920474471056327459006496383153717033565044403076171875, 0.0040310125966168128611166743269222934031859040260314941406250000, -0.0241860755797008754319765699847266660071909427642822265625000000, 0.0886822771255698777403964072618691716343164443969726562500000000, -0.2217056928139246874120971142474445514380931854248046875000000000, 0.3990702470650644428928899287711828947067260742187500000000000000, -0.5320936627534192941979540592001285403966903686523437500000000000, 0.5320936627534192941979540592001285403966903686523437500000000000, -0.3990702470650644428928899287711828947067260742187500000000000000, 0.2217056928139246874120971142474445514380931854248046875000000000, -0.0886822771255698777403964072618691716343164443969726562500000000, 0.0241860755797008754319765699847266660071909427642822265625000000, -0.0040310125966168128611166743269222934031859040260314941406250000, 0.0003100778920474471056327459006496383153717033565044403076171875},
};



//-------------------------------------------------------------------------------------------------------
// OPT__FLAG_SPECTRAL_MODE 2: resolution criterion in units of the local phase advance per cell
//
// Idea        :  For every window of FLAG_SPECTRAL_M2_NWIN consecutive cells along a row, take the
//                per-edge phase advance  theta_e = | arg( psi_{t+1} conj(psi_t) ) |  (radians per cell, = k dx
//                for a plane wave, i.e. 2*pi/PPW) with the energy weight  w_e = ( |psi_t|^2 + |psi_{t+1}|^2 ) / 2 .
//                The window value is the energy-weighted upper quantile of theta_e: the largest theta such that
//                at least a fraction FLAG_SPECTRAL_M2_QFRAC of the window energy sits on edges with an advance
//                >= theta.  A cell keeps the maximum over all windows (3 directions) that cover it.
//                --> the value is the local k dx in radians and does not depend on the wave amplitude, on the
//                    phase, on the level or on a low-level broadband noise floor; the threshold has the same
//                    meaning on every level:  threshold = 2*pi/PPW_min  (1.40 <-> 4.5 PPW, pi/2 <-> 4 PPW)
//                --> edges where |psi| is small carry little weight, so nodes/vortex cores do not trigger it
//
// Note        :  Window length 8 and quantile 0.25 were tuned offline on a halo snapshot (see REPORT.md)
//-------------------------------------------------------------------------------------------------------
#define FLAG_SPECTRAL_M2_NWIN    8
#define FLAG_SPECTRAL_M2_QFRAC   0.25

static void Prepare_for_Spectral_Criterion_Mode2( const real *Var1D, real *Cond3D )
{

   const int  GhostSize = 1;
   const int  Size1D    = PS2 + 2*GhostSize;
   const int  NWin      = FLAG_SPECTRAL_M2_NWIN;
   const int  NEdge     = NWin - 1;
   const int  NRowEdge  = Size1D - 1;

   const real* Re1D = Var1D;
   const real* Im1D = Var1D + CUBE(Size1D);

   flag_spectral_float Th[Size1D], Wt[Size1D];     // per-edge phase advance and energy weight of one row

   for (int t=0; t<CUBE(PS2); t++)   Cond3D[t] = (real)0.0;

   for (int XYZ=0; XYZ<3; ++XYZ)
   for (int k=GhostSize; k<Size1D-GhostSize; k++)
   for (int j=GhostSize; j<Size1D-GhostSize; j++)
   {
//    1. edge quantities of this row (same indexing convention as the other modes)
      flag_spectral_float ReP=0, ImP=0;

      for (int i=0; i<Size1D; i++)
      {
         int index;

         switch ( XYZ )
         {
            case 0:  index = IDX321( k, j, i, Size1D, Size1D );   break;
            case 1:  index = IDX321( k, i, j, Size1D, Size1D );   break;
            default: index = IDX321( i, k, j, Size1D, Size1D );   break;
         }

         const flag_spectral_float Re = Re1D[index];
         const flag_spectral_float Im = Im1D[index];

         if ( i > 0 )
         {
//          psi_i * conj(psi_{i-1})
            const flag_spectral_float ZRe = Re*ReP + Im*ImP;
            const flag_spectral_float ZIm = Im*ReP - Re*ImP;
            Th[i-1] = fabs( atan2( ZIm, ZRe ) );
            Wt[i-1] = (flag_spectral_float)0.5*( Re*Re + Im*Im + ReP*ReP + ImP*ImP );
         }

         ReP = Re;   ImP = Im;
      } // i


//    2. all windows of this row (stride 1)
      for (int s=0; s<=Size1D-NWin; s++)
      {
         flag_spectral_float th[FLAG_SPECTRAL_M2_NWIN-1], wt[FLAG_SPECTRAL_M2_NWIN-1], Tot = 0;

//       insertion sort of the NEdge edges in descending order of the phase advance
         for (int e=0; e<NEdge; e++)
         {
            const flag_spectral_float t0 = Th[s+e], w0 = Wt[s+e];
            int m = e;
            while ( m > 0  &&  th[m-1] < t0 )   {  th[m] = th[m-1];  wt[m] = wt[m-1];  m--;  }
            th[m] = t0;   wt[m] = w0;
            Tot  += w0;
         }

         if ( Tot <= (flag_spectral_float)1.0e-30 )   continue;

         const flag_spectral_float Target = (flag_spectral_float)FLAG_SPECTRAL_M2_QFRAC * Tot;
         flag_spectral_float Cum = 0, WindowCond = th[NEdge-1];

         for (int e=0; e<NEdge; e++)
         {
            Cum += wt[e];
            if ( Cum >= Target )   {  WindowCond = th[e];  break;  }
         }

         if ( WindowCond <= (flag_spectral_float)0.0 )   continue;

//       3. write the window value to the physical cells covered by the window (array index 1..PS2)
         const int idx_lo = MAX( s,            1   );
         const int idx_hi = MIN( s + NWin - 1, PS2 );

         for (int ii=idx_lo; ii<=idx_hi; ii++)
         {
            int ix, iy, iz;

            switch ( XYZ )
            {
               case 0:  ix = k - 1;   iy = j - 1;    iz = ii - 1;   break;
               case 1:  ix = k - 1;   iy = ii - 1;   iz = j - 1;    break;
               default: ix = ii - 1;  iy = k - 1;    iz = j - 1;    break;
            }

            const int idx = IDX321( ix, iy, iz, PS2, PS2 );
            Cond3D[idx] = MAX( Cond3D[idx], (real)WindowCond );
         } // ii
      } // s
   } // XYZ, k, j

} // FUNCTION : Prepare_for_Spectral_Criterion_Mode2




//-------------------------------------------------------------------------------------------------------
// Function    :  Prepare_for_Spectral_Criterion
// Description :  Evaluate the magnitude of the coefficients of a polynomial expansion of the wave function.
//                The coefficients of the polynomials can be shown to decay exponentially for a well-resolved function.
//                Therefore, one can check whether the coefficients of the higher-order polynomials are sufficiently small.
//                This function checks the polynomial coefficients of order (13 - OPT__FLAG_SPECTRAL_N + 1) to order 13.
//                If the function is not well-resolved, they will be large.
//
// Note        :  1. This function is called once per patch group by Flag_Real()
//                2. The size of the array Var1D must be PS2 + 2
//                   --> Assume a ghost size of 1
//
// Parameter   :  Var1D : Array storing the input real and imaginary parts
//                Cond  : Reference to a floating-point variable storing the magnitude
//                        of the largest coefficient
//
// Return      :  Cond
//-------------------------------------------------------------------------------------------------------
void Prepare_for_Spectral_Criterion( const real *Var1D, real& Cond )
{

// set the stride to a small value to sample the wave function evenly
   const size_t Stride    = 1;
   const size_t GhostSize = 1;
   const size_t Size1D    = PS2 + 2*GhostSize;
   const size_t MaxOrder  = 14;
   const size_t NField    = 2;
// number of coefficients to consider for checking whether expansion has converged
   const size_t NCutoff   = OPT__FLAG_SPECTRAL_N;


// check
#  ifdef GAMER_DEBUG
   if ( NCutoff < 1  ||  NCutoff > MaxOrder )
      Aux_Error( ERROR_INFO, "OPT__FLAG_SPECTRAL_N = %d outside of valid range [1, %d] !!\n",
                 OPT__FLAG_SPECTRAL_N, MaxOrder );
#  endif

// OPT__FLAG_SPECTRAL_MODE 2: scalar condition = maximum of the per-cell condition (identical to the Local version)
   if ( OPT__FLAG_SPECTRAL_MODE == 2 )
   {
      real Cond3D_M2[CUBE(PS2)];

      Prepare_for_Spectral_Criterion_Mode2( Var1D, Cond3D_M2 );

      Cond = (real)0.0;
      for (size_t t=0; t<CUBE(PS2); t++)   Cond = MAX( Cond, Cond3D_M2[t] );

      return;
   }

   const real* Re1D = Var1D;
   const real* Im1D = Var1D + CUBE(Size1D);

   real Row[NField][Size1D];  // array for reading input data

// initialise with 0
   Cond = 0;

// iterate over 3 dimensions and sample the physical 2D arrays with a stride
   for (size_t XYZ=0; XYZ<3; ++XYZ)
   for (size_t k=GhostSize; k<Size1D-GhostSize; k+=Stride)
   for (size_t j=GhostSize; j<Size1D-GhostSize; j+=Stride)
   {
//    read one column of data from 3D block
      for (size_t i=0; i<Size1D; ++i) {
         size_t index;

         switch ( XYZ )
         {
            case 0:
               index = IDX321( k, j, i, Size1D, Size1D );
               break;
            case 1:
               index = IDX321( k, i, j, Size1D, Size1D );
               break;
            case 2:
               index = IDX321( i, k, j, Size1D, Size1D );
               break;
         }

         Row[0][i] = Re1D[index];
         Row[1][i] = Im1D[index];
      } // i

//    OPT__FLAG_SPECTRAL_MODE 1: amplitude-independent, phase-invariant criterion
//    --> the Gram basis is orthonormal, so the squared norm of a 14-point window equals the sum of its squared coefficients
//    --> Cond = sqrt( sum over the NCutoff highest orders and over Re/Im of c^2 ) / sqrt( |Re|^2 + |Im|^2 over the window ),
//        i.e. the fraction of the window's signal in the highest orders (about 0.035 at 4 points per wavelength for a plane wave)
//    --> this removes the dependence of the enforced PPW on the density and on the phase of the wave in the window
      if ( OPT__FLAG_SPECTRAL_MODE == 1 )
      {
         for (int side=0; side<2; side++)
         {
            const size_t Off = ( side == 0 ) ? 0 : Size1D - MaxOrder;
            flag_spectral_float Norm2 = 0, Coeff2 = 0;

            for (int t=0; t<MaxOrder; t++)   Norm2 += SQR( (flag_spectral_float)Row[0][Off+t] ) + SQR( (flag_spectral_float)Row[1][Off+t] );

            if ( Norm2 <= (flag_spectral_float)1.0e-30 )    continue;

            for (int i=0; i<NCutoff; ++i)
            for (int l=0; l<NField; l++)
            {
               flag_spectral_float Coeff = 0;
               for (int t=0; t<MaxOrder; t++)   Coeff += Flag_Spectral_Polynomials[ MaxOrder - NCutoff + i ][t] * Row[l][ Off + t ];
               Coeff2 += SQR( Coeff );
            }

            Cond = MAX( Cond, (real)SQRT( Coeff2 / Norm2 ) );
         }
         continue;
      }

//    compute polynomial expansions of real and imaginary parts
      for (int i=0; i<NCutoff; ++i)
      {
         for (int l=0; l<NField; l++) {
            flag_spectral_float LCoeff = 0;
            flag_spectral_float RCoeff = 0;
            for (int t=0; t<MaxOrder; t++) {
               LCoeff += Flag_Spectral_Polynomials[ MaxOrder - NCutoff + i ][t] * Row[l][                     t ];   // left boundary
               RCoeff += Flag_Spectral_Polynomials[ MaxOrder - NCutoff + i ][t] * Row[l][ Size1D - MaxOrder + t ];   // right boundary
            } // t
            Cond = MAX( Cond, abs(LCoeff) );
            Cond = MAX( Cond, abs(RCoeff) );
         } // l
      } // i
   } // XYZ, k,j

} // FUNCTION : Prepare_for_Spectral_Criterion




//-------------------------------------------------------------------------------------------------------
// Function    :  Prepare_for_Spectral_Criterion_Local
// Description :  Local (per-row, per-cell) version of Prepare_for_Spectral_Criterion().
//                The same 14-cell window estimator is applied to every row in all three directions at
//                both ends, but instead of returning a single maximum, each window value is written to
//                the physical cells covered by that window.  Each cell keeps the maximum over all
//                windows covering it (2 sides x 3 directions).
//
// Note        :  1. The global maximum of Cond3D is identical to the scalar returned by
//                   Prepare_for_Spectral_Criterion() for the same input data.
//                2. Cond3D must have CUBE(PS2) = (2*PATCH_SIZE)^3 elements.
//                3. The window is 14 cells long (FLAG_SPECTRAL_ORDER).  The input array includes one
//                   ghost cell per side, so array index 1..PS2 corresponds to the physical cells.
//
// Parameter   :  Var1D : Array storing the input real and imaginary parts (size 2*CUBE(PS2+2))
//                Cond3D: Output array of size CUBE(PS2)
//
// Return      :  Cond3D
//-------------------------------------------------------------------------------------------------------
void Prepare_for_Spectral_Criterion_Local( const real *Var1D, real *Cond3D )
{

   const size_t Stride    = 1;
   const size_t GhostSize = 1;
   const size_t Size1D    = PS2 + 2*GhostSize;
   const size_t MaxOrder  = 14;
   const size_t NField    = 2;
   const size_t NCutoff   = OPT__FLAG_SPECTRAL_N;

#  ifdef GAMER_DEBUG
   if ( NCutoff < 1  ||  NCutoff > MaxOrder )
      Aux_Error( ERROR_INFO, "OPT__FLAG_SPECTRAL_N = %d outside of valid range [1, %d] !!\n",
                 OPT__FLAG_SPECTRAL_N, MaxOrder );
#  endif

   if ( OPT__FLAG_SPECTRAL_MODE == 2 )
   {
      Prepare_for_Spectral_Criterion_Mode2( Var1D, Cond3D );
      return;
   }

   const real* Re1D = Var1D;
   const real* Im1D = Var1D + CUBE(Size1D);

   real Row[NField][Size1D];

// initialise with 0
   for (size_t t=0; t<CUBE(PS2); t++)   Cond3D[t] = (real)0.0;

// iterate over the 3 dimensions and over all transverse rows
   for (size_t XYZ=0; XYZ<3; ++XYZ)
   for (size_t k=GhostSize; k<Size1D-GhostSize; k+=Stride)
   for (size_t j=GhostSize; j<Size1D-GhostSize; j+=Stride)
   {
//    read one column of data from the 3D block
      for (size_t i=0; i<Size1D; ++i) {
         size_t index;

         switch ( XYZ )
         {
            case 0:
               index = IDX321( k, j, i, Size1D, Size1D );
               break;
            case 1:
               index = IDX321( k, i, j, Size1D, Size1D );
               break;
            case 2:
               index = IDX321( i, k, j, Size1D, Size1D );
               break;
         }

         Row[0][i] = Re1D[index];
         Row[1][i] = Im1D[index];
      } // i

//    evaluate both ends of the row
      for (int side=0; side<2; side++)
      {
         const size_t Off = ( side == 0 ) ? 0 : Size1D - MaxOrder;
         flag_spectral_float WindowCond = 0;

         if ( OPT__FLAG_SPECTRAL_MODE == 1 )
         {
            flag_spectral_float Norm2 = 0, Coeff2 = 0;

            for (int t=0; t<MaxOrder; t++)
               Norm2 += SQR( (flag_spectral_float)Row[0][Off+t] ) + SQR( (flag_spectral_float)Row[1][Off+t] );

            if ( Norm2 <= (flag_spectral_float)1.0e-30 )    continue;

            for (int i=0; i<NCutoff; ++i)
            for (int l=0; l<NField; l++)
            {
               flag_spectral_float Coeff = 0;
               for (int t=0; t<MaxOrder; t++)   Coeff += Flag_Spectral_Polynomials[ MaxOrder - NCutoff + i ][t] * Row[l][ Off + t ];
               Coeff2 += SQR( Coeff );
            }

            WindowCond = (flag_spectral_float)SQRT( Coeff2 / Norm2 );
         }

         else // absolute coefficient
         {
            for (int i=0; i<NCutoff; ++i)
            for (int l=0; l<NField; l++)
            {
               flag_spectral_float Coeff = 0;
               for (int t=0; t<MaxOrder; t++)
                  Coeff += Flag_Spectral_Polynomials[ MaxOrder - NCutoff + i ][t] * Row[l][ Off + t ];
               WindowCond = MAX( WindowCond, (flag_spectral_float)abs( Coeff ) );
            }
         }

         if ( WindowCond <= (flag_spectral_float)0.0 )   continue;

//       write the window value to the physical cells covered by the window
//       --> array index 1..PS2 corresponds to the physical cells of the patch group
         const int idx_lo = MAX( (int)Off,                 1        );
         const int idx_hi = MIN( (int)(Off + MaxOrder - 1), (int)PS2 );

         for (int ii=idx_lo; ii<=idx_hi; ii++)
         {
            int ix, iy, iz;

            switch ( XYZ )
            {
               case 0:  // row along z, transverse x=k, y=j
                  ix = (int)k - 1;
                  iy = (int)j - 1;
                  iz = ii        - 1;
                  break;
               case 1:  // row along y, transverse x=k, z=j
                  ix = (int)k - 1;
                  iy = ii        - 1;
                  iz = (int)j - 1;
                  break;
               case 2:  // row along x, transverse y=k, z=j
                  ix = ii        - 1;
                  iy = (int)k - 1;
                  iz = (int)j - 1;
                  break;
            }

            const int idx = IDX321( ix, iy, iz, PS2, PS2 );
            Cond3D[idx] = MAX( Cond3D[idx], (real)WindowCond );
         } // ii
      } // side
   } // XYZ, k, j

} // FUNCTION : Prepare_for_Spectral_Criterion_Local




#endif // #if ( MODEL == ELBDM )
