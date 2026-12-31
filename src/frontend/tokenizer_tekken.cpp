#include "sybila/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <vector>

namespace sybila {

namespace {

// ============================================================================
// Compact Unicode 15.1 / Tiktoken Rust Regex Character Classification Table
// ============================================================================
// Classes:
//   0 = OTHER (punct/symbol/control, not WS/L/N/M)
//   1 = NL    ('\r', '\n')
//   2 = WS    (non-NL Unicode \s)
//   3 = NUM   (\p{N})
//   4 = LU_LT (\p{Lu} | \p{Lt})
//   5 = LL    (\p{Ll})
//   6 = LM_LO (\p{Lm} | \p{Lo})
//   7 = MARK  (\p{M})
//   8 = ALT_EVEN_LU_ODD_LL (compressed alternating Lu/Ll range)
//   9 = ALT_ODD_LU_EVEN_LL (compressed alternating Ll/Lu range)
// Auto-generated from live mistral_common Tekken v15 tiktoken Rust regex tables
// 100% exact across all 1,114,112 Unicode codepoints (U+0080..U+10FFFF)
// Classes: 0=OTHER, 1=NL, 2=WS, 3=NUM, 4=LU_LT, 5=LL, 6=LM_LO, 7=MARK,
//          8=ALT_EVEN_LU_ODD_LL, 9=ALT_ODD_LU_EVEN_LL
struct UniRun { uint32_t lo; uint32_t hi_cls; }; // hi_cls = (hi << 4) | cls
static constexpr UniRun kUniRuns[1357] = {
    {0x85u, 0x852u}, {0xA0u, 0xA02u}, {0xAAu, 0xAA6u}, {0xB2u, 0xB33u},
    {0xB5u, 0xB55u}, {0xB9u, 0xB93u}, {0xBAu, 0xBA6u}, {0xBCu, 0xBE3u},
    {0xC0u, 0xD64u}, {0xD8u, 0xDE4u}, {0xDFu, 0xF65u}, {0xF8u, 0xFF5u},
    {0x100u, 0x1378u}, {0x138u, 0x1489u}, {0x149u, 0x1788u}, {0x179u, 0x17E9u},
    {0x17Fu, 0x1805u}, {0x181u, 0x1824u}, {0x183u, 0x1868u}, {0x187u, 0x1874u},
    {0x188u, 0x1885u}, {0x189u, 0x18B4u}, {0x18Cu, 0x18D5u}, {0x18Eu, 0x1914u},
    {0x192u, 0x1925u}, {0x193u, 0x1944u}, {0x195u, 0x1955u}, {0x196u, 0x1984u},
    {0x199u, 0x19B5u}, {0x19Cu, 0x19D4u}, {0x19Eu, 0x19E5u}, {0x19Fu, 0x1A04u},
    {0x1A1u, 0x1A68u}, {0x1A7u, 0x1AA9u}, {0x1ABu, 0x1AE8u}, {0x1AFu, 0x1AF4u},
    {0x1B0u, 0x1B05u}, {0x1B1u, 0x1B34u}, {0x1B4u, 0x1B79u}, {0x1B8u, 0x1B84u},
    {0x1B9u, 0x1BA5u}, {0x1BBu, 0x1BB6u}, {0x1BCu, 0x1BC4u}, {0x1BDu, 0x1BF5u},
    {0x1C0u, 0x1C36u}, {0x1C4u, 0x1C54u}, {0x1C6u, 0x1C65u}, {0x1C7u, 0x1C84u},
    {0x1C9u, 0x1C95u}, {0x1CAu, 0x1CB4u}, {0x1CCu, 0x1DC9u}, {0x1DDu, 0x1EF8u},
    {0x1F0u, 0x1F05u}, {0x1F1u, 0x1F24u}, {0x1F3u, 0x1F68u}, {0x1F7u, 0x1F84u},
    {0x1F9u, 0x2338u}, {0x234u, 0x2395u}, {0x23Au, 0x23B4u}, {0x23Cu, 0x23C5u},
    {0x23Du, 0x23E4u}, {0x23Fu, 0x2405u}, {0x241u, 0x2414u}, {0x242u, 0x2425u},
    {0x243u, 0x2464u}, {0x247u, 0x24F8u}, {0x250u, 0x2935u}, {0x294u, 0x2956u},
    {0x296u, 0x2AF5u}, {0x2B0u, 0x2C16u}, {0x2C6u, 0x2D16u}, {0x2E0u, 0x2E46u},
    {0x2ECu, 0x2EC6u}, {0x2EEu, 0x2EE6u}, {0x300u, 0x36F7u}, {0x370u, 0x3738u},
    {0x374u, 0x3746u}, {0x376u, 0x3764u}, {0x377u, 0x3775u}, {0x37Au, 0x37A6u},
    {0x37Bu, 0x37D5u}, {0x37Fu, 0x37F4u}, {0x386u, 0x3864u}, {0x388u, 0x38A4u},
    {0x38Cu, 0x38C4u}, {0x38Eu, 0x38F4u}, {0x390u, 0x3905u}, {0x391u, 0x3A14u},
    {0x3A3u, 0x3AB4u}, {0x3ACu, 0x3CE5u}, {0x3CFu, 0x3CF4u}, {0x3D0u, 0x3D15u},
    {0x3D2u, 0x3D44u}, {0x3D5u, 0x3D75u}, {0x3D8u, 0x3EF8u}, {0x3F0u, 0x3F35u},
    {0x3F4u, 0x3F44u}, {0x3F5u, 0x3F55u}, {0x3F7u, 0x3F74u}, {0x3F8u, 0x3F85u},
    {0x3F9u, 0x3FA4u}, {0x3FBu, 0x3FC5u}, {0x3FDu, 0x42F4u}, {0x430u, 0x45F5u},
    {0x460u, 0x4818u}, {0x483u, 0x4897u}, {0x48Au, 0x4C08u}, {0x4C1u, 0x4CE9u},
    {0x4CFu, 0x52F8u}, {0x531u, 0x5564u}, {0x559u, 0x5596u}, {0x560u, 0x5885u},
    {0x591u, 0x5BD7u}, {0x5BFu, 0x5BF7u}, {0x5C1u, 0x5C27u}, {0x5C4u, 0x5C57u},
    {0x5C7u, 0x5C77u}, {0x5D0u, 0x5EA6u}, {0x5EFu, 0x5F26u}, {0x610u, 0x61A7u},
    {0x620u, 0x64A6u}, {0x64Bu, 0x65F7u}, {0x660u, 0x6693u}, {0x66Eu, 0x66F6u},
    {0x670u, 0x6707u}, {0x671u, 0x6D36u}, {0x6D5u, 0x6D56u}, {0x6D6u, 0x6DC7u},
    {0x6DFu, 0x6E47u}, {0x6E5u, 0x6E66u}, {0x6E7u, 0x6E87u}, {0x6EAu, 0x6ED7u},
    {0x6EEu, 0x6EF6u}, {0x6F0u, 0x6F93u}, {0x6FAu, 0x6FC6u}, {0x6FFu, 0x6FF6u},
    {0x710u, 0x7106u}, {0x711u, 0x7117u}, {0x712u, 0x72F6u}, {0x730u, 0x74A7u},
    {0x74Du, 0x7A56u}, {0x7A6u, 0x7B07u}, {0x7B1u, 0x7B16u}, {0x7C0u, 0x7C93u},
    {0x7CAu, 0x7EA6u}, {0x7EBu, 0x7F37u}, {0x7F4u, 0x7F56u}, {0x7FAu, 0x7FA6u},
    {0x7FDu, 0x7FD7u}, {0x800u, 0x8156u}, {0x816u, 0x8197u}, {0x81Au, 0x81A6u},
    {0x81Bu, 0x8237u}, {0x824u, 0x8246u}, {0x825u, 0x8277u}, {0x828u, 0x8286u},
    {0x829u, 0x82D7u}, {0x840u, 0x8586u}, {0x859u, 0x85B7u}, {0x860u, 0x86A6u},
    {0x870u, 0x8876u}, {0x889u, 0x88E6u}, {0x897u, 0x89F7u}, {0x8A0u, 0x8C96u},
    {0x8CAu, 0x8E17u}, {0x8E3u, 0x9037u}, {0x904u, 0x9396u}, {0x93Au, 0x93C7u},
    {0x93Du, 0x93D6u}, {0x93Eu, 0x94F7u}, {0x950u, 0x9506u}, {0x951u, 0x9577u},
    {0x958u, 0x9616u}, {0x962u, 0x9637u}, {0x966u, 0x96F3u}, {0x971u, 0x9806u},
    {0x981u, 0x9837u}, {0x985u, 0x98C6u}, {0x98Fu, 0x9906u}, {0x993u, 0x9A86u},
    {0x9AAu, 0x9B06u}, {0x9B2u, 0x9B26u}, {0x9B6u, 0x9B96u}, {0x9BCu, 0x9BC7u},
    {0x9BDu, 0x9BD6u}, {0x9BEu, 0x9C47u}, {0x9C7u, 0x9C87u}, {0x9CBu, 0x9CD7u},
    {0x9CEu, 0x9CE6u}, {0x9D7u, 0x9D77u}, {0x9DCu, 0x9DD6u}, {0x9DFu, 0x9E16u},
    {0x9E2u, 0x9E37u}, {0x9E6u, 0x9EF3u}, {0x9F0u, 0x9F16u}, {0x9F4u, 0x9F93u},
    {0x9FCu, 0x9FC6u}, {0x9FEu, 0x9FE7u}, {0xA01u, 0xA037u}, {0xA05u, 0xA0A6u},
    {0xA0Fu, 0xA106u}, {0xA13u, 0xA286u}, {0xA2Au, 0xA306u}, {0xA32u, 0xA336u},
    {0xA35u, 0xA366u}, {0xA38u, 0xA396u}, {0xA3Cu, 0xA3C7u}, {0xA3Eu, 0xA427u},
    {0xA47u, 0xA487u}, {0xA4Bu, 0xA4D7u}, {0xA51u, 0xA517u}, {0xA59u, 0xA5C6u},
    {0xA5Eu, 0xA5E6u}, {0xA66u, 0xA6F3u}, {0xA70u, 0xA717u}, {0xA72u, 0xA746u},
    {0xA75u, 0xA757u}, {0xA81u, 0xA837u}, {0xA85u, 0xA8D6u}, {0xA8Fu, 0xA916u},
    {0xA93u, 0xAA86u}, {0xAAAu, 0xAB06u}, {0xAB2u, 0xAB36u}, {0xAB5u, 0xAB96u},
    {0xABCu, 0xABC7u}, {0xABDu, 0xABD6u}, {0xABEu, 0xAC57u}, {0xAC7u, 0xAC97u},
    {0xACBu, 0xACD7u}, {0xAD0u, 0xAD06u}, {0xAE0u, 0xAE16u}, {0xAE2u, 0xAE37u},
    {0xAE6u, 0xAEF3u}, {0xAF9u, 0xAF96u}, {0xAFAu, 0xAFF7u}, {0xB01u, 0xB037u},
    {0xB05u, 0xB0C6u}, {0xB0Fu, 0xB106u}, {0xB13u, 0xB286u}, {0xB2Au, 0xB306u},
    {0xB32u, 0xB336u}, {0xB35u, 0xB396u}, {0xB3Cu, 0xB3C7u}, {0xB3Du, 0xB3D6u},
    {0xB3Eu, 0xB447u}, {0xB47u, 0xB487u}, {0xB4Bu, 0xB4D7u}, {0xB55u, 0xB577u},
    {0xB5Cu, 0xB5D6u}, {0xB5Fu, 0xB616u}, {0xB62u, 0xB637u}, {0xB66u, 0xB6F3u},
    {0xB71u, 0xB716u}, {0xB72u, 0xB773u}, {0xB82u, 0xB827u}, {0xB83u, 0xB836u},
    {0xB85u, 0xB8A6u}, {0xB8Eu, 0xB906u}, {0xB92u, 0xB956u}, {0xB99u, 0xB9A6u},
    {0xB9Cu, 0xB9C6u}, {0xB9Eu, 0xB9F6u}, {0xBA3u, 0xBA46u}, {0xBA8u, 0xBAA6u},
    {0xBAEu, 0xBB96u}, {0xBBEu, 0xBC27u}, {0xBC6u, 0xBC87u}, {0xBCAu, 0xBCD7u},
    {0xBD0u, 0xBD06u}, {0xBD7u, 0xBD77u}, {0xBE6u, 0xBF23u}, {0xC00u, 0xC047u},
    {0xC05u, 0xC0C6u}, {0xC0Eu, 0xC106u}, {0xC12u, 0xC286u}, {0xC2Au, 0xC396u},
    {0xC3Cu, 0xC3C7u}, {0xC3Du, 0xC3D6u}, {0xC3Eu, 0xC447u}, {0xC46u, 0xC487u},
    {0xC4Au, 0xC4D7u}, {0xC55u, 0xC567u}, {0xC58u, 0xC5A6u}, {0xC5Du, 0xC5D6u},
    {0xC60u, 0xC616u}, {0xC62u, 0xC637u}, {0xC66u, 0xC6F3u}, {0xC78u, 0xC7E3u},
    {0xC80u, 0xC806u}, {0xC81u, 0xC837u}, {0xC85u, 0xC8C6u}, {0xC8Eu, 0xC906u},
    {0xC92u, 0xCA86u}, {0xCAAu, 0xCB36u}, {0xCB5u, 0xCB96u}, {0xCBCu, 0xCBC7u},
    {0xCBDu, 0xCBD6u}, {0xCBEu, 0xCC47u}, {0xCC6u, 0xCC87u}, {0xCCAu, 0xCCD7u},
    {0xCD5u, 0xCD67u}, {0xCDDu, 0xCDE6u}, {0xCE0u, 0xCE16u}, {0xCE2u, 0xCE37u},
    {0xCE6u, 0xCEF3u}, {0xCF1u, 0xCF26u}, {0xCF3u, 0xCF37u}, {0xD00u, 0xD037u},
    {0xD04u, 0xD0C6u}, {0xD0Eu, 0xD106u}, {0xD12u, 0xD3A6u}, {0xD3Bu, 0xD3C7u},
    {0xD3Du, 0xD3D6u}, {0xD3Eu, 0xD447u}, {0xD46u, 0xD487u}, {0xD4Au, 0xD4D7u},
    {0xD4Eu, 0xD4E6u}, {0xD54u, 0xD566u}, {0xD57u, 0xD577u}, {0xD58u, 0xD5E3u},
    {0xD5Fu, 0xD616u}, {0xD62u, 0xD637u}, {0xD66u, 0xD783u}, {0xD7Au, 0xD7F6u},
    {0xD81u, 0xD837u}, {0xD85u, 0xD966u}, {0xD9Au, 0xDB16u}, {0xDB3u, 0xDBB6u},
    {0xDBDu, 0xDBD6u}, {0xDC0u, 0xDC66u}, {0xDCAu, 0xDCA7u}, {0xDCFu, 0xDD47u},
    {0xDD6u, 0xDD67u}, {0xDD8u, 0xDDF7u}, {0xDE6u, 0xDEF3u}, {0xDF2u, 0xDF37u},
    {0xE01u, 0xE306u}, {0xE31u, 0xE317u}, {0xE32u, 0xE336u}, {0xE34u, 0xE3A7u},
    {0xE40u, 0xE466u}, {0xE47u, 0xE4E7u}, {0xE50u, 0xE593u}, {0xE81u, 0xE826u},
    {0xE84u, 0xE846u}, {0xE86u, 0xE8A6u}, {0xE8Cu, 0xEA36u}, {0xEA5u, 0xEA56u},
    {0xEA7u, 0xEB06u}, {0xEB1u, 0xEB17u}, {0xEB2u, 0xEB36u}, {0xEB4u, 0xEBC7u},
    {0xEBDu, 0xEBD6u}, {0xEC0u, 0xEC46u}, {0xEC6u, 0xEC66u}, {0xEC8u, 0xECE7u},
    {0xED0u, 0xED93u}, {0xEDCu, 0xEDF6u}, {0xF00u, 0xF006u}, {0xF18u, 0xF197u},
    {0xF20u, 0xF333u}, {0xF35u, 0xF357u}, {0xF37u, 0xF377u}, {0xF39u, 0xF397u},
    {0xF3Eu, 0xF3F7u}, {0xF40u, 0xF476u}, {0xF49u, 0xF6C6u}, {0xF71u, 0xF847u},
    {0xF86u, 0xF877u}, {0xF88u, 0xF8C6u}, {0xF8Du, 0xF977u}, {0xF99u, 0xFBC7u},
    {0xFC6u, 0xFC67u}, {0x1000u, 0x102A6u}, {0x102Bu, 0x103E7u}, {0x103Fu, 0x103F6u},
    {0x1040u, 0x10493u}, {0x1050u, 0x10556u}, {0x1056u, 0x10597u}, {0x105Au, 0x105D6u},
    {0x105Eu, 0x10607u}, {0x1061u, 0x10616u}, {0x1062u, 0x10647u}, {0x1065u, 0x10666u},
    {0x1067u, 0x106D7u}, {0x106Eu, 0x10706u}, {0x1071u, 0x10747u}, {0x1075u, 0x10816u},
    {0x1082u, 0x108D7u}, {0x108Eu, 0x108E6u}, {0x108Fu, 0x108F7u}, {0x1090u, 0x10993u},
    {0x109Au, 0x109D7u}, {0x10A0u, 0x10C54u}, {0x10C7u, 0x10C74u}, {0x10CDu, 0x10CD4u},
    {0x10D0u, 0x10FA5u}, {0x10FCu, 0x10FC6u}, {0x10FDu, 0x10FF5u}, {0x1100u, 0x12486u},
    {0x124Au, 0x124D6u}, {0x1250u, 0x12566u}, {0x1258u, 0x12586u}, {0x125Au, 0x125D6u},
    {0x1260u, 0x12886u}, {0x128Au, 0x128D6u}, {0x1290u, 0x12B06u}, {0x12B2u, 0x12B56u},
    {0x12B8u, 0x12BE6u}, {0x12C0u, 0x12C06u}, {0x12C2u, 0x12C56u}, {0x12C8u, 0x12D66u},
    {0x12D8u, 0x13106u}, {0x1312u, 0x13156u}, {0x1318u, 0x135A6u}, {0x135Du, 0x135F7u},
    {0x1369u, 0x137C3u}, {0x1380u, 0x138F6u}, {0x13A0u, 0x13F54u}, {0x13F8u, 0x13FD5u},
    {0x1401u, 0x166C6u}, {0x166Fu, 0x167F6u}, {0x1680u, 0x16802u}, {0x1681u, 0x169A6u},
    {0x16A0u, 0x16EA6u}, {0x16EEu, 0x16F03u}, {0x16F1u, 0x16F86u}, {0x1700u, 0x17116u},
    {0x1712u, 0x17157u}, {0x171Fu, 0x17316u}, {0x1732u, 0x17347u}, {0x1740u, 0x17516u},
    {0x1752u, 0x17537u}, {0x1760u, 0x176C6u}, {0x176Eu, 0x17706u}, {0x1772u, 0x17737u},
    {0x1780u, 0x17B36u}, {0x17B4u, 0x17D37u}, {0x17D7u, 0x17D76u}, {0x17DCu, 0x17DC6u},
    {0x17DDu, 0x17DD7u}, {0x17E0u, 0x17E93u}, {0x17F0u, 0x17F93u}, {0x180Bu, 0x180D7u},
    {0x180Fu, 0x180F7u}, {0x1810u, 0x18193u}, {0x1820u, 0x18786u}, {0x1880u, 0x18846u},
    {0x1885u, 0x18867u}, {0x1887u, 0x18A86u}, {0x18A9u, 0x18A97u}, {0x18AAu, 0x18AA6u},
    {0x18B0u, 0x18F56u}, {0x1900u, 0x191E6u}, {0x1920u, 0x192B7u}, {0x1930u, 0x193B7u},
    {0x1946u, 0x194F3u}, {0x1950u, 0x196D6u}, {0x1970u, 0x19746u}, {0x1980u, 0x19AB6u},
    {0x19B0u, 0x19C96u}, {0x19D0u, 0x19DA3u}, {0x1A00u, 0x1A166u}, {0x1A17u, 0x1A1B7u},
    {0x1A20u, 0x1A546u}, {0x1A55u, 0x1A5E7u}, {0x1A60u, 0x1A7C7u}, {0x1A7Fu, 0x1A7F7u},
    {0x1A80u, 0x1A893u}, {0x1A90u, 0x1A993u}, {0x1AA7u, 0x1AA76u}, {0x1AB0u, 0x1ACE7u},
    {0x1B00u, 0x1B047u}, {0x1B05u, 0x1B336u}, {0x1B34u, 0x1B447u}, {0x1B45u, 0x1B4C6u},
    {0x1B50u, 0x1B593u}, {0x1B6Bu, 0x1B737u}, {0x1B80u, 0x1B827u}, {0x1B83u, 0x1BA06u},
    {0x1BA1u, 0x1BAD7u}, {0x1BAEu, 0x1BAF6u}, {0x1BB0u, 0x1BB93u}, {0x1BBAu, 0x1BE56u},
    {0x1BE6u, 0x1BF37u}, {0x1C00u, 0x1C236u}, {0x1C24u, 0x1C377u}, {0x1C40u, 0x1C493u},
    {0x1C4Du, 0x1C4F6u}, {0x1C50u, 0x1C593u}, {0x1C5Au, 0x1C7D6u}, {0x1C80u, 0x1C885u},
    {0x1C89u, 0x1C894u}, {0x1C8Au, 0x1C8A5u}, {0x1C90u, 0x1CBA4u}, {0x1CBDu, 0x1CBF4u},
    {0x1CD0u, 0x1CD27u}, {0x1CD4u, 0x1CE87u}, {0x1CE9u, 0x1CEC6u}, {0x1CEDu, 0x1CED7u},
    {0x1CEEu, 0x1CF36u}, {0x1CF4u, 0x1CF47u}, {0x1CF5u, 0x1CF66u}, {0x1CF7u, 0x1CF97u},
    {0x1CFAu, 0x1CFA6u}, {0x1D00u, 0x1D2B5u}, {0x1D2Cu, 0x1D6A6u}, {0x1D6Bu, 0x1D775u},
    {0x1D78u, 0x1D786u}, {0x1D79u, 0x1D9A5u}, {0x1D9Bu, 0x1DBF6u}, {0x1DC0u, 0x1DFF7u},
    {0x1E00u, 0x1E958u}, {0x1E96u, 0x1E9D5u}, {0x1E9Eu, 0x1EFF8u}, {0x1F00u, 0x1F075u},
    {0x1F08u, 0x1F0F4u}, {0x1F10u, 0x1F155u}, {0x1F18u, 0x1F1D4u}, {0x1F20u, 0x1F275u},
    {0x1F28u, 0x1F2F4u}, {0x1F30u, 0x1F375u}, {0x1F38u, 0x1F3F4u}, {0x1F40u, 0x1F455u},
    {0x1F48u, 0x1F4D4u}, {0x1F50u, 0x1F575u}, {0x1F59u, 0x1F594u}, {0x1F5Bu, 0x1F5B4u},
    {0x1F5Du, 0x1F5D4u}, {0x1F5Fu, 0x1F5F4u}, {0x1F60u, 0x1F675u}, {0x1F68u, 0x1F6F4u},
    {0x1F70u, 0x1F7D5u}, {0x1F80u, 0x1F875u}, {0x1F88u, 0x1F8F4u}, {0x1F90u, 0x1F975u},
    {0x1F98u, 0x1F9F4u}, {0x1FA0u, 0x1FA75u}, {0x1FA8u, 0x1FAF4u}, {0x1FB0u, 0x1FB45u},
    {0x1FB6u, 0x1FB75u}, {0x1FB8u, 0x1FBC4u}, {0x1FBEu, 0x1FBE5u}, {0x1FC2u, 0x1FC45u},
    {0x1FC6u, 0x1FC75u}, {0x1FC8u, 0x1FCC4u}, {0x1FD0u, 0x1FD35u}, {0x1FD6u, 0x1FD75u},
    {0x1FD8u, 0x1FDB4u}, {0x1FE0u, 0x1FE75u}, {0x1FE8u, 0x1FEC4u}, {0x1FF2u, 0x1FF45u},
    {0x1FF6u, 0x1FF75u}, {0x1FF8u, 0x1FFC4u}, {0x2000u, 0x200A2u}, {0x2028u, 0x20292u},
    {0x202Fu, 0x202F2u}, {0x205Fu, 0x205F2u}, {0x2070u, 0x20703u}, {0x2071u, 0x20716u},
    {0x2074u, 0x20793u}, {0x207Fu, 0x207F6u}, {0x2080u, 0x20893u}, {0x2090u, 0x209C6u},
    {0x20D0u, 0x20F07u}, {0x2102u, 0x21024u}, {0x2107u, 0x21074u}, {0x210Au, 0x210A5u},
    {0x210Bu, 0x210D4u}, {0x210Eu, 0x210F5u}, {0x2110u, 0x21124u}, {0x2113u, 0x21135u},
    {0x2115u, 0x21154u}, {0x2119u, 0x211D4u}, {0x2124u, 0x21244u}, {0x2126u, 0x21264u},
    {0x2128u, 0x21284u}, {0x212Au, 0x212D4u}, {0x212Fu, 0x212F5u}, {0x2130u, 0x21334u},
    {0x2134u, 0x21345u}, {0x2135u, 0x21386u}, {0x2139u, 0x21395u}, {0x213Cu, 0x213D5u},
    {0x213Eu, 0x213F4u}, {0x2145u, 0x21454u}, {0x2146u, 0x21495u}, {0x214Eu, 0x214E5u},
    {0x2150u, 0x21823u}, {0x2183u, 0x21834u}, {0x2184u, 0x21845u}, {0x2185u, 0x21893u},
    {0x2460u, 0x249B3u}, {0x24EAu, 0x24FF3u}, {0x2776u, 0x27933u}, {0x2C00u, 0x2C2F4u},
    {0x2C30u, 0x2C5F5u}, {0x2C60u, 0x2C604u}, {0x2C61u, 0x2C615u}, {0x2C62u, 0x2C644u},
    {0x2C65u, 0x2C665u}, {0x2C67u, 0x2C6D9u}, {0x2C6Eu, 0x2C704u}, {0x2C71u, 0x2C715u},
    {0x2C72u, 0x2C724u}, {0x2C73u, 0x2C745u}, {0x2C75u, 0x2C754u}, {0x2C76u, 0x2C7B5u},
    {0x2C7Cu, 0x2C7D6u}, {0x2C7Eu, 0x2C804u}, {0x2C81u, 0x2CE38u}, {0x2CE4u, 0x2CE45u},
    {0x2CEBu, 0x2CEE9u}, {0x2CEFu, 0x2CF17u}, {0x2CF2u, 0x2CF24u}, {0x2CF3u, 0x2CF35u},
    {0x2CFDu, 0x2CFD3u}, {0x2D00u, 0x2D255u}, {0x2D27u, 0x2D275u}, {0x2D2Du, 0x2D2D5u},
    {0x2D30u, 0x2D676u}, {0x2D6Fu, 0x2D6F6u}, {0x2D7Fu, 0x2D7F7u}, {0x2D80u, 0x2D966u},
    {0x2DA0u, 0x2DA66u}, {0x2DA8u, 0x2DAE6u}, {0x2DB0u, 0x2DB66u}, {0x2DB8u, 0x2DBE6u},
    {0x2DC0u, 0x2DC66u}, {0x2DC8u, 0x2DCE6u}, {0x2DD0u, 0x2DD66u}, {0x2DD8u, 0x2DDE6u},
    {0x2DE0u, 0x2DFF7u}, {0x2E2Fu, 0x2E2F6u}, {0x3000u, 0x30002u}, {0x3005u, 0x30066u},
    {0x3007u, 0x30073u}, {0x3021u, 0x30293u}, {0x302Au, 0x302F7u}, {0x3031u, 0x30356u},
    {0x3038u, 0x303A3u}, {0x303Bu, 0x303C6u}, {0x3041u, 0x30966u}, {0x3099u, 0x309A7u},
    {0x309Du, 0x309F6u}, {0x30A1u, 0x30FA6u}, {0x30FCu, 0x30FF6u}, {0x3105u, 0x312F6u},
    {0x3131u, 0x318E6u}, {0x3192u, 0x31953u}, {0x31A0u, 0x31BF6u}, {0x31F0u, 0x31FF6u},
    {0x3220u, 0x32293u}, {0x3248u, 0x324F3u}, {0x3251u, 0x325F3u}, {0x3280u, 0x32893u},
    {0x32B1u, 0x32BF3u}, {0x3400u, 0x4DBF6u}, {0x4E00u, 0xA48C6u}, {0xA4D0u, 0xA4FD6u},
    {0xA500u, 0xA60C6u}, {0xA610u, 0xA61F6u}, {0xA620u, 0xA6293u}, {0xA62Au, 0xA62B6u},
    {0xA640u, 0xA66D8u}, {0xA66Eu, 0xA66E6u}, {0xA66Fu, 0xA6727u}, {0xA674u, 0xA67D7u},
    {0xA67Fu, 0xA67F6u}, {0xA680u, 0xA69B8u}, {0xA69Cu, 0xA69D6u}, {0xA69Eu, 0xA69F7u},
    {0xA6A0u, 0xA6E56u}, {0xA6E6u, 0xA6EF3u}, {0xA6F0u, 0xA6F17u}, {0xA717u, 0xA71F6u},
    {0xA722u, 0xA72F8u}, {0xA730u, 0xA7315u}, {0xA732u, 0xA76F8u}, {0xA770u, 0xA7706u},
    {0xA771u, 0xA7785u}, {0xA779u, 0xA77D9u}, {0xA77Eu, 0xA7878u}, {0xA788u, 0xA7886u},
    {0xA78Bu, 0xA78E9u}, {0xA78Fu, 0xA78F6u}, {0xA790u, 0xA7938u}, {0xA794u, 0xA7955u},
    {0xA796u, 0xA7AA8u}, {0xA7ABu, 0xA7AE4u}, {0xA7AFu, 0xA7AF5u}, {0xA7B0u, 0xA7B44u},
    {0xA7B5u, 0xA7C48u}, {0xA7C5u, 0xA7C74u}, {0xA7C8u, 0xA7CB9u}, {0xA7CCu, 0xA7CC4u},
    {0xA7CDu, 0xA7CD5u}, {0xA7D0u, 0xA7D04u}, {0xA7D1u, 0xA7D15u}, {0xA7D3u, 0xA7D35u},
    {0xA7D5u, 0xA7DC8u}, {0xA7F2u, 0xA7F46u}, {0xA7F5u, 0xA7F54u}, {0xA7F6u, 0xA7F65u},
    {0xA7F7u, 0xA7F96u}, {0xA7FAu, 0xA7FA5u}, {0xA7FBu, 0xA8016u}, {0xA802u, 0xA8027u},
    {0xA803u, 0xA8056u}, {0xA806u, 0xA8067u}, {0xA807u, 0xA80A6u}, {0xA80Bu, 0xA80B7u},
    {0xA80Cu, 0xA8226u}, {0xA823u, 0xA8277u}, {0xA82Cu, 0xA82C7u}, {0xA830u, 0xA8353u},
    {0xA840u, 0xA8736u}, {0xA880u, 0xA8817u}, {0xA882u, 0xA8B36u}, {0xA8B4u, 0xA8C57u},
    {0xA8D0u, 0xA8D93u}, {0xA8E0u, 0xA8F17u}, {0xA8F2u, 0xA8F76u}, {0xA8FBu, 0xA8FB6u},
    {0xA8FDu, 0xA8FE6u}, {0xA8FFu, 0xA8FF7u}, {0xA900u, 0xA9093u}, {0xA90Au, 0xA9256u},
    {0xA926u, 0xA92D7u}, {0xA930u, 0xA9466u}, {0xA947u, 0xA9537u}, {0xA960u, 0xA97C6u},
    {0xA980u, 0xA9837u}, {0xA984u, 0xA9B26u}, {0xA9B3u, 0xA9C07u}, {0xA9CFu, 0xA9CF6u},
    {0xA9D0u, 0xA9D93u}, {0xA9E0u, 0xA9E46u}, {0xA9E5u, 0xA9E57u}, {0xA9E6u, 0xA9EF6u},
    {0xA9F0u, 0xA9F93u}, {0xA9FAu, 0xA9FE6u}, {0xAA00u, 0xAA286u}, {0xAA29u, 0xAA367u},
    {0xAA40u, 0xAA426u}, {0xAA43u, 0xAA437u}, {0xAA44u, 0xAA4B6u}, {0xAA4Cu, 0xAA4D7u},
    {0xAA50u, 0xAA593u}, {0xAA60u, 0xAA766u}, {0xAA7Au, 0xAA7A6u}, {0xAA7Bu, 0xAA7D7u},
    {0xAA7Eu, 0xAAAF6u}, {0xAAB0u, 0xAAB07u}, {0xAAB1u, 0xAAB16u}, {0xAAB2u, 0xAAB47u},
    {0xAAB5u, 0xAAB66u}, {0xAAB7u, 0xAAB87u}, {0xAAB9u, 0xAABD6u}, {0xAABEu, 0xAABF7u},
    {0xAAC0u, 0xAAC06u}, {0xAAC1u, 0xAAC17u}, {0xAAC2u, 0xAAC26u}, {0xAADBu, 0xAADD6u},
    {0xAAE0u, 0xAAEA6u}, {0xAAEBu, 0xAAEF7u}, {0xAAF2u, 0xAAF46u}, {0xAAF5u, 0xAAF67u},
    {0xAB01u, 0xAB066u}, {0xAB09u, 0xAB0E6u}, {0xAB11u, 0xAB166u}, {0xAB20u, 0xAB266u},
    {0xAB28u, 0xAB2E6u}, {0xAB30u, 0xAB5A5u}, {0xAB5Cu, 0xAB5F6u}, {0xAB60u, 0xAB685u},
    {0xAB69u, 0xAB696u}, {0xAB70u, 0xABBF5u}, {0xABC0u, 0xABE26u}, {0xABE3u, 0xABEA7u},
    {0xABECu, 0xABED7u}, {0xABF0u, 0xABF93u}, {0xAC00u, 0xD7A36u}, {0xD7B0u, 0xD7C66u},
    {0xD7CBu, 0xD7FB6u}, {0xF900u, 0xFA6D6u}, {0xFA70u, 0xFAD96u}, {0xFB00u, 0xFB065u},
    {0xFB13u, 0xFB175u}, {0xFB1Du, 0xFB1D6u}, {0xFB1Eu, 0xFB1E7u}, {0xFB1Fu, 0xFB286u},
    {0xFB2Au, 0xFB366u}, {0xFB38u, 0xFB3C6u}, {0xFB3Eu, 0xFB3E6u}, {0xFB40u, 0xFB416u},
    {0xFB43u, 0xFB446u}, {0xFB46u, 0xFBB16u}, {0xFBD3u, 0xFD3D6u}, {0xFD50u, 0xFD8F6u},
    {0xFD92u, 0xFDC76u}, {0xFDF0u, 0xFDFB6u}, {0xFE00u, 0xFE0F7u}, {0xFE20u, 0xFE2F7u},
    {0xFE70u, 0xFE746u}, {0xFE76u, 0xFEFC6u}, {0xFF10u, 0xFF193u}, {0xFF21u, 0xFF3A4u},
    {0xFF41u, 0xFF5A5u}, {0xFF66u, 0xFFBE6u}, {0xFFC2u, 0xFFC76u}, {0xFFCAu, 0xFFCF6u},
    {0xFFD2u, 0xFFD76u}, {0xFFDAu, 0xFFDC6u}, {0x10000u, 0x1000B6u}, {0x1000Du, 0x100266u},
    {0x10028u, 0x1003A6u}, {0x1003Cu, 0x1003D6u}, {0x1003Fu, 0x1004D6u}, {0x10050u, 0x1005D6u},
    {0x10080u, 0x100FA6u}, {0x10107u, 0x101333u}, {0x10140u, 0x101783u}, {0x1018Au, 0x1018B3u},
    {0x101FDu, 0x101FD7u}, {0x10280u, 0x1029C6u}, {0x102A0u, 0x102D06u}, {0x102E0u, 0x102E07u},
    {0x102E1u, 0x102FB3u}, {0x10300u, 0x1031F6u}, {0x10320u, 0x103233u}, {0x1032Du, 0x103406u},
    {0x10341u, 0x103413u}, {0x10342u, 0x103496u}, {0x1034Au, 0x1034A3u}, {0x10350u, 0x103756u},
    {0x10376u, 0x1037A7u}, {0x10380u, 0x1039D6u}, {0x103A0u, 0x103C36u}, {0x103C8u, 0x103CF6u},
    {0x103D1u, 0x103D53u}, {0x10400u, 0x104274u}, {0x10428u, 0x1044F5u}, {0x10450u, 0x1049D6u},
    {0x104A0u, 0x104A93u}, {0x104B0u, 0x104D34u}, {0x104D8u, 0x104FB5u}, {0x10500u, 0x105276u},
    {0x10530u, 0x105636u}, {0x10570u, 0x1057A4u}, {0x1057Cu, 0x1058A4u}, {0x1058Cu, 0x105924u},
    {0x10594u, 0x105954u}, {0x10597u, 0x105A15u}, {0x105A3u, 0x105B15u}, {0x105B3u, 0x105B95u},
    {0x105BBu, 0x105BC5u}, {0x105C0u, 0x105F36u}, {0x10600u, 0x107366u}, {0x10740u, 0x107556u},
    {0x10760u, 0x107676u}, {0x10780u, 0x107856u}, {0x10787u, 0x107B06u}, {0x107B2u, 0x107BA6u},
    {0x10800u, 0x108056u}, {0x10808u, 0x108086u}, {0x1080Au, 0x108356u}, {0x10837u, 0x108386u},
    {0x1083Cu, 0x1083C6u}, {0x1083Fu, 0x108556u}, {0x10858u, 0x1085F3u}, {0x10860u, 0x108766u},
    {0x10879u, 0x1087F3u}, {0x10880u, 0x1089E6u}, {0x108A7u, 0x108AF3u}, {0x108E0u, 0x108F26u},
    {0x108F4u, 0x108F56u}, {0x108FBu, 0x108FF3u}, {0x10900u, 0x109156u}, {0x10916u, 0x1091B3u},
    {0x10920u, 0x109396u}, {0x10980u, 0x109B76u}, {0x109BCu, 0x109BD3u}, {0x109BEu, 0x109BF6u},
    {0x109C0u, 0x109CF3u}, {0x109D2u, 0x109FF3u}, {0x10A00u, 0x10A006u}, {0x10A01u, 0x10A037u},
    {0x10A05u, 0x10A067u}, {0x10A0Cu, 0x10A0F7u}, {0x10A10u, 0x10A136u}, {0x10A15u, 0x10A176u},
    {0x10A19u, 0x10A356u}, {0x10A38u, 0x10A3A7u}, {0x10A3Fu, 0x10A3F7u}, {0x10A40u, 0x10A483u},
    {0x10A60u, 0x10A7C6u}, {0x10A7Du, 0x10A7E3u}, {0x10A80u, 0x10A9C6u}, {0x10A9Du, 0x10A9F3u},
    {0x10AC0u, 0x10AC76u}, {0x10AC9u, 0x10AE46u}, {0x10AE5u, 0x10AE67u}, {0x10AEBu, 0x10AEF3u},
    {0x10B00u, 0x10B356u}, {0x10B40u, 0x10B556u}, {0x10B58u, 0x10B5F3u}, {0x10B60u, 0x10B726u},
    {0x10B78u, 0x10B7F3u}, {0x10B80u, 0x10B916u}, {0x10BA9u, 0x10BAF3u}, {0x10C00u, 0x10C486u},
    {0x10C80u, 0x10CB24u}, {0x10CC0u, 0x10CF25u}, {0x10CFAu, 0x10CFF3u}, {0x10D00u, 0x10D236u},
    {0x10D24u, 0x10D277u}, {0x10D30u, 0x10D393u}, {0x10D40u, 0x10D493u}, {0x10D4Au, 0x10D4F6u},
    {0x10D50u, 0x10D654u}, {0x10D69u, 0x10D6D7u}, {0x10D6Fu, 0x10D6F6u}, {0x10D70u, 0x10D855u},
    {0x10E60u, 0x10E7E3u}, {0x10E80u, 0x10EA96u}, {0x10EABu, 0x10EAC7u}, {0x10EB0u, 0x10EB16u},
    {0x10EC2u, 0x10EC46u}, {0x10EFCu, 0x10EFF7u}, {0x10F00u, 0x10F1C6u}, {0x10F1Du, 0x10F263u},
    {0x10F27u, 0x10F276u}, {0x10F30u, 0x10F456u}, {0x10F46u, 0x10F507u}, {0x10F51u, 0x10F543u},
    {0x10F70u, 0x10F816u}, {0x10F82u, 0x10F857u}, {0x10FB0u, 0x10FC46u}, {0x10FC5u, 0x10FCB3u},
    {0x10FE0u, 0x10FF66u}, {0x11000u, 0x110027u}, {0x11003u, 0x110376u}, {0x11038u, 0x110467u},
    {0x11052u, 0x1106F3u}, {0x11070u, 0x110707u}, {0x11071u, 0x110726u}, {0x11073u, 0x110747u},
    {0x11075u, 0x110756u}, {0x1107Fu, 0x110827u}, {0x11083u, 0x110AF6u}, {0x110B0u, 0x110BA7u},
    {0x110C2u, 0x110C27u}, {0x110D0u, 0x110E86u}, {0x110F0u, 0x110F93u}, {0x11100u, 0x111027u},
    {0x11103u, 0x111266u}, {0x11127u, 0x111347u}, {0x11136u, 0x1113F3u}, {0x11144u, 0x111446u},
    {0x11145u, 0x111467u}, {0x11147u, 0x111476u}, {0x11150u, 0x111726u}, {0x11173u, 0x111737u},
    {0x11176u, 0x111766u}, {0x11180u, 0x111827u}, {0x11183u, 0x111B26u}, {0x111B3u, 0x111C07u},
    {0x111C1u, 0x111C46u}, {0x111C9u, 0x111CC7u}, {0x111CEu, 0x111CF7u}, {0x111D0u, 0x111D93u},
    {0x111DAu, 0x111DA6u}, {0x111DCu, 0x111DC6u}, {0x111E1u, 0x111F43u}, {0x11200u, 0x112116u},
    {0x11213u, 0x1122B6u}, {0x1122Cu, 0x112377u}, {0x1123Eu, 0x1123E7u}, {0x1123Fu, 0x112406u},
    {0x11241u, 0x112417u}, {0x11280u, 0x112866u}, {0x11288u, 0x112886u}, {0x1128Au, 0x1128D6u},
    {0x1128Fu, 0x1129D6u}, {0x1129Fu, 0x112A86u}, {0x112B0u, 0x112DE6u}, {0x112DFu, 0x112EA7u},
    {0x112F0u, 0x112F93u}, {0x11300u, 0x113037u}, {0x11305u, 0x1130C6u}, {0x1130Fu, 0x113106u},
    {0x11313u, 0x113286u}, {0x1132Au, 0x113306u}, {0x11332u, 0x113336u}, {0x11335u, 0x113396u},
    {0x1133Bu, 0x1133C7u}, {0x1133Du, 0x1133D6u}, {0x1133Eu, 0x113447u}, {0x11347u, 0x113487u},
    {0x1134Bu, 0x1134D7u}, {0x11350u, 0x113506u}, {0x11357u, 0x113577u}, {0x1135Du, 0x113616u},
    {0x11362u, 0x113637u}, {0x11366u, 0x1136C7u}, {0x11370u, 0x113747u}, {0x11380u, 0x113896u},
    {0x1138Bu, 0x1138B6u}, {0x1138Eu, 0x1138E6u}, {0x11390u, 0x113B56u}, {0x113B7u, 0x113B76u},
    {0x113B8u, 0x113C07u}, {0x113C2u, 0x113C27u}, {0x113C5u, 0x113C57u}, {0x113C7u, 0x113CA7u},
    {0x113CCu, 0x113D07u}, {0x113D1u, 0x113D16u}, {0x113D2u, 0x113D27u}, {0x113D3u, 0x113D36u},
    {0x113E1u, 0x113E27u}, {0x11400u, 0x114346u}, {0x11435u, 0x114467u}, {0x11447u, 0x1144A6u},
    {0x11450u, 0x114593u}, {0x1145Eu, 0x1145E7u}, {0x1145Fu, 0x114616u}, {0x11480u, 0x114AF6u},
    {0x114B0u, 0x114C37u}, {0x114C4u, 0x114C56u}, {0x114C7u, 0x114C76u}, {0x114D0u, 0x114D93u},
    {0x11580u, 0x115AE6u}, {0x115AFu, 0x115B57u}, {0x115B8u, 0x115C07u}, {0x115D8u, 0x115DB6u},
    {0x115DCu, 0x115DD7u}, {0x11600u, 0x1162F6u}, {0x11630u, 0x116407u}, {0x11644u, 0x116446u},
    {0x11650u, 0x116593u}, {0x11680u, 0x116AA6u}, {0x116ABu, 0x116B77u}, {0x116B8u, 0x116B86u},
    {0x116C0u, 0x116C93u}, {0x116D0u, 0x116E33u}, {0x11700u, 0x1171A6u}, {0x1171Du, 0x1172B7u},
    {0x11730u, 0x1173B3u}, {0x11740u, 0x117466u}, {0x11800u, 0x1182B6u}, {0x1182Cu, 0x1183A7u},
    {0x118A0u, 0x118BF4u}, {0x118C0u, 0x118DF5u}, {0x118E0u, 0x118F23u}, {0x118FFu, 0x119066u},
    {0x11909u, 0x119096u}, {0x1190Cu, 0x119136u}, {0x11915u, 0x119166u}, {0x11918u, 0x1192F6u},
    {0x11930u, 0x119357u}, {0x11937u, 0x119387u}, {0x1193Bu, 0x1193E7u}, {0x1193Fu, 0x1193F6u},
    {0x11940u, 0x119407u}, {0x11941u, 0x119416u}, {0x11942u, 0x119437u}, {0x11950u, 0x119593u},
    {0x119A0u, 0x119A76u}, {0x119AAu, 0x119D06u}, {0x119D1u, 0x119D77u}, {0x119DAu, 0x119E07u},
    {0x119E1u, 0x119E16u}, {0x119E3u, 0x119E36u}, {0x119E4u, 0x119E47u}, {0x11A00u, 0x11A006u},
    {0x11A01u, 0x11A0A7u}, {0x11A0Bu, 0x11A326u}, {0x11A33u, 0x11A397u}, {0x11A3Au, 0x11A3A6u},
    {0x11A3Bu, 0x11A3E7u}, {0x11A47u, 0x11A477u}, {0x11A50u, 0x11A506u}, {0x11A51u, 0x11A5B7u},
    {0x11A5Cu, 0x11A896u}, {0x11A8Au, 0x11A997u}, {0x11A9Du, 0x11A9D6u}, {0x11AB0u, 0x11AF86u},
    {0x11BC0u, 0x11BE06u}, {0x11BF0u, 0x11BF93u}, {0x11C00u, 0x11C086u}, {0x11C0Au, 0x11C2E6u},
    {0x11C2Fu, 0x11C367u}, {0x11C38u, 0x11C3F7u}, {0x11C40u, 0x11C406u}, {0x11C50u, 0x11C6C3u},
    {0x11C72u, 0x11C8F6u}, {0x11C92u, 0x11CA77u}, {0x11CA9u, 0x11CB67u}, {0x11D00u, 0x11D066u},
    {0x11D08u, 0x11D096u}, {0x11D0Bu, 0x11D306u}, {0x11D31u, 0x11D367u}, {0x11D3Au, 0x11D3A7u},
    {0x11D3Cu, 0x11D3D7u}, {0x11D3Fu, 0x11D457u}, {0x11D46u, 0x11D466u}, {0x11D47u, 0x11D477u},
    {0x11D50u, 0x11D593u}, {0x11D60u, 0x11D656u}, {0x11D67u, 0x11D686u}, {0x11D6Au, 0x11D896u},
    {0x11D8Au, 0x11D8E7u}, {0x11D90u, 0x11D917u}, {0x11D93u, 0x11D977u}, {0x11D98u, 0x11D986u},
    {0x11DA0u, 0x11DA93u}, {0x11EE0u, 0x11EF26u}, {0x11EF3u, 0x11EF67u}, {0x11F00u, 0x11F017u},
    {0x11F02u, 0x11F026u}, {0x11F03u, 0x11F037u}, {0x11F04u, 0x11F106u}, {0x11F12u, 0x11F336u},
    {0x11F34u, 0x11F3A7u}, {0x11F3Eu, 0x11F427u}, {0x11F50u, 0x11F593u}, {0x11F5Au, 0x11F5A7u},
    {0x11FB0u, 0x11FB06u}, {0x11FC0u, 0x11FD43u}, {0x12000u, 0x123996u}, {0x12400u, 0x1246E3u},
    {0x12480u, 0x125436u}, {0x12F90u, 0x12FF06u}, {0x13000u, 0x1342F6u}, {0x13440u, 0x134407u},
    {0x13441u, 0x134466u}, {0x13447u, 0x134557u}, {0x13460u, 0x143FA6u}, {0x14400u, 0x146466u},
    {0x16100u, 0x1611D6u}, {0x1611Eu, 0x1612F7u}, {0x16130u, 0x161393u}, {0x16800u, 0x16A386u},
    {0x16A40u, 0x16A5E6u}, {0x16A60u, 0x16A693u}, {0x16A70u, 0x16ABE6u}, {0x16AC0u, 0x16AC93u},
    {0x16AD0u, 0x16AED6u}, {0x16AF0u, 0x16AF47u}, {0x16B00u, 0x16B2F6u}, {0x16B30u, 0x16B367u},
    {0x16B40u, 0x16B436u}, {0x16B50u, 0x16B593u}, {0x16B5Bu, 0x16B613u}, {0x16B63u, 0x16B776u},
    {0x16B7Du, 0x16B8F6u}, {0x16D40u, 0x16D6C6u}, {0x16D70u, 0x16D793u}, {0x16E40u, 0x16E5F4u},
    {0x16E60u, 0x16E7F5u}, {0x16E80u, 0x16E963u}, {0x16F00u, 0x16F4A6u}, {0x16F4Fu, 0x16F4F7u},
    {0x16F50u, 0x16F506u}, {0x16F51u, 0x16F877u}, {0x16F8Fu, 0x16F927u}, {0x16F93u, 0x16F9F6u},
    {0x16FE0u, 0x16FE16u}, {0x16FE3u, 0x16FE36u}, {0x16FE4u, 0x16FE47u}, {0x16FF0u, 0x16FF17u},
    {0x17000u, 0x187F76u}, {0x18800u, 0x18CD56u}, {0x18CFFu, 0x18D086u}, {0x1AFF0u, 0x1AFF36u},
    {0x1AFF5u, 0x1AFFB6u}, {0x1AFFDu, 0x1AFFE6u}, {0x1B000u, 0x1B1226u}, {0x1B132u, 0x1B1326u},
    {0x1B150u, 0x1B1526u}, {0x1B155u, 0x1B1556u}, {0x1B164u, 0x1B1676u}, {0x1B170u, 0x1B2FB6u},
    {0x1BC00u, 0x1BC6A6u}, {0x1BC70u, 0x1BC7C6u}, {0x1BC80u, 0x1BC886u}, {0x1BC90u, 0x1BC996u},
    {0x1BC9Du, 0x1BC9E7u}, {0x1CCF0u, 0x1CCF93u}, {0x1CF00u, 0x1CF2D7u}, {0x1CF30u, 0x1CF467u},
    {0x1D165u, 0x1D1697u}, {0x1D16Du, 0x1D1727u}, {0x1D17Bu, 0x1D1827u}, {0x1D185u, 0x1D18B7u},
    {0x1D1AAu, 0x1D1AD7u}, {0x1D242u, 0x1D2447u}, {0x1D2C0u, 0x1D2D33u}, {0x1D2E0u, 0x1D2F33u},
    {0x1D360u, 0x1D3783u}, {0x1D400u, 0x1D4194u}, {0x1D41Au, 0x1D4335u}, {0x1D434u, 0x1D44D4u},
    {0x1D44Eu, 0x1D4545u}, {0x1D456u, 0x1D4675u}, {0x1D468u, 0x1D4814u}, {0x1D482u, 0x1D49B5u},
    {0x1D49Cu, 0x1D49C4u}, {0x1D49Eu, 0x1D49F4u}, {0x1D4A2u, 0x1D4A24u}, {0x1D4A5u, 0x1D4A64u},
    {0x1D4A9u, 0x1D4AC4u}, {0x1D4AEu, 0x1D4B54u}, {0x1D4B6u, 0x1D4B95u}, {0x1D4BBu, 0x1D4BB5u},
    {0x1D4BDu, 0x1D4C35u}, {0x1D4C5u, 0x1D4CF5u}, {0x1D4D0u, 0x1D4E94u}, {0x1D4EAu, 0x1D5035u},
    {0x1D504u, 0x1D5054u}, {0x1D507u, 0x1D50A4u}, {0x1D50Du, 0x1D5144u}, {0x1D516u, 0x1D51C4u},
    {0x1D51Eu, 0x1D5375u}, {0x1D538u, 0x1D5394u}, {0x1D53Bu, 0x1D53E4u}, {0x1D540u, 0x1D5444u},
    {0x1D546u, 0x1D5464u}, {0x1D54Au, 0x1D5504u}, {0x1D552u, 0x1D56B5u}, {0x1D56Cu, 0x1D5854u},
    {0x1D586u, 0x1D59F5u}, {0x1D5A0u, 0x1D5B94u}, {0x1D5BAu, 0x1D5D35u}, {0x1D5D4u, 0x1D5ED4u},
    {0x1D5EEu, 0x1D6075u}, {0x1D608u, 0x1D6214u}, {0x1D622u, 0x1D63B5u}, {0x1D63Cu, 0x1D6554u},
    {0x1D656u, 0x1D66F5u}, {0x1D670u, 0x1D6894u}, {0x1D68Au, 0x1D6A55u}, {0x1D6A8u, 0x1D6C04u},
    {0x1D6C2u, 0x1D6DA5u}, {0x1D6DCu, 0x1D6E15u}, {0x1D6E2u, 0x1D6FA4u}, {0x1D6FCu, 0x1D7145u},
    {0x1D716u, 0x1D71B5u}, {0x1D71Cu, 0x1D7344u}, {0x1D736u, 0x1D74E5u}, {0x1D750u, 0x1D7555u},
    {0x1D756u, 0x1D76E4u}, {0x1D770u, 0x1D7885u}, {0x1D78Au, 0x1D78F5u}, {0x1D790u, 0x1D7A84u},
    {0x1D7AAu, 0x1D7C25u}, {0x1D7C4u, 0x1D7C95u}, {0x1D7CAu, 0x1D7CA4u}, {0x1D7CBu, 0x1D7CB5u},
    {0x1D7CEu, 0x1D7FF3u}, {0x1DA00u, 0x1DA367u}, {0x1DA3Bu, 0x1DA6C7u}, {0x1DA75u, 0x1DA757u},
    {0x1DA84u, 0x1DA847u}, {0x1DA9Bu, 0x1DA9F7u}, {0x1DAA1u, 0x1DAAF7u}, {0x1DF00u, 0x1DF095u},
    {0x1DF0Au, 0x1DF0A6u}, {0x1DF0Bu, 0x1DF1E5u}, {0x1DF25u, 0x1DF2A5u}, {0x1E000u, 0x1E0067u},
    {0x1E008u, 0x1E0187u}, {0x1E01Bu, 0x1E0217u}, {0x1E023u, 0x1E0247u}, {0x1E026u, 0x1E02A7u},
    {0x1E030u, 0x1E06D6u}, {0x1E08Fu, 0x1E08F7u}, {0x1E100u, 0x1E12C6u}, {0x1E130u, 0x1E1367u},
    {0x1E137u, 0x1E13D6u}, {0x1E140u, 0x1E1493u}, {0x1E14Eu, 0x1E14E6u}, {0x1E290u, 0x1E2AD6u},
    {0x1E2AEu, 0x1E2AE7u}, {0x1E2C0u, 0x1E2EB6u}, {0x1E2ECu, 0x1E2EF7u}, {0x1E2F0u, 0x1E2F93u},
    {0x1E4D0u, 0x1E4EB6u}, {0x1E4ECu, 0x1E4EF7u}, {0x1E4F0u, 0x1E4F93u}, {0x1E5D0u, 0x1E5ED6u},
    {0x1E5EEu, 0x1E5EF7u}, {0x1E5F0u, 0x1E5F06u}, {0x1E5F1u, 0x1E5FA3u}, {0x1E7E0u, 0x1E7E66u},
    {0x1E7E8u, 0x1E7EB6u}, {0x1E7EDu, 0x1E7EE6u}, {0x1E7F0u, 0x1E7FE6u}, {0x1E800u, 0x1E8C46u},
    {0x1E8C7u, 0x1E8CF3u}, {0x1E8D0u, 0x1E8D67u}, {0x1E900u, 0x1E9214u}, {0x1E922u, 0x1E9435u},
    {0x1E944u, 0x1E94A7u}, {0x1E94Bu, 0x1E94B6u}, {0x1E950u, 0x1E9593u}, {0x1EC71u, 0x1ECAB3u},
    {0x1ECADu, 0x1ECAF3u}, {0x1ECB1u, 0x1ECB43u}, {0x1ED01u, 0x1ED2D3u}, {0x1ED2Fu, 0x1ED3D3u},
    {0x1EE00u, 0x1EE036u}, {0x1EE05u, 0x1EE1F6u}, {0x1EE21u, 0x1EE226u}, {0x1EE24u, 0x1EE246u},
    {0x1EE27u, 0x1EE276u}, {0x1EE29u, 0x1EE326u}, {0x1EE34u, 0x1EE376u}, {0x1EE39u, 0x1EE396u},
    {0x1EE3Bu, 0x1EE3B6u}, {0x1EE42u, 0x1EE426u}, {0x1EE47u, 0x1EE476u}, {0x1EE49u, 0x1EE496u},
    {0x1EE4Bu, 0x1EE4B6u}, {0x1EE4Du, 0x1EE4F6u}, {0x1EE51u, 0x1EE526u}, {0x1EE54u, 0x1EE546u},
    {0x1EE57u, 0x1EE576u}, {0x1EE59u, 0x1EE596u}, {0x1EE5Bu, 0x1EE5B6u}, {0x1EE5Du, 0x1EE5D6u},
    {0x1EE5Fu, 0x1EE5F6u}, {0x1EE61u, 0x1EE626u}, {0x1EE64u, 0x1EE646u}, {0x1EE67u, 0x1EE6A6u},
    {0x1EE6Cu, 0x1EE726u}, {0x1EE74u, 0x1EE776u}, {0x1EE79u, 0x1EE7C6u}, {0x1EE7Eu, 0x1EE7E6u},
    {0x1EE80u, 0x1EE896u}, {0x1EE8Bu, 0x1EE9B6u}, {0x1EEA1u, 0x1EEA36u}, {0x1EEA5u, 0x1EEA96u},
    {0x1EEABu, 0x1EEBB6u}, {0x1F100u, 0x1F10C3u}, {0x1FBF0u, 0x1FBF93u}, {0x20000u, 0x2A6DF6u},
    {0x2A700u, 0x2B7396u}, {0x2B740u, 0x2B81D6u}, {0x2B820u, 0x2CEA16u}, {0x2CEB0u, 0x2EBE06u},
    {0x2EBF0u, 0x2EE5D6u}, {0x2F800u, 0x2FA1D6u}, {0x30000u, 0x3134A6u}, {0x31350u, 0x323AF6u},
    {0xE0100u, 0xE01EF7u}
};


static constexpr uint8_t kAsciiClass[128] = {
    // 0x00..0x0F: 0x09='\t'(2), 0x0A='\n'(1), 0x0B='\v'(2), 0x0C='\f'(2), 0x0D='\r'(1)
    0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 2, 2, 1, 0, 0,
    // 0x10..0x1F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // 0x20..0x2F: 0x20=' '(2)
    2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // 0x30..0x3F: '0'..'9'(3)
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0,
    // 0x40..0x4F: '@' (0), 'A'..'O' (4)
    0, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    // 0x50..0x5F: 'P'..'Z' (4)
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0, 0, 0,
    // 0x60..0x6F: '`' (0), 'a'..'o' (5)
    0, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    // 0x70..0x7F: 'p'..'z' (5)
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 0, 0, 0, 0, 0
};

inline uint8_t classify_cp(uint32_t cp) {
    if (cp < 128u) return kAsciiClass[cp];
    if (cp > 0x10FFFFu) return 0;
    size_t lo = 0;
    size_t hi = sizeof(kUniRuns) / sizeof(kUniRuns[0]);
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (kUniRuns[mid].lo <= cp) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == 0) return 0;
    const UniRun& r = kUniRuns[lo - 1];
    const uint32_t r_hi = r.hi_cls >> 4;
    if (cp > r_hi) return 0;
    const uint8_t c = static_cast<uint8_t>(r.hi_cls & 0xFu);
    if (c == 8) return ((cp & 1u) == 0u) ? 4 : 5;
    if (c == 9) return ((cp & 1u) == 0u) ? 5 : 4;
    return c;
}

inline bool cls_is_nl(uint8_t c)        { return c == 1; }
inline bool cls_is_ws(uint8_t c)        { return c == 1 || c == 2; }
inline bool cls_is_num(uint8_t c)       { return c == 3; }
inline bool cls_is_letter(uint8_t c)    { return c == 4 || c == 5 || c == 6; }
// U = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
inline bool cls_is_U(uint8_t c)         { return c == 4 || c == 6 || c == 7; }
// D = [\p{Ll}\p{Lm}\p{Lo}\p{M}]
inline bool cls_is_D(uint8_t c)         { return c == 5 || c == 6 || c == 7; }
// [^\r\n\p{L}\p{N}]
inline bool cls_is_prefix_ok(uint8_t c) { return c == 0 || c == 2 || c == 7; }
// [^\s\p{L}\p{N}]
inline bool cls_is_punct(uint8_t c)     { return c == 0 || c == 7; }

// ============================================================================
// UTF-8 Decoder (lossless byte advance on invalid UTF-8)
// ============================================================================
inline void decode_utf8_cp(const uint8_t* s, size_t len, size_t pos,
                           uint32_t& cp, size_t& clen) {
    const uint8_t b0 = s[pos];
    if (b0 < 0x80u) {
        cp = b0;
        clen = 1;
        return;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < len && (s[pos + 1] & 0xC0u) == 0x80u) {
        uint32_t v = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                     static_cast<uint32_t>(s[pos + 1] & 0x3Fu);
        if (v >= 0x80u) {
            cp = v;
            clen = 2;
            return;
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < len &&
               (s[pos + 1] & 0xC0u) == 0x80u && (s[pos + 2] & 0xC0u) == 0x80u) {
        uint32_t v = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                     (static_cast<uint32_t>(s[pos + 1] & 0x3Fu) << 6) |
                     static_cast<uint32_t>(s[pos + 2] & 0x3Fu);
        if (v >= 0x800u && (v < 0xD800u || v > 0xDFFFu)) {
            cp = v;
            clen = 3;
            return;
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < len &&
               (s[pos + 1] & 0xC0u) == 0x80u && (s[pos + 2] & 0xC0u) == 0x80u &&
               (s[pos + 3] & 0xC0u) == 0x80u) {
        uint32_t v = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                     (static_cast<uint32_t>(s[pos + 1] & 0x3Fu) << 12) |
                     (static_cast<uint32_t>(s[pos + 2] & 0x3Fu) << 6) |
                     static_cast<uint32_t>(s[pos + 3] & 0x3Fu);
        if (v >= 0x10000u && v <= 0x10FFFFu) {
            cp = v;
            clen = 4;
            return;
        }
    }
    cp = 0xFFFDu;
    clen = 1;
}

// Greedy match of U* D+ starting at `start` (exact backtracking regex semantics).
// Returns end byte offset > start on match, or 0 on failure.
size_t match_U_star_D_plus(const uint8_t* s, size_t len, size_t start) {
    if (start >= len) return 0;
    // Scan maximal U run, tracking the last position inside [start, u_end) that is in D
    // (remember: U & D = {6, 7}, while U \ D = {4} and D \ U = {5}).
    size_t p = start;
    size_t last_d_in_u = std::numeric_limits<size_t>::max();
    bool has_lu_after_last_d = false;
    while (p < len) {
        uint32_t cp = 0;
        size_t cl = 0;
        decode_utf8_cp(s, len, p, cp, cl);
        const uint8_t c = classify_cp(cp);
        if (!cls_is_U(c)) {
            if (cls_is_D(c)) {
                // Next char is in D (specifically LL=5): D+ starts at p and consumes all D!
                size_t q = p + cl;
                while (q < len) {
                    uint32_t cp2 = 0;
                    size_t cl2 = 0;
                    decode_utf8_cp(s, len, q, cp2, cl2);
                    if (!cls_is_D(classify_cp(cp2))) break;
                    q += cl2;
                }
                return q;
            }
            break;
        }
        if (cls_is_D(c)) {
            last_d_in_u = p;
            has_lu_after_last_d = false;
        } else {
            has_lu_after_last_d = true;
        }
        p += cl;
    }
    // u_end reached with next char NOT in D (or EOF).
    // Backtrack U* greedily to the rightmost position in [start, p) that is in D!
    if (last_d_in_u == std::numeric_limits<size_t>::max()) return 0;
    // If no LU/LT followed last_d_in_u, then D+ finishes right at p; otherwise D+ stops
    // right before the first LU/LT following last_d_in_u (which is right after last_d_in_u!).
    if (!has_lu_after_last_d) {
        return p;
    }
    uint32_t cp = 0;
    size_t cl = 0;
    decode_utf8_cp(s, len, last_d_in_u, cp, cl);
    return last_d_in_u + cl;
}

// Greedy match of U+ D* starting at `start`. Returns end byte offset > start, or 0 on fail.
size_t match_U_plus_D_star(const uint8_t* s, size_t len, size_t start) {
    if (start >= len) return 0;
    uint32_t cp0 = 0;
    size_t cl0 = 0;
    decode_utf8_cp(s, len, start, cp0, cl0);
    if (!cls_is_U(classify_cp(cp0))) return 0;

    size_t p = start + cl0;
    while (p < len) {
        uint32_t cp = 0;
        size_t cl = 0;
        decode_utf8_cp(s, len, p, cp, cl);
        if (!cls_is_U(classify_cp(cp))) break;
        p += cl;
    }
    while (p < len) {
        uint32_t cp = 0;
        size_t cl = 0;
        decode_utf8_cp(s, len, p, cp, cl);
        if (!cls_is_D(classify_cp(cp))) break;
        p += cl;
    }
    return p;
}

// Exact Tekken v15 8-branch pre-tokenizer regex step:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//  |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//  |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
//  |\p{N}{1,2}
//  | ?[^\s\p{L}\p{N}]+[\r\n/]*
//  |\s*[\r\n]+
//  |\s+(?!\S)
//  |\s+
size_t next_tekken_pretoken_end(const uint8_t* s, size_t len, size_t pos) {
    uint32_t cp0 = 0;
    size_t len0 = 0;
    decode_utf8_cp(s, len, pos, cp0, len0);
    const uint8_t c0 = classify_cp(cp0);

    // Branch 1: [^\r\n\p{L}\p{N}]? U* D+
    if (cls_is_prefix_ok(c0)) {
        if (size_t e = match_U_star_D_plus(s, len, pos + len0); e > 0) {
            return e;
        }
    }
    if (cls_is_U(c0) || cls_is_D(c0)) {
        if (size_t e = match_U_star_D_plus(s, len, pos); e > 0) {
            return e;
        }
    }

    // Branch 2: [^\r\n\p{L}\p{N}]? U+ D*
    if (cls_is_prefix_ok(c0)) {
        if (size_t e = match_U_plus_D_star(s, len, pos + len0); e > 0) {
            return e;
        }
    }
    if (cls_is_U(c0)) {
        if (size_t e = match_U_plus_D_star(s, len, pos); e > 0) {
            return e;
        }
    }

    // Branch 3 (& 4): \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
    if (cls_is_num(c0)) {
        size_t ends3[3] = {pos + len0, 0, 0};
        size_t cnt = 1;
        size_t p = pos + len0;
        while (p < len) {
            uint32_t cp = 0;
            size_t cl = 0;
            decode_utf8_cp(s, len, p, cp, cl);
            if (!cls_is_num(classify_cp(cp))) break;
            p += cl;
            if (cnt < 3) ends3[cnt] = p;
            ++cnt;
        }
        size_t take = cnt % 3;
        if (take == 0) take = 3;
        return ends3[take - 1];
    }

    // Branch 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    size_t p5 = pos;
    bool matched5 = false;
    if (cp0 == ' ' && pos + len0 < len) {
        uint32_t cp1 = 0;
        size_t len1 = 0;
        decode_utf8_cp(s, len, pos + len0, cp1, len1);
        if (cls_is_punct(classify_cp(cp1))) {
            p5 = pos + len0 + len1;
            matched5 = true;
        }
    } else if (cls_is_punct(c0)) {
        p5 = pos + len0;
        matched5 = true;
    }
    if (matched5) {
        while (p5 < len) {
            uint32_t cp = 0;
            size_t cl = 0;
            decode_utf8_cp(s, len, p5, cp, cl);
            if (!cls_is_punct(classify_cp(cp))) break;
            p5 += cl;
        }
        while (p5 < len && (s[p5] == '\r' || s[p5] == '\n' || s[p5] == '/')) {
            ++p5;
        }
        return p5;
    }

    // Branches 6, 7, 8: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (cls_is_ws(c0)) {
        size_t ws_end = pos;
        size_t last_nl_end = 0;
        size_t last_ws_start = pos;
        size_t ws_count = 0;
        while (ws_end < len) {
            uint32_t cp = 0;
            size_t cl = 0;
            decode_utf8_cp(s, len, ws_end, cp, cl);
            const uint8_t cw = classify_cp(cp);
            if (!cls_is_ws(cw)) break;
            last_ws_start = ws_end;
            ws_end += cl;
            ++ws_count;
            if (cls_is_nl(cw)) last_nl_end = ws_end;
        }
        // Branch 6: \s*[\r\n]+
        if (last_nl_end > pos) return last_nl_end;
        // Branch 7: \s+(?!\S)
        if (ws_end == len) return ws_end;
        if (ws_count > 1) return last_ws_start;
        // Branch 8: \s+
        return ws_end;
    }

    // Safety forward progress
    return pos + len0;
}

// ============================================================================
// Fast Hash & Base64 Helpers
// ============================================================================
inline uint64_t hash_bytes(const char* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    const auto* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

bool base64_decode(std::string_view in, std::vector<uint8_t>& out) {
    static constexpr std::array<int8_t, 256> kDec = []() {
        std::array<int8_t, 256> t{};
        for (int i = 0; i < 256; ++i) t[i] = -1;
        for (int c = 'A'; c <= 'Z'; ++c) t[c] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[c] = static_cast<int8_t>(26 + c - 'a');
        for (int c = '0'; c <= '9'; ++c) t[c] = static_cast<int8_t>(52 + c - '0');
        t[static_cast<unsigned char>('+')] = 62;
        t[static_cast<unsigned char>('/')] = 63;
        t[static_cast<unsigned char>('=')] = -2;
        return t;
    }();

    out.clear();
    if (in.empty()) return true;
    out.reserve((in.size() * 3) / 4 + 3);
    uint32_t acc = 0;
    int bits = 0;
    for (char ch : in) {
        int8_t v = kDec[static_cast<unsigned char>(ch)];
        if (v == -2) break;
        if (v < 0) return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

bool is_directory_path(const std::string& p) {
    struct stat st{};
    return (::stat(p.c_str(), &st) == 0) && S_ISDIR(st.st_mode);
}

bool read_file_to_string(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamsize sz = ifs.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(out.data(), sz)) return false;
    return true;
}

// ============================================================================
// Zero-DOM Streaming JSON Reader for tekken.json (loads 33 MB in ~40 ms!)
// ============================================================================
struct StreamJson {
    const char* s = nullptr;
    size_t n = 0;
    size_t i = 0;

    void skip_ws() {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }

    bool consume(char c) {
        skip_ws();
        if (i < n && s[i] == c) { ++i; return true; }
        return false;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (i + 4 > n) return false;
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (i >= n || s[i] != '"') return false;
        ++i;
        out.clear();
        // Fast scan for unescaped prefix
        const size_t start = i;
        while (i < n && static_cast<unsigned char>(s[i]) >= 0x20u && s[i] != '"' && s[i] != '\\') {
            ++i;
        }
        if (i < n && s[i] == '"') {
            out.assign(s + start, i - start);
            ++i;
            return true;
        }
        out.assign(s + start, i - start);
        while (i < n) {
            char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= n) return false;
                char e = s[i++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t u1 = 0;
                        if (!parse_hex4(u1)) return false;
                        if (u1 >= 0xD800u && u1 <= 0xDBFFu &&
                            i + 2 <= n && s[i] == '\\' && s[i + 1] == 'u') {
                            i += 2;
                            uint32_t u2 = 0;
                            if (!parse_hex4(u2)) return false;
                            if (u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                                uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                                append_utf8(out, cp);
                                break;
                            }
                        }
                        append_utf8(out, u1);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    // Zero-alloc raw string view when string has no escapes (fast path for base64 token_bytes!)
    bool parse_simple_string_view(std::string_view& sv, std::string& scratch) {
        skip_ws();
        if (i >= n || s[i] != '"') return false;
        ++i;
        const size_t start = i;
        while (i < n && s[i] != '"' && s[i] != '\\') ++i;
        if (i < n && s[i] == '"') {
            sv = std::string_view(s + start, i - start);
            ++i;
            return true;
        }
        // Fallback with escapes
        i = start - 1;
        if (!parse_string(scratch)) return false;
        sv = scratch;
        return true;
    }

    bool parse_int64(int64_t& out) {
        skip_ws();
        if (i >= n) return false;
        bool neg = false;
        if (s[i] == '-') { neg = true; ++i; }
        if (i >= n || s[i] < '0' || s[i] > '9') return false;
        uint64_t uv = 0;
        const uint64_t lim = neg ? (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
                                 : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        while (i < n && s[i] >= '0' && s[i] <= '9') {
            uint64_t d = static_cast<uint64_t>(s[i++] - '0');
            if (uv > (lim - d) / 10ULL) return false;
            uv = uv * 10ULL + d;
        }
        // Skip optional fraction/exponent if any
        if (i < n && s[i] == '.') {
            ++i;
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i < n && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (neg) {
            out = (uv == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
                ? std::numeric_limits<int64_t>::min()
                : -static_cast<int64_t>(uv);
        } else {
            out = static_cast<int64_t>(uv);
        }
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (i + 4 <= n && std::memcmp(s + i, "true", 4) == 0) { i += 4; out = true; return true; }
        if (i + 5 <= n && std::memcmp(s + i, "false", 5) == 0) { i += 5; out = false; return true; }
        return false;
    }

    bool skip_string() {
        skip_ws();
        if (i >= n || s[i] != '"') return false;
        ++i;
        while (i < n) {
            char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= n) return false;
                ++i;
            }
        }
        return false;
    }

    bool skip_value(int depth = 0) {
        if (depth > 128) return false;
        skip_ws();
        if (i >= n) return false;
        char c = s[i];
        if (c == '"') return skip_string();
        if (c == '{') {
            ++i;
            skip_ws();
            if (i < n && s[i] == '}') { ++i; return true; }
            while (i < n) {
                if (!skip_string()) return false;
                if (!consume(':')) return false;
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (i < n && s[i] == ',') { ++i; continue; }
                if (i < n && s[i] == '}') { ++i; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++i;
            skip_ws();
            if (i < n && s[i] == ']') { ++i; return true; }
            while (i < n) {
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (i < n && s[i] == ',') { ++i; continue; }
                if (i < n && s[i] == ']') { ++i; return true; }
                return false;
            }
            return false;
        }
        if (c == 't') { if (i + 4 <= n && std::memcmp(s + i, "true", 4) == 0) { i += 4; return true; } return false; }
        if (c == 'f') { if (i + 5 <= n && std::memcmp(s + i, "false", 5) == 0) { i += 5; return true; } return false; }
        if (c == 'n') { if (i + 4 <= n && std::memcmp(s + i, "null", 4) == 0) { i += 4; return true; } return false; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            int64_t dummy = 0;
            return parse_int64(dummy);
        }
        return false;
    }
};

} // namespace

// ============================================================================
// TekkenTokenizer Implementation
// ============================================================================

void TekkenTokenizer::clear() {
    loaded_ = false;
    version_ = "v15";
    vocab_size_ = kTekkenDefaultVocabSize;
    num_special_tokens_ = kTekkenDefaultNumSpecials;
    num_base_tokens_ = 0;
    byte_pool_.clear();
    rank_spans_.clear();
    ht_ranks_.clear();
    ht_mask_ = 0;
    special_strs_.clear();
    special_is_control_.clear();
    special_map_.clear();
    named_special_list_.clear();
    for (auto& b : special_buckets_) b.clear();

    unk_id_ = kTekkenUnkId;
    bos_id_ = kTekkenBosId;
    eos_id_ = kTekkenEosId;
    pad_id_ = kTekkenPadId;
    inst_start_id_ = kTekkenInstStartId;
    inst_end_id_ = kTekkenInstEndId;
    sys_start_id_ = kTekkenSysPromptStartId;
    sys_end_id_ = kTekkenSysPromptEndId;
    avail_tools_start_id_ = kTekkenAvailToolsStartId;
    avail_tools_end_id_ = kTekkenAvailToolsEndId;
    tool_results_start_id_ = kTekkenToolResultsStartId;
    tool_results_end_id_ = kTekkenToolResultsEndId;
    tool_calls_id_ = kTekkenToolCallsId;
    tool_content_id_ = kTekkenToolContentId;
    args_id_ = kTekkenArgsId;
    call_id_token_ = kTekkenCallIdToken;
    think_start_id_ = kTekkenThinkStartId;
    think_end_id_ = kTekkenThinkEndId;
    model_settings_start_id_ = kTekkenModelSettingsStartId;
    model_settings_end_id_ = kTekkenModelSettingsEndId;
    img_id_ = kTekkenImgId;
    img_break_id_ = kTekkenImgBreakId;
    img_end_id_ = kTekkenImgEndId;
    prefix_id_ = kTekkenPrefixId;
    middle_id_ = kTekkenMiddleId;
    suffix_id_ = kTekkenSuffixId;

    image_cfg_ = TekkenImageConfig{};
    settings_cfg_ = TekkenModelSettingsConfig{};
}

int32_t TekkenTokenizer::lookup_rank(const char* data, size_t len) const {
    if (ht_ranks_.empty()) return -1;
    uint32_t slot = static_cast<uint32_t>(hash_bytes(data, len)) & ht_mask_;
    while (true) {
        const int32_t r = ht_ranks_[slot];
        if (r < 0) return -1;
        const Span& sp = rank_spans_[static_cast<size_t>(r)];
        if (sp.length == len &&
            (len == 0 || std::memcmp(byte_pool_.data() + sp.offset, data, len) == 0)) {
            return r;
        }
        slot = (slot + 1u) & ht_mask_;
    }
}

bool TekkenTokenizer::load(const std::string& model_dir_or_file) {
    clear();

    std::string path = model_dir_or_file;
    if (is_directory_path(path)) {
        if (!path.empty() && path.back() != '/') path.push_back('/');
        path += "tekken.json";
    }

    std::string raw;
    if (!read_file_to_string(path, raw)) {
        std::fprintf(stderr, "[tekken] ERROR: cannot read %s\n", path.c_str());
        return false;
    }

    return load_from_memory(raw);
}

bool TekkenTokenizer::load_from_memory(const std::string& raw) {
    clear();

    StreamJson js{raw.data(), raw.size(), 0};
    if (!js.consume('{')) {
        std::fprintf(stderr, "[tekken] ERROR: invalid JSON object\n");
        return false;
    }

    // Temporarily store raw vocab entries if "vocab" appears before "config"
    struct RawVocab {
        int32_t rank;
        uint32_t off;
        uint32_t len;
    };
    std::vector<RawVocab> raw_vocab;
    raw_vocab.reserve(262144);
    byte_pool_.reserve(2 * 1024 * 1024);

    struct RawSpecial {
        int32_t rank = -1;
        std::string str;
        bool is_control = true;
    };
    std::vector<RawSpecial> raw_specials;
    raw_specials.reserve(1024);

    std::string key, skey, sval, scratch;
    std::vector<uint8_t> decoded_bytes;
    decoded_bytes.reserve(256);

    js.skip_ws();
    if (js.i < js.n && js.s[js.i] != '}') {
        while (true) {
            if (!js.parse_string(key) || !js.consume(':')) {
                std::fprintf(stderr, "[tekken] ERROR: malformed top-level key\n");
                return false;
            }

            if (key == "config") {
                if (!js.consume('{')) return false;
                js.skip_ws();
                if (js.i < js.n && js.s[js.i] != '}') {
                    while (true) {
                        if (!js.parse_string(skey) || !js.consume(':')) return false;
                        if (skey == "default_vocab_size") {
                            int64_t v = 0; if (!js.parse_int64(v)) return false;
                            if (v > 0 && v <= 10000000) vocab_size_ = static_cast<int32_t>(v);
                        } else if (skey == "default_num_special_tokens") {
                            int64_t v = 0; if (!js.parse_int64(v)) return false;
                            if (v >= 0 && v <= 1000000) num_special_tokens_ = static_cast<int32_t>(v);
                        } else if (skey == "version") {
                            if (!js.parse_string(version_)) return false;
                        } else {
                            if (!js.skip_value()) return false;
                        }
                        js.skip_ws();
                        if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                        if (js.i < js.n && js.s[js.i] == '}') { ++js.i; break; }
                        return false;
                    }
                } else {
                    if (!js.consume('}')) return false;
                }
            } else if (key == "vocab") {
                if (!js.consume('[')) return false;
                js.skip_ws();
                if (js.i < js.n && js.s[js.i] != ']') {
                    while (true) {
                        if (!js.consume('{')) return false;
                        int32_t rank = -1;
                        std::string_view b64_sv;
                        bool has_b64 = false;
                        js.skip_ws();
                        if (js.i < js.n && js.s[js.i] != '}') {
                            while (true) {
                                if (!js.parse_string(skey) || !js.consume(':')) return false;
                                if (skey == "rank") {
                                    int64_t v = 0; if (!js.parse_int64(v)) return false;
                                    rank = static_cast<int32_t>(v);
                                } else if (skey == "token_bytes") {
                                    if (!js.parse_simple_string_view(b64_sv, scratch)) return false;
                                    has_b64 = true;
                                } else {
                                    if (!js.skip_value()) return false;
                                }
                                js.skip_ws();
                                if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                                if (js.i < js.n && js.s[js.i] == '}') { ++js.i; break; }
                                return false;
                            }
                        } else {
                            if (!js.consume('}')) return false;
                        }
                        if (rank >= 0 && has_b64) {
                            if (!base64_decode(b64_sv, decoded_bytes)) return false;
                            const uint32_t off = static_cast<uint32_t>(byte_pool_.size());
                            byte_pool_.append(reinterpret_cast<const char*>(decoded_bytes.data()),
                                              decoded_bytes.size());
                            raw_vocab.push_back(RawVocab{rank, off, static_cast<uint32_t>(decoded_bytes.size())});
                        }
                        js.skip_ws();
                        if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                        if (js.i < js.n && js.s[js.i] == ']') { ++js.i; break; }
                        return false;
                    }
                } else {
                    if (!js.consume(']')) return false;
                }
            } else if (key == "special_tokens") {
                if (!js.consume('[')) return false;
                js.skip_ws();
                if (js.i < js.n && js.s[js.i] != ']') {
                    while (true) {
                        if (!js.consume('{')) return false;
                        RawSpecial rs;
                        js.skip_ws();
                        if (js.i < js.n && js.s[js.i] != '}') {
                            while (true) {
                                if (!js.parse_string(skey) || !js.consume(':')) return false;
                                if (skey == "rank") {
                                    int64_t v = 0; if (!js.parse_int64(v)) return false;
                                    rs.rank = static_cast<int32_t>(v);
                                } else if (skey == "token_str") {
                                    if (!js.parse_string(rs.str)) return false;
                                } else if (skey == "is_control") {
                                    if (!js.parse_bool(rs.is_control)) return false;
                                } else {
                                    if (!js.skip_value()) return false;
                                }
                                js.skip_ws();
                                if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                                if (js.i < js.n && js.s[js.i] == '}') { ++js.i; break; }
                                return false;
                            }
                        } else {
                            if (!js.consume('}')) return false;
                        }
                        if (rs.rank >= 0) raw_specials.push_back(std::move(rs));
                        js.skip_ws();
                        if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                        if (js.i < js.n && js.s[js.i] == ']') { ++js.i; break; }
                        return false;
                    }
                } else {
                    if (!js.consume(']')) return false;
                }
            } else if (key == "image") {
                js.skip_ws();
                if (js.i < js.n && js.s[js.i] == '{') {
                    ++js.i;
                    js.skip_ws();
                    if (js.i < js.n && js.s[js.i] != '}') {
                        while (true) {
                            if (!js.parse_string(skey) || !js.consume(':')) return false;
                            if (skey == "image_patch_size") {
                                int64_t v = 0; if (!js.parse_int64(v)) return false;
                                if (v > 0) image_cfg_.image_patch_size = static_cast<int>(v);
                            } else if (skey == "max_image_size") {
                                int64_t v = 0; if (!js.parse_int64(v)) return false;
                                if (v > 0) image_cfg_.max_image_size = static_cast<int>(v);
                            } else if (skey == "spatial_merge_size") {
                                int64_t v = 0; if (!js.parse_int64(v)) return false;
                                if (v > 0) image_cfg_.spatial_merge_size = static_cast<int>(v);
                            } else {
                                if (!js.skip_value()) return false;
                            }
                            js.skip_ws();
                            if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                            if (js.i < js.n && js.s[js.i] == '}') { ++js.i; break; }
                            return false;
                        }
                    } else {
                        if (!js.consume('}')) return false;
                    }
                } else {
                    if (!js.skip_value()) return false;
                }
            } else if (key == "model_settings_builder") {
                js.skip_ws();
                if (js.i < js.n && js.s[js.i] == '{') {
                    ++js.i;
                    js.skip_ws();
                    if (js.i < js.n && js.s[js.i] != '}') {
                        while (true) {
                            if (!js.parse_string(skey) || !js.consume(':')) return false;
                            if (skey == "reasoning_effort") {
                                js.skip_ws();
                                if (js.i < js.n && js.s[js.i] == '{') {
                                    ++js.i;
                                    js.skip_ws();
                                    if (js.i < js.n && js.s[js.i] != '}') {
                                        while (true) {
                                            std::string rkey;
                                            if (!js.parse_string(rkey) || !js.consume(':')) return false;
                                            if (rkey == "default") {
                                                js.skip_ws();
                                                if (js.i < js.n && js.s[js.i] == '"') {
                                                    if (!js.parse_string(settings_cfg_.default_reasoning_effort)) return false;
                                                } else {
                                                    // e.g. "default": null -> explicitly clear default!
                                                    settings_cfg_.default_reasoning_effort.clear();
                                                    if (!js.skip_value()) return false;
                                                }
                                            } else if (rkey == "accepts_none") {
                                                if (!js.parse_bool(settings_cfg_.reasoning_effort_accepts_none)) return false;
                                            } else if (rkey == "values") {
                                                if (!js.consume('[')) return false;
                                                settings_cfg_.allowed_reasoning_efforts.clear();
                                                js.skip_ws();
                                                if (js.i < js.n && js.s[js.i] != ']') {
                                                    while (true) {
                                                        if (!js.parse_string(sval)) return false;
                                                        settings_cfg_.allowed_reasoning_efforts.push_back(sval);
                                                        js.skip_ws();
                                                        if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                                                        if (js.i < js.n && js.s[js.i] == ']') { ++js.i; break; }
                                                        return false;
                                                    }
                                                } else {
                                                    if (!js.consume(']')) return false;
                                                }
                                            } else {
                                                if (!js.skip_value()) return false;
                                            }
                                            js.skip_ws();
                                            if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                                            if (js.i < js.n && js.s[js.i] == '}') { ++js.i; break; }
                                            return false;
                                        }
                                    } else {
                                        if (!js.consume('}')) return false;
                                    }
                                } else {
                                    // e.g. "reasoning_effort": null -> disabled in model_settings_builder
                                    settings_cfg_.default_reasoning_effort.clear();
                                    settings_cfg_.allowed_reasoning_efforts.clear();
                                    settings_cfg_.reasoning_effort_accepts_none = true;
                                    if (!js.skip_value()) return false;
                                }
                            } else {
                                if (!js.skip_value()) return false;
                            }
                            js.skip_ws();
                            if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                            if (js.i < js.n && js.s[js.i] == '}') { ++js.i; break; }
                            return false;
                        }
                    } else {
                        if (!js.consume('}')) return false;
                    }
                } else {
                    if (!js.skip_value()) return false;
                }
            } else {
                if (!js.skip_value()) return false;
            }

            js.skip_ws();
            if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
            if (js.i < js.n && js.s[js.i] == '}') { ++js.i; break; }
            return false;
        }
    }

    // Finalize vocab spans capped to (vocab_size_ - num_special_tokens_)
    const int32_t max_bpe_tokens = std::max<int32_t>(0, vocab_size_ - num_special_tokens_);
    rank_spans_.assign(static_cast<size_t>(max_bpe_tokens), Span{0, 0});
    std::vector<uint8_t> rank_present(static_cast<size_t>(max_bpe_tokens), 0);
    num_base_tokens_ = 0;
    for (const auto& rv : raw_vocab) {
        if (rv.rank >= 0 && rv.rank < max_bpe_tokens) {
            rank_spans_[static_cast<size_t>(rv.rank)] = Span{rv.off, rv.len};
            rank_present[static_cast<size_t>(rv.rank)] = 1;
            if (rv.rank + 1 > num_base_tokens_) num_base_tokens_ = rv.rank + 1;
        }
    }
    if (num_base_tokens_ < 256) {
        std::fprintf(stderr, "[tekken] ERROR: vocab too small (%d base tokens)\n", num_base_tokens_);
        return false;
    }

    // Build power-of-2 open-addressing hash table (~50% load factor -> 1048576 slots for 261k tokens)
    size_t ht_cap = 1024;
    while (ht_cap < static_cast<size_t>(num_base_tokens_) * 2 + 16) ht_cap <<= 1;
    ht_ranks_.assign(ht_cap, -1);
    ht_mask_ = static_cast<uint32_t>(ht_cap - 1);

    for (int32_t r = 0; r < num_base_tokens_; ++r) {
        if (!rank_present[static_cast<size_t>(r)]) continue;
        const Span& sp = rank_spans_[static_cast<size_t>(r)];
        const char* p = byte_pool_.data() + sp.offset;
        uint32_t slot = static_cast<uint32_t>(hash_bytes(p, sp.length)) & ht_mask_;
        while (ht_ranks_[slot] >= 0) {
            const Span& existing = rank_spans_[static_cast<size_t>(ht_ranks_[slot])];
            if (existing.length == sp.length &&
                (sp.length == 0 || std::memcmp(byte_pool_.data() + existing.offset, p, sp.length) == 0)) {
                break; // Keep smaller rank on duplicate
            }
            slot = (slot + 1u) & ht_mask_;
        }
        if (ht_ranks_[slot] < 0) ht_ranks_[slot] = r;
    }

    // Finalize special tokens [0..num_special_tokens_-1]
    special_strs_.assign(static_cast<size_t>(num_special_tokens_), std::string{});
    special_is_control_.assign(static_cast<size_t>(num_special_tokens_), 1u);
    for (int32_t i = 0; i < num_special_tokens_; ++i) {
        special_strs_[static_cast<size_t>(i)] = "<SPECIAL_" + std::to_string(i) + ">";
    }
    for (const auto& rs : raw_specials) {
        if (rs.rank >= 0 && rs.rank < num_special_tokens_) {
            special_strs_[static_cast<size_t>(rs.rank)] = rs.str;
            special_is_control_[static_cast<size_t>(rs.rank)] = rs.is_control ? 1u : 0u;
        }
    }
    for (int32_t i = 0; i < num_special_tokens_; ++i) {
        const std::string& s = special_strs_[static_cast<size_t>(i)];
        if (!s.empty()) {
            special_map_[s] = i;
            if (s.rfind("<SPECIAL_", 0) != 0) {
                named_special_list_.emplace_back(s, i);
            }
        }
    }
    // Sort named specials longest-first for greedy longest-match in encode_with_special
    std::sort(named_special_list_.begin(), named_special_list_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    for (size_t idx = 0; idx < named_special_list_.size(); ++idx) {
        if (!named_special_list_[idx].first.empty()) {
            special_buckets_[static_cast<unsigned char>(named_special_list_[idx].first[0])].push_back(idx);
        }
    }

    // Populate cached special token IDs from loaded table
    auto get_or = [&](const char* name, int32_t fallback) -> int32_t {
        int32_t id = special_token_id(name);
        return (id >= 0) ? id : fallback;
    };
    unk_id_                  = get_or("<unk>", kTekkenUnkId);
    bos_id_                  = get_or("<s>", kTekkenBosId);
    eos_id_                  = get_or("</s>", kTekkenEosId);
    pad_id_                  = get_or("<pad>", kTekkenPadId);
    inst_start_id_           = get_or("[INST]", kTekkenInstStartId);
    inst_end_id_             = get_or("[/INST]", kTekkenInstEndId);
    sys_start_id_            = get_or("[SYSTEM_PROMPT]", kTekkenSysPromptStartId);
    sys_end_id_              = get_or("[/SYSTEM_PROMPT]", kTekkenSysPromptEndId);
    avail_tools_start_id_    = get_or("[AVAILABLE_TOOLS]", kTekkenAvailToolsStartId);
    avail_tools_end_id_      = get_or("[/AVAILABLE_TOOLS]", kTekkenAvailToolsEndId);
    tool_results_start_id_   = get_or("[TOOL_RESULTS]", kTekkenToolResultsStartId);
    tool_results_end_id_     = get_or("[/TOOL_RESULTS]", kTekkenToolResultsEndId);
    tool_calls_id_           = get_or("[TOOL_CALLS]", kTekkenToolCallsId);
    tool_content_id_         = get_or("[TOOL_CONTENT]", kTekkenToolContentId);
    args_id_                 = get_or("[ARGS]", kTekkenArgsId);
    call_id_token_           = get_or("[CALL_ID]", kTekkenCallIdToken);
    think_start_id_          = get_or("[THINK]", kTekkenThinkStartId);
    think_end_id_            = get_or("[/THINK]", kTekkenThinkEndId);
    model_settings_start_id_ = get_or("[MODEL_SETTINGS]", kTekkenModelSettingsStartId);
    model_settings_end_id_   = get_or("[/MODEL_SETTINGS]", kTekkenModelSettingsEndId);
    img_id_                  = get_or("[IMG]", kTekkenImgId);
    img_break_id_            = get_or("[IMG_BREAK]", kTekkenImgBreakId);
    img_end_id_              = get_or("[IMG_END]", kTekkenImgEndId);
    prefix_id_               = get_or("[PREFIX]", kTekkenPrefixId);
    middle_id_               = get_or("[MIDDLE]", kTekkenMiddleId);
    suffix_id_               = get_or("[SUFFIX]", kTekkenSuffixId);

    loaded_ = true;
    return true;
}

int32_t TekkenTokenizer::special_token_id(std::string_view tok) const {
    auto it = special_map_.find(std::string(tok));
    return (it == special_map_.end()) ? -1 : it->second;
}

void TekkenTokenizer::bpe_encode_chunk(const char* chunk, size_t len,
                                       std::vector<int32_t>& out) const {
    if (len == 0) return;

    // Fast path (hits ~85% of chunks in 1 hash lookup, exact match with tiktoken!)
    const int32_t direct = lookup_rank(chunk, len);
    if (direct >= 0) {
        out.push_back(direct + num_special_tokens_);
        return;
    }

    if (len == 1) {
        const uint8_t b = static_cast<uint8_t>(chunk[0]);
        out.push_back(static_cast<int32_t>(b) + num_special_tokens_);
        return;
    }

    constexpr uint32_t kInf = std::numeric_limits<uint32_t>::max();

    // Small-chunk zero-heap stack path (len <= 64 covers >99.9% of pre-tokenized pieces)
    if (len <= 64) {
        uint32_t pos[65];
        uint32_t rnk[65];
        size_t m = len + 1;
        for (size_t i = 0; i <= len; ++i) {
            pos[i] = static_cast<uint32_t>(i);
            rnk[i] = kInf;
        }
        auto pair_rank = [&](size_t idx) -> uint32_t {
            if (idx + 2 >= m) return kInf;
            int32_t r = lookup_rank(chunk + pos[idx], pos[idx + 2] - pos[idx]);
            return (r >= 0) ? static_cast<uint32_t>(r) : kInf;
        };
        for (size_t i = 0; i + 2 < m; ++i) {
            rnk[i] = pair_rank(i);
        }
        while (m > 2) {
            uint32_t best_r = kInf;
            size_t best_i = 0;
            for (size_t i = 0; i + 2 < m; ++i) {
                if (rnk[i] < best_r) {
                    best_r = rnk[i];
                    best_i = i;
                }
            }
            if (best_r == kInf) break;
            // Remove boundary at best_i + 1
            for (size_t j = best_i + 1; j + 1 < m; ++j) {
                pos[j] = pos[j + 1];
                rnk[j] = rnk[j + 1];
            }
            --m;
            rnk[best_i] = pair_rank(best_i);
            if (best_i > 0) rnk[best_i - 1] = pair_rank(best_i - 1);
        }
        for (size_t i = 0; i + 1 < m; ++i) {
            int32_t r = lookup_rank(chunk + pos[i], pos[i + 1] - pos[i]);
            if (r >= 0) {
                out.push_back(r + num_special_tokens_);
            } else {
                for (uint32_t k = pos[i]; k < pos[i + 1]; ++k) {
                    out.push_back(static_cast<int32_t>(static_cast<uint8_t>(chunk[k])) + num_special_tokens_);
                }
            }
        }
        return;
    }

    // Large-chunk O(N log N) doubly-linked-list + min-heap path (leftmost tie-break exact!)
    std::vector<int32_t> prev_node(len + 1);
    std::vector<int32_t> next_node(len + 1);
    std::vector<uint8_t> alive(len + 1, 1);
    std::vector<uint32_t> cur_rank(len + 1, kInf);
    for (size_t i = 0; i <= len; ++i) {
        prev_node[i] = static_cast<int32_t>(i) - 1;
        next_node[i] = (i < len) ? static_cast<int32_t>(i + 1) : -1;
    }

    struct HeapItem {
        uint32_t rank;
        uint32_t node;
        bool operator>(const HeapItem& o) const {
            return (rank != o.rank) ? (rank > o.rank) : (node > o.node);
        }
    };
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;

    auto eval_and_push = [&](int32_t a) {
        if (a < 0 || !alive[static_cast<size_t>(a)]) return;
        const int32_t b = next_node[static_cast<size_t>(a)];
        if (b < 0) { cur_rank[static_cast<size_t>(a)] = kInf; return; }
        const int32_t c = next_node[static_cast<size_t>(b)];
        if (c < 0) { cur_rank[static_cast<size_t>(a)] = kInf; return; }
        const int32_t r = lookup_rank(chunk + a, static_cast<size_t>(c - a));
        const uint32_t ur = (r >= 0) ? static_cast<uint32_t>(r) : kInf;
        cur_rank[static_cast<size_t>(a)] = ur;
        if (ur != kInf) pq.push(HeapItem{ur, static_cast<uint32_t>(a)});
    };

    for (size_t i = 0; i + 1 < len; ++i) {
        eval_and_push(static_cast<int32_t>(i));
    }

    while (!pq.empty()) {
        HeapItem top = pq.top();
        pq.pop();
        const int32_t a = static_cast<int32_t>(top.node);
        if (!alive[static_cast<size_t>(a)] || cur_rank[static_cast<size_t>(a)] != top.rank) continue;
        const int32_t b = next_node[static_cast<size_t>(a)];
        if (b < 0 || !alive[static_cast<size_t>(b)]) continue;
        const int32_t c = next_node[static_cast<size_t>(b)];
        if (c < 0) continue;

        // Erase node b
        alive[static_cast<size_t>(b)] = 0;
        next_node[static_cast<size_t>(a)] = c;
        prev_node[static_cast<size_t>(c)] = a;

        eval_and_push(a);
        eval_and_push(prev_node[static_cast<size_t>(a)]);
    }

    for (int32_t a = 0; a >= 0 && next_node[static_cast<size_t>(a)] >= 0;
         a = next_node[static_cast<size_t>(a)]) {
        const int32_t b = next_node[static_cast<size_t>(a)];
        const int32_t r = lookup_rank(chunk + a, static_cast<size_t>(b - a));
        if (r >= 0) {
            out.push_back(r + num_special_tokens_);
        } else {
            for (int32_t k = a; k < b; ++k) {
                out.push_back(static_cast<int32_t>(static_cast<uint8_t>(chunk[k])) + num_special_tokens_);
            }
        }
    }
}

void TekkenTokenizer::encode_ordinary_into(std::string_view text,
                                           std::vector<int32_t>& out) const {
    const auto* bytes = reinterpret_cast<const uint8_t*>(text.data());
    const size_t n = text.size();
    size_t pos = 0;
    while (pos < n) {
        // O(run_len) fast-path for contiguous digit runs (avoids O(N^2) re-scan in Branch 3!)
        uint32_t cp0 = 0;
        size_t len0 = 0;
        decode_utf8_cp(bytes, n, pos, cp0, len0);
        if (cls_is_num(classify_cp(cp0))) {
            std::vector<size_t> dig_ends;
            dig_ends.reserve(32);
            size_t p = pos;
            while (p < n) {
                uint32_t cp = 0;
                size_t cl = 0;
                decode_utf8_cp(bytes, n, p, cp, cl);
                if (!cls_is_num(classify_cp(cp))) break;
                p += cl;
                dig_ends.push_back(p);
            }
            const size_t cnt = dig_ends.size();
            size_t idx = 0;
            size_t cur_start = pos;
            size_t first_take = cnt % 3;
            if (first_take == 0) first_take = 3;
            {
                const size_t chunk_end = dig_ends[first_take - 1];
                bpe_encode_chunk(text.data() + cur_start, chunk_end - cur_start, out);
                cur_start = chunk_end;
                idx = first_take;
            }
            while (idx < cnt) {
                const size_t next_idx = std::min(cnt, idx + 3);
                const size_t chunk_end = dig_ends[next_idx - 1];
                bpe_encode_chunk(text.data() + cur_start, chunk_end - cur_start, out);
                cur_start = chunk_end;
                idx = next_idx;
            }
            pos = p;
            continue;
        }
        size_t end = next_tekken_pretoken_end(bytes, n, pos);
        if (end <= pos) end = pos + 1;
        bpe_encode_chunk(text.data() + pos, end - pos, out);
        pos = end;
    }
}

std::vector<int32_t> TekkenTokenizer::encode(std::string_view text,
                                             bool add_bos,
                                             bool add_eos,
                                             bool allow_special) const {
    std::vector<int32_t> out;
    if (!loaded_) return out;
    out.reserve(text.size() / 3 + 4);
    if (add_bos) out.push_back(bos_id_);

    if (!allow_special) {
        encode_ordinary_into(text, out);
    } else {
        const size_t n = text.size();
        size_t seg_start = 0;
        size_t pos = 0;
        while (pos < n) {
            const auto& bucket = special_buckets_[static_cast<unsigned char>(text[pos])];
            int32_t matched_id = -1;
            size_t matched_len = 0;
            for (size_t idx : bucket) {
                const auto& sp = named_special_list_[idx];
                if (pos + sp.first.size() <= n &&
                    std::memcmp(text.data() + pos, sp.first.data(), sp.first.size()) == 0) {
                    matched_id = sp.second;
                    matched_len = sp.first.size();
                    break; // sorted longest-first
                }
            }
            if (matched_id >= 0) {
                if (pos > seg_start) {
                    encode_ordinary_into(text.substr(seg_start, pos - seg_start), out);
                }
                out.push_back(matched_id);
                pos += matched_len;
                seg_start = pos;
            } else {
                ++pos;
            }
        }
        if (seg_start < n) {
            encode_ordinary_into(text.substr(seg_start), out);
        }
    }
    if (add_eos) out.push_back(eos_id_);
    return out;
}

std::string TekkenTokenizer::decode_token_bytes(int32_t id, bool skip_special_tokens) const {
    if (!loaded_ || id < 0) return {};
    if (id < num_special_tokens_) {
        if (skip_special_tokens) return {};
        return special_strs_[static_cast<size_t>(id)];
    }
    const int32_t rank = id - num_special_tokens_;
    if (rank < 0 || rank >= num_base_tokens_) return {};
    const Span& sp = rank_spans_[static_cast<size_t>(rank)];
    return std::string(byte_pool_.data() + sp.offset, sp.length);
}

std::string TekkenTokenizer::decode(const std::vector<int32_t>& ids,
                                    bool skip_special_tokens) const {
    std::string out;
    if (!loaded_) return out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        if (id < 0) continue;
        if (id < num_special_tokens_) {
            if (!skip_special_tokens) {
                out.append(special_strs_[static_cast<size_t>(id)]);
            }
            continue;
        }
        const int32_t rank = id - num_special_tokens_;
        if (rank >= 0 && rank < num_base_tokens_) {
            const Span& sp = rank_spans_[static_cast<size_t>(rank)];
            out.append(byte_pool_.data() + sp.offset, sp.length);
        }
    }
    return out;
}


// ============================================================================
// Auto-Detecting Tokenizer Factory (tekken.json / tiktoken.model / tokenizer.json)
// ============================================================================
std::unique_ptr<ITokenizer> ITokenizer::load_from_dir(const std::string& model_dir,
                                                      std::string* err) {
    auto file_exists = [&](const char* fname) -> bool {
        std::string p = model_dir;
        if (!p.empty() && p.back() != '/' && p.back() != '\\') p.push_back('/');
        p += fname;
        std::ifstream ifs(p, std::ios::binary);
        return ifs.good();
    };

    if (file_exists("tekken.json")) {
        auto tok = std::make_unique<TekkenTokenizer>();
        if (tok->load(model_dir)) return tok;
        if (err) *err = "Failed to load Tekken v15 tokenizer from " + model_dir;
        return nullptr;
    }
    if (file_exists("tiktoken.model") || file_exists("qwen.tiktoken")) {
        auto tok = std::make_unique<TiktokenTokenizer>();
        if (tok->load(model_dir)) return tok;
        if (err) *err = "Failed to load Tiktoken tokenizer from " + model_dir;
        return nullptr;
    }
    if (file_exists("tokenizer.json")) {
        auto tok = std::make_unique<HfBpeTokenizer>();
        if (tok->load(model_dir)) return tok;
        if (err) *err = "Failed to load HuggingFace BPE tokenizer from " + model_dir;
        return nullptr;
    }
    if (err) *err = "No tekken.json, tiktoken.model, or tokenizer.json in " + model_dir;
    std::fprintf(stderr, "[sybila::tokenizer] ERROR: no tekken.json, tiktoken.model, or tokenizer.json in %s\n",
                 model_dir.c_str());
    return nullptr;
}

} // namespace sybila
