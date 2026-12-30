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
#include <unordered_map>
#include <vector>

namespace sybila {

namespace {

// ============================================================================
// Exact Unicode 16.0 Classification Table for DeepSeek-V4.1 Pre-Tokenizer
// Classes:
//   0 = OTHER
//   1 = NL        ('\r', '\n')
//   2 = WS        (\s excluding \r, \n)
//   3 = NUM       (\p{N})
//   4 = LETTER    (\p{L})
//   5 = MARK      (\p{M})
//   6 = PUNCT_SYM (\p{P} | \p{S})
// ============================================================================
struct UniRun { uint32_t lo; uint32_t hi_cls; };
static constexpr UniRun kDsvUniRuns[1492] = {
    {0x85u, 0x852u}, {0xA0u, 0xA02u}, {0xA1u, 0xA96u}, {0xAAu, 0xAA4u}, {0xABu, 0xAC6u},
    {0xAEu, 0xB16u}, {0xB2u, 0xB33u}, {0xB4u, 0xB46u}, {0xB5u, 0xB54u}, {0xB6u, 0xB86u},
    {0xB9u, 0xB93u}, {0xBAu, 0xBA4u}, {0xBBu, 0xBB6u}, {0xBCu, 0xBE3u}, {0xBFu, 0xBF6u},
    {0xC0u, 0xD64u}, {0xD7u, 0xD76u}, {0xD8u, 0xF64u}, {0xF7u, 0xF76u}, {0xF8u, 0x2C14u},
    {0x2C2u, 0x2C56u}, {0x2C6u, 0x2D14u}, {0x2D2u, 0x2DF6u}, {0x2E0u, 0x2E44u},
    {0x2E5u, 0x2EB6u}, {0x2ECu, 0x2EC4u}, {0x2EDu, 0x2ED6u}, {0x2EEu, 0x2EE4u},
    {0x2EFu, 0x2FF6u}, {0x300u, 0x36F5u}, {0x370u, 0x3744u}, {0x375u, 0x3756u},
    {0x376u, 0x3774u}, {0x37Au, 0x37D4u}, {0x37Eu, 0x37E6u}, {0x37Fu, 0x37F4u},
    {0x384u, 0x3856u}, {0x386u, 0x3864u}, {0x387u, 0x3876u}, {0x388u, 0x38A4u},
    {0x38Cu, 0x38C4u}, {0x38Eu, 0x3A14u}, {0x3A3u, 0x3F54u}, {0x3F6u, 0x3F66u},
    {0x3F7u, 0x4814u}, {0x482u, 0x4826u}, {0x483u, 0x4895u}, {0x48Au, 0x52F4u},
    {0x531u, 0x5564u}, {0x559u, 0x5594u}, {0x55Au, 0x55F6u}, {0x560u, 0x5884u},
    {0x589u, 0x58A6u}, {0x58Du, 0x58F6u}, {0x591u, 0x5BD5u}, {0x5BEu, 0x5BE6u},
    {0x5BFu, 0x5BF5u}, {0x5C0u, 0x5C06u}, {0x5C1u, 0x5C25u}, {0x5C3u, 0x5C36u},
    {0x5C4u, 0x5C55u}, {0x5C6u, 0x5C66u}, {0x5C7u, 0x5C75u}, {0x5D0u, 0x5EA4u},
    {0x5EFu, 0x5F24u}, {0x5F3u, 0x5F46u}, {0x606u, 0x60F6u}, {0x610u, 0x61A5u},
    {0x61Bu, 0x61B6u}, {0x61Du, 0x61F6u}, {0x620u, 0x64A4u}, {0x64Bu, 0x65F5u},
    {0x660u, 0x6693u}, {0x66Au, 0x66D6u}, {0x66Eu, 0x66F4u}, {0x670u, 0x6705u},
    {0x671u, 0x6D34u}, {0x6D4u, 0x6D46u}, {0x6D5u, 0x6D54u}, {0x6D6u, 0x6DC5u},
    {0x6DEu, 0x6DE6u}, {0x6DFu, 0x6E45u}, {0x6E5u, 0x6E64u}, {0x6E7u, 0x6E85u},
    {0x6E9u, 0x6E96u}, {0x6EAu, 0x6ED5u}, {0x6EEu, 0x6EF4u}, {0x6F0u, 0x6F93u},
    {0x6FAu, 0x6FC4u}, {0x6FDu, 0x6FE6u}, {0x6FFu, 0x6FF4u}, {0x700u, 0x70D6u},
    {0x710u, 0x7104u}, {0x711u, 0x7115u}, {0x712u, 0x72F4u}, {0x730u, 0x74A5u},
    {0x74Du, 0x7A54u}, {0x7A6u, 0x7B05u}, {0x7B1u, 0x7B14u}, {0x7C0u, 0x7C93u},
    {0x7CAu, 0x7EA4u}, {0x7EBu, 0x7F35u}, {0x7F4u, 0x7F54u}, {0x7F6u, 0x7F96u},
    {0x7FAu, 0x7FA4u}, {0x7FDu, 0x7FD5u}, {0x7FEu, 0x7FF6u}, {0x800u, 0x8154u},
    {0x816u, 0x8195u}, {0x81Au, 0x81A4u}, {0x81Bu, 0x8235u}, {0x824u, 0x8244u},
    {0x825u, 0x8275u}, {0x828u, 0x8284u}, {0x829u, 0x82D5u}, {0x830u, 0x83E6u},
    {0x840u, 0x8584u}, {0x859u, 0x85B5u}, {0x85Eu, 0x85E6u}, {0x860u, 0x86A4u},
    {0x870u, 0x8874u}, {0x888u, 0x8886u}, {0x889u, 0x88E4u}, {0x897u, 0x89F5u},
    {0x8A0u, 0x8C94u}, {0x8CAu, 0x8E15u}, {0x8E3u, 0x9035u}, {0x904u, 0x9394u},
    {0x93Au, 0x93C5u}, {0x93Du, 0x93D4u}, {0x93Eu, 0x94F5u}, {0x950u, 0x9504u},
    {0x951u, 0x9575u}, {0x958u, 0x9614u}, {0x962u, 0x9635u}, {0x964u, 0x9656u},
    {0x966u, 0x96F3u}, {0x970u, 0x9706u}, {0x971u, 0x9804u}, {0x981u, 0x9835u},
    {0x985u, 0x98C4u}, {0x98Fu, 0x9904u}, {0x993u, 0x9A84u}, {0x9AAu, 0x9B04u},
    {0x9B2u, 0x9B24u}, {0x9B6u, 0x9B94u}, {0x9BCu, 0x9BC5u}, {0x9BDu, 0x9BD4u},
    {0x9BEu, 0x9C45u}, {0x9C7u, 0x9C85u}, {0x9CBu, 0x9CD5u}, {0x9CEu, 0x9CE4u},
    {0x9D7u, 0x9D75u}, {0x9DCu, 0x9DD4u}, {0x9DFu, 0x9E14u}, {0x9E2u, 0x9E35u},
    {0x9E6u, 0x9EF3u}, {0x9F0u, 0x9F14u}, {0x9F2u, 0x9F36u}, {0x9F4u, 0x9F93u},
    {0x9FAu, 0x9FB6u}, {0x9FCu, 0x9FC4u}, {0x9FDu, 0x9FD6u}, {0x9FEu, 0x9FE5u},
    {0xA01u, 0xA035u}, {0xA05u, 0xA0A4u}, {0xA0Fu, 0xA104u}, {0xA13u, 0xA284u},
    {0xA2Au, 0xA304u}, {0xA32u, 0xA334u}, {0xA35u, 0xA364u}, {0xA38u, 0xA394u},
    {0xA3Cu, 0xA3C5u}, {0xA3Eu, 0xA425u}, {0xA47u, 0xA485u}, {0xA4Bu, 0xA4D5u},
    {0xA51u, 0xA515u}, {0xA59u, 0xA5C4u}, {0xA5Eu, 0xA5E4u}, {0xA66u, 0xA6F3u},
    {0xA70u, 0xA715u}, {0xA72u, 0xA744u}, {0xA75u, 0xA755u}, {0xA76u, 0xA766u},
    {0xA81u, 0xA835u}, {0xA85u, 0xA8D4u}, {0xA8Fu, 0xA914u}, {0xA93u, 0xAA84u},
    {0xAAAu, 0xAB04u}, {0xAB2u, 0xAB34u}, {0xAB5u, 0xAB94u}, {0xABCu, 0xABC5u},
    {0xABDu, 0xABD4u}, {0xABEu, 0xAC55u}, {0xAC7u, 0xAC95u}, {0xACBu, 0xACD5u},
    {0xAD0u, 0xAD04u}, {0xAE0u, 0xAE14u}, {0xAE2u, 0xAE35u}, {0xAE6u, 0xAEF3u},
    {0xAF0u, 0xAF16u}, {0xAF9u, 0xAF94u}, {0xAFAu, 0xAFF5u}, {0xB01u, 0xB035u},
    {0xB05u, 0xB0C4u}, {0xB0Fu, 0xB104u}, {0xB13u, 0xB284u}, {0xB2Au, 0xB304u},
    {0xB32u, 0xB334u}, {0xB35u, 0xB394u}, {0xB3Cu, 0xB3C5u}, {0xB3Du, 0xB3D4u},
    {0xB3Eu, 0xB445u}, {0xB47u, 0xB485u}, {0xB4Bu, 0xB4D5u}, {0xB55u, 0xB575u},
    {0xB5Cu, 0xB5D4u}, {0xB5Fu, 0xB614u}, {0xB62u, 0xB635u}, {0xB66u, 0xB6F3u},
    {0xB70u, 0xB706u}, {0xB71u, 0xB714u}, {0xB72u, 0xB773u}, {0xB82u, 0xB825u},
    {0xB83u, 0xB834u}, {0xB85u, 0xB8A4u}, {0xB8Eu, 0xB904u}, {0xB92u, 0xB954u},
    {0xB99u, 0xB9A4u}, {0xB9Cu, 0xB9C4u}, {0xB9Eu, 0xB9F4u}, {0xBA3u, 0xBA44u},
    {0xBA8u, 0xBAA4u}, {0xBAEu, 0xBB94u}, {0xBBEu, 0xBC25u}, {0xBC6u, 0xBC85u},
    {0xBCAu, 0xBCD5u}, {0xBD0u, 0xBD04u}, {0xBD7u, 0xBD75u}, {0xBE6u, 0xBF23u},
    {0xBF3u, 0xBFA6u}, {0xC00u, 0xC045u}, {0xC05u, 0xC0C4u}, {0xC0Eu, 0xC104u},
    {0xC12u, 0xC284u}, {0xC2Au, 0xC394u}, {0xC3Cu, 0xC3C5u}, {0xC3Du, 0xC3D4u},
    {0xC3Eu, 0xC445u}, {0xC46u, 0xC485u}, {0xC4Au, 0xC4D5u}, {0xC55u, 0xC565u},
    {0xC58u, 0xC5A4u}, {0xC5Du, 0xC5D4u}, {0xC60u, 0xC614u}, {0xC62u, 0xC635u},
    {0xC66u, 0xC6F3u}, {0xC77u, 0xC776u}, {0xC78u, 0xC7E3u}, {0xC7Fu, 0xC7F6u},
    {0xC80u, 0xC804u}, {0xC81u, 0xC835u}, {0xC84u, 0xC846u}, {0xC85u, 0xC8C4u},
    {0xC8Eu, 0xC904u}, {0xC92u, 0xCA84u}, {0xCAAu, 0xCB34u}, {0xCB5u, 0xCB94u},
    {0xCBCu, 0xCBC5u}, {0xCBDu, 0xCBD4u}, {0xCBEu, 0xCC45u}, {0xCC6u, 0xCC85u},
    {0xCCAu, 0xCCD5u}, {0xCD5u, 0xCD65u}, {0xCDDu, 0xCDE4u}, {0xCE0u, 0xCE14u},
    {0xCE2u, 0xCE35u}, {0xCE6u, 0xCEF3u}, {0xCF1u, 0xCF24u}, {0xCF3u, 0xCF35u},
    {0xD00u, 0xD035u}, {0xD04u, 0xD0C4u}, {0xD0Eu, 0xD104u}, {0xD12u, 0xD3A4u},
    {0xD3Bu, 0xD3C5u}, {0xD3Du, 0xD3D4u}, {0xD3Eu, 0xD445u}, {0xD46u, 0xD485u},
    {0xD4Au, 0xD4D5u}, {0xD4Eu, 0xD4E4u}, {0xD4Fu, 0xD4F6u}, {0xD54u, 0xD564u},
    {0xD57u, 0xD575u}, {0xD58u, 0xD5E3u}, {0xD5Fu, 0xD614u}, {0xD62u, 0xD635u},
    {0xD66u, 0xD783u}, {0xD79u, 0xD796u}, {0xD7Au, 0xD7F4u}, {0xD81u, 0xD835u},
    {0xD85u, 0xD964u}, {0xD9Au, 0xDB14u}, {0xDB3u, 0xDBB4u}, {0xDBDu, 0xDBD4u},
    {0xDC0u, 0xDC64u}, {0xDCAu, 0xDCA5u}, {0xDCFu, 0xDD45u}, {0xDD6u, 0xDD65u},
    {0xDD8u, 0xDDF5u}, {0xDE6u, 0xDEF3u}, {0xDF2u, 0xDF35u}, {0xDF4u, 0xDF46u},
    {0xE01u, 0xE304u}, {0xE31u, 0xE315u}, {0xE32u, 0xE334u}, {0xE34u, 0xE3A5u},
    {0xE3Fu, 0xE3F6u}, {0xE40u, 0xE464u}, {0xE47u, 0xE4E5u}, {0xE4Fu, 0xE4F6u},
    {0xE50u, 0xE593u}, {0xE5Au, 0xE5B6u}, {0xE81u, 0xE824u}, {0xE84u, 0xE844u},
    {0xE86u, 0xE8A4u}, {0xE8Cu, 0xEA34u}, {0xEA5u, 0xEA54u}, {0xEA7u, 0xEB04u},
    {0xEB1u, 0xEB15u}, {0xEB2u, 0xEB34u}, {0xEB4u, 0xEBC5u}, {0xEBDu, 0xEBD4u},
    {0xEC0u, 0xEC44u}, {0xEC6u, 0xEC64u}, {0xEC8u, 0xECE5u}, {0xED0u, 0xED93u},
    {0xEDCu, 0xEDF4u}, {0xF00u, 0xF004u}, {0xF01u, 0xF176u}, {0xF18u, 0xF195u},
    {0xF1Au, 0xF1F6u}, {0xF20u, 0xF333u}, {0xF34u, 0xF346u}, {0xF35u, 0xF355u},
    {0xF36u, 0xF366u}, {0xF37u, 0xF375u}, {0xF38u, 0xF386u}, {0xF39u, 0xF395u},
    {0xF3Au, 0xF3D6u}, {0xF3Eu, 0xF3F5u}, {0xF40u, 0xF474u}, {0xF49u, 0xF6C4u},
    {0xF71u, 0xF845u}, {0xF85u, 0xF856u}, {0xF86u, 0xF875u}, {0xF88u, 0xF8C4u},
    {0xF8Du, 0xF975u}, {0xF99u, 0xFBC5u}, {0xFBEu, 0xFC56u}, {0xFC6u, 0xFC65u},
    {0xFC7u, 0xFCC6u}, {0xFCEu, 0xFDA6u}, {0x1000u, 0x102A4u}, {0x102Bu, 0x103E5u},
    {0x103Fu, 0x103F4u}, {0x1040u, 0x10493u}, {0x104Au, 0x104F6u}, {0x1050u, 0x10554u},
    {0x1056u, 0x10595u}, {0x105Au, 0x105D4u}, {0x105Eu, 0x10605u}, {0x1061u, 0x10614u},
    {0x1062u, 0x10645u}, {0x1065u, 0x10664u}, {0x1067u, 0x106D5u}, {0x106Eu, 0x10704u},
    {0x1071u, 0x10745u}, {0x1075u, 0x10814u}, {0x1082u, 0x108D5u}, {0x108Eu, 0x108E4u},
    {0x108Fu, 0x108F5u}, {0x1090u, 0x10993u}, {0x109Au, 0x109D5u}, {0x109Eu, 0x109F6u},
    {0x10A0u, 0x10C54u}, {0x10C7u, 0x10C74u}, {0x10CDu, 0x10CD4u}, {0x10D0u, 0x10FA4u},
    {0x10FBu, 0x10FB6u}, {0x10FCu, 0x12484u}, {0x124Au, 0x124D4u}, {0x1250u, 0x12564u},
    {0x1258u, 0x12584u}, {0x125Au, 0x125D4u}, {0x1260u, 0x12884u}, {0x128Au, 0x128D4u},
    {0x1290u, 0x12B04u}, {0x12B2u, 0x12B54u}, {0x12B8u, 0x12BE4u}, {0x12C0u, 0x12C04u},
    {0x12C2u, 0x12C54u}, {0x12C8u, 0x12D64u}, {0x12D8u, 0x13104u}, {0x1312u, 0x13154u},
    {0x1318u, 0x135A4u}, {0x135Du, 0x135F5u}, {0x1360u, 0x13686u}, {0x1369u, 0x137C3u},
    {0x1380u, 0x138F4u}, {0x1390u, 0x13996u}, {0x13A0u, 0x13F54u}, {0x13F8u, 0x13FD4u},
    {0x1400u, 0x14006u}, {0x1401u, 0x166C4u}, {0x166Du, 0x166E6u}, {0x166Fu, 0x167F4u},
    {0x1680u, 0x16802u}, {0x1681u, 0x169A4u}, {0x169Bu, 0x169C6u}, {0x16A0u, 0x16EA4u},
    {0x16EBu, 0x16ED6u}, {0x16EEu, 0x16F03u}, {0x16F1u, 0x16F84u}, {0x1700u, 0x17114u},
    {0x1712u, 0x17155u}, {0x171Fu, 0x17314u}, {0x1732u, 0x17345u}, {0x1735u, 0x17366u},
    {0x1740u, 0x17514u}, {0x1752u, 0x17535u}, {0x1760u, 0x176C4u}, {0x176Eu, 0x17704u},
    {0x1772u, 0x17735u}, {0x1780u, 0x17B34u}, {0x17B4u, 0x17D35u}, {0x17D4u, 0x17D66u},
    {0x17D7u, 0x17D74u}, {0x17D8u, 0x17DB6u}, {0x17DCu, 0x17DC4u}, {0x17DDu, 0x17DD5u},
    {0x17E0u, 0x17E93u}, {0x17F0u, 0x17F93u}, {0x1800u, 0x180A6u}, {0x180Bu, 0x180D5u},
    {0x180Fu, 0x180F5u}, {0x1810u, 0x18193u}, {0x1820u, 0x18784u}, {0x1880u, 0x18844u},
    {0x1885u, 0x18865u}, {0x1887u, 0x18A84u}, {0x18A9u, 0x18A95u}, {0x18AAu, 0x18AA4u},
    {0x18B0u, 0x18F54u}, {0x1900u, 0x191E4u}, {0x1920u, 0x192B5u}, {0x1930u, 0x193B5u},
    {0x1940u, 0x19406u}, {0x1944u, 0x19456u}, {0x1946u, 0x194F3u}, {0x1950u, 0x196D4u},
    {0x1970u, 0x19744u}, {0x1980u, 0x19AB4u}, {0x19B0u, 0x19C94u}, {0x19D0u, 0x19DA3u},
    {0x19DEu, 0x19FF6u}, {0x1A00u, 0x1A164u}, {0x1A17u, 0x1A1B5u}, {0x1A1Eu, 0x1A1F6u},
    {0x1A20u, 0x1A544u}, {0x1A55u, 0x1A5E5u}, {0x1A60u, 0x1A7C5u}, {0x1A7Fu, 0x1A7F5u},
    {0x1A80u, 0x1A893u}, {0x1A90u, 0x1A993u}, {0x1AA0u, 0x1AA66u}, {0x1AA7u, 0x1AA74u},
    {0x1AA8u, 0x1AAD6u}, {0x1AB0u, 0x1ACE5u}, {0x1B00u, 0x1B045u}, {0x1B05u, 0x1B334u},
    {0x1B34u, 0x1B445u}, {0x1B45u, 0x1B4C4u}, {0x1B4Eu, 0x1B4F6u}, {0x1B50u, 0x1B593u},
    {0x1B5Au, 0x1B6A6u}, {0x1B6Bu, 0x1B735u}, {0x1B74u, 0x1B7F6u}, {0x1B80u, 0x1B825u},
    {0x1B83u, 0x1BA04u}, {0x1BA1u, 0x1BAD5u}, {0x1BAEu, 0x1BAF4u}, {0x1BB0u, 0x1BB93u},
    {0x1BBAu, 0x1BE54u}, {0x1BE6u, 0x1BF35u}, {0x1BFCu, 0x1BFF6u}, {0x1C00u, 0x1C234u},
    {0x1C24u, 0x1C375u}, {0x1C3Bu, 0x1C3F6u}, {0x1C40u, 0x1C493u}, {0x1C4Du, 0x1C4F4u},
    {0x1C50u, 0x1C593u}, {0x1C5Au, 0x1C7D4u}, {0x1C7Eu, 0x1C7F6u}, {0x1C80u, 0x1C8A4u},
    {0x1C90u, 0x1CBA4u}, {0x1CBDu, 0x1CBF4u}, {0x1CC0u, 0x1CC76u}, {0x1CD0u, 0x1CD25u},
    {0x1CD3u, 0x1CD36u}, {0x1CD4u, 0x1CE85u}, {0x1CE9u, 0x1CEC4u}, {0x1CEDu, 0x1CED5u},
    {0x1CEEu, 0x1CF34u}, {0x1CF4u, 0x1CF45u}, {0x1CF5u, 0x1CF64u}, {0x1CF7u, 0x1CF95u},
    {0x1CFAu, 0x1CFA4u}, {0x1D00u, 0x1DBF4u}, {0x1DC0u, 0x1DFF5u}, {0x1E00u, 0x1F154u},
    {0x1F18u, 0x1F1D4u}, {0x1F20u, 0x1F454u}, {0x1F48u, 0x1F4D4u}, {0x1F50u, 0x1F574u},
    {0x1F59u, 0x1F594u}, {0x1F5Bu, 0x1F5B4u}, {0x1F5Du, 0x1F5D4u}, {0x1F5Fu, 0x1F7D4u},
    {0x1F80u, 0x1FB44u}, {0x1FB6u, 0x1FBC4u}, {0x1FBDu, 0x1FBD6u}, {0x1FBEu, 0x1FBE4u},
    {0x1FBFu, 0x1FC16u}, {0x1FC2u, 0x1FC44u}, {0x1FC6u, 0x1FCC4u}, {0x1FCDu, 0x1FCF6u},
    {0x1FD0u, 0x1FD34u}, {0x1FD6u, 0x1FDB4u}, {0x1FDDu, 0x1FDF6u}, {0x1FE0u, 0x1FEC4u},
    {0x1FEDu, 0x1FEF6u}, {0x1FF2u, 0x1FF44u}, {0x1FF6u, 0x1FFC4u}, {0x1FFDu, 0x1FFE6u},
    {0x2000u, 0x200A2u}, {0x2010u, 0x20276u}, {0x2028u, 0x20292u}, {0x202Fu, 0x202F2u},
    {0x2030u, 0x205E6u}, {0x205Fu, 0x205F2u}, {0x2070u, 0x20703u}, {0x2071u, 0x20714u},
    {0x2074u, 0x20793u}, {0x207Au, 0x207E6u}, {0x207Fu, 0x207F4u}, {0x2080u, 0x20893u},
    {0x208Au, 0x208E6u}, {0x2090u, 0x209C4u}, {0x20A0u, 0x20C06u}, {0x20D0u, 0x20F05u},
    {0x2100u, 0x21016u}, {0x2102u, 0x21024u}, {0x2103u, 0x21066u}, {0x2107u, 0x21074u},
    {0x2108u, 0x21096u}, {0x210Au, 0x21134u}, {0x2114u, 0x21146u}, {0x2115u, 0x21154u},
    {0x2116u, 0x21186u}, {0x2119u, 0x211D4u}, {0x211Eu, 0x21236u}, {0x2124u, 0x21244u},
    {0x2125u, 0x21256u}, {0x2126u, 0x21264u}, {0x2127u, 0x21276u}, {0x2128u, 0x21284u},
    {0x2129u, 0x21296u}, {0x212Au, 0x212D4u}, {0x212Eu, 0x212E6u}, {0x212Fu, 0x21394u},
    {0x213Au, 0x213B6u}, {0x213Cu, 0x213F4u}, {0x2140u, 0x21446u}, {0x2145u, 0x21494u},
    {0x214Au, 0x214D6u}, {0x214Eu, 0x214E4u}, {0x214Fu, 0x214F6u}, {0x2150u, 0x21823u},
    {0x2183u, 0x21844u}, {0x2185u, 0x21893u}, {0x218Au, 0x218B6u}, {0x2190u, 0x24296u},
    {0x2440u, 0x244A6u}, {0x2460u, 0x249B3u}, {0x249Cu, 0x24E96u}, {0x24EAu, 0x24FF3u},
    {0x2500u, 0x27756u}, {0x2776u, 0x27933u}, {0x2794u, 0x2B736u}, {0x2B76u, 0x2B956u},
    {0x2B97u, 0x2BFF6u}, {0x2C00u, 0x2CE44u}, {0x2CE5u, 0x2CEA6u}, {0x2CEBu, 0x2CEE4u},
    {0x2CEFu, 0x2CF15u}, {0x2CF2u, 0x2CF34u}, {0x2CF9u, 0x2CFC6u}, {0x2CFDu, 0x2CFD3u},
    {0x2CFEu, 0x2CFF6u}, {0x2D00u, 0x2D254u}, {0x2D27u, 0x2D274u}, {0x2D2Du, 0x2D2D4u},
    {0x2D30u, 0x2D674u}, {0x2D6Fu, 0x2D6F4u}, {0x2D70u, 0x2D706u}, {0x2D7Fu, 0x2D7F5u},
    {0x2D80u, 0x2D964u}, {0x2DA0u, 0x2DA64u}, {0x2DA8u, 0x2DAE4u}, {0x2DB0u, 0x2DB64u},
    {0x2DB8u, 0x2DBE4u}, {0x2DC0u, 0x2DC64u}, {0x2DC8u, 0x2DCE4u}, {0x2DD0u, 0x2DD64u},
    {0x2DD8u, 0x2DDE4u}, {0x2DE0u, 0x2DFF5u}, {0x2E00u, 0x2E2E6u}, {0x2E2Fu, 0x2E2F4u},
    {0x2E30u, 0x2E5D6u}, {0x2E80u, 0x2E996u}, {0x2E9Bu, 0x2EF36u}, {0x2F00u, 0x2FD56u},
    {0x2FF0u, 0x2FFF6u}, {0x3000u, 0x30002u}, {0x3001u, 0x30046u}, {0x3005u, 0x30064u},
    {0x3007u, 0x30073u}, {0x3008u, 0x30206u}, {0x3021u, 0x30293u}, {0x302Au, 0x302F5u},
    {0x3030u, 0x30306u}, {0x3031u, 0x30354u}, {0x3036u, 0x30376u}, {0x3038u, 0x303A3u},
    {0x303Bu, 0x303C4u}, {0x303Du, 0x303F6u}, {0x3041u, 0x30964u}, {0x3099u, 0x309A5u},
    {0x309Bu, 0x309C6u}, {0x309Du, 0x309F4u}, {0x30A0u, 0x30A06u}, {0x30A1u, 0x30FA4u},
    {0x30FBu, 0x30FB6u}, {0x30FCu, 0x30FF4u}, {0x3105u, 0x312F4u}, {0x3131u, 0x318E4u},
    {0x3190u, 0x31916u}, {0x3192u, 0x31953u}, {0x3196u, 0x319F6u}, {0x31A0u, 0x31BF4u},
    {0x31C0u, 0x31E56u}, {0x31EFu, 0x31EF6u}, {0x31F0u, 0x31FF4u}, {0x3200u, 0x321E6u},
    {0x3220u, 0x32293u}, {0x322Au, 0x32476u}, {0x3248u, 0x324F3u}, {0x3250u, 0x32506u},
    {0x3251u, 0x325F3u}, {0x3260u, 0x327F6u}, {0x3280u, 0x32893u}, {0x328Au, 0x32B06u},
    {0x32B1u, 0x32BF3u}, {0x32C0u, 0x33FF6u}, {0x3400u, 0x4DBF4u}, {0x4DC0u, 0x4DFF6u},
    {0x4E00u, 0xA48C4u}, {0xA490u, 0xA4C66u}, {0xA4D0u, 0xA4FD4u}, {0xA4FEu, 0xA4FF6u},
    {0xA500u, 0xA60C4u}, {0xA60Du, 0xA60F6u}, {0xA610u, 0xA61F4u}, {0xA620u, 0xA6293u},
    {0xA62Au, 0xA62B4u}, {0xA640u, 0xA66E4u}, {0xA66Fu, 0xA6725u}, {0xA673u, 0xA6736u},
    {0xA674u, 0xA67D5u}, {0xA67Eu, 0xA67E6u}, {0xA67Fu, 0xA69D4u}, {0xA69Eu, 0xA69F5u},
    {0xA6A0u, 0xA6E54u}, {0xA6E6u, 0xA6EF3u}, {0xA6F0u, 0xA6F15u}, {0xA6F2u, 0xA6F76u},
    {0xA700u, 0xA7166u}, {0xA717u, 0xA71F4u}, {0xA720u, 0xA7216u}, {0xA722u, 0xA7884u},
    {0xA789u, 0xA78A6u}, {0xA78Bu, 0xA7CD4u}, {0xA7D0u, 0xA7D14u}, {0xA7D3u, 0xA7D34u},
    {0xA7D5u, 0xA7DC4u}, {0xA7F2u, 0xA8014u}, {0xA802u, 0xA8025u}, {0xA803u, 0xA8054u},
    {0xA806u, 0xA8065u}, {0xA807u, 0xA80A4u}, {0xA80Bu, 0xA80B5u}, {0xA80Cu, 0xA8224u},
    {0xA823u, 0xA8275u}, {0xA828u, 0xA82B6u}, {0xA82Cu, 0xA82C5u}, {0xA830u, 0xA8353u},
    {0xA836u, 0xA8396u}, {0xA840u, 0xA8734u}, {0xA874u, 0xA8776u}, {0xA880u, 0xA8815u},
    {0xA882u, 0xA8B34u}, {0xA8B4u, 0xA8C55u}, {0xA8CEu, 0xA8CF6u}, {0xA8D0u, 0xA8D93u},
    {0xA8E0u, 0xA8F15u}, {0xA8F2u, 0xA8F74u}, {0xA8F8u, 0xA8FA6u}, {0xA8FBu, 0xA8FB4u},
    {0xA8FCu, 0xA8FC6u}, {0xA8FDu, 0xA8FE4u}, {0xA8FFu, 0xA8FF5u}, {0xA900u, 0xA9093u},
    {0xA90Au, 0xA9254u}, {0xA926u, 0xA92D5u}, {0xA92Eu, 0xA92F6u}, {0xA930u, 0xA9464u},
    {0xA947u, 0xA9535u}, {0xA95Fu, 0xA95F6u}, {0xA960u, 0xA97C4u}, {0xA980u, 0xA9835u},
    {0xA984u, 0xA9B24u}, {0xA9B3u, 0xA9C05u}, {0xA9C1u, 0xA9CD6u}, {0xA9CFu, 0xA9CF4u},
    {0xA9D0u, 0xA9D93u}, {0xA9DEu, 0xA9DF6u}, {0xA9E0u, 0xA9E44u}, {0xA9E5u, 0xA9E55u},
    {0xA9E6u, 0xA9EF4u}, {0xA9F0u, 0xA9F93u}, {0xA9FAu, 0xA9FE4u}, {0xAA00u, 0xAA284u},
    {0xAA29u, 0xAA365u}, {0xAA40u, 0xAA424u}, {0xAA43u, 0xAA435u}, {0xAA44u, 0xAA4B4u},
    {0xAA4Cu, 0xAA4D5u}, {0xAA50u, 0xAA593u}, {0xAA5Cu, 0xAA5F6u}, {0xAA60u, 0xAA764u},
    {0xAA77u, 0xAA796u}, {0xAA7Au, 0xAA7A4u}, {0xAA7Bu, 0xAA7D5u}, {0xAA7Eu, 0xAAAF4u},
    {0xAAB0u, 0xAAB05u}, {0xAAB1u, 0xAAB14u}, {0xAAB2u, 0xAAB45u}, {0xAAB5u, 0xAAB64u},
    {0xAAB7u, 0xAAB85u}, {0xAAB9u, 0xAABD4u}, {0xAABEu, 0xAABF5u}, {0xAAC0u, 0xAAC04u},
    {0xAAC1u, 0xAAC15u}, {0xAAC2u, 0xAAC24u}, {0xAADBu, 0xAADD4u}, {0xAADEu, 0xAADF6u},
    {0xAAE0u, 0xAAEA4u}, {0xAAEBu, 0xAAEF5u}, {0xAAF0u, 0xAAF16u}, {0xAAF2u, 0xAAF44u},
    {0xAAF5u, 0xAAF65u}, {0xAB01u, 0xAB064u}, {0xAB09u, 0xAB0E4u}, {0xAB11u, 0xAB164u},
    {0xAB20u, 0xAB264u}, {0xAB28u, 0xAB2E4u}, {0xAB30u, 0xAB5A4u}, {0xAB5Bu, 0xAB5B6u},
    {0xAB5Cu, 0xAB694u}, {0xAB6Au, 0xAB6B6u}, {0xAB70u, 0xABE24u}, {0xABE3u, 0xABEA5u},
    {0xABEBu, 0xABEB6u}, {0xABECu, 0xABED5u}, {0xABF0u, 0xABF93u}, {0xAC00u, 0xD7A34u},
    {0xD7B0u, 0xD7C64u}, {0xD7CBu, 0xD7FB4u}, {0xF900u, 0xFA6D4u}, {0xFA70u, 0xFAD94u},
    {0xFB00u, 0xFB064u}, {0xFB13u, 0xFB174u}, {0xFB1Du, 0xFB1D4u}, {0xFB1Eu, 0xFB1E5u},
    {0xFB1Fu, 0xFB284u}, {0xFB29u, 0xFB296u}, {0xFB2Au, 0xFB364u}, {0xFB38u, 0xFB3C4u},
    {0xFB3Eu, 0xFB3E4u}, {0xFB40u, 0xFB414u}, {0xFB43u, 0xFB444u}, {0xFB46u, 0xFBB14u},
    {0xFBB2u, 0xFBC26u}, {0xFBD3u, 0xFD3D4u}, {0xFD3Eu, 0xFD4F6u}, {0xFD50u, 0xFD8F4u},
    {0xFD92u, 0xFDC74u}, {0xFDCFu, 0xFDCF6u}, {0xFDF0u, 0xFDFB4u}, {0xFDFCu, 0xFDFF6u},
    {0xFE00u, 0xFE0F5u}, {0xFE10u, 0xFE196u}, {0xFE20u, 0xFE2F5u}, {0xFE30u, 0xFE526u},
    {0xFE54u, 0xFE666u}, {0xFE68u, 0xFE6B6u}, {0xFE70u, 0xFE744u}, {0xFE76u, 0xFEFC4u},
    {0xFF01u, 0xFF0F6u}, {0xFF10u, 0xFF193u}, {0xFF1Au, 0xFF206u}, {0xFF21u, 0xFF3A4u},
    {0xFF3Bu, 0xFF406u}, {0xFF41u, 0xFF5A4u}, {0xFF5Bu, 0xFF656u}, {0xFF66u, 0xFFBE4u},
    {0xFFC2u, 0xFFC74u}, {0xFFCAu, 0xFFCF4u}, {0xFFD2u, 0xFFD74u}, {0xFFDAu, 0xFFDC4u},
    {0xFFE0u, 0xFFE66u}, {0xFFE8u, 0xFFEE6u}, {0xFFFCu, 0xFFFD6u}, {0x10000u, 0x1000B4u},
    {0x1000Du, 0x100264u}, {0x10028u, 0x1003A4u}, {0x1003Cu, 0x1003D4u}, {0x1003Fu, 0x1004D4u},
    {0x10050u, 0x1005D4u}, {0x10080u, 0x100FA4u}, {0x10100u, 0x101026u}, {0x10107u, 0x101333u},
    {0x10137u, 0x1013F6u}, {0x10140u, 0x101783u}, {0x10179u, 0x101896u}, {0x1018Au, 0x1018B3u},
    {0x1018Cu, 0x1018E6u}, {0x10190u, 0x1019C6u}, {0x101A0u, 0x101A06u}, {0x101D0u, 0x101FC6u},
    {0x101FDu, 0x101FD5u}, {0x10280u, 0x1029C4u}, {0x102A0u, 0x102D04u}, {0x102E0u, 0x102E05u},
    {0x102E1u, 0x102FB3u}, {0x10300u, 0x1031F4u}, {0x10320u, 0x103233u}, {0x1032Du, 0x103404u},
    {0x10341u, 0x103413u}, {0x10342u, 0x103494u}, {0x1034Au, 0x1034A3u}, {0x10350u, 0x103754u},
    {0x10376u, 0x1037A5u}, {0x10380u, 0x1039D4u}, {0x1039Fu, 0x1039F6u}, {0x103A0u, 0x103C34u},
    {0x103C8u, 0x103CF4u}, {0x103D0u, 0x103D06u}, {0x103D1u, 0x103D53u}, {0x10400u, 0x1049D4u},
    {0x104A0u, 0x104A93u}, {0x104B0u, 0x104D34u}, {0x104D8u, 0x104FB4u}, {0x10500u, 0x105274u},
    {0x10530u, 0x105634u}, {0x1056Fu, 0x1056F6u}, {0x10570u, 0x1057A4u}, {0x1057Cu, 0x1058A4u},
    {0x1058Cu, 0x105924u}, {0x10594u, 0x105954u}, {0x10597u, 0x105A14u}, {0x105A3u, 0x105B14u},
    {0x105B3u, 0x105B94u}, {0x105BBu, 0x105BC4u}, {0x105C0u, 0x105F34u}, {0x10600u, 0x107364u},
    {0x10740u, 0x107554u}, {0x10760u, 0x107674u}, {0x10780u, 0x107854u}, {0x10787u, 0x107B04u},
    {0x107B2u, 0x107BA4u}, {0x10800u, 0x108054u}, {0x10808u, 0x108084u}, {0x1080Au, 0x108354u},
    {0x10837u, 0x108384u}, {0x1083Cu, 0x1083C4u}, {0x1083Fu, 0x108554u}, {0x10857u, 0x108576u},
    {0x10858u, 0x1085F3u}, {0x10860u, 0x108764u}, {0x10877u, 0x108786u}, {0x10879u, 0x1087F3u},
    {0x10880u, 0x1089E4u}, {0x108A7u, 0x108AF3u}, {0x108E0u, 0x108F24u}, {0x108F4u, 0x108F54u},
    {0x108FBu, 0x108FF3u}, {0x10900u, 0x109154u}, {0x10916u, 0x1091B3u}, {0x1091Fu, 0x1091F6u},
    {0x10920u, 0x109394u}, {0x1093Fu, 0x1093F6u}, {0x10980u, 0x109B74u}, {0x109BCu, 0x109BD3u},
    {0x109BEu, 0x109BF4u}, {0x109C0u, 0x109CF3u}, {0x109D2u, 0x109FF3u}, {0x10A00u, 0x10A004u},
    {0x10A01u, 0x10A035u}, {0x10A05u, 0x10A065u}, {0x10A0Cu, 0x10A0F5u}, {0x10A10u, 0x10A134u},
    {0x10A15u, 0x10A174u}, {0x10A19u, 0x10A354u}, {0x10A38u, 0x10A3A5u}, {0x10A3Fu, 0x10A3F5u},
    {0x10A40u, 0x10A483u}, {0x10A50u, 0x10A586u}, {0x10A60u, 0x10A7C4u}, {0x10A7Du, 0x10A7E3u},
    {0x10A7Fu, 0x10A7F6u}, {0x10A80u, 0x10A9C4u}, {0x10A9Du, 0x10A9F3u}, {0x10AC0u, 0x10AC74u},
    {0x10AC8u, 0x10AC86u}, {0x10AC9u, 0x10AE44u}, {0x10AE5u, 0x10AE65u}, {0x10AEBu, 0x10AEF3u},
    {0x10AF0u, 0x10AF66u}, {0x10B00u, 0x10B354u}, {0x10B39u, 0x10B3F6u}, {0x10B40u, 0x10B554u},
    {0x10B58u, 0x10B5F3u}, {0x10B60u, 0x10B724u}, {0x10B78u, 0x10B7F3u}, {0x10B80u, 0x10B914u},
    {0x10B99u, 0x10B9C6u}, {0x10BA9u, 0x10BAF3u}, {0x10C00u, 0x10C484u}, {0x10C80u, 0x10CB24u},
    {0x10CC0u, 0x10CF24u}, {0x10CFAu, 0x10CFF3u}, {0x10D00u, 0x10D234u}, {0x10D24u, 0x10D275u},
    {0x10D30u, 0x10D393u}, {0x10D40u, 0x10D493u}, {0x10D4Au, 0x10D654u}, {0x10D69u, 0x10D6D5u},
    {0x10D6Eu, 0x10D6E6u}, {0x10D6Fu, 0x10D854u}, {0x10D8Eu, 0x10D8F6u}, {0x10E60u, 0x10E7E3u},
    {0x10E80u, 0x10EA94u}, {0x10EABu, 0x10EAC5u}, {0x10EADu, 0x10EAD6u}, {0x10EB0u, 0x10EB14u},
    {0x10EC2u, 0x10EC44u}, {0x10EFCu, 0x10EFF5u}, {0x10F00u, 0x10F1C4u}, {0x10F1Du, 0x10F263u},
    {0x10F27u, 0x10F274u}, {0x10F30u, 0x10F454u}, {0x10F46u, 0x10F505u}, {0x10F51u, 0x10F543u},
    {0x10F55u, 0x10F596u}, {0x10F70u, 0x10F814u}, {0x10F82u, 0x10F855u}, {0x10F86u, 0x10F896u},
    {0x10FB0u, 0x10FC44u}, {0x10FC5u, 0x10FCB3u}, {0x10FE0u, 0x10FF64u}, {0x11000u, 0x110025u},
    {0x11003u, 0x110374u}, {0x11038u, 0x110465u}, {0x11047u, 0x1104D6u}, {0x11052u, 0x1106F3u},
    {0x11070u, 0x110705u}, {0x11071u, 0x110724u}, {0x11073u, 0x110745u}, {0x11075u, 0x110754u},
    {0x1107Fu, 0x110825u}, {0x11083u, 0x110AF4u}, {0x110B0u, 0x110BA5u}, {0x110BBu, 0x110BC6u},
    {0x110BEu, 0x110C16u}, {0x110C2u, 0x110C25u}, {0x110D0u, 0x110E84u}, {0x110F0u, 0x110F93u},
    {0x11100u, 0x111025u}, {0x11103u, 0x111264u}, {0x11127u, 0x111345u}, {0x11136u, 0x1113F3u},
    {0x11140u, 0x111436u}, {0x11144u, 0x111444u}, {0x11145u, 0x111465u}, {0x11147u, 0x111474u},
    {0x11150u, 0x111724u}, {0x11173u, 0x111735u}, {0x11174u, 0x111756u}, {0x11176u, 0x111764u},
    {0x11180u, 0x111825u}, {0x11183u, 0x111B24u}, {0x111B3u, 0x111C05u}, {0x111C1u, 0x111C44u},
    {0x111C5u, 0x111C86u}, {0x111C9u, 0x111CC5u}, {0x111CDu, 0x111CD6u}, {0x111CEu, 0x111CF5u},
    {0x111D0u, 0x111D93u}, {0x111DAu, 0x111DA4u}, {0x111DBu, 0x111DB6u}, {0x111DCu, 0x111DC4u},
    {0x111DDu, 0x111DF6u}, {0x111E1u, 0x111F43u}, {0x11200u, 0x112114u}, {0x11213u, 0x1122B4u},
    {0x1122Cu, 0x112375u}, {0x11238u, 0x1123D6u}, {0x1123Eu, 0x1123E5u}, {0x1123Fu, 0x112404u},
    {0x11241u, 0x112415u}, {0x11280u, 0x112864u}, {0x11288u, 0x112884u}, {0x1128Au, 0x1128D4u},
    {0x1128Fu, 0x1129D4u}, {0x1129Fu, 0x112A84u}, {0x112A9u, 0x112A96u}, {0x112B0u, 0x112DE4u},
    {0x112DFu, 0x112EA5u}, {0x112F0u, 0x112F93u}, {0x11300u, 0x113035u}, {0x11305u, 0x1130C4u},
    {0x1130Fu, 0x113104u}, {0x11313u, 0x113284u}, {0x1132Au, 0x113304u}, {0x11332u, 0x113334u},
    {0x11335u, 0x113394u}, {0x1133Bu, 0x1133C5u}, {0x1133Du, 0x1133D4u}, {0x1133Eu, 0x113445u},
    {0x11347u, 0x113485u}, {0x1134Bu, 0x1134D5u}, {0x11350u, 0x113504u}, {0x11357u, 0x113575u},
    {0x1135Du, 0x113614u}, {0x11362u, 0x113635u}, {0x11366u, 0x1136C5u}, {0x11370u, 0x113745u},
    {0x11380u, 0x113894u}, {0x1138Bu, 0x1138B4u}, {0x1138Eu, 0x1138E4u}, {0x11390u, 0x113B54u},
    {0x113B7u, 0x113B74u}, {0x113B8u, 0x113C05u}, {0x113C2u, 0x113C25u}, {0x113C5u, 0x113C55u},
    {0x113C7u, 0x113CA5u}, {0x113CCu, 0x113D05u}, {0x113D1u, 0x113D14u}, {0x113D2u, 0x113D25u},
    {0x113D3u, 0x113D34u}, {0x113D4u, 0x113D56u}, {0x113D7u, 0x113D86u}, {0x113E1u, 0x113E25u},
    {0x11400u, 0x114344u}, {0x11435u, 0x114465u}, {0x11447u, 0x1144A4u}, {0x1144Bu, 0x1144F6u},
    {0x11450u, 0x114593u}, {0x1145Au, 0x1145B6u}, {0x1145Du, 0x1145D6u}, {0x1145Eu, 0x1145E5u},
    {0x1145Fu, 0x114614u}, {0x11480u, 0x114AF4u}, {0x114B0u, 0x114C35u}, {0x114C4u, 0x114C54u},
    {0x114C6u, 0x114C66u}, {0x114C7u, 0x114C74u}, {0x114D0u, 0x114D93u}, {0x11580u, 0x115AE4u},
    {0x115AFu, 0x115B55u}, {0x115B8u, 0x115C05u}, {0x115C1u, 0x115D76u}, {0x115D8u, 0x115DB4u},
    {0x115DCu, 0x115DD5u}, {0x11600u, 0x1162F4u}, {0x11630u, 0x116405u}, {0x11641u, 0x116436u},
    {0x11644u, 0x116444u}, {0x11650u, 0x116593u}, {0x11660u, 0x1166C6u}, {0x11680u, 0x116AA4u},
    {0x116ABu, 0x116B75u}, {0x116B8u, 0x116B84u}, {0x116B9u, 0x116B96u}, {0x116C0u, 0x116C93u},
    {0x116D0u, 0x116E33u}, {0x11700u, 0x1171A4u}, {0x1171Du, 0x1172B5u}, {0x11730u, 0x1173B3u},
    {0x1173Cu, 0x1173F6u}, {0x11740u, 0x117464u}, {0x11800u, 0x1182B4u}, {0x1182Cu, 0x1183A5u},
    {0x1183Bu, 0x1183B6u}, {0x118A0u, 0x118DF4u}, {0x118E0u, 0x118F23u}, {0x118FFu, 0x119064u},
    {0x11909u, 0x119094u}, {0x1190Cu, 0x119134u}, {0x11915u, 0x119164u}, {0x11918u, 0x1192F4u},
    {0x11930u, 0x119355u}, {0x11937u, 0x119385u}, {0x1193Bu, 0x1193E5u}, {0x1193Fu, 0x1193F4u},
    {0x11940u, 0x119405u}, {0x11941u, 0x119414u}, {0x11942u, 0x119435u}, {0x11944u, 0x119466u},
    {0x11950u, 0x119593u}, {0x119A0u, 0x119A74u}, {0x119AAu, 0x119D04u}, {0x119D1u, 0x119D75u},
    {0x119DAu, 0x119E05u}, {0x119E1u, 0x119E14u}, {0x119E2u, 0x119E26u}, {0x119E3u, 0x119E34u},
    {0x119E4u, 0x119E45u}, {0x11A00u, 0x11A004u}, {0x11A01u, 0x11A0A5u}, {0x11A0Bu, 0x11A324u},
    {0x11A33u, 0x11A395u}, {0x11A3Au, 0x11A3A4u}, {0x11A3Bu, 0x11A3E5u}, {0x11A3Fu, 0x11A466u},
    {0x11A47u, 0x11A475u}, {0x11A50u, 0x11A504u}, {0x11A51u, 0x11A5B5u}, {0x11A5Cu, 0x11A894u},
    {0x11A8Au, 0x11A995u}, {0x11A9Au, 0x11A9C6u}, {0x11A9Du, 0x11A9D4u}, {0x11A9Eu, 0x11AA26u},
    {0x11AB0u, 0x11AF84u}, {0x11B00u, 0x11B096u}, {0x11BC0u, 0x11BE04u}, {0x11BE1u, 0x11BE16u},
    {0x11BF0u, 0x11BF93u}, {0x11C00u, 0x11C084u}, {0x11C0Au, 0x11C2E4u}, {0x11C2Fu, 0x11C365u},
    {0x11C38u, 0x11C3F5u}, {0x11C40u, 0x11C404u}, {0x11C41u, 0x11C456u}, {0x11C50u, 0x11C6C3u},
    {0x11C70u, 0x11C716u}, {0x11C72u, 0x11C8F4u}, {0x11C92u, 0x11CA75u}, {0x11CA9u, 0x11CB65u},
    {0x11D00u, 0x11D064u}, {0x11D08u, 0x11D094u}, {0x11D0Bu, 0x11D304u}, {0x11D31u, 0x11D365u},
    {0x11D3Au, 0x11D3A5u}, {0x11D3Cu, 0x11D3D5u}, {0x11D3Fu, 0x11D455u}, {0x11D46u, 0x11D464u},
    {0x11D47u, 0x11D475u}, {0x11D50u, 0x11D593u}, {0x11D60u, 0x11D654u}, {0x11D67u, 0x11D684u},
    {0x11D6Au, 0x11D894u}, {0x11D8Au, 0x11D8E5u}, {0x11D90u, 0x11D915u}, {0x11D93u, 0x11D975u},
    {0x11D98u, 0x11D984u}, {0x11DA0u, 0x11DA93u}, {0x11EE0u, 0x11EF24u}, {0x11EF3u, 0x11EF65u},
    {0x11EF7u, 0x11EF86u}, {0x11F00u, 0x11F015u}, {0x11F02u, 0x11F024u}, {0x11F03u, 0x11F035u},
    {0x11F04u, 0x11F104u}, {0x11F12u, 0x11F334u}, {0x11F34u, 0x11F3A5u}, {0x11F3Eu, 0x11F425u},
    {0x11F43u, 0x11F4F6u}, {0x11F50u, 0x11F593u}, {0x11F5Au, 0x11F5A5u}, {0x11FB0u, 0x11FB04u},
    {0x11FC0u, 0x11FD43u}, {0x11FD5u, 0x11FF16u}, {0x11FFFu, 0x11FFF6u}, {0x12000u, 0x123994u},
    {0x12400u, 0x1246E3u}, {0x12470u, 0x124746u}, {0x12480u, 0x125434u}, {0x12F90u, 0x12FF04u},
    {0x12FF1u, 0x12FF26u}, {0x13000u, 0x1342F4u}, {0x13440u, 0x134405u}, {0x13441u, 0x134464u},
    {0x13447u, 0x134555u}, {0x13460u, 0x143FA4u}, {0x14400u, 0x146464u}, {0x16100u, 0x1611D4u},
    {0x1611Eu, 0x1612F5u}, {0x16130u, 0x161393u}, {0x16800u, 0x16A384u}, {0x16A40u, 0x16A5E4u},
    {0x16A60u, 0x16A693u}, {0x16A6Eu, 0x16A6F6u}, {0x16A70u, 0x16ABE4u}, {0x16AC0u, 0x16AC93u},
    {0x16AD0u, 0x16AED4u}, {0x16AF0u, 0x16AF45u}, {0x16AF5u, 0x16AF56u}, {0x16B00u, 0x16B2F4u},
    {0x16B30u, 0x16B365u}, {0x16B37u, 0x16B3F6u}, {0x16B40u, 0x16B434u}, {0x16B44u, 0x16B456u},
    {0x16B50u, 0x16B593u}, {0x16B5Bu, 0x16B613u}, {0x16B63u, 0x16B774u}, {0x16B7Du, 0x16B8F4u},
    {0x16D40u, 0x16D6C4u}, {0x16D6Du, 0x16D6F6u}, {0x16D70u, 0x16D793u}, {0x16E40u, 0x16E7F4u},
    {0x16E80u, 0x16E963u}, {0x16E97u, 0x16E9A6u}, {0x16F00u, 0x16F4A4u}, {0x16F4Fu, 0x16F4F5u},
    {0x16F50u, 0x16F504u}, {0x16F51u, 0x16F875u}, {0x16F8Fu, 0x16F925u}, {0x16F93u, 0x16F9F4u},
    {0x16FE0u, 0x16FE14u}, {0x16FE2u, 0x16FE26u}, {0x16FE3u, 0x16FE34u}, {0x16FE4u, 0x16FE45u},
    {0x16FF0u, 0x16FF15u}, {0x17000u, 0x187F74u}, {0x18800u, 0x18CD54u}, {0x18CFFu, 0x18D084u},
    {0x1AFF0u, 0x1AFF34u}, {0x1AFF5u, 0x1AFFB4u}, {0x1AFFDu, 0x1AFFE4u}, {0x1B000u, 0x1B1224u},
    {0x1B132u, 0x1B1324u}, {0x1B150u, 0x1B1524u}, {0x1B155u, 0x1B1554u}, {0x1B164u, 0x1B1674u},
    {0x1B170u, 0x1B2FB4u}, {0x1BC00u, 0x1BC6A4u}, {0x1BC70u, 0x1BC7C4u}, {0x1BC80u, 0x1BC884u},
    {0x1BC90u, 0x1BC994u}, {0x1BC9Cu, 0x1BC9C6u}, {0x1BC9Du, 0x1BC9E5u}, {0x1BC9Fu, 0x1BC9F6u},
    {0x1CC00u, 0x1CCEF6u}, {0x1CCF0u, 0x1CCF93u}, {0x1CD00u, 0x1CEB36u}, {0x1CF00u, 0x1CF2D5u},
    {0x1CF30u, 0x1CF465u}, {0x1CF50u, 0x1CFC36u}, {0x1D000u, 0x1D0F56u}, {0x1D100u, 0x1D1266u},
    {0x1D129u, 0x1D1646u}, {0x1D165u, 0x1D1695u}, {0x1D16Au, 0x1D16C6u}, {0x1D16Du, 0x1D1725u},
    {0x1D17Bu, 0x1D1825u}, {0x1D183u, 0x1D1846u}, {0x1D185u, 0x1D18B5u}, {0x1D18Cu, 0x1D1A96u},
    {0x1D1AAu, 0x1D1AD5u}, {0x1D1AEu, 0x1D1EA6u}, {0x1D200u, 0x1D2416u}, {0x1D242u, 0x1D2445u},
    {0x1D245u, 0x1D2456u}, {0x1D2C0u, 0x1D2D33u}, {0x1D2E0u, 0x1D2F33u}, {0x1D300u, 0x1D3566u},
    {0x1D360u, 0x1D3783u}, {0x1D400u, 0x1D4544u}, {0x1D456u, 0x1D49C4u}, {0x1D49Eu, 0x1D49F4u},
    {0x1D4A2u, 0x1D4A24u}, {0x1D4A5u, 0x1D4A64u}, {0x1D4A9u, 0x1D4AC4u}, {0x1D4AEu, 0x1D4B94u},
    {0x1D4BBu, 0x1D4BB4u}, {0x1D4BDu, 0x1D4C34u}, {0x1D4C5u, 0x1D5054u}, {0x1D507u, 0x1D50A4u},
    {0x1D50Du, 0x1D5144u}, {0x1D516u, 0x1D51C4u}, {0x1D51Eu, 0x1D5394u}, {0x1D53Bu, 0x1D53E4u},
    {0x1D540u, 0x1D5444u}, {0x1D546u, 0x1D5464u}, {0x1D54Au, 0x1D5504u}, {0x1D552u, 0x1D6A54u},
    {0x1D6A8u, 0x1D6C04u}, {0x1D6C1u, 0x1D6C16u}, {0x1D6C2u, 0x1D6DA4u}, {0x1D6DBu, 0x1D6DB6u},
    {0x1D6DCu, 0x1D6FA4u}, {0x1D6FBu, 0x1D6FB6u}, {0x1D6FCu, 0x1D7144u}, {0x1D715u, 0x1D7156u},
    {0x1D716u, 0x1D7344u}, {0x1D735u, 0x1D7356u}, {0x1D736u, 0x1D74E4u}, {0x1D74Fu, 0x1D74F6u},
    {0x1D750u, 0x1D76E4u}, {0x1D76Fu, 0x1D76F6u}, {0x1D770u, 0x1D7884u}, {0x1D789u, 0x1D7896u},
    {0x1D78Au, 0x1D7A84u}, {0x1D7A9u, 0x1D7A96u}, {0x1D7AAu, 0x1D7C24u}, {0x1D7C3u, 0x1D7C36u},
    {0x1D7C4u, 0x1D7CB4u}, {0x1D7CEu, 0x1D7FF3u}, {0x1D800u, 0x1D9FF6u}, {0x1DA00u, 0x1DA365u},
    {0x1DA37u, 0x1DA3A6u}, {0x1DA3Bu, 0x1DA6C5u}, {0x1DA6Du, 0x1DA746u}, {0x1DA75u, 0x1DA755u},
    {0x1DA76u, 0x1DA836u}, {0x1DA84u, 0x1DA845u}, {0x1DA85u, 0x1DA8B6u}, {0x1DA9Bu, 0x1DA9F5u},
    {0x1DAA1u, 0x1DAAF5u}, {0x1DF00u, 0x1DF1E4u}, {0x1DF25u, 0x1DF2A4u}, {0x1E000u, 0x1E0065u},
    {0x1E008u, 0x1E0185u}, {0x1E01Bu, 0x1E0215u}, {0x1E023u, 0x1E0245u}, {0x1E026u, 0x1E02A5u},
    {0x1E030u, 0x1E06D4u}, {0x1E08Fu, 0x1E08F5u}, {0x1E100u, 0x1E12C4u}, {0x1E130u, 0x1E1365u},
    {0x1E137u, 0x1E13D4u}, {0x1E140u, 0x1E1493u}, {0x1E14Eu, 0x1E14E4u}, {0x1E14Fu, 0x1E14F6u},
    {0x1E290u, 0x1E2AD4u}, {0x1E2AEu, 0x1E2AE5u}, {0x1E2C0u, 0x1E2EB4u}, {0x1E2ECu, 0x1E2EF5u},
    {0x1E2F0u, 0x1E2F93u}, {0x1E2FFu, 0x1E2FF6u}, {0x1E4D0u, 0x1E4EB4u}, {0x1E4ECu, 0x1E4EF5u},
    {0x1E4F0u, 0x1E4F93u}, {0x1E5D0u, 0x1E5ED4u}, {0x1E5EEu, 0x1E5EF5u}, {0x1E5F0u, 0x1E5F04u},
    {0x1E5F1u, 0x1E5FA3u}, {0x1E5FFu, 0x1E5FF6u}, {0x1E7E0u, 0x1E7E64u}, {0x1E7E8u, 0x1E7EB4u},
    {0x1E7EDu, 0x1E7EE4u}, {0x1E7F0u, 0x1E7FE4u}, {0x1E800u, 0x1E8C44u}, {0x1E8C7u, 0x1E8CF3u},
    {0x1E8D0u, 0x1E8D65u}, {0x1E900u, 0x1E9434u}, {0x1E944u, 0x1E94A5u}, {0x1E94Bu, 0x1E94B4u},
    {0x1E950u, 0x1E9593u}, {0x1E95Eu, 0x1E95F6u}, {0x1EC71u, 0x1ECAB3u}, {0x1ECACu, 0x1ECAC6u},
    {0x1ECADu, 0x1ECAF3u}, {0x1ECB0u, 0x1ECB06u}, {0x1ECB1u, 0x1ECB43u}, {0x1ED01u, 0x1ED2D3u},
    {0x1ED2Eu, 0x1ED2E6u}, {0x1ED2Fu, 0x1ED3D3u}, {0x1EE00u, 0x1EE034u}, {0x1EE05u, 0x1EE1F4u},
    {0x1EE21u, 0x1EE224u}, {0x1EE24u, 0x1EE244u}, {0x1EE27u, 0x1EE274u}, {0x1EE29u, 0x1EE324u},
    {0x1EE34u, 0x1EE374u}, {0x1EE39u, 0x1EE394u}, {0x1EE3Bu, 0x1EE3B4u}, {0x1EE42u, 0x1EE424u},
    {0x1EE47u, 0x1EE474u}, {0x1EE49u, 0x1EE494u}, {0x1EE4Bu, 0x1EE4B4u}, {0x1EE4Du, 0x1EE4F4u},
    {0x1EE51u, 0x1EE524u}, {0x1EE54u, 0x1EE544u}, {0x1EE57u, 0x1EE574u}, {0x1EE59u, 0x1EE594u},
    {0x1EE5Bu, 0x1EE5B4u}, {0x1EE5Du, 0x1EE5D4u}, {0x1EE5Fu, 0x1EE5F4u}, {0x1EE61u, 0x1EE624u},
    {0x1EE64u, 0x1EE644u}, {0x1EE67u, 0x1EE6A4u}, {0x1EE6Cu, 0x1EE724u}, {0x1EE74u, 0x1EE774u},
    {0x1EE79u, 0x1EE7C4u}, {0x1EE7Eu, 0x1EE7E4u}, {0x1EE80u, 0x1EE894u}, {0x1EE8Bu, 0x1EE9B4u},
    {0x1EEA1u, 0x1EEA34u}, {0x1EEA5u, 0x1EEA94u}, {0x1EEABu, 0x1EEBB4u}, {0x1EEF0u, 0x1EEF16u},
    {0x1F000u, 0x1F02B6u}, {0x1F030u, 0x1F0936u}, {0x1F0A0u, 0x1F0AE6u}, {0x1F0B1u, 0x1F0BF6u},
    {0x1F0C1u, 0x1F0CF6u}, {0x1F0D1u, 0x1F0F56u}, {0x1F100u, 0x1F10C3u}, {0x1F10Du, 0x1F1AD6u},
    {0x1F1E6u, 0x1F2026u}, {0x1F210u, 0x1F23B6u}, {0x1F240u, 0x1F2486u}, {0x1F250u, 0x1F2516u},
    {0x1F260u, 0x1F2656u}, {0x1F300u, 0x1F6D76u}, {0x1F6DCu, 0x1F6EC6u}, {0x1F6F0u, 0x1F6FC6u},
    {0x1F700u, 0x1F7766u}, {0x1F77Bu, 0x1F7D96u}, {0x1F7E0u, 0x1F7EB6u}, {0x1F7F0u, 0x1F7F06u},
    {0x1F800u, 0x1F80B6u}, {0x1F810u, 0x1F8476u}, {0x1F850u, 0x1F8596u}, {0x1F860u, 0x1F8876u},
    {0x1F890u, 0x1F8AD6u}, {0x1F8B0u, 0x1F8BB6u}, {0x1F8C0u, 0x1F8C16u}, {0x1F900u, 0x1FA536u},
    {0x1FA60u, 0x1FA6D6u}, {0x1FA70u, 0x1FA7C6u}, {0x1FA80u, 0x1FA896u}, {0x1FA8Fu, 0x1FAC66u},
    {0x1FACEu, 0x1FADC6u}, {0x1FADFu, 0x1FAE96u}, {0x1FAF0u, 0x1FAF86u}, {0x1FB00u, 0x1FB926u},
    {0x1FB94u, 0x1FBEF6u}, {0x1FBF0u, 0x1FBF93u}, {0x20000u, 0x2A6DF4u}, {0x2A700u, 0x2B7394u},
    {0x2B740u, 0x2B81D4u}, {0x2B820u, 0x2CEA14u}, {0x2CEB0u, 0x2EBE04u}, {0x2EBF0u, 0x2EE5D4u},
    {0x2F800u, 0x2FA1D4u}, {0x30000u, 0x3134A4u}, {0x31350u, 0x323AF4u}, {0xE0100u, 0xE01EF5u}
};

constexpr size_t kNumDsvUniRuns = sizeof(kDsvUniRuns) / sizeof(kDsvUniRuns[0]);

inline uint8_t classify_cp(uint32_t cp) {
    if (cp < 0x80u) {
        if (cp == '\r' || cp == '\n') return 1;
        if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f') return 2;
        if (cp >= '0' && cp <= '9') return 3;
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 4;
        if ((cp >= 0x21u && cp <= 0x2Fu) || (cp >= 0x3Au && cp <= 0x40u) ||
            (cp >= 0x5Bu && cp <= 0x60u) || (cp >= 0x7Bu && cp <= 0x7Eu)) {
            return 6; // ASCII \p{P} | \p{S}
        }
        return 0;
    }
    size_t lo = 0;
    size_t hi = kNumDsvUniRuns;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        const uint32_t r_hi = kDsvUniRuns[mid].hi_cls >> 4;
        if (r_hi < cp) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < kNumDsvUniRuns && cp >= kDsvUniRuns[lo].lo && cp <= (kDsvUniRuns[lo].hi_cls >> 4)) {
        return static_cast<uint8_t>(kDsvUniRuns[lo].hi_cls & 0xFu);
    }
    return 0;
}

inline void decode_utf8_cp(const uint8_t* s, size_t len, size_t pos,
                           uint32_t& cp, size_t& clen) {
    uint8_t b0 = s[pos];
    if (b0 < 0x80u) { cp = b0; clen = 1; return; }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < len && (s[pos + 1] & 0xC0u) == 0x80u) {
        uint32_t v = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                     static_cast<uint32_t>(s[pos + 1] & 0x3Fu);
        if (v >= 0x80u) { cp = v; clen = 2; return; }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < len &&
               (s[pos + 1] & 0xC0u) == 0x80u && (s[pos + 2] & 0xC0u) == 0x80u) {
        uint32_t v = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                     (static_cast<uint32_t>(s[pos + 1] & 0x3Fu) << 6) |
                     static_cast<uint32_t>(s[pos + 2] & 0x3Fu);
        if (v >= 0x800u && (v < 0xD800u || v > 0xDFFFu)) { cp = v; clen = 3; return; }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < len &&
               (s[pos + 1] & 0xC0u) == 0x80u && (s[pos + 2] & 0xC0u) == 0x80u &&
               (s[pos + 3] & 0xC0u) == 0x80u) {
        uint32_t v = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                     (static_cast<uint32_t>(s[pos + 1] & 0x3Fu) << 12) |
                     (static_cast<uint32_t>(s[pos + 2] & 0x3Fu) << 6) |
                     static_cast<uint32_t>(s[pos + 3] & 0x3Fu);
        if (v >= 0x10000u && v <= 0x10FFFFu) { cp = v; clen = 4; return; }
    }
    cp = 0xFFFDu;
    clen = 1;
}

inline bool is_ascii_letter(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

inline bool is_ascii_32_punct(uint32_t cp) {
    return (cp >= 0x21u && cp <= 0x2Fu) || (cp >= 0x3Au && cp <= 0x40u) ||
           (cp >= 0x5Bu && cp <= 0x60u) || (cp >= 0x7Bu && cp <= 0x7Eu);
}

inline bool is_cjk_kana(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FA5u) ||
           (cp >= 0x3040u && cp <= 0x309Fu) ||
           (cp >= 0x30A0u && cp <= 0x30FFu);
}

// ============================================================================
// GPT-2 ByteLevel Unicode <-> Raw Byte Table
// ============================================================================
struct ByteLevelCodec {
    std::array<uint16_t, 256> b2u{};
    std::array<int16_t, 512>  u2b{};

    ByteLevelCodec() {
        u2b.fill(-1);
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            uint16_t cp = direct ? static_cast<uint16_t>(b) : static_cast<uint16_t>(256 + extra++);
            b2u[static_cast<size_t>(b)] = cp;
            u2b[cp] = static_cast<int16_t>(b);
        }
    }

    // Decodes GPT-2 ByteLevel UTF-8 token string into raw bytes.
    // Returns false if any codepoint is outside the 256-entry ByteLevel alphabet (e.g. literal special token).
    bool decode_token(std::string_view utf8, std::vector<uint8_t>& out) const {
        out.clear();
        const auto* s = reinterpret_cast<const uint8_t*>(utf8.data());
        const size_t n = utf8.size();
        size_t pos = 0;
        while (pos < n) {
            uint32_t cp = 0;
            size_t cl = 0;
            decode_utf8_cp(s, n, pos, cp, cl);
            if (cp >= 512u || u2b[cp] < 0) return false;
            out.push_back(static_cast<uint8_t>(u2b[cp]));
            pos += cl;
        }
        return true;
    }

    std::string encode_single_byte(uint8_t b) const {
        uint16_t cp = b2u[b];
        std::string out;
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        return out;
    }
};

const ByteLevelCodec& byte_level_codec() {
    static const ByteLevelCodec kCodec;
    return kCodec;
}

inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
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
// Zero-DOM Streaming JSON Reader for HuggingFace tokenizer.json (~6-20 MB)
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
        if (i < n && s[i] == '.') { ++i; while (i < n && s[i] >= '0' && s[i] <= '9') ++i; }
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
            if (c == '\\') { if (i >= n) return false; ++i; }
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
                if (!skip_string() || !consume(':') || !skip_value(depth + 1)) return false;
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
        if (c == 't' && i + 4 <= n && std::memcmp(s + i, "true", 4) == 0) { i += 4; return true; }
        if (c == 'f' && i + 5 <= n && std::memcmp(s + i, "false", 5) == 0) { i += 5; return true; }
        if (c == 'n' && i + 4 <= n && std::memcmp(s + i, "null", 4) == 0) { i += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            int64_t dummy = 0;
            return parse_int64(dummy);
        }
        return false;
    }
};

// ============================================================================
// DeepSeek-V4.1 Stage-3 Split Matcher (exact match to tokenizer.json R3)
//   [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
//   | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//   |  ?[\p{P}\p{S}]+[\r\n]*
//   | \s*[\r\n]+
//   | \s+(?!\S)
//   | \s+
// Returns end offset > pos if matched at pos, else 0.
// ============================================================================
size_t match_dsv41_r3_at(const uint8_t* s, size_t len, size_t pos) {
    uint32_t cp0 = 0;
    size_t len0 = 0;
    decode_utf8_cp(s, len, pos, cp0, len0);
    const uint8_t c0 = classify_cp(cp0);

    // Branch 1: [ASCII_32_PUNCT][A-Za-z]+
    if (is_ascii_32_punct(cp0) && pos + len0 < len && is_ascii_letter(s[pos + len0])) {
        size_t p = pos + len0 + 1;
        while (p < len && is_ascii_letter(s[p])) ++p;
        return p;
    }

    // Branch 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    if (c0 == 4 || c0 == 5) {
        size_t p = pos + len0;
        while (p < len) {
            uint32_t cp = 0; size_t cl = 0;
            decode_utf8_cp(s, len, p, cp, cl);
            uint8_t cc = classify_cp(cp);
            if (cc != 4 && cc != 5) break;
            p += cl;
        }
        return p;
    }
    if (c0 != 1 && c0 != 4 && c0 != 6 && pos + len0 < len) {
        uint32_t cp1 = 0; size_t len1 = 0;
        decode_utf8_cp(s, len, pos + len0, cp1, len1);
        uint8_t c1 = classify_cp(cp1);
        if (c1 == 4 || c1 == 5) {
            size_t p = pos + len0 + len1;
            while (p < len) {
                uint32_t cp = 0; size_t cl = 0;
                decode_utf8_cp(s, len, p, cp, cl);
                uint8_t cc = classify_cp(cp);
                if (cc != 4 && cc != 5) break;
                p += cl;
            }
            return p;
        }
    }

    // Branch 3:  ?[\p{P}\p{S}]+[\r\n]*
    size_t p3 = pos;
    bool m3 = false;
    if (cp0 == ' ' && pos + len0 < len) {
        uint32_t cp1 = 0; size_t len1 = 0;
        decode_utf8_cp(s, len, pos + len0, cp1, len1);
        if (classify_cp(cp1) == 6) {
            p3 = pos + len0 + len1;
            m3 = true;
        }
    } else if (c0 == 6) {
        p3 = pos + len0;
        m3 = true;
    }
    if (m3) {
        while (p3 < len) {
            uint32_t cp = 0; size_t cl = 0;
            decode_utf8_cp(s, len, p3, cp, cl);
            if (classify_cp(cp) != 6) break;
            p3 += cl;
        }
        while (p3 < len && (s[p3] == '\r' || s[p3] == '\n')) ++p3;
        return p3;
    }

    // Branches 4, 5, 6: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (c0 == 1 || c0 == 2) {
        size_t ws_end = pos;
        size_t last_nl_end = 0;
        size_t last_ws_start = pos;
        size_t ws_count = 0;
        while (ws_end < len) {
            uint32_t cp = 0; size_t cl = 0;
            decode_utf8_cp(s, len, ws_end, cp, cl);
            uint8_t cw = classify_cp(cp);
            if (cw != 1 && cw != 2) break;
            last_ws_start = ws_end;
            ws_end += cl;
            ++ws_count;
            if (cw == 1) last_nl_end = ws_end;
        }
        if (last_nl_end > pos) return last_nl_end;
        if (ws_end == len) return ws_end;
        if (ws_count > 1) return last_ws_start;
        return ws_end;
    }

    return 0;
}

template <typename EmitFn>
void split_dsv41_r3(const uint8_t* s, size_t len, EmitFn&& emit) {
    size_t pos = 0;
    size_t gap_start = 0;
    while (pos < len) {
        size_t end = match_dsv41_r3_at(s, len, pos);
        if (end > pos) {
            if (pos > gap_start) emit(s + gap_start, pos - gap_start);
            emit(s + pos, end - pos);
            pos = end;
            gap_start = pos;
        } else {
            uint32_t cp = 0; size_t cl = 0;
            decode_utf8_cp(s, len, pos, cp, cl);
            pos += cl;
        }
    }
    if (gap_start < len) emit(s + gap_start, len - gap_start);
}

template <typename EmitFn>
void split_dsv41_r2_then_r3(const uint8_t* s, size_t len, EmitFn&& emit) {
    // Stage 2: Split(Regex("[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"), Isolated)
    size_t pos = 0;
    size_t gap_start = 0;
    while (pos < len) {
        uint32_t cp = 0; size_t cl = 0;
        decode_utf8_cp(s, len, pos, cp, cl);
        if (is_cjk_kana(cp)) {
            if (pos > gap_start) split_dsv41_r3(s + gap_start, pos - gap_start, emit);
            size_t run_end = pos + cl;
            while (run_end < len) {
                uint32_t cp2 = 0; size_t cl2 = 0;
                decode_utf8_cp(s, len, run_end, cp2, cl2);
                if (!is_cjk_kana(cp2)) break;
                run_end += cl2;
            }
            split_dsv41_r3(s + pos, run_end - pos, emit);
            pos = run_end;
            gap_start = pos;
        } else {
            pos += cl;
        }
    }
    if (gap_start < len) split_dsv41_r3(s + gap_start, len - gap_start, emit);
}

template <typename EmitFn>
void pretokenize_dsv41(const uint8_t* s, size_t len, EmitFn&& emit) {
    // Stage 1: Split(Regex("\\p{N}{1,3}"), Isolated)
    size_t pos = 0;
    size_t gap_start = 0;
    while (pos < len) {
        uint32_t cp = 0; size_t cl = 0;
        decode_utf8_cp(s, len, pos, cp, cl);
        if (classify_cp(cp) == 3) {
            if (pos > gap_start) split_dsv41_r2_then_r3(s + gap_start, pos - gap_start, emit);
            size_t run_end = pos + cl;
            int cnt = 1;
            while (cnt < 3 && run_end < len) {
                uint32_t cp2 = 0; size_t cl2 = 0;
                decode_utf8_cp(s, len, run_end, cp2, cl2);
                if (classify_cp(cp2) != 3) break;
                run_end += cl2;
                ++cnt;
            }
            split_dsv41_r2_then_r3(s + pos, run_end - pos, emit);
            pos = run_end;
            gap_start = pos;
        } else {
            pos += cl;
        }
    }
    if (gap_start < len) split_dsv41_r2_then_r3(s + gap_start, len - gap_start, emit);
}

} // namespace

// ============================================================================
// HfBpeTokenizer Implementation
// ============================================================================

void HfBpeTokenizer::clear() {
    loaded_ = false;
    use_dsv41_pretok_ = true;
    vocab_size_ = 0;
    num_base_tokens_ = 0;
    byte_pool_.clear();
    id_spans_.clear();
    is_special_.clear();
    byte_to_id_.fill(-1);
    merge_ht_.clear();
    merge_mask_ = 0;
    added_list_.clear();
    added_map_.clear();
    for (auto& b : added_buckets_) b.clear();
    bos_id_ = kDsv41DefaultBosId;
    eos_id_ = kDsv41DefaultEosId;
    pad_id_ = kDsv41DefaultPadId;
    think_start_id_ = -1;
    think_end_id_ = -1;
    image_token_id_ = kDsv41DefaultImageTokId;
}

void HfBpeTokenizer::set_token_bytes(int32_t id, const uint8_t* data, size_t len, bool is_special_flag) {
    if (id < 0 || id > 10000000) return;
    const size_t uid = static_cast<size_t>(id);
    if (uid >= id_spans_.size()) {
        id_spans_.resize(uid + 1);
        is_special_.resize(uid + 1, 0);
    }
    const uint32_t off = static_cast<uint32_t>(byte_pool_.size());
    if (len > 0) byte_pool_.insert(byte_pool_.end(), data, data + len);
    id_spans_[uid] = Span{off, static_cast<uint32_t>(len)};
    is_special_[uid] = is_special_flag ? 1u : 0u;
    if (id + 1 > vocab_size_) vocab_size_ = id + 1;
}

bool HfBpeTokenizer::load(const std::string& model_dir_or_file) {
    std::string path = model_dir_or_file;
    if (is_directory_path(path)) {
        if (!path.empty() && path.back() != '/' && path.back() != '\\') path.push_back('/');
        path += "tokenizer.json";
    }
    std::string raw;
    if (!read_file_to_string(path, raw)) {
        std::fprintf(stderr, "[hf_bpe] ERROR: cannot read %s\n", path.c_str());
        return false;
    }
    return load_from_memory(raw);
}

bool HfBpeTokenizer::load_from_memory(std::string_view tokenizer_json_content) {
    clear();

    StreamJson js{tokenizer_json_content.data(), tokenizer_json_content.size(), 0};
    if (!js.consume('{')) {
        std::fprintf(stderr, "[hf_bpe] ERROR: invalid JSON object\n");
        return false;
    }

    struct RawAdded {
        int32_t id = -1;
        std::string content;
        bool special = false;
    };
    std::vector<RawAdded> raw_added;
    raw_added.reserve(2048);

    std::unordered_map<std::string, int32_t> raw_vocab_str_to_id;
    raw_vocab_str_to_id.reserve(131072);

    std::vector<std::pair<std::string, std::string>> raw_merges;
    raw_merges.reserve(131072);

    byte_pool_.reserve(2 * 1024 * 1024);
    const auto& codec = byte_level_codec();
    std::vector<uint8_t> dec_buf;
    dec_buf.reserve(64);

    std::string key, skey, mkey, tok_str, mstr;

    js.skip_ws();
    if (js.i < js.n && js.s[js.i] != '}') {
        while (true) {
            if (!js.parse_string(key) || !js.consume(':')) return false;
            if (key == "added_tokens") {
                if (!js.consume('[')) return false;
                js.skip_ws();
                if (js.i < js.n && js.s[js.i] != ']') {
                    while (true) {
                        if (!js.consume('{')) return false;
                        RawAdded ra;
                        js.skip_ws();
                        if (js.i < js.n && js.s[js.i] != '}') {
                            while (true) {
                                if (!js.parse_string(skey) || !js.consume(':')) return false;
                                if (skey == "id") {
                                    int64_t v = 0; if (!js.parse_int64(v) || v < 0 || v > 10000000) return false;
                                    ra.id = static_cast<int32_t>(v);
                                } else if (skey == "content") {
                                    if (!js.parse_string(ra.content)) return false;
                                } else if (skey == "special") {
                                    if (!js.parse_bool(ra.special)) return false;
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
                        if (ra.id >= 0 && !ra.content.empty()) raw_added.push_back(std::move(ra));
                        js.skip_ws();
                        if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                        if (js.i < js.n && js.s[js.i] == ']') { ++js.i; break; }
                        return false;
                    }
                } else {
                    if (!js.consume(']')) return false;
                }
            } else if (key == "model") {
                if (!js.consume('{')) return false;
                js.skip_ws();
                if (js.i < js.n && js.s[js.i] != '}') {
                    while (true) {
                        if (!js.parse_string(mkey) || !js.consume(':')) return false;
                        if (mkey == "vocab") {
                            if (!js.consume('{')) return false;
                            js.skip_ws();
                            if (js.i < js.n && js.s[js.i] != '}') {
                                while (true) {
                                    int64_t tid = -1;
                                    if (!js.parse_string(tok_str) || !js.consume(':') || !js.parse_int64(tid)) return false;
                                    if (tid < 0 || tid > 10000000) return false;
                                    {
                                        raw_vocab_str_to_id.emplace(tok_str, static_cast<int32_t>(tid));
                                        if (codec.decode_token(tok_str, dec_buf)) {
                                            set_token_bytes(static_cast<int32_t>(tid), dec_buf.data(), dec_buf.size(), false);
                                        } else {
                                            set_token_bytes(static_cast<int32_t>(tid),
                                                            reinterpret_cast<const uint8_t*>(tok_str.data()),
                                                            tok_str.size(), false);
                                        }
                                        ++num_base_tokens_;
                                    }
                                    js.skip_ws();
                                    if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
                                    if (js.i < js.n && js.s[js.i] == '}') { ++js.i; break; }
                                    return false;
                                }
                            } else {
                                if (!js.consume('}')) return false;
                            }
                        } else if (mkey == "merges") {
                            if (!js.consume('[')) return false;
                            js.skip_ws();
                            if (js.i < js.n && js.s[js.i] != ']') {
                                while (true) {
                                    js.skip_ws();
                                    if (js.i < js.n && js.s[js.i] == '"') {
                                        if (!js.parse_string(mstr)) return false;
                                        size_t sp = mstr.find(' ');
                                        if (sp != std::string::npos) {
                                            raw_merges.emplace_back(mstr.substr(0, sp), mstr.substr(sp + 1));
                                        }
                                    } else if (js.i < js.n && js.s[js.i] == '[') {
                                        // Newer HF tokenizers also allow ["a", "b"] array pairs
                                        ++js.i;
                                        std::string a, b;
                                        if (!js.parse_string(a) || !js.consume(',') ||
                                            !js.parse_string(b) || !js.consume(']')) return false;
                                        raw_merges.emplace_back(std::move(a), std::move(b));
                                    } else {
                                        return false;
                                    }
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
                if (!js.skip_value()) return false;
            }
            js.skip_ws();
            if (js.i < js.n && js.s[js.i] == ',') { ++js.i; continue; }
            if (js.i < js.n && js.s[js.i] == '}') { ++js.i; break; }
            return false;
        }
    }

    if (num_base_tokens_ == 0) {
        std::fprintf(stderr, "[hf_bpe] ERROR: empty vocab in tokenizer.json\n");
        clear();
        return false;
    }

    // Build single-byte -> token_id table
    for (int b = 0; b < 256; ++b) {
        std::string s = codec.encode_single_byte(static_cast<uint8_t>(b));
        auto it = raw_vocab_str_to_id.find(s);
        if (it != raw_vocab_str_to_id.end()) {
            byte_to_id_[static_cast<size_t>(b)] = it->second;
        }
    }

    // Build open-addressing hash table for BPE merges: (left_id, right_id) -> (rank, merged_id)
    size_t ht_cap = 64;
    while (ht_cap < raw_merges.size() * 2 + 32) ht_cap <<= 1;
    merge_ht_.assign(ht_cap, MergeSlot{});
    merge_mask_ = static_cast<uint32_t>(ht_cap - 1);

    std::string combined;
    combined.reserve(64);
    for (size_t r = 0; r < raw_merges.size(); ++r) {
        auto it_a = raw_vocab_str_to_id.find(raw_merges[r].first);
        auto it_b = raw_vocab_str_to_id.find(raw_merges[r].second);
        if (it_a == raw_vocab_str_to_id.end() || it_b == raw_vocab_str_to_id.end()) continue;
        combined.assign(raw_merges[r].first);
        combined.append(raw_merges[r].second);
        auto it_m = raw_vocab_str_to_id.find(combined);
        if (it_m == raw_vocab_str_to_id.end()) continue;

        const uint64_t mkey64 = (static_cast<uint64_t>(static_cast<uint32_t>(it_a->second)) << 32) |
                                 static_cast<uint32_t>(it_b->second);
        uint32_t slot = static_cast<uint32_t>(hash_u64(mkey64)) & merge_mask_;
        while (merge_ht_[slot].key != 0xFFFFFFFFFFFFFFFFULL) {
            if (merge_ht_[slot].key == mkey64) break;
            slot = (slot + 1u) & merge_mask_;
        }
        if (merge_ht_[slot].key == 0xFFFFFFFFFFFFFFFFULL) {
            merge_ht_[slot] = MergeSlot{mkey64, static_cast<uint32_t>(r), it_m->second};
        }
    }

    // Register added_tokens (literal UTF-8 bytes, preserving `special` flag for decode skip policy)
    for (const auto& ra : raw_added) {
        set_token_bytes(ra.id,
                        reinterpret_cast<const uint8_t*>(ra.content.data()),
                        ra.content.size(),
                        ra.special);
        added_map_[ra.content] = ra.id;

        if (ra.content == "<｜begin▁of▁sentence｜>" || ra.content == "<s>") bos_id_ = ra.id;
        else if (ra.content == "<｜end▁of▁sentence｜>" || ra.content == "</s>") eos_id_ = ra.id;
        else if (ra.content == "<｜▁pad▁｜>") pad_id_ = ra.id;
        else if (ra.content == "<think>") think_start_id_ = ra.id;
        else if (ra.content == "</think>") think_end_id_ = ra.id;
        else if (ra.content == "<｜deepseek_image｜>") image_token_id_ = ra.id;
    }

    added_list_.reserve(added_map_.size());
    for (const auto& kv : added_map_) {
        added_list_.emplace_back(kv.first, kv.second);
    }
    std::sort(added_list_.begin(), added_list_.end(),
              [](const auto& a, const auto& b) {
                  if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                  return a.second < b.second;
              });
    for (size_t idx = 0; idx < added_list_.size(); ++idx) {
        if (!added_list_[idx].first.empty()) {
            added_buckets_[static_cast<uint8_t>(added_list_[idx].first[0])].push_back(idx);
        }
    }

    loaded_ = true;
    return true;
}

bool HfBpeTokenizer::lookup_merge(int32_t left_id, int32_t right_id,
                                  uint32_t& out_rank, int32_t& out_merged) const {
    if (merge_ht_.empty() || left_id < 0 || right_id < 0) return false;
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(left_id)) << 32) |
                          static_cast<uint32_t>(right_id);
    uint32_t slot = static_cast<uint32_t>(hash_u64(key)) & merge_mask_;
    while (true) {
        const auto& e = merge_ht_[slot];
        if (e.key == 0xFFFFFFFFFFFFFFFFULL) return false;
        if (e.key == key) {
            out_rank = e.rank;
            out_merged = e.merged_id;
            return true;
        }
        slot = (slot + 1u) & merge_mask_;
    }
}

void HfBpeTokenizer::bpe_encode_piece(const uint8_t* data, size_t len,
                                      std::vector<int32_t>& out) const {
    if (len == 0) return;
    if (len == 1) {
        int32_t id = byte_to_id_[data[0]];
        if (id >= 0) out.push_back(id);
        return;
    }

    constexpr uint32_t kInf = std::numeric_limits<uint32_t>::max();

    // Small-piece stack path (len <= 64, zero heap allocations)
    if (len <= 64) {
        int32_t  sym[64];
        uint32_t rnk[64];
        int32_t  mrg[64];
        size_t m = len;
        for (size_t i = 0; i < len; ++i) {
            sym[i] = byte_to_id_[data[i]];
            rnk[i] = kInf;
            mrg[i] = -1;
        }
        auto eval = [&](size_t i) {
            if (i + 1 >= m) { rnk[i] = kInf; return; }
            uint32_t r = kInf;
            int32_t mid = -1;
            if (lookup_merge(sym[i], sym[i + 1], r, mid)) {
                rnk[i] = r;
                mrg[i] = mid;
            } else {
                rnk[i] = kInf;
                mrg[i] = -1;
            }
        };
        for (size_t i = 0; i + 1 < m; ++i) eval(i);

        while (m > 1) {
            uint32_t best_r = kInf;
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < m; ++i) {
                if (rnk[i] < best_r) { best_r = rnk[i]; best_i = i; }
            }
            if (best_r == kInf) break;
            sym[best_i] = mrg[best_i];
            for (size_t j = best_i + 1; j + 1 < m; ++j) {
                sym[j] = sym[j + 1];
                rnk[j] = rnk[j + 1];
                mrg[j] = mrg[j + 1];
            }
            --m;
            eval(best_i);
            if (best_i > 0) eval(best_i - 1);
        }
        for (size_t i = 0; i < m; ++i) {
            if (sym[i] >= 0) out.push_back(sym[i]);
        }
        return;
    }

    // Large-piece O(L log L) doubly-linked-list + min-heap BPE
    std::vector<int32_t>  sym(len);
    std::vector<int32_t>  prev_node(len);
    std::vector<int32_t>  next_node(len);
    std::vector<uint8_t>  alive(len, 1);
    std::vector<uint32_t> cur_rank(len, kInf);
    std::vector<int32_t>  cur_merged(len, -1);

    for (size_t i = 0; i < len; ++i) {
        sym[i] = byte_to_id_[data[i]];
        prev_node[i] = static_cast<int32_t>(i) - 1;
        next_node[i] = (i + 1 < len) ? static_cast<int32_t>(i + 1) : -1;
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
        if (b < 0 || !alive[static_cast<size_t>(b)]) {
            cur_rank[static_cast<size_t>(a)] = kInf;
            return;
        }
        uint32_t r = kInf;
        int32_t mid = -1;
        if (lookup_merge(sym[static_cast<size_t>(a)], sym[static_cast<size_t>(b)], r, mid)) {
            cur_rank[static_cast<size_t>(a)] = r;
            cur_merged[static_cast<size_t>(a)] = mid;
            pq.push(HeapItem{r, static_cast<uint32_t>(a)});
        } else {
            cur_rank[static_cast<size_t>(a)] = kInf;
        }
    };

    for (size_t i = 0; i + 1 < len; ++i) eval_and_push(static_cast<int32_t>(i));

    while (!pq.empty()) {
        HeapItem top = pq.top();
        pq.pop();
        const int32_t a = static_cast<int32_t>(top.node);
        if (!alive[static_cast<size_t>(a)] || cur_rank[static_cast<size_t>(a)] != top.rank) continue;
        const int32_t b = next_node[static_cast<size_t>(a)];
        if (b < 0 || !alive[static_cast<size_t>(b)]) continue;
        const int32_t c = next_node[static_cast<size_t>(b)];

        sym[static_cast<size_t>(a)] = cur_merged[static_cast<size_t>(a)];
        alive[static_cast<size_t>(b)] = 0;
        next_node[static_cast<size_t>(a)] = c;
        if (c >= 0) prev_node[static_cast<size_t>(c)] = a;

        eval_and_push(a);
        eval_and_push(prev_node[static_cast<size_t>(a)]);
    }

    for (int32_t a = 0; a >= 0; a = next_node[static_cast<size_t>(a)]) {
        if (sym[static_cast<size_t>(a)] >= 0) out.push_back(sym[static_cast<size_t>(a)]);
    }
}

void HfBpeTokenizer::encode_plain_segment(std::string_view seg, std::vector<int32_t>& out) const {
    if (seg.empty()) return;
    const auto* s = reinterpret_cast<const uint8_t*>(seg.data());
    pretokenize_dsv41(s, seg.size(), [&](const uint8_t* piece, size_t plen) {
        bpe_encode_piece(piece, plen, out);
    });
}

std::vector<int32_t> HfBpeTokenizer::encode(std::string_view text,
                                            bool add_bos,
                                            bool add_eos,
                                            bool allow_special) const {
    std::vector<int32_t> ids;
    if (!loaded_) return ids;
    ids.reserve(text.size() / 3 + 8);
    if (add_bos && bos_id_ >= 0) ids.push_back(bos_id_);

    if (!text.empty()) {
        if (!allow_special || added_list_.empty()) {
            encode_plain_segment(text, ids);
        } else {
            size_t plain_start = 0;
            size_t i = 0;
            const size_t n = text.size();
            while (i < n) {
                const auto& bucket = added_buckets_[static_cast<uint8_t>(text[i])];
                bool matched = false;
                for (size_t idx : bucket) {
                    const std::string& tok = added_list_[idx].first;
                    const size_t tlen = tok.size();
                    if (i + tlen <= n && std::memcmp(text.data() + i, tok.data(), tlen) == 0) {
                        if (i > plain_start) {
                            encode_plain_segment(text.substr(plain_start, i - plain_start), ids);
                        }
                        ids.push_back(added_list_[idx].second);
                        i += tlen;
                        plain_start = i;
                        matched = true;
                        break;
                    }
                }
                if (!matched) ++i;
            }
            if (plain_start < n) {
                encode_plain_segment(text.substr(plain_start), ids);
            }
        }
    }

    if (add_eos && eos_id_ >= 0) ids.push_back(eos_id_);
    return ids;
}

std::string HfBpeTokenizer::decode_token_bytes(int32_t id, bool skip_special_tokens) const {
    if (id < 0 || static_cast<size_t>(id) >= id_spans_.size()) return {};
    if (skip_special_tokens && is_special_[static_cast<size_t>(id)]) return {};
    const Span& sp = id_spans_[static_cast<size_t>(id)];
    if (!sp.valid() || sp.len == 0) return {};
    return std::string(reinterpret_cast<const char*>(byte_pool_.data() + sp.off), sp.len);
}

std::string HfBpeTokenizer::decode(const std::vector<int32_t>& ids,
                                   bool skip_special_tokens) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= id_spans_.size()) continue;
        if (skip_special_tokens && is_special_[static_cast<size_t>(id)]) continue;
        const Span& sp = id_spans_[static_cast<size_t>(id)];
        if (!sp.valid() || sp.len == 0) continue;
        out.append(reinterpret_cast<const char*>(byte_pool_.data() + sp.off), sp.len);
    }
    return out;
}

int32_t HfBpeTokenizer::special_token_id(std::string_view tok) const {
    auto it = added_map_.find(std::string(tok));
    return (it == added_map_.end()) ? -1 : it->second;
}

bool HfBpeTokenizer::is_special_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= is_special_.size()) return false;
    return is_special_[static_cast<size_t>(id)] != 0;
}

std::vector<int32_t> HfBpeTokenizer::stop_token_ids() const {
    std::vector<int32_t> stops;
    if (eos_id_ >= 0) stops.push_back(eos_id_);
    int32_t eot = special_token_id("<|EOT|>");
    if (eot >= 0 && eot != eos_id_) stops.push_back(eot);
    return stops;
}

} // namespace sybila
