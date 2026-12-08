// Golden-vector generator: encodes fixed test vectors with the reference C
// Wirehair library and writes binary fixtures consumed by tests/golden.rs.
//
// Build (see .github/workflows/ci.yml):
//   g++ -O2 -I<wirehair>/include tests/cross/gen_golden.cpp \
//       <wirehair>/build/libwirehair.a -o gen_golden
//   ./gen_golden <output_dir>
//
// Fixture format (all integers little-endian):
//   u32 magic 'GOLD' (0x474f4c44)
//   u32 codec      (1=WH1, 2=V2 certified, 3=V2 small profile, 4=K6)
//   u64 message_bytes
//   u32 block_bytes
//   u32 profile_bytes
//   u8  profile[profile_bytes]
//   u32 nblocks
//   per block: u32 id, u32 len, u8 payload[len]
//   u8  expected_message[message_bytes]

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "wirehair/wirehair.h"
#include "wirehair/wirehair_k6.h"

namespace {

constexpr uint32_t kMagic = 0x474f4c44;  // 'GOLD'

struct Fixture {
    uint32_t codec;
    std::vector<uint8_t> message;
    uint32_t block_bytes;
    std::vector<uint8_t> profile;
    struct Block { uint32_t id; std::vector<uint8_t> data; };
    std::vector<Block> blocks;
};

void put32(std::vector<uint8_t>& v, uint32_t x) {
    for (int i = 0; i < 4; ++i) v.push_back((uint8_t)(x >> (8 * i)));
}
void put64(std::vector<uint8_t>& v, uint64_t x) {
    for (int i = 0; i < 8; ++i) v.push_back((uint8_t)(x >> (8 * i)));
}

std::vector<uint8_t> make_message(size_t len, uint8_t seed) {
    std::vector<uint8_t> m(len);
    for (size_t i = 0; i < len; ++i) {
        m[i] = (uint8_t)(seed + (uint8_t)(i * 31u));
    }
    return m;
}

void emit(const std::string& path, const Fixture& f) {
    std::vector<uint8_t> out;
    put32(out, kMagic);
    put32(out, f.codec);
    put64(out, f.message.size());
    put32(out, f.block_bytes);
    put32(out, (uint32_t)f.profile.size());
    out.insert(out.end(), f.profile.begin(), f.profile.end());
    put32(out, (uint32_t)f.blocks.size());
    for (const auto& b : f.blocks) {
        put32(out, b.id);
        put32(out, (uint32_t)b.data.size());
        out.insert(out.end(), b.data.begin(), b.data.end());
    }
    out.insert(out.end(), f.message.begin(), f.message.end());

    std::string full = path;
    FILE* fp = fopen(full.c_str(), "wb");
    if (!fp) { perror("fopen"); exit(1); }
    if (fwrite(out.data(), 1, out.size(), fp) != out.size()) { perror("fwrite"); exit(1); }
    fclose(fp);
    fprintf(stderr, "wrote %s (%zu bytes)\n", full.c_str(), out.size());
}

Fixture gen_wh1(uint64_t message_bytes, uint32_t block_bytes, uint32_t count) {
    Fixture f;
    f.codec = 1;
    f.message = make_message((size_t)message_bytes, 7);
    f.block_bytes = block_bytes;

    WirehairCodec enc = wirehair_encoder_create(nullptr, f.message.data(),
        message_bytes, block_bytes);
    if (!enc) { fprintf(stderr, "wh1 encoder_create failed\n"); exit(1); }
    WirehairCodec dec = wirehair_decoder_create(nullptr, message_bytes, block_bytes);
    if (!dec) { fprintf(stderr, "wh1 decoder_create failed\n"); exit(1); }

    std::vector<uint8_t> buf(block_bytes);
    for (uint32_t id = 0; id < count; ++id) {
        uint32_t written = 0;
        WirehairResult r = wirehair_encode(enc, id, buf.data(), block_bytes, &written);
        if (r != Wirehair_Success) { fprintf(stderr, "wh1 encode id=%u -> %d\n", id, r); exit(1); }
        r = wirehair_decode(dec, id, buf.data(), written);
        if (r != Wirehair_Success && r != Wirehair_NeedMore) {
            fprintf(stderr, "wh1 decode id=%u -> %d\n", id, r); exit(1);
        }
        f.blocks.push_back({id, std::vector<uint8_t>(buf.begin(), buf.begin() + written)});
    }
    std::vector<uint8_t> rec(message_bytes);
    WirehairResult r = wirehair_recover(dec, rec.data(), message_bytes);
    if (r != Wirehair_Success) { fprintf(stderr, "wh1 recover -> %d\n", r); exit(1); }
    if (rec != f.message) { fprintf(stderr, "wh1 recovered mismatch\n"); exit(1); }

    wirehair_free(enc);
    wirehair_free(dec);
    return f;
}

Fixture gen_v2(uint64_t profile_id, uint64_t message_bytes, uint32_t block_bytes,
               uint32_t count, bool use_profile_id_api) {
    Fixture f;
    f.codec = use_profile_id_api ? 3 : 2;
    f.message = make_message((size_t)message_bytes, 11);
    f.block_bytes = block_bytes;

    uint8_t prof[64];
    uint32_t prof_bytes = 0;
    WirehairV2Codec enc = nullptr;
    WirehairV2Result r;
    if (use_profile_id_api) {
        r = wirehair_v2_encoder_create_profile_id(profile_id, f.message.data(),
            message_bytes, block_bytes, prof, sizeof prof, &prof_bytes, &enc);
    } else {
        r = wirehair_v2_encoder_create(f.message.data(), message_bytes,
            block_bytes, prof, sizeof prof, &prof_bytes, &enc);
    }
    if (r != WirehairV2_Success) { fprintf(stderr, "v2 enc create -> %d\n", r); exit(1); }
    f.profile.assign(prof, prof + prof_bytes);

    WirehairV2Codec dec = nullptr;
    r = wirehair_v2_decoder_create(prof, prof_bytes, &dec);
    if (r != WirehairV2_Success) { fprintf(stderr, "v2 dec create -> %d\n", r); exit(1); }

    std::vector<uint8_t> buf(block_bytes);
    for (uint32_t id = 0; id < count; ++id) {
        uint32_t written = 0;
        r = wirehair_v2_encode(enc, id, buf.data(), block_bytes, &written);
        if (r != WirehairV2_Success) { fprintf(stderr, "v2 encode id=%u -> %d\n", id, r); exit(1); }
        r = wirehair_v2_decode(dec, id, buf.data(), written);
        if (r != WirehairV2_Success && r != WirehairV2_NeedMore) {
            fprintf(stderr, "v2 decode id=%u -> %d\n", id, r); exit(1);
        }
        f.blocks.push_back({id, std::vector<uint8_t>(buf.begin(), buf.begin() + written)});
    }
    std::vector<uint8_t> rec(message_bytes);
    uint64_t rec_bytes = 0;
    r = wirehair_v2_recover(dec, rec.data(), message_bytes, &rec_bytes);
    if (r != WirehairV2_Success) { fprintf(stderr, "v2 recover -> %d\n", r); exit(1); }
    if (rec != f.message) { fprintf(stderr, "v2 recovered mismatch\n"); exit(1); }

    wirehair_v2_free(enc);
    wirehair_v2_free(dec);
    return f;
}

Fixture gen_k6(uint64_t message_bytes, uint32_t block_bytes, uint32_t count) {
    Fixture f;
    f.codec = 4;
    f.message = make_message((size_t)message_bytes, 6);
    f.block_bytes = block_bytes;

    uint8_t prof[WIREHAIR_K6_PROFILE_BYTES];
    WirehairK6CreateResult r = wirehair_k6_encoder_create(f.message.data(),
        message_bytes, block_bytes, WirehairK6_Independent, prof, sizeof prof);
    if (r.status != WirehairK6_Success) { fprintf(stderr, "k6 enc create -> %d\n", r.status); exit(1); }
    f.profile.assign(prof, prof + sizeof prof);

    WirehairK6Codec dec = wirehair_k6_decoder_create(prof, sizeof prof).codec;
    if (!dec) { fprintf(stderr, "k6 dec create failed\n"); exit(1); }

    std::vector<uint8_t> buf(block_bytes);
    for (uint32_t id = 0; id < count; ++id) {
        WirehairK6Result er = wirehair_k6_encode(r.codec, id, buf.data(), block_bytes);
        if (er.status != WirehairK6_Success) { fprintf(stderr, "k6 encode id=%u -> %d\n", id, er.status); exit(1); }
        wirehair_k6_decode(dec, id, buf.data(), er.bytes_written);
        f.blocks.push_back({id, std::vector<uint8_t>(buf.begin(), buf.begin() + er.bytes_written)});
    }
    std::vector<uint8_t> rec(message_bytes);
    WirehairK6Result rr = wirehair_k6_recover(dec, rec.data(), message_bytes);
    if (rr.status != WirehairK6_Success) { fprintf(stderr, "k6 recover -> %d\n", rr.status); exit(1); }
    if (rec != f.message) { fprintf(stderr, "k6 recovered mismatch\n"); exit(1); }

    wirehair_k6_free(r.codec);
    wirehair_k6_free(dec);
    return f;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <output_dir>\n", argv[0]);
        return 2;
    }
    std::string dir = argv[1];
    if (!dir.empty() && dir.back() != '/') dir += '/';

    wirehair_init();

    // WH1 legacy: 25 blocks x 300 bytes, 33 encoded blocks.
    emit(dir + "wh1_25x300.bin", gen_wh1(25 * 300, 300, 33));

    // WH2/V2 certified profile: 60 blocks x 256 bytes.
    emit(dir + "v2_certified_60x256.bin",
         gen_v2(WIREHAIR_V2_PROFILE_CERTIFIED_2026_07, 60 * 256, 256, 76, false));

    // WH2/V2 small profiles (explicit profile ids).
    emit(dir + "v2_small_k3.bin",
         gen_v2(WIREHAIR_V2_PROFILE_SMALL_K3_2026_09, 3 * 256, 256, 8, true));
    emit(dir + "v2_small_k5.bin",
         gen_v2(WIREHAIR_V2_PROFILE_SMALL_K5_2026_09, 5 * 200, 200, 12, true));
    emit(dir + "v2_small_k8.bin",
         gen_v2(WIREHAIR_V2_PROFILE_SMALL_K8_2026_09, 8 * 128, 128, 16, true));

    // K6: 6 blocks x 256 bytes.
    emit(dir + "k6_6x256.bin", gen_k6(6 * 256, 256, 10));

    return 0;
}
