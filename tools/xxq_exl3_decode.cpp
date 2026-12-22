// Small decoder utility used to validate the original EXL3 math against independent references.
// usage:
//   xxq-exl3-decode inner <trellis.bin> <kt> <nt> <k2> <out.f32>
//   xxq-exl3-decode states <trellis.bin> <k2> <out.u16>
//   xxq-exl3-decode weight <pack_dir> <tensor prefix> <out.f32>  (reads .trellis/.suh/.svh from dense section)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "../src/quant/exl3.hpp"
#include "../src/loader/xxq_model.hpp"

using namespace xxq;

static void die(const std::string& s) { std::cerr << s << "\n"; std::exit(2); }

static std::vector<uint8_t> read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) die("cannot open " + p);
    f.seekg(0, std::ios::end);
    auto n = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint8_t> b(n);
    if (n && !f.read((char*)b.data(), n)) die("read failed " + p);
    return b;
}

static void write_f32(const std::string& p, const std::vector<float>& v) {
    std::ofstream f(p, std::ios::binary);
    if (!f) die("cannot write " + p);
    f.write((const char*)v.data(), (std::streamsize)(v.size() * 4));
}

int main(int argc, char** argv) {
    if (argc < 2) die("usage: xxq-exl3-decode inner|states|weight ...");
    std::string mode = argv[1];
    if (mode == "states") {
        if (argc != 5) die("states <trellis.bin> <k2> <out.u16>");
        auto b = read_file(argv[2]);
        int k2 = std::atoi(argv[3]);
        int words = 8 * k2;
        if (b.size() < (size_t)words * 2) die("file too small");
        uint16_t st[256];
        exl3::tile_states((const uint16_t*)b.data(), k2, st);
        std::ofstream f(argv[4], std::ios::binary);
        f.write((const char*)st, sizeof(st));
    } else if (mode == "inner") {
        if (argc != 7) die("inner <trellis.bin> <kt> <nt> <k2> <out.f32>");
        auto b = read_file(argv[2]);
        int kt = std::atoi(argv[3]), nt = std::atoi(argv[4]), k2 = std::atoi(argv[5]);
        int words = 8 * k2;
        size_t need = (size_t)kt * nt * words * 2;
        if (b.size() != need) die("trellis size mismatch");
        std::vector<float> out((size_t)kt * 16 * nt * 16);
        exl3::dequant_inner((const uint16_t*)b.data(), kt, nt, k2, out.data());
        write_f32(argv[6], out);
    } else if (mode == "weight") {
        if (argc != 5) die("weight <pack_dir> <tensor prefix> <out.f32>");
        XxqModel m;
        m.open(argv[2]);
        std::string pre = argv[3];
        auto load = [&](const std::string& suffix) -> std::vector<uint8_t> {
            auto& t = m.tensor("dense", pre + suffix);
            std::ifstream f(m.pack_path, std::ios::binary);
            if (!f) die("open pack failed");
            f.seekg((std::streamoff)t.offset);
            std::vector<uint8_t> b(t.size);
            if (!f.read((char*)b.data(), (std::streamsize)t.size)) die("read tensor failed");
            return b;
        };
        auto tr = load(".trellis");
        auto su = load(".suh");
        auto sv = load(".svh");
        auto& ttr = m.tensor("dense", pre + ".trellis");
        auto& tsu = m.tensor("dense", pre + ".suh");
        auto& tsv = m.tensor("dense", pre + ".svh");
        int n_in = (int)tsu.shape[0], n_out = (int)tsv.shape[0];
        int k2 = exl3::k2_from_words((int)ttr.shape[2]);
        if (!k2) die("unsupported K");
        std::vector<float> out((size_t)n_out * n_in);
        exl3::dequant_weight((const uint16_t*)tr.data(), (const uint16_t*)su.data(),
                             (const uint16_t*)sv.data(), n_in, n_out, k2, out.data());
        write_f32(argv[4], out);
    } else {
        die("unknown mode");
    }
    return 0;
}
