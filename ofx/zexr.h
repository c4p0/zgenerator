// SPDX-FileCopyrightText: 2026 Hector Capossiello
// SPDX-License-Identifier: AGPL-3.0-only
//
// Reads one channel of the EXRs that zgen writes: one part, scanlines, without compression or ZIP.
// OpenEXR itself is not used because each host brings its own version, and they would clash.
#pragma once

#include <zlib.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <filesystem>
#endif

namespace zexr {

struct Plane {
    int width = 0, height = 0;  // of the display window
    std::vector<float> z;       // top row first
};

class Reader {
public:
    explicit Reader(std::vector<unsigned char> d) : data(std::move(d)) {}

    template <class T> T get() {
        T v;
        std::memcpy(&v, take(sizeof(T)), sizeof(T));  // EXR and x86-64 are both little endian
        return v;
    }
    const unsigned char *take(size_t n) {
        if (n > data.size() - pos) throw std::runtime_error("damaged file");
        const unsigned char *p = data.data() + pos;
        pos += n;
        return p;
    }
    std::string text() {
        std::string s;
        while (char c = get<char>()) s += c;
        return s;
    }
    void seek(uint64_t p) {
        if (p > data.size()) throw std::runtime_error("damaged file");
        pos = p;
    }
    size_t tell() const { return pos; }

private:
    std::vector<unsigned char> data;
    size_t pos = 0;
};

inline float half(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000) << 16, exp = (h >> 10) & 31, man = h & 1023, bits;
    if (exp == 0) {
        float v = man * 5.9604644775390625e-8f;  // 2^-24
        return sign ? -v : v;
    }
    bits = sign | ((exp == 31 ? 255 : exp + 112) << 23) | (man << 13);
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

inline Plane read(const std::string &path, const std::string &channel = "Z") {
#ifdef _WIN32  // the name is in UTF-8
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
#else
    std::ifstream f(path, std::ios::binary);
#endif
    if (!f) throw std::runtime_error("could not open the file");
    Reader in(std::vector<unsigned char>(std::istreambuf_iterator<char>(f), {}));
    if (in.get<uint32_t>() != 20000630) throw std::runtime_error("not an EXR");
    if (in.get<uint32_t>() & 0x1a00) throw std::runtime_error("tiled, deep and multipart EXRs are not supported");

    int box[2][4] = {{0, 0, -1, -1}, {0, 0, -1, -1}}, compression = -1;  // data and display windows
    size_t row = 0, offset = 0;  // bytes per pixel, and those before the channel
    int type = -1;
    for (std::string name = in.text(); !name.empty(); name = in.text()) {
        in.text();
        int32_t size = in.get<int32_t>();
        size_t next = in.tell() + size;
        if (size < 0) throw std::runtime_error("damaged file");
        if (name == "channels") {
            for (std::string c = in.text(); !c.empty(); c = in.text()) {
                int t = in.get<int32_t>();
                in.get<int32_t>();
                if (in.get<int32_t>() != 1 || in.get<int32_t>() != 1) throw std::runtime_error("subsampled channels");
                if (t < 0 || t > 2) throw std::runtime_error("damaged file");
                if (c == channel) type = t, offset = row;
                row += t == 1 ? 2 : 4;
            }
        } else if (name == "dataWindow" || name == "displayWindow") {
            for (int &v : box[name == "displayWindow"]) v = in.get<int32_t>();
        } else if (name == "compression") {
            compression = in.get<uint8_t>();
        }
        in.seek(next);
    }
    if (type != 1 && type != 2) throw std::runtime_error("no channel " + channel);
    if (compression != 0 && compression != 2 && compression != 3)
        throw std::runtime_error("only EXRs without compression or with ZIP are supported");
    const int64_t w = int64_t(box[0][2]) - box[0][0] + 1, h = int64_t(box[0][3]) - box[0][1] + 1;
    const int64_t dw = int64_t(box[1][2]) - box[1][0] + 1, dh = int64_t(box[1][3]) - box[1][1] + 1;
    for (int64_t v : {w, h, dw, dh})
        if (v < 1 || v > 65536) throw std::runtime_error("damaged file");
    if (w * h > 1 << 28 || dw * dh > 1 << 28) throw std::runtime_error("image too big");

    const int lines = compression == 3 ? 16 : 1, bytes = type == 1 ? 2 : 4;
    const size_t table = in.tell(), blocks = (h + lines - 1) / lines, line = row * w;
    in.take(blocks * 8);
    Plane out;
    out.width = int(dw), out.height = int(dh);
    out.z.assign(size_t(dw * dh), 0.f);
    std::vector<unsigned char> raw(line * lines), tmp(line * lines);
    for (size_t b = 0; b < blocks; b++) {
        in.seek(table + b * 8);
        in.seek(in.get<uint64_t>());
        const int64_t y0 = int64_t(in.get<int32_t>()) - box[0][1];
        const int32_t size = in.get<int32_t>();
        if (y0 < 0 || y0 >= h || size < 0) throw std::runtime_error("incomplete file");
        const int64_t rows = std::min<int64_t>(lines, h - y0);
        const size_t want = line * rows;
        const unsigned char *src = in.take(size);
        if (size_t(size) != want) {  // a block that does not shrink is stored as it is
            uLongf got = want;
            if (!compression || uncompress(tmp.data(), &got, src, size) != Z_OK || got != want)
                throw std::runtime_error("damaged file");
            for (size_t i = 1; i < want; i++) tmp[i] = (unsigned char)(tmp[i - 1] + tmp[i] - 128);
            const size_t mid = (want + 1) / 2;
            for (size_t i = 0; i < want; i++) raw[i] = tmp[i % 2 ? mid + i / 2 : i / 2];
            src = raw.data();
        }
        for (int64_t r = 0; r < rows; r++) {
            const int64_t y = y0 + r + box[0][1] - box[1][1];
            if (y < 0 || y >= dh) continue;
            const unsigned char *p = src + line * r + offset * w;
            for (int64_t i = 0; i < w; i++, p += bytes) {
                const int64_t x = i + box[0][0] - box[1][0];
                if (x < 0 || x >= dw) continue;
                float v;
                if (type == 1) {
                    uint16_t v16;
                    std::memcpy(&v16, p, 2);
                    v = half(v16);
                } else {
                    std::memcpy(&v, p, 4);
                }
                out.z[size_t(y * dw + x)] = v;
            }
        }
    }
    return out;
}

}  // namespace zexr
