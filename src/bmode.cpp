#include "usbf/bmode.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace usbf {

double Tgc::gain_db(double z, double f0, bool two_way) const {
    const double path_cm = (two_way ? 2.0 : 1.0) * z * 100.0;
    double g = alpha_db_cm_mhz * (f0 * 1e-6) * path_cm;
    if (!curve.empty()) {
        if (z <= curve.front().first) {
            g += curve.front().second;
        } else if (z >= curve.back().first) {
            g += curve.back().second;
        } else {
            for (std::size_t i = 1; i < curve.size(); ++i) {
                if (z <= curve[i].first) {
                    const auto [z0, g0] = curve[i - 1];
                    const auto [z1, g1] = curve[i];
                    g += g0 + (g1 - g0) * (z - z0) / (z1 - z0);
                    break;
                }
            }
        }
    }
    return g;
}

void apply_tgc(Image& img, const Grid& grid, const Tgc& tgc, double f0, bool two_way) {
    if (img.nz != grid.nz() || img.nx != grid.nx()) throw std::invalid_argument("apply_tgc: image/grid mismatch");
    std::vector<float> lin(grid.nz());
    for (std::size_t iz = 0; iz < grid.nz(); ++iz)
        lin[iz] = static_cast<float>(std::pow(10.0, tgc.gain_db(grid.z[iz], f0, two_way) / 20.0));
    for (std::size_t ix = 0; ix < img.nx; ++ix) {
        float* col = img.column(ix);
        for (std::size_t iz = 0; iz < img.nz; ++iz) col[iz] *= lin[iz];
    }
}

Image log_compress(const Image& env, const BModeParams& p) {
    Image out(env.nx, env.nz);
    double ref = 1.0;
    if (p.normalize && !env.data.empty()) {
        const float mx = *std::max_element(env.data.begin(), env.data.end());
        ref = mx > 0 ? mx : 1.0;
    }
    for (std::size_t i = 0; i < env.data.size(); ++i) {
        const double v = 20.0 * std::log10(std::max(static_cast<double>(env.data[i]), 1e-30) / ref) + p.gain_db;
        out.data[i] = static_cast<float>(std::clamp(v, -p.dynamic_range_db, 0.0));
    }
    return out;
}

std::vector<std::uint8_t> to_gray8(const Image& db, double dynamic_range_db) {
    std::vector<std::uint8_t> g(db.data.size());
    for (std::size_t i = 0; i < g.size(); ++i) {
        const double t = (static_cast<double>(db.data[i]) + dynamic_range_db) / dynamic_range_db;
        g[i] = static_cast<std::uint8_t>(std::lround(std::clamp(t, 0.0, 1.0) * 255.0));
    }
    return g;
}

DisplayImage LinearScanConverter::convert(const std::vector<std::uint8_t>& gray, const Grid& grid) const {
    if (gray.size() != grid.nx() * grid.nz()) throw std::invalid_argument("scan conversion: size mismatch");
    if (grid.nx() < 2 || grid.nz() < 2 || pixel_size_ <= 0) throw std::invalid_argument("scan conversion: bad grid");
    DisplayImage d;
    d.pixel_size = pixel_size_;
    d.x0 = grid.x.front();
    d.z0 = grid.z.front();
    d.width = static_cast<std::size_t>(std::floor((grid.x.back() - grid.x.front()) / pixel_size_)) + 1;
    d.height = static_cast<std::size_t>(std::floor((grid.z.back() - grid.z.front()) / pixel_size_)) + 1;
    d.data.resize(d.width * d.height);
    const double dx = grid.dx(), dz = grid.dz();
    for (std::size_t r = 0; r < d.height; ++r) {
        const double fz = std::min((static_cast<double>(r) * pixel_size_) / dz, static_cast<double>(grid.nz() - 1));
        const auto iz = std::min(static_cast<std::size_t>(fz), grid.nz() - 2);
        const double wz = fz - static_cast<double>(iz);
        for (std::size_t c = 0; c < d.width; ++c) {
            const double fx = std::min((static_cast<double>(c) * pixel_size_) / dx, static_cast<double>(grid.nx() - 1));
            const auto ix = std::min(static_cast<std::size_t>(fx), grid.nx() - 2);
            const double wx = fx - static_cast<double>(ix);
            auto at = [&](std::size_t i, std::size_t j) { return static_cast<double>(gray[i * grid.nz() + j]); };
            const double v = (1 - wx) * ((1 - wz) * at(ix, iz) + wz * at(ix, iz + 1)) +
                             wx * ((1 - wz) * at(ix + 1, iz) + wz * at(ix + 1, iz + 1));
            d.data[r * d.width + c] = static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.0, 255.0)));
        }
    }
    return d;
}

void write_pgm(const std::string& path, const DisplayImage& img) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << "P5\n" << img.width << " " << img.height << "\n255\n";
    f.write(reinterpret_cast<const char*>(img.data.data()), static_cast<std::streamsize>(img.data.size()));
}

} // namespace usbf
