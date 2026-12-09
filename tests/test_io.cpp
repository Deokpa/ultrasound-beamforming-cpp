#include "usbf/io.hpp"
#include "usbf/simulate.hpp"

#include <gtest/gtest.h>

#include <filesystem>

using namespace usbf;

TEST(Io, AcquisitionRoundTrip) {
    SimParams p;
    p.n_elem = 16;
    p.angles_deg = {-3.0, 3.0};
    p.max_depth = 10e-3;
    Acquisition a = simulate(point_phantom({0.0}, {5e-3}), p);
    a.point_x = {0.0};
    a.point_z = {5e-3};
    const auto path = (std::filesystem::temp_directory_path() / "usbf_io_test.h5").string();
    io::write_acquisition(path, a);
    const Acquisition b = io::read_acquisition(path);
    EXPECT_EQ(b.n_tx, a.n_tx);
    EXPECT_EQ(b.n_elem, a.n_elem);
    EXPECT_EQ(b.n_samp, a.n_samp);
    EXPECT_EQ(b.rf, a.rf);
    EXPECT_EQ(b.angles, a.angles);
    EXPECT_EQ(b.point_z, a.point_z);
    EXPECT_TRUE(b.cyst_x.empty());
    std::filesystem::remove(path);
}
