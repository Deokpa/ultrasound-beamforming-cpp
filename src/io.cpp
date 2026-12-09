#include "usbf/io.hpp"

#include <hdf5.h>

#include <stdexcept>

namespace usbf::io {
namespace {

struct H5File {
    hid_t id;
    explicit H5File(hid_t i) : id(i) { if (id < 0) throw std::runtime_error("HDF5: cannot open file"); }
    ~H5File() { if (id >= 0) H5Fclose(id); }
};

bool exists(hid_t f, const std::string& path) {
    // Check each component so that missing groups do not raise HDF5 errors.
    std::size_t pos = 0;
    while ((pos = path.find('/', pos + 1)) != std::string::npos)
        if (H5Lexists(f, path.substr(0, pos).c_str(), H5P_DEFAULT) <= 0) return false;
    return H5Lexists(f, path.c_str(), H5P_DEFAULT) > 0;
}

template <typename T>
std::vector<T> read_any(hid_t f, const std::string& path, hid_t mem_type, std::vector<hsize_t>* dims_out = nullptr) {
    const hid_t ds = H5Dopen2(f, path.c_str(), H5P_DEFAULT);
    if (ds < 0) throw std::runtime_error("HDF5: missing dataset " + path);
    const hid_t sp = H5Dget_space(ds);
    const int rank = H5Sget_simple_extent_ndims(sp);
    std::vector<hsize_t> dims(static_cast<std::size_t>(std::max(rank, 0)));
    H5Sget_simple_extent_dims(sp, dims.data(), nullptr);
    hsize_t n = 1;
    for (auto d : dims) n *= d;
    std::vector<T> out(n);
    const herr_t st = H5Dread(ds, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    H5Sclose(sp);
    H5Dclose(ds);
    if (st < 0) throw std::runtime_error("HDF5: cannot read " + path);
    if (dims_out) *dims_out = dims;
    return out;
}

std::vector<double> read_vec(hid_t f, const std::string& path) { return read_any<double>(f, path, H5T_NATIVE_DOUBLE); }
double read_scalar(hid_t f, const std::string& path) {
    const auto v = read_vec(f, path);
    if (v.empty()) throw std::runtime_error("HDF5: empty dataset " + path);
    return v.front();
}

void write_raw(hid_t loc, const std::string& name, hid_t mem_type, hid_t file_type, const void* data,
               const std::vector<hsize_t>& dims) {
    const hid_t sp = H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr);
    const hid_t ds = H5Dcreate2(loc, name.c_str(), file_type, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (ds < 0) { H5Sclose(sp); throw std::runtime_error("HDF5: cannot create " + name); }
    H5Dwrite(ds, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
    H5Dclose(ds);
    H5Sclose(sp);
}

void write_vec(hid_t loc, const std::string& name, const std::vector<double>& v) {
    if (v.empty()) return; // optional fields are simply omitted
    write_raw(loc, name, H5T_NATIVE_DOUBLE, H5T_IEEE_F64LE, v.data(), {v.size()});
}
void write_scalar(hid_t loc, const std::string& name, double v) { write_vec(loc, name, {v}); }

} // namespace

Acquisition read_acquisition(const std::string& path) {
    H5File f(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
    Acquisition a;
    a.mode = static_cast<Mode>(static_cast<int>(exists(f.id, "/mode") ? read_scalar(f.id, "/mode") : 0));
    a.fs = read_scalar(f.id, "/fs");
    a.c = read_scalar(f.id, "/c");
    a.f0 = read_scalar(f.id, "/f0");
    a.elem_x = read_vec(f.id, "/elem_x");
    a.pitch = exists(f.id, "/pitch") ? read_scalar(f.id, "/pitch")
                                     : (a.elem_x.size() > 1 ? a.elem_x[1] - a.elem_x[0] : 0.0);
    a.t0 = read_vec(f.id, "/t0");
    if (exists(f.id, "/angles")) a.angles = read_vec(f.id, "/angles");

    std::vector<hsize_t> dims;
    a.rf = read_any<float>(f.id, "/rf", H5T_NATIVE_FLOAT, &dims);
    if (dims.size() == 2) dims.insert(dims.begin(), 1); // single transmit stored as [elem][samp]
    if (dims.size() != 3) throw std::runtime_error("HDF5: /rf must have dims [tx][elem][samp]");
    a.n_tx = dims[0];
    a.n_elem = dims[1];
    a.n_samp = dims[2];
    if (a.mode == Mode::Photoacoustic && a.angles.empty()) a.angles.assign(a.n_tx, 0.0);

    for (auto [name, dst] : {std::pair{"/phantom/point_x", &a.point_x}, {"/phantom/point_z", &a.point_z},
                             {"/phantom/cyst_x", &a.cyst_x}, {"/phantom/cyst_z", &a.cyst_z},
                             {"/phantom/cyst_r", &a.cyst_r}})
        if (exists(f.id, name)) *dst = read_vec(f.id, name);
    a.validate();
    return a;
}

void write_acquisition(const std::string& path, const Acquisition& a) {
    H5File f(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
    write_scalar(f.id, "mode", static_cast<double>(static_cast<int>(a.mode)));
    write_scalar(f.id, "fs", a.fs);
    write_scalar(f.id, "c", a.c);
    write_scalar(f.id, "f0", a.f0);
    write_scalar(f.id, "pitch", a.pitch);
    write_vec(f.id, "elem_x", a.elem_x);
    write_vec(f.id, "t0", a.t0);
    write_vec(f.id, "angles", a.angles);
    write_raw(f.id, "rf", H5T_NATIVE_FLOAT, H5T_IEEE_F32LE, a.rf.data(), {a.n_tx, a.n_elem, a.n_samp});
    const hid_t g = H5Gcreate2(f.id, "phantom", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    write_vec(g, "point_x", a.point_x);
    write_vec(g, "point_z", a.point_z);
    write_vec(g, "cyst_x", a.cyst_x);
    write_vec(g, "cyst_z", a.cyst_z);
    write_vec(g, "cyst_r", a.cyst_r);
    H5Gclose(g);
}

ResultWriter::ResultWriter(const std::string& path, const Grid& grid) {
    file_ = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (file_ < 0) throw std::runtime_error("HDF5: cannot create " + path);
    write_vec(file_, "x", grid.x);
    write_vec(file_, "z", grid.z);
}

ResultWriter::~ResultWriter() { if (file_ >= 0) H5Fclose(file_); }

void ResultWriter::add(const std::string& method, const Image& env, double seconds) {
    const hid_t g = H5Gcreate2(file_, method.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (g < 0) throw std::runtime_error("HDF5: cannot create group " + method);
    write_raw(g, "env", H5T_NATIVE_FLOAT, H5T_IEEE_F32LE, env.data.data(), {env.nx, env.nz});
    write_scalar(g, "time_s", seconds);
    H5Gclose(g);
}

} // namespace usbf::io
