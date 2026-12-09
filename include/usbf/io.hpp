// HDF5 input/output. See docs/DATA_FORMAT.md for the schema shared with the MATLAB scripts.
#pragma once

#include "usbf/types.hpp"

#include <string>
#include <vector>

namespace usbf::io {

Acquisition read_acquisition(const std::string& path);
void write_acquisition(const std::string& path, const Acquisition& acq);

// Results file: /x, /z and one group per method holding /<method>/env (dims {nx, nz}) and scalars.
class ResultWriter {
public:
    ResultWriter(const std::string& path, const Grid& grid);
    ~ResultWriter();
    ResultWriter(const ResultWriter&) = delete;
    ResultWriter& operator=(const ResultWriter&) = delete;
    void add(const std::string& method, const Image& env, double seconds);
private:
    long long file_;
};

} // namespace usbf::io
