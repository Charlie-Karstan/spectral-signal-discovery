#pragma once

#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <string_view>

namespace research {

inline std::ofstream csv(const std::filesystem::path& directory, const char* filename) {
    std::filesystem::create_directories(directory);
    std::ofstream stream;
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.open(directory / filename);
    stream.imbue(std::locale::classic());
    stream << std::setprecision(std::numeric_limits<double>::max_digits10);
    return stream;
}

template<class Int>
Int integer(std::string_view input) {
    Int value{};
    const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), value);
    if (error != std::errc{} || end != input.data() + input.size()) {
        throw std::invalid_argument("Invalid integer: " + std::string(input));
    }
    return value;
}

inline double real(const std::string& input) {
    std::size_t end = 0;
    const double value = std::stod(input, &end);
    if (end != input.size() || !std::isfinite(value)) {
        throw std::invalid_argument("Invalid finite number: " + input);
    }
    return value;
}

inline void optionalNumber(std::ostream& out, double value) {
    if (std::isfinite(value)) {
        out << value;
    }
}

} // namespace research
