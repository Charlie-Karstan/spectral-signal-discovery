#pragma once

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

inline void check(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

inline void near(double actual, double expected, double tolerance, std::string_view message) {
    check(std::abs(actual - expected) <= tolerance, message);
}

template<class Function>
void rejects(Function function, std::string_view message) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return;
    }
    check(false, message);
}
