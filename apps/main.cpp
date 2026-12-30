#include <iostream>
#include <exception>

#include "ssd/linalg.hpp"

int main() {
    try {
        ssd::Matrix X(3, 2);

        X << 1, 2,
             2, 0,
             3, 4;

        std::cout << "Centered matrix:\n" << ssd::centerColumns(X) << '\n';
        std::cout << "Covariance matrix:\n" << ssd::sampleCovariance(X) << '\n';
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
