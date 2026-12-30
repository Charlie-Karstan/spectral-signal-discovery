#include <iostream>
#include "ssd/linalg.hpp"

int main() {
    ssd::Matrix X(3, 2);
    X << 1, 2,
         2, 0,
         3, 4;

    ssd::Matrix Y(3, 1);
    Y << 1, 3, 2;

    ssd::Matrix expectedCentered(3, 2);
    expectedCentered << -1,  0,
                         0, -2,
                         1,  2;

    ssd::Matrix expectedCovariance(2, 2);
    expectedCovariance << 1, 1,
                          1, 4;

    ssd::Matrix expectedCrossCovariance(2, 1);
    expectedCrossCovariance << 0.5, -1.0;

    if (!ssd::centerColumns(X).isApprox(expectedCentered, 1e-12)) {
        std::cerr << "Centering failed\n";
        return 1;
    }

    if (!ssd::sampleCovariance(X).isApprox(expectedCovariance, 1e-12)) {
        std::cerr << "Covariance failed\n";
        return 1;
    }

    if (!ssd::sampleCrossCovariance(X, Y).isApprox(expectedCrossCovariance, 1e-12)) {
        std::cerr << "Cross-covariance failed\n";
        return 1;
    }

    std::cout << "All linear algebra tests passed\n";
    return 0;
}
