#include <iostream>
#include <exception>

#include "ssd/linalg.hpp"

int main() {
    try {
        // Test A: Matrix powers

        ssd::Matrix A(2, 2);
        A << 5, 4,
             4, 5;

        ssd::Matrix expectedRoot(2, 2);
        expectedRoot << 2, 1,
                        1, 2;

        ssd::Matrix expectedInverseRoot(2, 2);
        expectedInverseRoot << 2, -1,
                              -1,  2;

        expectedInverseRoot /= 3.0;

        ssd::Matrix root = ssd::symmetricPowerSPD(A, 0.5);
        ssd::Matrix inverseRoot = ssd::symmetricPowerSPD(A, -0.5);

        if (!root.isApprox(expectedRoot, 1e-10)) {
            std::cerr << "Matrix square root failed\n";
            return 1;
        }

        if (!inverseRoot.isApprox(expectedInverseRoot, 1e-10)) {
            std::cerr << "Inverse square root failed\n";
            return 1;
        }

        // Test B: Thin QR decomposition

        ssd::Matrix B(3, 2);
        B << 1, 0,
             1, 1,
             0, 1;

        auto qr = ssd::thinQR(B);

        if (!(qr.Q * qr.R).isApprox(B, 1e-10)) {
            std::cerr << "QR reconstruction failed\n";
            return 1;
        }

        if (!(qr.Q.transpose() * qr.Q).isApprox(ssd::Matrix::Identity(2, 2), 1e-10)) {
            std::cerr << "QR orthonormality failed\n";
            return 1;
        }

        // Test C: Thin SVD

        ssd::Matrix C(3, 2);
        C << 3, 0,
             0, 2,
             0, 0;

        auto svd = ssd::thinSVD(C);

        ssd::Vector expectedSingularValues(2);
        expectedSingularValues << 3, 2;

        if (!svd.s.isApprox(expectedSingularValues, 1e-10)) {
            std::cerr << "Singular values incorrect\n";
            return 1;
        }

        ssd::Matrix reconstructed = svd.U * svd.s.asDiagonal() * svd.V.transpose();

        if (!reconstructed.isApprox(C, 1e-10)) {
            std::cerr << "SVD reconstruction failed\n";
            return 1;
        }

        std::cout << "All decomposition tests passed\n";
    }
    catch (const std::exception& e) {
        std::cerr << "Unexpected exception: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
