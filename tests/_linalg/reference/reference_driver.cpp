// Evaluation-only process. Input: bits n nrhs, row-major A, row-major B.
// Arguments: [cholesky|triangular [lower transpose unit_diagonal]].
// Output: info; success adds canonical lower Cholesky factor if applicable, then X.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef USE_LAPACK
#include <lapacke.h>
#else
#include <Eigen/Cholesky>
#endif

template<class T> int run(int n, int rhs, bool triangular, bool lower, bool transpose, bool unit) {
    std::vector<T> a(n*n), b(n*rhs);
    for (int i=0; i<n; ++i)
        for (int j=0; j<n; ++j)
            if (!(std::cin >> a[i+j*n])) throw std::runtime_error("invalid A");
    for (int i=0; i<n; ++i)
        for (int j=0; j<rhs; ++j)
            if (!(std::cin >> b[i+j*n])) throw std::runtime_error("invalid B");
    for (T x : a) if (!std::isfinite(x)) throw std::runtime_error("nonfinite A");
    for (T x : b) if (!std::isfinite(x)) throw std::runtime_error("nonfinite B");
    int info = 0;
#ifdef USE_LAPACK
    char uplo = lower ? 'L' : 'U';
    if (triangular) {
        if constexpr (sizeof(T) == sizeof(float))
            info = LAPACKE_strtrs(LAPACK_COL_MAJOR, uplo, transpose?'T':'N', unit?'U':'N', n, rhs, a.data(), n, b.data(), n);
        else
            info = LAPACKE_dtrtrs(LAPACK_COL_MAJOR, uplo, transpose?'T':'N', unit?'U':'N', n, rhs, a.data(), n, b.data(), n);
    } else {
        if constexpr (sizeof(T) == sizeof(float)) {
            info = LAPACKE_spotrf(LAPACK_COL_MAJOR, uplo, n, a.data(), n);
            if (!info) info = LAPACKE_spotrs(LAPACK_COL_MAJOR, uplo, n, rhs, a.data(), n, b.data(), n);
        } else {
            info = LAPACKE_dpotrf(LAPACK_COL_MAJOR, uplo, n, a.data(), n);
            if (!info) info = LAPACKE_dpotrs(LAPACK_COL_MAJOR, uplo, n, rhs, a.data(), n, b.data(), n);
        }
        // Normalize upper U to lower L for protocol comparison.
        if (!lower && !info)
            for (int i=0; i<n; ++i)
                for (int j=0; j<i; ++j) a[i+j*n] = a[j+i*n];
    }
#else
    using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
    Eigen::Map<Matrix> matrix(a.data(), n, n), right(b.data(), n, rhs);
    if (triangular) {
        // Eigen has no TRTRS status; wrapper checks exact zero pivots explicitly.
        if (!unit) for (int i=0; i<n; ++i) if (matrix(i,i)==T(0)) { info=i+1; break; }
        if (!info) {
            Matrix effective = transpose ? Matrix(matrix.transpose()) : Matrix(matrix);
            Matrix solution;
            if (lower != transpose) {
                if (unit) solution = effective.template triangularView<Eigen::UnitLower>().solve(right);
                else solution = effective.template triangularView<Eigen::Lower>().solve(right);
            } else {
                if (unit) solution = effective.template triangularView<Eigen::UnitUpper>().solve(right);
                else solution = effective.template triangularView<Eigen::Upper>().solve(right);
            }
            right = solution;
        }
    } else {
        Matrix symmetric;
        if (lower) symmetric = matrix.template selfadjointView<Eigen::Lower>();
        else symmetric = matrix.template selfadjointView<Eigen::Upper>();
        Eigen::LLT<Matrix, Eigen::Lower> factor(symmetric);
        if (factor.info() != Eigen::Success) info = 1; // Eigen supplies no pivot index.
        else {
            Matrix solution = factor.solve(right);
            right = solution;
            matrix = factor.matrixL();
        }
    }
#endif
    std::cout << info << '\n';
    if (info) return 0;
    std::cout << std::setprecision(std::numeric_limits<T>::max_digits10);
    if (!triangular) {
        for (int i=0; i<n; ++i)
            for (int j=0; j<n; ++j)
                std::cout << (j<=i ? a[i+j*n] : T(0)) << ' ';
        std::cout << '\n';
    }
    for (int i=0; i<n; ++i)
        for (int j=0; j<rhs; ++j)
            std::cout << b[i+j*n] << ' ';
    std::cout << '\n';
    return 0;
}
int main(int argc, char** argv) {
    try {
        int bits, n, rhs;
        if (!(std::cin >> bits >> n >> rhs) || n<1 || n>1024 || rhs<1 || rhs>1024)
            throw std::runtime_error("invalid header (nonempty, max 1024)");
        std::string operation = argc>1 ? argv[1] : "cholesky";
        if (operation != "cholesky" && operation != "triangular") throw std::runtime_error("invalid operation");
        bool tri = operation == "triangular";
        bool lower = argc>2 ? std::string(argv[2])=="1" : true;
        bool trans = argc>3 && std::string(argv[3])=="1";
        bool unit = argc>4 && std::string(argv[4])=="1";
        if (bits == 32) return run<float>(n, rhs, tri, lower, trans, unit);
        if (bits == 64) return run<double>(n, rhs, tri, lower, trans, unit);
        throw std::runtime_error("unsupported dtype");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
