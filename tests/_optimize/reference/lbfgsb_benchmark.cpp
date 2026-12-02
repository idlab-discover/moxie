// Reference-only timing of the pinned SciPy L-BFGS-B C core with the Python
// wrapper's control flow (clip, cache, maxiter/maxfun). Same workload and
// output as tests/benchmark_lbfgsb.mojo.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
extern "C" {
#include "lbfgsb.h"
}
static int calls = 0;
static double eval(const std::vector<double>& x, std::vector<double>& g) {
    ++calls;
    double value = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        double w = double(i % 8 + 1);
        double r = x[i] - 0.75 * double(int(i % 5) - 2);
        g[i] = w * r;
        value += 0.5 * w * r * r;
    }
    return value;
}
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    int n = std::atoi(argv[1]), loops = std::atoi(argv[2]), m = 10;
    std::vector<double> l(n, -1.0), u(n, 1.0);
    std::vector<CBLAS_INT> nbd(n, 2);
    double checksum = 0; int nit = 0;
    auto start = std::chrono::steady_clock::now();
    for (int loop = 0; loop < loops; ++loop) {
        calls = 0;
        std::vector<double> x(n, 0.0), g(n), cache_x = x, cache_g(n);
        double f = eval(x, cache_g), cache_f = f; g = cache_g;
        std::vector<double> wa(2*m*n + 5*n + 11*m*m + 8*m, 0.0);
        std::vector<CBLAS_INT> iwa(3*n, 0);
        CBLAS_INT task[2] = {0, 0}, ln_task[2] = {0, 0}, lsave[4] = {0}, isave[44] = {0};
        double dsave[29] = {0};
        nit = 0;
        double factr = 2.2204460492503131e-09 / std::numeric_limits<double>::epsilon();
        while (true) {
            setulb(n, m, x.data(), l.data(), u.data(), nbd.data(), &f, g.data(), factr, 1e-5,
                   wa.data(), iwa.data(), task, lsave, isave, dsave, 20, ln_task);
            if (task[0] == 3) {
                if (x != cache_x) { cache_x = x; cache_f = eval(x, cache_g); }
                f = cache_f; g = cache_g;
            } else if (task[0] == 1) {
                ++nit;
                if (nit >= 15000) { task[0] = 5; task[1] = 504; }
                else if (calls > 15000) { task[0] = 5; task[1] = 502; }
            } else break;
        }
        checksum += f;
    }
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("%.9g %.17g %d %d\n", seconds, checksum, nit, calls);
    return 0;
}
