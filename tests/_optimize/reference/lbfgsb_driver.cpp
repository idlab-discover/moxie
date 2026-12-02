// Reference-only n-dimensional L-BFGS-B driver around the pinned SciPy C core.
// Reproduces scipy.optimize._lbfgsb_py._minimize_lbfgsb: clip the start, one
// evaluation at construction, a one-point evaluation cache (ScalarFunction),
// and maxiter / maxfun checks after each NEW_X. Same argv protocol and
// objective formulas as tests/lbfgsb_driver.mojo.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
extern "C" {
#include "lbfgsb.h"
}

static double number(const char* s) {
    if (!std::strcmp(s, "inf")) return std::numeric_limits<double>::infinity();
    if (!std::strcmp(s, "-inf")) return -std::numeric_limits<double>::infinity();
    return std::strtod(s, nullptr);
}

struct Problem {
    int kind, n; double cap; std::vector<double> a, b; int calls = 0;
    double eval(const std::vector<double>& x, std::vector<double>& g) {
        double f = 0;
        if (kind == 1) {
            for (int i = 0; i < n; ++i) g[i] = 0;
            for (int i = 0; i < n - 1; ++i) {
                double r = x[i+1] - x[i]*x[i];
                double s = 1.0 - x[i];
                f = f + (100.0*r*r + s*s);
                g[i] = g[i] + (-400.0*x[i]*r - 2.0*s);
                g[i+1] = g[i+1] + 200.0*r;
            }
        } else if (kind == 3) {
            for (int i = 0; i < n; ++i) { f = f + 0.5*x[i]*x[i]; g[i] = -x[i]; }
        } else if (kind == 2 && x[0] > cap) {
            for (int i = 0; i < n; ++i) g[i] = 0;
            f = std::numeric_limits<double>::infinity();
        } else {
            for (int i = 0; i < n; ++i) {
                double ax = 0;
                for (int j = 0; j < n; ++j) ax = ax + a[i*n+j]*x[j];
                g[i] = ax - b[i];
                f = f + x[i]*(0.5*ax - b[i]);
            }
        }
        ++calls;
        std::printf("evaluation,%d,%.17g", calls, f);
        for (double v : x) std::printf(",%.17g", v);
        std::printf("\n");
        return f;
    }
};

int main(int argc, char** argv) {
    if (argc < 12) return 2;
    int kind = std::atoi(argv[1]), n = std::atoi(argv[2]), m = std::atoi(argv[3]);
    int maxiter = std::atoi(argv[4]), maxfun = std::atoi(argv[5]), maxls = std::atoi(argv[6]);
    double gtol = number(argv[7]), ftol = number(argv[8]);
    double cap = number(argv[10]);
    int p = 11;
    if (argc != p + 3*n + n*n + n) return 2;
    std::vector<double> x(n), lo(n), hi(n), a(n*n), b(n);
    for (int i = 0; i < n; ++i) { x[i] = number(argv[p+i]); lo[i] = number(argv[p+n+i]); hi[i] = number(argv[p+2*n+i]); }
    p += 3*n;
    for (int i = 0; i < n*n; ++i) a[i] = number(argv[p+i]);
    p += n*n;
    for (int i = 0; i < n; ++i) b[i] = number(argv[p+i]);
    Problem prob{kind, n, cap, a, b};
    std::vector<CBLAS_INT> nbd(n);
    std::vector<double> l(n, 0.0), u(n, 0.0);
    for (int i = 0; i < n; ++i) {
        x[i] = std::fmin(std::fmax(x[i], lo[i]), hi[i]);   // np.clip
        bool L = !std::isinf(lo[i]), U = !std::isinf(hi[i]);
        if (L) l[i] = lo[i];
        if (U) u[i] = hi[i];
        nbd[i] = L && U ? 2 : L ? 1 : U ? 3 : 0;
    }
    std::vector<double> g(n), cache_x = x, cache_g(n);
    double f = prob.eval(x, cache_g), cache_f = f;
    g = cache_g;
    double factr = ftol / std::numeric_limits<double>::epsilon();
    std::vector<double> wa(2*m*n + 5*n + 11*m*m + 8*m, 0.0);
    std::vector<CBLAS_INT> iwa(3*n, 0);
    CBLAS_INT task[2] = {0, 0}, ln_task[2] = {0, 0}, lsave[4] = {0}, isave[44] = {0};
    double dsave[29] = {0};
    int nit = 0;
    while (true) {
        setulb(n, m, x.data(), l.data(), u.data(), nbd.data(), &f, g.data(), factr, gtol,
               wa.data(), iwa.data(), task, lsave, isave, dsave, maxls, ln_task);
        if (task[0] == 3) {
            if (x != cache_x) { cache_x = x; cache_f = prob.eval(x, cache_g); }
            f = cache_f; g = cache_g;
        } else if (task[0] == 1) {
            ++nit;
            if (nit >= maxiter) { task[0] = 5; task[1] = 504; }
            else if (prob.calls > maxfun) { task[0] = 5; task[1] = 502; }
        } else break;
    }
    std::printf("final,%d,%d,%d,%d,%.17g", (int)task[0], (int)task[1], nit, prob.calls, f);
    for (double v : x) std::printf(",%.17g", v);
    for (double v : g) std::printf(",%.17g", v);
    std::printf("\n");
    return 0;
}
