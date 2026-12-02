/* Reference driver: SciPy 1.18.1 __nnls (compiled from references/scipy) on
 * whitespace problem files: count, then per problem "m n", A row-major, b.
 * Prints "status iterations rnorm x..." per problem with 17 digits. The SciPy
 * Python wrapper copies A to column-major float64 and uses maxiter = 3*n. */
#include <stdio.h>
#include <stdlib.h>
#include "nnls.h"

int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "r");
    int count;
    if (!f || fscanf(f, "%d", &count) != 1) return 2;
    for (int p = 0; p < count; p++) {
        int m, n;
        if (fscanf(f, "%d %d", &m, &n) != 2) return 3;
        double *buffer = malloc(sizeof(double) * (m * (n + 2) + 3 * n + 1));
        double *x = buffer, *a = buffer + n, *b = buffer + n * m + n;
        double *w = buffer + (n + 1) * m + n, *zz = buffer + (n + 1) * m + 2 * n;
        CBLAS_INT *indices = malloc(sizeof(CBLAS_INT) * (n + 1));
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (fscanf(f, "%lf", &a[i + j * m]) != 1) return 4;
        for (int i = 0; i < m; i++)
            if (fscanf(f, "%lf", &b[i]) != 1) return 5;
        double *a0 = malloc(sizeof(double) * (m * n + m + 1));
        for (int i = 0; i < m * n + m; i++) a0[i] = a[i];  /* a and b are adjacent */
        double rnorm = 0.0;
        int64_t info = 0;
        /* The C kernel has no iteration output. Its counter T fails exactly when
         * maxiter <= T, so the smallest succeeding budget is T + 1. */
        int64_t passes = 3 * (int64_t)n;
        for (int64_t budget = 1; budget <= 3 * (int64_t)n; budget++) {
            for (int i = 0; i < m * n + m; i++) a[i] = a0[i];
            __nnls(m, n, a, b, x, w, zz, indices, budget, &rnorm, &info);
            if (info != 3) { passes = budget - 1; break; }
        }
        for (int i = 0; i < m * n + m; i++) a[i] = a0[i];
        __nnls(m, n, a, b, x, w, zz, indices, 3 * (int64_t)n, &rnorm, &info);
        free(a0);
        printf("%lld %lld %.17g", (long long)info, (long long)passes, rnorm);
        for (int j = 0; j < n; j++) printf(" %.17g", x[j]);
        printf("\n");
        free(buffer);
        free(indices);
    }
    fclose(f);
    return 0;
}
