// Exact z-normalized self join for finite, nonconstant ECG subsequences.
// Walk upper-triangular diagonals in blocks. Every nontrivial pair updates
// both endpoints. Threads keep independent maxima, combined after the loop.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <omp.h>

extern "C" void self_profile(const double* x, int n, int m, const double* mu,
                             const double* inv, int threads, double* result) {
    const int len = n - m + 1;
    const int exclusion = (m + 3) / 4;
    constexpr int block = 128;
    std::vector<double> best(static_cast<size_t>(threads) * len, -2.0);
    #pragma omp parallel num_threads(threads)
    {
        double* local = best.data() + static_cast<size_t>(omp_get_thread_num()) * len;
        #pragma omp for schedule(dynamic, 2)
        for (int off = exclusion + 1; off < len; off += block) {
            int width = std::min(block, len - off);
            alignas(64) double dots[block] = {};
            for (int k = 0; k < m; ++k) {
                #pragma omp simd
                for (int j = 0; j < width; ++j) dots[j] += x[k] * x[k + off + j];
            }
            for (int i = 0; i + off < len; ++i) {
                int base = i + off;
                int width_here = std::min(width, len - base);
                const double center = m * mu[i], scale = inv[i];
                double peak = -2.0;
                #pragma omp simd reduction(max:peak)
                for (int j = 0; j < width_here; ++j) {
                    double corr = (scale > 0.0 && inv[base + j] > 0.0)
                        ? (dots[j] - center * mu[base + j]) * scale * inv[base + j] : -2.0;
                    peak = std::max(peak, corr);
                    local[base + j] = std::max(local[base + j], corr);
                }
                local[i] = std::max(local[i], peak);
                int next = std::min(width, len - base - 1);
                if (next > 0) {
                    #pragma omp simd
                    for (int j = 0; j < next; ++j)
                        dots[j] += x[i+m] * x[base+j+m] - x[i] * x[base+j];
                }
            }
        }
    }
    for (int i = 0; i < len; ++i) {
        double peak = best[i];
        for (int t = 1; t < threads; ++t)
            peak = std::max(peak, best[static_cast<size_t>(t)*len + i]);
        result[i] = peak < -1.5 ? std::numeric_limits<double>::infinity() :
            std::sqrt(std::max(0.0, 2.0 * m * (1.0 - std::min(peak,1.0))));
    }
}
