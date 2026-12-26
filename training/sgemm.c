// Blanc training ke liye chhota tez sgemm (float32 matmul).
// System numpy reference BLAS par hai (~2 GFLOPS), ye ikj + OpenMP
// SIMD wala version usse kai guna tez hai. Koi bahari library nahi.
// Build: gcc -O3 -march=native -fopenmp -shared -fPIC sgemm.c -o artifacts/libsgemm.so
// Note: adding -ffast-math can speed up SIMD slightly, but may disable IEEE NaN/Inf
// checks (e.g. isfinite) when debugging training instability.
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

// C[MxN] = op(A) @ op(B); A row-major, transa: A stored [KxM], transb: B stored [NxK]
void sgemm(const float* restrict A, const float* restrict B, float* restrict C,
           int M, int N, int K, int transa, int transb) {
    if (M <= 0 || N <= 0 || K <= 0) {
        if (M > 0 && N > 0) {
            memset(C, 0, (size_t)M * N * sizeof(float));
        }
        return;
    }
    if (!transa && !transb) {
        // NN: ikj
        memset(C, 0, (size_t)M * N * sizeof(float));
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < M; i++) {
            float* restrict crow = C + (size_t)i * N;
            for (int k = 0; k < K; k++) {
                float a = A[(size_t)i * K + k];
                const float* restrict brow = B + (size_t)k * N;
                #pragma omp simd
                for (int j = 0; j < N; j++) crow[j] += a * brow[j];
            }
        }
    } else if (!transa && transb) {
        // NT: C[i,j] = dot(A[i,:], B[j,:])
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < M; i++) {
            const float* restrict arow = A + (size_t)i * K;
            float* restrict crow = C + (size_t)i * N;
            for (int j = 0; j < N; j++) {
                const float* restrict brow = B + (size_t)j * K;
                float s = 0.0f;
                #pragma omp simd reduction(+:s)
                for (int k = 0; k < K; k++) s += arow[k] * brow[k];
                crow[j] = s;
            }
        }
    } else if (transa && !transb) {
        // TN: C[k,j] = sum_i A[i,k] * B[i,j]; A stored [K? no: A is MxK logical, stored transposed = KxM?]
        // Yahan A pointer asal matrix [P x M] hai jiska transpose chahiye: C[MxN] = A^T @ B, A[P x M], B[P x N], K=P
        memset(C, 0, (size_t)M * N * sizeof(float));
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < M; m++) {
            float* restrict crow = C + (size_t)m * N;
            for (int p = 0; p < K; p++) {
                float a = A[(size_t)p * M + m];
                const float* restrict brow = B + (size_t)p * N;
                #pragma omp simd
                for (int j = 0; j < N; j++) crow[j] += a * brow[j];
            }
        }
    } else {
        // TT: C[m,n] = sum_k A[k,m] * B[n,k]; A stored [K x M], B stored [N x K]
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < M; m++) {
            float* restrict crow = C + (size_t)m * N;
            for (int n = 0; n < N; n++) {
                const float* restrict brow = B + (size_t)n * K;
                float s = 0.0f;
                for (int k = 0; k < K; k++) {
                    s += A[(size_t)k * M + m] * brow[k];
                }
                crow[n] = s;
            }
        }
    }
}

// Batched: har batch ke liye wahi sgemm, strides elements me.
void sgemm_batch(const float* A, const float* B, float* C,
                 int batch, int M, int N, int K, int transa, int transb,
                 long sa, long sb, long sc) {
    if (batch <= 0 || M <= 0 || N <= 0) {
        return;
    }
    if (K <= 0) {
        for (int b = 0; b < batch; b++) {
            memset(C + b * sc, 0, (size_t)M * N * sizeof(float));
        }
        return;
    }
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < batch; b++) {
        // andar ke kernel apna parallel nahi chalate: chhote size par
        // batch-level parallel hi sahi hai, isliye yahan serial version
        const float* a = A + b * sa;
        const float* bb = B + b * sb;
        float* c = C + b * sc;
        if (!transa && !transb) {
            memset(c, 0, (size_t)M * N * sizeof(float));
            for (int i = 0; i < M; i++) {
                float* restrict crow = c + (size_t)i * N;
                for (int k = 0; k < K; k++) {
                    float av = a[(size_t)i * K + k];
                    const float* restrict brow = bb + (size_t)k * N;
                    #pragma omp simd
                    for (int j = 0; j < N; j++) crow[j] += av * brow[j];
                }
            }
        } else if (!transa && transb) {
            for (int i = 0; i < M; i++) {
                const float* restrict arow = a + (size_t)i * K;
                float* restrict crow = c + (size_t)i * N;
                for (int j = 0; j < N; j++) {
                    const float* restrict brow = bb + (size_t)j * K;
                    float s = 0.0f;
                    #pragma omp simd reduction(+:s)
                    for (int k = 0; k < K; k++) s += arow[k] * brow[k];
                    crow[j] = s;
                }
            }
        } else if (transa && !transb) {
            memset(c, 0, (size_t)M * N * sizeof(float));
            for (int m = 0; m < M; m++) {
                float* restrict crow = c + (size_t)m * N;
                for (int p = 0; p < K; p++) {
                    float av = a[(size_t)p * M + m];
                    const float* restrict brow = bb + (size_t)p * N;
                    #pragma omp simd
                    for (int j = 0; j < N; j++) crow[j] += av * brow[j];
                }
            }
        } else {
            // TT: C[m,n] = sum_k A[k,m] * B[n,k]; A stored [K x M], B stored [N x K]
            for (int m = 0; m < M; m++) {
                float* restrict crow = c + (size_t)m * N;
                for (int n = 0; n < N; n++) {
                    const float* restrict brow = bb + (size_t)n * K;
                    float s = 0.0f;
                    for (int k = 0; k < K; k++) {
                        s += a[(size_t)k * M + m] * brow[k];
                    }
                    crow[n] = s;
                }
            }
        }
    }
}
