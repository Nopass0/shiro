// int4 matrix x int8 vector. The reference path works on x86_64 without AVX.
#include <cstdint>
#include <cstddef>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
extern "C" void q4_mv(const uint8_t *weights, const int8_t *x, int32_t *y,
                      int rows, int cols, int threads) {
    int bias=0;
    for (int i=0; i<cols; i++) bias+=8*int(x[i]);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int row=0; row<rows; ++row) {
        auto w=weights+(size_t)row*(cols/2);
        int total=-bias, j=0;
#if defined(__AVX2__)
        __m256i acc=_mm256_setzero_si256();
        auto mask=_mm256_set1_epi8(15);
        for (; j+32<=cols/2; j+=32) {
            auto q=_mm256_loadu_si256((const __m256i*)(w+j));
            auto lo=_mm256_and_si256(q,mask);
            auto hi=_mm256_and_si256(_mm256_srli_epi16(q,4),mask);
            auto xl=_mm256_loadu_si256((const __m256i*)(x+j));
            auto xh=_mm256_loadu_si256((const __m256i*)(x+cols/2+j));
            auto p=_mm256_add_epi16(_mm256_maddubs_epi16(lo,xl),_mm256_maddubs_epi16(hi,xh));
            acc=_mm256_add_epi32(acc,_mm256_madd_epi16(p,_mm256_set1_epi16(1)));
        }
        alignas(32) int32_t partial[8];
        _mm256_store_si256((__m256i*)partial,acc);
        for (int i:partial) total+=i;
#endif
        for (; j<cols/2; j++)
            total+=(w[j]&15)*int(x[j])+(w[j]>>4)*int(x[j+cols/2]);
        y[row]=total;
    }
}
