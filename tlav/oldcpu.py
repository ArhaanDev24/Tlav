"""The picture engine, quicker on processors from before 2012.

Its maths library (ggml) turns 16-bit numbers into ordinary ones with an instruction such processors don't have (F16C), and
without it one number at a time: that was two thirds of the time a picture took. Before AVX (2011) the compressed numbers
had no quick way at all. Both work four or more at a time with SSE2, which every 64-bit Intel and AMD processor has. The
results are the same to the last bit (checked against ggml's own for every possible number), and newer processors never use
any of it. Tlav builds the engine itself (.github/workflows/picture-engine*.yml) and applies this there, and when a computer
builds its own.
"""
from pathlib import Path

MARK = "// Tlav: quicker on processors without F16C"

HELPERS = "\n" + MARK + r""": 16-bit numbers four at a time, with SSE2
// (after Fabian Giesen's public-domain half_to_float_SSE2 and float_to_half_SSE2)
#if defined(__SSE2__) && !defined(__F16C__)
static inline __m128 tlav_ph_ps(__m128i h) {              // four 16-bit numbers, each in 32 bits
    const __m128i em    = _mm_and_si128(h, _mm_set1_epi32(0x7fff));
    const __m128i sign  = _mm_slli_epi32(_mm_xor_si128(h, em), 16);
    const __m128i big   = _mm_and_si128(_mm_cmpgt_epi32(em, _mm_set1_epi32(0x7bff)), _mm_set1_epi32((128 - 16) << 23));       // inf, nan
    const __m128i num   = _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(em, 13), _mm_set1_epi32((127 - 15) << 23)), big);
    // the tiniest ones, without ever touching a denormal number: those take a processor a hundred times longer
    const __m128i tiny  = _mm_cmpgt_epi32(_mm_set1_epi32(0x400), em);
    const __m128i one   = _mm_set1_epi32(1 << 23), low = _mm_set1_epi32(113 << 23);
    const __m128i sub   = _mm_castps_si128(_mm_sub_ps(_mm_castsi128_ps(_mm_add_epi32(num, one)), _mm_castsi128_ps(low)));
    return _mm_castsi128_ps(_mm_or_si128(sign, _mm_or_si128(_mm_and_si128(tiny, sub), _mm_andnot_si128(tiny, num))));
}
static inline __m128i tlav_ps_ph(__m128 f) {              // the other way; pack two with _mm_packs_epi32
    const __m128i magic = _mm_set1_epi32(((127 - 15) + (23 - 10) + 1) << 23);
    const __m128  sign  = _mm_and_ps(f, _mm_castsi128_ps(_mm_set1_epi32((int) 0x80000000u)));
    const __m128  a     = _mm_xor_ps(f, sign);
    const __m128i ai    = _mm_castps_si128(a);
    const __m128i fits  = _mm_cmpgt_epi32(_mm_set1_epi32((127 + 16) << 23), ai);
    const __m128i small = _mm_cmpgt_epi32(_mm_set1_epi32((127 - 14) << 23), ai);
    const __m128i nan   = _mm_and_si128(_mm_castps_si128(_mm_cmpunord_ps(a, a)), _mm_set1_epi32(0x200));
    const __m128i odd   = _mm_srai_epi32(_mm_slli_epi32(ai, 31 - 13), 31);
    const __m128i norm  = _mm_srli_epi32(_mm_sub_epi32(_mm_add_epi32(ai, _mm_set1_epi32(0xfff - ((127 - 15) << 23))), odd), 13);
    const __m128i sub   = _mm_sub_epi32(_mm_castps_si128(_mm_add_ps(a, _mm_castsi128_ps(magic))), magic);
    const __m128i num   = _mm_or_si128(_mm_and_si128(small, sub), _mm_andnot_si128(small, norm));
    const __m128i all   = _mm_or_si128(_mm_and_si128(fits, num), _mm_andnot_si128(fits, _mm_or_si128(nan, _mm_set1_epi32(0x7c00))));
    return _mm_or_si128(all, _mm_srai_epi32(_mm_castps_si128(sign), 16));
}
#endif
"""

LOAD4 = "tlav_ph_ps(_mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i *)(x)), _mm_setzero_si128()))"

SSE_LOAD = """    float tmp[4];

    tmp[0] = GGML_CPU_FP16_TO_FP32(x[0]);
    tmp[1] = GGML_CPU_FP16_TO_FP32(x[1]);
    tmp[2] = GGML_CPU_FP16_TO_FP32(x[2]);
    tmp[3] = GGML_CPU_FP16_TO_FP32(x[3]);

    return _mm_loadu_ps(tmp);
"""
SSE_STORE = """    float arr[4];

    _mm_storeu_ps(arr, y);

    x[0] = GGML_CPU_FP32_TO_FP16(arr[0]);
    x[1] = GGML_CPU_FP32_TO_FP16(arr[1]);
    x[2] = GGML_CPU_FP32_TO_FP16(arr[2]);
    x[3] = GGML_CPU_FP32_TO_FP16(arr[3]);
"""
AVX_LOAD = """    float tmp[8];

    for (int i = 0; i < 8; i++) {
        tmp[i] = GGML_CPU_FP16_TO_FP32(x[i]);
    }

    return _mm256_loadu_ps(tmp);
"""
AVX_STORE = """    float arr[8];

    _mm256_storeu_ps(arr, y);

    for (int i = 0; i < 8; i++)
        x[i] = GGML_CPU_FP32_TO_FP16(arr[i]);
"""
HADD = """    const __m128 t0 = _mm_hadd_ps(x[0], x[0]);                    \\
    res = (ggml_float) _mm_cvtss_f32(_mm_hadd_ps(t0, t0));        \\
"""

# file -> [(ggml's text, Tlav's)]; each must be there exactly once (or twice, when a third item says
# where the second is: the first is meant)
CHANGES = {
    "simd-mappings.h": [
        ('#include "ggml-cpu-impl.h"\n', '#include "ggml-cpu-impl.h"\n' + HELPERS),
        ("#elif defined(__SSE3__)\n", "#elif defined(__SSE3__) || defined(__SSE2__)\n"),
        (HADD, """    const __m128 t0 = _mm_add_ps(x[0], _mm_shuffle_ps(x[0], x[0], _MM_SHUFFLE(2, 3, 0, 1))); \\
    res = (ggml_float) _mm_cvtss_f32(_mm_add_ss(t0, _mm_movehl_ps(t0, t0)));                 \\
"""),
        (SSE_LOAD, f"    return {LOAD4};\n"),
        (SSE_STORE, """    const __m128i r = tlav_ps_ph(y);
    _mm_storel_epi64((__m128i *)(x), _mm_packs_epi32(r, r));
"""),
        (AVX_LOAD, """    const __m128i h = _mm_loadu_si128((const __m128i *)(x)), zero = _mm_setzero_si128();
    return _mm256_insertf128_ps(_mm256_castps128_ps256(tlav_ph_ps(_mm_unpacklo_epi16(h, zero))),
                                tlav_ph_ps(_mm_unpackhi_epi16(h, zero)), 1);
"""),
        (AVX_STORE, """    _mm_storeu_si128((__m128i *)(x), _mm_packs_epi32(tlav_ps_ph(_mm256_castps256_ps128(y)), tlav_ps_ph(_mm256_extractf128_ps(y, 1))));
"""),
    ],
    "ggml-cpu.c": [
        # threads that wait for each other let someone else go first after a while. Spinning on, they kept the last one from
        # finishing whenever the computer had something else to do: 25 s for a picture of 6 s with one program too many
        ("""    // wait for other threads
    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();
    }
""", """    // wait for other threads
    for (int spins = 0; atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed; ) {
        if (spins < 2000) {
            spins++;
            ggml_thread_cpu_relax();
        } else {
            sched_yield();
        }
    }
"""),
        ("""        _mm_storel_epi64((__m128i *)(y + i), y_vec);
    }
""", """        _mm_storel_epi64((__m128i *)(y + i), y_vec);
    }
#elif defined(__SSE2__)
    for (; i + 7 < n; i += 8) {
        _mm_storeu_si128((__m128i *)(y + i), _mm_packs_epi32(tlav_ps_ph(_mm_loadu_ps(x + i)), tlav_ps_ph(_mm_loadu_ps(x + i + 4))));
    }
"""),
        ("""        __m128 y_vec = _mm_cvtph_ps(x_vec);
        _mm_storeu_ps(y + i, y_vec);
    }
""", """        __m128 y_vec = _mm_cvtph_ps(x_vec);
        _mm_storeu_ps(y + i, y_vec);
    }
#elif defined(__SSE2__)
    for (; i + 7 < n; i += 8) {
        const __m128i h = _mm_loadu_si128((const __m128i *)(x + i)), zero = _mm_setzero_si128();
        _mm_storeu_ps(y + i, tlav_ph_ps(_mm_unpacklo_epi16(h, zero)));
        _mm_storeu_ps(y + i + 4, tlav_ph_ps(_mm_unpackhi_epi16(h, zero)));
    }
"""),
    ],
    # the product of 16-bit weights and ordinary numbers, most of a picture's work
    "vec.cpp": [
        ("""    sumf = _mm_cvtss_f32(r);
#elif defined(GGML_SIMD)
    // convert chunks of x to F32 and reuse the F32 SIMD dot
""", """    sumf = _mm_cvtss_f32(r);
#elif defined(__AVX__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        acc0 = GGML_F32x8_FMA(acc0, __avx_f32cx8_load(x + i +  0), _mm256_loadu_ps(y + i +  0));
        acc1 = GGML_F32x8_FMA(acc1, __avx_f32cx8_load(x + i +  8), _mm256_loadu_ps(y + i +  8));
        acc2 = GGML_F32x8_FMA(acc2, __avx_f32cx8_load(x + i + 16), _mm256_loadu_ps(y + i + 16));
        acc3 = GGML_F32x8_FMA(acc3, __avx_f32cx8_load(x + i + 24), _mm256_loadu_ps(y + i + 24));
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = GGML_F32x8_FMA(acc0, __avx_f32cx8_load(x + i), _mm256_loadu_ps(y + i));
    }
    const __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    sumf = _mm_cvtss_f32(r);
#elif defined(__SSE2__)
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(), acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(__sse_f16x4_load(x + i +  0), _mm_loadu_ps(y + i +  0)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(__sse_f16x4_load(x + i +  4), _mm_loadu_ps(y + i +  4)));
        acc2 = _mm_add_ps(acc2, _mm_mul_ps(__sse_f16x4_load(x + i +  8), _mm_loadu_ps(y + i +  8)));
        acc3 = _mm_add_ps(acc3, _mm_mul_ps(__sse_f16x4_load(x + i + 12), _mm_loadu_ps(y + i + 12)));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(__sse_f16x4_load(x + i), _mm_loadu_ps(y + i)));
    }
    __m128 r = _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    sumf = _mm_cvtss_f32(r);
#elif defined(GGML_SIMD)
    // convert chunks of x to F32 and reuse the F32 SIMD dot
"""),
    ],
    # the multiplication in blocks (llamafile's tinyBLAS), which 16-bit weights only had with F16C and SSE never had: this is
    # what makes the difference, every other change here only helps a little
    "llamafile/sgemm.cpp": [
        # each thread turns its rows of 16-bit numbers into ordinary ones once, instead of again for every small block
        ("""template <int KN, typename D, typename V, typename TA, typename TB, typename TC>
class tinyBLAS {
  public:
""", """#if defined(__SSE2__) && !defined(__F16C__)
#define TLAV_ROWS_ONCE 1
#else
#define TLAV_ROWS_ONCE 0
#endif
static inline void tlav_row(const float * x, float * y, int64_t k) { memcpy(y, x, k * sizeof(float)); }
static inline void tlav_row(const ggml_fp16_t * x, float * y, int64_t k) { ggml_cpu_fp16_to_fp32(x, y, k); }
template <typename T> static inline void tlav_row(const T *, float *, int64_t) { GGML_ASSERT(false); }

template <int KN, typename D, typename V, typename TA, typename TB, typename TC>
class tinyBLAS {
    template <int, typename, typename, typename, typename, typename> friend class tinyBLAS;
  public:
"""),
        ("""        ggml_barrier(params->threadpool);

        int64_t job = params->ith;
        while (job < nb_job) {
            const int64_t ii = (job % ytiles) * RM * BM;
            const int64_t jb =  job / ytiles;
            const int64_t jr0 = BLOC_POS(jb  , jj_BN, SIZE_BN);
            const int64_t jrN = BLOC_POS(jb+1, jj_BN, SIZE_BN);

            const int64_t jj0 = BLOC_POS(jr0, jj_RN, RN);
            const int64_t jj2 = BLOC_POS(jrN, jj_RN, RN);
            const int64_t jj1 = jj2 < jj_RN * RN ? jj2 : jj_RN * RN;

            for (int64_t bi = 0; bi < BM * RM; bi += RM) {
                int64_t jj = jj0;
                for (; jj < jj1; jj += RN) {
                    gemm_bloc<RM, RN>(ii + bi, jj);
                }
                if constexpr (RN > 1) {
                    for (; jj < jj2; jj += RN - 1) {
                        gemm_bloc<RM, RN-1>(ii + bi, jj);
                    }
                }
                GGML_ASSERT(jj == jj2);
            }

            job = ggml_threadpool_chunk_add(params->threadpool, 1);
        }

        ggml_barrier(params->threadpool);
        return;
    }

    const ggml_compute_params * params;
    const TA *const A;
""", """        ggml_barrier(params->threadpool);

        constexpr bool once = TLAV_ROWS_ONCE && (std::is_same<TA, ggml_fp16_t>::value || std::is_same<TB, ggml_fp16_t>::value);
        static thread_local std::vector<float> rows_a, rows_b;
        int64_t have_jb = -1;                       // which of B's rows are in rows_b

        int64_t job = params->ith;
        while (job < nb_job) {
            const int64_t ii = (job % ytiles) * RM * BM;
            const int64_t jb =  job / ytiles;
            const int64_t jr0 = BLOC_POS(jb  , jj_BN, SIZE_BN);
            const int64_t jrN = BLOC_POS(jb+1, jj_BN, SIZE_BN);

            const int64_t jj0 = BLOC_POS(jr0, jj_RN, RN);
            const int64_t jj2 = BLOC_POS(jrN, jj_RN, RN);
            const int64_t jj1 = jj2 < jj_RN * RN ? jj2 : jj_RN * RN;

            if constexpr (once) {
                if (rows_a.size() < (size_t) (k * RM * BM)) rows_a.resize(k * RM * BM);
                for (int64_t i = 0; i < RM * BM; ++i) tlav_row(A + lda * (ii + i), rows_a.data() + k * i, k);
                if (have_jb != jb) {
                    if (rows_b.size() < (size_t) (k * (jj2 - jj0))) rows_b.resize(k * (jj2 - jj0));
                    for (int64_t j = jj0; j < jj2; ++j) tlav_row(B + ldb * j, rows_b.data() + k * (j - jj0), k);
                    have_jb = jb;
                }
                tinyBLAS<KN, D, V, float, float, TC> plain(params, k, rows_a.data(), k, rows_b.data(), k, C + ldc * jj0 + ii, ldc);
                for (int64_t bi = 0; bi < BM * RM; bi += RM) {
                    int64_t jj = jj0;
                    for (; jj < jj1; jj += RN) {
                        plain.template gemm_bloc<RM, RN>(bi, jj - jj0);
                    }
                    if constexpr (RN > 1) {
                        for (; jj < jj2; jj += RN - 1) {
                            plain.template gemm_bloc<RM, RN-1>(bi, jj - jj0);
                        }
                    }
                    GGML_ASSERT(jj == jj2);
                }
            } else
            for (int64_t bi = 0; bi < BM * RM; bi += RM) {
                int64_t jj = jj0;
                for (; jj < jj1; jj += RN) {
                    gemm_bloc<RM, RN>(ii + bi, jj);
                }
                if constexpr (RN > 1) {
                    for (; jj < jj2; jj += RN - 1) {
                        gemm_bloc<RM, RN-1>(ii + bi, jj);
                    }
                }
                GGML_ASSERT(jj == jj2);
            }

            job = ggml_threadpool_chunk_add(params->threadpool, 1);
        }

        ggml_barrier(params->threadpool);
        return;
    }

    const ggml_compute_params * params;
    const TA *const A;
""", "tinyBLAS_RVV"),
        ("#include <type_traits>\n", "#include <type_traits>\n#include <vector>\n#include \"ggml-cpu.h\"\n"),
        ("""#if defined(__F16C__)
template <> inline __m256 load(const ggml_fp16_t *p) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p));
}
#endif // __F16C__
""", """#if defined(__F16C__)
template <> inline __m256 load(const ggml_fp16_t *p) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p));
}
#elif defined(__AVX__)
template <> inline __m256 load(const ggml_fp16_t *p) {
    return __avx_f32cx8_load(p);
}
#elif defined(__SSE2__)
template <> inline __m128 load(const ggml_fp16_t *p) {
    return __sse_f16x4_load(p);
}
#endif // __F16C__
"""),
        ("""#if defined(__F16C__)
template <> inline __m256 load_partial(const ggml_fp16_t *p, int n) {
    return _mm256_cvtph_ps(load_partial_u16<__m128i>(p, n));
}
#endif
""", """#if defined(__F16C__)
template <> inline __m256 load_partial(const ggml_fp16_t *p, int n) {
    return _mm256_cvtph_ps(load_partial_u16<__m128i>(p, n));
}
#elif defined(__AVX__)
template <> inline __m256 load_partial(const ggml_fp16_t *p, int n) {
    ggml_fp16_t some[8] = {0};
    memcpy(some, p, 2 * n);
    return __avx_f32cx8_load(some);
}
#endif
"""),
        ("""#elif defined(__AVX__) || defined(__AVX2__)
        tinyBLAS<8, __m256, __m256, float, float, float> tb{ params,
            k, (const float *)A, lda,
            (const float *)B, ldb,
            (float *)C, ldc};
        return tb.matmul(m, n);
""", """#elif defined(__AVX__) || defined(__AVX2__)
        tinyBLAS<8, __m256, __m256, float, float, float> tb{ params,
            k, (const float *)A, lda,
            (const float *)B, ldb,
            (float *)C, ldc};
        return tb.matmul(m, n);
#elif defined(__SSE2__)
        if (n < 4)
            return false;
        tinyBLAS<4, __m128, __m128, float, float, float> tb{ params,
            k, (const float *)A, lda,
            (const float *)B, ldb,
            (float *)C, ldc};
        return tb.matmul(m, n);
"""),
        ("""#elif (defined(__AVX__) || defined(__AVX2__)) && defined(__F16C__)
        if (Btype == GGML_TYPE_F16) {""", """#elif defined(__SSE2__) && !defined(__AVX__)
        if (n < 4)
            return false;
        if (Btype == GGML_TYPE_F16) {
            tinyBLAS<4, __m128, __m128, ggml_fp16_t, ggml_fp16_t, float> tb{ params, k,
                (const ggml_fp16_t *)A, lda,
                (const ggml_fp16_t *)B, ldb,
                (float *)C, ldc};
            return tb.matmul(m, n);
        }
        if (Btype == GGML_TYPE_F32) {
            tinyBLAS<4, __m128, __m128, ggml_fp16_t, float, float> tb{ params, k,
                (const ggml_fp16_t *)A, lda,
                (const float *)B, ldb,
                (float *)C, ldc};
            return tb.matmul(m, n);
        }
#elif defined(__AVX__) || defined(__AVX2__)
        if (Btype == GGML_TYPE_F16) {"""),
    ],
    "arch/x86/quants.c": [
        ("""        const __m256 deltas = quad_fp16_delta_float(x[ib].d, y[ib].d, x[ib + 1].d, y[ib + 1].d);
        accum = _mm256_add_ps(_mm256_mul_ps(deltas, p), accum);
    }

    sumf = hsum_float_8(accum);
#endif
    for (; ib < nb; ++ib) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
""", """        const __m256 deltas = quad_fp16_delta_float(x[ib].d, y[ib].d, x[ib + 1].d, y[ib + 1].d);
        accum = _mm256_add_ps(_mm256_mul_ps(deltas, p), accum);
    }

    sumf = hsum_float_8(accum);
#elif defined(__SSE2__)
    for (; ib < nb; ++ib) {
        __m128i sum = _mm_setzero_si128();
        for (int j = 0; j < qk; j += 16) {
            const __m128i a = _mm_loadu_si128((const __m128i *)(x[ib].qs + j)), b = _mm_loadu_si128((const __m128i *)(y[ib].qs + j));
            const __m128i sa = _mm_cmpgt_epi8(_mm_setzero_si128(), a), sb = _mm_cmpgt_epi8(_mm_setzero_si128(), b);
            sum = _mm_add_epi32(sum, _mm_madd_epi16(_mm_unpacklo_epi8(a, sa), _mm_unpacklo_epi8(b, sb)));
            sum = _mm_add_epi32(sum, _mm_madd_epi16(_mm_unpackhi_epi8(a, sa), _mm_unpackhi_epi8(b, sb)));
        }
        sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
        sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
        sumf += _mm_cvtsi128_si32(sum)*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));
    }
#endif
    for (; ib < nb; ++ib) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
"""),
    ],
}


def patch(engine: Path) -> None:
    """Change the engine's source (stable-diffusion.cpp's folder). Safe to run twice; all of it or nothing."""
    base = Path(engine) / "ggml" / "src" / "ggml-cpu"
    if MARK in (base / "simd-mappings.h").read_text(encoding="utf-8"):
        return
    done = {}
    for name, changes in CHANGES.items():
        text = (base / name).read_text(encoding="utf-8")
        for old, new, *twin in changes:
            if text.count(old) != 1 + len(twin):
                raise RuntimeError(f"{name} in the engine changed ({text.count(old)} times: {old.strip().splitlines()[0][:60]}). Update tlav/oldcpu.py.")
            text = text.replace(old, new, 1)
        done[name] = text
    for name, text in done.items():
        (base / name).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    import sys
    patch(Path(sys.argv[1]))
    print("the engine's source is changed for older processors")
