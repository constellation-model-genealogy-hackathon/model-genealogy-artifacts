#include <immintrin.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

static __m512 from_bf16(const uint16_t* values) {
    const auto words = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(words), 16));
}

static __m256i to_bf16(__m512 values) {
    const auto bits = _mm512_castps_si512(values);
    const auto upper = _mm512_srli_epi32(bits, 16);
    const auto odd = _mm512_and_si512(upper, _mm512_set1_epi32(1));
    const auto bias = _mm512_add_epi32(odd, _mm512_set1_epi32(0x7fff));
    const auto rounded = _mm512_srli_epi32(_mm512_add_epi32(bits, bias), 16);
    const auto abs_bits = _mm512_and_si512(bits, _mm512_set1_epi32(0x7fffffff));
    const auto nan = _mm512_cmpgt_epi32_mask(abs_bits, _mm512_set1_epi32(0x7f800000));
    return _mm256_mask_mov_epi16(
        _mm512_cvtusepi32_epi16(rounded), nan, _mm256_set1_epi16(0x7fc0));
}

static void store(uint16_t* values, __m512 updated) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(values), to_bf16(updated));
}

template <bool first, bool retain_moments = true>
static void update(
    uint16_t* weight, const uint16_t* grad, uint16_t* momentum, uint16_t* variance,
    std::size_t count, float grad_scale, float learning_rate, float beta1, float beta2,
    float epsilon, float decay, std::size_t step, int threads
) {
    float beta1_power = beta1;
    float beta2_power = beta2;
    for (std::size_t i = 1; i < step; ++i) {
        beta1_power *= beta1;
        beta2_power *= beta2;
    }
    const auto zero = _mm512_setzero_ps();
    const auto scale = _mm512_set1_ps(grad_scale);
    const auto step_size = _mm512_set1_ps(-learning_rate / (1.0f - beta1_power));
    const auto weight_decay = _mm512_set1_ps(-learning_rate * decay);
    const auto inv_sqrt_correction = _mm512_set1_ps(1 / std::sqrt(1.0f - beta2_power));
    const auto eps = _mm512_set1_ps(epsilon);
    const auto retain_momentum = _mm512_set1_ps(beta1);
    const auto retain_variance = _mm512_set1_ps(beta2);
    const auto add_momentum = _mm512_set1_ps(1.0f - beta1);
    const auto add_variance = _mm512_set1_ps(1.0f - beta2);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (std::size_t i = 0; i < count; i += 16) {
        auto g = from_bf16(grad + i);
        if (grad_scale != 1.0f) {
            // Match stock mul_ on BF16 before the Adam update.
            const auto clipped = to_bf16(_mm512_mul_ps(g, scale));
            g = _mm512_castsi512_ps(
                _mm512_slli_epi32(_mm512_cvtepu16_epi32(clipped), 16));
        }
        auto m = first ? zero : _mm512_mul_ps(from_bf16(momentum + i), retain_momentum);
        auto v = first ? zero : _mm512_mul_ps(from_bf16(variance + i), retain_variance);
        m = _mm512_fmadd_ps(g, add_momentum, m);
        v = _mm512_fmadd_ps(_mm512_mul_ps(g, g), add_variance, v);
        const auto denominator = _mm512_fmadd_ps(_mm512_sqrt_ps(v), inv_sqrt_correction, eps);
        auto w = from_bf16(weight + i);
        w = _mm512_fmadd_ps(w, weight_decay, w);
        w = _mm512_fmadd_ps(_mm512_div_ps(m, denominator), step_size, w);
        store(weight + i, w);
        if constexpr (retain_moments) {
            store(momentum + i, m);
            store(variance + i, v);
        }
    }
}

extern "C" int adam(
    uint16_t* weight, const uint16_t* grad, uint16_t* momentum, uint16_t* variance,
    std::size_t count, float grad_scale, float learning_rate, float beta1, float beta2,
    float epsilon, float decay, std::size_t step, int threads
) {
    if (count % 16 || step < 1) {
        return 1;
    }
    if (momentum == nullptr || variance == nullptr) {
        if (step != 1 || momentum != nullptr || variance != nullptr) {
            return 1;
        }
        update<true, false>(weight, grad, nullptr, nullptr, count, grad_scale,
                            learning_rate, beta1, beta2, epsilon, decay, step, threads);
    } else if (step == 1) {
        update<true>(weight, grad, momentum, variance, count, grad_scale,
                     learning_rate, beta1, beta2, epsilon, decay, step, threads);
    } else {
        update<false>(weight, grad, momentum, variance, count, grad_scale,
                      learning_rate, beta1, beta2, epsilon, decay, step, threads);
    }
    return 0;
}
