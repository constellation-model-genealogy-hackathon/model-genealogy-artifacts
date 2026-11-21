// Store sign and fraction bytes separately from block-relative exponent bit planes.
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
constexpr std::size_t lanes = 32;
constexpr std::size_t block_elements = 256;
constexpr std::size_t raw_bytes = block_elements * sizeof(uint16_t);
constexpr uint8_t zero_block = 255;
constexpr uint8_t unsigned_marker = 64;
constexpr uint8_t unsigned_escape_three = 252;
constexpr uint8_t unsigned_escape_four = 251;

bool implicit_sign([[maybe_unused]] uint8_t header) {
#ifdef DISTILL_MOMENT_IMPLICIT_SIGN
    return (header >= unsigned_marker && header <= unsigned_marker + 8)
        || header == unsigned_escape_three || header == unsigned_escape_four;
#else
    return false;
#endif
}

unsigned regular_width(uint8_t header) {
    return implicit_sign(header) && header <= unsigned_marker + 8
        ? header - unsigned_marker : header;
}
#ifdef DISTILL_MOMENT_EXPONENT_ESCAPE
constexpr uint8_t escape_three = 254;
constexpr uint8_t escape_four = 253;

unsigned escaped_width(uint8_t header) {
    if (header == escape_three || (implicit_sign(header) && header == unsigned_escape_three)) return 3;
    if (header == escape_four || (implicit_sign(header) && header == unsigned_escape_four)) return 4;
    return 0;
}
#endif

__m512i exponents(__m512i bits) {
    return _mm512_and_si512(_mm512_srli_epi16(bits, 7), _mm512_set1_epi16(255));
}

int minimum_epi16(__m512i source) {
    const auto low = _mm512_castsi512_si256(source);
    const auto high = _mm512_extracti64x4_epi64(source, 1);
    return _mm512_reduce_min_epi32(_mm512_cvtepu16_epi32(_mm256_min_epu16(low, high)));
}

int maximum_epi16(__m512i source) {
    const auto low = _mm512_castsi512_si256(source);
    const auto high = _mm512_extracti64x4_epi64(source, 1);
    return _mm512_reduce_max_epi32(_mm512_cvtepu16_epi32(_mm256_max_epu16(low, high)));
}

__m256i extract_sign_fraction(__m512i bits) {
    return _mm512_cvtepi16_epi8(_mm512_or_si512(
        _mm512_and_si512(bits, _mm512_set1_epi16(127)),
        _mm512_and_si512(_mm512_srli_epi16(bits, 8), _mm512_set1_epi16(128))
    ));
}

// One block with all its sign bits clear can omit those bits.
void write_fraction(uint8_t* destination, __m256i fraction, [[maybe_unused]] bool unsigned_bits) {
#ifdef DISTILL_MOMENT_IMPLICIT_SIGN
    if (unsigned_bits) {
        alignas(32) uint64_t lanes_bytes[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes_bytes), fraction);
        for (int index = 0; index < 4; ++index) {
            const auto mantissas = _pext_u64(lanes_bytes[index], 0x7f7f7f7f7f7f7f7f);
            std::memcpy(destination + index * 7, &mantissas, 7);
        }
        return;
    }
#endif
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(destination), fraction);
}

__m256i read_fraction(const uint8_t* source, [[maybe_unused]] bool unsigned_bits) {
#ifdef DISTILL_MOMENT_IMPLICIT_SIGN
    if (unsigned_bits) {
#ifdef DISTILL_MOMENT_EXPONENT_ESCAPE
        // Expand four seven-byte groups into 64-bit lanes. Insert the high
        // zero bit in each byte by splitting the groups at 28, 14 and 7 bits.
        const auto packed = _mm256_maskz_expandloadu_epi8(0x7f7f7f7f, source);
        const auto groups = _mm256_or_si256(
            _mm256_and_si256(packed, _mm256_set1_epi64x(0x000000000fffffff)),
            _mm256_and_si256(_mm256_slli_epi64(packed, 4), _mm256_set1_epi64x(0x0fffffff00000000)));
        const auto pairs = _mm256_or_si256(
            _mm256_and_si256(groups, _mm256_set1_epi64x(0x00003fff00003fff)),
            _mm256_and_si256(_mm256_slli_epi64(groups, 2), _mm256_set1_epi64x(0x3fff00003fff0000)));
        return _mm256_or_si256(
            _mm256_and_si256(pairs, _mm256_set1_epi64x(0x007f007f007f007f)),
            _mm256_and_si256(_mm256_slli_epi64(pairs, 1), _mm256_set1_epi64x(0x7f007f007f007f00)));
#else
        alignas(32) uint64_t lanes_bytes[4];
        for (int index = 0; index < 4; ++index) {
            uint64_t mantissas = 0;
            std::memcpy(&mantissas, source + index * 7, 7);
            lanes_bytes[index] = _pdep_u64(mantissas, 0x7f7f7f7f7f7f7f7f);
        }
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(lanes_bytes));
#endif
    }
#endif
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source));
}

__m512i restore_bf16(const uint8_t* fraction, __m512i exp, bool unsigned_bits) {
    const auto packed = _mm512_cvtepu8_epi16(read_fraction(fraction, unsigned_bits));
    const auto sign = _mm512_slli_epi16(_mm512_and_si512(packed, _mm512_set1_epi16(128)), 8);
    const auto mantissa = _mm512_and_si512(packed, _mm512_set1_epi16(127));
    return _mm512_or_si512(sign, _mm512_or_si512(mantissa, _mm512_slli_epi16(exp, 7)));
}

struct BlockLayout {
    uint8_t base, width, outliers;
};
static_assert(sizeof(BlockLayout) == 3);

BlockLayout measure_block(const uint16_t* input) {
    const auto zeros = _mm512_setzero_si512();
    const auto exp_limit = _mm512_set1_epi16(255);
    __m512i minimum = exp_limit;
    __m512i maximum = zeros;
    __m512i any = zeros;
#ifdef DISTILL_MOMENT_EXPONENT_ESCAPE
    __m512i sum = zeros;
    unsigned active_count = 0;
#endif
    for (std::size_t offset = 0; offset < block_elements; offset += lanes) {
        const auto bits = _mm512_loadu_si512(input + offset);
        const auto exp = exponents(bits);
        const auto nonzero = _mm512_cmpneq_epi16_mask(exp, zeros);
        minimum = _mm512_min_epu16(minimum, _mm512_mask_blend_epi16(nonzero, exp_limit, exp));
        maximum = _mm512_max_epu16(maximum, exp);
        any = _mm512_or_si512(any, bits);
#ifdef DISTILL_MOMENT_EXPONENT_ESCAPE
        sum = _mm512_add_epi16(sum, exp);
        active_count += std::popcount(uint32_t(nonzero));
#endif
    }
    if (_mm512_test_epi16_mask(any, any) == 0) {
        return {0, zero_block, 0};
    }

#ifdef DISTILL_MOMENT_IMPLICIT_SIGN
    const bool unsigned_bits = _mm512_movepi16_mask(any) == 0;
#else
    constexpr bool unsigned_bits = false;
#endif
    const int base = minimum_epi16(minimum);
    const int high = maximum_epi16(maximum);
    const unsigned width = high == 0 ? 0 : std::bit_width(unsigned(high - base + 1));
#ifdef DISTILL_MOMENT_EXPONENT_ESCAPE
    // Code zero escapes to a raw exponent byte. Only use this layout
    // when the outliers and alignment still cost less than the old layout.
    if (width >= 4 && active_count >= 224) {
        const auto low = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(sum));
        const auto upper = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(sum, 1));
        const int mean = _mm512_reduce_add_epi32(_mm512_add_epi32(low, upper)) / active_count;
        const unsigned escape_width = width == 4 ? 3 : 4;
        const auto max_code = (1 << escape_width) - 2;
        const int center_base = std::clamp(mean - max_code / 2, 0, 255 - max_code);
        unsigned exceptions = 0;
        for (std::size_t offset = 0; offset < block_elements; offset += lanes) {
            const auto exp = exponents(_mm512_loadu_si512(input + offset));
            const auto shift = _mm512_sub_epi16(exp, _mm512_set1_epi16(center_base));
            exceptions += std::popcount(uint32_t(_mm512_cmpgt_epu16_mask(shift, _mm512_set1_epi16(max_code))));
        }
        if (1 + exceptions + ((1 + exceptions) & 1) < (width - escape_width) * lanes) {
            return {static_cast<uint8_t>(center_base),
                    escape_width == 3 ? (unsigned_bits ? unsigned_escape_three : escape_three)
                                      : (unsigned_bits ? unsigned_escape_four : escape_four),
                    static_cast<uint8_t>(exceptions)};
        }
    }
#endif
    return {static_cast<uint8_t>(base), static_cast<uint8_t>(width + (unsigned_bits ? unsigned_marker : 0)), 0};
}

std::size_t block_bytes(BlockLayout layout) {
    if (layout.width == zero_block) return 2;
    const auto fractions = implicit_sign(layout.width) ? 224 : 256;
#ifdef DISTILL_MOMENT_EXPONENT_ESCAPE
    if (const unsigned width = escaped_width(layout.width)) {
        return 3 + fractions + width * lanes + layout.outliers + ((1 + layout.outliers) & 1);
    }
#endif
    return 2 + fractions + regular_width(layout.width) * lanes;
}

uint8_t* write_block(const uint16_t* input, uint8_t* output, BlockLayout layout) {
    if (layout.width == zero_block) {
        output[0] = 0;
        output[1] = zero_block;
        return output + 2;
    }
    const bool unsigned_bits = implicit_sign(layout.width);
    const unsigned stride = unsigned_bits ? 28 : 32;
#ifdef DISTILL_MOMENT_EXPONENT_ESCAPE
    if (const auto escape_width = escaped_width(layout.width)) {
        const int center_base = layout.base;
        const auto max_code = (1 << escape_width) - 2;
        const auto exceptions = layout.outliers;
        output[0] = layout.base;
        output[1] = layout.width;
        output[2] = layout.outliers;
        auto* fractions = output + 3;
        auto* bits_out = fractions + stride * (block_elements / lanes);
        auto* outliers = bits_out + escape_width * lanes;
        for (std::size_t offset = 0; offset < block_elements; offset += lanes) {
            const auto bits = _mm512_loadu_si512(input + offset);
            const auto exp = exponents(bits);
            write_fraction(fractions + offset / lanes * stride, extract_sign_fraction(bits), unsigned_bits);
            const auto shift = _mm512_sub_epi16(exp, _mm512_set1_epi16(center_base));
            const auto outside = _mm512_cmpgt_epu16_mask(shift, _mm512_set1_epi16(max_code));
            const auto codes = _mm512_maskz_add_epi16(~outside, shift, _mm512_set1_epi16(1));
            for (unsigned bit = 0; bit < escape_width; ++bit) {
                const uint32_t mask = _mm512_test_epi16_mask(codes, _mm512_set1_epi16(1 << bit));
                std::memcpy(bits_out, &mask, sizeof(mask));
                bits_out += sizeof(mask);
            }
            _mm256_mask_compressstoreu_epi8(outliers, outside, _mm512_cvtepi16_epi8(exp));
            outliers += std::popcount(uint32_t(outside));
        }
        if ((1 + exceptions) & 1) *outliers++ = 0;
        return outliers;
    }
#endif
    const auto zeros = _mm512_setzero_si512();
    const int base = layout.base;
    const unsigned width = regular_width(layout.width);
    output[0] = static_cast<uint8_t>(base);
    output[1] = layout.width;
    auto* fraction_bytes = output + 2;
    auto* masks = fraction_bytes + stride * (block_elements / lanes);
    const auto base_minus_one = _mm512_set1_epi16(base - 1);
    for (std::size_t offset = 0; offset < block_elements; offset += lanes) {
        const auto bits = _mm512_loadu_si512(input + offset);
        const auto exp = exponents(bits);
        write_fraction(fraction_bytes + offset / lanes * stride, extract_sign_fraction(bits), unsigned_bits);
        const auto nonzero = _mm512_cmpneq_epi16_mask(exp, zeros);
        const auto codes = _mm512_maskz_sub_epi16(nonzero, exp, base_minus_one);
        for (unsigned bit = 0; bit < width; ++bit) {
            const uint32_t mask = _mm512_test_epi16_mask(codes, _mm512_set1_epi16(1 << bit));
            std::memcpy(masks, &mask, sizeof(mask));
            masks += sizeof(mask);
        }
    }
    return masks;
}

uint8_t* encode_block(const uint16_t* input, uint8_t* output) {
    return write_block(input, output, measure_block(input));
}

const uint8_t* decode_block(const uint8_t* input, uint16_t* output) {
    const auto width = input[1];
    const auto regular = regular_width(width);
    const bool unsigned_bits = implicit_sign(width);
    const unsigned stride = unsigned_bits ? 28 : 32;
    if (width == zero_block) {
        std::fill_n(output, block_elements, 0);
        return input + 2;
    }
#ifdef DISTILL_MOMENT_EXPONENT_ESCAPE
    if (const unsigned escape_width = escaped_width(width)) {
        const auto* fractions = input + 3;
        const auto* planes = fractions + stride * (block_elements / lanes);
        const auto* outliers = planes + escape_width * lanes;
        const auto* end = outliers + input[2];
        for (std::size_t offset = 0; offset < block_elements; offset += lanes) {
            auto codes = _mm512_setzero_si512();
            for (unsigned bit = 0; bit < escape_width; ++bit) {
                uint32_t mask;
                std::memcpy(&mask, planes, sizeof(mask));
                planes += sizeof(mask);
                codes = _mm512_mask_add_epi16(codes, mask, codes, _mm512_set1_epi16(1 << bit));
            }
            const auto outside = _mm512_cmpeq_epi16_mask(codes, _mm512_setzero_si512());
            const auto count = std::popcount(uint32_t(outside));
            if (end - outliers < count) return nullptr;
            const auto exceptional = _mm512_cvtepu8_epi16(_mm256_maskz_expandloadu_epi8(outside, outliers));
            outliers += count;
            const auto exp = _mm512_mask_add_epi16(exceptional, ~outside, codes, _mm512_set1_epi16(int(input[0]) - 1));
            _mm512_storeu_si512(output + offset, restore_bf16(fractions + offset / lanes * stride, exp, unsigned_bits));
        }
        return outliers == end ? outliers + ((1 + input[2]) & 1) : nullptr;
    }
#endif
    const auto* fraction_bytes = input + 2;
    const auto* masks = fraction_bytes + stride * (block_elements / lanes);
    const auto zeros = _mm512_setzero_si512();
    const auto base_minus_one = _mm512_set1_epi16(int(input[0]) - 1);
    for (std::size_t offset = 0; offset < block_elements; offset += lanes) {
        auto codes = zeros;
        for (unsigned bit = 0; bit < regular; ++bit) {
            uint32_t mask;
            std::memcpy(&mask, masks, sizeof(mask));
            masks += sizeof(mask);
            codes = _mm512_mask_add_epi16(codes, mask, codes, _mm512_set1_epi16(1 << bit));
        }
        const auto nonzero = _mm512_cmpneq_epi16_mask(codes, zeros);
        const auto exp = _mm512_maskz_add_epi16(nonzero, codes, base_minus_one);
        _mm512_storeu_si512(output + offset, restore_bf16(fraction_bytes + offset / lanes * stride, exp, unsigned_bits));
    }
    return masks;
}
}  // namespace

namespace {
constexpr std::size_t chunk_elements = 1 << 20;
constexpr std::size_t max_chunk_bytes = chunk_elements / block_elements * (raw_bytes + 2);
}  // namespace

extern "C" void moment_encode(const uint16_t* input, uint8_t* scratch,
                               std::size_t* lengths, std::size_t elements, int threads) {
    const auto chunks = (elements + chunk_elements - 1) / chunk_elements;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
        const auto first = chunk * chunk_elements;
        const auto count = std::min(chunk_elements, elements - first);
        auto* start = scratch + chunk * max_chunk_bytes;
        auto* end = start;
        std::size_t offset = 0;
        for (; offset + block_elements <= count; offset += block_elements) {
            end = encode_block(input + first + offset, end);
        }
        const auto tail = (count - offset) * sizeof(uint16_t);
        std::memcpy(end, input + first + offset, tail);
        lengths[chunk] = end - start + tail;
        // A length equal to the raw size identifies an uncompressed chunk.
        if (lengths[chunk] >= count * sizeof(uint16_t)) {
            lengths[chunk] = count * sizeof(uint16_t);
            std::memcpy(start, input + first, lengths[chunk]);
        }
    }
}

extern "C" void moment_compact(const uint8_t* scratch, uint8_t* output,
                                const std::size_t* offsets, std::size_t chunks, int threads) {
#pragma omp parallel for schedule(static) num_threads(threads)
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
        std::memcpy(output + offsets[chunk], scratch + chunk * max_chunk_bytes,
                    offsets[chunk + 1] - offsets[chunk]);
    }
}

extern "C" int moment_decode(const uint8_t* input, uint16_t* output,
                              const std::size_t* offsets, std::size_t elements, int threads) {
    const auto chunks = (elements + chunk_elements - 1) / chunk_elements;
    int incorrect = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+:incorrect)
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
        const auto first = chunk * chunk_elements;
        const auto count = std::min(chunk_elements, elements - first);
        const auto* cursor = input + offsets[chunk];
        const auto* end = input + offsets[chunk + 1];
        auto* begin = output + first;
        if (std::size_t(end - cursor) == count * sizeof(uint16_t)) {
            std::memcpy(begin, cursor, count * sizeof(uint16_t));
            continue;
        }
        std::size_t offset = 0;
        for (; offset + block_elements <= count; offset += block_elements) {
            if (end - cursor < 2) {
                break;
            }
            const auto width = cursor[1];
            std::size_t bytes;
            const auto fractions = implicit_sign(width) ? 224 : 256;
#ifdef DISTILL_MOMENT_EXPONENT_ESCAPE
            if (const unsigned escape_width = escaped_width(width)) {
                if (end - cursor < 3 || cursor[0] > 257 - (1 << escape_width)) break;
                // The length byte is followed by a pad when needed so that
                // each packed block can be stored in a BF16 tensor.
                bytes = 3 + fractions + escape_width * lanes + cursor[2]
                        + ((1 + cursor[2]) & 1);
            } else
#endif
            {
                if (regular_width(width) > 8 && width != zero_block) break;
                bytes = width == zero_block ? 2 : 2 + fractions + regular_width(width) * lanes;
            }
            if (std::size_t(end - cursor) < bytes) break;
            const auto* next = decode_block(cursor, begin + offset);
            if (next == nullptr) break;
            cursor = next;
        }
        const auto tail = count % block_elements;
        if (offset + tail != count || std::size_t(end - cursor) != tail * sizeof(uint16_t)) {
            ++incorrect;
            continue;
        }
        std::memcpy(begin + offset, cursor, tail * sizeof(uint16_t));
    }
    return incorrect;
}

using AdamUpdate = int (*)(
    uint16_t*, const uint16_t*, uint16_t*, uint16_t*, std::size_t,
    float, float, float, float, float, float, std::size_t, int
);

extern "C" int moment_adam_update(
    AdamUpdate adam, uint16_t* weight, const uint16_t* gradient,
    const uint8_t* old_m, const uint8_t* old_v,
    const std::size_t* m_offsets, const std::size_t* v_offsets,
    uint8_t* new_m, uint8_t* new_v, std::size_t* m_lengths, std::size_t* v_lengths,
    uint16_t* local_m, uint16_t* local_v, std::size_t count,
    float scale, float lr, float beta1, float beta2, float eps, float decay,
    std::size_t step, int threads
) {
    if (count == 0 || count % 16 || step < 2 || threads < 1) {
        return 1;
    }
    const auto chunks = (count + chunk_elements - 1) / chunk_elements;
    int failed = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(|:failed)
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
        const auto start = chunk * chunk_elements;
        const auto elements = std::min(chunk_elements, count - start);
        const auto worker = static_cast<std::size_t>(omp_get_thread_num());
        auto* m = local_m + worker * chunk_elements;
        auto* v = local_v + worker * chunk_elements;
        const std::size_t m_range[] = {0, m_offsets[chunk + 1] - m_offsets[chunk]};
        const std::size_t v_range[] = {0, v_offsets[chunk + 1] - v_offsets[chunk]};
        if (moment_decode(old_m + m_offsets[chunk], m, m_range, elements, 1) ||
            moment_decode(old_v + v_offsets[chunk], v, v_range, elements, 1) ||
            adam(weight + start, gradient + start, m, v, elements, scale, lr,
                 beta1, beta2, eps, decay, step, 1)) {
            failed = 1;
            continue;
        }
        moment_encode(m, new_m + chunk * max_chunk_bytes, m_lengths + chunk, elements, 1);
        moment_encode(v, new_v + chunk * max_chunk_bytes, v_lengths + chunk, elements, 1);
    }
    return failed;
}

// Plan the length of each chunk before writing directly into its final slot.
extern "C" void moment_plan(const uint16_t* input, void* block_layouts,
                             std::size_t* lengths, std::size_t elements, int threads) {
    auto* layouts = static_cast<BlockLayout*>(block_layouts);
    const auto chunks = (elements + chunk_elements - 1) / chunk_elements;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
        const auto first = chunk * chunk_elements;
        const auto count = std::min(chunk_elements, elements - first);
        std::size_t compressed = 0;
        for (std::size_t offset = 0; offset + block_elements <= count; offset += block_elements) {
            const auto layout = measure_block(input + first + offset);
            layouts[(first + offset) / block_elements] = layout;
            compressed += block_bytes(layout);
        }
        compressed += (count % block_elements) * sizeof(uint16_t);
        lengths[chunk] = std::min(compressed, count * sizeof(uint16_t));
    }
}

extern "C" void moment_write(const uint16_t* input, const void* block_layouts,
                              const std::size_t* offsets, uint8_t* output,
                              std::size_t elements, int threads) {
    const auto* layouts = static_cast<const BlockLayout*>(block_layouts);
    const auto chunks = (elements + chunk_elements - 1) / chunk_elements;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
        const auto first = chunk * chunk_elements;
        const auto count = std::min(chunk_elements, elements - first);
        auto* dest = output + offsets[chunk];
        if (offsets[chunk + 1] - offsets[chunk] == count * sizeof(uint16_t)) {
            std::memcpy(dest, input + first, count * sizeof(uint16_t));
            continue;
        }
        std::size_t offset = 0;
        for (; offset + block_elements <= count; offset += block_elements) {
            dest = write_block(input + first + offset, dest, layouts[(first + offset) / block_elements]);
        }
        std::memcpy(dest, input + first + offset, (count - offset) * sizeof(uint16_t));
    }
}
