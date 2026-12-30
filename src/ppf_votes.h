#pragma once
#include <cmath>
#include <cstddef>
#include <vector>
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace surface_match {
namespace detail {
/** @brief 保存模板参考点索引及点对方位角，用于全局投票。
 * @details index 指向本次匹配构建的模板参考点集合。 */
struct PairEntry {
    size_t index; ///< 模板参考点索引。
    float azimuth; ///< 模板点对方位角，弧度。
};

/** @brief 对一次特征命中的全部模板点对进行角度分箱，逐项累加，不截断重复特征。
 * @details x64 每次并行量化四个角差，按原顺序写票，避免同一箱内的多次命中被覆盖。
 * @param entries 只读的模板点对桶，其索引与当前模板点序一致。
 * @param azimuth 场景配对点的方位角，范围为负 π 到正 π，单位弧度。
 * @param angle 模板分箱角宽，等于一周弧度除以 bins。
 * @param bins 一周的角度箱数，至少为四。
 * @param votes 本线程独占的计票表，长度为模板采样点数乘以 bins，调用前已按参考点清零。 */
inline void accumulateVotes(const std::vector<PairEntry>& entries, float azimuth, float angle,
                     int bins, std::vector<unsigned>& votes) {
    size_t j = 0;
#if defined(_M_X64) || defined(__SSE2__)
    const auto count = _mm_set1_epi32(bins);
    const auto zero = _mm_setzero_si128();
    for (; j + 4 <= entries.size(); j += 4) {
        const auto* p = entries.data() + j;
        const auto angles = _mm_setr_ps(p[0].azimuth, p[1].azimuth, p[2].azimuth, p[3].azimuth);
        const auto q = _mm_div_ps(_mm_sub_ps(_mm_set1_ps(azimuth), angles), _mm_set1_ps(angle));
        // 先向零截断，再比较小数部分，严格保留 std::round 在正负半整数处远离零的规则。
        const auto integral = _mm_cvttps_epi32(q);
        const auto fraction = _mm_sub_ps(q, _mm_cvtepi32_ps(integral));
        const auto up = _mm_castps_si128(_mm_cmpge_ps(fraction, _mm_set1_ps(0.5f)));
        const auto down = _mm_castps_si128(_mm_cmple_ps(fraction, _mm_set1_ps(-0.5f)));
        auto index = _mm_add_epi32(_mm_sub_epi32(integral, up), down);
        // 两个 atan2 角度之差最多一周，负箱加一周，正好一周的箱归零。
        index = _mm_add_epi32(index, _mm_and_si128(count, _mm_cmpgt_epi32(zero, index)));
        index = _mm_andnot_si128(_mm_cmpeq_epi32(index, count), index);
        alignas(16) int offsets[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(offsets), index);
        for (int k = 0; k < 4; ++k) ++votes[p[k].index * bins + offsets[k]];
    }
#endif
    // 非 SSE2 平台和桶尾不足四个点对时沿用标量公式。
    for (; j < entries.size(); ++j) {
        const auto& pair = entries[j];
        const int bin = (static_cast<int>(std::round((azimuth - pair.azimuth)/angle)) % bins + bins) % bins;
        ++votes[pair.index * bins + bin];
    }
}

}
}
