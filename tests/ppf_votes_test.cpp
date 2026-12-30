#include "../src/ppf_votes.h"
#include <algorithm>
#include <cstdio>
#include <random>

/** @brief 逐箱对照原始标量投票，覆盖正负半整数、跨周、重复命中、空桶及不足四项的尾部。
 * @details 固定随机种子，按多种角度分辨率生成模板点对；每次调用均比较完整票表。
 * @return 全部一致返回零，首个差异输出分箱数与测试序号并返回一。 */
int main() {
    using namespace surface_match::detail;
    constexpr float pi = 3.14159265358979323846f;
    std::mt19937 rng(450);
    std::uniform_real_distribution<float> radians(-pi, pi);
    for (int bins : {4, 7, 8, 24, 36, 72, 360, 3600}) {
        const float angle = 2 * pi / bins;
        std::vector<unsigned> actual(5 * bins), expected(5 * bins);
        for (int trial = 0; trial < 1000; ++trial) {
            const float az = trial % 4 == 0 ? pi : trial % 4 == 1 ? -pi : trial % 4 == 2 ? 0 : radians(rng);
            std::vector<PairEntry> entries;
            for (int j = 0; j < trial % 257; ++j)
                entries.push_back({rng() % 5, radians(rng)});
            if (trial >= 4) {
                for (float a : {-pi, pi, angle/2, -angle/2, 0.f, 0.f, 0.f, 0.f})
                    entries.push_back({0, a});
            }
            std::fill(actual.begin(), actual.end(), 0);
            std::fill(expected.begin(), expected.end(), 0);
            for (const auto& p : entries) {
                const int bin = (static_cast<int>(std::round((az-p.azimuth)/angle)) % bins + bins) % bins;
                ++expected[p.index * bins + bin];
            }
            accumulateVotes(entries, az, angle, bins, actual);
            if (actual != expected) {
                std::fprintf(stderr, "bins=%d trial=%d\n", bins, trial);
                return 1;
            }
        }
    }
    std::puts("PPF: 8000/8000 OK");
    return 0;
}
