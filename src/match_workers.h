#pragma once
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <functional>
#include <future>
#include <thread>
#include <vector>

namespace surface_match::detail {
/** @brief 在硬件与任务数量范围内限制每帧的工作线程，避免过多并发投影和配准临时内存。
 * @param count 可独立执行的任务数，零任务返回零。
 * @return 包含调用线程的工作数。环境变量 SURFACE_MATCH_THREADS 接受 1 至 16，
 * 缺失或非法时最多使用八个线程。应在启动进程前设置，运行中不要并发修改环境。 */
inline size_t workerCount(size_t count) {
    unsigned limit = 8;
#ifdef _MSC_VER
    char buffer[32] = {};
    size_t length = 0;
    const char* value = getenv_s(&length, buffer, sizeof(buffer), "SURFACE_MATCH_THREADS") == 0
                        && length > 1 ? buffer : nullptr;
#else
    const char* value = std::getenv("SURFACE_MATCH_THREADS");
#endif
    if (value) {
        char* end = nullptr;
        const long requested = std::strtol(value, &end, 10);
        if (!*end && requested >= 1 && requested <= 16) limit = static_cast<unsigned>(requested);
    }
    return std::min<size_t>({count, limit, std::max(1u, std::thread::hardware_concurrency())});
}

/** @brief 同步执行一批独立任务，由工作线程动态领取索引以均衡迭代耗时。
 * @tparam Worker 可并发调用的工作函数，接收共享原子计数器，自行领取索引并判断上界。
 * @param workers 包含调用线程的工作数，零表示没有任务，一表示串行执行。
 * @param run 调用期间借用的工作函数，临时状态须在线程内创建，输出按领取的索引独占。
 * @throws std::exception 分配失败或工作函数异常时等待已启动线程退出后向调用方传播。 */
template<class Worker>
void runWorkers(size_t workers, const Worker& run) {
    if (!workers) return;
    std::atomic<size_t> next{0};
    std::vector<std::future<void>> tasks;
    for (size_t i = 1; i < workers; ++i)
        tasks.push_back(std::async(std::launch::async | std::launch::deferred, std::cref(run), std::ref(next)));
    run(next);
    for (auto& task : tasks) task.get();
}
}
