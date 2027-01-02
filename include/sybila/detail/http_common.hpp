#pragma once

#include <condition_variable>
#include <cstdio>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

namespace sybila::http_detail {

// Bounded joinable POSIX socket worker pool (zero detached threads, <1s clean shutdown).
// Shared by sybila_server and sybila_gateway.
template <typename HandlerFn, typename OverflowFn>
class BoundedSocketWorkerPool {
public:
    BoundedSocketWorkerPool(int n_workers,
                            size_t max_queued,
                            const char* log_tag,
                            HandlerFn handler,
                            OverflowFn on_overflow)
        : max_queued_(max_queued),
          log_tag_(log_tag ? log_tag : "sybila_http"),
          handler_(std::move(handler)),
          on_overflow_(std::move(on_overflow)) {
        const int n = (n_workers > 0) ? n_workers : 1;
        workers_.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~BoundedSocketWorkerPool() { stop(); }

    BoundedSocketWorkerPool(const BoundedSocketWorkerPool&) = delete;
    BoundedSocketWorkerPool& operator=(const BoundedSocketWorkerPool&) = delete;

    void enqueue(int fd) {
        bool overflow = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) { ::close(fd); return; }
            if (fds_.size() >= max_queued_) overflow = true;
            else fds_.push_back(fd);
        }
        if (overflow) {
            on_overflow_(fd);
            ::close(fd);
            return;
        }
        cv_.notify_one();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) return;
            stopping_ = true;
            while (!fds_.empty()) {
                ::close(fds_.front());
                fds_.pop_front();
            }
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
    }

private:
    void worker_loop() {
        while (true) {
            int fd = -1;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stopping_ || !fds_.empty(); });
                if (stopping_ && fds_.empty()) return;
                fd = fds_.front();
                fds_.pop_front();
            }
            if (fd >= 0) {
                try {
                    handler_(fd);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[%s] ERROR: unhandled exception in HTTP worker: %s\n",
                                 log_tag_, e.what());
                    ::close(fd);
                } catch (...) {
                    ::close(fd);
                }
            }
        }
    }

    size_t                   max_queued_ = 256;
    const char*              log_tag_    = "sybila_http";
    HandlerFn                handler_;
    OverflowFn               on_overflow_;
    std::mutex               mu_;
    std::condition_variable  cv_;
    std::deque<int>          fds_;
    bool                     stopping_ = false;
    std::vector<std::thread> workers_;
};

} // namespace sybila::http_detail
