#include "parallel.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define SW_GETPID _getpid
#else
#include <unistd.h>
#define SW_GETPID getpid
#endif

namespace sw {

namespace {

// The hardware threads, at most kMaxDefaultThreads: the kernels are limited by memory bandwidth
// and cache, and stop scaling well before that on a typical machine.
constexpr int kMaxDefaultThreads = 8;

int default_threads() {
    const unsigned hardware = std::thread::hardware_concurrency();
    return hardware == 0 ? 1 : std::min(static_cast<int>(hardware), kMaxDefaultThreads);
}

std::atomic<int> requested_threads{default_threads()};

// Workers wait for a job, then take chunk indices from a shared counter until none are left.
// The pool is created on first use and never destroyed: joining threads from a static
// destructor can deadlock while a process (or a DLL) shuts down, and blocked workers are
// simply ended with the process.
class Pool {
public:
    explicit Pool(int workers) {
        for (int i = 0; i < workers; ++i) threads_.emplace_back([this] { work(); });
    }

    int workers() const { return static_cast<int>(threads_.size()); }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        wake_.notify_all();
        for (auto& thread : threads_) thread.join();
        threads_.clear();
    }

    // Runs task(i) for i in [0, tasks) on the workers and the calling thread.
    void run(size_t tasks, const std::function<void(size_t)>& task) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            task_ = &task;
            tasks_ = tasks;
            next_.store(0);
            busy_ = threads_.size();
            error_ = nullptr;
            ++generation_;
        }
        wake_.notify_all();
        take(task);
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return busy_ == 0; });
        task_ = nullptr;
        if (error_) std::rethrow_exception(error_);
    }

private:
    void take(const std::function<void(size_t)>& task) {
        for (size_t i = next_.fetch_add(1); i < tasks_; i = next_.fetch_add(1)) {
            try {
                task(i);
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (!error_) error_ = std::current_exception();
            }
        }
    }

    void work() {
        size_t seen = 0;
        while (true) {
            const std::function<void(size_t)>* task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return stopping_ || generation_ != seen; });
                if (stopping_) return;
                seen = generation_;
                task = task_;
            }
            take(*task);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (--busy_ == 0) done_.notify_one();
            }
        }
    }

    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    const std::function<void(size_t)>* task_ = nullptr;
    size_t tasks_ = 0;
    std::atomic<size_t> next_{0};
    size_t busy_ = 0;
    size_t generation_ = 0;
    bool stopping_ = false;
    std::exception_ptr error_;
};

std::mutex pool_mutex;  // held while a job runs, and while the pool is replaced
Pool* pool = nullptr;
long pool_pid = 0;

// The pool for `threads` threads, under pool_mutex. A child created by fork() has no workers,
// whatever the pool it inherited says, so it gets a new pool (the old one is abandoned).
Pool& pool_for(int threads) {
    const long pid = static_cast<long>(SW_GETPID());
    if (pool && pool_pid != pid) pool = nullptr;
    if (pool && pool->workers() != threads - 1) {
        pool->stop();
        delete pool;
        pool = nullptr;
    }
    if (!pool) {
        pool = new Pool(threads - 1);
        pool_pid = pid;
    }
    return *pool;
}

}  // namespace

int num_threads() { return requested_threads.load(); }

void set_num_threads(int threads) {
    if (threads < 1) throw std::invalid_argument("the number of threads must be at least 1");
    requested_threads.store(threads);
}

void parallel_for(size_t count, size_t min_chunk, const std::function<void(size_t, size_t)>& body) {
    if (count == 0) return;
    const size_t threads = static_cast<size_t>(num_threads());
    // A few chunks per thread, so that uneven chunks still balance.
    const size_t chunks = std::min(count / std::max<size_t>(min_chunk, 1), threads * 4);
    if (threads <= 1 || chunks <= 1) {
        body(0, count);
        return;
    }
    std::unique_lock<std::mutex> lock(pool_mutex, std::try_to_lock);
    if (!lock.owns_lock()) {  // another call is using the pool: do this one here
        body(0, count);
        return;
    }
    const std::function<void(size_t)> task = [&](size_t i) { body(i * count / chunks, (i + 1) * count / chunks); };
    pool_for(static_cast<int>(threads)).run(chunks, task);
}

}  // namespace sw
